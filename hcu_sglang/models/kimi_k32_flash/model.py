# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3.2-Flash (KDA + MoBA/MQA full attention + AttnRes + Latent MoE + MoonViT)."""

from __future__ import annotations

import logging
import os
from array import array
from typing import Iterable, List, Optional, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import nn

from sglang.kernels.ops.attention.fla.fused_norm_gate import FusedRMSNormGated
from hcu_sglang.models.kimi_k32_flash.config import KimiK32FlashConfig, KimiK32FlashTextConfig
from sglang.srt.distributed.parallel_state import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.runtime_context import (
    get_disagg,
    get_parallel,
    get_server_args,
    linear_attn_parallel_group,
    linear_attn_tp_rank,
    linear_attn_tp_size,
)
from sglang.srt.distributed.utils import divide
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.attn_residual import aggregate_stream_torch
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.moe.topk import StandardTopKOutput, TopK
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.managers.req_types import MultimodalInputs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_loader.weight_utils import (
    default_weight_loader,
    sharded_weight_loader,
)
from sglang.srt.models.kimi_k3 import KimiK3ForConditionalGeneration
from sglang.srt.models.kimi_k3_vl import KimiK3MultiModalProjector, KimiK3VisionTower
from sglang.srt.managers.mm_utils import general_mm_embed_routine, pad_mm_tokens
from sglang.srt.multimodal.modality import Modality
from sglang.srt.layers.utils.common import add_prefix, set_weight_attrs

logger = logging.getLogger(__name__)


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


_K32_EXPERTS_IMPL_ENV = "SGLANG_KIMI32_EXPERTS_IMPL"


def _resolve_experts_impl(spec: Optional[str] = None):
    """Resolve the routed-experts module factory.

    Default returns ``FusedMoE``. An external graph-safe W4A8 MoE (for example
    the humming-das style kernel experiment under patches/humming_w4a8/) can be
    plugged in without editing KimiK32FlashMoE by setting
    ``SGLANG_KIMI32_EXPERTS_IMPL=<module>:<callable>``. Resolution happens once
    at module construction (never in forward), so CUDA/HIP graph capture is
    unaffected. The factory is called with the same keyword arguments as
    ``FusedMoE``; if it is a class/constructor it must expose ``weight_loader``
    params compatible with FusedMoE (or accept ``**kwargs``).
    """
    raw = (spec if spec is not None else os.environ.get(_K32_EXPERTS_IMPL_ENV, "")).strip()
    if not raw:
        return FusedMoE
    import importlib

    module_name, sep, attr = raw.partition(":")
    if not sep or not module_name or not attr:
        raise ValueError(
            f"{_K32_EXPERTS_IMPL_ENV} must be '<module>:<callable>', got {raw!r}"
        )
    impl = getattr(importlib.import_module(module_name), attr)
    if not callable(impl):
        raise TypeError(f"{_K32_EXPERTS_IMPL_ENV} target {raw!r} is not callable")
    return impl


def _use_exact_rms_norm_gated() -> bool:
    """Exact FP32 RMSNorm + sigmoid gate fallback (opt-in via env).

    Default uses fused FusedRMSNormGated(128, activation="sigmoid") with an
    unflattened contiguous gate: measured on gfx936 cos=0.9999986 vs fp64 ref,
    matching FP32 fallback to bf16 ULP. Set HCU_KIMI32_FUSED_RMS_NORM_GATED=0
    to force the eager FP32 fallback for A/B debugging.
    """
    value = os.environ.get("HCU_KIMI32_FUSED_RMS_NORM_GATED", "1")
    return value.strip().lower() not in ("1", "true", "yes", "on")


def _attn_res(
    prefix_sum: torch.Tensor,
    blocks: torch.Tensor,
    score_norm: RMSNorm,
    score_proj: ReplicatedLinear,
    output_norm: Optional[RMSNorm],
    num_blocks: int,
    block_write_idx: int,
) -> torch.Tensor:
    if block_write_idx >= 0:
        blocks[:, block_write_idx, :] = prefix_sum
    if num_blocks == 0:
        mixed = prefix_sum
    else:
        mixed = aggregate_stream_torch(
            prefix_sum, blocks, num_blocks, score_proj, score_norm
        )
    if output_norm is not None:
        return output_norm(mixed)
    return mixed


@triton.jit
def _k32_gate_sigmoid_topk_kernel(
    logits_ptr, bias_ptr, tw_ptr, ti_ptr,
    stride_l, stride_le, stride_b, stride_tw, stride_ti,
    E: tl.constexpr, TOPK: tl.constexpr, TOPK_POW2: tl.constexpr,
    E_PAD: tl.constexpr, RS,
):
    row = tl.program_id(0)
    offs = tl.arange(0, E_PAD)
    mask = offs < E
    l = tl.load(logits_ptr + row * stride_l + offs * stride_le, mask=mask, other=float("-inf")).to(tl.float32)
    b = tl.load(bias_ptr + offs * stride_b, mask=mask, other=0.0).to(tl.float32)
    c = tl.where(mask, tl.sigmoid(l) + b, float("-inf"))
    tw_vec = tl.zeros([TOPK_POW2], dtype=tl.float32)
    ti_vec = tl.zeros([TOPK_POW2], dtype=tl.int32)
    t_idx = tl.arange(0, TOPK_POW2)
    for k in range(TOPK):
        idx = tl.argmax(c, axis=0)
        lv = tl.load(logits_ptr + row * stride_l + idx * stride_le)
        sv = tl.sigmoid(lv.to(tl.float32))
        tw_vec = tl.where(t_idx == k, sv, tw_vec)
        ti_vec = tl.where(t_idx == k, idx.to(tl.int32), ti_vec)
        c = tl.where(offs == idx, float("-inf"), c)
    denom = tl.sum(tw_vec, axis=0) + 1e-20
    tw_vec = tw_vec / denom * RS
    smask = t_idx < TOPK
    tl.store(tw_ptr + row * stride_tw + t_idx, tw_vec, mask=smask)
    tl.store(ti_ptr + row * stride_ti + t_idx, ti_vec, mask=smask)


def _k32_gate_topk_supported(router_logits, top_k):
    return (
        router_logits.is_cuda
        and router_logits.ndim == 2
        and router_logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and 1 <= top_k <= 32
        and top_k <= router_logits.shape[1] <= 16384
    )


def _k32_fused_sigmoid_gate_topk(router_logits, bias, top_k, routed_scaling_factor):
    m, e = router_logits.shape
    tw = torch.empty((m, top_k), dtype=torch.float32, device=router_logits.device)
    ti = torch.empty((m, top_k), dtype=torch.int32, device=router_logits.device)
    if m == 0:
        return tw, ti
    e_pad = max(16, triton.next_power_of_2(e))
    tk_pow2 = max(1, triton.next_power_of_2(top_k))
    _k32_gate_sigmoid_topk_kernel[(m,)](
        router_logits, bias, tw, ti,
        router_logits.stride(0), router_logits.stride(1), bias.stride(0),
        tw.stride(0), ti.stride(0),
        E=e, TOPK=top_k, TOPK_POW2=tk_pow2, E_PAD=e_pad,
        RS=float(routed_scaling_factor), num_warps=1,
    )
    return tw, ti


class KimiK32FlashGate(nn.Module):
    def __init__(self, hidden_size: int, num_experts: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty((num_experts, hidden_size)))
        self.e_score_correction_bias = nn.Parameter(
            torch.empty((num_experts,), dtype=torch.float32)
        )
        # FP32 shadow prepared once after weight loading so the router forward
        # does no per-step weight cast (graph-capture friendly).
        self._weight_fp32: Optional[torch.Tensor] = None

    def cache_fp32_weight(self) -> None:
        self._weight_fp32 = self.weight.detach().float().contiguous()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if os.environ.get("SGLANG_K32_GATE_BF16_GEMM", "0") == "1" and hidden_states.is_cuda:
            w_bf16 = self.weight if self.weight.dtype == torch.bfloat16 else self.weight.bfloat16()
            return F.linear(hidden_states.bfloat16(), w_bf16)
        weight = self._weight_fp32
        if weight is None or weight.device != hidden_states.device:
            weight = self.weight.float()
        return F.linear(hidden_states.float(), weight)


class KimiK32FlashSharedMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        parallel_group: str = "attn_tp",
    ):
        super().__init__()
        # Shared experts are dense: shard over the attention-TP group. Under
        # DP8 (attn_tp_size == 1) that replicates the full shared MLP on each
        # DP rank and computes only its local tokens (no cross-DP all-reduce);
        # under TP8 (no DP) attn_tp == tp so the staging TP8 sharding is kept.
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size, intermediate_size],
            bias=False,
            quant_config=quant_config,
            parallel_group=parallel_group,
            prefix=add_prefix("gate_up_proj", prefix),
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=True,
            use_dp_attention_reduce=True,
            parallel_group=parallel_group,
            prefix=add_prefix("down_proj", prefix),
        )
        self.act_fn = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


class KimiK32FlashMoE(nn.Module):
    def __init__(
        self,
        config: KimiK32FlashTextConfig,
        layer_idx: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        experts_cls=None,
    ):
        super().__init__()
        hidden = config.hidden_size
        latent = config.routed_expert_hidden_size
        intermediate = config.moe_intermediate_size
        self.layer_idx = layer_idx
        self.routed_scaling_factor = getattr(config, "routed_scaling_factor", 1.0)

        self.gate = KimiK32FlashGate(hidden, config.num_experts)
        self.routed_expert_down_proj = ReplicatedLinear(
            hidden,
            latent,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("routed_expert_down_proj", prefix),
        )
        self.routed_expert_norm = RMSNorm(latent, eps=config.rms_norm_eps)
        self.routed_expert_up_proj = ReplicatedLinear(
            latent,
            hidden,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("routed_expert_up_proj", prefix),
        )
        # EP/TP split: with EP8 (moe_tp_size == 1, e.g. DP8EP8) the EP
        # dispatch/combine already returns each source rank its summed rows, so
        # FusedMoE must not all-reduce across the TP group (= the DP ranks).
        # Only a real MoE-TP shard (TP8/EP1: moe_tp_size == 8) needs the reduce.
        parallel = get_parallel()
        moe_tp_size = get_parallel().moe_tp_size
        moe_ep_size = parallel.moe_ep_size
        # Pluggable routed-experts factory: default FusedMoE; a graph-safe
        # humming-style W4A8 MoE can be selected via SGLANG_KIMI32_EXPERTS_IMPL
        # (resolved at construction time, not in forward). Draft layers pass
        # experts_cls=FusedMoE explicitly to use W8A8 INT8 FusedMoE.
        if experts_cls is None:
            experts_cls = _resolve_experts_impl()
        self.experts = experts_cls(
            num_experts=config.num_experts,
            top_k=config.num_experts_per_token,
            hidden_size=latent,
            intermediate_size=intermediate,
            layer_id=layer_idx,
            reduce_results=moe_tp_size > 1 or (
                experts_cls is FusedMoE
                and moe_ep_size > 1
                and not is_dp_attention_enabled()
            ),
            quant_config=quant_config,
            routed_scaling_factor=self.routed_scaling_factor,
            activation="silu",
            gate_up_interleaved=False,
            prefix=add_prefix("experts", prefix),
        )
        # Standard FusedMoE with moe_a2a_backend=none under DP-attention + EP>1
        # needs explicit all_gatherv / reduce_scatterv around local expert compute.
        self._needs_dp_ep_gather = (
            experts_cls is FusedMoE
            and is_dp_attention_enabled()
            and moe_ep_size > 1
            and not getattr(self.experts, "requires_all_ranks_collective", False)
            and not getattr(
                getattr(self.experts, "dispatcher", None), "fp4_allgather", False
            )
        )
        self.topk = TopK(
            top_k=config.num_experts_per_token,
            layer_id=layer_idx,
            renormalize=True,
            use_grouped_topk=False,
            scoring_func="sigmoid",
            correction_bias=self.gate.e_score_correction_bias,
            quant_config=quant_config,
            routed_scaling_factor=self.routed_scaling_factor,
            apply_routed_scaling_factor_on_output=getattr(
                self.experts, "should_fuse_routed_scaling_factor_in_topk", False
            ),
        )
        runner_backend = getattr(self.experts, "runner_backend", None)
        if runner_backend is not None:
            self.topk.bind_runner_backend(
                runner_backend,
                routing_method_type=getattr(
                    self.experts, "routing_method_type", None
                ),
            )

        shared_inter = intermediate * config.num_shared_experts
        self.shared_experts = KimiK32FlashSharedMLP(
            hidden_size=hidden,
            intermediate_size=shared_inter,
            quant_config=quant_config,
            prefix=add_prefix("shared_experts", prefix),
        )

    def _forward_experts(
        self, down: torch.Tensor, topk_output: StandardTopKOutput
    ) -> torch.Tensor:
        if not getattr(self, "_needs_dp_ep_gather", False):
            return self.experts(down, topk_output)
        from sglang.srt.layers.dp_attention import get_dp_global_num_tokens

        sizes = get_dp_global_num_tokens()
        if not sizes or sum(sizes) == 0:
            return down
        tp_group = get_parallel().tp_group
        topk_weights_g, topk_ids_g, down_g = tp_group.all_gatherv(
            [topk_output.topk_weights, topk_output.topk_ids, down],
            sizes=sizes,
        )
        global_topk = StandardTopKOutput(
            topk_weights=topk_weights_g,
            topk_ids=topk_ids_g,
            router_logits=topk_weights_g,
        )
        routed_g = self.experts(down_g, global_topk)
        routed = torch.empty_like(down)
        tp_group.reduce_scatterv(routed_g, output=routed, sizes=sizes)
        return routed

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.shape[0] == 0:
            if getattr(self.experts, "requires_all_ranks_collective", False) or getattr(
                self, "_needs_dp_ep_gather", False
            ):
                empty_down = hidden_states.new_empty((0, self.experts.hidden_size))
                empty_tw = hidden_states.new_empty((0, self.experts.top_k), dtype=torch.float32)
                empty_ti = hidden_states.new_empty((0, self.experts.top_k), dtype=torch.int32)
                self._forward_experts(
                    empty_down,
                    StandardTopKOutput(
                        topk_weights=empty_tw,
                        topk_ids=empty_ti,
                        router_logits=empty_tw,
                    ),
                )
            return hidden_states
        router_logits = self.gate(hidden_states)
        if (
            router_logits.is_cuda
            and os.environ.get("SGLANG_K32_FUSED_GATE_TOPK", "1") == "1"
            and _k32_gate_topk_supported(router_logits, self.experts.top_k)
        ):
            topk_weights, topk_ids = _k32_fused_sigmoid_gate_topk(
                router_logits,
                self.gate.e_score_correction_bias,
                self.experts.top_k,
                self.routed_scaling_factor if self.routed_scaling_factor != 1.0 else 1.0,
            )
        else:
            scores = torch.sigmoid(router_logits.float())
            scores_for_choice = scores + self.gate.e_score_correction_bias.unsqueeze(0)
            _, topk_ids = torch.topk(
                scores_for_choice, k=self.experts.top_k, dim=-1, sorted=False
            )
            topk_weights = scores.gather(1, topk_ids)
            topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
            if self.routed_scaling_factor != 1.0:
                topk_weights = topk_weights * self.routed_scaling_factor
            topk_weights = topk_weights.to(torch.float32)
            topk_ids = topk_ids.to(torch.int32)
        topk_output = StandardTopKOutput(
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            router_logits=router_logits,
        )
        down, _ = self.routed_expert_down_proj(hidden_states)
        routed = self._forward_experts(down, topk_output)
        routed = self.routed_expert_norm(routed)
        routed, _ = self.routed_expert_up_proj(routed)
        shared = self.shared_experts(hidden_states)
        return routed + shared


class KimiK32FlashAttention(nn.Module):
    """Full attention layer (MQA, head_dim=256, num_kv_heads=1, shared K=V, NoPE, gated output norm)."""

    def __init__(
        self,
        config: KimiK32FlashTextConfig,
        layer_idx: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.total_num_heads = config.num_attention_heads
        self.head_dim = config.head_dim  # 256
        # Attention shards over the attention-TP group: under DP8
        # (attn_dp=8, tp=8) attn_tp_size == 1, so each DP rank owns all 32 MQA
        # heads, the single KV head and its own 128k KV cache. Under TP8 with
        # no DP attention attn_tp_size == 8, matching the staging TP8 layout.
        parallel = get_parallel()
        self.tp_size = parallel.attn_tp_size
        self.tp_rank = parallel.attn_tp_rank
        assert self.total_num_heads % self.tp_size == 0
        self.num_heads = divide(self.total_num_heads, self.tp_size)
        self.head_start = self.tp_rank * self.num_heads
        self.head_end = self.head_start + self.num_heads
        width = self.total_num_heads * self.head_dim

        # Query is stored in [num_heads*192, num_heads*64] layout; keep replicated
        # and slice local TP heads cleanly without custom weight-reordering.
        self.query = ReplicatedLinear(
            self.hidden_size,
            width,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("query", prefix),
        )
        self.key = ReplicatedLinear(
            self.hidden_size,
            self.head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("key", prefix),
        )
        self.dense = RowParallelLinear(
            width,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=True,
            use_dp_attention_reduce=True,
            parallel_group="attn_tp",
            prefix=add_prefix("dense", prefix),
        )
        self.output_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.output_gate_proj = nn.Sequential(
            ReplicatedLinear(
                self.hidden_size,
                192,
                bias=False,
                quant_config=None,
                prefix=add_prefix("output_gate_proj.0", prefix),
            ),
            ColumnParallelLinear(
                192,
                width,
                bias=True,
                quant_config=None,
                parallel_group="attn_tp",
                prefix=add_prefix("output_gate_proj.1", prefix),
            ),
        )
        self.attn = RadixAttention(
            self.num_heads,
            self.head_dim,
            scaling=self.head_dim**-0.5,
            num_kv_heads=1,
            layer_id=layer_idx,
            v_head_dim=self.head_dim,
            quant_config=quant_config,
            prefix=add_prefix("attn", prefix),
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        if hidden_states.shape[0] == 0:
            return hidden_states
        q_raw, _ = self.query(hidden_states)
        main, tail = q_raw.split(
            [self.total_num_heads * 192, self.total_num_heads * 64], dim=-1
        )
        q = torch.cat(
            [
                main.reshape(-1, self.total_num_heads, 192)[
                    :, self.head_start : self.head_end, :
                ],
                tail.reshape(-1, self.total_num_heads, 64)[
                    :, self.head_start : self.head_end, :
                ],
            ],
            dim=-1,
        ).contiguous()
        k, _ = self.key(hidden_states)
        k = k.contiguous()
        # Shared K=V, NoPE
        attn_out = self.attn(
            q.reshape(-1, self.num_heads * self.head_dim),
            k,
            k,
            forward_batch,
        )
        context = attn_out.view(-1, self.num_heads, self.head_dim)
        g0, _ = self.output_gate_proj[0](hidden_states)
        g1, _ = self.output_gate_proj[1](g0)
        gate = g1.view(-1, self.num_heads, self.head_dim)
        normed = self.output_norm(context.reshape(-1, self.head_dim)).view_as(context)
        gated = (normed * gate.sigmoid()).reshape(-1, self.num_heads * self.head_dim)
        out, _ = self.dense(gated)
        return out


class KimiK32FlashDeltaAttention(nn.Module):
    """KDA linear attention with latent projection and head_k_dim=64, head_v_dim=128."""

    def __init__(
        self,
        config: KimiK32FlashTextConfig,
        layer_idx: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        kda = config.linear_attn_config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.head_group = linear_attn_parallel_group()
        self.head_tp_size = linear_attn_tp_size()
        self.head_tp_rank = linear_attn_tp_rank()

        self.num_heads = kda["num_heads"]
        self.head_k_dim = kda["head_dim"]
        self.head_v_dim = kda.get("head_v_dim", self.head_k_dim)
        self.latent_dim = kda["latent_dim"]
        self.conv_size = kda["short_conv_kernel_size"]
        assert self.num_heads % self.head_tp_size == 0
        self.local_num_heads = divide(self.num_heads, self.head_tp_size)

        qk_size = self.num_heads * self.head_k_dim
        v_size = self.num_heads * self.head_v_dim

        self.c_proj = ReplicatedLinear(
            self.hidden_size,
            self.latent_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("c_proj", prefix),
        )
        activation = kda.get("latent_activation", "none")
        norm = kda.get("latent_norm", "rms")
        self.latent_act = nn.GELU() if activation == "gelu" else nn.Identity()
        self.latent_norm = (
            RMSNorm(self.latent_dim, eps=config.rms_norm_eps)
            if norm == "rms"
            else nn.Identity()
        )

        self.kda_qk_proj = MergedColumnParallelLinear(
            self.latent_dim,
            [qk_size, qk_size],
            bias=False,
            quant_config=quant_config,
            parallel_group=self.head_group,
            prefix=add_prefix("kda_qk_proj", prefix),
        )
        self.v_proj = ColumnParallelLinear(
            self.hidden_size,
            v_size,
            bias=False,
            quant_config=quant_config,
            parallel_group=self.head_group,
            prefix=add_prefix("v_proj", prefix),
        )
        self.g_proj = ColumnParallelLinear(
            self.latent_dim,
            v_size,
            bias=False,
            quant_config=quant_config,
            parallel_group=self.head_group,
            prefix=add_prefix("g_proj", prefix),
        )
        # Unquantized control projections (listed in config.json ignore)
        self.f_a_proj = ReplicatedLinear(
            self.latent_dim,
            self.head_k_dim,
            bias=False,
            quant_config=None,
            prefix=add_prefix("f_a_proj", prefix),
        )
        self.f_b_proj = ColumnParallelLinear(
            self.head_k_dim,
            qk_size,
            bias=False,
            quant_config=None,
            parallel_group=self.head_group,
            prefix=add_prefix("f_b_proj", prefix),
        )
        self.b_proj = ColumnParallelLinear(
            self.latent_dim,
            self.num_heads,
            bias=False,
            quant_config=None,
            parallel_group=self.head_group,
            prefix=add_prefix("b_proj", prefix),
        )

        self.dt_bias = nn.Parameter(
            torch.empty(divide(qk_size, self.head_tp_size), dtype=torch.float32)
        )
        set_weight_attrs(
            self.dt_bias,
            {"weight_loader": sharded_weight_loader(0, parallel_group=self.head_group)},
        )

        self.qkv_conv1d = MergedColumnParallelLinear(
            input_size=self.conv_size,
            output_sizes=[qk_size, qk_size, v_size],
            bias=False,
            params_dtype=torch.float32,
            quant_config=None,
            parallel_group=self.head_group,
            prefix=add_prefix("qkv_conv1d", prefix),
        )
        self.qkv_conv1d.weight.data = self.qkv_conv1d.weight.data.unsqueeze(1)

        self.A_log = nn.Parameter(
            torch.empty(1, 1, self.local_num_heads, 1, dtype=torch.float32)
        )

        def _a_log_weight_loader(
            param: torch.Tensor, loaded_weight: torch.Tensor
        ) -> None:
            tp_rank = self.head_tp_rank
            shard_size = param.data.shape[2]
            start_idx = tp_rank * shard_size
            if loaded_weight.dim() == 4:
                loaded_weight = loaded_weight.view(loaded_weight.shape[2])
            loaded_weight = loaded_weight.narrow(0, start_idx, shard_size)
            param.data.copy_(loaded_weight.view(param.data.shape))

        set_weight_attrs(self.A_log, {"weight_loader": _a_log_weight_loader})

        self.o_norm = FusedRMSNormGated(
            self.head_v_dim, eps=config.rms_norm_eps, activation="sigmoid"
        )
        # Checkpoint stores o_norm.weight in float32
        self.o_norm.weight = nn.Parameter(self.o_norm.weight.float())

        self.o_proj = RowParallelLinear(
            v_size,
            self.hidden_size,
            bias=False,
            reduce_results=True,
            quant_config=quant_config,
            parallel_group=self.head_group,
            prefix=add_prefix("o_proj", prefix),
        )

        conv_weights = self.qkv_conv1d.weight.squeeze(1)
        self.attn = RadixLinearAttention(
            layer_id=self.layer_idx,
            num_q_heads=self.local_num_heads,
            num_k_heads=self.local_num_heads,
            num_v_heads=self.local_num_heads,
            head_q_dim=self.head_k_dim,
            head_k_dim=self.head_k_dim,
            head_v_dim=self.head_v_dim,
            conv_weights=conv_weights,
            bias=None,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
        )
        self.attn.lower_bound = kda.get("gate_lower_bound", None)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        if hidden_states.shape[0] == 0:
            return hidden_states
        c, _ = self.c_proj(hidden_states)
        latent = self.latent_norm(self.latent_act(c))
        qk, _ = self.kda_qk_proj(latent)
        v, _ = self.v_proj(hidden_states)
        mixed_qkv = torch.cat((qk, v), dim=-1)
        g_proj_states, _ = self.g_proj(latent)
        f_a, _ = self.f_a_proj(latent)
        forget_gate, _ = self.f_b_proj(f_a)
        beta, _ = self.b_proj(latent)

        if not forward_batch.logical_forward_mode.is_decode():
            # Keep 3D [1, T, H*K] so both upstream KDAAttnBackend and hcu_sglang
            # _hcu_forward_extend (flat_gate = a.ndim != 4 -> beta_is_raw=True)
            # reshape to [1, T, H, K] and apply sigmoid(beta).
            forget_gate = forget_gate.unsqueeze(0)
        beta = beta.unsqueeze(0)

        core_attn_out = self.attn(
            forward_batch,
            mixed_qkv=mixed_qkv,
            a=forget_gate,
            b=beta,
        )
        norm_gate = g_proj_states.unflatten(-1, (-1, self.head_v_dim)).unsqueeze(0)
        if _use_exact_rms_norm_gated():
            # Opt-in exact FP32 fallback (HCU_KIMI32_FUSED_RMS_NORM_GATED=0).
            x_f = core_attn_out.float()
            x_norm = x_f * torch.rsqrt(
                x_f.pow(2).mean(dim=-1, keepdim=True) + self.o_norm.eps
            )
            x_norm = x_norm * self.o_norm.weight.float()
            core_attn_out = (x_norm * torch.sigmoid(norm_gate.float())).to(hidden_states.dtype)
        else:
            core_attn_out = self.o_norm(
                core_attn_out, norm_gate.to(core_attn_out.dtype)
            ).to(hidden_states.dtype)
        core_attn_out = core_attn_out.squeeze(0).flatten(-2)
        out, _ = self.o_proj(core_attn_out)
        return out


class KimiK32FlashDecoderLayer(nn.Module):
    def __init__(
        self,
        config: KimiK32FlashTextConfig,
        layer_idx: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_kda = config.is_kda_layer(layer_idx)
        if self.is_kda:
            self.self_attn = KimiK32FlashDeltaAttention(
                config,
                layer_idx,
                quant_config=quant_config,
                prefix=add_prefix("self_attn", prefix),
            )
        elif get_disagg().disaggregation_mode == "decode" and get_parallel().attn_tp_size == 1:
            from .moba import KimiK32DecodeMoBA

            self.self_attn = KimiK32DecodeMoBA(
                config, layer_idx, quant_config, add_prefix("self_attn", prefix)
            )
        else:
            self.self_attn = KimiK32FlashAttention(
                config,
                layer_idx,
                quant_config=quant_config,
                prefix=add_prefix("self_attn", prefix),
            )
        self.block_sparse_moe = KimiK32FlashMoE(
            config,
            layer_idx,
            quant_config=quant_config,
            prefix=add_prefix("block_sparse_moe", prefix),
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.self_attention_res_norm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.mlp_res_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attention_res_proj = ReplicatedLinear(
            config.hidden_size, 1, bias=False, quant_config=None
        )
        self.mlp_res_proj = ReplicatedLinear(
            config.hidden_size, 1, bias=False, quant_config=None
        )
        self.attn_res_block_size = config.attn_res_block_size
        self.starts_block = layer_idx % self.attn_res_block_size == 0
        self.block_index = layer_idx // self.attn_res_block_size
        self.previous_blocks = _cdiv(layer_idx, self.attn_res_block_size)

    def forward(
        self,
        positions: torch.Tensor,
        prefix_sum: torch.Tensor,
        blocks: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        x = _attn_res(
            prefix_sum,
            blocks,
            self.self_attention_res_norm,
            self.self_attention_res_proj,
            self.input_layernorm,
            num_blocks=self.previous_blocks,
            block_write_idx=self.block_index if self.starts_block else -1,
        )
        x = self.self_attn(positions, x, forward_batch)
        prefix_sum = x if self.starts_block else prefix_sum + x
        x = _attn_res(
            prefix_sum,
            blocks,
            self.mlp_res_norm,
            self.mlp_res_proj,
            self.post_attention_layernorm,
            num_blocks=self.previous_blocks + int(self.starts_block),
            block_write_idx=-1,
        )
        x = self.block_sparse_moe(x)
        return prefix_sum + x


class KimiK32FlashTextModel(nn.Module):
    def __init__(
        self,
        config: KimiK32FlashTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config
        self.start_layer = 0
        self.end_layer = config.num_hidden_layers
        # Under DP attention each rank owns its local tokens: replicate the
        # embedding table per DP rank (attn_tp_size == 1) rather than sharding
        # the vocab across the full TP group. TP8 without DP keeps enable_tp.
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            enable_tp=not is_dp_attention_enabled(),
        )
        self.num_blocks = _cdiv(config.num_hidden_layers, config.attn_res_block_size)
        self.layers = nn.ModuleList(
            [
                KimiK32FlashDecoderLayer(
                    config,
                    i,
                    quant_config=quant_config,
                    prefix=add_prefix(f"layers.{i}", prefix),
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.output_attn_res_norm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.output_attn_res_proj = ReplicatedLinear(
            config.hidden_size, 1, bias=False, quant_config=None
        )
        self.capture_aux_hidden_states: bool = False
        self.layers_to_capture: List[int] = []
        self.eagle3_attn_res_recombine_last: bool = True

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ):
        x = self.embed_tokens(input_ids) if input_embeds is None else input_embeds
        blocks = x.new_empty((x.size(0), self.num_blocks, x.size(1)))
        capture_aux = self.capture_aux_hidden_states and bool(self.layers_to_capture)
        aux_hidden_states: List[torch.Tensor] = []
        capture_set = set(self.layers_to_capture) if capture_aux else None

        for idx, layer in enumerate(self.layers):
            x = layer(positions, x, blocks, forward_batch)
            if capture_set is not None and idx in capture_set:
                aux_hidden_states.append(x)

        if not capture_aux:
            x = _attn_res(
                x,
                blocks,
                self.output_attn_res_norm,
                self.output_attn_res_proj,
                self.norm,
                num_blocks=self.num_blocks,
                block_write_idx=-1,
            )
            return x

        # Compute pre-norm AttnRes recombination first so eagle3_attn_res_recombine_last
        # captures the exact un-normalized output_attn_res state (matching upstream vLLM).
        x_recombined = _attn_res(
            x,
            blocks,
            self.output_attn_res_norm,
            self.output_attn_res_proj,
            None,
            num_blocks=self.num_blocks,
            block_write_idx=-1,
        )
        if (
            self.eagle3_attn_res_recombine_last
            and self.layers_to_capture[-1] == len(self.layers) - 1
            and aux_hidden_states
        ):
            aux_hidden_states[-1] = x_recombined
        x = self.norm(x_recombined)
        return x, aux_hidden_states


class KimiK32FlashForCausalLM(nn.Module):
    packed_modules_mapping = {
        "gate_up_proj": ["gate_proj", "up_proj"],
        "kda_qk_proj": ["q_proj", "k_proj"],
        "qkv_conv1d": ["q_conv1d", "k_conv1d", "v_conv1d"],
    }

    def __init__(
        self,
        config: KimiK32FlashTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config
        self.quant_config = quant_config
        self.model = KimiK32FlashTextModel(
            config, quant_config=quant_config, prefix=add_prefix("model", prefix)
        )
        # Match the upstream DP-attention convention: the lm_head stays
        # vocab-parallel by default and follows --enable-dp-lm-head (the
        # LogitsProcessor switches to use_attn_tp_group in lockstep). Vocab
        # 163840 x 4352 bf16 is ~1.4 GB, so DP8EP8 launches may want
        # --enable-dp-lm-head to avoid replicating it on every DP rank.
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=None,
            use_attn_tp_group=bool(
                getattr(get_server_args(), "enable_dp_lm_head", False)
            ),
            prefix=add_prefix("lm_head", prefix),
        )
        self.logits_processor = LogitsProcessor(config)
        self.capture_aux_hidden_states = False

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def get_embed_and_head(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.model.embed_tokens.weight, self.lm_head.weight

    def set_embed(self, embed: torch.Tensor) -> None:
        self.model.embed_tokens.weight = embed

    def set_embed_and_head(self, embed: torch.Tensor, head: torch.Tensor) -> None:
        self.model.embed_tokens.weight = embed
        self.lm_head.weight = head

    def set_eagle3_layers_to_capture(
        self, layer_ids: Optional[List[int]] = None
    ) -> None:
        if layer_ids is None:
            eagle_cfg = getattr(self.config, "eagle_config", None) or {}
            layer_ids = list(
                eagle_cfg.get("eagle_aux_hidden_state_layer_ids")
                or [7, 23, self.config.num_hidden_layers - 1]
            )
        else:
            layer_ids = list(layer_ids)
        eagle_cfg = getattr(self.config, "eagle_config", None) or {}
        recombine_last = bool(eagle_cfg.get("eagle3_attn_res_recombine_last", True))
        self.capture_aux_hidden_states = True
        self.model.capture_aux_hidden_states = True
        self.model.layers_to_capture = layer_ids
        self.model.eagle3_attn_res_recombine_last = recombine_last
        if get_tensor_model_parallel_rank() == 0:
            logger.info(
                "KimiK32Flash EAGLE3 aux capture enabled: layers=%s, recombine_last=%s",
                layer_ids,
                recombine_last,
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ):
        aux_hidden_states = None
        if self.capture_aux_hidden_states:
            hidden_states, aux_hidden_states = self.model(
                input_ids, positions, forward_batch, input_embeds
            )
        else:
            hidden_states = self.model(
                input_ids, positions, forward_batch, input_embeds
            )
        res = self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch, aux_hidden_states
        )
        return res

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            (".gate_up_proj.", ".gate_proj.", 0),
            (".gate_up_proj.", ".up_proj.", 1),
            (".kda_qk_proj.", ".q_proj.", 0),
            (".kda_qk_proj.", ".k_proj.", 1),
            (".qkv_conv1d.", ".q_conv1d.", 0),
            (".qkv_conv1d.", ".k_conv1d.", 1),
            (".qkv_conv1d.", ".v_conv1d.", 2),
        ]
        expert_params_mapping = FusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="w1",
            ckpt_down_proj_name="w2",
            ckpt_up_proj_name="w3",
            num_experts=self.config.num_experts,
        )
        params_dict = dict(self.named_parameters(remove_duplicate=False))
        loaded_params: set[str] = set()

        for name, loaded_weight in weights:
            if ".experts." in name:
                matched = False
                for (
                    param_name,
                    weight_name,
                    expert_id,
                    shard_id,
                ) in expert_params_mapping:
                    if weight_name not in name:
                        continue
                    mapped = name.replace(weight_name, param_name)
                    if mapped not in params_dict:
                        continue
                    param = params_dict[mapped]
                    weight_loader = param.weight_loader
                    weight_loader(
                        param,
                        loaded_weight,
                        mapped,
                        shard_id=shard_id,
                        expert_id=expert_id,
                    )
                    loaded_params.add(mapped)
                    matched = True
                    break
                if not matched:
                    logger.warning("Unmapped expert weight: %s", name)
                continue

            stacked = False
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                mapped = name.replace(weight_name, param_name)
                if mapped not in params_dict:
                    continue
                param = params_dict[mapped]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                loaded_params.add(mapped)
                stacked = True
                break
            if stacked:
                continue

            if name not in params_dict:
                logger.warning("Unmapped text weight: %s", name)
                continue
            param = params_dict[name]
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            weight_loader(param, loaded_weight)
            loaded_params.add(name)

        self._prepare_router_caches()

        missing = sorted(set(params_dict.keys()) - loaded_params)
        if get_tensor_model_parallel_rank() == 0:
            logger.info("KimiK32Flash load_weights: loaded=%d total=%d missing=%d sample_missing=%s",
                        len(loaded_params), len(params_dict), len(missing), missing[:20])
        return loaded_params

    def _prepare_router_caches(self) -> None:
        cached = 0
        for module in self.modules():
            if isinstance(module, KimiK32FlashGate):
                module.cache_fp32_weight()
                cached += 1
        if get_tensor_model_parallel_rank() == 0:
            logger.info("KimiK32Flash cached fp32 router weights: %d gates", cached)


class KimiK32FlashForConditionalGeneration(nn.Module):
    packed_modules_mapping = KimiK32FlashForCausalLM.packed_modules_mapping
    encoder_media_processor_config = (
        KimiK3ForConditionalGeneration.encoder_media_processor_config
    )
    encoder_only_safetensors_weight_prefixes = ("vision_tower.", "mm_projector.")

    def __init__(
        self,
        config: KimiK32FlashConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        **kwargs,
    ):
        super().__init__()
        self.config = config
        self.quant_config = quant_config
        self.use_data_parallel = True
        self._skip_vision = getattr(config, "language_only", False) or getattr(
            config, "language_model_only", False
        )
        if not self._skip_vision:
            self.vision_tower = KimiK3VisionTower(config.vision_config)
            self.mm_projector = KimiK3MultiModalProjector(config.vision_config)
        else:
            self.vision_tower = None
            self.mm_projector = None

        self.language_model = None
        if not getattr(config, "encoder_only", False):
            self.language_model = KimiK32FlashForCausalLM(
                config.text_config,
                quant_config=quant_config,
                prefix=add_prefix("language_model", prefix),
            )

    @property
    def model(self):
        return self.language_model

    def __setattr__(self, name, value):
        if name == "model":
            return
        super().__setattr__(name, value)

    def get_image_feature(self, items):
        return KimiK3ForConditionalGeneration.get_image_feature(self, items)

    def pad_input_ids(self, input_ids: array, mm_inputs: MultimodalInputs) -> array:
        return pad_mm_tokens(input_ids, mm_inputs)

    @property
    def start_layer(self) -> int:
        return 0

    @property
    def end_layer(self) -> int:
        return self.config.text_config.num_hidden_layers

    @property
    def lm_head(self):
        return self.language_model.lm_head

    def get_input_embeddings(self) -> nn.Module:
        return self.language_model.get_input_embeddings()

    def get_embed_and_head(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.language_model.get_embed_and_head()

    def set_embed(self, embed: torch.Tensor) -> None:
        self.language_model.set_embed(embed)

    def set_embed_and_head(self, embed: torch.Tensor, head: torch.Tensor) -> None:
        self.language_model.set_embed_and_head(embed, head)

    def set_eagle3_layers_to_capture(
        self, layer_ids: Optional[List[int]] = None
    ) -> None:
        self.language_model.set_eagle3_layers_to_capture(layer_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        get_embedding: bool = False,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ):
        return general_mm_embed_routine(
            input_ids=input_ids,
            forward_batch=forward_batch,
            language_model=self.language_model,
            data_embedding_funcs={
                Modality.IMAGE: self.get_image_feature,
            },
            positions=positions,
            pp_proxy_tensors=pp_proxy_tensors,
        )

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        vision_params = (
            None
            if self._skip_vision
            else dict(self.named_parameters(remove_duplicate=False))
        )

        def stream_language_weights():
            for name, loaded_weight in weights:
                if name.startswith("vision_tower.") or name.startswith("mm_projector."):
                    if vision_params is None:
                        continue
                    if name not in vision_params:
                        logger.warning("Unmapped vision weight: %s", name)
                        continue
                    param = vision_params[name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)
                    continue
                if name.startswith("language_model."):
                    yield name[len("language_model.") :], loaded_weight
                else:
                    yield name, loaded_weight

        if self.language_model is not None:
            self.language_model.load_weights(stream_language_weights())
        else:
            for _ in stream_language_weights():
                pass
