# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import os

import torch
from torch import nn
from torch.nn import functional as F

from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
from sglang.srt.models.kimi_k3 import KimiK3ForConditionalGeneration, KimiK3LinearForCausalLM, KimiK3MoE
from sglang.srt.models.kimi_k3_vl import KimiK3MultiModalProjector, KimiK3VisionTower
from sglang.srt.runtime_context import get_memory, get_parallel, get_spec

from hcu_sglang.layers.quantization.aiter_act_quant import k32_prefill

from . import AUX_LAYERS, validate_spec
from .kda import KimiK32DeltaAttention
from .layout import kda_reduce_parts
from .moba import KimiK32MoBA
from .serving import benchmark_mode, fast_prefill
from .weights import load_checkpoint


def _validate_runtime():
    parallel = get_parallel()
    if any(size != 1 for size in (
        parallel.attn_cp_size, parallel.attn_dcp_size, parallel.moe_dp_size,
    )):
        raise ValueError("K3.2 requires a common token layout for attention and MoE")
    if parallel.attn_dp_size > 1:
        if (parallel.attn_dp_size != 2 or parallel.tp_size not in (4, 8)
                or parallel.pp_size != 1 or not parallel.enable_dp_lm_head):
            raise ValueError("K3.2 DP prefill requires two attention groups and a DP language head")
        if os.getenv("HCU_K32_PIPELINE_KDA") == "1":
            raise ValueError("K3.2 attention DP requires whole KDA reductions")
    if parallel.pp_size > 1 or parallel.moe_ep_size > 1 or parallel.attn_dp_size > 1:
        if not fast_prefill() or os.getenv("SGLANG_W4A8_TPMOE_BACKEND") != "aiter":
            raise ValueError("K3.2 PP, DP and EP require AITER fast benchmark prefill")
        if parallel.pp_size > 1 and (parallel.pp_size != 2 or parallel.tp_size not in (2, 4, 8)
                                    or parallel.moe_ep_size != 1):
            raise ValueError("K3.2 pipeline prefill requires PP2 with TP2, TP4 or TP8 and EP1")
        if parallel.moe_ep_size not in (1, 2) or parallel.tp_size not in (2, 4, 8):
            raise ValueError("K3.2 supports up to two expert groups")
    if get_memory().enable_unified_memory:
        raise ValueError("K3.2 eager MoBA requires a non-unified KV pool")
    if benchmark_mode() == "prefill":
        if get_spec().speculative_algorithm:
            raise ValueError("Prefill benchmarks must run without speculative decoding")
    else:
        validate_spec(get_spec())


def _mix(x, blocks, score_norm, proj, eps, output_norm=None):
    if blocks and fast_prefill():
        from .prefill import mix

        return mix(x, blocks, score_norm.weight, proj.weight, eps,
                   None if output_norm is None else output_norm.weight)
    if blocks:
        values = torch.stack([*blocks, x], dim=1).float()
        inverse = torch.rsqrt(values.square().mean(dim=-1) + eps)
        weights = score_norm.weight.float() * proj.weight.float()
        logits = (values * weights).sum(dim=-1) * inverse
        result = (logits.softmax(dim=1).unsqueeze(-1) * values).sum(dim=1)
    else:
        result = x.float()
    if output_norm is not None:
        result = F.rms_norm(result, (result.size(-1),), output_norm.weight.float(), eps)
    return result.to(x.dtype)


class KimiK32MoE(KimiK3MoE):
    def __init__(self, config, layer_id, quant_config, prefix):
        super().__init__(config, quant_config=quant_config, prefix=prefix, layer_idx=layer_id)
        self.k = config.num_experts_per_token
        self.benchmark = benchmark_mode()
        self.bf16_router = os.getenv("HCU_K32_BF16_ROUTER", "0") == "1"
        self.hip_routing = fast_prefill() and os.getenv("HCU_K32_HIP_ROUTING") == "1"
        self.shared_group = None
        self.reuse_quant = fast_prefill() and os.getenv("HCU_K32_REUSE_QUANT", "1") == "1"
        self.generator = None
        if self._ep_a2a or self._shared_experts_tp1 or self.routed_scaling_factor != 1:
            raise ValueError("K3.2 expects collective expert reduction and unit routing scale")

    def forward(self, x, *, prefill=False, residual=None, input_quant_args=None):
        large = prefill and x.size(0) >= 1024
        work = None
        codes = input_quant_args
        if large and self.shared_group is not None:
            ffn = self.shared_experts
            if self.reuse_quant and codes is None:
                from .prefill import shared_quant

                codes = shared_quant(x, ffn.gate_up_proj, self.routed_expert_down_proj)
            if codes is None:
                shared = ffn(x)
            else:
                gate = ffn.gate_up_proj
                up = gate.quant_method.apply(gate, x, input_quant_args=codes)
                shared = ffn.down_proj(ffn.act_fn(up))[0]
            work = torch.distributed.all_reduce(
                shared, group=self.shared_group, async_op=True
            )
        if large and self.bf16_router and x.dtype == self.gate.weight.dtype == torch.bfloat16:
            logits = torch.mm(x, self.gate.weight.t(), out_dtype=torch.float32)
        else:
            logits = F.linear(x.float(), self.gate.weight.float())
        route = None
        if self.benchmark:
            if self.generator is None:
                self.generator = torch.Generator(device=x.device).manual_seed(3200 + self.layer_idx)
            ranking = torch.rand(logits.shape, device=x.device, generator=self.generator)
            if large and self.hip_routing:
                from .routing import select_random

                route = select_random(ranking, logits, self.k, from_logits=True)
        if route is None:
            scores = logits.sigmoid()
            if not self.benchmark:
                ranking = scores + self.gate.e_score_correction_bias
            ids = ranking.topk(self.k, dim=-1).indices
            selected = scores.gather(1, ids)
            weights = selected / selected.sum(dim=-1, keepdim=True).clamp_min(1e-20)
            ids = ids.int()
        else:
            ids, weights = route
        routing = StandardTopKOutput(weights, ids, logits)
        proj = self.routed_expert_down_proj
        latent = (proj(x)[0] if codes is None
                  else proj.quant_method.apply(proj, x, input_quant_args=codes))
        partial = self.experts(latent, routing)
        if work is not None:
            work.wait()
        routed = self._reduce_latent(partial)
        if work is None:
            shared = self.shared_experts(x)
            if self.tp_size > 1:
                shared = self._reduce_shared(shared)
        out = self.routed_expert_up_proj(routed)[0]
        if residual is not None:
            from .prefill import add_residual

            return add_residual(residual, shared, out)
        return shared + out


class DecoderLayer(nn.Module):
    def __init__(self, config, index, quant_config):
        super().__init__()
        prefix = f"language_model.model.layers.{index}"
        attention = KimiK32DeltaAttention if config.is_kda_layer(index) else KimiK32MoBA
        self.self_attn = attention(config, index, quant_config, f"{prefix}.self_attn")
        self.block_sparse_moe = KimiK32MoE(config, index, quant_config, f"{prefix}.block_sparse_moe")
        self.moe_graph = None
        self.dp_attention = get_parallel().attn_dp_size > 1
        self.fuse_residual = fast_prefill() and os.getenv("HCU_K32_FUSE_RESIDUAL") == "1"
        self.fuse_mix = (
            fast_prefill() and self.block_sparse_moe.reuse_quant
            and os.getenv("HCU_K32_FUSE_MIX_QUANT", "1") == "1"
            and get_parallel().tp_size in (2, 4, 8)
            and getattr(torch.cuda.get_device_properties(torch.cuda.current_device()),
                        "gcnArchName", "").startswith("gfx936")
        )
        self.pipeline_kda = (
            attention is KimiK32DeltaAttention and fast_prefill()
            and os.getenv("HCU_K32_PIPELINE_KDA") == "1"
        )
        self.starts_block = index % config.attn_res_block_size == 0
        self.eps = config.rms_norm_eps
        h = config.hidden_size
        self.self_attention_res_norm = RMSNorm(h, eps=self.eps)
        self.self_attention_res_proj = nn.Linear(h, 1, bias=False)
        self.input_layernorm = RMSNorm(h, eps=self.eps)
        self.mlp_res_norm = RMSNorm(h, eps=self.eps)
        self.mlp_res_proj = nn.Linear(h, 1, bias=False)
        self.post_attention_layernorm = RMSNorm(h, eps=self.eps)

    def _dp_moe(self, x, residual, batch):
        from sglang.srt.layers.dp_attention import (
            dp_gather_replicate, dp_scatter, get_global_dp_buffer,
        )

        gathered = get_global_dp_buffer(get_parallel().tp_group)
        dp_gather_replicate(gathered, x, batch)
        combined = self.block_sparse_moe(gathered, prefill=True)
        local = torch.empty_like(x)
        dp_scatter(local, combined, batch)
        return residual + local

    def forward(self, x, blocks, batch):
        if self.dp_attention and x.size(0) == 0:
            return self._dp_moe(x, x, batch)
        prefill = batch.forward_mode.is_extend_without_speculative()
        moe = self.block_sparse_moe
        group = moe.shared_group
        parts = kda_reduce_parts(x.size(0)) if self.pipeline_kda and prefill and group is not None else 1
        fuse = (self.fuse_mix and prefill and parts == 1 and 8000 <= x.size(0) <= 32768
                and x.size(1) == 4352 and not torch.cuda.is_current_stream_capturing())
        if fuse:
            from .prefill import can_share_quant, mix_quant

        attn = self.self_attn
        attn_codes = None
        if (fuse and blocks and isinstance(attn, KimiK32DeltaAttention) and attn.reuse_quant
                and can_share_quant(x, attn.c_proj, attn.v_proj)):
            _, attn_codes = mix_quant(
                x, blocks, self.self_attention_res_norm.weight, self.self_attention_res_proj.weight,
                self.eps, self.input_layernorm.weight, keep_hidden=False,
            )
            attn_input = x
        else:
            attn_input = _mix(
                x, blocks, self.self_attention_res_norm, self.self_attention_res_proj,
                self.eps, self.input_layernorm,
            )
        moe_codes = None
        if parts > 1:
            from .prefill import reduce_and_mix

            y = attn(attn_input, batch, skip_all_reduce=True)
            x, moe_input = reduce_and_mix(
                x, y, blocks, self.mlp_res_norm.weight, self.mlp_res_proj.weight,
                self.eps, self.post_attention_layernorm.weight, group, parts, self.starts_block,
            )
        else:
            y = (attn(attn_input, batch, input_quant_args=attn_codes)
                 if attn_codes is not None else attn(attn_input, batch))
            if self.starts_block:
                blocks.append(x)
                x = y
            else:
                x = x + y
            if (fuse and not self.dp_attention and group is not None and blocks
                    and can_share_quant(x, moe.shared_experts.gate_up_proj, moe.routed_expert_down_proj)):
                moe_input, moe_codes = mix_quant(
                    x, blocks, self.mlp_res_norm.weight, self.mlp_res_proj.weight,
                    self.eps, self.post_attention_layernorm.weight, keep_hidden=True,
                )
            else:
                moe_input = _mix(
                    x, blocks, self.mlp_res_norm, self.mlp_res_proj, self.eps, self.post_attention_layernorm
                )
        if self.dp_attention:
            return self._dp_moe(moe_input, x, batch)
        if self.fuse_residual and prefill and x.size(0) >= 1024:
            if self.moe_graph is not None and batch.batch_size == 1 and x.size(0) == 4000:
                return self.moe_graph(self.block_sparse_moe, moe_input, x)
            return moe(moe_input, prefill=True, residual=x, input_quant_args=moe_codes)
        return x + moe(moe_input, prefill=prefill, input_quant_args=moe_codes)


class TextBody(nn.Module):
    def __init__(self, config, quant_config):
        super().__init__()
        h = config.hidden_size
        self.eps = config.rms_norm_eps
        self.pp_group = get_parallel().pp_group
        self.block_size = config.attn_res_block_size
        if self.pp_group.world_size > 1:
            from sglang.srt.distributed.utils import get_pp_indices

            self.start_layer, self.end_layer = get_pp_indices(
                config.num_hidden_layers, self.pp_group.rank_in_group, self.pp_group.world_size,
            )
        else:
            self.start_layer, self.end_layer = 0, config.num_hidden_layers
        if self.pp_group.is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size, h, use_attn_tp_group=get_parallel().attn_dp_size > 1,
            )
        else:
            self.embed_tokens = nn.Identity()
        self.layers = nn.ModuleList(
            DecoderLayer(config, i, quant_config) if self.start_layer <= i < self.end_layer else nn.Identity()
            for i in range(config.num_hidden_layers)
        )
        if self.pp_group.is_last_rank:
            self.output_attn_res_norm = RMSNorm(h, eps=self.eps)
            self.output_attn_res_proj = nn.Linear(h, 1, bias=False)
            self.norm = RMSNorm(h, eps=self.eps)
        self.capture = ()
        self.seen_prefills = set()
        self.prefill_graph = None
        if (fast_prefill() and self.pp_group.world_size == 1 and get_parallel().attn_dp_size == 1
                and os.getenv("HCU_K32_PREFILL_GRAPH") == "1"):
            from .prefill_graph import ShortPrefillGraph

            self.prefill_graph = ShortPrefillGraph()
        if os.getenv("HCU_K32_OVERLAP_SHARED") == "1" and get_parallel().tp_size in (2, 4, 8):
            dist = torch.distributed
            options = dist.ProcessGroupNCCL.Options()
            options.is_high_priority_stream = True
            group = dist.new_group(
                ranks=dist.get_process_group_ranks(get_parallel().tp_group.device_group),
                backend="nccl", pg_options=options, use_local_synchronization=True,
            )
            for index in range(self.start_layer, self.end_layer):
                self.layers[index].block_sparse_moe.shared_group = group
            if (os.getenv("HCU_K32_MOE_GRAPH") == "1" and get_parallel().tp_size == 8
                    and self.pp_group.world_size == 1 and get_parallel().attn_dp_size == 1
                    and self.layers[0].fuse_residual and self.layers[0].block_sparse_moe.hip_routing):
                from .prefill_graph import MoEPrefillGraph

                graph = MoEPrefillGraph()
                for layer in self.layers:
                    layer.moe_graph = graph

    def forward(self, input_ids, positions, forward_batch, embeds=None, pp_proxy_tensors=None):
        if self.prefill_graph is not None and not self.capture and pp_proxy_tensors is None:
            return self.prefill_graph(self, input_ids, positions, forward_batch, embeds)
        return self._forward_layers(input_ids, positions, forward_batch, embeds, pp_proxy_tensors)

    def _forward_layers(self, input_ids, positions, forward_batch, embeds, pp_proxy_tensors=None):
        if self.pp_group.is_first_rank:
            x = self.embed_tokens(input_ids) if embeds is None else embeds
            blocks = []
        else:
            x = pp_proxy_tensors["hidden_states"]
            count = (self.start_layer + self.block_size - 1) // self.block_size
            blocks = [pp_proxy_tensors[f"attn_res_{i}"] for i in range(count)]
        if benchmark_mode() == "prefill" and forward_batch.forward_mode.is_extend_without_speculative():
            widths = forward_batch.extend_seq_lens_cpu
            if widths is None or sum(widths) != x.size(0):
                raise ValueError("Prefill hidden rows must match the uncached input size")
            if get_parallel().tp_group.rank_in_group == 0:
                shape = tuple(forward_batch.extend_prefix_lens_cpu), tuple(widths)
                if shape not in self.seen_prefills:
                    import logging

                    logging.getLogger(__name__).info(
                        "K3.2 prefill prefix=%s suffix=%s rows=%s fast=%s",
                        *shape, x.size(0), fast_prefill(),
                    )
                    self.seen_prefills.add(shape)
        aux = []
        with k32_prefill(get_parallel().attn_dp_size > 1 or forward_batch.forward_mode.is_extend_without_speculative()):
            for index in range(self.start_layer, self.end_layer):
                x = self.layers[index](x, blocks, forward_batch)
                if index in self.capture:
                    aux.append(x)
        if not self.pp_group.is_last_rank:
            from sglang.srt.model_executor.forward_batch_info import PPProxyTensors

            tensors = {"hidden_states": x}
            tensors.update({f"attn_res_{i}": block for i, block in enumerate(blocks)})
            return PPProxyTensors(tensors)
        x = _mix(x, blocks, self.output_attn_res_norm, self.output_attn_res_proj, self.eps)
        if not self.capture:
            return self.norm(x)
        aux[-1] = x
        return self.norm(x), aux


class TextLM(KimiK3LinearForCausalLM):
    def __init__(self, config, quant_config):
        nn.Module.__init__(self)
        self.config = config
        self.model = TextBody(config, quant_config)
        self.start_layer, self.end_layer = self.model.start_layer, self.model.end_layer
        self.pp_group = get_parallel().pp_group
        if self.pp_group.is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size, config.hidden_size, use_attn_tp_group=get_parallel().enable_dp_lm_head,
            )
        else:
            self.lm_head = nn.Identity()
        self.logits_processor = LogitsProcessor(config=config)
        self.capture_aux_hidden_states = False

    def get_aux_hidden_states_width(self):
        return len(self.model.capture) * self.config.hidden_size

    def get_pp_proxy_dspark_hidden_size(self):
        return 0


class KimiK32FlashForConditionalGeneration(KimiK3ForConditionalGeneration):
    hf_to_sglang_mapper = None
    packed_modules_mapping = {
        "gate_up_proj": ["gate_proj", "up_proj"],
        "qkv_conv1d": ["q_conv1d", "k_conv1d", "v_conv1d"],
    }

    def __init__(self, config, quant_config=None, prefix="", **kwargs):
        nn.Module.__init__(self)
        self.config = config
        self.quant_config = quant_config
        self.use_data_parallel = True
        if not config.encoder_only:
            _validate_runtime()
            if not getattr(quant_config, "supports_kimi_k3_quantized_latent_projections", False):
                raise ValueError("K3.2 W4A8 requires quantization slimquant_w4a8_marlin")
            self.language_model = TextLM(config.text_config, quant_config)
        else:
            self.language_model = None
        self._skip_vision = config.language_only or config.language_model_only
        if not self._skip_vision:
            self.vision_tower = KimiK3VisionTower(config.vision_config)
            self.mm_projector = KimiK3MultiModalProjector(config.vision_config)
        else:
            self.vision_tower = self.mm_projector = None

    def set_eagle3_layers_to_capture(self, layer_ids=None):
        layers = AUX_LAYERS if layer_ids is None else tuple(layer_ids)
        if layers != AUX_LAYERS or layers[-1] != self.language_model.end_layer - 1:
            raise ValueError(f"K3.2 Eagle3 requires layer outputs {AUX_LAYERS}")
        self.language_model.model.capture = layers
        self.language_model.capture_aux_hidden_states = True

    def get_embed_and_head(self):
        return self.get_input_embeddings().weight, self.lm_head.weight

    def load_weights(self, weights):
        load_checkpoint(self, weights, self.config)

    def post_load_weights(self):
        pass
