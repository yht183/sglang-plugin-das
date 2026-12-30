# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Canonical Eagle3 draft model for Kimi-K3.2-Flash (Layer 45 FullAttn/MoBA + Latent MoE).

Architecture (exact match to upstream vLLM Kimi-K3.2-Flash Eagle3):
  - Input target aux hidden states from layers [7, 23, 44] (with layer 44
    replaced by the pre-norm output_attn_res recombined hidden state when
    eagle3_attn_res_recombine_last=True), concatenated to [N, 3 * 4352].
  - eagle3_fc: Linear(3*H -> H, bias=False) combines the 3 aux hidden states
    on draft_extend; skipped on subsequent autoregressive draft decode steps
    where hidden_states already has width H (fed back pre-norm residual).
  - pair = cat([hnorm(hidden_states), enorm(embeds)], dim=-1)  # hnorm FIRST!
  - x = eh_proj(pair)
  - x = x + self_attn(positions, input_layernorm(x), forward_batch)
  - x = x + block_sparse_moe(post_attention_layernorm(x))
  - hidden_states_to_logits = shared_head.norm(x)
  - returns (hidden_states_to_logits, [x])  # pre-norm residual x fed back!

Topology compatibility (DraftTPExecution.TARGET_LAYOUT):
  - DP8xEP8 (--tp-size 8 --attn-dp-size 8 --ep-size 8 --moe-a2a-backend none):
    Each DP rank owns all 32 MQA heads (1 shared KV head) and 72/576 W8A8
    routed experts; KimiK32FlashMoE runs dp all_gatherv + FusedMoE + reduce_scatterv.
  - TP8xEP8 (--tp-size 8 --ep-size 8) and TP8xEP1 (--tp-size 8 --ep-size 1):
    Matches target's exact TP8 / EP layout with FusedMoE all-reduce.
"""

from __future__ import annotations

import logging
import os
from typing import Iterable, Optional, Tuple

import torch
from torch import nn

from hcu_sglang.models.kimi_k32_flash.config import (
    KimiK32FlashConfig,
    KimiK32FlashTextConfig,
)
from hcu_sglang.models.kimi_k32_flash.model import (
    KimiK32FlashAttention,
    KimiK32FlashGate,
    KimiK32FlashMoE,
)
from sglang.srt.configs.draft_parallel import DraftParallelSpec, DraftTPExecution
from sglang.srt.distributed.parallel_state import get_tensor_model_parallel_rank
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.runtime_context import get_server_args

logger = logging.getLogger(__name__)


def _extract_text_config(config) -> KimiK32FlashTextConfig:
    if isinstance(config, KimiK32FlashTextConfig):
        return config
    tc = getattr(config, "text_config", None)
    if tc is not None:
        return tc
    return config


class KimiK32FlashDraftModel(nn.Module):
    """Single-layer Kimi-K3.2-Flash Eagle3 draft backbone (Layer 45)."""

    def __init__(
        self,
        config: KimiK32FlashTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        h = config.hidden_size
        eps = config.rms_norm_eps

        eagle_cfg = getattr(config, "eagle_config", None) or {}
        aux_ids = eagle_cfg.get("eagle_aux_hidden_state_layer_ids")
        self.num_aux_hidden_states = len(aux_ids) if aux_ids else 3

        # Match target's DP-attention embedding replication vs TP8 sharding.
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            h,
            enable_tp=not is_dp_attention_enabled(),
            prefix=add_prefix("embed_tokens", prefix),
        )
        # Protected BF16 projections (ignored by compressed-tensors W8A8 config).
        self.eagle3_fc = nn.Linear(self.num_aux_hidden_states * h, h, bias=False)
        self.hnorm = RMSNorm(h, eps=eps)
        self.enorm = RMSNorm(h, eps=eps)
        self.eh_proj = nn.Linear(2 * h, h, bias=False)
        self.input_layernorm = RMSNorm(h, eps=eps)

        # Draft has 1 KV layer (layer_idx=0) corresponding to checkpoint layer 45.
        self.self_attn = KimiK32FlashAttention(
            config,
            layer_idx=0,
            quant_config=quant_config,
            prefix=add_prefix("self_attn", prefix),
        )
        self.post_attention_layernorm = RMSNorm(h, eps=eps)

        # Always use native FusedMoE (W8A8 INT8) for the draft layer — NEVER the
        # target's W4A8 KimiMegaMoEExperts override!
        self.block_sparse_moe = KimiK32FlashMoE(
            config,
            layer_idx=0,
            quant_config=quant_config,
            prefix=add_prefix("block_sparse_moe", prefix),
            experts_cls=FusedMoE,
        )

        self.shared_head = nn.Module()
        self.shared_head.norm = RMSNorm(h, eps=eps)
        self.shared_head.head = ParallelLMHead(
            config.vocab_size,
            h,
            quant_config=None,
            use_attn_tp_group=bool(
                getattr(get_server_args(), "enable_dp_lm_head", False)
            ),
            prefix=add_prefix("shared_head.head", prefix),
        )

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, list[torch.Tensor]]:
        if input_embeds is None:
            embeds = forward_batch.mm_input_embeds
            if (
                forward_batch.forward_mode.is_extend()
                and forward_batch.contains_mm_inputs()
                and not forward_batch.forward_mode.is_draft_extend_v2()
            ):
                assert embeds is not None
                last_indices = (
                    forward_batch.extend_start_loc + forward_batch.extend_seq_lens - 1
                ).long()
                embeds[last_indices] = self.embed_tokens(input_ids[last_indices])
            if embeds is None:
                embeds = self.embed_tokens(input_ids)
        else:
            embeds = input_embeds

        hidden_states = forward_batch.spec_info.hidden_states
        if hidden_states.shape[-1] != embeds.shape[-1]:
            hidden_states = self.eagle3_fc(hidden_states)

        # Idle DP rank (m == 0): still participate in EP8 MoE collectives!
        if hidden_states.shape[0] == 0:
            self.block_sparse_moe(hidden_states)
            return hidden_states, [hidden_states]

        # Exact upstream order: hnorm(hidden_states) FIRST, enorm(embeds) SECOND.
        pair = torch.cat((self.hnorm(hidden_states), self.enorm(embeds)), dim=-1)
        x = self.eh_proj(pair)
        x = x + self.self_attn(positions, self.input_layernorm(x), forward_batch)
        x = x + self.block_sparse_moe(self.post_attention_layernorm(x))

        # Feed back pre-norm residual `x` to subsequent draft steps; apply
        # `shared_head.norm` only for logits computation.
        hidden_states_to_logits = self.shared_head.norm(x)
        return hidden_states_to_logits, [x]


class Eagle3KimiK32FlashForCausalLM(nn.Module):
    """SGLang EAGLE3 draft model for Kimi-K3.2-Flash (W8A8 / BF16)."""

    # Preserve target's DP-attention + EP8 (or TP8) topology for the MoE draft layer.
    draft_parallel_spec = DraftParallelSpec(tp_execution=DraftTPExecution.TARGET_LAYOUT)

    packed_modules_mapping = {
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    def __init__(
        self,
        config: KimiK32FlashConfig | KimiK32FlashTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        **kwargs,
    ) -> None:
        super().__init__()
        self.hf_config = config
        text_config = _extract_text_config(config)
        self.config = text_config
        self.quant_config = quant_config

        # Original target layer count (45) determines checkpoint weight prefix.
        self.orig_num_hidden_layers = int(
            getattr(text_config, "orig_num_hidden_layers", 45)
        )
        self.weight_prefix = f"language_model.model.layers.{self.orig_num_hidden_layers}."
        self._alt_weight_prefix = f"model.layers.{self.orig_num_hidden_layers}."

        # Use the checkpoint's layer-45 prefix so compressed-tensors ignore
        # patterns match identically whether anchored or stripped.
        layer_prefix = add_prefix(
            f"language_model.model.layers.{self.orig_num_hidden_layers}", prefix
        )
        self.model = KimiK32FlashDraftModel(
            text_config,
            quant_config=quant_config,
            prefix=layer_prefix,
        )
        self.lm_head = self.model.shared_head.head
        self.logits_processor = LogitsProcessor(text_config)

        self.capture_aux_hidden_states = True
        self.hot_token_id = None
        # Verified bitwise identical (max_diff=0.0) between k32-flash-draft-w8a8
        # and k32-flash-w4a8-v2; sharing with target frees ~1.6 GB HBM/GPU.
        # Set K32_DRAFT_OWN_EMBED_HEAD=1 to keep standalone draft embed/head.
        own_head = os.environ.get("K32_DRAFT_OWN_EMBED_HEAD", "0").strip().lower()
        self.load_lm_head_from_target = own_head not in ("1", "true", "yes", "on")

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def set_embed(self, embed: torch.Tensor) -> None:
        if not self.load_lm_head_from_target:
            return
        self.model.embed_tokens.weight = embed

    def set_embed_and_head(self, embed: torch.Tensor, head: torch.Tensor) -> None:
        if not self.load_lm_head_from_target:
            return
        self.model.embed_tokens.weight = embed
        if head is not None:
            self.lm_head.weight = head
            self.model.shared_head.head.weight = head

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ):
        hidden_states, aux_hidden_states = self.model(
            input_ids, positions, forward_batch, input_embeds
        )
        return self.logits_processor(
            input_ids,
            hidden_states,
            self.lm_head,
            forward_batch,
            aux_hidden_states,
        )

    def _prepare_router_caches(self) -> None:
        cached = 0
        for module in self.modules():
            if isinstance(module, KimiK32FlashGate):
                module.cache_fp32_weight()
                cached += 1
        if get_tensor_model_parallel_rank() == 0:
            logger.info(
                "Eagle3KimiK32Flash cached fp32 router weights: %d gates", cached
            )

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        stacked_params_mapping = [
            (".gate_up_proj.", ".gate_proj.", 0),
            (".gate_up_proj.", ".up_proj.", 1),
        ]
        expert_params_mapping = FusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="w1",
            ckpt_down_proj_name="w2",
            ckpt_up_proj_name="w3",
            num_experts=self.config.num_experts,
        )
        params_dict = dict(self.named_parameters(remove_duplicate=False))
        loaded_params: set[str] = set()

        for raw_name, loaded_weight in weights:
            if raw_name.startswith(self.weight_prefix):
                suffix = raw_name[len(self.weight_prefix) :]
            elif raw_name.startswith(self._alt_weight_prefix):
                suffix = raw_name[len(self._alt_weight_prefix) :]
            elif raw_name.startswith("model."):
                suffix = raw_name[len("model.") :]
            else:
                # Ignore non-draft weights when loading from a bundled checkpoint.
                continue

            name = "model." + suffix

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
                    logger.warning("Unmapped Eagle3 draft expert weight: %s", raw_name)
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
                logger.warning("Unmapped Eagle3 draft weight: %s (mapped=%s)", raw_name, name)
                continue

            param = params_dict[name]
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            weight_loader(param, loaded_weight)
            loaded_params.add(name)
            # Keep alias lm_head.weight accounted for when shared_head.head.weight loads.
            if name == "model.shared_head.head.weight" and "lm_head.weight" in params_dict:
                loaded_params.add("lm_head.weight")

        self._prepare_router_caches()

        missing = sorted(set(params_dict.keys()) - loaded_params)
        if get_tensor_model_parallel_rank() == 0:
            logger.info(
                "Eagle3KimiK32Flash load_weights: loaded=%d total=%d missing=%d sample_missing=%s",
                len(loaded_params),
                len(params_dict),
                len(missing),
                missing[:20],
            )
        if missing:
            raise ValueError(
                f"Missing Eagle3KimiK32FlashForCausalLM weights ({len(missing)}): {missing[:20]}"
            )
        return loaded_params


EntryClass = [Eagle3KimiK32FlashForCausalLM]
