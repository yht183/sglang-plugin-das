# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import torch
from torch import nn

from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding

from . import AUX_LAYERS
from .moba import KimiK32MoBA
from .model import KimiK32MoE, _validate_runtime
from .weights import load_checkpoint


class EagleDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        h = config.hidden_size
        eps = config.rms_norm_eps
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, h)
        self.eagle3_fc = nn.Linear(len(AUX_LAYERS) * h, h, bias=False)
        self.hnorm = RMSNorm(h, eps=eps)
        self.enorm = RMSNorm(h, eps=eps)
        self.eh_proj = nn.Linear(2 * h, h, bias=False)
        self.input_layernorm = RMSNorm(h, eps=eps)
        self.self_attn = KimiK32MoBA(config, 0, None, "model.self_attn", draft=True)
        self.post_attention_layernorm = RMSNorm(h, eps=eps)
        self.block_sparse_moe = KimiK32MoE(config, 0, None, "model.block_sparse_moe")
        self.shared_head = nn.Module()
        self.shared_head.norm = RMSNorm(h, eps=eps)
        self.shared_head.head = ParallelLMHead(config.vocab_size, h)

    def forward(self, ids, batch, embeds):
        hidden = batch.spec_info.hidden_states
        if hidden.size(-1) == self.eagle3_fc.in_features:
            hidden = self.eagle3_fc(hidden)
        elif hidden.size(-1) != self.eagle3_fc.out_features:
            raise ValueError(f"Invalid K3.2 Eagle3 feedback width {hidden.size(-1)}")
        if hidden.size(0) == 0:
            return hidden
        if embeds is None:
            if (batch.forward_mode.is_extend() and not batch.forward_mode.is_draft_extend_v2()
                    and batch.contains_mm_inputs()):
                if batch.mm_input_embeds is None:
                    raise ValueError("K3.2 multimodal Eagle3 needs precomputed embeddings")
                embeds = batch.mm_input_embeds.clone()
                final = (batch.extend_start_loc + batch.extend_seq_lens - 1).long()
                embeds[final] = self.embed_tokens(ids[final])
            else:
                embeds = self.embed_tokens(ids)
        x = self.eh_proj(torch.cat((self.hnorm(hidden), self.enorm(embeds)), dim=-1))
        x = x + self.self_attn(self.input_layernorm(x), batch)
        return x + self.block_sparse_moe(self.post_attention_layernorm(x))


class Eagle3KimiK32FlashForCausalLM(nn.Module):
    hot_token_id = None
    load_lm_head_from_target = False
    packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}

    def __init__(self, config, quant_config=None, prefix="", **kwargs):
        super().__init__()
        _validate_runtime()
        eagle = config.eagle_config
        if (quant_config is not None or config.num_hidden_layers != 1
                or config.target_layer_count != 45 or config.hidden_size != 4352
                or tuple(eagle["eagle_aux_hidden_state_layer_ids"]) != AUX_LAYERS
                or not eagle["eagle3_attn_res_recombine_last"]
                or not eagle["index_share_for_mtp_iteration"]):
            raise ValueError("Expected the K3.2 Flash BF16 single-layer Eagle3 checkpoint")
        self.config = config
        self.model = EagleDecoder(config)
        self.logits_processor = LogitsProcessor(config=config)
        self.loaded_input_embedding = False

    @property
    def lm_head(self):
        return self.model.shared_head.head

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_embed(self, embed):
        if not self.loaded_input_embedding:
            raise ValueError("Missing Eagle3 checkpoint embedding")

    def load_weights(self, weights):
        load_checkpoint(self, weights, self.config, draft=True)
        self.loaded_input_embedding = True

    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, input_embeds=None, pp_proxy_tensors=None):
        residual = self.model(input_ids, forward_batch, input_embeds)
        logits_input = self.model.shared_head.norm(residual)
        return self.logits_processor(
            input_ids, logits_input, self.lm_head, forward_batch, [residual]
        )
