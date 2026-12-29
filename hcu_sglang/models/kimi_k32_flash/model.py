# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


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

from . import AUX_LAYERS, validate_spec
from .kda import KimiK32DeltaAttention
from .moba import KimiK32MoBA
from .serving import benchmark_mode, fast_prefill
from .weights import load_checkpoint


def _validate_runtime():
    parallel = get_parallel()
    if any(size != 1 for size in (
        parallel.pp_size, parallel.attn_cp_size, parallel.attn_dcp_size,
        parallel.attn_dp_size, parallel.moe_ep_size, parallel.moe_dp_size,
    )):
        raise ValueError("K3.2 eager execution requires plain TP")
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
        self.generator = None
        if self._ep_a2a or self._shared_experts_tp1 or self.routed_scaling_factor != 1:
            raise ValueError("K3.2 expects TP-sharded experts and unit routing scale")

    def forward(self, x):
        logits = F.linear(x.float(), self.gate.weight.float())
        scores = logits.sigmoid()
        ranking = scores + self.gate.e_score_correction_bias
        if self.benchmark:
            if self.generator is None:
                self.generator = torch.Generator(device=x.device).manual_seed(3200 + self.layer_idx)
            ranking = torch.rand(scores.shape, device=x.device, generator=self.generator)
        ids = ranking.topk(self.k, dim=-1).indices
        selected = scores.gather(1, ids)
        weights = selected / selected.sum(dim=-1, keepdim=True).clamp_min(1e-20)
        routing = StandardTopKOutput(weights, ids.int(), logits)
        latent = self.routed_expert_down_proj(x)[0]
        routed = self._reduce_latent(self.experts(latent, routing))
        shared = self.shared_experts(x)
        if self.tp_size > 1:
            shared = self._reduce_shared(shared)
        return shared + self.routed_expert_up_proj(routed)[0]


class DecoderLayer(nn.Module):
    def __init__(self, config, index, quant_config):
        super().__init__()
        prefix = f"language_model.model.layers.{index}"
        attention = KimiK32DeltaAttention if config.is_kda_layer(index) else KimiK32MoBA
        self.self_attn = attention(config, index, quant_config, f"{prefix}.self_attn")
        self.block_sparse_moe = KimiK32MoE(config, index, quant_config, f"{prefix}.block_sparse_moe")
        self.starts_block = index % config.attn_res_block_size == 0
        self.eps = config.rms_norm_eps
        h = config.hidden_size
        self.self_attention_res_norm = RMSNorm(h, eps=self.eps)
        self.self_attention_res_proj = nn.Linear(h, 1, bias=False)
        self.input_layernorm = RMSNorm(h, eps=self.eps)
        self.mlp_res_norm = RMSNorm(h, eps=self.eps)
        self.mlp_res_proj = nn.Linear(h, 1, bias=False)
        self.post_attention_layernorm = RMSNorm(h, eps=self.eps)

    def forward(self, x, blocks, batch):
        attn_input = _mix(
            x, blocks, self.self_attention_res_norm, self.self_attention_res_proj,
            self.eps, self.input_layernorm,
        )
        y = self.self_attn(attn_input, batch)
        if self.starts_block:
            blocks.append(x)
            x = y
        else:
            x = x + y
        moe_input = _mix(
            x, blocks, self.mlp_res_norm, self.mlp_res_proj, self.eps, self.post_attention_layernorm
        )
        return x + self.block_sparse_moe(moe_input)


class TextBody(nn.Module):
    def __init__(self, config, quant_config):
        super().__init__()
        h = config.hidden_size
        self.eps = config.rms_norm_eps
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, h)
        self.start_layer = 0
        self.end_layer = config.num_hidden_layers
        self.layers = nn.ModuleList(
            DecoderLayer(config, i, quant_config) for i in range(self.end_layer)
        )
        self.output_attn_res_norm = RMSNorm(h, eps=self.eps)
        self.output_attn_res_proj = nn.Linear(h, 1, bias=False)
        self.norm = RMSNorm(h, eps=self.eps)
        self.capture = ()
        self.seen_prefills = set()

    def forward(self, input_ids, positions, forward_batch, embeds=None, pp_proxy_tensors=None):
        x = self.embed_tokens(input_ids) if embeds is None else embeds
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
        blocks, aux = [], []
        for index, layer in enumerate(self.layers):
            x = layer(x, blocks, forward_batch)
            if index in self.capture:
                aux.append(x)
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
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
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
