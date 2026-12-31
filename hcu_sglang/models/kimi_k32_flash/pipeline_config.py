# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from sglang.srt.configs.kimi_k3 import KimiK3Config, KimiK3VisionConfig
from sglang.srt.configs.kimi_linear import KimiLinearConfig
from sglang.srt.configs.mamba_utils import (
    KimiLinearCacheParams,
    KimiLinearStateShape,
    mamba2_state_dtype,
)
from sglang.srt.runtime_context import linear_attn_tp_size

from transformers import PretrainedConfig

from . import ARCHITECTURE, DRAFT_ARCHITECTURE, DRAFT_TYPE, MODEL_TYPE, NUM_SPEC_TOKENS, validate_spec
from .serving import benchmark_mode


class KimiK32FlashDraftConfig(PretrainedConfig):
    model_type = DRAFT_TYPE


class KimiK32FlashTextConfig(KimiLinearConfig):
    model_type = "kimi_k32_flash_text"

    def __init__(self, linear_attn_config=None, moba_config=None, **kwargs):
        kwargs.setdefault("model_type", self.model_type)
        kwargs.setdefault("head_dim", 256)
        kwargs.setdefault("v_head_dim", 256)
        kwargs.setdefault("num_key_value_heads", 1)
        kwargs.setdefault("latent_moe_use_norm", True)
        kwargs.setdefault("hidden_act", "silu")
        super().__init__(linear_attn_config=linear_attn_config, **kwargs)
        self.moba_config = dict(moba_config or {})
        if linear_attn_config is not None:
            if (
                self.num_hidden_layers != 45 or self.num_attention_heads != 32
                or self.num_experts != 576 or self.num_experts_per_token != 16
                or self.hidden_size != 4352 or self.routed_expert_hidden_size != 2048
                or self.moe_intermediate_size != 2048 or self.num_shared_experts != 2
                or self.attn_res_block_size != 8 or self.hidden_act != "silu"
                or not self.latent_moe_use_norm or self.v_head_dim != 256
            ):
                raise ValueError("Unexpected K3.2 Flash model dimensions or residual layout")
            required = dict(num_heads=64, head_dim=64, head_v_dim=128, latent_dim=960,
                            short_conv_kernel_size=4, gate_lower_bound=-5.0)
            if any(linear_attn_config.get(k) != v for k, v in required.items()):
                raise ValueError("Expected K3.2 Flash KDA with 64 heads, K=64 and V=128")
            if linear_attn_config["full_attn_layers"] != [6, 12, 18, 24, 30, 36, 42, 45]:
                raise ValueError("Unexpected K3.2 Flash MoBA layer locations")
            ids = list(linear_attn_config["kda_layers"]) + list(
                linear_attn_config["full_attn_layers"]
            )
            if sorted(ids) != list(range(1, self.num_hidden_layers + 1)):
                raise ValueError("K3.2 KDA and MoBA must partition layers 1..num_hidden_layers")
            if self.dsa_config is not None or self.num_key_value_heads != 1 or self.head_dim != 256:
                raise ValueError("K3.2 MoBA requires one shared 256-wide KV head")
            if self.moba_config.get("block_size") != 4 or self.moba_config.get("topk") != 512:
                raise ValueError("K3.2 MoBA requires block_size=4 and topk=512")

    @property
    def is_mla(self):
        return False

    @property
    def mamba2_cache_params(self):
        cfg = self.linear_attn_config
        heads, k, v = cfg["num_heads"], cfg["head_dim"], cfg["head_v_dim"]
        tp = linear_attn_tp_size()
        if heads % tp:
            raise ValueError(f"K3.2 KDA cannot shard {heads} heads across TP={tp}")
        groups = [heads * k, heads * k, heads * v]
        kernel = cfg["short_conv_kernel_size"]
        shape = KimiLinearStateShape(
            conv=[(kernel - 1, sum(groups) // tp)],
            temporal=(heads // tp, v, k),
            num_heads=heads,
            head_dim=v,
            num_k_heads=heads,
            head_k_dim=k,
            conv_kernel=kernel,
            num_spec=0 if benchmark_mode() == "prefill" else NUM_SPEC_TOKENS,
            conv_shard_groups=groups,
            num_k_heads_per_tp=heads // tp,
        )
        return KimiLinearCacheParams(
            shape=shape, layers=self.linear_layer_ids, dtype=mamba2_state_dtype(self)
        )


class KimiK32FlashConfig(KimiK3Config):
    model_type = MODEL_TYPE
    sub_configs = {"text_config": KimiK32FlashTextConfig, "vision_config": KimiK3VisionConfig}

    def __init__(self, text_config=None, **kwargs):
        if text_config is None or isinstance(text_config, dict):
            text_config = KimiK32FlashTextConfig(**(text_config or {}))
        super().__init__(text_config=text_config, **kwargs)


def after_processor(result, hf_config, model_config=None):
    if result is None and ARCHITECTURE in (getattr(hf_config, "architectures", None) or ()):
        from sglang.srt.multimodal.processors.kimi_k3 import KimiK3ImageProcessor

        return KimiK3ImageProcessor
    return result


def around_parse(original, self, model, trust_remote_code, revision=None, **kwargs):
    from transformers import PretrainedConfig

    try:
        raw, unused = PretrainedConfig.get_config_dict(model, revision=revision, **kwargs)
    except OSError:
        return original(self, model, trust_remote_code, revision=revision, **kwargs)
    if raw.get("model_type") != MODEL_TYPE:
        return original(self, model, trust_remote_code, revision=revision, **kwargs)
    from sglang.srt.hf_transformers import get_hf_text_config

    if DRAFT_ARCHITECTURE in (raw.get("architectures") or ()):
        from .config import KimiK32FlashConfig as DraftConfig

        config = DraftConfig.from_dict(raw, **unused)
    else:
        config = KimiK32FlashConfig.from_dict(raw, **unused)
    config._name_or_path = str(model)
    get_hf_text_config(config)
    return config


class _PipelineCheck:
    speculative_algorithm = "EAGLE"

    def __init__(self, cfg):
        self.cfg = cfg

    def __getattr__(self, name):
        return getattr(self.cfg, name)


def around_pipeline_check(original, cfg):
    if (cfg.speculative_algorithm != "EAGLE3" or cfg.disaggregation_mode != "prefill"
            or cfg.tp_size != 2 or cfg.pp_size != 2 or cfg.ep_size != 1
            or cfg.attn_dp_size != 1):
        return original(cfg)
    from sglang.srt.arg_groups.model_override_base import model_config_of

    if ARCHITECTURE not in (model_config_of(cfg).hf_config.architectures or ()):
        return original(cfg)
    validate_spec(cfg, pd_prefill=True)
    return original(_PipelineCheck(cfg))


def register_hooks():
    from sglang.srt.configs.model_config import multimodal_model_archs
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from transformers import AutoConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    from .serving import after_completion, after_extend, around_admit, around_chat, benchmark_mode

    for cls in (KimiK32FlashConfig, KimiK32FlashTextConfig, KimiK32FlashDraftConfig):
        if cls.model_type not in CONFIG_MAPPING:
            AutoConfig.register(cls.model_type, cls)
    HookRegistry.register(
        "sglang.srt.hf_transformers.config.HfModelConfigParser.parse",
        around_parse, HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.arg_groups.validation_hook.check_pipeline_parallel_compat",
        around_pipeline_check, HookType.AROUND,
    )
    if ARCHITECTURE not in multimodal_model_archs:
        multimodal_model_archs.append(ARCHITECTURE)
    HookRegistry.register(
        "sglang.srt.entrypoints.openai.serving_chat.OpenAIServingChat.handle_request",
        around_chat,
        HookType.AROUND,
    )
    if benchmark_mode() == "prefill":
        HookRegistry.register(
            "sglang.srt.managers.scheduler_components.prefill_admission.PrefillAdder.add_one_req",
            around_admit,
            HookType.AROUND,
        )
    if benchmark_mode():
        HookRegistry.register(
            "sglang.srt.entrypoints.openai.serving_completions.OpenAIServingCompletion._convert_to_internal_request",
            after_completion,
            HookType.AFTER,
        )
        HookRegistry.register(
            "sglang.srt.managers.schedule_batch.ScheduleBatch.prepare_for_extend",
            after_extend,
            HookType.AFTER,
        )
    HookRegistry.register(
        "sglang.srt.managers.multimodal_processor.get_mm_processor_cls",
        after_processor,
        HookType.AFTER,
    )
