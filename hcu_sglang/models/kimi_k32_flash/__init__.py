ARCHITECTURE = "KimiK32FlashForConditionalGeneration"
MODEL_TYPE = "kimi_k32_flash"
DRAFT_ARCHITECTURE = "Eagle3KimiK32FlashForCausalLM"
DRAFT_TYPE = "kimi_k32_flash_eagle3"
AUX_LAYERS = (7, 23, 44)
NUM_SPEC_TOKENS = 3
VERIFY_WIDTH = NUM_SPEC_TOKENS + 1
ARCHITECTURES = (ARCHITECTURE, DRAFT_ARCHITECTURE)


def validate_spec(spec):
    if (
        spec.speculative_algorithm != "EAGLE3"
        or spec.speculative_num_steps != NUM_SPEC_TOKENS
        or spec.speculative_eagle_topk != 1
        or spec.speculative_num_draft_tokens != VERIFY_WIDTH
        or not spec.speculative_draft_model_path
        or spec.speculative_draft_model_quantization not in (None, "unquant")
    ):
        raise ValueError(
            "K3.2 Flash requires a separate BF16 EAGLE3 draft with "
            "steps=3, topk=1, draft_tokens=4 and draft quantization unquant"
        )


def ensure_registered(registry):
    if ARCHITECTURE not in registry.models:
        from .model import KimiK32FlashForConditionalGeneration

        registry.models.setdefault(ARCHITECTURE, KimiK32FlashForConditionalGeneration)
    if DRAFT_ARCHITECTURE not in registry.models:
        from .eagle3 import Eagle3KimiK32FlashForCausalLM

        registry.models.setdefault(DRAFT_ARCHITECTURE, Eagle3KimiK32FlashForCausalLM)


def around_is_supported(original, registry, architecture):
    if architecture in ARCHITECTURES:
        ensure_registered(registry)
    return original(registry, architecture)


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

    from .config import KimiK32FlashConfig

    config = KimiK32FlashConfig.from_dict(raw, **unused)
    config._name_or_path = str(model)
    get_hf_text_config(config)
    return config


def register_hooks():
    from sglang.srt.configs.model_config import multimodal_model_archs
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from transformers import AutoConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    from .config import KimiK32FlashConfig, KimiK32FlashDraftConfig, KimiK32FlashTextConfig
    from .serving import after_completion, after_extend, around_admit, around_chat, benchmark_mode

    for cls in (KimiK32FlashConfig, KimiK32FlashTextConfig, KimiK32FlashDraftConfig):
        if cls.model_type not in CONFIG_MAPPING:
            AutoConfig.register(cls.model_type, cls)
    HookRegistry.register(
        "sglang.srt.hf_transformers.config.HfModelConfigParser.parse",
        around_parse, HookType.AROUND,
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
        "sglang.srt.models.registry._ModelRegistry.is_arch_supported",
        around_is_supported,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.managers.multimodal_processor.get_mm_processor_cls",
        after_processor,
        HookType.AFTER,
    )
