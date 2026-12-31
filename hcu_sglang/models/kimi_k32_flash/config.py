from dataclasses import replace

from transformers.configuration_utils import PretrainedConfig

from sglang.srt.configs.kimi_k3 import KimiK3Config, KimiK3VisionConfig
from sglang.srt.configs.kimi_linear import KimiLinearConfig
from sglang.srt.configs.mamba_utils import KimiLinearCacheParams, KimiLinearStateShape
from sglang.srt.runtime_context import linear_attn_tp_size


class KimiK32FlashDraftTextConfig(PretrainedConfig):
    """Non-KDA 1-layer FullAttn text config for Eagle3KimiK32FlashForCausalLM.

    Inherits from PretrainedConfig (NOT KimiLinearConfig) so SGLang's
    kimi_linear_config() / hybrid_kda_config() / mambaish_config() treat the
    Layer-45 Eagle3 draft as a pure 1-layer FullAttn MQA model with zero KDA
    state allocation.
    """

    model_type = "kimi_k32_flash_text"

    def __init__(
        self,
        hidden_act: str = "silu",
        head_dim: int = 256,
        num_key_value_heads: int = 1,
        moba_config: dict | None = None,
        attn_res_block_size: int = 8,
        routed_expert_hidden_size: int = 2048,
        **kwargs,
    ):
        orig_layers = int(
            kwargs.pop("orig_num_hidden_layers", kwargs.get("num_hidden_layers", 45))
        )
        num_nextn = int(kwargs.get("num_nextn_predict_layers", 1) or 1)
        kwargs["num_hidden_layers"] = num_nextn
        kwargs["linear_attn_config"] = None
        kwargs.setdefault("hidden_act", hidden_act)
        kwargs.setdefault("num_key_value_heads", num_key_value_heads)
        kwargs.setdefault("attn_res_block_size", attn_res_block_size)
        kwargs.setdefault("routed_expert_hidden_size", routed_expert_hidden_size)
        super().__init__(**kwargs)
        self.model_type = "kimi_k32_flash_text"
        self.head_dim = head_dim
        self.num_key_value_heads = num_key_value_heads
        self.moba_config = dict(moba_config or {"block_size": 4, "topk": 512})
        self.orig_num_hidden_layers = orig_layers
        self.num_hidden_layers = num_nextn
        self.linear_attn_config = None

    @property
    def linear_layer_ids(self) -> list[int]:
        return []

    def is_kda_layer(self, layer_idx: int) -> bool:
        return False


class KimiK32FlashTextConfig(KimiLinearConfig):
    model_type = "kimi_k32_flash_text"

    def __init__(
        self,
        hidden_act: str = "silu",
        head_dim: int = 256,
        num_key_value_heads: int = 1,
        moba_config: dict | None = None,
        attn_res_block_size: int = 8,
        routed_expert_hidden_size: int = 2048,
        **kwargs,
    ):
        kwargs.setdefault("hidden_act", hidden_act)
        kwargs.setdefault("num_key_value_heads", num_key_value_heads)
        kwargs.setdefault("attn_res_block_size", attn_res_block_size)
        kwargs.setdefault("routed_expert_hidden_size", routed_expert_hidden_size)
        super().__init__(**kwargs)
        self.model_type = "kimi_k32_flash_text"
        self.head_dim = head_dim
        self.num_key_value_heads = num_key_value_heads
        self.moba_config = dict(moba_config or {"block_size": 4, "topk": 512})
        self.orig_num_hidden_layers = int(
            kwargs.get("orig_num_hidden_layers", self.num_hidden_layers)
        )

    @property
    def mamba2_cache_params(self) -> KimiLinearCacheParams:
        kda = self.linear_attn_config
        head_k_dim = kda["head_dim"]
        head_v_dim = kda.get("head_v_dim", head_k_dim)
        shape = KimiLinearStateShape.create(
            tp_world_size=linear_attn_tp_size(),
            num_heads=kda["num_heads"],
            head_dim=head_v_dim,
            num_k_heads=kda["num_heads"],
            head_k_dim=head_k_dim,
            conv_kernel_size=kda["short_conv_kernel_size"],
        )
        temporal = (shape.temporal[0], head_v_dim, head_k_dim)
        if shape.temporal != temporal:
            shape = replace(shape, temporal=temporal)
        return KimiLinearCacheParams(shape=shape, layers=self.linear_layer_ids)


class KimiK32FlashConfig(KimiK3Config):
    model_type = "kimi_k32_flash"

    def __init__(
        self,
        text_config: dict | KimiK32FlashTextConfig | KimiK32FlashDraftTextConfig | None = None,
        vision_config: dict | KimiK3VisionConfig | None = None,
        ignore_index: int = -100,
        media_placeholder_token_id: int = 163605,
        pad_token_id: int = 163839,
        image_placeholder: str = "<|kimi_image_placeholder|>",
        **kwargs,
    ):
        archs = list(kwargs.get("architectures") or [])
        is_eagle3_draft = "Eagle3KimiK32FlashForCausalLM" in archs
        text_cls = KimiK32FlashDraftTextConfig if is_eagle3_draft else KimiK32FlashTextConfig

        if text_config is None:
            tc = text_cls()
        elif isinstance(text_config, dict):
            tc = text_cls(**text_config)
        elif isinstance(text_config, text_cls):
            tc = text_config
        else:
            tc = text_cls(**text_config.to_dict())

        if vision_config is None:
            vc = KimiK3VisionConfig()
        elif isinstance(vision_config, dict):
            vc = KimiK3VisionConfig(**vision_config)
        elif isinstance(vision_config, KimiK3VisionConfig):
            vc = vision_config
        else:
            vc = KimiK3VisionConfig(**vision_config.to_dict())

        super().__init__(
            text_config=tc,
            vision_config=vc,
            ignore_index=ignore_index,
            media_placeholder_token_id=media_placeholder_token_id,
            pad_token_id=pad_token_id,
            image_placeholder=image_placeholder,
            **kwargs,
        )
        self.model_type = "kimi_k32_flash"
        # Surface eagle_config & num_nextn_predict_layers at top level so
        # SGLang's spec_aux_hidden_state / eagle_utils discover them directly.
        eagle_cfg = getattr(tc, "eagle_config", None)
        if eagle_cfg is not None:
            self.eagle_config = eagle_cfg
        num_nextn = getattr(tc, "num_nextn_predict_layers", None)
        if num_nextn is not None:
            self.num_nextn_predict_layers = num_nextn
        if is_eagle3_draft:
            self.num_hidden_layers = tc.num_hidden_layers
            self.linear_attn_config = None


def _around_parse(original, self, model, trust_remote_code, revision=None, **kwargs):
    from transformers import PretrainedConfig

    try:
        raw, unused_kwargs = PretrainedConfig.get_config_dict(
            model, revision=revision, **kwargs
        )
    except OSError:
        return original(self, model, trust_remote_code, revision=revision, **kwargs)
    model_type = raw.get("model_type") if isinstance(raw, dict) else None
    if model_type not in ("kimi_k32_flash", "kimi_k32_flash_text"):
        return original(self, model, trust_remote_code, revision=revision, **kwargs)
    config_cls = (
        KimiK32FlashTextConfig
        if model_type == "kimi_k32_flash_text"
        else KimiK32FlashConfig
    )
    config = config_cls.from_dict(raw, **unused_kwargs)
    config._name_or_path = str(model)
    return config


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    from . import use_pipeline_model

    pipeline = use_pipeline_model()
    if pipeline:
        from . import pipeline_config

    parser = pipeline_config.around_parse if pipeline else _around_parse
    target = "sglang.srt.hf_transformers.config.HfModelConfigParser.parse"
    if any(hook is parser for _, hook, _ in HookRegistry._hooks.get(target, ())):
        return
    if pipeline:
        pipeline_config.register_hooks()
        return

    from transformers import AutoConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    for model_type, cls in (
        ("kimi_k32_flash", KimiK32FlashConfig),
        ("kimi_k32_flash_text", KimiK32FlashTextConfig),
    ):
        if model_type not in CONFIG_MAPPING:
            AutoConfig.register(model_type, cls)

    HookRegistry.register(target, parser, HookType.AROUND)
    from hcu_sglang.models.kimi_k32_flash import hooks as k32_hooks

    k32_hooks.register_hooks()
