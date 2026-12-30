from dataclasses import replace

from transformers.configuration_utils import PretrainedConfig

from sglang.srt.configs.kimi_k3 import KimiK3Config, KimiK3VisionConfig
from sglang.srt.configs.kimi_linear import KimiLinearConfig
from sglang.srt.configs.mamba_utils import KimiLinearCacheParams, KimiLinearStateShape
from sglang.srt.runtime_context import linear_attn_tp_size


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
        text_config: dict | KimiK32FlashTextConfig | None = None,
        vision_config: dict | KimiK3VisionConfig | None = None,
        ignore_index: int = -100,
        media_placeholder_token_id: int = 163605,
        pad_token_id: int = 163839,
        image_placeholder: str = "<|kimi_image_placeholder|>",
        **kwargs,
    ):
        if text_config is None:
            tc = KimiK32FlashTextConfig()
        elif isinstance(text_config, dict):
            tc = KimiK32FlashTextConfig(**text_config)
        elif isinstance(text_config, KimiK32FlashTextConfig):
            tc = text_config
        else:
            tc = KimiK32FlashTextConfig(**text_config.to_dict())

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


_HOOKS_REGISTERED = False


def register_hooks():
    global _HOOKS_REGISTERED
    if _HOOKS_REGISTERED:
        return
    _HOOKS_REGISTERED = True
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from transformers import AutoConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    for model_type, cls in (
        ("kimi_k32_flash", KimiK32FlashConfig),
        ("kimi_k32_flash_text", KimiK32FlashTextConfig),
    ):
        if model_type not in CONFIG_MAPPING:
            AutoConfig.register(model_type, cls)

    HookRegistry.register(
        "sglang.srt.hf_transformers.config.HfModelConfigParser.parse",
        _around_parse,
        HookType.AROUND,
    )
    from hcu_sglang.models.kimi_k32_flash import hooks as k32_hooks

    k32_hooks.register_hooks()
