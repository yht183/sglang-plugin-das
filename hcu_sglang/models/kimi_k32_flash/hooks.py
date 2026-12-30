# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Zero-invasion hooks for the Kimi-K3.2-Flash adaptation.

The first-round staging server patched several sglang community files in
site-packages (all_configs/common/model_config/multimodal processor/
prefix_identity/http_server/openai protocol+serving/kimi_k3 resize/kimi_k3_vl
Rope2DPosEmb). Those edits are re-applied here at runtime through the
HookRegistry / owned config so sglang community source stays untouched.

Each hook is conservative: it matches only the Kimi-K3.2-Flash architecture (or
model_type) and delegates to the original implementation for every other model.
"""

from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)

_K32_ARCH = "KimiK32FlashForConditionalGeneration"
_K32_MODEL_TYPE = "kimi_k32_flash"

# Staging _KIMI_K32_FLASH_LEVEL_BY_TIER: K3.2 adds a real "medium" tier.
_KIMI_K32_FLASH_LEVEL_BY_TIER = {
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "ultra": "max",
    "max": "max",
}


def _is_hcu() -> bool:
    from hcu_sglang.utils.detection import is_hcu

    return is_hcu()


def _k32_placeholder_cls():
    """A class whose __name__ is the K3.2 arch, for PROCESSOR_MAPPING keys."""
    return type(_K32_ARCH, (), {"__module__": __name__})


# ---------------------------------------------------------------------
# model_config.py list membership: multimodal / encoderless
# ---------------------------------------------------------------------


def around_is_multimodal_model(original, model_architectures, *args, **kwargs):
    if _K32_ARCH in (model_architectures or ()):
        return True
    return original(model_architectures, *args, **kwargs)


def around_is_encoderless_language_only_model(
    original, model_architectures, *args, **kwargs
):
    if _K32_ARCH in (model_architectures or ()):
        return True
    return original(model_architectures, *args, **kwargs)


# ---------------------------------------------------------------------
# multimodal/cache/prefix_identity.py
# ---------------------------------------------------------------------


def around_supports_causal_media_architectures(
    original, architectures, *args, **kwargs
):
    if (
        architectures
        and len(architectures) == 1
        and architectures[0] == _K32_ARCH
    ):
        processor_models = kwargs.get("processor_models")
        if processor_models is None or any(
            getattr(model, "__name__", None) == _K32_ARCH
            for model in processor_models
        ):
            return True
    return original(architectures, *args, **kwargs)


# ---------------------------------------------------------------------
# multimodal/processors/kimi_k3.py: register the K3 image processor for K3.2
# ---------------------------------------------------------------------


def around_import_processors(original, package_name, overwrite=False):
    result = original(package_name, overwrite=overwrite)
    try:
        from sglang.srt.managers import multimodal_processor as mm
        from sglang.srt.multimodal.processors.kimi_k3 import KimiK3ImageProcessor
    except Exception:
        return result
    placeholder = _k32_placeholder_cls()
    mapping = mm.PROCESSOR_MAPPING
    if not any(getattr(key, "__name__", None) == _K32_ARCH for key in mapping):
        mapping[placeholder] = KimiK3ImageProcessor
    models = list(getattr(KimiK3ImageProcessor, "models", ()) or ())
    if not any(getattr(model, "__name__", None) == _K32_ARCH for model in models):
        KimiK3ImageProcessor.models = [*models, placeholder]
    causal = tuple(
        getattr(KimiK3ImageProcessor, "causal_media_prefix_models", ()) or ()
    )
    if not any(getattr(model, "__name__", None) == _K32_ARCH for model in causal):
        KimiK3ImageProcessor.causal_media_prefix_models = (*causal, placeholder)
    return result


# ---------------------------------------------------------------------
# entrypoints/http_server.py: 448x448 VLM warmup image for K3.2
# ---------------------------------------------------------------------


def around_vlm_warmup_image_base64(original, model_info):
    info = model_info or {}
    architectures = info.get("architectures") or []
    if _K32_ARCH in architectures or info.get("model_type") == _K32_MODEL_TYPE:
        from sglang.srt.entrypoints import http_server

        return http_server.KIMI_K3_VLM_WARMUP_PNG_PICTURE_BASE64
    return original(model_info)


# ---------------------------------------------------------------------
# models/kimi_k3.py: bypass NVIDIA-only mm.resize_rgb on HCU
# ---------------------------------------------------------------------


def around_kimi_k3_get_image_feature(original, self, *args, **kwargs):
    """HCU: the platform seam reports is_cuda()=True, which sends upstream
    KimiK3ForConditionalGeneration.get_image_feature into the NVIDIA-only
    mm.resize_rgb path. Shadow the module-level is_cuda() to False for this
    call so it takes the portable preprocess_k3_images branch (identical to the
    staging `if is_cuda(): if False:` edit) without touching kimi_k3.py."""
    if not _is_hcu():
        return original(self, *args, **kwargs)
    import sglang.srt.models.kimi_k3 as kimi_k3

    if not hasattr(kimi_k3, "is_cuda"):
        return original(self, *args, **kwargs)
    previous = kimi_k3.is_cuda
    kimi_k3.is_cuda = lambda: False
    try:
        return original(self, *args, **kwargs)
    finally:
        kimi_k3.is_cuda = previous


def around_kimi_k3_gpu_preprocess(original, self, *args, **kwargs):
    if not _is_hcu():
        return original(self, *args, **kwargs)
    import sglang.srt.multimodal.processors.kimi_k3 as kimi_k3_proc

    if not hasattr(kimi_k3_proc, "is_cuda"):
        return original(self, *args, **kwargs)
    previous = kimi_k3_proc.is_cuda
    kimi_k3_proc.is_cuda = lambda: False
    try:
        return original(self, *args, **kwargs)
    finally:
        kimi_k3_proc.is_cuda = previous


# ---------------------------------------------------------------------
# models/kimi_k3_vl.py: dynamic Rope2DPosEmb extension for large images
# ---------------------------------------------------------------------


def _grid_shapes(grid_thws, grid_thw_list):
    if grid_thw_list is not None:
        return grid_thw_list
    try:
        tensor = grid_thws.detach().cpu() if hasattr(grid_thws, "detach") else grid_thws
        return tensor.tolist()
    except Exception:
        return None


def around_rope2d_get_freqs_cis(
    original, self, grid_thws, device, *, grid_thw_list=None
):
    if _is_hcu():
        shapes = _grid_shapes(grid_thws, grid_thw_list)
        if shapes:
            need_h = max(int(shape[1]) for shape in shapes)
            need_w = max(int(shape[2]) for shape in shapes)
            if need_h > self.max_height or need_w > self.max_width:
                self.max_height = max(self.max_height, need_h)
                self.max_width = max(self.max_width, need_w)
                # Drop the cached (persistent=False) buffer; the original
                # rebuilds it lazily for the extended grid.
                if hasattr(self, "_buffers") and "freqs_cis" in self._buffers:
                    del self._buffers["freqs_cis"]
                if "freqs_cis" in self.__dict__:
                    del self.__dict__["freqs_cis"]
    return original(self, grid_thws, device, grid_thw_list=grid_thw_list)


# ---------------------------------------------------------------------
# entrypoints/openai/serving_kimi_k3.py + protocol.py
# ---------------------------------------------------------------------


def around_kimi_k3_adapter_init(original, self, *args, **kwargs):
    result = original(self, *args, **kwargs)
    hf_config = kwargs.get("hf_config")
    if hf_config is None and len(args) >= 2:
        hf_config = args[1]
    if getattr(hf_config, "model_type", None) == _K32_MODEL_TYPE:
        self._is_k32_flash = True
        self._level_by_tier = dict(_KIMI_K32_FLASH_LEVEL_BY_TIER)
    return result


def _k32_prepare_template_kwargs(template_kwargs, request, level_by_tier, mapper=None):
    if mapper is None:
        from sglang.srt.entrypoints.openai.serving_kimi_k3 import (
            _map_kimi_k3_effort as mapper,
        )

    prepared = dict(template_kwargs or {})
    effort_kw = prepared.pop("thinking_effort", None)
    if effort_kw is not None and "reasoning_effort" not in prepared:
        prepared["reasoning_effort"] = effort_kw
    req_val = getattr(request, "reasoning_effort_value", None)
    if req_val is not None and "reasoning_effort_value" not in prepared:
        prepared["reasoning_effort_value"] = req_val
    if (
        "reasoning_effort" not in prepared
        and "reasoning_effort_value" not in prepared
        and prepared.get("thinking") is not False
    ):
        effort = mapper(getattr(request, "reasoning_effort", None), level_by_tier)
        if effort is not None:
            prepared["reasoning_effort"] = effort
    return prepared


def around_kimi_k3_encode_messages(original, self, *args, **kwargs):
    if not getattr(self, "_is_k32_flash", False):
        return original(self, *args, **kwargs)
    request = kwargs.get("request")
    if request is None:
        return original(self, *args, **kwargs)
    level_by_tier = (
        getattr(self, "_level_by_tier", None) or _KIMI_K32_FLASH_LEVEL_BY_TIER
    )
    prepared = _k32_prepare_template_kwargs(
        getattr(request, "chat_template_kwargs", None), request, level_by_tier
    )
    updates = {"chat_template_kwargs": prepared}
    if getattr(request, "reasoning_effort", None) is not None:
        # Prevent the upstream adapter from re-adding thinking_effort after we
        # translated it into the K3.2 template kwarg reasoning_effort.
        updates["reasoning_effort"] = None
    try:
        kwargs["request"] = request.model_copy(update=updates)
    except Exception as exc:
        logger.warning(
            "[hcu_sglang] cannot prepare K3.2 template kwargs on request: %s", exc
        )
    return original(self, *args, **kwargs)


def ensure_reasoning_effort_value_field() -> None:
    """Add reasoning_effort_value: Optional[int] to ChatCompletionRequest.

    The upstream pydantic model forbids unknown fields, so the staging edit to
    protocol.py is reproduced by extending the model fields and rebuilding the
    pydantic model in-process. Idempotent and best-effort.
    """
    try:
        from sglang.srt.entrypoints.openai import protocol
    except Exception:
        return
    request_cls = getattr(protocol, "ChatCompletionRequest", None)
    if request_cls is None:
        return
    fields = getattr(request_cls, "__pydantic_fields__", None)
    if not isinstance(fields, dict):
        fields = getattr(request_cls, "model_fields", None)
    if isinstance(fields, dict) and "reasoning_effort_value" in fields:
        return
    try:
        from pydantic.fields import FieldInfo

        try:
            field = FieldInfo(
                annotation=Optional[int],
                default=None,
                description=(
                    "Fine-grained integer reasoning effort (1..100) for "
                    "Kimi-K3.2-Flash."
                ),
            )
        except TypeError:
            field = FieldInfo(
                default=None,
                description=(
                    "Fine-grained integer reasoning effort (1..100) for "
                    "Kimi-K3.2-Flash."
                ),
            )
            field.annotation = Optional[int]
        for attr in ("__pydantic_fields__", "model_fields"):
            mapping = getattr(request_cls, attr, None)
            if isinstance(mapping, dict):
                mapping["reasoning_effort_value"] = field
        request_cls.model_rebuild(force=True)
        logger.info(
            "[hcu_sglang] added reasoning_effort_value to ChatCompletionRequest"
        )
    except Exception as exc:
        logger.warning(
            "[hcu_sglang] cannot extend ChatCompletionRequest with "
            "reasoning_effort_value: %s",
            exc,
        )


def register_hooks() -> None:
    from hcu_sglang.utils.detection import is_hcu

    if not is_hcu():
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    for target, hook in (
        (
            "sglang.srt.configs.model_config.is_multimodal_model",
            around_is_multimodal_model,
        ),
        (
            "sglang.srt.configs.model_config.is_encoderless_language_only_model",
            around_is_encoderless_language_only_model,
        ),
        (
            "sglang.srt.multimodal.cache.prefix_identity."
            "supports_causal_media_architectures",
            around_supports_causal_media_architectures,
        ),
        (
            "sglang.srt.managers.multimodal_processor.import_processors",
            around_import_processors,
        ),
        (
            "sglang.srt.entrypoints.http_server._get_vlm_warmup_image_base64",
            around_vlm_warmup_image_base64,
        ),
        (
            "sglang.srt.models.kimi_k3.KimiK3ForConditionalGeneration."
            "get_image_feature",
            around_kimi_k3_get_image_feature,
        ),
        (
            "sglang.srt.multimodal.processors.kimi_k3."
            "KimiK3GPUProcessorWrapper._gpu_preprocess",
            around_kimi_k3_gpu_preprocess,
        ),
        (
            "sglang.srt.models.kimi_k3_vl.Rope2DPosEmbRepeated.get_freqs_cis",
            around_rope2d_get_freqs_cis,
        ),
        (
            "sglang.srt.entrypoints.openai.serving_kimi_k3."
            "KimiK3ChatEncodingAdapter.__init__",
            around_kimi_k3_adapter_init,
        ),
        (
            "sglang.srt.entrypoints.openai.serving_kimi_k3."
            "KimiK3ChatEncodingAdapter.encode_messages",
            around_kimi_k3_encode_messages,
        ),
    ):
        HookRegistry.register(target, hook, HookType.AROUND)
    ensure_reasoning_effort_value_field()
    from hcu_sglang.models.kimi_k32_flash.e2e_hooks import register_e2e_hooks
    register_e2e_hooks()
