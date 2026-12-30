# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

_FAMILIES = {
    "muse_spark": (
        "hcu_sglang.models.muse_spark.entries",
        "hcu_sglang.models.muse_spark.",
        frozenset({"MuseSparkForConditionalGeneration"}),
    ),
    "glm5_next": (
        "hcu_sglang.models.glm5_next.entries",
        "hcu_sglang.models.glm5_next.",
        frozenset({
            "Glm5NextForCausalLM",
            "Glm5NextForConditionalGeneration",
            "Glm5NextForCausalLMNextN",
            "Glm5NextForConditionalGenerationNextN",
        }),
    ),
    "kimi_k32_flash": (
        "hcu_sglang.models.kimi_k32_flash.entries",
        "hcu_sglang.models.kimi_k32_flash.",
        frozenset({
            "KimiK32FlashForConditionalGeneration",
            "KimiK32FlashForCausalLM",
            "Eagle3KimiK32FlashForCausalLM",
        }),
    ),
}


def _ensure_entries_registered(registry, package, prefix):
    import importlib

    registry.get_supported_archs()
    module = importlib.import_module(package)
    for cls in getattr(module, "EntryClass", ()) or ():
        if cls.__name__ in package or cls.__module__.startswith(prefix):
            registry.models[cls.__name__] = cls


def around_resolve_model_cls(original, registry, architectures):
    from hcu_sglang.utils.detection import is_hcu

    if not is_hcu():
        return original(registry, architectures)
    requested = [architectures] if isinstance(architectures, str) else architectures
    from hcu_sglang.models import kimi_k32_flash

    if any(arch in requested for arch in kimi_k32_flash.ARCHITECTURES):
        kimi_k32_flash.ensure_registered(registry)
    for package, prefix, supported in _FAMILIES.values():
        selected = supported.intersection(requested)
        if not selected:
            continue
        if not all(
            getattr(registry.models.get(name), "__module__", "").startswith(prefix)
            for name in selected
        ):
            _ensure_entries_registered(registry, package, prefix)
        for name in selected:
            if not getattr(registry.models.get(name), "__module__", "").startswith(prefix):
                raise RuntimeError(f"Owned model architecture {name} was not registered")
    return original(registry, architectures)


def around_is_arch_supported(original, registry, architecture, *args, **kwargs):
    from hcu_sglang.utils.detection import is_hcu

    if is_hcu() and isinstance(architecture, str):
        for package, prefix, supported in _FAMILIES.values():
            if architecture in supported:
                cls = registry.models.get(architecture)
                if cls is None or not getattr(cls, "__module__", "").startswith(prefix):
                    _ensure_entries_registered(registry, package, prefix)
                return architecture in registry.models
    return original(registry, architecture, *args, **kwargs)


def register_hooks():
    from hcu_sglang.utils.detection import is_hcu

    if not is_hcu():
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.models.registry._ModelRegistry.resolve_model_cls",
        around_resolve_model_cls,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.models.registry._ModelRegistry.is_arch_supported",
        around_is_arch_supported,
        HookType.AROUND,
    )
