#!/usr/bin/env python3
"""Plugin-side single-buffer shared K=V pool for MQA models whose V equals K.

For Kimi-K3.2-Flash FullAttn (MQA 32/1, head_dim=256, K=V shared, NoPE), the model
already calls self.attn(q, k, k, ...) (models/kimi_k32_flash/model.py:362-367).
Upstream MHATokenToKVPool still allocates v_buffer separately and writes it twice.

This module provides SharedKVTokenToKVPool (allocates K only, V aliases K, writes K
once) and an AFTER hook on KVCacheConfigurator._hybrid_full_attention_pool_class so
ONLY the full-attention sub-pool of HybridLinearKVPool is replaced. No edits to
sglang/ site-packages are required.

Enable with env SGLANG_HCU_SHARED_KV=1 (default off until explicitly enabled).
Scope/guards: unquantized bf16/fp16/fp32 NHD KV layout, non-post-capture pool, non-MLA,
PD disaggregation / hierarchical KV offload should remain off (they assume distinct K/V
transfer descriptors); verify PD/hicache descriptors separately before enabling there.
"""
from __future__ import annotations

import os
from typing import Optional

import torch

from sglang.srt.mem_cache.memory_pool import (
    MHATokenToKVPool,
    get_tensor_size_bytes,
)


class SharedKVTokenToKVPool(MHATokenToKVPool):
    """MHATokenToKVPool variant with a single physical K=V buffer per layer."""

    shared_kv: bool = True

    def __init__(self, *args, **kwargs):
        self._shared_kv_active = True
        if kwargs.get("post_capture_active", False):
            raise ValueError("SharedKVTokenToKVPool does not support post_capture_active pools")
        super().__init__(*args, **kwargs)
        if self.kv_cache_layout != "nhd":
            raise ValueError(f"SharedKVTokenToKVPool requires nhd layout, got {self.kv_cache_layout}")
        if self.is_quantized_kv_cache:
            raise ValueError("SharedKVTokenToKVPool requires unquantized KV cache")

    def _create_buffers_normal(self):
        if not getattr(self, "_shared_kv_active", False):
            return super()._create_buffers_normal()
        if self.kv_cache_layout != "nhd":
            return super()._create_buffers_normal()
        from sglang.srt.mem_cache.memory_pool import GPU_MEMORY_TYPE_KV_CACHE

        k_shape, v_shape = self._kv_buffer_shapes()
        assert k_shape == v_shape
        with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            if self.enable_custom_mem_pool and self.custom_mem_pool is not None:
                ctx = torch.cuda.use_mem_pool(self.custom_mem_pool)
            else:
                from contextlib import nullcontext

                ctx = nullcontext()
            with ctx:
                self.k_buffer = [
                    torch.zeros(k_shape, dtype=self.store_dtype, device=self.device)
                    for _ in range(self.layer_num)
                ]
        # Same tensor objects: any reader of v_buffer sees K without a copy.
        self.v_buffer = list(self.k_buffer)
        self._kv_fused = None

    def get_kv_size_bytes(self):
        if getattr(self, "_shared_kv_active", False):
            # Report V size as 0 so _finalize_allocation_log and mem_usage show 1x KV.
            return get_tensor_size_bytes(self.k_buffer), 0
        return super().get_kv_size_bytes()

    def _store_kv_layer(
        self,
        layer_idx: int,
        loc: torch.Tensor,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
    ):
        if getattr(self, "_shared_kv_active", False):
            # cache_k/cache_v are already cast to self.dtype and viewed as store_dtype
            # by set_kv_buffer. Write K exactly once.
            self.k_buffer[layer_idx].index_copy_(0, loc, cache_k)
            return
        return super()._store_kv_layer(layer_idx, loc, cache_k, cache_v)

    def _pd_registerable_tensors(self):
        if getattr(self, "_shared_kv_active", False):
            return self.k_buffer
        return super()._pd_registerable_tensors()


def _is_shared_kv_env_enabled() -> bool:
    return os.getenv("SGLANG_HCU_SHARED_KV", "0") == "1"


def after_hybrid_full_attention_pool_class(result, *args, **kwargs):
    """HookType.AFTER hook for KVCacheConfigurator._hybrid_full_attention_pool_class.

    HookRegistry AFTER callbacks receive (result, *original_call_args, **original_call_kwargs);
    for bound methods args[0] is the KVCacheConfigurator instance.
    """
    if not _is_shared_kv_env_enabled():
        return result
    if result is not MHATokenToKVPool:
        # Only wrap the plain MHATokenToKVPool class; leave specialized classes alone.
        return result
    return SharedKVTokenToKVPool


def register_shared_kv_hooks() -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.mem_cache.kv_cache_configurator.KVCacheConfigurator._hybrid_full_attention_pool_class",
        after_hybrid_full_attention_pool_class,
        HookType.AFTER,
    )
