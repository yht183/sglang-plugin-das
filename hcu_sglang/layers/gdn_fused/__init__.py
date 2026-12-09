# SPDX-License-Identifier: Apache-2.0
"""Qwen4 GDN decode core as HIP kernels (gfx936 / gfx938).

Two kernels replace four Triton launches per GDN layer per decode step:

1. ``conv1d + SiLU + l2norm(q, k)``          (was 3 launches)
2. ``delta rule + gated RMS norm + int8``    (was 3 launches, state in LDS)

Every entry point validates the shapes and dtypes the kernels are compiled for
and returns ``None`` when the caller does not match, so the served path can keep
its Triton implementation for anything else.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

_CSRC = Path(__file__).resolve().parent / "csrc"

# Qwen4-35B-A3B GDN geometry the kernels are compiled for.
KEY_HEADS = 16
VALUE_HEADS = 32
HEAD_DIM = 128
# q | k | v: q and k have KEY_HEADS heads, v has VALUE_HEADS.
CONV_DIM = 2 * KEY_HEADS * HEAD_DIM + VALUE_HEADS * HEAD_DIM  # 8192


@lru_cache(maxsize=1)
def _module():
    """Build (or reuse the cached build of) the extension, or ``None``."""
    from hcu_sglang.layers.gdn_fused.hip_ext import load

    try:
        return load(
            "qwen4_gdn_fused",
            {"qwen4_gdn_fused.hip": (_CSRC / "qwen4_gdn_fused.hip").read_text()},
        )
    except (RuntimeError, OSError) as exc:  # build or load failure: stay on Triton
        logger.warning("Qwen4 GDN HIP kernels unavailable (%s)", exc)
        return None


@lru_cache(maxsize=1)
def _packed_module():
    """Build the packed-decode delta rule, or ``None``."""
    from hcu_sglang.layers.gdn_fused.hip_ext import load

    try:
        return load(
            "qwen4_gdn_packed_decode",
            {
                "qwen4_gdn_packed_decode.hip": (
                    _CSRC / "qwen4_gdn_packed_decode.hip"
                ).read_text()
            },
        )
    except (RuntimeError, OSError) as exc:
        logger.warning("Qwen4 GDN packed-decode HIP kernel unavailable (%s)", exc)
        return None


def available() -> bool:
    return _module() is not None


def _same(device: torch.device, *tensors: torch.Tensor) -> bool:
    return all(t.device == device and t.is_contiguous() for t in tensors)


def packed_decode(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    scale: float,
    state: torch.Tensor,
    out: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    use_qk_l2norm_in_kernel: bool = True,
) -> torch.Tensor | None:
    """Gated delta rule for a single-token packed decode, one launch.

    Same contract as ``fused_recurrent_gated_delta_rule_packed_decode``: the
    fp32 ``state`` ``[slots, HV, V, K]`` is decayed and updated in place through
    ``ssm_state_indices``, and ``out`` ``[B, 1, HV, V]`` is filled. Returns
    ``out``, or ``None`` when the call does not match the compiled kernel (the
    caller then keeps Triton's).

    Only small batches select this kernel: at B <= 8 the Triton tile (one warp
    per 32 v columns, 128 CTAs at B=1) leaves the machine idle and the 8-lane
    K split wins 1.4-6.0x, while from B = 32 on it is already wide enough and
    the per-row reductions this kernel needs cost more than they save.
    """
    if not (
        mixed_qkv.is_cuda
        and mixed_qkv.ndim == 2
        and mixed_qkv.dtype == torch.bfloat16
        and 0 < mixed_qkv.shape[0] <= 8
        and a.dtype == torch.bfloat16
        and b.dtype == torch.bfloat16
        and a.shape == (mixed_qkv.shape[0], VALUE_HEADS)
        and b.shape == a.shape
        and A_log.dtype == torch.float32
        and dt_bias.dtype == torch.float32
        and A_log.shape == (VALUE_HEADS,)
        and dt_bias.shape == (VALUE_HEADS,)
        and state.dtype == torch.float32
        and state.ndim == 4
        and state.shape[-3:] == (VALUE_HEADS, HEAD_DIM, HEAD_DIM)
        and out.shape == (mixed_qkv.shape[0], 1, VALUE_HEADS, HEAD_DIM)
        and out.dtype == torch.bfloat16
        and ssm_state_indices.dtype == torch.int32
        and ssm_state_indices.numel() == mixed_qkv.shape[0]
        and _same(
            mixed_qkv.device, mixed_qkv, a, b, A_log, dt_bias, state, out,
            ssm_state_indices,
        )
    ):
        return None
    mod = _packed_module()
    if mod is None:
        return None
    return mod.gdn_packed_decode(
        mixed_qkv, a, b, A_log, dt_bias, scale, state, out, ssm_state_indices,
        use_qk_l2norm_in_kernel, 0,
    )


def recurrent_decode(
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    state: torch.Tensor,
    cache_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor | None:
    """Single-token decode delta rule for the fla update kernel's contract.

    ``q``/``k`` are ``[1, B, H, K]``, ``v`` ``[1, B, HV, V]``, ``a``/``b``
    ``[1, B, HV]``; the fp32 ``state`` ``[slots, HV, V, K]`` is updated in place
    through ``cache_indices``. Returns the ``[1, B, HV, V]`` bf16 output, or
    ``None`` when the call is not the T == 1 decode case this kernel covers (the
    caller then keeps the fla kernel).

    Only small batches select this kernel: at B <= 8 the fla tile (one 32-lane
    group per 32 v columns, 128 CTAs at B=1) leaves the machine idle and the
    8-lane K split wins 4-10x, while from B = 32 on it is already wide enough.
    """
    if not (
        q.is_cuda
        and q.dtype == torch.bfloat16
        and q.ndim == 4
        and q.shape[0] == 1
        and 0 < q.shape[1] <= 8
        and k.shape == q.shape
        and k.dtype == q.dtype
        and v.ndim == 4
        and v.shape[:2] == q.shape[:2]
        and v.dtype == q.dtype
        and a.dtype == torch.bfloat16
        and b.dtype == torch.bfloat16
        and a.shape == v.shape[:3]
        and b.shape == a.shape
        and A_log.dtype == torch.float32
        and dt_bias.dtype == torch.float32
        and A_log.shape == (VALUE_HEADS,)
        and dt_bias.shape == (VALUE_HEADS,)
        and state.dtype == torch.float32
        and state.ndim == 4
        and state.shape[-3:] == (VALUE_HEADS, HEAD_DIM, HEAD_DIM)
        and cache_indices.dtype == torch.int32
        and cache_indices.numel() == q.shape[1]
        and cu_seqlens.dtype == torch.int32
        and cu_seqlens.numel() == q.shape[1] + 1
        and _same(q.device, q, k, v, a, b, A_log, dt_bias, state, cache_indices,
                  cu_seqlens)
    ):
        return None
    # No host-side check of cu_seqlens/cache_indices here: reading them would
    # sync the device inside CUDA graph capture, and the kernel handles ragged
    # sequences and slots parked at -1 on its own.
    mod = _packed_module()
    if mod is None:
        return None
    out = torch.empty(
        (1, q.shape[1], VALUE_HEADS, HEAD_DIM), dtype=torch.bfloat16,
        device=q.device,
    )
    return mod.gdn_recurrent_decode(
        q, k, v, a, b, A_log, dt_bias, HEAD_DIM**-0.5, state, out,
        cache_indices, True, 0,
    )


def verify_decode(
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    state: torch.Tensor,
    cache_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    intermediate_states: torch.Tensor,
    intermediate_indices: torch.Tensor,
    retrieve_parent_token: torch.Tensor,
) -> torch.Tensor | None:
    """Speculative-verify delta rule: q/k/v ``[1, tokens, heads, dim]``, chain of
    ``draft_tokens + 1`` candidates per request.

    Same recurrence as :func:`recurrent_decode`, but each CTA walks the whole
    candidate chain for its v row: step 0 starts from the pool slot, step t > 0
    reloads its parent's cached state from the scratch rows (which is where a
    bf16 scratch rounds the recurrence), every step writes its post-update state
    to the scratch, and the pool state is left untouched so the caller can commit
    it separately. Returns ``None`` when the call is not a shape this kernel
    covers, and the caller keeps the fla kernel.
    """
    if not (
        q.is_cuda
        and q.dtype == torch.bfloat16
        and q.ndim == 4
        and q.shape[0] == 1
        and 0 < q.shape[1] <= 64
        and k.shape == q.shape
        and k.dtype == q.dtype
        and v.ndim == 4
        and v.shape[:2] == q.shape[:2]
        and v.dtype == q.dtype
        and a.dtype == torch.bfloat16
        and b.dtype == torch.bfloat16
        and a.shape == v.shape[:3]
        and b.shape == a.shape
        and A_log.dtype == torch.float32
        and dt_bias.dtype == torch.float32
        and A_log.shape == (VALUE_HEADS,)
        and dt_bias.shape == (VALUE_HEADS,)
        and state.dtype == torch.float32
        and state.ndim == 4
        and state.shape[-3:] == (VALUE_HEADS, HEAD_DIM, HEAD_DIM)
        and cache_indices.dtype == torch.int32
        and cu_seqlens.dtype == torch.int32
        and cu_seqlens.numel() == cache_indices.numel() + 1
        and intermediate_states.numel() > 0
        and intermediate_states.dtype in (torch.bfloat16, torch.float32)
        and intermediate_indices.dtype == torch.int32
        and retrieve_parent_token.numel() > 0
        and retrieve_parent_token.dtype == torch.int32
        and _same(q.device, q, k, v, a, b, A_log, dt_bias, state, cache_indices,
                  cu_seqlens, intermediate_states, intermediate_indices,
                  retrieve_parent_token)
    ):
        return None
    mod = _packed_module()
    if mod is None:
        return None
    out = torch.empty(
        (1, q.shape[1], VALUE_HEADS, HEAD_DIM), dtype=torch.bfloat16,
        device=q.device,
    )
    return mod.gdn_verify(
        q, k, v, a, b, A_log, dt_bias, HEAD_DIM**-0.5, state, out,
        cache_indices, intermediate_states, intermediate_indices,
        retrieve_parent_token, cu_seqlens, True, False, 0,
    )


def conv_silu_qknorm(
    x: torch.Tensor,
    wconv: torch.Tensor,
    conv_state: torch.Tensor,
    q_scale: float,
) -> torch.Tensor | None:
    """conv1d(4 taps) + SiLU + l2norm of q and k, one launch.

    ``x`` [8192] bf16 this token's q|k|v row; ``wconv`` [8192, 4] bf16;
    ``conv_state`` [4, 8192] bf16 holds the 3-token history and is rolled
    forward in place. Returns the normalised ``proj`` [8192] bf16.
    """
    if not (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.numel() == CONV_DIM
        and wconv.shape == (CONV_DIM, 4)
        and wconv.dtype == torch.bfloat16
        and conv_state.shape == (4, CONV_DIM)
        and conv_state.dtype == torch.bfloat16
        and _same(x.device, x, wconv, conv_state)
    ):
        return None
    mod = _module()
    if mod is None:
        return None
    return mod.gdn_conv_silu_qknorm(x, wconv, conv_state, q_scale)


def delta_gated_norm_quant(
    proj: torch.Tensor,
    state: torch.Tensor,
    beta: torch.Tensor,
    decay: torch.Tensor,
    z: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Gated delta rule + gated RMS norm + per-token int8, one launch.

    ``state`` [VALUE_HEADS, 128, 128] f32 is updated in place. Returns
    ``(out_i8, scale, out_bf16)``.
    """
    if not (
        proj.is_cuda
        and proj.dtype == torch.bfloat16
        and proj.numel() == CONV_DIM
        and state.dtype == torch.float32
        and state.shape == (VALUE_HEADS, HEAD_DIM, HEAD_DIM)
        and beta.dtype == torch.float32
        and beta.numel() == VALUE_HEADS
        and decay.dtype == torch.float32
        and decay.numel() == VALUE_HEADS
        and z.dtype == torch.bfloat16
        and z.numel() == VALUE_HEADS * HEAD_DIM
        and norm_w.dtype == torch.bfloat16
        and norm_w.numel() == HEAD_DIM
        and _same(proj.device, proj, state, beta, decay, z, norm_w)
    ):
        return None
    mod = _module()
    if mod is None:
        return None
    out_i8, scale, out = mod.gdn_delta_gated_norm_quant(
        proj.contiguous(), state, beta, decay, z.reshape(-1), norm_w, eps)
    return out_i8, scale, out
