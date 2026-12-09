# SPDX-License-Identifier: Apache-2.0
"""HIP replacements for the three Triton kernels of the Qwen4 GDN decode path.

One for one, so each can be A/B'd against its Triton counterpart:

===============================  ==========================  ==================================
stage                            Triton (sglang)             HIP (this module)
===============================  ==========================  ==================================
conv1d + SiLU                    ``causal_conv1d_update``    ``conv1d_silu``
l2norm + gating + delta rule     ``fused_sigmoid_gating_``   ``sigmoid_gating_delta_rule``
                                 ``delta_rule_update``
gated RMS norm + int8 quant      ``rms_norm_gated``          ``rmsnorm_gated_quant``
===============================  ==========================  ==================================

Every entry point checks the geometry the kernels are compiled for (Qwen4-35B-A3B:
16 key heads, 32 value heads, head_dim 128, 4 conv taps, conv row 8192) and
returns ``None`` when the caller does not match, so the served path keeps Triton.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

_CSRC = Path(__file__).resolve().parent / "csrc"

KEY_HEADS = 16
VALUE_HEADS = 32
HEAD_DIM = 128
TAPS = 4
CONV_DIM = 2 * KEY_HEADS * HEAD_DIM + VALUE_HEADS * HEAD_DIM  # 8192


@lru_cache(maxsize=1)
def _module():
    from hcu_sglang.layers.gdn_fused.hip_ext import load

    try:
        return load(
            "qwen4_gdn_stages",
            {"qwen4_gdn_stages.hip": (_CSRC / "qwen4_gdn_stages.hip").read_text()},
        )
    except (RuntimeError, OSError) as exc:
        logger.warning("Qwen4 GDN HIP stages unavailable (%s)", exc)
        return None


def available() -> bool:
    return _module() is not None


def _ok(device, *tensors) -> bool:
    return all(t.device == device and t.is_contiguous() for t in tensors)


def conv1d_silu(x, w, conv_state) -> torch.Tensor | None:
    """conv1d(4 taps) + SiLU. ``conv_state`` [4, 8192] bf16 rolls forward."""
    if not (
        x.is_cuda and x.dtype == torch.bfloat16 and x.numel() == CONV_DIM
        and w.shape == (CONV_DIM, TAPS) and w.dtype == torch.bfloat16
        and conv_state.numel() == 4 * CONV_DIM
        and conv_state.dtype == torch.bfloat16
        and _ok(x.device, x, w, conv_state)
    ):
        return None
    mod = _module()
    return None if mod is None else mod.conv1d_silu(x.reshape(-1), w, conv_state)


def sigmoid_gating_delta_rule(
    q, k, v, a, b, A_log, dt_bias, state,
    *, q_scale: float | None = None,
    softplus_beta: float = 1.0, softplus_threshold: float = 20.0,
) -> torch.Tensor | None:
    """l2norm(q,k) + softplus gate + sigmoid beta + delta rule, one launch.

    ``state`` [32, 128, 128] f32 is updated in place. Shapes follow the Triton
    kernel: ``q``/``k`` [H, K] or [1, 1, H, K], ``v`` [HV, V], ``a``/``b`` [HV].
    """
    def flat(t, heads, dim):
        if t.numel() != heads * dim:
            return None
        return t.reshape(heads, dim) if t.numel() == heads * dim else None

    qf = flat(q, KEY_HEADS, HEAD_DIM) if q is not None else None
    kf = flat(k, KEY_HEADS, HEAD_DIM) if k is not None else None
    vf = flat(v, VALUE_HEADS, HEAD_DIM) if v is not None else None
    if qf is None or kf is None or vf is None:
        return None
    af = a.reshape(-1) if a.numel() == VALUE_HEADS else None
    bf = b.reshape(-1) if b.numel() == VALUE_HEADS else None
    if af is None or bf is None:
        return None
    if not (
        qf.dtype == kf.dtype == vf.dtype == torch.bfloat16
        and af.dtype == bf.dtype == torch.bfloat16
        and A_log.numel() == VALUE_HEADS and A_log.dtype == torch.float32
        and dt_bias.numel() == VALUE_HEADS and dt_bias.dtype == torch.float32
        and state.shape == (VALUE_HEADS, HEAD_DIM, HEAD_DIM)
        and state.dtype == torch.float32
        and _ok(qf.device, qf, kf, vf, af, bf, A_log, dt_bias, state)
    ):
        return None
    mod = _module()
    if mod is None:
        return None
    scale = HEAD_DIM ** -0.5 if q_scale is None else q_scale
    return mod.sigmoid_gating_delta_rule(
        qf, kf, vf, af, bf, A_log, dt_bias, state,
        scale, softplus_beta, softplus_threshold)


def rmsnorm_gated_quant(x, z, w, eps: float = 1e-6):
    """Gated RMS norm + per-token int8. Returns ``(int8, scale, bf16)``."""
    if not (
        x.is_cuda and x.dtype == torch.bfloat16
        and x.numel() == VALUE_HEADS * HEAD_DIM
        and z.numel() == x.numel() and z.dtype == torch.bfloat16
        and w.numel() == HEAD_DIM and w.dtype == torch.bfloat16
        and _ok(x.device, x, z, w)
    ):
        return None
    mod = _module()
    if mod is None:
        return None
    out_i8, scale, out_bf = mod.rmsnorm_gated_quant(
        x.reshape(-1), z.reshape(-1), w.reshape(-1), eps)
    return out_i8, scale, out_bf
