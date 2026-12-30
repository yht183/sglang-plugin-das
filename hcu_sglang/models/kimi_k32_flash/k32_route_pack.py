import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _pack(X, Y, groups, Q: tl.constexpr, R: tl.constexpr):
    g = tl.program_id(0) * R + tl.arange(0, R)
    idx = g[:, None] * 32 + tl.arange(0, 32)[None, :]
    x = tl.load(X + idx, g[:, None] < groups, 0.0).to(tl.float32)
    peak = tl.maximum(tl.max(tl.abs(x), 1), 1e-4)
    if Q:
        ratio = tl.div_rn(peak, 448.0)
    else:
        ratio = tl.div_rn(peak, 6.0)
    scale = tl.exp2(tl.ceil(tl.log2(ratio)))
    y = x / scale[:, None]
    if Q:
        step = tl.exp2(tl.floor(tl.log2(tl.maximum(tl.abs(y), 0.015625))) - 3.0)
        z = tl.maximum(-448.0, tl.minimum(448.0, libdevice.nearbyint(y / step) * step))
    else:
        step = tl.exp2(tl.floor(tl.log2(tl.maximum(tl.abs(y), 1.0))) - 1.0)
        z = tl.maximum(-6.0, tl.minimum(6.0, libdevice.nearbyint(y / step) * step))
    tl.store(Y + idx, z * scale[:, None], g[:, None] < groups)


def pack(x, query):
    assert x.dtype == torch.float32 and x.is_contiguous() and x.size(-1) == 256
    y = torch.empty_like(x)
    groups = x.numel() // 32
    _pack[(triton.cdiv(groups, 16),)](x, y, groups, query, 16, num_warps=4)
    return y
