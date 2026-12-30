import torch
import triton
import triton.language as tl
from weakref import WeakKeyDictionary

_SUPPORTED = (
    (5120, (2048, 2048, 4096)),
    (5760, (2048, 2048, 4096)),
    (6400, (2048, 2048, 4096)),
    (10240, (512, 512, 1024)),
    (10240, (1024, 1024, 2048)),
    (16000, (2048, 2048, 4096)),
    (32000, (1024, 1024, 2048)),
)
_weights = WeakKeyDictionary()
_checks = WeakKeyDictionary()


@triton.jit
def _pad960(A, B):
    r = tl.program_id(0)
    j = tl.arange(0, 1024)
    line = tl.load(A + r * 960 + j, j < 960, 0)
    tl.store(B + r * 1024 + j, line)


def project(x, layers, codes):
    a, sa = codes
    m, k = a.shape
    if (m, tuple(layer.weight.shape[1] for layer in layers)) not in _SUPPORTED:
        return None
    if (
        k != 960
        or m < 1024
        or m > 32768
        or len(layers) != 3
        or a.dtype != torch.int8
        or sa.dtype != torch.float32
        or not a.is_contiguous()
        or not a.is_cuda
        or sa.shape != (m, 1)
        or not sa.is_contiguous()
        or x.dtype != torch.bfloat16
        or torch.cuda.is_current_stream_capturing()
        or any(
            layer.weight.shape[0] != 960
            or layer.weight.shape[1] % 256
            or layer.weight.dtype != torch.int8
            or layer.weight.stride() != (1, 960)
            or layer.weight_scale.dtype != torch.float32
            or layer.bias is not None
            or layer.weight_scale.shape != (layer.weight.shape[1], 1)
            or not layer.weight_scale.is_contiguous()
            or layer.quant_method.w8a8_strategy != 1
            for layer in layers
        )
    ):
        return None

    if (
        a.device.index != torch.cuda.current_device()
        or not torch.cuda.get_device_properties(a.device).gcnArchName.startswith("gfx936")
        or any(
            t.device != a.device or t.data_ptr() % 16
            for layer in layers
            for t in (a, sa, layer.weight, layer.weight_scale)
        )
    ):
        return None
    from lightop import gemmopt

    gemm = getattr(gemmopt, "gemm_w8a8_smooth", None)
    if gemm is None:
        return None
    key = (m, tuple((id(l.weight), id(l.weight_scale)) for l in layers))
    checked = _checks.setdefault(layers[0], {})
    count = checked.get(key, 0)
    if count < 0 or (count < 2 and torch.cuda.mem_get_info(a.device)[0] < 1200 * 1024**2):
        return None

    def reference():
        return tuple(l.quant_method.apply(l, x, input_quant_args=codes) for l in layers)

    ref = reference() if count < 2 else None
    try:
        aa = a.new_empty((m, 1024))
        _pad960[(m,)](a, aa, num_warps=2)
        outputs = []
        for layer in layers:
            cached = _weights.get(layer)
            if cached is None or cached[0] is not layer.weight:
                w = torch.nn.functional.pad(layer.weight.T, (0, 64)).T
                _weights[layer] = (layer.weight, w)
            else:
                w = cached[1]
            ok, y = gemm(aa, w, sa, layer.weight_scale, None, x.dtype, input_scale_first=True)
            if not ok or y is None or y.shape != (m, w.shape[1]) or y.dtype != x.dtype:
                checked[key] = -1
                return ref
            outputs.append(y)
    except (RuntimeError, TypeError, ValueError):
        checked[key] = -1
        return ref
    if ref is not None:
        checked[key] = count + 1 if all(torch.equal(u, v) for u, v in zip(outputs, ref)) else -1
        return ref
    return tuple(outputs)
