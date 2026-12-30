import torch

_SOLUTIONS = {
    (5760, 2048, 4352): 11765,
    (5760, 4096, 4352): 11765,
    (5760, 4352, 2048): 11765,
    (5760, 4352, 4096): 11765,
    (6400, 2048, 4352): 11765,
    (6400, 4096, 4352): 11765,
    (6400, 4352, 2048): 11765,
    (6400, 4352, 4096): 11765,
    (10240, 1024, 4352): 11765,
    (10240, 2048, 4352): 11765,
    (10240, 4352, 1024): 11765,
    (10240, 4352, 2048): 11765,
    (16000, 2048, 4352): 11765,
    (16000, 4096, 4352): 11782,
    (16000, 4352, 2048): 11784,
    (16000, 4352, 4096): 11782,
}

_checked = {}
_blocked = set()


def tested_mm(fn, a, b, sa, sb, dtype, bias, best_config):
    m, k = a.shape
    n = b.shape[1]
    shape = m, k, n
    sol = _SOLUTIONS.get(shape)

    def stock():
        return fn(a, b, scale_a=sa, scale_b=sb, out_dtype=dtype, bias=bias, best_config=best_config)

    if (
        not sol
        or bias is not None
        or dtype != torch.bfloat16
        or not a.is_cuda
        or not a.is_contiguous()
        or not sa.is_contiguous()
        or not sb.is_contiguous()
        or a.dtype != torch.int8
        or b.dtype != torch.int8
        or b.shape[0] != k
        or b.stride() != (1, k)
        or sa.dtype != torch.float32
        or sb.dtype != torch.float32
        or sa.shape != (m, 1)
        or sb.shape != (n, 1)
        or any(t.device != a.device or t.data_ptr() % 16 for t in (a, b, sa, sb))
        or a.device.index != torch.cuda.current_device()
        or torch.cuda.is_current_stream_capturing()
        or not getattr(torch.cuda.get_device_properties(a.device), "gcnArchName", "").startswith(
            "gfx936"
        )
    ):
        return stock()
    key = (a.device, shape)
    if key in _blocked:
        return stock()
    from lightop import gemmopt

    lt = getattr(gemmopt, "_int8_blaslt_scaled_mm", None)
    if lt is None:
        return stock()
    obj = (key, b.data_ptr(), sb.data_ptr())
    count = _checked.get(obj, 0)
    if count < 2 and torch.cuda.mem_get_info(a.device)[0] < 1200 * 1024**2:
        return stock()
    expected = stock() if count < 2 else None
    try:
        out = lt(a, b, sa, sb, sol)
    except (RuntimeError, ValueError, TypeError):
        out = None
    if out is None or out.dtype != dtype or out.shape != (m, n):
        _blocked.add(key)
        return expected if expected is not None else stock()
    if expected is not None:
        if torch.equal(out, expected):
            _checked[obj] = count + 1
        else:
            _blocked.add(key)
        return expected
    return out
