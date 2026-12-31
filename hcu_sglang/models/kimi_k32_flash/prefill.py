from itertools import accumulate

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


def can_share_quant(x, *layers):
    from hcu_sglang.layers.quantization.slimquant_w4a8 import SlimQuantW4A8Int8LinearMethod

    return (x.ndim == 2 and x.dtype == torch.bfloat16 and x.is_contiguous()
            and all(isinstance(layer.quant_method, SlimQuantW4A8Int8LinearMethod)
                    and layer.bias is None and layer.weight.size(0) == x.size(1)
                    for layer in layers))


def shared_quant(x, *layers):
    from hcu_sglang.layers.quantization.slimquant_w4a8 import per_token_quant_int8

    return per_token_quant_int8(x) if can_share_quant(x, *layers) else None


def project_with_shared_quant(x, *layers, codes=None):
    if codes is None:
        codes = shared_quant(x, *layers)
    if codes is None:
        return tuple(layer(x)[0] for layer in layers)
    if len(layers) == 3 and x.size(1) == 960:
        from .serving import fast_prefill

        if fast_prefill():
            from .k32_pad960 import project
            result = project(x, layers, codes)
            if result is not None:
                return result
    return tuple(layer.quant_method.apply(layer, x, input_quant_args=codes) for layer in layers)


def native_kda(q, k, v, g, beta, a_log, dt_bias, states, indices, offsets, *,
               extend_seq_lens_cpu=None):
    import flash_kda

    out = torch.empty_like(v, memory_format=torch.contiguous_format)
    cu = offsets.to(dtype=torch.int64).contiguous() if indices.numel() > 1 else None
    cu_cpu = None
    if cu is not None and isinstance(extend_seq_lens_cpu, (list, tuple)):
        lengths = extend_seq_lens_cpu
        if len(lengths) == indices.numel() and all(isinstance(n, int) and n >= 0 for n in lengths):
            offsets_cpu = list(accumulate(lengths, initial=0))
            if offsets_cpu[-1] == q.shape[1]:
                cu_cpu = offsets_cpu
    flash_kda.fwd(
        q.contiguous(), k.contiguous(), v.contiguous(), g.to(q.dtype).contiguous(),
        beta.to(q.dtype).contiguous(), 64**-0.5, out, a_log.reshape(-1).float().contiguous(),
        dt_bias.reshape(-1, 64).float().contiguous(), -5.0, states, states,
        cu_seqlens=cu, cu_seqlens_cpu=cu_cpu,
        state_indices=indices.reshape(-1).int().contiguous(),
    )
    return out


@triton.jit(do_not_specialize_on_alignment=["Codes"])
def _mix_kernel(Sources, Score, Project, Norm, Output, EPS: tl.constexpr,
                N: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr, Codes=None, Scales=None):
    col = tl.arange(0, BLOCK)
    row = tl.program_id(0)
    offsets = row * H + col
    valid = col < H
    score = tl.load(Score + col, valid, 0).to(tl.float32)
    project = tl.load(Project + col, valid, 0).to(tl.float32)
    w = score * project
    x = tl.load(Sources[0] + offsets, valid, 0).to(tl.float32)
    peak = tl.sum(x * w, 0) * tl.rsqrt(tl.sum(x * x, 0) / H + EPS)
    total = 1.0
    acc = x
    for i in tl.static_range(1, N):
        v = tl.load(Sources[i] + offsets, valid, 0).to(tl.float32)
        s = tl.sum(v * w, 0) * tl.rsqrt(tl.sum(v * v, 0) / H + EPS)
        new_peak = tl.maximum(s, peak)
        old_weight = tl.exp(peak - new_peak)
        new_weight = tl.exp(s - new_peak)
        acc = acc * old_weight + v * new_weight
        total = total * old_weight + new_weight
        peak = new_peak
    acc = acc / total
    if Norm is not None:
        scale = tl.rsqrt(tl.sum(acc * acc, 0) / H + EPS)
        acc = acc * scale * tl.load(Norm + col, valid, 0).to(tl.float32)
    if Codes is None:
        tl.store(Output + offsets, acc, valid)
    else:
        y = acc.to(tl.bfloat16)
        if Output is not None:
            tl.store(Output + offsets, y, valid)
        v = tl.where(valid, y.to(tl.float32), 0.0)
        amax = tl.maximum(tl.max(tl.abs(v), 0), 1.e-10)
        q = libdevice.nearbyint(v * (127 / amax)).to(tl.int8)
        tl.store(tl.multiple_of(Codes, 8) + offsets, q, valid)
        tl.store(Scales + row, amax / 127)


def mix_quant(x, blocks, score, project, eps, norm, *, keep_hidden):
    rows, h = x.shape
    output = torch.empty_like(x) if keep_hidden else None
    codes = torch.empty_like(x, dtype=torch.int8)
    scales = torch.empty((rows, 1), device=x.device, dtype=torch.float32)
    sources = tuple(t.contiguous() for t in (*blocks, x))
    _mix_kernel[(rows,)](sources, score, project, norm, output, eps,
                         len(sources), h, triton.next_power_of_2(h), codes, scales, num_warps=4)
    return output, (codes, scales)


def mix(x, blocks, score, project, eps, norm):
    rows, h = x.shape
    sources = tuple(t.contiguous() for t in (*blocks, x))
    output = torch.empty_like(sources[-1])
    _mix_kernel[(rows,)](sources, score, project, norm, output, eps,
                         len(sources), h, triton.next_power_of_2(h), num_warps=4)
    return output


def reduce_and_mix(x, partial, blocks, score, project, eps, norm, group, parts, starts_block):
    rows, width = partial.shape
    size = (rows + parts - 1) // parts
    chunks = partial.split(size)
    pending = [torch.distributed.all_reduce(t, group=group, async_op=True) for t in chunks]
    if starts_block:
        blocks.append(x)
    residual = partial if starts_block else torch.empty_like(partial)
    output = torch.empty_like(partial)
    sources = tuple(b.contiguous() for b in blocks) + (residual,)
    for i, (chunk, work) in enumerate(zip(chunks, pending)):
        span = slice(i * size, i * size + chunk.size(0))
        work.wait()
        if not starts_block:
            torch.add(x[span], chunk, out=residual[span])
        _mix_kernel[(chunk.size(0),)](
            tuple(t[span] for t in sources), score, project, norm, output[span], eps,
            len(sources), width, triton.next_power_of_2(width), num_warps=4,
        )
    return residual, output


@triton.jit
def _attend_kernel(Q, Values, Blocks, Output, prefix, H: tl.constexpr, D: tl.constexpr,
                   TOP: tl.constexpr, CHUNK: tl.constexpr, BN: tl.constexpr,
                   Slots=None, N=0, W=1):
    row = tl.program_id(0)
    pos = row + prefix if Slots is None else row % W + prefix
    head = tl.arange(0, H)
    d = tl.arange(0, D)
    qoffs = (row * H + head[:, None]) * D + d[None, :]
    q = tl.load(Q + qoffs)
    acc = tl.zeros((H, D), tl.float32)
    peak = tl.full((H,), -float("inf"), tl.float32)
    total = tl.zeros((H,), tl.float32)
    length = tl.minimum(pos + 1, CHUNK * TOP)
    for start in range(0, length, BN):
        offsets = start + tl.arange(0, BN)
        if Blocks is not None:
            if pos >= CHUNK * TOP:
                block = tl.load(Blocks + row * TOP + offsets // CHUNK)
                tokens = block * CHUNK + offsets % CHUNK
            else:
                tokens = offsets
        else:
            tokens = offsets
        valid = tokens <= pos
        if Slots is not None:
            tokens = tl.load(Slots + row // W * N + tokens, valid, 0).to(tl.int64)
        v = tl.load(Values + tokens[:, None] * D + d[None, :], valid[:, None], 0)
        if v.dtype == tl.uint8:
            v = v.to(tl.float8e5, bitcast=True).to(tl.float32).to(q.dtype)
        logits = tl.dot(q, tl.trans(v)) * (1.4426950408889634 / 16.0)
        logits = tl.where(valid[None, :], logits, -float("inf"))
        new_peak = tl.maximum(peak, tl.max(logits, 1))
        p = tl.exp2(logits - new_peak[:, None])
        old_weight = tl.exp2(peak - new_peak)
        total = total * old_weight + tl.sum(p, 1)
        acc = tl.dot(p.to(v.dtype), v, acc * old_weight[:, None])
        peak = new_peak
    tl.store(Output + qoffs, acc / total[:, None])


def attend(q, values, blocks, prefix, *, slots=None):
    if values.dtype == torch.float8_e5m2:
        values = values.view(torch.uint8)
    elif values.dtype != q.dtype:
        raise ValueError("Expected native or E5M2 attention values")
    output = torch.empty_like(q)
    length = slots.size(1) if slots is not None else 0
    width = length - prefix if slots is not None else 1
    _attend_kernel[(q.size(0),)](q, values, blocks, output, prefix, 32, 256, 512, 4, 32,
                                 slots, length, width, num_warps=4, num_stages=1)
    return output


@triton.jit
def _k32_residual(A, B, C, Out, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    a = tl.load(A + i, valid, 0.).to(tl.float32)
    b = tl.load(B + i, valid, 0.).to(tl.float32)
    c = tl.load(C + i, valid, 0.).to(tl.float32)
    t = (a + b).to(tl.bfloat16).to(tl.float32)
    tl.store(Out + i, t + c, valid)


def add_residual(residual, shared, routed):
    if not all(t.is_contiguous() and t.dtype == torch.bfloat16 and t.shape == residual.shape
               and t.device == residual.device for t in (residual, shared, routed)):
        return residual + (shared + routed)
    out = torch.empty_like(residual)
    n = out.numel()
    _k32_residual[(triton.cdiv(n, 4096),)](shared, routed, residual, out, n, 4096, num_warps=4)
    return out
