import torch
import triton
import triton.language as tl


@triton.jit
def _k32_conv_qkv(Q, K, V, W, Cache, Slots, Prefix, YQ, YK, YV, M,
                  D: tl.constexpr, CS: tl.constexpr, ST: tl.constexpr, SC: tl.constexpr,
                  TILE: tl.constexpr, BN: tl.constexpr):
    tile = tl.program_id(0)
    chan = tl.program_id(1) * BN
    lane = tl.arange(0, BN)
    slot = tl.load(Slots).to(tl.int64)
    if slot < 0:
        return
    base = tl.where(chan < D, Q, tl.where(chan < 2 * D, K, V))
    dst = tl.where(chan < D, YQ, tl.where(chan < 2 * D, YK, YV))
    stride = tl.where(chan < 2 * D, D, 2 * D)
    start = tl.where(chan < D, chan, tl.where(chan < 2 * D, chan - D, chan - 2 * D))
    ofs = tl.multiple_of(start, BN) + lane
    c = chan + lane
    p = base + ofs
    r = dst + ofs
    wt = W + 4 * c
    u0 = tl.load(wt)
    u1 = tl.load(wt + 1)
    u2 = tl.load(wt + 2)
    u3 = tl.load(wt + 3)
    t = tile * TILE
    if tile == 0:
        cache = Cache + slot * CS + c * SC
        init = tl.load(Prefix) > 0
        x0 = tl.load(cache, init, 0.).to(tl.float32)
        x1 = tl.load(cache + ST, init, 0.).to(tl.float32)
        x2 = tl.load(cache + 2 * ST, init, 0.).to(tl.float32)
        tail = p + (M - 3) * stride
        tl.store(cache, tl.load(tail))
        tl.store(cache + ST, tl.load(tail + stride))
        tl.store(cache + 2 * ST, tl.load(tail + 2 * stride))
    else:
        x0 = tl.load(p + (t - 3) * stride).to(tl.float32)
        x1 = tl.load(p + (t - 2) * stride).to(tl.float32)
        x2 = tl.load(p + (t - 1) * stride).to(tl.float32)
    xs = ()
    for i in tl.static_range(TILE):
        xs = xs + (tl.load(p + (t + i) * stride, t + i < M, 0.).to(tl.float32),)
    for i in tl.static_range(TILE):
        a = 0. + x0 * u0 + x1 * u1 + x2 * u2 + xs[i] * u3
        tl.store(r + (t + i) * stride, a / (1 + tl.exp(-a)), t + i < M)
        x0, x1, x2 = x1, x2, xs[i]


@triton.jit
def _k32_conv_qkv_pack(Q, K, V, W, Cache, Slots, Prefix, YQ, YK, YV, M,
                  D: tl.constexpr, CS: tl.constexpr, ST: tl.constexpr, SC: tl.constexpr,
                  TILE: tl.constexpr, BN: tl.constexpr):
    # One request per z coordinate. M is the common suffix length.
    seq = tl.program_id(2)
    tile = tl.program_id(0)
    chan = tl.program_id(1) * BN
    lane = tl.arange(0, BN)
    slot = tl.load(Slots + seq).to(tl.int64)
    if slot < 0:
        return
    base = tl.where(chan < D, Q, tl.where(chan < 2 * D, K, V))
    dst = tl.where(chan < D, YQ, tl.where(chan < 2 * D, YK, YV))
    stride = tl.where(chan < 2 * D, D, 2 * D)
    start = tl.where(chan < D, chan, tl.where(chan < 2 * D, chan - D, chan - 2 * D))
    ofs = tl.multiple_of(start, BN) + lane
    c = chan + lane
    p = base + seq * M * stride + ofs
    r = dst + seq * M * stride + ofs
    wt = W + 4 * c
    u0 = tl.load(wt)
    u1 = tl.load(wt + 1)
    u2 = tl.load(wt + 2)
    u3 = tl.load(wt + 3)
    t = tile * TILE
    if tile == 0:
        cache = Cache + slot * CS + c * SC
        init = tl.load(Prefix + seq) > 0
        x0 = tl.load(cache, init, 0.).to(tl.float32)
        x1 = tl.load(cache + ST, init, 0.).to(tl.float32)
        x2 = tl.load(cache + 2 * ST, init, 0.).to(tl.float32)
        tail = p + (M - 3) * stride
        tl.store(cache, tl.load(tail))
        tl.store(cache + ST, tl.load(tail + stride))
        tl.store(cache + 2 * ST, tl.load(tail + 2 * stride))
    else:
        x0 = tl.load(p + (t - 3) * stride).to(tl.float32)
        x1 = tl.load(p + (t - 2) * stride).to(tl.float32)
        x2 = tl.load(p + (t - 1) * stride).to(tl.float32)
    xs = ()
    for i in tl.static_range(TILE):
        xs = xs + (tl.load(p + (t + i) * stride, t + i < M, 0.).to(tl.float32),)
    for i in tl.static_range(TILE):
        z = 0. + x0 * u0 + x1 * u1 + x2 * u2 + xs[i] * u3
        tl.store(r + (t + i) * stride, z / (1 + tl.exp(-z)), t + i < M)
        x0, x1, x2 = x1, x2, xs[i]


def convolve(q, k, v, weight, cache, slots, prefix, *, count=1):
    if q.ndim != 2 or not q.is_cuda:
        return None
    rows, width = q.shape
    if (width not in (512, 1024, 2048) or not 1024 <= rows <= 32768
            or k.shape != q.shape or v.shape != (rows, 2 * width)
            or weight.shape != (4 * width, 4) or weight.dtype != torch.float32
            or not weight.is_contiguous() or cache.shape[1:] != (3, 4 * width)
            or cache.dtype != torch.bfloat16 or slots is None or slots.numel() != count
            or slots.dtype not in (torch.int32, torch.int64) or prefix is None or prefix.numel() != count
            or not all(t.dtype == torch.bfloat16 and t.is_contiguous() for t in (q, k, v))
            or not all(t.device == q.device for t in (k, v, weight, cache, slots, prefix))):
        return None
    if count > 1 and (not slots.is_contiguous() or not prefix.is_contiguous()
                      or rows % count or rows // count < 16):
        return None
    outputs = tuple(torch.empty_like(t) for t in (q, k, v))
    if count > 1:
        length = rows // count
        _k32_conv_qkv_pack[(triton.cdiv(length, 16), 4 * width // 256, count)](
            q, k, v, weight, cache, slots, prefix, *outputs, length, width, *cache.stride(),
            16, 256, num_warps=4,
        )
        return outputs
    _k32_conv_qkv[(triton.cdiv(rows, 32), 4 * width // 256)](
        q, k, v, weight, cache, slots, prefix, *outputs, rows, width, *cache.stride(),
        32, 256, num_warps=4,
    )
    return outputs


def conv_prefill(layer, batch, q, k, v, forget, beta, *, packed=False):
    from sglang.srt.model_executor.forward_context import get_attn_backend

    rows = q.size(0)
    count = batch.batch_size
    widths = batch.extend_seq_lens_cpu
    if count < 1 or widths is None or len(widths) != count:
        return None
    if count > 1 and (not packed or min(widths) < 16 or len(set(widths)) != 1):
        return None
    if (layer.activation != "silu" or not batch.forward_mode.is_extend_without_speculative()
            or not batch.logical_forward_mode.is_extend_without_speculative()
            or sum(widths) != rows or layer.bias is not None
            or batch.global_num_token_non_padded_cpu not in (None, rows)
            or (layer.head_q_dim, layer.head_k_dim, layer.head_v_dim) != (64, 64, 128)
            or layer.lower_bound != -5.0 or getattr(layer, "beta_scale", 1.0) != 1.0
            or not getattr(layer, "safe_gate", True) or torch.cuda.is_current_stream_capturing()):
        return None
    backend = getattr(get_attn_backend(), "linear_attn_backend", None)
    if not getattr(backend, "use_hcu_kda", False):
        return None
    meta = backend.forward_metadata
    if meta.has_mamba_track_mask:
        return None
    state = backend.state_layer_cache(layer.layer_id)
    outputs = convolve(q, k, v, layer.conv_weights, state.conv[0],
                       meta.mamba_cache_indices, batch.extend_prefix_lens, count=count)
    if outputs is None:
        return None
    q, k, v = outputs
    return backend.hcu_kernel.extend(
        beta_is_raw=True, forward_batch=batch,
        q=q.view(1, rows, -1, 64), k=k.view(1, rows, -1, 64),
        v=v.view(1, rows, -1, 128), g=forget.reshape(1, rows, -1, 64), beta=beta,
        ssm_states=state.temporal, cache_indices=meta.mamba_cache_indices,
        query_start_loc=meta.query_start_loc, A_log=layer.A_log, dt_bias=layer.dt_bias,
        beta_scale=1.0, lower_bound=layer.lower_bound, return_intermediate_state=False,
    )
