from contextlib import contextmanager
from contextvars import ContextVar
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .prefill import attend
from .routing import select_history, use_moba_topk


_slot_maps = ContextVar("k32_moba_slot_maps", default=None)
_SHARED = frozenset({
    (2, 32, 7920, 80), (2, 48, 7920, 80), (8, 32, 7920, 80),
    (8, 32, 31680, 320), (2, 3, 253440, 2560),
})


@contextmanager
def page_scope():
    token = _slot_maps.set({})
    try:
        yield
    finally:
        _slot_maps.reset(token)


@triton.jit
def _paged_pool(Keys, Slots, Routes, N, C, TILE: tl.constexpr):
    # Each row represents one four-token block, in logical order.
    rows = tl.program_id(0) * TILE + tl.arange(0, TILE)
    batch = tl.program_id(1)
    valid = rows < C
    col = tl.arange(0, 256)
    a = tl.load(Slots + batch * N + rows * 4, valid, 0).to(tl.int64)
    b = tl.load(Slots + batch * N + rows * 4 + 1, valid, 0).to(tl.int64)
    c = tl.load(Slots + batch * N + rows * 4 + 2, valid, 0).to(tl.int64)
    d = tl.load(Slots + batch * N + rows * 4 + 3, valid, 0).to(tl.int64)
    x0 = tl.load(Keys + a[:, None] * 256 + col[None, :]).to(tl.float32)
    x1 = tl.load(Keys + b[:, None] * 256 + col[None, :]).to(tl.float32)
    x2 = tl.load(Keys + c[:, None] * 256 + col[None, :]).to(tl.float32)
    x3 = tl.load(Keys + d[:, None] * 256 + col[None, :]).to(tl.float32)
    pooled = tl.reshape(((x0 + x1) + (x2 + x3)) * 0.25, (TILE * 8, 32))
    peak = tl.maximum(tl.max(tl.abs(pooled), 1), 1.e-4)
    scale = tl.exp2(tl.ceil(tl.log2(peak / 6.)))
    scaled = pooled / scale[:, None]
    mag = tl.abs(scaled)
    step = tl.where(mag < 2., .5, tl.where(mag < 4., 1., 2.))
    codes = tl.maximum(-6., tl.minimum(6., libdevice.nearbyint(scaled / step) * step))
    y = tl.reshape(codes * scale[:, None],(TILE, 256))
    tl.store(Routes + (batch * C + rows[:, None]) * 256 + col[None, :], y, valid[:, None])


def _pool(keys, slots, tile=4):
    b, n = slots.shape
    c = (n - 1) // 4
    routes = torch.empty((b, c, 256), device=keys.device, dtype=torch.float32)
    _paged_pool[(triton.cdiv(c, tile), b)](keys, slots, routes, n, c, tile, num_warps=4)
    return routes


class _Span(NamedTuple):
    prefix: int
    width: int
    first: int
    stop: int
    offset: int


def _tile(columns):
    return min(2048, max(64, (16 * 1024 ** 2) // columns))


def _spans(widths, prefixes, lo, hi):
    """Coalesce equal history lengths within this TP rank's consecutive query slice."""
    spans = []
    offset = 0
    for i, (width, history) in enumerate(zip(widths, prefixes)):
        left, right = max(offset, lo), min(offset + width, hi)
        if left < right:
            # The part before this rank's first query is already in the KV store.
            prefix = history + left - offset
            n = right - left
            length = prefix + n
            if history == 0 or prefix < 2048 or length > 1048576:
                return None
            columns = (length - 1) // 4
            limit = min(524288 // length, (32 * 1024 ** 2) // (columns * min(n, _tile(columns))))
            if (spans and spans[-1].prefix == prefix and spans[-1].width == n
                    and i - spans[-1].first < limit):
                spans[-1] = spans[-1]._replace(stop=i + 1)
            else:
                spans.append(_Span(prefix, n, i, i + 1, left - lo))
        offset += width
    return spans


def _select(q, keys, slots, width, prefix, route_query, tile_size=4):
    batch, length = slots.shape
    columns = (length - 1) // 4
    routes = _pool(keys, slots, tile_size)
    fused = use_moba_topk(q, columns, width, prefix)
    queries = route_query(q.mean(1, dtype=torch.float32), query=True).view(batch, width, 256)
    blocks = torch.empty((batch, width, 512), device=q.device, dtype=torch.int32)
    if not fused:
        positions = (torch.arange(width, device=q.device, dtype=torch.int32) + prefix) // 4
        candidates = torch.arange(columns, device=q.device, dtype=torch.int32)
    tile = _tile(columns)
    for start in range(0, width, tile):
        part = queries[:, start:start + tile]
        scores = torch.empty((batch, part.size(1), columns), device=q.device, dtype=torch.float32)
        # Keep the reference GEMM shape and reduction order. Batched GEMM on gfx936
        # changes scores near the top-k boundary for some actual model queries.
        for i in range(batch):
            torch.mm(part[i], routes[i].T, out=scores[i])
        if fused:
            select_history(scores, blocks, start, prefix)
        else:
            scores.masked_fill_(candidates >= positions[start:start + tile, None], -torch.inf)
            ids = scores.view(-1, columns).topk(511, sorted=False).indices
            blocks[:, start:start + tile, :511] = ids.view(batch, -1, 511)
        del scores
    if not fused:
        blocks[:, :, 511] = positions
    return blocks.view(-1, 512)


def paged_context(q, keys, values, table, requests, widths, prefixes, lo, hi, route_query, tp=1):
    """Read both history and current tokens through the request's own slot map after KV store."""
    if requests is None or not keys.is_contiguous() or not values.is_contiguous() or not q.numel():
        return None
    spans = _spans(widths, prefixes, lo, hi)
    if not spans:
        return None
    maps = _slot_maps.get()
    shared = (maps is not None and widths and prefixes
              and (tp, len(widths), prefixes[0], widths[0]) in _SHARED
              and len(set(widths)) == len(set(prefixes)) == 1)
    outputs = []
    for prefix, width, first, stop, start in spans:
        key = (table.data_ptr(), requests.data_ptr(), prefix + width, first, stop)
        slots = maps.get(key) if shared else None
        if slots is None:
            slots = table[:, :prefix + width].index_select(0, requests[first:stop].long()).contiguous()
            if shared:
                maps[key] = slots
        part = q[start:start + (stop - first) * width].contiguous()
        blocks = _select(part, keys, slots, width, prefix, route_query, 8 if shared else 4)
        outputs.append(attend(part, values, blocks, prefix, slots=slots))
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs)
