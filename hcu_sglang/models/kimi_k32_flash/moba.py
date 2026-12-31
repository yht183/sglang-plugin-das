# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os

import torch
from torch import nn

from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.model_executor.forward_context import get_kv_layers, get_req_to_token_pool
from sglang.srt.runtime_context import get_parallel

from . import VERIFY_WIDTH
from .layout import query_layout, query_slice
from .serving import benchmark_mode, benchmark_seed, fast_prefill


def _round_float(x, mantissa, min_exponent, limit):
    magnitude = x.abs().clamp(min=2.0**min_exponent)
    step = torch.exp2(torch.floor(torch.log2(magnitude)) - mantissa)
    return (torch.round(x / step) * step).clamp(-limit, limit)


def _nvfp4_values(key):
    groups = key.float().unflatten(-1, (-1, 16))
    peak = groups.abs().amax(-1, keepdim=True)

    def candidate(denom):
        scale = _round_float(peak / denom, 3, -6, 448)
        normalized = groups / scale.masked_fill(scale == 0, 1)
        values = _round_float(normalized, 1, 0, 6) * scale
        return values, (values - groups).square().sum(-1, keepdim=True)

    a, error_a = candidate(6)
    b, error_b = candidate(4)
    return torch.where(error_b < error_a, b, a).flatten(-2).to(key.dtype)


def _routing_values(x, *, query):
    if (fast_prefill()
            and x.is_cuda and x.dtype == torch.float32 and x.is_contiguous()
            and x.numel() and x.size(-1) == 256
            and not torch.cuda.is_current_stream_capturing()
            and getattr(torch.cuda.get_device_properties(x.device), "gcnArchName", "").startswith("gfx936")):
        from .k32_route_pack import pack
        return pack(x, query)

    groups = x.unflatten(-1, (-1, 32))
    peak = groups.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(peak / (448 if query else 6))))
    scaled = groups / scale
    rounded = _round_float(scaled, 3, -6, 448) if query else _round_float(scaled, 1, 0, 6)
    return (rounded * scale).flatten(-2)


def _attend(q, keys, values, chunk, topk, *, save_anchor=False, reuse=None):
    rows, heads, dim = q.shape
    length = keys.size(0)
    prefix = length - rows
    if prefix < 0:
        raise ValueError("MoBA query extends beyond its sequence")
    output = torch.empty_like(q)
    columns = (length - 1) // chunk
    sparse = columns >= topk
    anchor = None
    if sparse and reuse is None:
        pooled = keys[: columns * chunk].view(columns, chunk, dim).mean(1, dtype=torch.float32)
        routes = _routing_values(pooled, query=False)
        ids = torch.arange(columns, device=q.device)
    if sparse:
        offsets = torch.arange(chunk, device=q.device)
    if save_anchor:
        ranked = torch.empty(0, dtype=torch.long, device=q.device)
        if columns >= topk - 1 and columns:
            if not sparse:
                pooled = keys[: columns * chunk].view(columns, chunk, dim).mean(1, dtype=torch.float32)
                routes = _routing_values(pooled, query=False)
            last = _routing_values(q[-1].mean(0, dtype=torch.float32), query=True)
            ranked = (routes @ last).argsort(descending=True, stable=True)[:topk - 1].clone()
        anchor = (length, columns, ranked)
    for start in range(0, rows, 64):
        part = q[start : start + 64]
        positions = torch.arange(part.size(0), device=q.device) + start + prefix
        if sparse:
            current = positions[:, None] // chunk
            if reuse is not None:
                _, saved, ranked = reuse
                recent = torch.arange(saved, columns, device=q.device)
                chosen = torch.cat((ranked[: topk - 1 - recent.numel()], recent))[None, :]
                if chosen.size(1) != topk - 1:
                    raise ValueError("Incomplete K3.2 Eagle3 route history")
            else:
                route_q = _routing_values(part.mean(1, dtype=torch.float32), query=True)
                scores = route_q @ routes.T
                scores.masked_fill_(ids >= current, -torch.inf)
                chosen = scores.topk(topk - 1, sorted=False).indices
                if save_anchor and start + part.size(0) == rows:
                    chosen[-1] = anchor[2]
            blocks = torch.cat((chosen.masked_fill(chosen >= current, -1), current), dim=1)
            tokens = (blocks[:, :, None] * chunk + offsets).flatten(1)
            valid = (tokens >= 0) & (tokens <= positions[:, None])
            selected = values[tokens.masked_fill(~valid, 0)]
            logits = torch.bmm(part.float(), selected.float().transpose(1, 2))
        else:
            end = prefix + start + part.size(0)
            selected = values[:end]
            valid = torch.arange(end, device=q.device) <= positions[:, None]
            logits = part.float() @ selected.float().T
        logits.mul_(dim**-0.5).masked_fill_(~valid[:, None, :], -torch.inf)
        output[start : start + part.size(0)] = logits.softmax(-1) @ selected.float()
    return output, anchor


def _check_pool(keys, values, k):
    if (keys.shape[1:] != (1, 256) or k.shape[1:] != keys.shape[1:]
            or keys.shape != values.shape or keys.dtype != values.dtype
            or keys.dtype not in (k.dtype, torch.float8_e5m2)):
        raise ValueError("Expected matching native or E5M2 one-head MoBA pools")


def _encode(x, dtype):
    if dtype == x.dtype:
        return x
    from hcu_adapter.kernels.mha_e5m2_cache_triton import encode_e5m2

    return encode_e5m2(x)


def _history(keys, values, slots, dtype):
    if keys.dtype == dtype:
        return keys[slots, 0], values[slots, 0]
    from hcu_adapter.kernels.mha_e5m2_cache_triton import gather_e5m2_kv

    k, v = gather_e5m2_kv(keys, values, slots, dtype)
    return k[:, 0], v[:, 0]


def _paged_moba(layer, q, k, batch, chunk, topk, history, generator):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("K3.2 eager MoBA requires CUDA graphs disabled")
    widths, valid = query_layout(batch, q.size(0))
    router = get_kv_layers()
    k_cache, v_cache = router.read(layer.layer_id).kv()
    _check_pool(k_cache, v_cache, k)
    dtype = k_cache.dtype
    values = _nvfp4_values(k)
    loc = KVWriteLoc.for_batch(batch)
    if batch.forward_mode.is_draft_extend_v2():
        mask = torch.arange(VERIFY_WIDTH, device=q.device) < batch.spec_info.num_accept_tokens[:, None]
        mask = mask.flatten()
        loc = KVWriteLoc(loc.loc[mask], physical=loc.physical)
        write_k, write_v = k[mask], values[mask]
    else:
        write_k, write_v = k, values
    router.layer(layer.layer_id).store(
        layer, loc, _encode(write_k, dtype), _encode(write_v, dtype)
    )
    table = get_req_to_token_pool().req_to_token
    output = torch.zeros_like(q)
    requests = batch.req_pool_indices.tolist()
    positions = batch.positions.tolist()
    start = 0
    for request, width, rows in zip(requests, widths, valid):
        prefix = positions[start]
        if prefix < 0 or positions[start:start + rows] != list(range(prefix, prefix + rows)):
            raise ValueError("K3.2 requires contiguous single-chain positions")
        slots = table[request, :prefix].long()
        if generator is not None and batch.forward_mode.is_extend_without_speculative():
            for tile in slots.split(4096):
                random_keys = torch.randn(
                    (tile.numel(), 256), device=k.device, dtype=k.dtype, generator=generator
                )
                for pool, data in ((k_cache, random_keys), (v_cache, _nvfp4_values(random_keys))):
                    pool.view(torch.uint8)[tile, 0] = _encode(data, dtype).view(torch.uint8)
        span = slice(start, start + rows)
        prev_k, prev_v = _history(k_cache, v_cache, slots, k.dtype)
        keys = torch.cat((prev_k, k[span, 0]))
        vals = torch.cat((prev_v, values[span, 0]))
        save = history is not None and not batch.forward_mode.is_decode()
        reuse = None
        if history is not None and not save:
            reuse = history.get(request)
            if reuse is None or prefix - reuse[0] not in (0, 1):
                raise ValueError("Missing or stale Eagle3 MoBA anchor")
        output[span], anchor = _attend(
            q[span], keys, vals, chunk, topk, save_anchor=save, reuse=reuse
        )
        if save:
            history[request] = anchor
        start += width
    return output


def _prefill_attention(q, keys, values):
    from .prefill import attend

    prefix = keys.size(0) - q.size(0)
    columns = (keys.size(0) - 1) // 4
    blocks = None
    if columns >= 512:
        pooled = keys[: columns * 4].view(columns, 4, 256).mean(1, dtype=torch.float32)
        routes = _routing_values(pooled, query=False)
        ids = torch.arange(columns, device=q.device, dtype=torch.int32)
        blocks = torch.empty((q.size(0), 512), device=q.device, dtype=torch.int32)
        tile = min(2048, max(64, (16 * 1024**2) // columns))
        for start in range(0, q.size(0), tile):
            part = q[start:start + tile]
            current = (torch.arange(part.size(0), device=q.device, dtype=torch.int32)
                       + start + prefix)[:, None] // 4
            scores = _routing_values(part.mean(1, dtype=torch.float32), query=True) @ routes.T
            scores.masked_fill_(ids >= current, -torch.inf)
            selected = scores.topk(511, sorted=False).indices
            blocks[start:start + part.size(0), :511] = selected
            blocks[start:start + part.size(0), 511:] = current
    return attend(q.contiguous(), values.contiguous(), blocks, prefix)


class KimiK32MoBA(nn.Module):
    def __init__(self, config, layer_id, quant_config, prefix, *, draft=False):
        super().__init__()
        hidden, self.heads = config.hidden_size, config.num_attention_heads
        width = self.heads * config.head_dim
        self.history = {} if draft else None
        self.benchmark = benchmark_mode()
        self.fast = fast_prefill() and not draft
        self.paged_prefill = (
            self.fast
            and getattr(torch.cuda.get_device_properties(torch.cuda.current_device()),
                        "gcnArchName", "").startswith("gfx936")
        )
        self.pool_ready = False
        self.generator = None
        self.seed = 6400 + layer_id + 100 * int(draft)
        self.chunk = config.moba_config["block_size"]
        self.topk = config.moba_config["topk"]
        self.query = ReplicatedLinear(
            hidden, width, bias=False, quant_config=quant_config, prefix=f"{prefix}.query"
        )
        self.key = ReplicatedLinear(
            hidden, config.head_dim, bias=False, quant_config=quant_config, prefix=f"{prefix}.key"
        )
        self.dense = ReplicatedLinear(
            width, hidden, bias=False, quant_config=quant_config, prefix=f"{prefix}.dense"
        )
        self.output_gate_proj = nn.Sequential(
            nn.Linear(hidden, 192, bias=False), nn.Linear(192, width, bias=True)
        )
        self.output_norm = RMSNorm(config.head_dim, eps=config.rms_norm_eps)
        self.attn = RadixAttention(self.heads, config.head_dim, config.head_dim**-0.5, 1, layer_id)
        h = torch.ones(1, 1, dtype=torch.float32)
        for _ in range(4):
            h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
        self.register_buffer("rotation", h * 0.25, persistent=False)

    def _rotate(self, x):
        return (x.float().reshape(-1, 16) @ self.rotation).view_as(x).to(x.dtype)

    def _query(self, x):
        main, tail = self.query(x)[0].split([self.heads * 192, self.heads * 64], dim=-1)
        return torch.cat(
            (main.reshape(-1, self.heads, 192), tail.reshape(-1, self.heads, 64)), dim=-1
        )

    def _prefill(self, x, batch, k):
        widths, _ = query_layout(batch, x.size(0))
        prefixes = batch.extend_prefix_lens_cpu
        if prefixes is None or len(prefixes) != len(widths):
            raise ValueError("Missing K3.2 prefill prefix lengths")
        router = get_kv_layers()
        k_cache, v_cache = router.read(self.attn.layer_id).kv()
        _check_pool(k_cache, v_cache, k)
        dtype = k_cache.dtype
        if not self.pool_ready:
            for begin in range(0, k_cache.size(0), 8192):
                tile = k_cache[begin:begin + 8192]
                sample = tile if dtype == k.dtype else torch.empty_like(tile, dtype=k.dtype)
                sample.normal_(generator=self.generator)
                if sample is not tile:
                    tile.copy_(_encode(sample, dtype))
                v_cache[begin:begin + 8192].copy_(_encode(_nvfp4_values(sample), dtype))
            self.pool_ready = True
        keys_in, vals_in = _encode(k, dtype), _encode(_nvfp4_values(k), dtype)
        router.layer(self.attn.layer_id).store(
            self.attn, KVWriteLoc.for_batch(batch), keys_in, vals_in
        )
        total = x.size(0)
        group = get_parallel().attn_tp_group
        lo, hi, stride = query_slice(total, group.rank_in_group, group.world_size)
        local = x[lo:hi]
        q = self._rotate(self._query(local))
        table = get_req_to_token_pool().req_to_token
        context = None
        if self.paged_prefill and self.chunk == 4 and self.topk == 512:
            from .paged_moba import paged_context

            context = paged_context(
                q, k_cache, v_cache, table, batch.req_pool_indices, widths, prefixes, lo, hi, _routing_values, group.world_size,
            )
        if context is None:
            requests = batch.req_pool_indices_cpu
            if requests is None:
                requests = batch.req_pool_indices.tolist()
            contexts = []
            k, values = keys_in.to(k.dtype), vals_in.to(k.dtype)
            start = 0
            for req, width, prefix in zip(requests, widths, prefixes):
                end = start + width
                left, right = max(start, lo), min(end, hi)
                if left < right:
                    keys, vals = k[start:right, 0], values[start:right, 0]
                    if prefix:
                        slots = table[int(req), :prefix].long()
                        prev_k, prev_v = _history(k_cache, v_cache, slots, k.dtype)
                        keys = torch.cat((prev_k, keys))
                        vals = torch.cat((prev_v, vals))
                    contexts.append(_prefill_attention(q[left - lo:right - lo], keys, vals))
                start = end
            context = contexts[0] if len(contexts) == 1 else torch.cat(contexts)
        output = self._project(local, context)
        if stride == total:
            return output
        if hi - lo < stride:
            output = torch.nn.functional.pad(output, (0, 0, 0, stride - (hi - lo)))
        return group.all_gather(output.contiguous(), dim=0)[:total]

    def forward(self, x, batch):
        k = self.key(x)[0].unsqueeze(1)
        if self.benchmark and self.generator is None:
            self.generator = torch.Generator(device=x.device).manual_seed(benchmark_seed(self.seed, split=True))
        if self.fast and batch.forward_mode.is_extend_without_speculative():
            return self._prefill(x, batch, self._rotate(k))
        q = self._query(x)
        context = _paged_moba(
            self.attn, self._rotate(q), self._rotate(k), batch, self.chunk, self.topk,
            self.history, self.generator,
        )
        return self._project(x, context)

    def _project(self, x, context):
        normed = self.output_norm(self._rotate(context).view(-1, 256)).view(x.size(0), -1)
        return self.dense(normed * self.output_gate_proj(x).sigmoid())[0]


class KimiK32DecodeMoBA(KimiK32MoBA):
    def __init__(self, config, layer_id, quant_config, prefix):
        if os.getenv("SGLANG_HCU_SHARED_KV", "0") == "1":
            raise ValueError("K3.2 disaggregated MoBA requires separate K and V caches")
        super().__init__(config, layer_id, quant_config, prefix)

    def forward(self, positions, hidden_states, forward_batch):
        mode = getattr(forward_batch, "_original_forward_mode", None) or forward_batch.forward_mode
        if hidden_states.shape[0] == 0 or mode.is_idle():
            return hidden_states
        return super().forward(hidden_states, forward_batch)
