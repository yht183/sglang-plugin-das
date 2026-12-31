import unittest
from unittest.mock import patch

import torch

from hcu_sglang.models.kimi_k32_flash.conv import convolve
from hcu_sglang.models.kimi_k32_flash.prefill import add_residual, mix, mix_quant, reduce_and_mix
from hcu_sglang.models.kimi_k32_flash.routing import capture_routing, select_random, wrap_align


@unittest.skipUnless(torch.cuda.is_available() and
                     torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx936"), "gfx936")
class K32RoutingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1234)

    def test_paged_moba(self):
        from hcu_sglang.models.kimi_k32_flash.moba import _prefill_attention, _routing_values
        from hcu_sglang.models.kimi_k32_flash.paged_moba import _pool, _spans, paged_context

        self.assertIsNone(_spans([80], [2047], 0, 80))
        self.assertIsNone(_spans([80], [1048512], 0, 80))
        self.assertTrue(_spans([4096], [995904], 0, 4096))
        self.assertIsNone(_spans([8000], [0], 4000, 8000))
        for batch, width, length, skip in ((6, 80, 8000, 0), (4, 320, 32000, 0),
                                            (1, 1280, 128000, 0), (3, 83, 8211, 21)):
            keys = torch.randn(batch * length, 1, 256, dtype=torch.bfloat16, device="cuda")
            values = torch.randn_like(keys)
            table = torch.randperm(batch * length, dtype=torch.int32, device="cuda").view(batch, length)
            requests = torch.arange(batch - 1, -1, -1, device="cuda")
            slots = table.index_select(0, requests)
            columns = (length - 1) // 4
            pooled = keys[slots[:, :4 * columns], 0].view(batch, columns, 4, 256).mean(2, dtype=torch.float32)
            expected = _routing_values(pooled, query=False)
            torch.testing.assert_close(_pool(keys, slots), expected, rtol=0, atol=0)
            hi = batch * width - skip
            q = torch.randn(hi - skip, 32, 256, device="cuda", dtype=keys.dtype)
            actual = paged_context(q, keys, values, table, requests, [width] * batch,
                                   [length - width] * batch, skip, hi, _routing_values)
            parts = []
            for i in range(batch):
                left, right = max(skip, i * width), min(hi, (i + 1) * width)
                selected = slots[i, :length - width + right - i * width]
                parts.append(_prefill_attention(q[left - skip:right - skip], keys[selected, 0], values[selected, 0]))
            torch.testing.assert_close(actual, torch.cat(parts), rtol=0, atol=0)

    def test_moba_e5m2(self):
        from hcu_sglang.models.kimi_k32_flash.moba import (
            _check_pool, _encode, _history, _nvfp4_values, _routing_values,
        )
        from hcu_sglang.models.kimi_k32_flash.paged_moba import paged_context

        dtype = torch.float8_e5m2
        for batch, length, width in ((2, 8223, 79), (1, 128000, 64),
                                     (1, 512000, 17), (1, 1000000, 16)):
            keys = torch.randn(batch * length, 1, 256, device="cuda", dtype=torch.bfloat16)
            values = torch.empty_like(keys)
            for start in range(0, keys.size(0), 8192):
                sl = slice(start, start + 8192)
                values[sl] = _nvfp4_values(keys[sl])
            k, v = _encode(keys, dtype), _encode(values, dtype)
            _check_pool(k, v, keys)
            with self.assertRaises(ValueError):
                _check_pool(k, values, keys)
            table = torch.randperm(batch * length, dtype=torch.int32, device="cuda").view(batch, length)
            requests = torch.arange(batch - 1, -1, -1, device="cuda")
            slots = table[0, ::3]
            restored = _history(k, v, slots, keys.dtype)
            for actual, pool in zip(restored, (k, v)):
                torch.testing.assert_close(actual, pool.to(keys.dtype)[slots, 0], rtol=0, atol=0)
            q = torch.randn(batch * width, 32, 256, device="cuda", dtype=keys.dtype)
            args = (table, requests, [width] * batch, [length - width] * batch,
                    0, batch * width, _routing_values)
            result = paged_context(q, k, v, *args)
            expected = paged_context(q, k.to(keys.dtype), v.to(keys.dtype), *args)
            self.assertIsNotNone(result)
            self.assertTrue(result.isfinite().all())
            torch.testing.assert_close(result, expected, atol=0, rtol=0)

    def test_moba_topk_causal_order(self):
        from hcu_sglang.models.kimi_k32_flash.paged_moba import _tile
        from hcu_sglang.models.kimi_k32_flash.routing import select_history, use_moba_topk

        for batch, width, length in ((2, 83, 16385), (2, 320, 32000), (1, 1280, 128000),
                                     (1, 2560, 256000), (1, 65, 262144)):
            prefix, columns = length - width, (length - 1) // 4
            blocks = torch.full((batch, width, 512), -1, device="cuda", dtype=torch.int32)
            self.assertEqual(use_moba_topk(blocks, columns, width, prefix), columns >= 16384)
            tile = _tile(columns)
            for start in range(0, width, tile):
                rows = min(width - start, tile)
                scores = torch.randn(batch, rows, columns, device="cuda")
                scores[:, 0].zero_()
                scores[:, 1::2].round_()
                positions = (torch.arange(start, start + rows, device="cuda") + prefix) // 4
                mask = torch.arange(columns, device="cuda") >= positions[:, None]
                scores.masked_fill_(mask, 1.e6)
                select_history(scores, blocks, start, prefix)
                reference = scores.masked_fill_(mask, -torch.inf).view(-1, columns).topk(511, sorted=False)
                actual = blocks[:, start:start + rows]
                self.assertTrue(torch.equal(actual[:, :, :511], reference.indices.view(batch, rows, 511)))
                self.assertTrue(torch.equal(actual[:, :, -1], positions.expand(batch, rows)))
                self.assertTrue((blocks[:, start + rows:] == -1).all())
        for n, w, p in ((4095, 80, 16304), (32000, 63, 127937), (65536, 256, 261889), (8000, 1024, 0)):
            self.assertFalse(use_moba_topk(blocks, n, w, p))
        self.assertFalse(use_moba_topk(blocks, 7999, 320, 31680))

    def test_conv_prefill(self):
        from sglang.srt.layers.attention.mamba.causal_conv1d import causal_conv1d_fn

        for width in (512, 1024, 2048):
            widths = (width, width, width * 2)
            weight = torch.randn((4 * width, 4), device="cuda")
            cache = torch.randn((4, 3, 4 * width), device="cuda", dtype=torch.bfloat16)
            reference = cache.clone()
            for n, slot, prefix in ((1024, 1, 0), (2051, 1, 1024), (4000, 3, 0), (8013, 3, 4000)):
                idx = torch.tensor([slot], device="cuda", dtype=torch.int32)
                start = torch.tensor([prefix], device="cuda", dtype=torch.int32)
                offsets = torch.tensor([0, n], device="cuda", dtype=torch.int32)
                xs = [torch.randn((n, d), device="cuda", dtype=torch.bfloat16) for d in widths]
                actual = convolve(*xs, weight, cache, idx, start)
                states = reference.transpose(1, 2).split(widths, dim=1)
                for x, w, state, y in zip(xs, weight.split(widths), states, actual):
                    expected = causal_conv1d_fn(
                        x.t(), w, activation="silu", conv_states=state, cache_indices=idx,
                        query_start_loc=offsets, has_initial_state=start > 0, seq_lens_cpu=[n],
                    ).t()
                    self.assertTrue(torch.equal(y, expected))
                self.assertTrue(torch.equal(cache, reference))

    def test_packed_convolution(self):
        from sglang.srt.layers.attention.mamba.causal_conv1d import causal_conv1d_fn

        for width, n, count in ((2048, 320, 18), (1024, 1280, 5), (512, 81, 16)):
            widths = (width, width, width * 2)
            idx = torch.randperm(count + 2, device="cuda", dtype=torch.int32)[:count]
            prefix = torch.arange(count, device="cuda", dtype=torch.int32) * 2048
            offsets = torch.arange(count + 1, device="cuda", dtype=torch.int32) * n
            cache = torch.randn((count + 2, 3, width * 4), device="cuda", dtype=torch.bfloat16)
            reference = cache.clone()
            weight = torch.randn((4 * width, 4), device="cuda")
            for _ in range(2):
                xs = [torch.randn((count * n, d), device="cuda", dtype=cache.dtype) for d in widths]
                out = convolve(*xs, weight, cache, idx, prefix, count=count)
                states = reference.transpose(1, 2).split(widths, dim=1)
                for x, w, state, actual in zip(xs, weight.split(widths), states, out):
                    expected = causal_conv1d_fn(
                        x.t(), w, activation="silu", conv_states=state, cache_indices=idx,
                        query_start_loc=offsets, has_initial_state=prefix > 0, seq_lens_cpu=[n] * count,
                    ).t()
                    self.assertTrue(torch.equal(expected, actual))
                self.assertTrue(torch.equal(reference, cache))
                prefix += n

    def test_pack_and_reuse(self):
        from hcu_sglang.models.kimi_k32_flash import moba, paged_moba

        for query in (False, True):
            x = torch.randn((1, 319, 256), device="cuda")
            x[:, 0].zero_()
            with patch.object(moba, "fast_prefill", return_value=False):
                reference = moba._routing_values(x, query=query)
            with patch.object(moba, "fast_prefill", return_value=True):
                self.assertTrue(torch.equal(moba._routing_values(x, query=query), reference))

        batch, n, width = 32, 8000, 80
        table = torch.randperm(batch * n, device="cuda", dtype=torch.int32).view(batch, n)
        ids = torch.randperm(batch, device="cuda", dtype=torch.int32)
        keys = torch.randn((batch * n, 1, 256), device="cuda", dtype=torch.bfloat16)
        q = torch.randn((batch * width // 2, 32, 256), device="cuda", dtype=keys.dtype)
        args = q, keys, keys, table, ids, [width] * batch, [n - width] * batch, 0, len(q), moba._routing_values
        for _ in range(2):
            expected = paged_moba.paged_context(*args)
            with paged_moba.page_scope():
                for _ in range(2):
                    out = paged_moba.paged_context(*args, tp=2)
                    self.assertTrue(torch.equal(out, expected))
                    self.assertTrue(paged_moba._slot_maps.get())
            self.assertIsNone(paged_moba._slot_maps.get())
            ids.copy_(ids.roll(1))

    def test_conv_guards(self):
        q = torch.randn((1024, 512), device="cuda", dtype=torch.bfloat16)
        v = torch.cat((q, q), dim=-1)
        w = torch.randn((2048, 4), device="cuda")
        cache = torch.randn((3, 3, 2048), device="cuda", dtype=torch.bfloat16)
        idx = torch.tensor([1], device="cuda")
        args = [q, q, v, w, cache, idx, idx]
        previous = cache.clone()
        for pos, value in ((0, q[:80]), (1, q.float()), (2, v[:, ::2]), (3, w[:, :3]),
                           (4, cache.transpose(1, 2)), (5, idx.expand(2)), (6, None)):
            changed = args.copy()
            changed[pos] = value
            self.assertIsNone(convolve(*changed))
        self.assertTrue(torch.equal(cache, previous))

    def test_mix_quant(self):
        from lightop.quant import per_token_quant_int8

        def rand(*shape):
            return torch.randn(*shape, dtype=torch.bfloat16, device="cuda")

        for rows, count in ((257, 1), (8013, 3), (1024, 6)):
            x = rand(rows, 4352)
            blocks = [rand(*x.shape) for _ in range(count)]
            score, project, norm = rand(4352), rand(1, 4352), rand(4352)
            for t in [*blocks, x]:
                t[0].zero_()
            expected = mix(x, blocks, score, project, 1e-5, norm)
            q, scale = per_token_quant_int8(expected)
            for keep in (True, False):
                y, (codes, scales) = mix_quant(
                    x, blocks, score, project, 1e-5, norm, keep_hidden=keep
                )
                if keep:
                    self.assertTrue(torch.equal(y, expected))
                else:
                    self.assertIsNone(y)
                self.assertTrue(torch.equal(codes, q))
                self.assertTrue(torch.equal(scales, scale))

    def test_reduce_and_mix(self):
        def rand(*dims):
            return torch.randn(*dims, dtype=torch.bfloat16, device="cuda")

        for rows, parts in ((8001, 2), (32000, 3)):
            for start in (True, False):
                width = 4352
                x = rand(rows, width)
                partial = rand(rows, width)
                blocks = [] if start else [rand(rows, width)]
                source = [*blocks, x] if start else blocks[:]
                score, proj, norm = rand(width), rand(1, width), rand(width)
                summed = partial + partial
                ref = summed if start else x + summed
                expected = mix(ref, source, score, proj, 1e-5, norm)
                jobs = []
                done = []
                group = object()

                def all_reduce(t, *, group, async_op):
                    self.assertTrue(async_op)
                    jobs.append(t)

                    class Work:
                        def wait(self):
                            done.append(t)
                            t.add_(t)

                    return Work()

                with patch("torch.distributed.all_reduce", side_effect=all_reduce):
                    actual, mixed = reduce_and_mix(
                        x, partial, blocks, score, proj, 1e-5, norm, group, parts, start
                    )
                self.assertEqual(len(jobs), parts)
                self.assertEqual(jobs, done)
                self.assertEqual(blocks, source)
                self.assertTrue(torch.equal(actual, ref))
                self.assertTrue(torch.equal(mixed, expected))

    def test_top16(self):
        for n in (1024, 4000, 8000, 32000):
            rank = torch.rand(n, 576, device="cuda")
            rank[0].fill_(0.5)
            scores = torch.randn_like(rank).sigmoid()
            scores[1].zero_()
            ids, w = select_random(rank, scores, 16)
            self.assertEqual(ids.dtype, torch.int32)
            self.assertEqual(w.dtype, torch.float32)
            indices = ids.long()
            ordered = ids.sort(1).values
            self.assertTrue((ordered[:, 1:] != ordered[:, :-1]).all().item())
            self.assertTrue(torch.equal(rank.gather(1, indices), rank.topk(16, dim=1).values))
            self.assertEqual(ids[0].tolist(), list(range(16)))
            sel = scores.gather(1, indices)
            expected = sel / sel.sum(1, keepdim=True).clamp_min(1e-20)
            torch.testing.assert_close(w, expected, rtol=1e-6, atol=2e-7)

    def test_selected_sigmoid(self):
        for n in (1024, 4000, 8000, 32000):
            rank = torch.rand(n, 576, device="cuda")
            logits = torch.randn_like(rank) * 8
            logits[0].fill_(-1000)
            logits[1].fill_(1000)
            rank[2].fill_(0.5)
            ids, weights = select_random(rank, logits, 16, from_logits=True)
            i, w = select_random(rank, logits.sigmoid(), 16)
            self.assertTrue(torch.equal(ids, i))
            torch.testing.assert_close(weights, w, rtol=1e-6, atol=2e-7)

    def test_align(self):
        def unexpected(*args):
            self.fail("unexpected fallback")

        align = wrap_align(unexpected)
        for n in (1024, 4000, 8000, 32000):
            for e in (8, 576):
                ids = torch.randint(e, (n, 16), device="cuda", dtype=torch.int32)
                for block in (16, 32, 64, 128):
                    out, experts, padded = align(ids, block, 576)
                    cnt = padded.item()
                    hist = ids.flatten().long().bincount(minlength=576)
                    self.assertEqual(cnt, (((hist + block - 1) // block).sum() * block).item())
                    self.assertTrue((out[cnt:] == ids.numel()).all().item())
                    mask = out[:cnt] != ids.numel()
                    valid = out[:cnt][mask]
                    self.assertTrue(torch.equal(valid.sort().values,
                                                torch.arange(ids.numel(), device="cuda")))
                    rows = experts[:cnt // block].repeat_interleave(block)
                    self.assertTrue(torch.equal(rows[mask], ids.flatten()[valid.long()]))

    def test_moe_capture_routing(self):
        stream = torch.cuda.Stream()
        graph = torch.cuda.CUDAGraph()
        x = torch.rand((4000, 576), device="cuda")
        y = torch.rand_like(x)
        main = torch.cuda.current_stream()
        stream.wait_stream(main)
        with torch.cuda.stream(stream):
            select_random(x, y, 16, from_logits=True)
        main.wait_stream(stream)
        torch.cuda.synchronize()
        with torch.cuda.stream(stream), capture_routing():
            graph.capture_begin(capture_error_mode="thread_local")
            try:
                ids, weights = select_random(x, y, 16, from_logits=True)
            finally:
                graph.capture_end()
        main.wait_stream(stream)
        for _ in range(3):
            x.uniform_()
            y.uniform_()
            ref_ids, ref_weights = select_random(x, y, 16, from_logits=True)
            graph.replay()
            self.assertTrue(torch.equal(ids, ref_ids))
            self.assertTrue(torch.equal(weights, ref_weights))
        with patch.object(torch.cuda, "is_current_stream_capturing", return_value=True):
            self.assertIsNone(select_random(x, y, 16, from_logits=True))

    def test_guards(self):
        align = wrap_align(lambda *args: "fallback")
        ids = torch.zeros((1024, 16), dtype=torch.int32, device="cuda")
        for args in ((ids, 8, 576), (ids, 16, 576, ids), (ids[:80], 16, 576),
                     (ids.long(), 16, 576), (ids[:, :8], 16, 576), (ids, 64, 256)):
            self.assertEqual(align(*args), "fallback")
        x = torch.empty((1025, 576), device="cuda")
        for r, s, k in ((x, x, 16), (x[:1024], x, 16), (x, x, 8),
                        (x[:1024].half(), x[:1024], 16), (x[:1], x[:1], 16)):
            self.assertIsNone(select_random(r, s, k))

    def test_residual(self):
        for n in (1025, 8000):
            a, b, c = torch.randn(3, n, 4352, dtype=torch.bfloat16, device="cuda")
            self.assertTrue(torch.equal(add_residual(a, b, c), a + (b + c)))
            self.assertTrue(torch.equal(add_residual(a.T, b.T, c.T), a.T + (b.T + c.T)))


if __name__ == "__main__":
    unittest.main()
