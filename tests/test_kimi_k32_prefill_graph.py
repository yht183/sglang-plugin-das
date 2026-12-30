import importlib.util
import os
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch


class Buf:
    def __init__(self, val, size=1):
        self.val = val
        self.shape = (size,)
        self.dtype = "int64"
        self.device = "test"

    def __getitem__(self, index):
        return self.val

    def clone(self):
        return Buf(self.val, self.shape[0])

    def copy_(self, other):
        self.val = other.val

    def numel(self):
        return self.shape[0]


class TestK32PrefillGraph(unittest.TestCase):
    def setUp(self):
        source = Path(__file__).resolve().parents[1] / "hcu_sglang/models/kimi_k32_flash/prefill_graph.py"
        spec = importlib.util.spec_from_file_location("fixture.graph_target", source)
        self.target = importlib.util.module_from_spec(spec)
        self.batch = SimpleNamespace(
            batch_size=1, forward_mode=SimpleNamespace(is_extend_without_speculative=lambda: True),
            extend_seq_lens_cpu=[80], extend_prefix_lens_cpu=[7920], req_pool_indices_cpu=[1],
            input_ids=Buf(8, 80), positions=Buf(7920, 80), embed=Buf(1, 80),
            out_cache_loc=Buf(11, 80), req_pool_indices=Buf(1), extend_prefix_lens=Buf(7920),
            extend_seq_lens=Buf(80), extend_start_loc=Buf(0), seq_lens=Buf(8000), mamba_track_mask=None,
        )
        self.meta = SimpleNamespace(has_mamba_track_mask=False, mamba_cache_indices=Buf(3),
                                    query_start_loc=Buf(0, 2))
        backend = SimpleNamespace(linear_attn_backend=SimpleNamespace(forward_metadata=self.meta))
        group = SimpleNamespace(graph_capture=lambda **kw: nullcontext())
        self.events = []
        stream = SimpleNamespace(wait_stream=lambda other: None)
        graph = SimpleNamespace(
            register_generator_state=lambda generator: self.events.append(generator),
            capture_begin=lambda **kw: self.events.append("begin"),
            capture_end=lambda: self.events.append("end"), replay=lambda: self.events.append("replay"),
        )
        cuda = SimpleNamespace(Stream=lambda: stream, current_stream=lambda: stream,
                               stream=lambda s: nullcontext(), CUDAGraph=lambda: graph)
        with patch.dict("sys.modules", {
            "torch": SimpleNamespace(cuda=cuda),
            "sglang.srt.model_executor.forward_context": SimpleNamespace(get_attn_backend=lambda: backend),
            "sglang.srt.runtime_context": SimpleNamespace(get_parallel=lambda: SimpleNamespace(tp_group=group)),
        }):
            spec.loader.exec_module(self.target)
        self.model = SimpleNamespace(
            layers=[SimpleNamespace(block_sparse_moe=SimpleNamespace(generator="rng"))],
            _forward_layers=self.forward,
        )
        with patch.object(self.target, "find_spec", return_value=object()):
            self.runner = self.target.ShortPrefillGraph()

    def forward(self, ids, positions, batch, embeds):
        self.events.append("eager")
        self.live = (batch.out_cache_loc, self.meta.mamba_cache_indices, positions, embeds)
        return embeds

    def invoke(self):
        return self.runner(self.model, None, self.batch.positions, self.batch, self.batch.embed)

    def test_live_slots_and_embeds(self):
        self.invoke()
        loc = self.batch.out_cache_loc
        slot = self.meta.mamba_cache_indices
        self.invoke()
        self.assertIs(self.batch.out_cache_loc, loc)
        self.assertIs(self.meta.mamba_cache_indices, slot)
        self.batch.out_cache_loc = Buf(99, 80)
        self.meta.mamba_cache_indices = Buf(6)
        self.batch.embed = Buf(22, 80)
        self.batch.positions = Buf(7921, 80)
        self.assertEqual(self.invoke().val, 22)
        self.assertEqual([x.val for x in self.live], [99, 6, 7921, 22])
        self.assertEqual(self.events, ["eager", "rng", "begin", "eager", "end", "replay", "replay"])
        self.batch.req_pool_indices_cpu = [2]
        self.invoke()
        self.assertEqual(self.events[-1], "eager")
        self.assertEqual(len(self.runner.entries), 2)

    def test_capture_exception_restores_input_owners(self):
        self.invoke()
        old = self.batch.out_cache_loc, self.meta.mamba_cache_indices
        with patch.object(self.model, "_forward_layers", side_effect=RuntimeError("simulated failure")):
            with self.assertRaisesRegex(RuntimeError, "simulated failure"):
                self.invoke()
        self.assertEqual(self.events[-1], "end")
        self.assertEqual((self.batch.out_cache_loc, self.meta.mamba_cache_indices), old)

    def test_noneligible_calls_stay_eager(self):
        for kw in [
            dict(batch_size=2), dict(mamba_track_mask=Buf(1)), dict(extend_seq_lens_cpu=[513]),
            dict(req_pool_indices_cpu=None), dict(positions=Buf(1, 4)),
            dict(forward_mode=SimpleNamespace(is_extend_without_speculative=lambda: False)),
        ]:
            with patch.dict(vars(self.batch), kw):
                self.invoke()
            self.assertEqual(self.runner.entries, {})
        with patch.object(self.target, "find_spec", return_value=None):
            with self.assertRaises(ValueError):
                self.target.ShortPrefillGraph()

    def test_moe_prefill_warmup_capture_and_replay(self):
        cuda = self.target.torch.cuda
        cuda.is_current_stream_capturing = lambda: False
        cuda.graph_pool_handle = lambda: "pool"
        self.target.torch.bfloat16 = "int64"
        self.target.torch.empty_like = lambda x: Buf(0, x.numel())
        runner = self.target.MoEPrefillGraph()
        test = self

        class Expert:
            layer_idx = 0
            benchmark = "prefill"
            generator = "moe_rng"

            def __call__(self, x, *, prefill, residual):
                test.assertTrue(prefill)
                test.events.append("expert")
                return Buf(x.val + residual.val)

        layer = Expert()
        route = SimpleNamespace(capture_routing=nullcontext)
        with patch.dict("sys.modules", {"fixture.routing": route}), patch.object(
                Buf, "record_stream", lambda buf, stream: None, create=True):
            runner(layer, Buf(1), Buf(2))
            runner(layer, Buf(3), Buf(4))
            runner(layer, Buf(5), Buf(6))
            self.assertEqual(self.events, ["expert", "moe_rng", "begin", "expert", "end", "replay", "replay"])
            self.assertEqual([buf.val for buf in runner.buffers[:2]], [5, 6])
            layer.benchmark = ""
            self.assertEqual(runner(layer, Buf(7), Buf(8)).val, 15)
            layer.benchmark = "prefill"
            cuda.is_current_stream_capturing = lambda: True
            self.assertEqual(runner(layer, Buf(2), Buf(3)).val, 5)
            self.assertEqual(self.events[-2:], ["expert", "expert"])
