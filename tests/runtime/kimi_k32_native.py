import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hcu_sglang.layers.attention.linear import kda_hcu


def args_for(lengths, device, state_dtype=torch.float32, h=8):
    n = sum(lengths)
    def sample(*shape):
        return torch.randn(*shape, device=device, dtype=torch.bfloat16)
    return dict(
        q=sample(1, n, h, 64), k=sample(1, n, h, 64), v=sample(1, n, h, 128),
        g=sample(1, n, h, 64), beta=sample(n, h), beta_is_raw=True,
        ssm_states=sample(4, h, 128, 64).to(state_dtype), lower_bound=-5.,
        A_log=torch.zeros(h, device=device), dt_bias=torch.full((h * 64,), -4., device=device),
        cache_indices=torch.tensor([3, 1][:len(lengths)], device=device, dtype=torch.int32),
        query_start_loc=torch.tensor([0, *lengths], device=device).cumsum(0).int(),
        forward_batch=SimpleNamespace(
            forward_mode=SimpleNamespace(is_extend_without_speculative=lambda: True),
            batch_size=len(lengths), extend_seq_lens_cpu=lengths,
        ),
    )


class K32NativeTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available() and torch.version.hip, "HIP")
    def test_pipeline_decode_convolution(self):
        from hcu_sglang.layers.attention.linear import kda_backend

        heads = 32
        dim = heads * (64 + 64 + 128)
        slots = torch.tensor([3, 1], device="cuda", dtype=torch.int32)
        state = torch.randn(4, 3, dim, device="cuda", dtype=torch.bfloat16)
        weight = torch.randn(dim, 4, device="cuda")
        x = torch.randn(2, dim, device="cuda", dtype=torch.bfloat16)
        before = state.clone()
        window = torch.cat((before[slots], x[:, None, :]), dim=1)
        expected = torch.nn.functional.silu((window.float() * weight.T).sum(dim=1))
        cache = SimpleNamespace(conv=[state], temporal=None)
        layer = SimpleNamespace(
            layer_id=0, conv_weights=weight, bias=None, use_hcu_conv1d_update=False,
            q_dim=heads * 64, k_dim=heads * 64, v_dim=heads * 128,
            head_q_dim=64, head_k_dim=64, head_v_dim=128, A_log=None, dt_bias=None,
        )
        backend = SimpleNamespace(
            state_layer_cache=lambda _: cache,
            forward_metadata=SimpleNamespace(query_start_loc=None, mamba_cache_indices=slots),
            hcu_kernel=SimpleNamespace(decode=lambda **kw: torch.cat(
                [kw[key].reshape(2, -1) for key in ("q", "k", "v")], dim=-1
            )),
            _track_mamba_state_decode=lambda *args: None,
        )
        with patch.object(kda_backend, "_hcu_causal_conv1d_update") as vendor:
            actual = kda_backend._KdaMethods._hcu_forward_decode(
                backend, layer, None, x, None, None
            )
            vendor.assert_not_called()
            kda_backend._run_causal_conv1d_update(x, state.transpose(1, 2), weight)
            vendor.assert_called_once()
        before[slots] = window[:, 1:]
        torch.testing.assert_close(state, before, rtol=0, atol=0)
        torch.testing.assert_close(actual.float(), expected, rtol=0.01, atol=0.001)

    def test_fallback(self):
        kernel = kda_hcu.HcuKDAKernel()
        args = args_for([17, 65], "cpu")
        speculative = SimpleNamespace(
            forward_mode=SimpleNamespace(is_extend_without_speculative=lambda: False)
        )
        with patch.object(kda_hcu, "chunk_kda", create=True) as baseline, \
             patch.object(torch.cuda, "is_current_stream_capturing", return_value=False) as capture:
            for changes in (dict(return_intermediate_state=True), dict(lower_bound=None),
                            dict(beta_scale=2.), dict(forward_batch=speculative),
                            dict(query_start_loc=None), dict(beta_is_raw=False)):
                self.assertIs(kernel.extend(**{**args, **changes}), baseline.return_value)
            capture.return_value = True
            self.assertIs(kernel.extend(**args), baseline.return_value)
            self.assertEqual(baseline.call_count, 7)

    def test_cpu_offsets(self):
        kernel = kda_hcu.HcuKDAKernel()
        device = SimpleNamespace(gcnArchName="gfx936")
        with patch.object(torch.cuda, "get_device_properties", return_value=device), \
             patch.object(torch.cuda, "is_current_stream_capturing", return_value=False), \
             patch("flash_kda.fwd") as fwd:
            for lengths, metadata, expected in (
                ([80], [80], None),
                ([17, 65], [17, 65], [0, 17, 82]),
                ([32, 32], [32, 32], [0, 32, 64]),
                ([0, 32], [0, 32], [0, 0, 32]),
                ([17, 65], None, None),
                ([17, 65], [82], None),
                ([17, 65], [17, 64], None),
                ([17, 65], [-1, 83], None),
            ):
                with self.subTest(lengths=lengths, metadata=metadata):
                    args = args_for(lengths, "cpu")
                    args["forward_batch"].extend_seq_lens_cpu = metadata
                    kernel.extend(**args)
                    kw = fwd.call_args.kwargs
                    self.assertEqual(kw["cu_seqlens_cpu"], expected)
                    if len(lengths) == 1:
                        self.assertIsNone(kw["cu_seqlens"])
                    else:
                        self.assertEqual(kw["cu_seqlens"].dtype, torch.int64)
                        self.assertTrue(torch.equal(kw["cu_seqlens"], args["query_start_loc"]))
                    self.assertTrue(torch.equal(kw["state_indices"], args["cache_indices"]))

    @unittest.skipUnless(torch.cuda.is_available(), "requires gfx936")
    def test_packed_native_matches_device_only(self):
        if not getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").startswith("gfx936"):
            self.skipTest("requires gfx936")
        torch.manual_seed(3200)
        kernel = kda_hcu.HcuKDAKernel()
        for lengths in ([8000, 8000], [7999, 8001]):
            with self.subTest(lengths=lengths):
                args = args_for(lengths, "cuda", h=32)
                initial = args["ssm_states"].clone()
                args["forward_batch"].extend_seq_lens_cpu = None
                expected = kernel.extend(**args)
                expected_state = args["ssm_states"]
                args["ssm_states"] = initial
                args["forward_batch"].extend_seq_lens_cpu = lengths
                actual = kernel.extend(**args)
                self.assertTrue(kernel._logged_k32_native)
                self.assertTrue(torch.equal(actual, expected))
                self.assertTrue(torch.equal(args["ssm_states"], expected_state))

    @unittest.skipUnless(torch.cuda.is_available(), "requires gfx936")
    def test_native_states(self):
        if not getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").startswith("gfx936"):
            self.skipTest("requires gfx936")
        torch.manual_seed(3200)
        for lengths, dtype in (([80], torch.float32), ([17, 65], torch.bfloat16),
                               ([511, 65], torch.float32), ([8000], torch.float32)):
            with self.subTest(lengths=lengths, dtype=dtype):
                args = args_for(lengths, "cuda", dtype)
                ref = {k: v.clone() if torch.is_tensor(v) else v for k, v in args.items()}
                idle = args["ssm_states"][[0, 2]].clone()
                with patch.object(kda_hcu, "find_spec", return_value=None):
                    expected = kda_hcu.HcuKDAKernel().extend(**ref)
                kernel = kda_hcu.HcuKDAKernel()
                actual = kernel.extend(**args)
                self.assertTrue(kernel._logged_k32_native)
                slots = args["cache_indices"].long()
                self.assertTrue(torch.equal(idle, args["ssm_states"][[0, 2]]))
                for x, y in ((actual, expected), (args["ssm_states"][slots], ref["ssm_states"][slots])):
                    ratio = (x.float() - y.float()).norm() / y.float().norm().clamp_min(1e-12)
                    print(lengths, dtype, tuple(x.shape), ratio.item(), flush=True)
                    self.assertLess(ratio.item(), .015)


if __name__ == "__main__":
    unittest.main()
