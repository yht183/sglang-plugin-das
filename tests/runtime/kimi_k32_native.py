import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hcu_sglang.layers.attention.linear import kda_hcu


def args_for(lengths, device, state_dtype=torch.float32):
    n = sum(lengths)
    h = 8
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
    @patch.dict(os.environ, HCU_K32_NATIVE_FLASHKDA="1", HCU_K32_PAD_FLASHKDA="0")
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
                with patch.dict(os.environ, HCU_K32_NATIVE_FLASHKDA="0", HCU_K32_PAD_FLASHKDA="0"):
                    expected = kda_hcu.HcuKDAKernel().extend(**ref)
                kernel = kda_hcu.HcuKDAKernel()
                with patch.dict(os.environ, HCU_K32_NATIVE_FLASHKDA="1"):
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
