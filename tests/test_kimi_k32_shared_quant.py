import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


class QuantMethod:
    def apply(self, layer, x, *, input_quant_args):
        return layer, input_quant_args


class TestSharedQuant(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "hcu_sglang/models/kimi_k32_flash/prefill.py"
        spec = importlib.util.spec_from_file_location("k32.prefill", path)
        self.target = importlib.util.module_from_spec(spec)
        tl = SimpleNamespace(constexpr=object())

        def jit(fn=None, *, do_not_specialize_on_alignment=None):
            if do_not_specialize_on_alignment is not None:
                self.assertEqual(do_not_specialize_on_alignment, ["Codes"])
            return fn if fn is not None else (lambda kernel: kernel)

        self.codes = Mock(return_value=(object(), object()))
        self.fast = Mock(return_value=False)
        self.project = Mock(return_value=None)
        modules = patch.dict("sys.modules", {
            "k32.serving": SimpleNamespace(fast_prefill=self.fast),
            "k32.k32_pad960": SimpleNamespace(project=self.project),
            "torch": SimpleNamespace(bfloat16="bf16"),
            "triton": SimpleNamespace(jit=jit, language=tl),
            "triton.language": tl,
            "triton.language.extra": SimpleNamespace(libdevice=object()),
            "hcu_sglang.layers.quantization.slimquant_w4a8": SimpleNamespace(
                SlimQuantW4A8Int8LinearMethod=QuantMethod,
                per_token_quant_int8=self.codes,
            ),
        })
        modules.start()
        self.addCleanup(modules.stop)
        spec.loader.exec_module(self.target)
        self.x = SimpleNamespace(ndim=2, dtype="bf16", is_contiguous=lambda: True, size=lambda i: 960)
        self.layers = [Mock(quant_method=QuantMethod(), bias=None,
                            weight=SimpleNamespace(size=lambda i: 960), return_value=(i, None))
                       for i in range(3)]

    def test_codes_and_scale_reused_only_within_one_call(self):
        for n in [2, 3]:
            args = self.layers[:n]
            self.codes.return_value = (object(), object())
            results = self.target.project_with_shared_quant(self.x, *args)
            self.assertEqual(results, tuple((p, self.codes.return_value) for p in args))
        self.assertEqual(self.codes.call_count, 2)

    def test_prefill_triple_projection_and_fallback(self):
        self.fast.return_value = True
        args = tuple(self.layers)
        codes = self.codes.return_value
        baseline = self.target.project_with_shared_quant(self.x, *args)
        self.project.assert_called_once_with(self.x, args, codes)
        self.assertEqual(baseline, tuple((layer, codes) for layer in args))
        self.project.return_value = (1, 2, 3)
        self.assertEqual(self.target.project_with_shared_quant(self.x, *args), (1, 2, 3))

    def test_prequantized_projections_skip_requantization(self):
        args = self.layers[:2]
        supplied = object(), object()
        self.assertTrue(self.target.can_share_quant(self.x, *args))
        results = self.target.project_with_shared_quant(self.x, *args, codes=supplied)
        self.assertEqual(results, tuple((p, supplied) for p in args))
        self.codes.assert_not_called()
        self.target.project_with_shared_quant(self.x, *args)
        self.codes.assert_called_once_with(self.x)

    def test_fallback_preserves_every_layer(self):
        for obj, values in [
            (self.x, dict(dtype="fp16")), (self.x, dict(is_contiguous=lambda: False)),
            (self.layers[-1], dict(bias=object())), (self.layers[1], dict(quant_method=object())),
            (self.layers[0], dict(weight=SimpleNamespace(size=lambda i: 512))),
        ]:
            with patch.dict(vars(obj), values):
                self.assertEqual(self.target.project_with_shared_quant(self.x, *self.layers), (0, 1, 2))
        self.codes.assert_not_called()
