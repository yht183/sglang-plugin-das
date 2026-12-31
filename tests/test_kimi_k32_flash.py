# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import importlib.util
import json
import math
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "hcu_sglang" / "models" / "kimi_k32_flash"

# Kimi-K3.2-Flash text config facts (checkpoint config.json).
HIDDEN = 4352
LAYERS = 45
EXPERTS = 576
TOP_K = 16
SHARED_EXPERTS = 2
MOE_INTER = 2048
LATENT = 2048
NUM_HEADS = 32
NUM_KV_HEADS = 1
HEAD_DIM = 256
KDA_HEADS = 64
HEAD_K_DIM = 64
HEAD_V_DIM = 128
LATENT_DIM = 960
CONV_KERNEL = 4
ATTN_RES_BLOCK = 8
EP_SIZE = 8
ATTN_DP = 8
TP_SIZE = 8
CONTEXT_128K = 131072
KDA_LAYERS = [
    1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 19, 20, 21, 22, 23,
    25, 26, 27, 28, 29, 31, 32, 33, 34, 35, 37, 38, 39, 40, 41, 43, 44,
]
FULL_ATTN_LAYERS = [6, 12, 18, 24, 30, 36, 42, 45]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _k32_checkpoint_config() -> dict:
    return {
        "architectures": ["KimiK32FlashForConditionalGeneration"],
        "model_type": "kimi_k32_flash",
        "dtype": "bfloat16",
        "text_config": {
            "model_type": "kimi_k32_flash_text",
            "hidden_size": HIDDEN,
            "num_hidden_layers": LAYERS,
            "num_attention_heads": NUM_HEADS,
            "num_key_value_heads": NUM_KV_HEADS,
            "head_dim": HEAD_DIM,
            "num_experts": EXPERTS,
            "num_experts_per_token": TOP_K,
            "num_shared_experts": SHARED_EXPERTS,
            "moe_intermediate_size": MOE_INTER,
            "routed_expert_hidden_size": LATENT,
            "attn_res_block_size": ATTN_RES_BLOCK,
            "linear_attn_config": {
                "kda_layers": list(KDA_LAYERS),
                "full_attn_layers": list(FULL_ATTN_LAYERS),
                "head_dim": HEAD_K_DIM,
                "head_v_dim": HEAD_V_DIM,
                "num_heads": KDA_HEADS,
                "latent_dim": LATENT_DIM,
                "short_conv_kernel_size": CONV_KERNEL,
                "gate_lower_bound": -5.0,
            },
            "quantization_config": {
                "quant_method": "slimquant_w4a8",
                "activation_scheme": "dynamic",
            },
        },
        "quantization_config": {
            "quant_method": "slimquant_w4a8",
            "activation_scheme": "dynamic",
        },
    }


class KimiK32FlashOwnershipTests(unittest.TestCase):
    def test_family_registration_and_entries_are_consistent(self):
        from hcu_sglang.models import registry

        package, prefix, expected = registry._FAMILIES["kimi_k32_flash"]
        self.assertEqual(package, "hcu_sglang.models.kimi_k32_flash.entries")
        self.assertEqual(prefix, "hcu_sglang.models.kimi_k32_flash.")
        self.assertEqual(
            expected,
            {
                "KimiK32FlashForConditionalGeneration",
                "KimiK32FlashForCausalLM",
                "Eagle3KimiK32FlashForCausalLM",
            },
        )
        tree = ast.parse((PACKAGE / "entries" / "__init__.py").read_text(encoding="utf-8"))
        found = set()
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "EntryClass":
                        found = {item.id for item in node.value.elts}
        self.assertEqual(found, expected)

    def test_package_files_compile(self):
        for path in sorted(PACKAGE.rglob("*.py")):
            with self.subTest(path=path.relative_to(ROOT).as_posix()):
                compile(path.read_text(encoding="utf-8"), str(path), "exec")

    def test_config_and_model_use_plugin_config_path(self):
        config_source = (PACKAGE / "config.py").read_text(encoding="utf-8")
        model_source = (PACKAGE / "model.py").read_text(encoding="utf-8")
        self.assertIn('model_type = "kimi_k32_flash"', config_source)
        self.assertIn("def register_hooks()", config_source)
        self.assertIn("HfModelConfigParser.parse", config_source)
        self.assertIn("replace(shape, temporal=temporal)", config_source)
        self.assertIn(
            "from hcu_sglang.models.kimi_k32_flash.config import",
            model_source,
        )
        self.assertNotIn("from sglang.srt.configs.kimi_k32_flash import", model_source)
        self.assertIn("k32_hooks.register_hooks()", config_source)


class KimiK32ArchitectureTests(unittest.TestCase):
    def test_native_kda_flattens_head_parameters(self):
        from unittest import mock

        try:
            import torch
            import triton
        except ModuleNotFoundError:
            self.skipTest("requires torch and triton")
        prefill = _load_module("k32_prefill_test", PACKAGE / "prefill.py")
        flash = mock.Mock()
        q = torch.empty(1, 2, 64, 64, dtype=torch.bfloat16)
        v = torch.empty(1, 2, 64, 128, dtype=q.dtype)
        heads = torch.arange(64, dtype=torch.float32)
        if "flash_kda" in sys.modules:
            self.addCleanup(sys.modules.__setitem__, "flash_kda", sys.modules["flash_kda"])
        else:
            self.addCleanup(sys.modules.pop, "flash_kda", None)
        sys.modules["flash_kda"] = flash
        for a_log in (heads, heads.view(1, 1, 64, 1)):
            prefill.native_kda(
                q, q, v, q, q[..., 0], a_log, torch.zeros(4096),
                torch.empty(1, 64, 128, 64), torch.tensor([0]), None,
            )
            actual = flash.fwd.call_args.args[7]
            self.assertTrue(actual.is_contiguous())
            torch.testing.assert_close(actual, heads)

    def test_layer_index_mapping_is_one_based(self):
        # KimiLinearConfig.is_kda_layer uses (layer_idx + 1) in kda_layers.
        kda0 = [i for i in range(LAYERS) if (i + 1) in KDA_LAYERS]
        full0 = [i for i in range(LAYERS) if (i + 1) not in KDA_LAYERS]
        self.assertEqual(len(kda0), 37)
        self.assertEqual(len(full0), 8)
        self.assertEqual(full0, [5, 11, 17, 23, 29, 35, 41, 44])
        self.assertEqual(sorted(KDA_LAYERS + FULL_ATTN_LAYERS), list(range(1, LAYERS + 1)))

    def test_attn_res_block_chain_indices(self):
        num_blocks = (LAYERS + ATTN_RES_BLOCK - 1) // ATTN_RES_BLOCK
        self.assertEqual(num_blocks, 6)
        written = []
        for layer_idx in range(LAYERS):
            starts = layer_idx % ATTN_RES_BLOCK == 0
            block_index = layer_idx // ATTN_RES_BLOCK
            previous_blocks = (layer_idx + ATTN_RES_BLOCK - 1) // ATTN_RES_BLOCK
            if starts:
                self.assertEqual(block_index, len(written))
                written.append(block_index)
            self.assertLessEqual(previous_blocks, len(written))
            self.assertLessEqual(previous_blocks + int(starts), num_blocks)
            self.assertLess(block_index, num_blocks)
        self.assertEqual(written, list(range(num_blocks)))
        self.assertEqual([i for i in range(LAYERS) if i % ATTN_RES_BLOCK == 0],
                         [0, 8, 16, 24, 32, 40])

    def test_dp8ep8_expert_partition(self):
        self.assertEqual(EXPERTS % EP_SIZE, 0)
        self.assertEqual(EXPERTS // EP_SIZE, 72)
        self.assertEqual(MOE_INTER % 1, 0)
        self.assertEqual(SHARED_EXPERTS * MOE_INTER, 4096)

    def test_full_attention_dp8_shapes_and_kv_footprint(self):
        attn_tp = TP_SIZE // ATTN_DP
        self.assertEqual(attn_tp, 1)
        local_heads = NUM_HEADS // attn_tp
        self.assertEqual(local_heads, 32)
        self.assertEqual(NUM_KV_HEADS, 1)
        self.assertEqual(local_heads * HEAD_DIM, NUM_HEADS * HEAD_DIM)
        kv_bytes_per_token = NUM_KV_HEADS * HEAD_DIM * 2  # bf16, shared K=V
        kv_bytes = kv_bytes_per_token * CONTEXT_128K * len(FULL_ATTN_LAYERS)
        self.assertEqual(kv_bytes, 512 * 1024 * 1024)

    def test_kda_state_shapes_under_dp8_and_tp8(self):
        def shapes(tp: int):
            proj_size = KDA_HEADS * HEAD_V_DIM
            proj_k_size = KDA_HEADS * HEAD_K_DIM
            conv = (
                CONV_KERNEL - 1,
                proj_size // tp + 2 * (proj_k_size // tp),
            )
            temporal = (KDA_HEADS // tp, HEAD_V_DIM, HEAD_K_DIM)
            return conv, temporal

        self.assertEqual(shapes(1), ((3, 16384), (64, 128, 64)))
        self.assertEqual(shapes(8), ((3, 2048), (8, 128, 64)))
        # At dp8 linear_attn_tp_size == attn_tp_size == 1.
        temporal_elems = 64 * 128 * 64
        self.assertEqual(temporal_elems, 524288)

    def test_kda_prefill_gate_stays_3d(self):
        model_source = (PACKAGE / "model.py").read_text(encoding="utf-8")
        self.assertIn("forget_gate = forget_gate.unsqueeze(0)", model_source)
        self.assertIn("beta_is_raw", model_source)
        self.assertIn("HCU_KIMI32_FUSED_RMS_NORM_GATED", model_source)
        self.assertIn("_use_exact_rms_norm_gated()", model_source)


class KimiK32RoutingAndWeightTests(unittest.TestCase):
    def test_moe_router_reference_math(self):
        logits = [-1.0 + 0.01 * i for i in range(EXPERTS)]
        bias = [0.0] * EXPERTS
        bias[400] = 0.5  # correction bias selects an otherwise low-score expert
        scores = [1.0 / (1.0 + math.exp(-x)) for x in logits]
        choice = [s + b for s, b in zip(scores, bias)]
        topk_ids = sorted(range(EXPERTS), key=lambda i: choice[i], reverse=True)[:TOP_K]
        self.assertIn(400, topk_ids)
        self.assertEqual(len(set(topk_ids)), TOP_K)
        weights = [scores[i] for i in topk_ids]
        total = sum(weights)
        renorm = [w / (total + 1e-20) for w in weights]
        self.assertAlmostEqual(sum(renorm), 1.0, places=6)

    def test_moe_source_contracts(self):
        model_source = (PACKAGE / "model.py").read_text(encoding="utf-8")
        for needle in (
            'scoring_func="sigmoid"',
            "renormalize=True",
            "correction_bias=self.gate.e_score_correction_bias",
            "F.linear(hidden_states.float(), weight)",
            'ckpt_gate_proj_name="w1"',
            'ckpt_down_proj_name="w2"',
            'ckpt_up_proj_name="w3"',
            "expert_id=expert_id",
            "gate_up_interleaved=False",
        ):
            self.assertIn(needle, model_source)
        # EP must not trigger an extra TP all-reduce across DP ranks.
        self.assertIn("reduce_results=moe_tp_size > 1", model_source)
        self.assertIn("get_parallel().moe_tp_size", model_source)

    def test_dp_attention_linear_groups(self):
        model_source = (PACKAGE / "model.py").read_text(encoding="utf-8")
        for needle in (
            "parallel.attn_tp_size",
            "parallel.attn_tp_rank",
            'parallel_group="attn_tp"',
            "use_dp_attention_reduce=True",
            "enable_tp=not is_dp_attention_enabled()",
            "use_attn_tp_group=bool(",
            "enable_dp_lm_head",
            "linear_attn_tp_size()",
            "linear_attn_parallel_group()",
        ):
            self.assertIn(needle, model_source)


class KimiK32GraphSafetyTests(unittest.TestCase):
    def test_forward_paths_have_no_host_sync(self):
        tree = ast.parse((PACKAGE / "model.py").read_text(encoding="utf-8"))
        banned = {"item", "cpu", "nonzero", "tolist", "numpy"}
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "forward":
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Attribute) and sub.attr in banned:
                        self.fail(f"host-sync .{sub.attr} in {node.name}")
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                        if sub.func.id in banned:
                            self.fail(f"host-sync {sub.func.id}() in {node.name}")

    def test_pluggable_experts_impl_and_router_cache(self):
        import os
        import types

        source = (PACKAGE / "model.py").read_text(encoding="utf-8")
        for needle in (
            'SGLANG_KIMI32_EXPERTS_IMPL',
            "def _resolve_experts_impl(",
            "experts_cls = _resolve_experts_impl()",
            "def cache_fp32_weight(",
            "self._weight_fp32 = self.weight.detach().float().contiguous()",
            "self._prepare_router_caches()",
            '"should_fuse_routed_scaling_factor_in_topk"',
        ):
            self.assertIn(needle, source)

        tree = ast.parse(source)
        fn = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "_resolve_experts_impl"
        )
        ns = {
            "os": os,
            "Optional": __import__("typing").Optional,
            "FusedMoE": object(),
            "importlib": __import__("importlib"),
            "_K32_EXPERTS_IMPL_ENV": "SGLANG_KIMI32_EXPERTS_IMPL",
        }
        exec(ast.get_source_segment(source, fn), ns)
        resolver = ns["_resolve_experts_impl"]
        self.assertIs(resolver(""), ns["FusedMoE"])
        with self.assertRaises(ValueError):
            resolver("bad-spec")
        with self.assertRaises(TypeError):
            resolver("math:pi")
        mod = types.ModuleType("k32_dummy_impl_mod")
        mod.factory = lambda **kwargs: kwargs
        import sys
        sys.modules["k32_dummy_impl_mod"] = mod
        self.addCleanup(sys.modules.pop, "k32_dummy_impl_mod", None)
        self.assertIs(resolver("k32_dummy_impl_mod:factory"), mod.factory)


class KimiK32RecipeTests(unittest.TestCase):
    def test_describe_checkpoint_and_select_recipe(self):
        from hcu_sglang import recipes

        cfg = _k32_checkpoint_config()
        facts = recipes.describe_checkpoint(cfg, {"tp_size": "8", "ep_size": "8"})
        self.assertEqual(facts["family"], "kimi_k32_flash_slimquant_w4a8")
        self.assertEqual(facts["text_model_type"], "kimi_k32_flash_text")
        self.assertEqual(facts["hidden_size"], HIDDEN)
        self.assertEqual(facts["num_experts"], EXPERTS)
        self.assertEqual(facts["num_hidden_layers"], LAYERS)
        self.assertEqual(facts["num_experts_per_tok"], TOP_K)

        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "config.json").write_text(json.dumps(cfg))
            for args in (
                recipes.parse_launch_args(["--model-path", tmp, "--tp", "8"]),
                recipes.parse_launch_args(
                    [
                        "--model-path", tmp,
                        "--tp-size", "8", "--attn-dp-size", "8", "--ep-size", "8",
                    ]
                ),
            ):
                selected = recipes.select_recipe(tmp, args)
                self.assertIsNotNone(selected)
                name, recipe = selected
                self.assertEqual(name, "kimi-k32-flash-w4a8_decode_dp8ep8.yaml")
                self.assertEqual(recipe["env"]["HCU_KIMI32_FUSED_RMS_NORM_GATED"], "1")
                self.assertEqual(recipe["env"]["SGLANG_W4A8_TPMOE_FUSED_ACT_QUANT"], "1")
                self.assertEqual(recipe["env"]["SGLANG_USE_INT4_W4A8"], "1")

            wrong = recipes.parse_launch_args(["--model-path", tmp, "--tp", "4"])
            self.assertIsNone(recipes.select_recipe(tmp, wrong))
            dp_args = recipes.parse_launch_args(
                ["--model-path", tmp, "--tp-size", "8", "--attn-dp-size", "8", "--ep-size", "8"]
            )
            self.assertEqual(dp_args["tp_size"], "8")
            self.assertEqual(dp_args["attn_dp_size"], "8")
            self.assertEqual(dp_args["ep_size"], "8")
            self.assertNotIn("enable_dp_attention", dp_args)
            self.assertEqual(recipes.describe_checkpoint(cfg, dp_args)["attn_dp_size"], "8")
            dp_only = recipes.parse_launch_args(
                ["--model-path", tmp, "--tp-size", "8", "--dp-size", "8", "--ep-size", "8"]
            )
            self.assertEqual(dp_only["dp_size"], "8")
            self.assertEqual(recipes.describe_checkpoint(cfg, dp_only)["attn_dp_size"], "1")

    def test_prefill_and_decode_entry_selection(self):
        import os
        from unittest.mock import patch

        from hcu_sglang import recipes
        from hcu_sglang.models.kimi_k32_flash import use_pipeline_model

        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "config.json").write_text(json.dumps(_k32_checkpoint_config()))
            common = [
                "--dtype", "bfloat16", "--quantization", "slimquant_w4a8_marlin",
                "--linear-attn-prefill-backend", "triton",
            ]
            for mode, options, use_pp in (
                ("prefill", ["--tp-size", "2", "--pp-size", "2"], True),
                ("prefill", ["--tp-size", "8", "--ep-size", "1"], True),
                ("", ["--tp", "2", "--pp=2"], True),
                ("", ["--tp-size", "8", "--attn-dp-size", "8", "--ep-size", "8"], False),
                ("decode", ["--tp", "8", "--pp", "1"], False),
                ("", [
                    "--tp-size", "4", "--attn-dp-size", "4", "--ep-size", "4",
                    "--disaggregation-mode", "decode", "--speculative-algorithm", "EAGLE3",
                    "--speculative-num-steps", "3", "--speculative-eagle-topk", "1",
                    "--speculative-num-draft-tokens", "4", "--speculative-draft-model-path", "/draft",
                    "--speculative-draft-model-quantization", "compressed-tensors",
                ], False),
            ):
                args = common + options
                with self.subTest(mode=mode, options=options), patch.dict(
                    os.environ,
                    {"HCU_K32_BENCHMARK": mode, "SGLANG_PP_LAYER_PARTITION": ""},
                ), patch.object(sys, "argv", ["serve", *args]):
                    self.assertEqual(use_pipeline_model(), use_pp)
                    name, recipe = recipes.select_recipe(tmp, recipes.parse_launch_args(args))
                    if use_pp:
                        self.assertEqual(name, "kimi-k32-flash-w4a8.yaml")
                        self.assertEqual(recipe["env"]["SGLANG_W4A8_TPMOE_BACKEND"], "aiter")
                    else:
                        self.assertEqual(name, "kimi-k32-flash-w4a8_decode_dp8ep8.yaml")
                        if "--disaggregation-mode" in options:
                            parsed = recipes.parse_launch_args(args)
                            env, _ = recipes.resolve(recipe, parsed, inherited={})
                            self.assertEqual(env["SGLANG_W4A8_TPMOE_BACKEND"], "aiter")
                            self.assertTrue(env["SGLANG_KIMI32_EXPERTS_IMPL"].endswith(":KimiMegaMoEExperts"))
                            parsed["disaggregation_mode"] = "prefill"
                            self.assertIsNone(recipes.select_recipe(tmp, parsed))

        with patch.dict(os.environ, {
            "HCU_K32_BENCHMARK": "", "SGLANG_PP_LAYER_PARTITION": "23,22",
        }), patch.object(sys, "argv", ["worker"]):
            self.assertTrue(use_pipeline_model())

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
    def test_pd_w4a8_expert_repack(self):
        import torch

        from hcu_sglang.models.kimi_k32_flash.repack_k32_w4a8 import (
            checkpoint_packed_to_humming_words, humming_words_to_checkpoint_packed,
        )

        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            raw = torch.arange(256, device=device).to(torch.uint8)
            for src in (raw.reshape(4, 8, 8), raw.reshape(8, 32).T.view(torch.int8)):
                data = src.contiguous().view(torch.uint8).int()
                byte = ((data >> 4) ^ 8) | (((data & 15) ^ 8) << 4)
                shifts = torch.arange(4, device=device) * 8
                expected = (byte.unflatten(-1, (-1, 4)) << shifts).sum(-1).int()
                packed = checkpoint_packed_to_humming_words(src)
                self.assertTrue(torch.equal(packed, expected))
                decoded = humming_words_to_checkpoint_packed(packed)
                self.assertTrue(torch.equal(decoded, src.view(torch.int8)))

    @unittest.skipUnless(importlib.util.find_spec("sglang"), "requires SGLang")
    def test_pd_moba_reuses_prefill_values_at_verify(self):
        from unittest.mock import patch

        import torch
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from hcu_sglang.models.kimi_k32_flash import moba

        torch.manual_seed(43)
        q = torch.randn(16, 2, 256)
        k = torch.randn(16, 1, 256)
        v = moba._nvfp4_values(k)
        self.assertFalse(torch.equal(k, v))
        expected, _ = moba._attend(q, k[:, 0], v[:, 0], 4, 512)
        order = torch.randperm(16)
        keys, values = torch.zeros_like(k), torch.zeros_like(v)
        keys[order[:12]], values[order[:12]] = k[:12], v[:12]

        def store(layer, loc, new_keys, new_values):
            keys[loc], values[loc] = new_keys, new_values

        pool = SimpleNamespace(req_to_token=order[None, :])
        router = SimpleNamespace(
            read=lambda _: SimpleNamespace(kv=lambda: (keys, values)),
            layer=lambda _: SimpleNamespace(store=store),
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY, batch_size=1,
            req_pool_indices=torch.tensor([0]), positions=torch.arange(12, 16),
            spec_info=SimpleNamespace(draft_token_num=4),
        )
        with patch.object(moba, "get_kv_layers", return_value=router), patch.object(
            moba, "get_req_to_token_pool", return_value=pool
        ), patch.object(moba.KVWriteLoc, "for_batch", return_value=order[12:]), patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=False
        ):
            result = moba._paged_moba(
                SimpleNamespace(layer_id=5), q[12:], k[12:], batch, 4, 512, None, None
            )
        torch.testing.assert_close(result, expected[12:])
        torch.testing.assert_close(keys[order], k)
        torch.testing.assert_close(values[order], v)
        batch._original_forward_mode = ForwardMode.IDLE
        self.assertIs(moba.KimiK32DecodeMoBA.forward(None, None, q, batch), q)

    def test_pd_eagle3_recipe_and_runtime(self):
        import os
        from unittest.mock import patch

        from hcu_sglang import recipes
        from hcu_sglang.models.kimi_k32_flash.serving import validate_runtime

        spec = SimpleNamespace(
            speculative_algorithm="EAGLE3", speculative_num_steps=3, speculative_eagle_topk=1,
            speculative_num_draft_tokens=4, speculative_draft_model_path="/draft",
            speculative_draft_model_quantization="compressed-tensors",
        )
        parallel = SimpleNamespace(
            pp_size=2, tp_size=2, moe_ep_size=1, attn_dp_size=1,
            attn_cp_size=1, attn_dcp_size=1, moe_dp_size=1,
        )
        memory = SimpleNamespace(enable_unified_memory=False)
        env = {"HCU_K32_BENCHMARK": "", "SGLANG_W4A8_TPMOE_BACKEND": "aiter"}
        with patch.dict(os.environ, env), tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "config.json").write_text(json.dumps(_k32_checkpoint_config()))
            args = dict(
                tp_size="2", pp_size="2", disaggregation_mode="prefill",
                dtype="bfloat16", quantization="slimquant_w4a8_marlin",
                linear_attn_prefill_backend="triton",
                **{k: str(v) for k, v in vars(spec).items()},
            )
            self.assertEqual(recipes.select_recipe(tmp, args)[0], "kimi-k32-flash-w4a8.yaml")
            validate_runtime(parallel, memory, spec, disaggregation_mode="prefill")
            for mode in ("null", "decode"):
                with self.assertRaises(ValueError):
                    validate_runtime(parallel, memory, spec, disaggregation_mode=mode)
            for k, v in (("speculative_num_steps", 2), ("speculative_eagle_topk", 2),
                         ("speculative_num_draft_tokens", 3), ("speculative_draft_model_path", ""),
                         ("speculative_draft_model_quantization", "unquant")):
                with self.subTest(k=k), patch.object(spec, k, v), self.assertRaises(ValueError):
                    validate_runtime(parallel, memory, spec, disaggregation_mode="prefill")
            with patch.dict(os.environ, {"HCU_K32_BENCHMARK": "prefill"}):
                with self.assertRaises(ValueError):
                    validate_runtime(parallel, memory, spec, disaggregation_mode="prefill")

    @unittest.skipUnless(importlib.util.find_spec("sglang"), "requires SGLang")
    def test_pd_eagle3_validation_preserves_native_constraints(self):
        from unittest.mock import patch

        from sglang.srt.arg_groups.validation_hook import check_pipeline_parallel_compat
        from hcu_sglang.models.kimi_k32_flash import ARCHITECTURE
        from hcu_sglang.models.kimi_k32_flash.pipeline_config import around_pipeline_check

        cfg = SimpleNamespace(
            tp_size=2, pp_size=2, ep_size=1, attn_dp_size=1, disaggregation_mode="prefill",
            enable_multi_layer_eagle=False, speculative_algorithm="EAGLE3",
            speculative_num_steps=3, speculative_eagle_topk=1, speculative_num_draft_tokens=4,
            speculative_draft_model_path="/draft", speculative_draft_model_quantization="compressed-tensors",
            disable_overlap_schedule=True, scheduler_recv_interval=1, min_free_slots_delay=None,
        )
        model = SimpleNamespace(hf_config=SimpleNamespace(architectures=[ARCHITECTURE]))
        with patch("sglang.srt.arg_groups.model_override_base.model_config_of", return_value=model):
            around_pipeline_check(check_pipeline_parallel_compat, cfg)
            self.assertEqual(cfg.speculative_algorithm, "EAGLE3")
            for name, value in (("disable_overlap_schedule", False), ("enable_multi_layer_eagle", True),
                                ("scheduler_recv_interval", 2), ("disaggregation_mode", "null")):
                with patch.object(cfg, name, value), self.assertRaises(AssertionError):
                    around_pipeline_check(check_pipeline_parallel_compat, cfg)
            model.hf_config.architectures = ["Other"]
            with self.assertRaises(AssertionError):
                around_pipeline_check(check_pipeline_parallel_compat, cfg)

    @unittest.skipUnless(importlib.util.find_spec("sglang"), "requires SGLang")
    def test_pp_eagle3_passes_aux_and_image_to_tail(self):
        from unittest.mock import patch

        import torch
        from hcu_sglang.models.kimi_k32_flash import pipeline

        def run_stage(first, proxy=None):
            def layer(x, blocks, batch):
                if int(x.item()) % 8 == 0:
                    blocks.append(x)
                return x + 1

            def identity(x):
                return x

            group = SimpleNamespace(is_first_rank=first, is_last_rank=not first)
            body = SimpleNamespace(
                start_layer=0 if first else 23, end_layer=23 if first else 45,
                block_size=8, pp_group=group, layers=[layer] * 45, norm=identity,
                output_attn_res_norm=None, output_attn_res_proj=None, eps=0,
            )
            lm = SimpleNamespace(model=body, config=SimpleNamespace(num_hidden_layers=45))
            pipeline.KimiK32FlashForConditionalGeneration.set_eagle3_layers_to_capture(
                SimpleNamespace(language_model=lm), [7, 23, 44],
            )
            batch = SimpleNamespace(
                forward_mode=SimpleNamespace(is_extend_without_speculative=lambda: True),
                mm_input_embeds=torch.tensor([123]) if first else None,
            )
            with patch.object(pipeline, "_mix", side_effect=lambda x, *args: x + 100), \
                    patch.object(pipeline, "get_parallel", return_value=SimpleNamespace(attn_dp_size=1)), \
                    patch.object(pipeline, "benchmark_mode", return_value=""):
                out = pipeline.TextBody._forward_layers(
                    body, None, None, batch, torch.tensor([0]) if first else None, proxy,
                )
            return out, batch

        proxy, _ = run_stage(True)
        self.assertEqual(proxy["eagle3_7"].item(), 8)
        (out, aux), batch = run_stage(False, proxy)
        self.assertEqual(out.item(), 145)
        self.assertEqual([x.item() for x in aux], [8, 24, 145])
        self.assertEqual(batch.mm_input_embeds.item(), 123)
        del proxy.tensors["eagle3_7"]
        with self.assertRaises(KeyError):
            run_stage(False, proxy)

    def test_recipe_env_precedence_and_precision_switch(self):
        from hcu_sglang import recipes

        recipe = recipes.load_recipe("kimi-k32-flash-w4a8_decode_dp8ep8.yaml")
        env, sources = recipes.resolve(recipe, {}, inherited={}, configured={})
        self.assertEqual(env["HCU_KIMI32_FUSED_RMS_NORM_GATED"], "1")
        self.assertEqual(sources["HCU_KIMI32_FUSED_RMS_NORM_GATED"], "default")
        self.assertEqual(env["SGLANG_W4A8_TPMOE_FUSED_ACT_QUANT"], "1")
        env2, sources2 = recipes.resolve(
            recipe, {}, inherited={"HCU_KIMI32_FUSED_RMS_NORM_GATED": "0"}, configured={}
        )
        self.assertEqual(env2["HCU_KIMI32_FUSED_RMS_NORM_GATED"], "0")
        self.assertEqual(sources2["HCU_KIMI32_FUSED_RMS_NORM_GATED"], "explicit")


class KimiK32ModelRegistryTests(unittest.TestCase):
    def test_is_arch_supported_hook_registers_lazy_family(self):
        from unittest import mock

        detection = SimpleNamespace(is_hcu=lambda: True)
        entries = SimpleNamespace(
            EntryClass=[
                type(
                    "KimiK32FlashForConditionalGeneration",
                    (),
                    {"__module__": "hcu_sglang.models.kimi_k32_flash.model"},
                ),
                type(
                    "KimiK32FlashForCausalLM",
                    (),
                    {"__module__": "hcu_sglang.models.kimi_k32_flash.model"},
                ),
            ]
        )
        reg_mod = _load_module("k32_model_registry_under_test", PACKAGE.parent / "registry.py")
        holder = SimpleNamespace(models={}, get_supported_archs=lambda: holder.models.keys())
        with mock.patch.dict(sys.modules, {"hcu_sglang.utils.detection": detection}), mock.patch(
            "importlib.import_module", return_value=entries
        ):
            ok = reg_mod.around_is_arch_supported(
                lambda registry, arch: False,
                holder,
                "KimiK32FlashForConditionalGeneration",
            )
        self.assertTrue(ok)
        self.assertIn("KimiK32FlashForCausalLM", holder.models)
        with mock.patch.dict(sys.modules, {"hcu_sglang.utils.detection": detection}), mock.patch(
            "importlib.import_module", return_value=entries
        ):
            unknown = reg_mod.around_is_arch_supported(
                lambda registry, arch: False, holder, "NotARealArch"
            )
        self.assertFalse(unknown)


class KimiK32HooksTests(unittest.TestCase):
    def setUp(self):
        self.hooks = _load_module("k32_hooks_under_test", PACKAGE / "hooks.py")

    def test_mqa_verify_packs_graph_row_offsets_as_int32(self):
        from unittest import mock

        try:
            import torch
        except ModuleNotFoundError:
            self.skipTest("requires torch CPU tensors")
        hooks = _load_module("k32_e2e", PACKAGE / "e2e_hooks.py")
        kernel = mock.Mock()
        kernel.default_num_splits.return_value = 64
        hooks._MQA_MOD = kernel
        q = torch.empty((8, 32, 256), dtype=torch.bfloat16)
        k = torch.empty((8, 1, 256), dtype=torch.bfloat16)
        kv_indptr = torch.tensor([0, 3, 8], dtype=torch.int32)
        indices = torch.arange(8)
        for mode in ("VERIFY", "DRAFT_EXTEND"):
            for offsets in (
                torch.arange(0, 12, 4),
                torch.arange(0, 12, 4, dtype=torch.int32),
                torch.arange(12, dtype=torch.int32)[::4],
                None,
            ):
                with self.subTest(mode=mode, offsets=offsets):
                    self.assertTrue(hooks._mqa_verify_fwd(
                        q, k, k, torch.empty_like(q), k, k, offsets, kv_indptr,
                        indices, None, True, None, 4, 1., 1., 1 / 16, _mode_tag=mode,
                    ))
                    args = kernel.mqa_shared_kv_forward.call_args.kwargs
                    self.assertIs(args["kv_indptr"], kv_indptr)
                    self.assertIs(args["kv_indices"], indices)
                    actual = args["qo_indptr"]
                    if offsets is None:
                        self.assertIsNone(actual)
                    else:
                        self.assertEqual(actual.dtype, torch.int32)
                        self.assertTrue(actual.is_contiguous())
                        self.assertEqual(actual.tolist(), [0, 4, 8])

    def test_register_targets_cover_staging_patches(self):
        source = (PACKAGE / "hooks.py").read_text(encoding="utf-8")
        for target in (
            "sglang.srt.configs.model_config.is_multimodal_model",
            "sglang.srt.configs.model_config.is_encoderless_language_only_model",
            "supports_causal_media_architectures",
            "multimodal_processor.import_processors",
            "_get_vlm_warmup_image_base64",
            "KimiK3ForConditionalGeneration.",
            "Rope2DPosEmbRepeated.get_freqs_cis",
            "KimiK3ChatEncodingAdapter.__init__",
            "KimiK3ChatEncodingAdapter.encode_messages",
            "ensure_reasoning_effort_value_field",
        ):
            self.assertIn(target, source, target)

    def test_reasoning_effort_template_kwargs(self):
        hooks = self.hooks

        def mapper(effort, table):
            if effort is None or effort == "none":
                return None
            return table[effort]

        levels = hooks._KIMI_K32_FLASH_LEVEL_BY_TIER
        self.assertEqual(levels["medium"], "medium")
        req = SimpleNamespace(
            chat_template_kwargs={"thinking_effort": "low"},
            reasoning_effort=None,
            reasoning_effort_value=None,
        )
        out = hooks._k32_prepare_template_kwargs(
            req.chat_template_kwargs, req, levels, mapper=mapper
        )
        self.assertEqual(out["reasoning_effort"], "low")
        self.assertNotIn("thinking_effort", out)

        req2 = SimpleNamespace(
            chat_template_kwargs={},
            reasoning_effort="medium",
            reasoning_effort_value=15,
        )
        out2 = hooks._k32_prepare_template_kwargs({}, req2, levels, mapper=mapper)
        self.assertEqual(out2["reasoning_effort_value"], 15)
        # reasoning_effort_value alone is passed through without inventing a
        # tier reasoning_effort (mirrors the staging server logic).
        self.assertNotIn("reasoning_effort", out2)

        req3 = SimpleNamespace(
            chat_template_kwargs={"thinking": False},
            reasoning_effort="high",
            reasoning_effort_value=None,
        )
        out3 = hooks._k32_prepare_template_kwargs(
            {"thinking": False}, req3, levels, mapper=mapper
        )
        self.assertNotIn("reasoning_effort", out3)

        req4 = SimpleNamespace(
            chat_template_kwargs={"reasoning_effort": "max"},
            reasoning_effort="low",
            reasoning_effort_value=None,
        )
        out4 = hooks._k32_prepare_template_kwargs(
            req4.chat_template_kwargs, req4, levels, mapper=mapper
        )
        self.assertEqual(out4["reasoning_effort"], "max")

    def test_multimodal_arch_hooks_delegate_other_models(self):
        hooks = self.hooks
        self.assertTrue(
            hooks.around_is_multimodal_model(
                lambda archs: False, ["KimiK32FlashForConditionalGeneration"]
            )
        )
        self.assertFalse(hooks.around_is_multimodal_model(lambda archs: False, ["Llama"]))
        self.assertTrue(
            hooks.around_is_encoderless_language_only_model(
                lambda archs: False, ["KimiK32FlashForConditionalGeneration"]
            )
        )
        self.assertTrue(
            hooks.around_supports_causal_media_architectures(
                lambda archs, **kw: False, ["KimiK32FlashForConditionalGeneration"]
            )
        )
        self.assertFalse(
            hooks.around_supports_causal_media_architectures(
                lambda archs, **kw: False, ["KimiK3ForConditionalGeneration"]
            )
        )

    def test_rope_grid_dynamic_expansion(self):
        hooks = self.hooks

        class Rope:
            max_height = 64
            max_width = 64
            _buffers = {"freqs_cis": object()}

        rope = Rope()
        hooks._is_hcu = lambda: True
        called = {}

        def original(self, grid_thws, device, *, grid_thw_list=None):
            called["grid"] = grid_thw_list
            return "ok"

        out = hooks.around_rope2d_get_freqs_cis(
            original, rope, None, None, grid_thw_list=[[1, 96, 80]]
        )
        self.assertEqual(out, "ok")
        self.assertEqual((rope.max_height, rope.max_width), (96, 80))
        self.assertNotIn("freqs_cis", rope._buffers)


if __name__ == "__main__":
    unittest.main()
