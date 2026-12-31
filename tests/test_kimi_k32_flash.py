import os
import unittest
from unittest.mock import patch
from collections import Counter
from io import BytesIO
from types import SimpleNamespace

from hcu_sglang import recipes
from hcu_sglang.models.kimi_k32_flash import AUX_LAYERS, validate_spec
from hcu_sglang.models.kimi_k32_flash.layout import kda_reduce_parts, query_layout, query_slice
from hcu_sglang.models.kimi_k32_flash.prepare_draft import (
    check_weight_bytes, draft_config, plan_weights,
)
from hcu_sglang.models.kimi_k32_flash.serving import (
    align_vision_rope, around_admit, benchmark_prefix, benchmark_seed,
    benchmark_span, set_effort, validate_runtime,
)
from hcu_sglang.models.kimi_k32_flash.weights import destination, expected_count, stage_owns


def spec(**changes):
    options = dict(
        speculative_algorithm="EAGLE3", speculative_num_steps=3, speculative_eagle_topk=1,
        speculative_num_draft_tokens=4, speculative_draft_model_path="draft",
        speculative_draft_model_quantization="unquant",
    )
    return SimpleNamespace(**(options | changes))


def checkpoint():
    text = dict(
        model_type="kimi_k32_flash_text", hidden_size=4352, num_hidden_layers=45,
        num_attention_heads=32, num_experts=576, num_experts_per_token=16, num_shared_experts=2,
        moe_intermediate_size=2048, routed_expert_hidden_size=2048, routed_scaling_factor=1.0,
        moba_config=dict(block_size=4, topk=512), linear_attn_config=dict(head_dim=64, head_v_dim=128),
        vocab_size=163840, attn_res_block_size=8, rms_norm_eps=1e-5,
        bos_token_id=163584, eos_token_id=163585, pad_token_id=163839,
        max_position_embeddings=10485760,
    )
    return dict(
        model_type="kimi_k32_flash", architectures=["KimiK32FlashForConditionalGeneration"],
        dtype="bfloat16", text_config=text,
        quantization_config=dict(quant_method="slimquant_w4a8", activation_scheme="dynamic"),
    )


class PipelineServingTests(unittest.TestCase):
    def test_real_pipeline_recipe(self):
        recipe = recipes.load_recipe("kimi-k32-flash-w4a8.yaml")
        base = "--quantization slimquant_w4a8_marlin --linear-attn-prefill-backend triton"
        for mode, flags, expected in (
            (None, "--tp 2 --pp 2", True),
            ("", "--tp-size 2 --pp-size 2 --ep-size 1", True),
            ("decode", "--tp 2 --pp 2", False),
            ("", "--tp 2 --pp 2 --speculative-algorithm EAGLE3", False),
            ("", "--tp 2 --pp 2 --speculative-draft-model-path draft", False),
            ("", "--tp 4 --pp 2", False),
            ("", "--tp 2 --pp 2 --ep 2", False),
            ("", "--tp 2 --pp 2 --attn-dp-size 2", False),
        ):
            with self.subTest(flags=flags, mode=mode), patch.dict(os.environ):
                if mode is None:
                    os.environ.pop("HCU_K32_BENCHMARK", None)
                else:
                    os.environ["HCU_K32_BENCHMARK"] = mode
                args = recipes.parse_launch_args((base + " " + flags).split())
                facts = recipes.describe_checkpoint(checkpoint(), args)
                self.assertEqual(recipes._match_rule(recipe["match"], facts, args), expected)

    def test_pipeline_does_not_relax_other_runtime_checks(self):
        parallel = dict(tp_size=2, pp_size=2, attn_dp_size=1, moe_ep_size=1,
                        attn_cp_size=1, attn_dcp_size=1, moe_dp_size=1)
        no_draft = spec(speculative_algorithm=None, speculative_draft_model_path=None)

        def validate(options=no_draft, unified=False, **changes):
            validate_runtime(SimpleNamespace(**(parallel | changes)),
                             SimpleNamespace(enable_unified_memory=unified), options)

        with patch.dict("os.environ", SGLANG_W4A8_TPMOE_BACKEND="aiter", HCU_K32_BENCHMARK=""):
            validate()
            validate(spec(), tp_size=8, pp_size=1)
            for kwargs in (
                dict(pp_size=1), dict(tp_size=4), dict(moe_ep_size=2),
                dict(attn_dp_size=2), dict(attn_cp_size=2), dict(attn_dcp_size=2),
                dict(moe_dp_size=2), dict(unified=True), dict(options=spec()),
                dict(options=spec(speculative_algorithm=None)),
            ):
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    validate(**kwargs)
            with patch.dict("os.environ", HCU_K32_BENCHMARK="prefill"):
                validate(tp_size=4)
                with self.assertRaises(ValueError):
                    validate(spec())
            with patch.dict("os.environ", HCU_K32_BENCHMARK="decode"), self.assertRaises(ValueError):
                validate()
            with patch.dict("os.environ", SGLANG_W4A8_TPMOE_BACKEND=""), self.assertRaises(ValueError):
                validate()

    def test_vision_rope_covers_merge_padding(self):
        for merge, expected in (((3, 3), (513, 513)), ((2, 3), (512, 513)), ((2, 2), (512, 512))):
            rope = SimpleNamespace(max_height=512, max_width=512)
            tower = SimpleNamespace(encoder=SimpleNamespace(rope_2d=rope), merge_kernel_size=merge)
            for _ in range(2):
                align_vision_rope(tower)
                self.assertEqual((rope.max_height, rope.max_width), expected)


class KdaPrefillPartsTest(unittest.TestCase):
    def test_boundaries(self):
        sizes = (80, 4000, 7999, 8000, 8001, 16383, 16384, 32000, 32768)
        self.assertEqual([kda_reduce_parts(n) for n in sizes], [1, 1, 1, 2, 2, 2, 3, 3, 3])


class PipelineWeightsTests(unittest.TestCase):
    def test_text_weights_have_one_owner(self):
        names = ["language_model.model.embed_tokens.weight", "language_model.model.norm.weight",
                 "language_model.lm_head.weight", "language_model.model.output_attn_res_proj.weight",
                 "language_model.model.output_attn_res_norm.weight"]
        names += [f"language_model.model.layers.{i}.self_attn.c_proj.weight" for i in range(45)]
        for name in names:
            self.assertNotEqual(stage_owns(name, 0, 22, 45), stage_owns(name, 22, 45, 45))
        self.assertTrue(stage_owns(names[0], 0, 22, 45))
        self.assertFalse(stage_owns(names[-1], 0, 22, 45))
        self.assertTrue(stage_owns(names[5 + 22], 22, 45, 45))
        with self.assertRaises(ValueError):
            stage_owns("language_model.model.layers.45.input_layernorm.weight", 0, 22, 45)


class ChunkedBenchmarkTests(unittest.TestCase):
    @staticmethod
    def request(hit, start=0):
        return SimpleNamespace(
            extra_key=f"k32-benchmark-{hit}", prefix_len=start, origin_input_ids=range(32000),
            output_ids=[], retracted_stain=False,
        )

    def test_prefill_budget_tracks_context_and_suffix(self):
        config = SimpleNamespace(tp_size=2, pp_size=2)
        context = SimpleNamespace(get_parallel=lambda: config)
        with patch.dict("sys.modules", {"sglang.srt.runtime_context": context}):
            for n, s, limit, expected in (
                (8000, 80, None, 48), (32000, 320, None, 24),
                (128000, 1280, None, 6), (256000, 2560, None, 3),
                (1000000, 10000, None, 1), (32000, 4000, None, 2),
                (32000, 320, 4, 4), (32000, 32000, None, None),
            ):
                req = self.request(n - s)
                req.origin_input_ids = range(n)
                adder = SimpleNamespace(rem_chunk_tokens=16384, can_run_list=[],
                                        prefill_max_requests=limit)
                around_admit(lambda *args: False, adder, req)
                self.assertEqual(adder.rem_chunk_tokens, 16384)
                self.assertEqual(adder.prefill_max_requests, expected)
            config.tp_size = 4
            around_admit(lambda *args: False, adder, self.request(31680))
            self.assertIsNone(adder.prefill_max_requests)

    def test_replica_seeds_and_dp_groups(self):
        config = SimpleNamespace(random_seed=100, attn_dp_rank=0)
        context = SimpleNamespace(get_device=lambda: config, get_parallel=lambda: config)
        with patch.dict("sys.modules", {"sglang.srt.runtime_context": context}):
            seed = benchmark_seed(7)
            config.attn_dp_rank = 1
            self.assertEqual(benchmark_seed(7), seed)
            group = benchmark_seed(7, split=True)
            self.assertNotEqual(seed, group)
            config.random_seed += 1
            self.assertNotIn(benchmark_seed(7), (seed, group))

    def test_admission_charges_only_computed_rows(self):
        for chunk in (8196, 16392, 32768):
            adder = SimpleNamespace(rem_chunk_tokens=chunk, can_run_list=[])

            def accept(owner, req):
                self.assertEqual(owner.rem_chunk_tokens, chunk + 28000)
                owner.can_run_list.append(req)
                owner.rem_chunk_tokens -= len(req.origin_input_ids)
                return True

            self.assertTrue(around_admit(accept, adder, self.request(28000)))
            self.assertEqual(adder.rem_chunk_tokens, chunk - 4000)

    def test_no_credit_on_rejection_or_resume(self):
        adder = SimpleNamespace(rem_chunk_tokens=8196, can_run_list=[])
        seen = []

        def reject(owner, req):
            seen.append(owner.rem_chunk_tokens)

        around_admit(reject, adder, self.request(31680))
        around_admit(reject, adder, self.request(4000, 12196))
        around_admit(reject, adder, SimpleNamespace(prefix_len=0, extra_key=None))
        self.assertEqual(seen, [8196 + 31680, 8196, 8196])
        self.assertEqual(adder.rem_chunk_tokens, 8196)

    def test_chunk_prefix_is_not_a_cache_hit(self):
        for hit in (0, 4000, 28000, 31680):
            for chunk in (8196, 16392, 32768):
                start = 0
                rows = 0
                while start < 32000:
                    size = min(32000 - start, chunk + (hit if start == 0 else 0))
                    prefix, cached = benchmark_span(self.request(hit, start), size)
                    self.assertEqual(cached, hit)
                    self.assertLessEqual(start + size - prefix, chunk)
                    rows += start + size - prefix
                    start += size
                self.assertEqual(rows, 32000 - hit)

    def test_invalid_chunks(self):
        for hit, start, size in ((28000, 0, 8196), (4000, 2, 8196), (0, 31990, 20)):
            with self.assertRaises(ValueError):
                benchmark_span(self.request(hit, start), size)
        req = self.request(0)
        req.retracted_stain = True
        with self.assertRaises(ValueError):
            benchmark_span(req, 8196)


class KimiK32MetadataTests(unittest.TestCase):
    def test_kvv_numeric_effort(self):
        request = SimpleNamespace(chat_template_kwargs={}, reasoning_effort="low")
        set_effort(request, 100)
        self.assertEqual(request.chat_template_kwargs, {"reasoning_effort_value": 100})
        self.assertIsNone(request.reasoning_effort)
        for invalid in (False, 0, 101, 1.5, "75"):
            with self.assertRaises(ValueError):
                set_effort(request, invalid)

    def test_prefill_shards(self):
        for count in (80, 511, 512, 519, 2051, 4000, 8000, 32001):
            for tp in (1, 2, 4, 8):
                spans = [query_slice(count, i, tp) for i in range(tp)]
                if count < 512:
                    self.assertEqual(spans, [(0, count, count)] * tp)
                    continue
                self.assertEqual(spans[0][0], 0)
                self.assertEqual(spans[-1][1], count)
                for (lo, hi, stride), nxt in zip(spans, spans[1:]):
                    self.assertEqual(hi, nxt[0])
                    self.assertEqual(hi - lo, stride)
                    self.assertEqual(stride, nxt[2])
                self.assertGreater(spans[-1][1], spans[-1][0])

    def test_benchmark_prefix(self):
        request = SimpleNamespace(prompt=[1000] * 128, stream=True, return_token_ids=True,
                                  ignore_eos=True, max_tokens=4096)
        self.assertEqual(benchmark_prefix("decode", request, {}), 127)
        request.max_tokens = 1
        headers = {"x-benchmark-prefix-length": "119", "x-benchmark-concurrency": "2"}
        self.assertEqual(benchmark_prefix("prefill", request, headers), 119)
        headers["x-benchmark-prefix-length"] = "128"
        with self.assertRaises(ValueError):
            benchmark_prefix("prefill", request, headers)

    def test_single_chain(self):
        validate_spec(spec())
        for key, value in (
            ("speculative_num_steps", 2), ("speculative_num_draft_tokens", 3),
            ("speculative_algorithm", "DSPARK"), ("speculative_eagle_topk", 2),
            ("speculative_draft_model_quantization", "slimquant_w4a8_marlin"),
            ("speculative_draft_model_path", None),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_spec(spec(**{key: value}))

    def test_recipe_excludes_other_drafts(self):
        recipe = recipes.load_recipe("kimi-k32-flash-w4a8.yaml")
        base = "--tp 8 --quantization slimquant_w4a8_marlin --linear-attn-prefill-backend triton"
        for options, expected in ((spec(), True), (spec(speculative_num_draft_tokens=3), False)):
            tokens = base.split()
            for name, value in vars(options).items():
                tokens += ["--" + name.replace("_", "-"), str(value)]
            args = recipes.parse_launch_args(tokens)
            facts = recipes.describe_checkpoint(checkpoint(), args)
            self.assertEqual(recipes._match_rule(recipe["match"], facts, args), expected)

    def test_prefill_recipe(self):
        recipe = recipes.load_recipe("kimi-k32-flash-w4a8.yaml")
        self.assertEqual(recipe["env"]["SGLANG_W4A8_TPMOE_BACKEND"], "aiter")
        self.assertNotIn("HCU_K32_NATIVE_FLASHKDA", recipe["env"])
        self.assertIn("gfx936", recipe["hcu_archs"])
        args = recipes.parse_launch_args(
            "--tp 8 --quantization slimquant_w4a8_marlin --linear-attn-prefill-backend triton".split()
        )
        for mode in ("", "decode", "prefill"):
            with patch.dict("os.environ", HCU_K32_BENCHMARK=mode):
                facts = recipes.describe_checkpoint(checkpoint(), args)
                self.assertEqual(recipes._match_rule(recipe["match"], facts, args), mode == "prefill")

    def test_parallel_prefill_recipes(self):
        recipe = recipes.load_recipe("kimi-k32-flash-w4a8.yaml")
        options = "--quantization slimquant_w4a8_marlin --linear-attn-prefill-backend triton"
        for topology, expected in (
            ("--tp 4 --ep 2", True), ("--tp 8 --ep 2", True),
            ("--tp 2 --pp 2", True), ("--tp 4 --pp 2", True),
            ("--tp 8 --pp 2 --nnodes 2 --node-rank 0", True),
            ("--tp 8 --pp 2 --nnodes 2 --node-rank 1", True),
            ("--tp 8 --pp 2 --ep 2", False), ("--tp 16 --pp 2", False),
            ("--tp 8 --ep 2 --attn-dp-size 2 --enable-dp-lm-head", True),
            ("--tp 4 --ep 2 --attention-data-parallel-size 2 --enable-dp-lm-head", True),
            ("--tp 4 --ep 2 --attn-dp-size 2", False),
            ("--tp 4 --pp 2 --attn-dp-size 2 --enable-dp-lm-head", False),
            ("--tp 2", False), ("--tp 4 --ep 2 --pp 2", False),
            ("--tp 4 --pp 4", False), ("--tp 8 --ep 8", False),
        ):
            args = recipes.parse_launch_args((options + " " + topology).split())
            with patch.dict("os.environ", HCU_K32_BENCHMARK="prefill"):
                facts = recipes.describe_checkpoint(checkpoint(), args)
            self.assertEqual(recipes._match_rule(recipe["match"], facts, args), expected, topology)

    def test_verify_and_variable_acceptance(self):
        for mode, valid in (("verify", [4] * 4), ("extend", [1, 2, 3, 4]), ("decode", [1] * 4)):
            batch = SimpleNamespace(
                batch_size=4,
                forward_mode=SimpleNamespace(
                    is_decode=lambda: mode == "decode", is_target_verify=lambda: mode == "verify",
                    is_draft_extend_v2=lambda: mode == "extend",
                ),
                spec_info=SimpleNamespace(
                    draft_token_num=4, num_accept_tokens=SimpleNamespace(tolist=lambda: valid)
                ),
            )
            width = 1 if mode == "decode" else 4
            self.assertEqual(query_layout(batch, 4 * width), ([width] * 4, valid))
            with self.assertRaises(ValueError):
                query_layout(batch, 3 * width)
            if mode == "extend":
                valid[0] = 0
                with self.assertRaises(ValueError):
                    query_layout(batch, 16)

    def test_draft_only_config(self):
        source, target = checkpoint(), checkpoint()
        source["text_config"].update(
            max_position_embeddings=1048576, num_nextn_predict_layers=1,
            eagle_config=dict(eagle_aux_hidden_state_layer_ids=list(AUX_LAYERS),
                              eagle3_attn_res_recombine_last=True, index_share_for_mtp_iteration=True),
        )
        source["quantization_config"] = dict(config_groups={
            "linear": dict(format="mxfp8", weights=dict(group_size=32)),
            "experts": dict(format="mxfp4-pack-quantized", weights=dict(group_size=32)),
        })
        cfg = draft_config(source, target)
        self.assertEqual((cfg["target_layer_count"], cfg["num_hidden_layers"]), (45, 1))
        self.assertEqual(cfg["max_position_embeddings"], 1048576)
        self.assertNotIn("linear_attn_config", cfg)
        self.assertNotIn("quantization_config", cfg)
        target["text_config"]["vocab_size"] += 1
        with self.assertRaises(ValueError):
            draft_config(source, target)

    def test_draft_zero_and_missing_data(self):
        check_weight_bytes(BytesIO(b"\0\0\x01\0"), 2, 2, "valid")
        with self.assertRaisesRegex(ValueError, "Truncated"):
            check_weight_bytes(BytesIO(b"\x01"), 0, 2, "short")
        with self.assertRaisesRegex(ValueError, "All-zero"):
            check_weight_bytes(BytesIO(bytes(8704)), 0, 8704, "hnorm.weight")
        block = 8 * 1024**2
        with self.assertRaisesRegex(ValueError, "All-zero"):
            check_weight_bytes(BytesIO(b"a" * block + bytes(block) + b"b"), 0, 2 * block + 1, "head")

    def test_expert_weight_pairs(self):
        prefix = "language_model.model.layers.45.block_sparse_moe.experts"
        names = [
            f"{prefix}.{expert}.{part}.{suffix}"
            for expert in range(576) for part in ("w1", "w2", "w3")
            for suffix in ("weight_packed", "weight_scale")
        ]
        names.extend(f"language_model.model.layers.45.extra{i}.weight" for i in range(24))
        names.extend(f"language_model.model.layers.45.extra{i}.weight_scale" for i in range(8))
        names.append("language_model.model.layers.44.self_attn.key.weight")
        plan = plan_weights(names, 45)
        self.assertEqual(len(plan), 1752)
        self.assertNotIn(names[-1], plan)
        counts = Counter(destination(key)[0] for key in plan)
        for key, count in counts.items():
            self.assertEqual(count, expected_count(key, 576))
        names[1] = "language_model.model.layers.45.wrong.weight_scale"
        with self.assertRaises(ValueError):
            plan_weights(names, 45)

    def test_column_shards(self):
        for shard, part in enumerate("qkv"):
            key = f"model.layers.0.self_attn.{part}_conv1d.weight"
            self.assertEqual(destination(key), ("model.layers.0.self_attn.qkv_conv1d.weight", shard, None))
        for shard, part in enumerate(("gate", "up")):
            key = f"moe.shared_experts.{part}_proj.weight_scale"
            self.assertEqual(destination(key), ("moe.shared_experts.gate_up_proj.weight_scale", shard, None))
