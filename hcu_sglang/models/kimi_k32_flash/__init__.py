# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Kimi-K3.2-Flash owned model adaptation."""

ARCHITECTURE = "KimiK32FlashForConditionalGeneration"
MODEL_TYPE = "kimi_k32_flash"
DRAFT_ARCHITECTURE = "Eagle3KimiK32FlashForCausalLM"
DRAFT_TYPE = "kimi_k32_flash_eagle3"
AUX_LAYERS = (7, 23, 44)
NUM_SPEC_TOKENS = 3
VERIFY_WIDTH = NUM_SPEC_TOKENS + 1
ARCHITECTURES = (ARCHITECTURE, DRAFT_ARCHITECTURE)


def validate_spec(spec, *, pd_prefill=False):
    quant = "compressed-tensors" if pd_prefill else "unquant"
    if (
        spec.speculative_algorithm != "EAGLE3"
        or spec.speculative_num_steps != NUM_SPEC_TOKENS
        or spec.speculative_eagle_topk != 1
        or spec.speculative_num_draft_tokens != VERIFY_WIDTH
        or not spec.speculative_draft_model_path
        or spec.speculative_draft_model_quantization not in (None, quant)
    ):
        raise ValueError(
            "K3.2 Flash EAGLE3 requires a draft model with steps=3, topk=1, draft_tokens=4"
        )


def use_pipeline_model():
    import os
    import sys

    from hcu_sglang.recipes import parse_launch_args

    if os.getenv("HCU_K32_BENCHMARK") == "prefill":
        return True
    args = parse_launch_args(sys.argv[1:])
    if "pp_size" in args:
        return args["pp_size"] == "2"
    partition = os.getenv("SGLANG_PP_LAYER_PARTITION", "")
    return len(partition.split(",")) == 2


def ensure_registered(registry):
    from .entries import EntryClass

    for cls in EntryClass:
        registry.models[cls.__name__] = cls


def register_hooks():
    from . import config

    config.register_hooks()
