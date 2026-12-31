# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from hcu_sglang.models.kimi_k32_flash.eagle3_kimi_k32_flash import (
    Eagle3KimiK32FlashForCausalLM,
)
from hcu_sglang.models.kimi_k32_flash.model import (
    KimiK32FlashForCausalLM,
    KimiK32FlashForConditionalGeneration,
)

from .. import use_pipeline_model

if use_pipeline_model():
    from hcu_sglang.models.kimi_k32_flash.pipeline import (
        KimiK32FlashForConditionalGeneration,
    )

EntryClass = [
    KimiK32FlashForConditionalGeneration,
    KimiK32FlashForCausalLM,
    Eagle3KimiK32FlashForCausalLM,
]
