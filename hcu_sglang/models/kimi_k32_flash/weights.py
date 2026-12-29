# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import re
from collections import Counter

_EXPERT = re.compile(r"(.+\.experts)\.(\d+)\.(w[123])\.(weight(?:_scale)?)$")
_MERGED = {
    ".shared_experts.gate_proj.": (".shared_experts.gate_up_proj.", 0),
    ".shared_experts.up_proj.": (".shared_experts.gate_up_proj.", 1),
    ".self_attn.q_conv1d.": (".self_attn.qkv_conv1d.", 0),
    ".self_attn.k_conv1d.": (".self_attn.qkv_conv1d.", 1),
    ".self_attn.v_conv1d.": (".self_attn.qkv_conv1d.", 2),
}


def destination(name):
    match = _EXPERT.fullmatch(name)
    if match:
        prefix, expert, shard, suffix = match.groups()
        group = "w2" if shard == "w2" else "w13"
        return f"{prefix}.{group}_{suffix}", shard, int(expert)
    for part, (merged, shard) in _MERGED.items():
        if part in name:
            return name.replace(part, merged), shard, None
    return name, None, None


def expected_count(name, experts):
    if ".experts.w13_" in name:
        return experts * 2
    if ".experts.w2_" in name:
        return experts
    if ".shared_experts.gate_up_proj." in name:
        return 2
    if ".self_attn.qkv_conv1d." in name:
        return 3
    return 1


def stage_owns(name, start, end, total):
    if name.startswith("language_model.model.layers."):
        layer = int(name.split(".")[3])
        if not 0 <= layer < total:
            raise ValueError(f"Invalid K3.2 layer {layer}")
        return start <= layer < end
    if name.startswith("language_model.model.embed_tokens."):
        return start == 0
    if name.startswith(("language_model.lm_head.", "language_model.model.norm.",
                        "language_model.model.output_attn_res_")):
        return end == total
    return True


def load_checkpoint(module, weights, config, *, draft=False):
    from sglang.srt.model_loader.weight_utils import default_weight_loader

    params = dict(module.named_parameters())
    experts = config.num_experts if draft else config.text_config.num_experts
    body = getattr(getattr(module, "language_model", None), "model", None)
    partitioned = body is not None and not draft and (
        body.start_layer != 0 or body.end_layer != config.text_config.num_hidden_layers
    )
    counts = Counter()
    seen = set()
    for source, value in weights:
        name = source
        if draft:
            prefix = f"language_model.model.layers.{config.target_layer_count}."
            if not name.startswith(prefix):
                raise ValueError(f"Unexpected K3.2 draft tensor {name}")
            name = "model." + name[len(prefix):]
        elif name.startswith(("vision_tower.", "mm_projector.")):
            if config.language_only or config.language_model_only:
                continue
        elif config.encoder_only and name.startswith("language_model."):
            continue
        if partitioned and not stage_owns(
            name, body.start_layer, body.end_layer, config.text_config.num_hidden_layers
        ):
            continue
        name, shard, expert = destination(name)
        if name not in params:
            raise ValueError(f"Unknown K3.2 weight {source} -> {name}")
        key = name, shard, expert
        if key in seen:
            raise ValueError(f"Duplicate K3.2 weight {source}")
        seen.add(key)
        param = params[name]
        loader = getattr(param, "weight_loader", default_weight_loader)
        if expert is not None:
            if expert >= experts:
                raise ValueError(f"Invalid K3.2 expert {expert}")
            loader(param, value, name, shard_id=shard, expert_id=expert)
        elif shard is not None:
            if ".qkv_conv1d." in name:
                value = value.squeeze(1)
            loader(param, value, shard)
        else:
            loader(param, value)
        counts[name] += 1
    missing = [
        name for name in params if counts[name] != expected_count(name, experts)
    ]
    if missing:
        raise ValueError(f"Incomplete K3.2 checkpoint ({len(missing)} parameters): {missing[:6]}")
