import argparse
import json
from contextlib import ExitStack
from pathlib import Path

from . import AUX_LAYERS, DRAFT_ARCHITECTURE, DRAFT_TYPE, MODEL_TYPE


def draft_config(source, target):
    text = source["text_config"]
    base = target["text_config"]
    eagle = text["eagle_config"]
    if (source.get("model_type") != MODEL_TYPE or target.get("model_type") != MODEL_TYPE
            or text["num_hidden_layers"] != 45 or text["num_nextn_predict_layers"] != 1
            or tuple(eagle["eagle_aux_hidden_state_layer_ids"]) != AUX_LAYERS
            or not eagle["eagle3_attn_res_recombine_last"]
            or not eagle["index_share_for_mtp_iteration"]):
        raise ValueError("Unsupported K3.2 Eagle3 source")
    fields = (
        "model_type", "hidden_size", "num_attention_heads", "num_hidden_layers", "vocab_size",
        "num_experts", "num_experts_per_token", "num_shared_experts", "moe_intermediate_size",
        "routed_expert_hidden_size", "routed_scaling_factor", "moba_config", "linear_attn_config",
        "rms_norm_eps", "attn_res_block_size", "bos_token_id", "eos_token_id", "pad_token_id",
    )
    for key in fields:
        if text[key] != base[key]:
            raise ValueError(f"K3.2 draft and target differ on {key}")
    groups = source["quantization_config"]["config_groups"]
    for name, fmt in (("experts", "mxfp4-pack-quantized"), ("linear", "mxfp8")):
        if groups[name]["format"] != fmt or groups[name]["weights"]["group_size"] != 32:
            raise ValueError(f"Unexpected Eagle3 quantization for {name}")
    result = {k: v for k, v in text.items() if k not in (
        "linear_attn_config", "attn_res_block_size", "num_nextn_predict_layers",
        "quantization_config", "compression_config", "auto_map",
    )}
    result.update(
        model_type=DRAFT_TYPE, architectures=[DRAFT_ARCHITECTURE],
        target_layer_count=45, num_hidden_layers=1, target_hidden_size=text["hidden_size"],
        draft_vocab_size=text["vocab_size"], num_aux_hidden_states=len(AUX_LAYERS),
        num_key_value_heads=1, head_dim=256, v_head_dim=256, dtype="bfloat16",
        max_position_embeddings=min(base["max_position_embeddings"], text["max_position_embeddings"]),
        n_routed_experts=text["num_experts"], hidden_act="silu", moe_renormalize=True,
        num_expert_group=1, topk_group=1, topk_method="noaux_tc",
        moe_router_activation_func="sigmoid", latent_moe_use_norm=True,
        activation_situ_beta=None, activation_situ_linear_beta=None, tie_word_embeddings=False,
    )
    return result


def plan_weights(weight_map, layer):
    prefix = f"language_model.model.layers.{layer}."
    names = {name for name in weight_map if name.startswith(prefix)}
    if len(names) != 3488:
        raise ValueError(f"Expected 3488 K3.2 draft tensors, found {len(names)}")
    result = {}
    consumed = set()
    for name in sorted(names):
        if name.endswith(".weight_scale"):
            continue
        packed = name.endswith(".weight_packed")
        dest = name.removesuffix("_packed") if packed else name
        scale = dest + "_scale"
        if packed and scale not in names:
            raise ValueError(f"Missing scale for {name}")
        if dest in result:
            raise ValueError(f"Duplicate output {dest}")
        if scale in names:
            consumed.add(scale)
        consumed.add(name)
        result[dest] = (name, scale if scale in names else None)
    if names != consumed:
        raise ValueError("Found unpaired MX scales")
    packed = sum(name.endswith(".weight_packed") for name, _ in result.values())
    scaled = sum(scale is not None for _, scale in result.values())
    if packed != 576 * 3 or scaled != packed + 8 or len(result) != 1752:
        raise ValueError("Unexpected K3.2 draft MXFP4/MXFP8 tensor counts")
    return result


def check_weight_bytes(fp, offset, size, name):
    if size <= 0 or offset < 0:
        raise ValueError(f"Invalid offsets for {name}")
    fp.seek(offset)
    remaining = size
    step = 8 * 1024**2
    while remaining:
        length = min(remaining, step)
        data = fp.read(length)
        if len(data) != length:
            raise ValueError(f"Truncated K3.2 draft tensor {name}")
        if (length == step or size <= step) and data.count(0) == length:
            raise ValueError(f"All-zero K3.2 draft data in {name} at byte {fp.tell() - length}")
        remaining -= length


def validate_draft_data(folder):
    index = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    required = (
        "enorm.weight", "hnorm.weight", "input_layernorm.weight",
        "post_attention_layernorm.weight", "self_attn.output_norm.weight",
        "shared_head.norm.weight", "self_attn.output_gate_proj.0.weight",
        "self_attn.output_gate_proj.1.weight", "embed_tokens.weight", "shared_head.head.weight",
    )
    with ExitStack() as stack:
        readers = {}
        for suffix in required:
            key = f"language_model.model.layers.45.{suffix}"
            path = (folder / index[key]).resolve()
            if not path.is_relative_to(folder.resolve()):
                raise ValueError(f"Shard outside draft directory: {path}")
            if path not in readers:
                fp = stack.enter_context(path.open("rb"))
                length = int.from_bytes(fp.read(8), "little")
                if not 0 < length <= 100_000_000:
                    raise ValueError(f"Invalid safetensors header in {path.name}")
                readers[path] = (fp, 8 + length, json.loads(fp.read(length)))
            fp, base, header = readers[path]
            begin, end = header[key]["data_offsets"]
            if end > path.stat().st_size - base:
                raise ValueError(f"Truncated K3.2 draft shard {path.name}")
            check_weight_bytes(fp, base + begin, end - begin, key)


def dequant(weight, scale, packed):
    import torch

    if scale.dtype != torch.uint8 or (scale == 255).any():
        raise ValueError("Invalid UE8M0 group scale")
    if packed:
        if weight.dtype != torch.uint8:
            raise ValueError("Expected packed MXFP4 bytes")
        codes = torch.stack((weight & 15, weight >> 4), dim=-1).flatten(-2)
        lut = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6])
        values = lut[codes.long()]
    else:
        if weight.dtype != torch.float8_e4m3fn:
            raise ValueError("Expected MXFP8 E4M3")
        values = weight.float()
    grouped = values.unflatten(-1, (-1, 32))
    if grouped.shape[:-1] != scale.shape:
        raise ValueError("Unexpected MX group layout")
    factors = (scale.to(torch.int32) << 23).view(torch.float32)
    result = grouped * factors.unsqueeze(-1)
    maximum = torch.finfo(torch.bfloat16).max
    result = result.flatten(-2).clamp(-maximum, maximum).bfloat16()
    if not torch.isfinite(result).all():
        raise ValueError("Non-finite BF16 draft weight")
    return result


def prepare(source, target, output):
    from safetensors import safe_open
    from safetensors.torch import save_file

    config = draft_config(
        json.loads((source / "config.json").read_text()),
        json.loads((target / "config.json").read_text()),
    )
    index = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    plan = plan_weights(index, config["target_layer_count"])
    validate_draft_data(source)
    output.mkdir(parents=True, exist_ok=False)
    mapping, tensors = {}, {}
    total = size = 0
    part = 0

    def flush():
        nonlocal part, size
        if not tensors:
            return
        part += 1
        filename = f"draft-{part:05d}.safetensors"
        save_file(tensors, output / filename, metadata={"format": "pt"})
        mapping.update(dict.fromkeys(tensors, filename))
        tensors.clear()
        size = 0

    with ExitStack() as stack:
        readers = {}

        def read(name):
            path = (source / index[name]).resolve()
            if not path.is_relative_to(source.resolve()):
                raise ValueError(f"Shard outside source directory: {path}")
            if path not in readers:
                readers[path] = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
            return readers[path].get_tensor(name)

        for dest, (name, scale) in plan.items():
            weight = read(name)
            if scale:
                weight = dequant(weight, read(scale), name.endswith("_packed"))
            nbytes = weight.numel() * weight.element_size()
            if size + nbytes > 512 * 1024**2:
                flush()
            tensors[dest] = weight.contiguous()
            size += nbytes
            total += nbytes
        flush()
    manifest = {"metadata": {"total_size": total}, "weight_map": mapping}
    (output / "model.safetensors.index.json").write_text(json.dumps(manifest, indent=2))
    validate_draft_data(output)
    (output / "config.json").write_text(json.dumps(config, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.check_only is not None:
        validate_draft_data(args.check_only)
    elif args.source and args.target and args.output:
        prepare(args.source, args.target, args.output)
    else:
        parser.error("pass --check-only DIR or --source DIR --target DIR --output DIR")
