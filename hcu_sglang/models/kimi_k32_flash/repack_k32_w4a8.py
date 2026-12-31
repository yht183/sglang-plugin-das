#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Repack Kimi-K3.2-Flash slimquant W4A8 checkpoints into humming-das N32 layout.

Checkpoint contract (quantization/one-click-quant/preprocess/fused_RTN/rtn.py):

* ``weight``     : int8 container ``[N, K/2]`` per expert, nibble-packed as
                   ``(even_k << 4) | odd_k``, two's-complement signed INT4.
* ``weight_scale``: fp32 ``[N, 1]``, stored as ``true_scale / 16`` with
                   ``round_scale_bf16 = True`` (rtn.py: ``scale = bf16(absmax/7)``).

humming-das contract (see ``humming/ops/hip_w4a8.py`` / ``test_hip_w4a8.py``):

* canonical checkpoint words before packing: int32 ``[E, N, K/8]`` holding
  **offset-binary** nibbles (``nibble - 8`` is the signed code), low nibble
  first  ->  ``word = sum_j ((signed_kj + 8) & 15) << (4 * j)``.
* ``pack_w4a8_n32`` turns those words into either the macro-panel layout
  ``[E, K/256, N/512, 4, 16, 64, 4]`` (when ``N % 512 == 0 and K % 256 == 0``)
  or the linear N32 layout ``[E, K/64, ceil(N/32), 64, 4]``.
* channel scale passed to the GEMM is the **true** per-channel scale
  (``weight_scale * 16``); the kernel multiplies the INT32 dot product by it.

This module never assumes the Spark/triton ``nibble - 8`` without the x16
scale convention; both the nibble remap and the x16 scale promotion are done
explicitly and verified element-wise against the FP32 dequant reference.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch

try:
    import humming_hipcc_env  # noqa: F401  (must precede humming imports)
except ImportError:  # when imported as a package module
    pass

__all__ = [
    "checkpoint_packed_to_humming_words",
    "humming_words_to_checkpoint_packed",
    "dequant_k32_checkpoint_fp32",
    "dequant_humming_words_fp32",
    "unpack_humming_n32_codes",
    "pack_layer_experts",
    "dequant_checkpoint_fp32",
    "load_layer_experts_from_checkpoint",
    "validate_repacked_layer",
    "save_repacked",
    "load_repacked",
    "RepackedLayer",
]

_HIGH_NIBBLE_IS_EVEN_K = True  # rtn.py: (even_k << 4) | odd_k


# ---------------------------------------------------------------------------
# Nibble / word transforms
# ---------------------------------------------------------------------------
def checkpoint_packed_to_humming_words(packed: torch.Tensor) -> torch.Tensor:
    """``int8``/``uint8`` ``[..., N, K/2]`` -> ``int32`` ``[..., N, K/8]``.

    Checkpoint byte: high nibble = even k (two's-complement), low nibble = odd k.
    Humming word: nibble j (bits 4j..4j+3) = offset-binary code of k = 8w + j.
    """
    if packed.dtype not in (torch.int8, torch.uint8):
        raise ValueError(f"expected int8/uint8 packed checkpoint tensor, got {packed.dtype}")
    shape = packed.shape
    if shape[-1] % 4 != 0:
        raise ValueError("K/2 must be divisible by 4 (K divisible by 8)")
    if sys.byteorder == "little" and packed.numel() and packed.ndim >= 2:
        src = packed.contiguous().view(torch.uint8)
        swapped = (src >> 4) | (src << 4)
        return swapped.bitwise_xor_(0x88).view(torch.int32)
    u = packed.contiguous().view(torch.uint8).to(torch.int32)
    hi = (u >> 4) & 15  # even k, two's complement nibble
    lo = u & 15  # odd k
    # two's complement -> offset binary: (+8 mod 16) == xor 8
    hi = hi ^ 8
    lo = lo ^ 8
    # humming byte = low nibble (even k) | high nibble (odd k)
    byte = hi | (lo << 4)
    words = byte.view(*shape[:-1], shape[-1] // 4, 4)
    shifts = torch.tensor([0, 8, 16, 24], dtype=torch.int32, device=packed.device)
    return (words << shifts).sum(dim=-1).to(torch.int32).contiguous()


def humming_words_to_checkpoint_packed(words: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`checkpoint_packed_to_humming_words` (for validation)."""
    if words.dtype != torch.int32:
        raise ValueError("expected int32 humming words")
    shape = words.shape
    shifts = torch.tensor([0, 8, 16, 24], dtype=torch.int32, device=words.device)
    byte = ((words.unsqueeze(-1) >> shifts) & 0xFF).to(torch.int32)
    hi = (byte & 15) ^ 8  # even k, two's complement nibble
    lo = ((byte >> 4) & 15) ^ 8  # odd k
    packed = (hi << 4) | lo
    packed = packed.view(*shape[:-1], shape[-1] * 4).to(torch.uint8)
    return packed.view(torch.int8)


def _signed_nibbles_from_words(words: torch.Tensor) -> torch.Tensor:
    """``int32 [..., W]`` offset-binary words -> signed INT8 codes ``[..., W*8]``."""
    shifts = torch.arange(8, dtype=torch.int32, device=words.device) * 4
    nib = (words.unsqueeze(-1) >> shifts) & 15
    signed = (nib - 8).to(torch.int8)  # offset binary: u = code + 8
    return signed.flatten(-2)


def _signed_nibbles_from_twos_words(words: torch.Tensor) -> torch.Tensor:
    """``int32 [..., W]`` two's-complement-nibble words -> codes ``[..., W*8]``."""
    shifts = torch.arange(8, dtype=torch.int32, device=words.device) * 4
    nib = (words.unsqueeze(-1) >> shifts) & 15
    signed = torch.where(nib >= 8, nib - 16, nib).to(torch.int8)
    return signed.flatten(-2)


def dequant_k32_checkpoint_fp32(packed: torch.Tensor, weight_scale: torch.Tensor) -> torch.Tensor:
    """Reference FP32 dequant straight from the RTN checkpoint contract.

    ``weight_scale`` is ``[..., N, 1]`` = ``true_scale / 16``; the true scale is
    ``weight_scale * 16`` (exact power-of-two multiply in fp32).
    """
    u = packed.contiguous().view(torch.uint8)
    hi = (u >> 4).to(torch.int16)
    lo = (u & 15).to(torch.int16)
    hi = torch.where(hi >= 8, hi - 16, hi)
    lo = torch.where(lo >= 8, lo - 16, lo)
    codes = torch.stack([hi, lo], dim=-1).flatten(-2).to(torch.float32)
    true_scale = weight_scale.to(torch.float32) * 16.0
    return codes * true_scale


def dequant_humming_words_fp32(words: torch.Tensor, true_scale: torch.Tensor) -> torch.Tensor:
    """FP32 dequant from offset-binary humming words + true scale ``[..., N, 1]``."""
    codes = _signed_nibbles_from_words(words).to(torch.float32)
    return codes * true_scale.to(torch.float32)


def _signed_bytes_to_words(signed_words: torch.Tensor) -> torch.Tensor:
    """Inverse of humming's internal byte n32 interleave (see w4a8_n32.cu pack_n32).

    humming pack_n32 applies, per int32 word of signed (two's-complement) nibbles:
        out_byte_j = (nibble_j << 4) | nibble_{4+j}   for j in 0..3
    where nibble_j is the k = 8w + j code.
    """
    shifts = torch.tensor([0, 8, 16, 24], dtype=torch.int32, device=signed_words.device)
    byte = ((signed_words.unsqueeze(-1) >> shifts) & 0xFF)
    out = torch.zeros_like(signed_words)
    for j in range(4):
        bj = byte[..., j]
        nib_j = (bj >> 4) & 15
        nib_4j = bj & 15
        out |= (nib_j << (4 * j)) | (nib_4j << (16 + 4 * j))
    return out


def unpack_humming_n32_codes(packed: torch.Tensor, logical_n: Optional[int] = None) -> torch.Tensor:
    """Invert humming ``pack_w4a8_n32`` -> signed INT8 codes ``[E, N, K]``.

    Supports both the macro-panel 7-D layout ``[E, K/256, N/512, 4, 16, 64, 4]``
    and the linear 5-D layout ``[E, K/64, tiles, 64, 4]`` (padded columns are
    stripped when ``logical_n`` is given).
    """
    if packed.dtype != torch.int32:
        raise ValueError("expected int32 packed N32 weights")
    if packed.ndim == 7:
        e, kp, npan = packed.shape[0], packed.shape[1], packed.shape[2]
        # inverse of macro `.view(E,kp,4,np,16,64,4).transpose(2,3).contiguous()`
        u = packed.transpose(2, 3).contiguous().view(e, kp * 4, npan * 16, 64, 4)
        chunks, tiles = kp * 4, npan * 16
    elif packed.ndim == 5:
        e, chunks, tiles = packed.shape[0], packed.shape[1], packed.shape[2]
        u = packed.contiguous()
    else:
        raise ValueError(f"unsupported packed N32 rank {packed.ndim}")
    if tuple(u.shape[-2:]) != (64, 4):
        raise ValueError(f"unexpected trailing dims {tuple(u.shape[-2:])}")

    # inverse of `.view(E,tiles,a4,b4,c2,h,d4,e2).permute(0,5,1,6,3,2,4,7)`
    #            .contiguous().view(E,h,tiles,64,4)
    q = u.view(e, chunks, tiles, 4, 4, 4, 2, 2)  # [E, h, tiles, d, b, a, c, e]
    r = q.permute(0, 2, 5, 4, 6, 1, 3, 7).contiguous()  # [E, tiles, a, b, c, h, d, e]
    words_bytes = r.reshape(e, tiles * 32, chunks * 8)
    signed_words = _signed_bytes_to_words(words_bytes)  # two's-complement nibble words
    codes = _signed_nibbles_from_twos_words(signed_words)
    if logical_n is not None:
        codes = codes[:, :logical_n, :]
    return codes


# ---------------------------------------------------------------------------
# Layer packing
# ---------------------------------------------------------------------------
@dataclass
class RepackedLayer:
    """Packed expert weights for one MoE layer on the local expert partition."""

    w13: torch.Tensor          # macro [E,K/256,N/512,4,16,64,4] or linear [E,K/64,tiles,64,4]
    sw13: torch.Tensor         # fp32 [E, 2*inter] true scale
    w2: torch.Tensor           # macro or linear packed N32
    sw2: torch.Tensor          # fp32 [E, hidden] true scale
    meta: Dict[str, object]

    @property
    def layout13(self) -> str:
        return "macro_panel" if self.w13.ndim == 7 else "linear_n32"

    @property
    def layout2(self) -> str:
        return "macro_panel" if self.w2.ndim == 7 else "linear_n32"


@torch.no_grad()
def pack_layer_experts(
    w1: torch.Tensor,
    w3: torch.Tensor,
    w2: torch.Tensor,
    s1: torch.Tensor,
    s3: torch.Tensor,
    s2: torch.Tensor,
    *,
    device: Optional[torch.device] = None,
) -> RepackedLayer:
    """Repack checkpoint ``w1/w3/w2`` (packed int8) + scales for all local experts.

    ``w1/w3``: ``[E, inter, K/2]`` int8 packed (code order ``(even<<4)|odd``),
    ``w2``: ``[E, hidden, inter/2]`` int8 packed,
    ``s1/s3/s2``: ``[E, N, 1]`` fp32 stored scales (true_scale / 16).
    """
    from humming.ops.hip_w4a8 import pack_w4a8_n32

    if device is None:
        device = torch.device("cuda")
    if w1.ndim != 3 or w3.ndim != 3 or w2.ndim != 3:
        raise ValueError("expected rank-3 [E, N, K/2] checkpoint tensors")
    if w1.shape[1] != w3.shape[1] or w1.shape[2] != w3.shape[2]:
        raise ValueError("w1/w3 shapes must match")

    E = w1.shape[0]
    w13_packed = torch.cat([w1, w3], dim=1).to(device)
    s13 = torch.cat([s1, s3], dim=1).to(device=device, dtype=torch.float32)
    w2_packed = w2.to(device)
    s2_dev = s2.to(device=device, dtype=torch.float32)
    # ---- exact nibble contract check BEFORE dropping the checkpoint form ----
    # (done by caller via validate; here convert + promote scale)
    words13 = checkpoint_packed_to_humming_words(w13_packed)  # [E, 2I, K/8] int32
    words2 = checkpoint_packed_to_humming_words(w2_packed)    # [E, H, I/8] int32

    sw13 = s13.reshape(E, -1).contiguous() * 16.0  # true per-channel scale
    sw2 = s2_dev.reshape(E, -1).contiguous() * 16.0

    w13 = pack_w4a8_n32(words13)
    w2_pack = pack_w4a8_n32(words2)

    inter = w1.shape[1]
    hidden = w2.shape[1]
    meta = {
        "E": int(E),
        "inter": int(inter),
        "hidden": int(hidden),
        "k13": int(w1.shape[2] * 2),
        "k2": int(w2.shape[2] * 2),
        "n13": int(2 * inter),
        "n2": int(hidden),
        "layout13": "macro_panel" if w13.ndim == 7 else "linear_n32",
        "layout2": "macro_panel" if w2_pack.ndim == 7 else "linear_n32",
        "packed_shape13": list(w13.shape),
        "packed_shape2": list(w2_pack.shape),
        "scale_multiplier": 16.0,
        "checkpoint_nibble_order": "(even_k << 4) | odd_k (two's complement)",
        "network_order": "w13 = cat([w1(gate), w3(up)], dim=-2); sw13 = cat([s1, s3]) * 16",
    }
    return RepackedLayer(w13=w13, sw13=sw13, w2=w2_pack, sw2=sw2, meta=meta)


# ---------------------------------------------------------------------------
# Checkpoint access
# ---------------------------------------------------------------------------
def load_layer_experts_from_checkpoint(
    ckpt_dir: str,
    layer_idx: int = 0,
    ep_rank: int = 0,
    ep_size: int = 8,
    *,
    num_experts_global: int = 576,
) -> Dict[str, torch.Tensor]:
    """Load ``w1/w3/w2`` + scales for the local experts of ``layer_idx`` on CPU.

    Uses the safetensors index so only the needed tensors are read.
    Returns dict with ``w1,w3,w2`` int8 ``[E, N, K/2]`` and ``s1,s3,s2`` fp32
    ``[E, N, 1]``.
    """
    from safetensors import safe_open

    index_path = os.path.join(ckpt_dir, "model.safetensors.index.json")
    with open(index_path) as f:
        weight_map = json.load(f)["weight_map"]
    local = num_experts_global // ep_size
    experts = list(range(ep_rank * local, (ep_rank + 1) * local))
    prefix = f"language_model.model.layers.{layer_idx}.block_sparse_moe.experts."

    handles: Dict[str, object] = {}
    out: Dict[str, list] = {"w1": [], "w3": [], "w2": [], "s1": [], "s3": [], "s2": []}

    def get(name: str) -> torch.Tensor:
        shard = weight_map[name]
        fh = handles.get(shard)
        if fh is None:
            fh = safe_open(os.path.join(ckpt_dir, shard), framework="pt", device="cpu")
            handles[shard] = fh
        return fh.get_tensor(name)

    for e in experts:
        for w in ("w1", "w3", "w2"):
            key = f"{prefix}{e}.{w}.weight"
            out[w].append(get(key))
            out[f"s{w[1]}"].append(get(f"{prefix}{e}.{w}.weight_scale"))
    for shard_fh in handles.values():
        close = getattr(shard_fh, "__exit__", None)
        if close is not None:
            try:
                shard_fh.__exit__(None, None, None)
            except Exception:
                pass
    return {k: torch.stack(v, dim=0) for k, v in out.items()}


def validate_repacked_layer(
    ckpt: Dict[str, torch.Tensor],
    repacked: RepackedLayer,
    *,
    validate_experts: Tuple[int, ...] = (0, 1),
) -> Dict[str, float]:
    """Exact element-wise validation of the repack against the FP32 dequant ref.

    * Nibble contract: ``checkpoint -> words -> checkpoint`` bitwise round trip.
    * Weight layout: unpack the GPU-packed N32 layout for a few experts and
      compare FP32 dequant to ``rtn.dequant_slimquant`` semantics element-wise.
    """
    w1, w3, w2 = ckpt["w1"], ckpt["w3"], ckpt["w2"]
    s1, s3, s2 = ckpt["s1"], ckpt["s3"], ckpt["s2"]
    w13 = torch.cat([w1, w3], dim=1)
    s13 = torch.cat([s1, s3], dim=1)

    # 1) nibble round-trip (bitwise)
    words13 = checkpoint_packed_to_humming_words(w13)
    back13 = humming_words_to_checkpoint_packed(words13)
    rt_ok = torch.equal(back13, w13)

    # 2) words -> FP32 dequant == checkpoint contract dequant
    ref13_fp32 = dequant_k32_checkpoint_fp32(w13, s13)
    got13_fp32 = dequant_humming_words_fp32(words13, s13.float() * 16.0)
    words_exact = torch.equal(ref13_fp32, got13_fp32)

    # 3) GPU packed N32 layout -> unpack -> FP32 dequant element-wise
    E = w13.shape[0]
    idx = [e for e in validate_experts if e < E] or [0]
    codes13 = unpack_humming_n32_codes(repacked.w13[idx], logical_n=repacked.meta["n13"])
    dev = codes13.device
    true_s13 = (s13[idx].float().reshape(len(idx), -1) * 16.0).unsqueeze(-1).to(dev)
    got_layout = codes13.float() * true_s13
    ref_sub = ref13_fp32[idx].to(dev)
    layout_max_err13 = float((got_layout - ref_sub).abs().max().item())
    layout_exact13 = torch.equal(got_layout, ref_sub)

    codes2 = unpack_humming_n32_codes(repacked.w2[idx], logical_n=repacked.meta["n2"])
    true_s2 = (s2[idx].float().reshape(len(idx), -1) * 16.0).unsqueeze(-1).to(dev)
    ref2_fp32 = dequant_k32_checkpoint_fp32(w2[idx], s2[idx]).to(dev)
    got2 = codes2.float() * true_s2
    layout_max_err2 = float((got2 - ref2_fp32).abs().max().item())
    layout_exact2 = torch.equal(got2, ref2_fp32)

    sw13_dev = repacked.sw13[idx].float().to(dev)
    sw2_dev = repacked.sw2[idx].float().to(dev)
    return {
        "nibble_roundtrip_bitwise_equal": float(rt_ok),
        "dequant_words_exact_equal": float(words_exact),
        "w13_layout_dequant_max_abs_err": layout_max_err13,
        "w13_layout_dequant_bitwise_equal": float(layout_exact13),
        "w2_layout_dequant_max_abs_err": layout_max_err2,
        "w2_layout_dequant_bitwise_equal": float(layout_exact2),
        "w13_scale_max_abs_err_vs_rtn": float(
            (sw13_dev - true_s13.squeeze(-1)).abs().max().item()
        ),
        "w2_scale_max_abs_err_vs_rtn": float(
            (sw2_dev - true_s2.squeeze(-1)).abs().max().item()
        ),
        "num_experts_validated": len(idx),
        "w13_numel": int(w13.numel()),
        "w13_ref_max_abs": float(ref13_fp32.abs().max().item()),
    }


def save_repacked(path: str, repacked: RepackedLayer) -> None:
    torch.save(
        {
            "w13": repacked.w13.cpu(),
            "sw13": repacked.sw13.cpu(),
            "w2": repacked.w2.cpu(),
            "sw2": repacked.sw2.cpu(),
            "meta": repacked.meta,
        },
        path,
    )


def load_repacked(path: str, device: Optional[torch.device] = None) -> RepackedLayer:
    data = torch.load(path, map_location="cpu", weights_only=False)
    dev = device or torch.device("cuda")
    return RepackedLayer(
        w13=data["w13"].to(dev).contiguous(),
        sw13=data["sw13"].to(dev).contiguous(),
        w2=data["w2"].to(dev).contiguous(),
        sw2=data["sw2"].to(dev).contiguous(),
        meta=data["meta"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Repack Kimi-K3.2-Flash W4A8 layer into humming-das N32 layout")
    parser.add_argument("--ckpt", default="/public/home/yangyn/k32-flash-w4a8")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--ep-rank", type=int, default=0)
    parser.add_argument("--ep-size", type=int, default=8)
    parser.add_argument("--out", default="/public/home/yangyn/kimi32/bench/results/humming_w4a8/cache/layer0_ep0_repacked.pt")
    parser.add_argument("--validate-experts", default="0,1")
    args = parser.parse_args()

    t0 = time.time()
    ckpt = load_layer_experts_from_checkpoint(args.ckpt, args.layer, args.ep_rank, args.ep_size)
    t1 = time.time()
    repacked = pack_layer_experts(
        ckpt["w1"], ckpt["w3"], ckpt["w2"], ckpt["s1"], ckpt["s3"], ckpt["s2"],
        device=torch.device("cuda"),
    )
    torch.cuda.synchronize()
    t2 = time.time()
    idx = tuple(int(x) for x in args.validate_experts.split(",") if x.strip())
    stats = validate_repacked_layer(ckpt, repacked, validate_experts=idx)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    save_repacked(args.out, repacked)
    print(f"[repack] loaded {t1 - t0:.1f}s packed {t2 - t1:.1f}s saved {args.out}")
    print("[repack] meta:", json.dumps(repacked.meta, indent=2))
    print("[repack] validation:", json.dumps(stats, indent=2))
    assert stats["nibble_roundtrip_bitwise_equal"] == 1.0
    assert stats["dequant_words_exact_equal"] == 1.0
    assert stats["w13_layout_dequant_bitwise_equal"] == 1.0
    assert stats["w2_layout_dequant_bitwise_equal"] == 1.0
    assert stats["w13_scale_max_abs_err_vs_rtn"] == 0.0
    assert stats["w2_scale_max_abs_err_vs_rtn"] == 0.0
    print("[repack] ALL EXACT CHECKS PASSED")


if __name__ == "__main__":
    main()
