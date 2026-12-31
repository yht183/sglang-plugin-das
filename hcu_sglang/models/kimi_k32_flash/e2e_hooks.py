#!/usr/bin/env python3
"""Conflict-free Unified E2E v2 Runtime Hooks for Kimi-K3.2-Flash (W22).

Coordinates all delivered optimizations without modifying W14b/W15/W16/W17/W20
or upstream worktrees:
  - SHARED_KV=1 disagg compatibility patch (SharedKVTokenToKVPool).
  - MQA_W15=1 / SGLANG_HCU_MQA_SHARED_KV_HIP=1 slot (auto-selects W15 `.so`
    when ready or MQA_W15_SO is set; falls back cleanly to W13 `v10_prod`).
  - K32_HOST_GAP_OPT=1 (`03-deep-host-gap.patch` patterns ported to SGLang 1.0.1:
    cached Gloo empty-broadcast fast path + zero-alloc `ScheduleBatch.filter_batch`).
  - K32_DENSE_HIP=dropin|fused (W16 `kimi_dense_fast.py`).
  - K32_W20_FUSIONS=1 (W20 `w20_non_gemm_fast.py`: AttnRes, Router MMAC+Radix TopK-16,
    KDA/FullAttn RMSNormGated+INT8 quant, RMSNorm+INT8 quant).
  - Coordinated forward patches resolving EVERY W16 <-> W20 <-> Profiler collision:
      1. KimiK32FlashMoE.forward: combines W16 `dual(shared_gate_up, routed_down)` +
         W20 `router_mmac_topk16_fast` + W17 MegaMoE + W20 `rms_norm_quant_i8`->W16
         `routed_expert_up_proj` + W16 `shared_mlp_fused` (zero double-patching!).
      2. KimiK32FlashDeltaAttention.forward: combines W16 `dual(c, v)` + W20
         `rms_norm_quant_i8(latent, want_bf16=True)` + W16 4-way `fused_kda_latent_proj` +
         W16 `f_b_proj` + W20 `kda_norm_gated_quant_i8` -> W16/drop-in `o_proj`.
      3. KimiK32FlashAttention.forward: combines W16 `dual(query, key)` + W20
         `fullattn_norm_gated_quant_i8` -> W16/drop-in `dense`.
      4. Fixes W20 `attn_res_fast` `m==0` & fallback 2-tuple unpack bug (would crash
         idle DP ranks during tail drain when `addend is not None`!).
      5. Never re-invokes `orig()` after stateful `self.attn()` or `self.experts()`
         has already executed (prevents double KV-write / double SSM-update / double IPC!).
      6. K32_PROFILE_MODULES=1 wraps already-installed methods cleanly (never clobbers
         W16 or W20 forward bodies!).

All toggles default to OFF unless enabled via environment variables.
"""
from __future__ import annotations

import logging
import os
import pickle
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger("k32_e2e_v2_hooks")

W16_DIR = ""
W20_DIR = ""
W13_MQA_DIR = os.environ.get("HCU_MQA_SHARED_KV_DIR", "").strip()
W15_MQA_DIR = ""
try:
    from lightop.kimi_k32.mqa_shared_kv import get_w15_so_path as _get_w15_so_path
    W15_DEFAULT_SO = _get_w15_so_path()
except Exception:
    W15_DEFAULT_SO = ""

_STATE: Dict[str, Any] = {
    "pre_installed": False,
    "post_installed": False,
    "active_hooks": [],
    "orig": {},
}
_MQA_MOD = None
_W15_LIB = None
_MQA_LABEL = "unset"
_MQA_LOGGED_DECODE = False
_MQA_LOGGED_VERIFY = False
_MQA_LOGGED_DRAFT_EXTEND = False
_HOST_GAP_TLS = threading.local()
_V3_PREQUANT = threading.local()
_V3_OPS = None
_V3_LOGGED_PS64 = False


def _get_v3_ops():
    global _V3_OPS
    if _V3_OPS is not None:
        return _V3_OPS
    _ensure_sys_path(str(Path(__file__).resolve().parent))
    from humming.kimi_dense import v3_dense_ops as mod
    mod._load()
    _V3_OPS = mod
    return mod

_V3_KDA_FB_LIB = None


def _get_v3_kda_fb_lib():
    global _V3_KDA_FB_LIB
    if _V3_KDA_FB_LIB is None:
        from lightop.kimi_k32.kda_core_fb import load_kda_core_fb_lib
        _V3_KDA_FB_LIB = load_kda_core_fb_lib()
    return _V3_KDA_FB_LIB


_V3_EPLB_REC = {"init": False, "counts": None, "ones": None, "dir": "", "rank": 0}


def _v3_eplb_record(layer_id: int, topk_ids, ep_rank: int = 0) -> None:
    rec_dir = os.environ.get("K32_EPLB_RECORD_DIR", "").strip()
    if not rec_dir or not (0 <= layer_id < 45):
        return
    import torch
    if not _V3_EPLB_REC["init"]:
        import atexit, signal
        _V3_EPLB_REC["init"] = True
        _V3_EPLB_REC["dir"] = rec_dir
        _V3_EPLB_REC["rank"] = int(ep_rank)
        _V3_EPLB_REC["counts"] = torch.zeros((45, 576), dtype=torch.int64, device=topk_ids.device)
        _V3_EPLB_REC["ones"] = torch.ones((4096,), dtype=torch.int64, device=topk_ids.device)
        os.makedirs(rec_dir, exist_ok=True)

        def _dump_counts(*_args):
            try:
                c = _V3_EPLB_REC["counts"]
                if c is not None:
                    out_p = os.path.join(_V3_EPLB_REC["dir"], f"eplb_counts_r{_V3_EPLB_REC['rank']}.pt")
                    torch.save(c.detach().cpu(), out_p)
                    print(f"[k32_e2e_v3] Saved EPLB counts rank={_V3_EPLB_REC['rank']} total={int(c.sum().item())} -> {out_p}", flush=True)
            except Exception as exc:
                print(f"[k32_e2e_v3] WARN EPLB dump failed: {exc}", flush=True)

        atexit.register(_dump_counts)
        try:
            signal.signal(signal.SIGUSR1, _dump_counts)
        except Exception:
            pass
    flat = topk_ids.reshape(-1).to(torch.int64)
    n = flat.numel()
    if 0 < n <= 4096:
        _V3_EPLB_REC["counts"][layer_id].scatter_add_(0, flat, _V3_EPLB_REC["ones"][:n])




def _env_true(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def _dense_mode() -> str:
    mode = os.environ.get("K32_DENSE_HIP", "off").strip().lower()
    return mode if mode in ("dropin", "fused") else "off"


def _w20_enabled() -> bool:
    return _env_true("K32_W20_FUSIONS", "0")


def _mqa_enabled() -> bool:
    return _env_true("MQA_W15", "0") or _env_true("SGLANG_HCU_MQA_SHARED_KV_HIP", "0")


def _ensure_sys_path(path: str) -> None:
    if path and path not in sys.path:
        sys.path.insert(0, path)


def _record_active(tag: str) -> None:
    if tag not in _STATE["active_hooks"]:
        _STATE["active_hooks"].append(tag)


# ---------------------------------------------------------------------------
# 1. SHARED_KV=1 disagg compatibility patch (from W14b)
# ---------------------------------------------------------------------------
def _install_shared_kv_disagg_fix() -> None:
    if not _env_true("SGLANG_HCU_SHARED_KV", "0"):
        return
    try:
        from hcu_sglang.mem_cache.shared_kv_pool import SharedKVTokenToKVPool

        if not getattr(SharedKVTokenToKVPool, "_v2_disagg_patched", False):
            def _fixed_pd_registerable_tensors(self):
                return self.k_buffer + self.v_buffer

            SharedKVTokenToKVPool._pd_registerable_tensors = _fixed_pd_registerable_tensors
            SharedKVTokenToKVPool._v2_disagg_patched = True
            _record_active("shared_kv_disagg_fix")
            print(
                "[k32_e2e_v2] Patched SharedKVTokenToKVPool._pd_registerable_tensors",
                flush=True,
            )
    except Exception as exc:
        print(f"[k32_e2e_v2] WARN shared_kv disagg fix failed: {exc}", flush=True)


# ---------------------------------------------------------------------------
# 2. MQA_W15=1 (W15 libmqa_w15.so `launch_w15_exp`, with W13 v10_prod fallback)
# ---------------------------------------------------------------------------
def resolve_mqa_backend() -> Tuple[str, Optional[str], str]:
    """Return (backend_kind, so_path_or_dir, human_label).

    - When `MQA_W15=1` and `lightop.kimi_k32.mqa_shared_kv.get_w15_so_path()`
      (or explicit `MQA_W15_SO`) exists, returns `("w15", so_path, "W15(libmqa_w15.so)")`.
      Uses `launch_w15_exp(variant=0)` for q_len=1 decode (with W13 v10_prod for q_len=4 verify).
    - Otherwise falls back cleanly to `("v10_prod", dir_or_so, "W13_v10_prod")`.
    """
    explicit_so = (
        os.environ.get("MQA_W15_SO", "").strip()
        or os.environ.get("HCU_MQA_SHARED_KV_SO", "").strip()
    )
    if _env_true("MQA_W15", "0"):
        cand_so = explicit_so or W15_DEFAULT_SO
        if os.path.isfile(cand_so):
            return "w15", cand_so, f"W15({os.path.basename(cand_so)})"
        return "v10_prod", W13_MQA_DIR, "W13_v10_prod_fallback(W15_so_missing)"

    explicit_dir = (
        os.environ.get("MQA_W15_DIR", "").strip()
        or os.environ.get("HCU_MQA_SHARED_KV_DIR", "").strip()
    )
    return "v10_prod", (explicit_so or explicit_dir or W13_MQA_DIR), "W13_v10_prod"


def w15_default_num_splits(B: int, page_size: int = 1) -> int:
    """W15 recommended num_splits (ns <= 512, keep B*ns <= 640 for 8 CTAs/CU x 80 CU)."""
    ov = os.environ.get("SGLANG_HCU_MQA_NUM_SPLITS", "").strip()
    if ov:
        return max(1, min(512, int(ov)))
    if page_size == 64:
        table = {1: 320, 2: 160, 3: 106, 4: 80, 5: 80, 6: 80, 7: 80, 8: 80}
    else:
        table = {1: 320, 2: 160, 4: 80, 6: 106, 8: 80}
    if B in table:
        return table[B]
    return max(1, min(512, 640 // max(1, B)))


def _load_w15_lib(so_path: str):
    global _W15_LIB, _MQA_LABEL
    if _W15_LIB is not None:
        return _W15_LIB
    import ctypes

    lib = ctypes.CDLL(so_path)
    u64 = ctypes.c_uint64
    i32 = ctypes.c_int
    f32 = ctypes.c_float
    lib.launch_w15_exp.argtypes = [
        i32, i32, i32,                   # variant, page_size, idx64
        u64, u64, u64,                   # q, kv_buf, out
        u64, u64,                        # ws_o, ws_lse
        u64, u64, u64,                   # kv_indptr, kv_indices, kv_lens
        i32, i32, f32, u64,              # B, num_splits, sm_scale, stream
    ]
    lib.launch_w15_exp.restype = i32
    _W15_LIB = lib
    _MQA_LABEL = f"W15({os.path.basename(so_path)})"
    return lib


def _get_mqa_mod():
    global _MQA_MOD, _MQA_LABEL
    if _MQA_MOD is not None:
        return _MQA_MOD
    mqa_dir = os.environ.get("HCU_MQA_SHARED_KV_DIR", W13_MQA_DIR).strip()
    if mqa_dir:
        _ensure_sys_path(mqa_dir)
        import mqa_shared_kv as mod
    else:
        from lightop.kimi_k32 import mqa_shared_kv as mod

    so_override = os.environ.get("HCU_MQA_SHARED_KV_SO", "").strip()
    mod._load_lib(so_override or None)
    _MQA_MOD = mod
    if _MQA_LABEL == "unset":
        _MQA_LABEL = "W13_v10_prod"
    return mod


def _resolve_num_splits(mod, B: int, q_len: int) -> int:
    ov = os.environ.get("SGLANG_HCU_MQA_NUM_SPLITS", "").strip()
    if ov:
        return int(ov)
    return mod.default_num_splits(B, q_len)


def _alloc_static_ws(kind: str, mod_or_none, device, max_bs: int = 64):
    import torch

    bs_candidates = sorted({1, 2, 4, 6, 8, 16, 32, max(1, max_bs)})
    max_bytes = 0
    if kind == "w15":
        for b in bs_candidates:
            ns = w15_default_num_splits(b, page_size=1)
            nbytes = b * ns * 32 * 520 + 4096
            if nbytes > max_bytes:
                max_bytes = nbytes
    if mod_or_none is not None:
        lib = mod_or_none._load_lib()
        for b in bs_candidates:
            for ql in (1, 4):
                ns = _resolve_num_splits(mod_or_none, b, ql)
                nbytes = int(lib.mqa_shared_kv_ws_bytes(b, ql, ns))
                if nbytes > max_bytes:
                    max_bytes = nbytes
    return torch.empty(max_bytes, dtype=torch.uint8, device=device)


def _mqa_verify_fwd(
    q, k, v, o, k_buffer, v_buffer,
    qo_indptr, kv_indptr, kv_indices,
    custom_mask, causal, mask_indptr, max_extend_len,
    k_descale, v_descale, sm_scale,
    logit_cap=0.0, sliding_window_size=-1, sinks=None,
    window_kv_offsets=None, xai_temperature_len=None,
    max_bs=None, workspace=None, _mode_tag="VERIFY", **kwargs,
) -> bool:
    global _MQA_LOGGED_VERIFY, _MQA_LOGGED_DRAFT_EXTEND
    import torch

    if (
        not causal
        or kwargs.get("score_mod") is not None
        or kwargs.get("aux_tensors") is not None
        or kwargs.get("lse_extend") is not None
        or q.dtype != torch.bfloat16
        or k_buffer.dtype != torch.bfloat16
        or k.data_ptr() != v.data_ptr()
        or q.ndim != 3
        or q.shape[1] != 32
        or q.shape[2] != 256
        or k_buffer.shape[-2] != 1
        or k_buffer.shape[-1] != 256
        or (k_descale is not None and k_descale != 1.0)
        or (v_descale is not None and v_descale != 1.0)
        or (logit_cap is not None and logit_cap > 0)
        or (sliding_window_size is not None and sliding_window_size > 0)
        or sinks is not None
        or window_kv_offsets is not None
        or (xai_temperature_len is not None and xai_temperature_len > 0)
        or kv_indices is None
    ):
        return False
    B = kv_indptr.numel() - 1
    if B <= 0 or q.shape[0] != B * 4 or max_extend_len != 4:
        return False
    mod = _get_mqa_mod()
    ns = _resolve_num_splits(mod, B, 4)
    if qo_indptr is not None:
        qo_indptr = qo_indptr.to(dtype=torch.int32).contiguous()
    mod.mqa_shared_kv_forward(
        q=q,
        kv_buffer=k_buffer,
        kv_indptr=kv_indptr,
        kv_indices=kv_indices,
        out=o,
        k_draft=k.view(-1, 1, 256),
        qo_indptr=qo_indptr,
        page_size=1,
        num_splits=ns,
        use_draft_ext=True,
        sm_scale=float(sm_scale),
        workspace=workspace,
    )
    if _mode_tag == "DRAFT_EXTEND":
        if not _MQA_LOGGED_DRAFT_EXTEND:
            _MQA_LOGGED_DRAFT_EXTEND = True
            print(f"[k32_e2e_v2] MQA {_MQA_LABEL} DRAFT_EXTEND active: B={B}, q_len=4, ns={ns}, shared_buf={k_buffer.data_ptr() == v_buffer.data_ptr()}", flush=True)
    elif not _MQA_LOGGED_VERIFY:
        _MQA_LOGGED_VERIFY = True
        print(f"[k32_e2e_v2] MQA {_MQA_LABEL} VERIFY active: B={B}, q_len=4, ns={ns}, has_custom_mask={custom_mask is not None}", flush=True)
    return True


def _install_mqa_hooks() -> None:
    if not _mqa_enabled():
        return
    import torch
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    target = "sglang.srt.layers.attention.triton_backend.TritonAttnBackend"

    def after_triton_init(result, backend, *args, **kwargs):
        kind, path_or_so, label = resolve_mqa_backend()
        w15_lib = None
        v10_mod = None
        if kind == "w15" and path_or_so:
            w15_lib = _load_w15_lib(path_or_so)
        # Keep v10_prod available for q_len=4 verify (and as fallback when kind != "w15").
        try:
            from lightop.kimi_k32.mqa_shared_kv import (
                get_mqa_shared_kv_so_path as _get_v10_so_path,
            )
            _lightop_v10_so = _get_v10_so_path()
        except Exception:
            _lightop_v10_so = ""
        if (
            (
                W13_MQA_DIR
                and os.path.isfile(os.path.join(W13_MQA_DIR, "build", "libmqa_shared_kv.so"))
            )
            or os.path.isfile(_lightop_v10_so)
            or kind != "w15"
        ):
            try:
                v10_mod = _get_mqa_mod()
            except Exception:
                v10_mod = None

        max_bs = getattr(backend, "max_bs", None)
        if max_bs is None:
            pool = getattr(backend, "req_to_token_pool", None)
            max_bs = min(max(getattr(pool, "size", 64), 64), 256)
        backend._mqa_kind = kind
        backend._mqa_w15_lib = w15_lib
        backend._mqa_v10_mod = v10_mod
        backend._mqa_label = label
        backend._mqa_shared_kv_ws = _alloc_static_ws(kind, v10_mod, backend.device, max_bs=max_bs)
        backend._mqa_shared_kv_enabled = True
        backend._mqa_shared_kv_decode_enabled = _env_true("SGLANG_HCU_MQA_SHARED_KV_DECODE", "1")
        backend._v3_native_ps64 = _env_true("MQA_NATIVE_PS64", "0") and getattr(backend, "page_size", 1) == 64 and (w15_lib is not None)
        backend._v3_ps64_ready = False
        if backend._v3_native_ps64:
            max_kv_len = getattr(backend, "max_kv_len", 133120)
            max_pages = max_bs * ((max_kv_len + 63) // 64) + 64
            backend._v3_kv_page_indptr = torch.zeros((max_bs + 1,), dtype=torch.int32, device=backend.device)
            backend._v3_kv_page_indices = torch.zeros((max_pages,), dtype=torch.int32, device=backend.device)
            backend._v3_kv_lens = torch.zeros((max_bs,), dtype=torch.int32, device=backend.device)
            _get_v3_ops()
            print(f"[k32_e2e_v3] Native ps=64 MQA metadata buffers ready (max_bs={max_bs}, max_pages={max_pages})", flush=True)
        ws = backend._mqa_shared_kv_ws

        if v10_mod is not None and getattr(backend, "topk", 0) == 1:
            def _bound_verify(*v_args, **v_kwargs):
                v_kwargs["workspace"] = ws
                return _mqa_verify_fwd(*v_args, **v_kwargs)

            backend.use_verify_shared_kv = True
            backend.verify_shared_kv_fwd = torch.compiler.disable(_bound_verify)
        print(
            f"[k32_e2e_v2] TritonAttnBackend hooked for MQA {label} "
            f"(ws={ws.numel() / 1e6:.1f} MB, decode={backend._mqa_shared_kv_decode_enabled}, "
            f"verify_v10={v10_mod is not None})",
            flush=True,
        )
        return result

    def around_forward_decode(
        original, backend, q, k, v, layer, forward_batch,
        save_kv_cache=True, sinks=None, score_mod=None, aux_tensors=None,
        rel_bias=None, return_lse=False, rel_bias_scale_after_add=False,
        pack_gqa=None, gate_sink=None,
    ):
        global _MQA_LOGGED_DECODE
        if not getattr(backend, "_mqa_shared_kv_decode_enabled", False):
            return original(
                backend, q, k, v, layer, forward_batch,
                save_kv_cache=save_kv_cache, sinks=sinks, score_mod=score_mod,
                aux_tensors=aux_tensors, rel_bias=rel_bias, return_lse=return_lse,
                rel_bias_scale_after_add=rel_bias_scale_after_add,
                pack_gqa=pack_gqa, gate_sink=gate_sink,
            )

        if (
            backend.use_mla
            or backend.dcp_size > 1
            or sinks is not None
            or score_mod is not None
            or rel_bias is not None
            or return_lse
            or gate_sink is not None
            or (layer.sliding_window_size is not None and layer.sliding_window_size > -1)
            or (layer.logit_cap is not None and layer.logit_cap > 0)
            or (layer.xai_temperature_len is not None and layer.xai_temperature_len > 0)
            or layer.k_scale is not None
            or layer.v_scale is not None
            or layer.tp_q_head_num != 32
            or layer.tp_k_head_num != 1
            or layer.qk_head_dim != 256
            or layer.v_head_dim != 256
            or q.dtype != torch.bfloat16
        ):
            return original(
                backend, q, k, v, layer, forward_batch,
                save_kv_cache=save_kv_cache, sinks=sinks, score_mod=score_mod,
                aux_tensors=aux_tensors, rel_bias=rel_bias, return_lse=return_lse,
                rel_bias_scale_after_add=rel_bias_scale_after_add,
                pack_gqa=pack_gqa, gate_sink=gate_sink,
            )

        kv_layer = backend.kv_layers.read(layer.layer_id)
        k_buffer = kv_layer.key()
        v_buffer = kv_layer.value()
        kv_indptr = backend.forward_metadata.kv_indptr
        kv_indices = backend.forward_metadata.kv_indices
        B = kv_indptr.numel() - 1
        q_2d = q.reshape(-1, 32 * 256)

        if (
            k_buffer.dtype != torch.bfloat16
            or (k_buffer.data_ptr() != v_buffer.data_ptr() and k.data_ptr() != v.data_ptr())
            or k_buffer.shape[-2] != 1
            or k_buffer.shape[-1] != 256
            or B <= 0
            or q_2d.shape[0] != B
            or kv_indices is None
        ):
            return original(
                backend, q, k, v, layer, forward_batch,
                save_kv_cache=save_kv_cache, sinks=sinks, score_mod=score_mod,
                aux_tensors=aux_tensors, rel_bias=rel_bias, return_lse=return_lse,
                rel_bias_scale_after_add=rel_bias_scale_after_add,
                pack_gqa=pack_gqa, gate_sink=gate_sink,
            )

        o = torch.empty_like(q_2d)
        if save_kv_cache:
            from sglang.srt.layers.attention.triton_backend import KVWriteLoc

            backend._set_kv_buffer(
                forward_batch,
                layer,
                KVWriteLoc.for_batch(
                    forward_batch,
                    window_locs=backend._window_write_locs(),
                ),
                k,
                v,
                layer.k_scale,
                layer.v_scale,
            )

        w15_lib = getattr(backend, "_mqa_w15_lib", None)
        slot_stride_bytes = (
            k_buffer.stride(1) * k_buffer.element_size()
            if k_buffer.dim() == 4
            else k_buffer.stride(0) * k_buffer.element_size()
        )
        if w15_lib is not None and slot_stride_bytes == 512 and q_2d.is_contiguous():
            use_ps64 = bool(getattr(backend, "_v3_ps64_ready", False))
            ps_arg = 64 if use_ps64 else 1
            ns = w15_default_num_splits(B, page_size=ps_arg)
            ws_o_ptr = backend._mqa_shared_kv_ws.data_ptr()
            ws_lse_ptr = ws_o_ptr + B * ns * 32 * 256 * 2
            stream_ptr = torch.cuda.current_stream(q.device).cuda_stream
            if use_ps64:
                rc = w15_lib.launch_w15_exp(
                    0,
                    64,
                    0,  # int32 compact page indices
                    q_2d.data_ptr(),
                    k_buffer.data_ptr(),
                    o.data_ptr(),
                    ws_o_ptr,
                    ws_lse_ptr,
                    backend._v3_kv_page_indptr.data_ptr(),
                    backend._v3_kv_page_indices.data_ptr(),
                    backend._v3_kv_lens.data_ptr(),
                    B,
                    ns,
                    float(layer.scaling),
                    stream_ptr,
                )
            else:
                idx64 = 1 if kv_indices.element_size() == 8 else 0
                rc = w15_lib.launch_w15_exp(
                    0,
                    1,
                    idx64,
                    q_2d.data_ptr(),
                    k_buffer.data_ptr(),
                    o.data_ptr(),
                    ws_o_ptr,
                    ws_lse_ptr,
                    kv_indptr.data_ptr(),
                    kv_indices.data_ptr(),
                    0,
                    B,
                    ns,
                    float(layer.scaling),
                    stream_ptr,
                )
            if rc != 0:
                raise RuntimeError(f"W15 launch_w15_exp failed with hipError={rc} (ps={ps_arg})")
            if not _MQA_LOGGED_DECODE or (use_ps64 and not _V3_LOGGED_PS64):
                _MQA_LOGGED_DECODE = True
                if use_ps64:
                    globals()["_V3_LOGGED_PS64"] = True
                print(
                    f"[k32_e2e_v3] MQA {backend._mqa_label} DECODE active: B={B}, q_len=1, "
                    f"ps={ps_arg}, ns={ns}, k_buf={tuple(k_buffer.shape)}",
                    flush=True,
                )
            return o

        mod = getattr(backend, "_mqa_v10_mod", None) or _get_mqa_mod()
        ns = _resolve_num_splits(mod, B, 1)
        # SGLang kv_indptr/kv_indices are token-level slot indices even when page_size > 1.
        mod.mqa_shared_kv_forward(
            q=q_2d.view(B, 32, 256),
            kv_buffer=k_buffer,
            kv_indptr=kv_indptr,
            kv_indices=kv_indices,
            out=o.view(B, 32, 256),
            page_size=1,
            num_splits=ns,
            use_draft_ext=False,
            sm_scale=float(layer.scaling),
            workspace=backend._mqa_shared_kv_ws,
        )
        if not _MQA_LOGGED_DECODE:
            _MQA_LOGGED_DECODE = True
            print(
                f"[k32_e2e_v2] MQA v10_prod DECODE active: B={B}, q_len=1, ns={ns}, "
                f"k_buf={tuple(k_buffer.shape)}, idx_dtype={kv_indices.dtype}",
                flush=True,
            )
        return o

    def around_update_decode_kv_buffers(original, backend, plan, bs, seq_lens, req_pool_indices):
        if (
            getattr(backend, "_v3_native_ps64", False)
            and backend.dcp_size == 1
            and not backend.window_lengths
            and not backend.runner_ids.reads_are_translated
            and bs > 0
            and bs <= backend._v3_kv_lens.numel()
        ):
            src_tbl = backend.runner_ids.read_source(plan, req_pool_indices=req_pool_indices, bs=bs)
            if src_tbl.v2p is None:
                _get_v3_ops().build_kv_page_indices(
                    src_tbl.ids,
                    src_tbl.row_ids[:bs],
                    seq_lens[:bs],
                    backend._v3_kv_page_indptr,
                    backend._v3_kv_page_indices,
                    backend._v3_kv_lens,
                    bs,
                    entry_page_size=src_tbl.entry_page_size,
                )
                backend._v3_ps64_ready = True
                return backend.kv_indptr[: bs + 1], seq_lens[:bs]
        backend._v3_ps64_ready = False
        return original(backend, plan, bs, seq_lens, req_pool_indices)

    def before_init_forward_metadata(backend, forward_batch, *args, **kwargs):
        backend._v3_ps64_ready = False

    def before_forward_extend(backend, q, k, v, layer, forward_batch, *args, **kwargs):
        backend._mqa_cur_forward_mode = forward_batch.forward_mode

    def around_forward_extend_kernel(original, backend, layer, *args, **kwargs):
        fm = getattr(backend, "_mqa_cur_forward_mode", None)
        if (
            fm is not None
            and fm.is_draft_extend_v2()
            and getattr(backend, "_mqa_v10_mod", None) is not None
            and getattr(backend, "topk", 0) == 1
            and getattr(backend, "dllm_attention", None) is None
            and getattr(backend.forward_metadata, "block_boundaries", None) is None
            and _mqa_verify_fwd(*args, workspace=backend._mqa_shared_kv_ws, _mode_tag="DRAFT_EXTEND", **kwargs)
        ):
            return None
        return original(backend, layer, *args, **kwargs)

    HookRegistry.register(f"{target}.__init__", after_triton_init, HookType.AFTER)
    HookRegistry.register(f"{target}.forward_decode", around_forward_decode, HookType.AROUND)
    HookRegistry.register(f"{target}.forward_extend", before_forward_extend, HookType.BEFORE)
    HookRegistry.register(f"{target}._forward_extend_kernel", around_forward_extend_kernel, HookType.AROUND)
    if _env_true("MQA_NATIVE_PS64", "0"):
        HookRegistry.register(f"{target}._update_decode_kv_buffers", around_update_decode_kv_buffers, HookType.AROUND)
        HookRegistry.register(f"{target}.init_forward_metadata", before_init_forward_metadata, HookType.BEFORE)
        _record_active("v3:mqa_native_ps64")

    if _env_true("K32_V3_FA_PERM_Q", "0"):
        def _after_load_model_perm_q(result, runner, *args, **kwargs):
            try:
                import hcu_sglang.models.kimi_k32_flash.model as k32m
                from humming.kimi_dense import kimi_dense_fast as kdf_mod

                model = getattr(runner, "model", None)
                if model is None:
                    return result
                perm = torch.cat([
                    torch.cat([torch.arange(h * 192, (h + 1) * 192), torch.arange(6144 + h * 64, 6144 + (h + 1) * 64)])
                    for h in range(32)
                ])
                cnt = 0
                for mod in model.modules():
                    if isinstance(mod, k32m.KimiK32FlashAttention):
                        if (
                            mod.total_num_heads == 32
                            and mod.num_heads == 32
                            and mod.head_start == 0
                            and mod.head_end == 32
                            and mod.head_dim == 256
                        ):
                            q_mod = mod.query
                            w = getattr(q_mod, "weight", None)
                            ws = getattr(q_mod, "weight_scale", None)
                            if w is not None and ws is not None and w.dtype == torch.int8 and tuple(w.shape) == (4352, 8192):
                                idx = perm.to(w.device)
                                w_nk = w.t().contiguous()[idx].contiguous()
                                q_mod._v3_q_w8_perm = kdf_mod.kdo.pack_w8a8_n32_fast(w_nk)
                                q_mod._v3_q_sw8_perm = ws.reshape(-1).float()[idx].contiguous()
                                q_mod._kimi_w8 = q_mod._v3_q_w8_perm
                                q_mod._kimi_sw8 = q_mod._v3_q_sw8_perm
                                cnt += 1
                if cnt > 0:
                    print(f"[k32_e2e_v3] Permuted FullAttn query N32 weights for {cnt} layers (0 extra VRAM)", flush=True)
            except Exception as exc:
                print(f"[k32_e2e_v3] WARN FullAttn query perm skipped: {exc}", flush=True)
            return result

        HookRegistry.register("sglang.srt.model_executor.model_runner.ModelRunner.load_model", _after_load_model_perm_q, HookType.AFTER)
        _record_active("v3:fa_perm_q")
    _, _, label = resolve_mqa_backend()
    _record_active(f"mqa:{label}")


# ---------------------------------------------------------------------------
# 3. K32_HOST_GAP_OPT=1 (03-deep-host-gap.patch patterns for SGLang 1.0.1)
# ---------------------------------------------------------------------------
def _install_host_gap_hooks() -> None:
    if not _env_true("K32_HOST_GAP_OPT", "0"):
        return
    try:
        import torch
        import sglang.srt.managers.scheduler_components.request_receiver as rr

        if not getattr(rr, "_v2_fast_gloo_patched", False):
            orig_bcast = rr.broadcast_pyobj
            _STATE["orig"]["rr.broadcast_pyobj"] = orig_bcast

            def _fast_gloo_broadcast_pyobj(data, rank, group, src=0):
                """Cached Gloo BroadcastOptions + 1-int64 header fast path (03-deep-host-gap)."""
                dist = torch.distributed
                if group is None or not isinstance(group, dist.ProcessGroup):
                    return orig_bcast(data, rank, group, src=src)
                state = getattr(_HOST_GAP_TLS, "state", None)
                if state is None or state[0] is not group or state[1] != src:
                    if dist.get_backend(group) != "gloo":
                        return orig_bcast(data, rank, group, src=src)
                    opts = dist.BroadcastOptions()
                    opts.rootRank = dist.get_group_rank(group, src)
                    opts.rootTensor = 0
                    opts.asyncOp = False
                    with torch.inference_mode(False):
                        header = torch.zeros(1, dtype=torch.int64, device="cpu")
                    state = (group, src, [header], header.numpy(), opts)
                    _HOST_GAP_TLS.state = state
                _, _, header, cell, opts = state
                sender = rank == src
                if sender:
                    if data:
                        try:
                            payload = torch.frombuffer(
                                bytearray(pickle.dumps(data)), dtype=torch.uint8
                            )
                        except Exception:
                            cell[0] = -1
                            group.broadcast(header, opts).wait()
                            raise
                        cell[0] = payload.numel()
                    else:
                        cell[0] = 0
                group.broadcast(header, opts).wait()
                size = int(cell[0])
                if size == 0:
                    return data if sender else []
                if size < 0:
                    raise RuntimeError("Fast Gloo ingress serialization failed on source")
                if not sender:
                    payload = torch.empty(size, dtype=torch.uint8, device="cpu")
                group.broadcast([payload], opts).wait()
                return data if sender else pickle.loads(bytes(payload.numpy()))

            rr.broadcast_pyobj = _fast_gloo_broadcast_pyobj
            rr._v2_fast_gloo_patched = True
            _record_active("host_gap:gloo_broadcast")
    except Exception as exc:
        print(f"[k32_e2e_v2] WARN host_gap gloo patch skipped: {exc}", flush=True)

    try:
        import sglang.srt.managers.schedule_batch as sb

        if not getattr(sb.ScheduleBatch, "_v2_filter_patched", False):
            orig_filter = sb.ScheduleBatch.filter_batch
            _STATE["orig"]["ScheduleBatch.filter_batch"] = orig_filter
            beam_complete = getattr(sb, "beam_launch_complete", lambda _r: False)
            strip_tail = getattr(sb, "strip_beam_tail", None)

            def _fast_filter_batch(self, reqs_to_exclude=None, keep_indices=None):
                if keep_indices is None and not reqs_to_exclude and self.reqs:
                    if strip_tail is not None:
                        strip_tail(self)
                    # Zero-alloc steady-state decode fast path: no finished reqs -> return.
                    all_alive = True
                    for req in self.reqs:
                        if req.finished() or beam_complete(req):
                            all_alive = False
                            break
                    if all_alive:
                        return
                return orig_filter(
                    self, reqs_to_exclude=reqs_to_exclude, keep_indices=keep_indices
                )

            sb.ScheduleBatch.filter_batch = _fast_filter_batch
            sb.ScheduleBatch._v2_filter_patched = True
            _record_active("host_gap:filter_batch")
    except Exception as exc:
        print(f"[k32_e2e_v2] WARN host_gap filter_batch patch skipped: {exc}", flush=True)


# ---------------------------------------------------------------------------
# 4. Coordinated W16 Dense + W20 Non-GEMM Installation (ZERO double-patching!)
# ---------------------------------------------------------------------------
def _install_w20_attn_res_safe(k32, w20, use_fused_add: bool) -> None:
    """Install W20 AttnRes with m==0 and fallback 2-tuple unpack guards fixed."""
    orig_attn_res = k32._attn_res
    w20._ORIG["_attn_res"] = orig_attn_res
    _STATE["orig"]["_attn_res"] = orig_attn_res

    def _safe_attn_res(
        prefix_sum,
        blocks,
        score_norm,
        score_proj,
        output_norm,
        num_blocks,
        block_write_idx,
        *,
        addend=None,
        want_i8: bool = False,
    ):
        # Fix W20 bug: when prefix_sum.shape[0] == 0 and addend is not None,
        # w20.attn_res_fast returned a single tensor instead of (out, prefix_sum)!
        if prefix_sum.shape[0] == 0:
            if want_i8:
                return prefix_sum, None, None, prefix_sum
            return (prefix_sum, prefix_sum) if addend is not None else prefix_sum

        if (
            output_norm is None
            or not prefix_sum.is_cuda
            or prefix_sum.dtype != prefix_sum.new_empty(0, dtype=prefix_sum.dtype).dtype
            or str(prefix_sum.dtype) != "torch.bfloat16"
            or prefix_sum.shape[-1] != 4352
            or not prefix_sum.is_contiguous()
            or num_blocks < 0
            or num_blocks > 6
        ):
            p = prefix_sum if addend is None else (prefix_sum + addend)
            out = orig_attn_res(
                p, blocks, score_norm, score_proj, output_norm, num_blocks, block_write_idx
            )
            if want_i8:
                return out, None, None, p
            return (out, p) if addend is not None else out

        return w20.attn_res_fast(
            prefix_sum,
            blocks,
            score_norm,
            score_proj,
            output_norm,
            num_blocks,
            block_write_idx,
            addend=addend,
            want_i8=want_i8,
        )

    k32._attn_res = _safe_attn_res
    _record_active("w20:attn_res")

    if not use_fused_add:
        return

    orig_model_fwd = k32.KimiK32FlashTextModel.forward
    _STATE["orig"]["TextModel.forward"] = orig_model_fwd

    use_attn_res_i8 = _env_true("K32_W20_ATTN_RES_I8", "0")
    if use_attn_res_i8:
        _record_active("v3:attn_res_i8")

    def _fused_layer_forward(layer, positions, prefix_sum, blocks, forward_batch, pending_add=None):
        want_q = use_attn_res_i8 and (0 < prefix_sum.shape[0] <= 32)
        if want_q:
            x, xq, xs, prefix_sum = _safe_attn_res(
                prefix_sum,
                blocks,
                layer.self_attention_res_norm,
                layer.self_attention_res_proj,
                layer.input_layernorm,
                num_blocks=layer.previous_blocks,
                block_write_idx=layer.block_index if layer.starts_block else -1,
                addend=pending_add,
                want_i8=True,
            )
            _V3_PREQUANT.state = (x.data_ptr(), xq, xs) if xq is not None else None
            try:
                attn_out = layer.self_attn(positions, x, forward_batch)
            finally:
                _V3_PREQUANT.state = None
        else:
            if pending_add is not None:
                x, prefix_sum = _safe_attn_res(
                    prefix_sum,
                    blocks,
                    layer.self_attention_res_norm,
                    layer.self_attention_res_proj,
                    layer.input_layernorm,
                    num_blocks=layer.previous_blocks,
                    block_write_idx=layer.block_index if layer.starts_block else -1,
                    addend=pending_add,
                )
            else:
                x = _safe_attn_res(
                    prefix_sum,
                    blocks,
                    layer.self_attention_res_norm,
                    layer.self_attention_res_proj,
                    layer.input_layernorm,
                    num_blocks=layer.previous_blocks,
                    block_write_idx=layer.block_index if layer.starts_block else -1,
                )
            attn_out = layer.self_attn(positions, x, forward_batch)

        if want_q:
            if layer.starts_block:
                prefix_sum = attn_out
                x, xq, xs, prefix_sum = _safe_attn_res(
                    prefix_sum,
                    blocks,
                    layer.mlp_res_norm,
                    layer.mlp_res_proj,
                    layer.post_attention_layernorm,
                    num_blocks=layer.previous_blocks + 1,
                    block_write_idx=-1,
                    want_i8=True,
                )
            else:
                x, xq, xs, prefix_sum = _safe_attn_res(
                    prefix_sum,
                    blocks,
                    layer.mlp_res_norm,
                    layer.mlp_res_proj,
                    layer.post_attention_layernorm,
                    num_blocks=layer.previous_blocks,
                    block_write_idx=-1,
                    addend=attn_out,
                    want_i8=True,
                )
            _V3_PREQUANT.state = (x.data_ptr(), xq, xs) if xq is not None else None
            try:
                moe_out = layer.block_sparse_moe(x)
            finally:
                _V3_PREQUANT.state = None
        else:
            if layer.starts_block:
                prefix_sum = attn_out
                x = _safe_attn_res(
                    prefix_sum,
                    blocks,
                    layer.mlp_res_norm,
                    layer.mlp_res_proj,
                    layer.post_attention_layernorm,
                    num_blocks=layer.previous_blocks + 1,
                    block_write_idx=-1,
                )
            else:
                x, prefix_sum = _safe_attn_res(
                    prefix_sum,
                    blocks,
                    layer.mlp_res_norm,
                    layer.mlp_res_proj,
                    layer.post_attention_layernorm,
                    num_blocks=layer.previous_blocks,
                    block_write_idx=-1,
                    addend=attn_out,
                )
            moe_out = layer.block_sparse_moe(x)
        return prefix_sum, moe_out

    def _fused_model_forward(self, input_ids, positions, forward_batch, input_embeds=None):
        x = self.embed_tokens(input_ids) if input_embeds is None else input_embeds
        # Guard m == 0 (idle DP rank) so original forward runs cleanly with collective sync!
        if (
            x.size(0) == 0
            or not x.is_cuda
            or str(x.dtype) != "torch.bfloat16"
            or x.shape[-1] != 4352
        ):
            return orig_model_fwd(self, input_ids, positions, forward_batch, input_embeds)
        blocks = x.new_empty((x.size(0), self.num_blocks, x.size(1)))
        prefix_sum = x
        pending_add = None

        capture_aux = bool(
            getattr(self, "capture_aux_hidden_states", False)
            and getattr(self, "layers_to_capture", None)
        )
        if not capture_aux:
            for layer in self.layers:
                prefix_sum, pending_add = _fused_layer_forward(
                    layer, positions, prefix_sum, blocks, forward_batch, pending_add=pending_add
                )
            out, _ = _safe_attn_res(
                prefix_sum,
                blocks,
                self.output_attn_res_norm,
                self.output_attn_res_proj,
                self.norm,
                num_blocks=self.num_blocks,
                block_write_idx=-1,
                addend=pending_add,
            )
            return out

        layers_to_capture = list(self.layers_to_capture)
        capture_set = set(layers_to_capture)
        recombine_last = bool(getattr(self, "eagle3_attn_res_recombine_last", True))
        last_layer_idx = len(self.layers) - 1
        aux_hidden_states = []

        for idx, layer in enumerate(self.layers):
            prefix_sum, pending_add = _fused_layer_forward(
                layer, positions, prefix_sum, blocks, forward_batch, pending_add=pending_add
            )
            if idx in capture_set:
                if idx == last_layer_idx and recombine_last:
                    # Placeholder replaced by pre-norm output_attn_res below.
                    aux_hidden_states.append(None)
                else:
                    prefix_sum = prefix_sum if pending_add is None else (prefix_sum + pending_add)
                    pending_add = None
                    aux_hidden_states.append(prefix_sum)

        x_recombined, _ = _safe_attn_res(
            prefix_sum,
            blocks,
            self.output_attn_res_norm,
            self.output_attn_res_proj,
            None,
            num_blocks=self.num_blocks,
            block_write_idx=-1,
            addend=pending_add,
        )
        if (
            recombine_last
            and layers_to_capture[-1] == last_layer_idx
            and aux_hidden_states
        ):
            aux_hidden_states[-1] = x_recombined
        out = self.norm(x_recombined)
        return out, aux_hidden_states

    k32.KimiK32FlashTextModel.forward = _fused_model_forward
    _record_active("w20:attn_res_fused_add")


def _install_coordinated_model_hooks() -> None:
    dense_mode = _dense_mode()
    w20_on = _w20_enabled()
    if dense_mode == "off" and not w20_on:
        return

    import torch
    import hcu_sglang.models.kimi_k32_flash.model as k32

    kdf = None
    if dense_mode in ("dropin", "fused"):
        from humming.kimi_dense import kimi_dense_fast as kdf_mod

        kdf = kdf_mod
        if kdf.install_dropin():
            _record_active("w16:dropin")

    w20 = None
    use_attn_res = False
    use_attn_res_add = False
    use_router = False
    use_router_mmac = False
    use_norm_quant = False
    if w20_on:
        from lightop.kimi_k32 import w20_non_gemm_fast as w20_mod

        w20 = w20_mod
        use_attn_res = _env_true("K32_W20_ATTN_RES", "1")
        use_attn_res_add = _env_true("K32_W20_ATTN_RES_FUSED_ADD", "1")
        use_router = _env_true("K32_W20_ROUTER", "1")
        use_router_mmac = _env_true("K32_W20_ROUTER_MMAC", "1")
        use_norm_quant = _env_true("K32_W20_NORM_QUANT", "1")

        if use_attn_res:
            _install_w20_attn_res_safe(k32, w20, use_attn_res_add)

        if use_router:
            w20._ORIG["_k32_fused_sigmoid_gate_topk"] = k32._k32_fused_sigmoid_gate_topk
            _STATE["orig"]["_k32_fused_sigmoid_gate_topk"] = k32._k32_fused_sigmoid_gate_topk
            k32._k32_fused_sigmoid_gate_topk = w20.k32_fused_sigmoid_gate_topk_fast
            _record_active("w20:router_topk16")

            if use_router_mmac:
                orig_cache = k32.KimiK32FlashGate.cache_fp32_weight
                _STATE["orig"]["Gate.cache_fp32_weight"] = orig_cache

                def _cache_n32_and_fp32(self):
                    orig_cache(self)
                    w20._get_packed_router_w(self)

                k32.KimiK32FlashGate.cache_fp32_weight = _cache_n32_and_fp32
                _record_active("w20:router_mmac_pack")

    # ------------------------------------------------------------------
    # Coordinated KimiK32FlashMoE.forward (handles W16 fused, W20, or BOTH)
    # ------------------------------------------------------------------
    need_moe_patch = (dense_mode == "fused") or (w20_on and (use_router_mmac or use_norm_quant))
    if need_moe_patch:
        orig_moe_fwd = k32.KimiK32FlashMoE.forward
        _STATE["orig"]["MoE.forward"] = orig_moe_fwd

        def _unified_moe_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            m = hidden_states.shape[0]
            if m <= 0 or m > 32 or not hidden_states.is_cuda:
                return orig_moe_fwd(self, hidden_states)

            # A. Input projections: W16 dual(shared gate_up, routed_down) using prequantized AttnRes i8 if available
            gu_out = None
            rd_out = None
            if dense_mode == "fused" and kdf is not None:
                try:
                    gu = self.shared_experts.gate_up_proj
                    rd = self.routed_expert_down_proj
                    if (
                        getattr(gu, "_kimi_w8", None) is not None
                        and getattr(rd, "_kimi_w8", None) is not None
                        and gu._kimi_nk8 == (8192, 4352)
                        and rd._kimi_nk8 == (2048, 4352)
                        and hidden_states.shape[1] == 4352
                    ):
                        pq = getattr(_V3_PREQUANT, "state", None)
                        if pq is not None and pq[0] == hidden_states.data_ptr():
                            qh, sh = pq[1], pq[2]
                        else:
                            from lightop.quant import per_token_quant_int8
                            qh, sh = per_token_quant_int8(hidden_states)
                        gu_out = torch.empty((m, 8192), dtype=torch.bfloat16, device=hidden_states.device)
                        rd_out = torch.empty((m, 2048), dtype=torch.bfloat16, device=hidden_states.device)
                        kdf.kdo.dual_w8a8_gemm(
                            qh, sh, gu._kimi_w8, gu._kimi_sw8, gu_out, 8192,
                            rd._kimi_w8, rd._kimi_sw8, rd_out, 2048, 4352, kdf._DUAL_SCHED,
                        )
                except Exception:
                    gu_out = None
                    rd_out = None

            # B. Router + TopK-16: W20 MMAC+Radix if enabled, else self.gate + topk
            topk_output = None
            if w20 is not None and use_router and use_router_mmac:
                res = w20.router_mmac_topk16_fast(
                    self.gate,
                    hidden_states,
                    self.experts.top_k,
                    self.routed_scaling_factor if self.routed_scaling_factor != 1.0 else 1.0,
                )
                if res is not None:
                    topk_weights, topk_ids, router_logits = res
                    topk_output = k32.StandardTopKOutput(
                        topk_weights=topk_weights,
                        topk_ids=topk_ids,
                        router_logits=router_logits,
                    )
            if topk_output is None:
                router_logits = self.gate(hidden_states)
                if (
                    router_logits.is_cuda
                    and os.environ.get("SGLANG_K32_FUSED_GATE_TOPK", "1") == "1"
                    and k32._k32_gate_topk_supported(router_logits, self.experts.top_k)
                ):
                    topk_weights, topk_ids = k32._k32_fused_sigmoid_gate_topk(
                        router_logits,
                        self.gate.e_score_correction_bias,
                        self.experts.top_k,
                        self.routed_scaling_factor if self.routed_scaling_factor != 1.0 else 1.0,
                    )
                else:
                    scores = torch.sigmoid(router_logits.float())
                    scores_for_choice = scores + self.gate.e_score_correction_bias.unsqueeze(0)
                    _, topk_ids = torch.topk(
                        scores_for_choice, k=self.experts.top_k, dim=-1, sorted=False
                    )
                    topk_weights = scores.gather(1, topk_ids)
                    topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
                    if self.routed_scaling_factor != 1.0:
                        topk_weights = topk_weights * self.routed_scaling_factor
                    topk_weights = topk_weights.to(torch.float32)
                    topk_ids = topk_ids.to(torch.int32)
                topk_output = k32.StandardTopKOutput(
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    router_logits=router_logits,
                )

            if rd_out is None:
                rd_out, _ = self.routed_expert_down_proj(hidden_states)

            # Optional lightweight Graph-safe EPLB routing counter
            if os.environ.get("K32_EPLB_RECORD_DIR", "").strip():
                _v3_eplb_record(
                    getattr(self.experts, "layer_id", -1),
                    topk_output.topk_ids,
                    getattr(self.experts, "ep_rank", 0),
                )

            # C+D. Routed experts (W17 MegaMoE) + optional W17b Attack 2 fused gather + shared down_proj!
            shared = None
            use_gd = _env_true("K32_W17B_GATHER_DOWN", "0")
            if (
                use_gd
                and gu_out is not None
                and kdf is not None
                and hasattr(self.experts, "forward_with_shared_down")
            ):
                routed, shared = self.experts.forward_with_shared_down(
                    rd_out, topk_output, gu_out, self.shared_experts, kdf
                )
            else:
                routed = self._forward_experts(rd_out, topk_output)

            if shared is None:
                if gu_out is not None and kdf is not None:
                    try:
                        shared = kdf.shared_mlp_fused(self.shared_experts, gu_out)
                    except Exception:
                        shared = None
                    if shared is None:
                        act = self.shared_experts.act_fn(gu_out)
                        shared, _ = self.shared_experts.down_proj(act)
                else:
                    shared = self.shared_experts(hidden_states)

            # E. Routed norm + routed_expert_up_proj (+ fused residual add of shared!)
            use_fused_res = _env_true("K32_V3_FUSED_RES_ADD", "0")
            up = self.routed_expert_up_proj
            if (
                w20 is not None
                and use_norm_quant
                and routed.dtype == torch.bfloat16
                and routed.shape[-1] == 2048
            ):
                q_r, s_r, _ = w20.rms_norm_quant_i8(routed, self.routed_expert_norm)
                if kdf is not None and getattr(up, "_kimi_w8", None) is not None and up._kimi_nk8 == (4352, 2048):
                    routed_out = torch.empty((m, 4352), dtype=torch.bfloat16, device=routed.device)
                    if use_fused_res and shared.dtype == torch.bfloat16 and shared.is_contiguous():
                        _get_v3_ops().w8a8_gemm_add(q_r, up._kimi_w8, s_r, up._kimi_sw8, routed_out, shared, 4352, 2048)
                        return routed_out
                    kdf._run_w8_action(
                        q_r, s_r, up._kimi_w8, up._kimi_sw8, routed_out,
                        4352, 2048, m, kdf.w8_policy(m, 4352, 2048),
                    )
                    routed = routed_out
                elif getattr(getattr(up, "quant_method", None), "supports_prequantized_input", False):
                    routed, _ = up(routed, input_quant_args=(q_r, s_r))
                else:
                    routed = self.routed_expert_norm(routed)
                    routed, _ = up(routed)
            else:
                routed = self.routed_expert_norm(routed)
                routed_fast = None
                if dense_mode == "fused" and kdf is not None:
                    try:
                        routed_fast = kdf.routed_up_fused(self, routed)
                    except Exception:
                        routed_fast = None
                if routed_fast is not None:
                    routed = routed_fast
                else:
                    routed, _ = up(routed)

            return routed + shared

        k32.KimiK32FlashMoE.forward = _unified_moe_forward
        _record_active("unified:MoE.forward")

    # ------------------------------------------------------------------
    # Coordinated KimiK32FlashDeltaAttention.forward (37 KDA layers)
    # ------------------------------------------------------------------
    need_kda_patch = (dense_mode == "fused") or (w20_on and use_norm_quant)
    if need_kda_patch:
        orig_kda_fwd = k32.KimiK32FlashDeltaAttention.forward
        _STATE["orig"]["KDA.forward"] = orig_kda_fwd

        def _unified_kda_forward(self, positions, hidden_states, forward_batch):
            m = hidden_states.shape[0]
            if (
                m <= 0
                or m > 32
                or not hidden_states.is_cuda
                or hidden_states.dtype != torch.bfloat16
                or getattr(self, "head_tp_size", 1) != 1
            ):
                return orig_kda_fwd(self, positions, hidden_states, forward_batch)

            # A. Input projections
            fused = None
            if dense_mode == "fused" and kdf is not None:
                try:
                    c_proj, v_proj = self.c_proj, self.v_proj
                    qk_proj, g_proj = self.kda_qk_proj, self.g_proj
                    fa_proj, fb_proj, b_proj = self.f_a_proj, self.f_b_proj, self.b_proj
                    if (
                        getattr(c_proj, "_kimi_w8", None) is not None
                        and getattr(v_proj, "_kimi_w8", None) is not None
                        and getattr(qk_proj, "_kimi_w8", None) is not None
                        and getattr(g_proj, "_kimi_w8", None) is not None
                        and getattr(fa_proj, "_kimi_w16", None) is not None
                        and getattr(b_proj, "_kimi_w16", None) is not None
                        and getattr(fb_proj, "_kimi_w16", None) is not None
                        and c_proj._kimi_nk8 == (960, 4352)
                        and v_proj._kimi_nk8 == (8192, 4352)
                        and qk_proj._kimi_nk8 == (8192, 960)
                        and g_proj._kimi_nk8 == (8192, 960)
                        and fa_proj._kimi_nk16 == (64, 960)
                        and b_proj._kimi_nk16 == (64, 960)
                        and fb_proj._kimi_nk16 == (4096, 64)
                        and hidden_states.shape[1] == 4352
                    ):
                        pq = getattr(_V3_PREQUANT, "state", None)
                        if pq is not None and pq[0] == hidden_states.data_ptr():
                            qh, sh = pq[1], pq[2]
                        else:
                            from lightop.quant import per_token_quant_int8
                            qh, sh = per_token_quant_int8(hidden_states)
                        use_zero_cat = _env_true("K32_V3_KDA_ZERO_CAT", "0")
                        c_out = torch.empty((m, 960), dtype=torch.bfloat16, device=hidden_states.device)
                        if use_zero_cat:
                            mixed_qkv = torch.empty((m, 16384), dtype=torch.bfloat16, device=hidden_states.device)
                            _get_v3_ops().w8a8_dual_strided(
                                qh, sh, c_proj._kimi_w8, c_proj._kimi_sw8, c_out, 960, 960,
                                v_proj._kimi_w8, v_proj._kimi_sw8, mixed_qkv[:, 8192:], 8192, 16384, 4352,
                            )
                        else:
                            v_out = torch.empty((m, 8192), dtype=torch.bfloat16, device=hidden_states.device)
                            kdf.kdo.dual_w8a8_gemm(
                                qh, sh, c_proj._kimi_w8, c_proj._kimi_sw8, c_out, 960,
                                v_proj._kimi_w8, v_proj._kimi_sw8, v_out, 8192, 4352, kdf._DUAL_SCHED,
                            )
                        c_act = self.latent_act(c_out)
                        if w20 is not None and use_norm_quant:
                            ql, sl, latent = w20.rms_norm_quant_i8(
                                c_act, self.latent_norm, want_bf16=True
                            )
                        else:
                            from lightop.quant import per_token_quant_int8
                            latent = self.latent_norm(c_act)
                            ql, sl = per_token_quant_int8(latent)
                        g_out = torch.empty((m, 8192), dtype=torch.bfloat16, device=hidden_states.device)
                        fa_out = torch.empty((m, 64), dtype=torch.bfloat16, device=hidden_states.device)
                        b_out = torch.empty((m, 64), dtype=torch.bfloat16, device=hidden_states.device)
                        if use_zero_cat:
                            _get_v3_ops().kda_fused_latent_strided(
                                ql, sl, latent,
                                qk_proj._kimi_w8, qk_proj._kimi_sw8, mixed_qkv[:, :8192], 8192, 16384,
                                g_proj._kimi_w8, g_proj._kimi_sw8, g_out, 8192,
                                fa_proj._kimi_w16, fa_out, 64,
                                b_proj._kimi_w16, b_out, 64, 960,
                            )
                        else:
                            qk_out = torch.empty((m, 8192), dtype=torch.bfloat16, device=hidden_states.device)
                            kdf.kdo.fused_kda_latent_proj(
                                ql, sl, latent,
                                qk_proj._kimi_w8, qk_proj._kimi_sw8, qk_out, 8192,
                                g_proj._kimi_w8, g_proj._kimi_sw8, g_out, 8192,
                                fa_proj._kimi_w16, fa_out, 64,
                                b_proj._kimi_w16, b_out, 64, 960, kdf._FUSED_LATENT_SCHED(m),
                            )
                        use_kda_fb = (
                            _env_true("K32_V3_KDA_CORE_FB", "0")
                            and _STATE.get("kda_fb_backend_ready", False)
                            and forward_batch.forward_mode.is_decode()
                            and forward_batch.logical_forward_mode.is_decode()
                            and getattr(self.attn, "bias", None) is None
                            and self.local_num_heads == 64
                            and self.head_k_dim == 64
                            and self.head_v_dim == 128
                            and fb_proj.weight.shape == (4096, 64)
                            and fb_proj.weight.dtype == torch.bfloat16
                            and fb_proj.weight.is_contiguous()
                        )
                        if use_kda_fb:
                            self.attn._v3_fb_weight = fb_proj.weight
                            fused = (mixed_qkv if use_zero_cat else torch.cat((qk_out, v_out), dim=-1), g_out, fa_out, b_out)
                        else:
                            fb_out = torch.empty((m, 4096), dtype=torch.bfloat16, device=hidden_states.device)
                            if kdf.run_bf16_action(fa_out, fb_proj._kimi_w16, fb_out, 4096, 64, m, ("cus", 0)):
                                fused = (mixed_qkv if use_zero_cat else torch.cat((qk_out, v_out), dim=-1), g_out, fb_out, b_out)
                except Exception:
                    fused = None

            if fused is not None:
                mixed_qkv, g_proj_states, forget_gate, beta = fused
            else:
                c, _ = self.c_proj(hidden_states)
                c_act = self.latent_act(c)
                if (
                    w20 is not None
                    and use_norm_quant
                    and c_act.shape[-1] == 960
                    and getattr(getattr(self.kda_qk_proj, "quant_method", None), "supports_prequantized_input", False)
                ):
                    ql, sl, latent = w20.rms_norm_quant_i8(c_act, self.latent_norm, want_bf16=True)
                    qk, _ = self.kda_qk_proj(latent, input_quant_args=(ql, sl))
                    g_proj_states, _ = self.g_proj(latent, input_quant_args=(ql, sl))
                else:
                    latent = self.latent_norm(c_act)
                    qk, _ = self.kda_qk_proj(latent)
                    g_proj_states, _ = self.g_proj(latent)
                v, _ = self.v_proj(hidden_states)
                mixed_qkv = torch.cat((qk, v), dim=-1)
                f_a, _ = self.f_a_proj(latent)
                forget_gate, _ = self.f_b_proj(f_a)
                beta, _ = self.b_proj(latent)

            if not forward_batch.logical_forward_mode.is_decode():
                forget_gate = forget_gate.unsqueeze(0)
            beta = beta.unsqueeze(0)

            # B. Stateful KDA core — NEVER called twice!
            core_attn_out = self.attn(
                forward_batch, mixed_qkv=mixed_qkv, a=forget_gate, b=beta
            )

            # C. KDA o_norm + o_proj
            o = self.o_proj
            if (
                w20 is not None
                and use_norm_quant
                and core_attn_out.dtype == torch.bfloat16
                and self.local_num_heads == 64
                and self.head_v_dim == 128
            ):
                qo, so, _ = w20.kda_norm_gated_quant_i8(
                    core_attn_out.squeeze(0), g_proj_states, self.o_norm
                )
                if kdf is not None and getattr(o, "_kimi_w8", None) is not None and o._kimi_nk8 == (4352, 8192):
                    out = torch.empty((m, 4352), dtype=torch.bfloat16, device=core_attn_out.device)
                    kdf._run_w8_action(
                        qo, so, o._kimi_w8, o._kimi_sw8, out,
                        4352, 8192, m, kdf.w8_policy(m, 4352, 8192),
                    )
                    return out
                if getattr(getattr(o, "quant_method", None), "supports_prequantized_input", False):
                    dummy = core_attn_out.squeeze(0).reshape(m, 8192)
                    out, _ = o(dummy, input_quant_args=(qo, so))
                    return out

            norm_gate = g_proj_states.unflatten(-1, (-1, self.head_v_dim)).unsqueeze(0)
            if getattr(k32, "_use_exact_rms_norm_gated", lambda: False)():
                x_f = core_attn_out.float()
                x_norm = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.o_norm.eps)
                x_norm = x_norm * self.o_norm.weight.float()
                core_attn_out = (x_norm * torch.sigmoid(norm_gate.float())).to(hidden_states.dtype)
            else:
                core_attn_out = self.o_norm(
                    core_attn_out, norm_gate.to(core_attn_out.dtype)
                ).to(hidden_states.dtype)
            core_attn_out = core_attn_out.squeeze(0).flatten(-2)
            if kdf is not None and getattr(o, "_kimi_w8", None) is not None and o._kimi_nk8 == (4352, 8192):
                from lightop.quant import per_token_quant_int8

                qo, so = per_token_quant_int8(core_attn_out)
                out = torch.empty((m, 4352), dtype=torch.bfloat16, device=core_attn_out.device)
                kdf._run_w8_action(
                    qo, so, o._kimi_w8, o._kimi_sw8, out,
                    4352, 8192, m, kdf.w8_policy(m, 4352, 8192),
                )
                return out
            out, _ = o(core_attn_out)
            return out

        k32.KimiK32FlashDeltaAttention.forward = _unified_kda_forward
        _record_active("unified:KDA.forward")

    # ------------------------------------------------------------------
    # Coordinated KimiK32FlashAttention.forward (8 FullAttn MQA layers)
    # ------------------------------------------------------------------
    need_fa_patch = (dense_mode == "fused") or (w20_on and use_norm_quant)
    if need_fa_patch:
        orig_fa_fwd = k32.KimiK32FlashAttention.forward
        _STATE["orig"]["FullAttn.forward"] = orig_fa_fwd

        def _unified_fa_forward(self, positions, hidden_states, forward_batch):
            m = hidden_states.shape[0]
            if m <= 0 or m > 32 or not hidden_states.is_cuda or hidden_states.dtype != torch.bfloat16:
                return orig_fa_fwd(self, positions, hidden_states, forward_batch)

            fused = None
            used_perm_q = False
            if dense_mode == "fused" and kdf is not None:
                try:
                    q_mod, k_mod = self.query, self.key
                    if (
                        getattr(q_mod, "_kimi_w8", None) is not None
                        and getattr(k_mod, "_kimi_w8", None) is not None
                        and q_mod._kimi_nk8 == (8192, 4352)
                        and k_mod._kimi_nk8 == (256, 4352)
                        and hidden_states.shape[1] == 4352
                    ):
                        pq = getattr(_V3_PREQUANT, "state", None)
                        if pq is not None and pq[0] == hidden_states.data_ptr():
                            qh, sh = pq[1], pq[2]
                        else:
                            from lightop.quant import per_token_quant_int8
                            qh, sh = per_token_quant_int8(hidden_states)
                        q_raw = torch.empty((m, 8192), dtype=torch.bfloat16, device=hidden_states.device)
                        k = torch.empty((m, 256), dtype=torch.bfloat16, device=hidden_states.device)
                        w_q = getattr(q_mod, "_v3_q_w8_perm", q_mod._kimi_w8)
                        sw_q = getattr(q_mod, "_v3_q_sw8_perm", q_mod._kimi_sw8)
                        used_perm_q = getattr(q_mod, "_v3_q_w8_perm", None) is not None
                        kdf.kdo.dual_w8a8_gemm(
                            qh, sh, w_q, sw_q, q_raw, 8192,
                            k_mod._kimi_w8, k_mod._kimi_sw8, k, 256, 4352, kdf._DUAL_SCHED,
                        )
                        fused = (q_raw, k)
                except Exception:
                    fused = None
                    used_perm_q = False
            if fused is not None:
                q_raw, k = fused
            else:
                q_raw, _ = self.query(hidden_states)
                k, _ = self.key(hidden_states)

            if used_perm_q:
                q = q_raw
            else:
                main, tail = q_raw.split(
                    [self.total_num_heads * 192, self.total_num_heads * 64], dim=-1
                )
                q = torch.cat(
                    [
                        main.reshape(-1, self.total_num_heads, 192)[:, self.head_start : self.head_end, :],
                        tail.reshape(-1, self.total_num_heads, 64)[:, self.head_start : self.head_end, :],
                    ],
                    dim=-1,
                ).contiguous()
            k = k.contiguous()

            # Stateful FullAttn KV write + MQA — NEVER called twice!
            attn_out = self.attn(
                q.reshape(-1, self.num_heads * self.head_dim), k, k, forward_batch
            )
            context = attn_out.view(-1, self.num_heads, self.head_dim)
            g0, _ = self.output_gate_proj[0](hidden_states)
            og1 = self.output_gate_proj[1]
            if (
                _env_true("K32_V3_FA_BIAS_FUSE", "0")
                and kdf is not None
                and getattr(og1, "_kimi_w16", None) is not None
                and og1._kimi_nk16 == (8192, 192)
                and getattr(og1, "bias", None) is not None
                and og1.bias.dtype == torch.bfloat16
            ):
                g1 = torch.empty((m, 8192), dtype=torch.bfloat16, device=g0.device)
                _get_v3_ops().bf16_gemm_bias(g0, og1._kimi_w16, g1, og1.bias, 8192, 192)
            else:
                g1, _ = og1(g0)
            gate = g1.view(-1, self.num_heads, self.head_dim)

            d = self.dense
            if (
                w20 is not None
                and use_norm_quant
                and context.dtype == torch.bfloat16
                and self.num_heads == 32
                and self.head_dim == 256
            ):
                qo, so, _ = w20.fullattn_norm_gated_quant_i8(context, gate, self.output_norm)
                if kdf is not None and getattr(d, "_kimi_w8", None) is not None and d._kimi_nk8 == (4352, 8192):
                    out = torch.empty((m, 4352), dtype=torch.bfloat16, device=context.device)
                    kdf._run_w8_action(
                        qo, so, d._kimi_w8, d._kimi_sw8, out,
                        4352, 8192, m, kdf.w8_policy(m, 4352, 8192),
                    )
                    return out
                if getattr(getattr(d, "quant_method", None), "supports_prequantized_input", False):
                    dummy = context.reshape(m, 8192)
                    out, _ = d(dummy, input_quant_args=(qo, so))
                    return out

            normed = self.output_norm(context.reshape(-1, self.head_dim)).view_as(context)
            gated = (normed * gate.sigmoid()).reshape(-1, self.num_heads * self.head_dim)
            if kdf is not None and getattr(d, "_kimi_w8", None) is not None and d._kimi_nk8 == (4352, 8192):
                from lightop.quant import per_token_quant_int8

                qo, so = per_token_quant_int8(gated)
                out = torch.empty((m, 4352), dtype=torch.bfloat16, device=gated.device)
                kdf._run_w8_action(
                    qo, so, d._kimi_w8, d._kimi_sw8, out,
                    4352, 8192, m, kdf.w8_policy(m, 4352, 8192),
                )
                return out
            out, _ = d(gated)
            return out

        k32.KimiK32FlashAttention.forward = _unified_fa_forward
        _record_active("unified:FullAttn.forward")
    if _env_true("K32_V3_FUSED_RES_ADD", "0"):
        _record_active("v3:moe_fused_res_add")
    if _env_true("K32_V3_KDA_ZERO_CAT", "0"):
        _record_active("v3:kda_zero_cat")
    if _env_true("K32_V3_FA_BIAS_FUSE", "0"):
        _record_active("v3:fa_bias_fuse")
    if _env_true("K32_W17B_GATHER_DOWN", "0"):
        _record_active("v3:w17b_gather_down")
    if os.environ.get("K32_EPLB_PATH", os.environ.get("EPLB_PATH", "")).strip():
        _record_active("v3:static_eplb")
    if _env_true("K32_V3_KDA_CORE_FB", "0"):
        try:
            from hcu_sglang.layers.attention.linear.kda_backend import KDAAttnBackend
            if not getattr(KDAAttnBackend, "_v3_kda_fb_patched", False):
                orig_hcu_dec = KDAAttnBackend._hcu_forward_decode
                _STATE["orig"]["KDAAttnBackend._hcu_forward_decode"] = orig_hcu_dec
                kda_fb_mode = int(os.environ.get("K32_V3_KDA_FB_MODE", "3"))

                def _v3_hcu_forward_decode(self, layer, forward_batch, mixed_qkv, a, b, **kwargs):
                    layer_cache = self.state_layer_cache(layer.layer_id)
                    conv_states = layer_cache.conv[0]
                    ssm_states = layer_cache.temporal
                    cache_indices = self.forward_metadata.mamba_cache_indices
                    if (
                        isinstance(mixed_qkv, torch.Tensor)
                        and mixed_qkv.ndim == 2
                        and mixed_qkv.shape[1] == 16384
                        and mixed_qkv.dtype == torch.bfloat16
                        and mixed_qkv.stride(1) == 1
                        and conv_states.ndim == 3
                        and conv_states.shape[1] == 3
                        and conv_states.shape[2] == 16384
                        and conv_states.dtype == torch.bfloat16
                        and conv_states.stride(2) == 1
                        and layer.conv_weights.shape == (16384, 4)
                        and layer.conv_weights.dtype == torch.float32
                        and layer.conv_weights.is_contiguous()
                        and layer.bias is None
                        and layer.A_log.dtype == torch.float32
                        and layer.A_log.is_contiguous()
                        and layer.dt_bias.dtype == torch.float32
                        and layer.dt_bias.is_contiguous()
                        and ssm_states.ndim == 4
                        and ssm_states.shape[1:] == (64, 128, 64)
                        and ssm_states.dtype == torch.float32
                        and ssm_states.stride(1) == 8192
                        and ssm_states.stride(2) == 64
                        and ssm_states.stride(3) == 1
                    ):
                        B = int(mixed_qkv.shape[0])
                        a_2d = a.squeeze(0) if a.ndim == 3 else a
                        b_2d = b.squeeze(0) if b.ndim == 3 else b
                        fb_w = getattr(layer, "_v3_fb_weight", None)
                        has_fb = 1 if (a_2d.shape[-1] == 64 and fb_w is not None) else 0
                        if (has_fb == 1 or a_2d.shape[-1] == 4096) and b_2d.shape[-1] == 64 and a_2d.dtype == torch.bfloat16 and b_2d.dtype == torch.bfloat16 and a_2d.stride(1) == 1 and b_2d.stride(1) == 1:
                            out = torch.empty((1, B, 64, 128), dtype=torch.bfloat16, device=mixed_qkv.device)
                            lb = getattr(layer, "lower_bound", None) if getattr(layer, "safe_gate", True) else None
                            use_lb = 1 if lb is not None else 0
                            beta_scale = float(getattr(layer, "beta_scale", 1.0))
                            scale = float(layer.head_k_dim) ** -0.5
                            idx_i64 = 1 if cache_indices.dtype == torch.int64 else 0
                            rc = _get_v3_kda_fb_lib().launch_v3_kda_core_fb(
                                mixed_qkv.data_ptr(),
                                conv_states.data_ptr(),
                                layer.conv_weights.data_ptr(),
                                a_2d.data_ptr(),
                                fb_w.data_ptr() if has_fb else 0,
                                b_2d.data_ptr(),
                                layer.A_log.data_ptr(),
                                layer.dt_bias.data_ptr(),
                                ssm_states.data_ptr(),
                                cache_indices.data_ptr(),
                                out.data_ptr(),
                                int(mixed_qkv.stride(0)),
                                int(conv_states.stride(0)),
                                int(conv_states.stride(1)),
                                int(a_2d.stride(0)),
                                int(b_2d.stride(0)),
                                int(ssm_states.stride(0)),
                                B,
                                kda_fb_mode,
                                use_lb,
                                idx_i64,
                                has_fb,
                                scale,
                                float(lb) if lb is not None else 0.0,
                                beta_scale,
                                torch.cuda.current_stream(mixed_qkv.device).cuda_stream,
                            )
                            if rc != 0:
                                raise RuntimeError(f"launch_v3_kda_core_fb failed rc={rc}")
                            self._track_mamba_state_decode(
                                forward_batch, conv_states, ssm_states, cache_indices, layer.layer_id
                            )
                            return out
                    return orig_hcu_dec(self, layer, forward_batch, mixed_qkv, a, b, **kwargs)

                KDAAttnBackend._hcu_forward_decode = _v3_hcu_forward_decode
                KDAAttnBackend._v3_kda_fb_patched = True
            _STATE["kda_fb_backend_ready"] = True
            _record_active("v3:kda_core_fb")
        except Exception as exc:
            print(f"[k32_e2e_v2] WARN v3 kda_core_fb hook failed: {exc}", flush=True)


# ---------------------------------------------------------------------------
# 5. Non-clobbering K32_PROFILE_MODULES=1 wrappers (always installed LAST!)
# ---------------------------------------------------------------------------
def _install_profile_hooks() -> None:
    if not _env_true("K32_PROFILE_MODULES", "0"):
        return
    import hcu_sglang.models.kimi_k32_flash.model as k32m
    from torch.profiler import record_function

    def _wrap_fn(owner, attr: str, label: str):
        orig = getattr(owner, attr)

        def wrapped(*args, **kwargs):
            with record_function(label):
                return orig(*args, **kwargs)

        setattr(owner, attr, wrapped)

    _wrap_fn(k32m, "_attn_res", "k32::attn_res")
    _wrap_fn(k32m.KimiK32FlashGate, "forward", "k32::moe_gate")
    _wrap_fn(k32m, "_k32_fused_sigmoid_gate_topk", "k32::moe_topk")
    _wrap_fn(k32m.KimiK32FlashSharedMLP, "forward", "k32::shared_experts")
    _wrap_fn(k32m.KimiK32FlashMoE, "forward", "k32::moe_block")
    _wrap_fn(k32m.KimiK32FlashAttention, "forward", "k32::fullattn_block")
    _wrap_fn(k32m.KimiK32FlashDeltaAttention, "forward", "k32::kda_block")
    _wrap_fn(k32m.KimiK32FlashForCausalLM, "forward", "k32::causal_lm")
    _record_active("profile:non_clobbering")
    print("[k32_e2e_v2] K32_PROFILE_MODULES non-clobbering wrappers active", flush=True)


# ---------------------------------------------------------------------------
# Public Entrypoints
# ---------------------------------------------------------------------------


def _install_w30_step_profile_hooks() -> None:
    if os.environ.get("W30_STEP_PROFILE", "0") != "1":
        return
    import json
    import time
    import torch
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    out_path = os.environ.get(
        "W30_STEP_PROFILE_OUT",
        "/tmp/w30_eagle3_dp8ep8/traces/step_profile_rank0.jsonl",
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    state = {"step": 0, "draft_ms": 0.0, "verify_ms": 0.0, "extend_ms": 0.0, "bs": 0}

    def _is_rank0():
        try:
            import torch.distributed as dist
            return (not dist.is_initialized()) or dist.get_rank() == 0
        except Exception:
            return True

    def _time_gpu(fn, *args, **kwargs):
        if not _is_rank0():
            return fn(*args, **kwargs), 0.0
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        res = fn(*args, **kwargs)
        ev1.record()
        torch.cuda.synchronize()
        return res, float(ev0.elapsed_time(ev1))

    def around_draft(original, self, batch, *args, **kwargs):
        res, ms = _time_gpu(original, self, batch, *args, **kwargs)
        state["draft_ms"] = ms
        try:
            state["bs"] = len(batch.seq_lens)
        except Exception:
            pass
        return res

    def around_verify(original, self, batch, *args, **kwargs):
        res, ms = _time_gpu(original, self, batch, *args, **kwargs)
        state["verify_ms"] = ms
        return res

    def around_draft_extend(original, self, batch, *args, **kwargs):
        res, ms = _time_gpu(original, self, batch, *args, **kwargs)
        state["extend_ms"] = ms
        return res

    def around_fbg(original, self, batch, *args, **kwargs):
        if not _is_rank0() or batch.forward_mode.is_extend():
            return original(self, batch, *args, **kwargs)
        t0 = time.perf_counter()
        state["draft_ms"] = 0.0
        state["verify_ms"] = 0.0
        state["extend_ms"] = 0.0
        try:
            state["bs"] = len(batch.seq_lens)
        except Exception:
            state["bs"] = 0
        res = original(self, batch, *args, **kwargs)
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        state["step"] += 1
        rec = {
            "step": state["step"],
            "bs": state["bs"],
            "wall_ms": round(wall_ms, 3),
            "draft_ms": round(state["draft_ms"], 3),
            "verify_ms": round(state["verify_ms"], 3),
            "draft_extend_ms": round(state["extend_ms"], 3),
            "other_ms": round(wall_ms - state["draft_ms"] - state["verify_ms"] - state["extend_ms"], 3),
        }
        with open(out_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        return res

    HookRegistry.register("sglang.srt.speculative.eagle_worker_v2.EagleDraftWorker.draft", around_draft, HookType.AROUND)
    HookRegistry.register("sglang.srt.speculative.eagle_worker_v2.EAGLEWorkerV2.verify", around_verify, HookType.AROUND)
    HookRegistry.register("sglang.srt.speculative.eagle_worker_v2.EagleDraftWorker._draft_extend_for_decode", around_draft_extend, HookType.AROUND)
    HookRegistry.register("sglang.srt.speculative.eagle_worker_v2.EAGLEWorkerV2.forward_batch_generation", around_fbg, HookType.AROUND)
    _record_active("w30:step_profile")


def install_pre_plugin() -> None:
    if _STATE["pre_installed"]:
        return
    _STATE["pre_installed"] = True
    try:
        _install_shared_kv_disagg_fix()
    except Exception as exc:
        print(f"[k32_e2e_v2] WARN shared_kv pre-hook failed: {exc}", flush=True)
    try:
        _install_mqa_hooks()
        _install_w30_step_profile_hooks()
    except Exception as exc:
        print(f"[k32_e2e_v2] WARN mqa pre-hook failed: {exc}", flush=True)
    try:
        _install_host_gap_hooks()
    except Exception as exc:
        print(f"[k32_e2e_v2] WARN host_gap pre-hook failed: {exc}", flush=True)


def install_post_plugin() -> None:
    if _STATE["post_installed"]:
        return
    _STATE["post_installed"] = True
    try:
        _install_coordinated_model_hooks()
    except Exception as exc:
        print(f"[k32_e2e_v2] WARN coordinated W16/W20 hook install failed: {exc}", flush=True)
    try:
        _install_profile_hooks()
    except Exception as exc:
        print(f"[k32_e2e_v2] WARN profile hook install failed: {exc}", flush=True)
    print(f"[k32_e2e_v2] active hooks: {_STATE['active_hooks']}", flush=True)


def install_all() -> Dict[str, Any]:
    """Convenience entrypoint for standalone tests / manual pre-import."""
    install_pre_plugin()
    install_post_plugin()
    return dict(_STATE)


_E2E_HOOKS_WIRED = False


def _any_e2e_hook_enabled() -> bool:
    if os.environ.get("K32_DENSE_HIP", "off").strip().lower() not in ("", "0", "off", "false"):
        return True
    for key in (
        "SGLANG_HCU_SHARED_KV",
        "SGLANG_HCU_MQA_SHARED_KV_HIP",
        "MQA_W15",
        "K32_W20_FUSIONS",
        "K32_HOST_GAP_OPT",
        "K32_PROFILE_MODULES",
    ):
        if os.environ.get(key, "0").strip().lower() in ("1", "true", "yes", "on"):
            return True
    return False


def register_e2e_hooks() -> None:
    global _E2E_HOOKS_WIRED
    if _E2E_HOOKS_WIRED or not _any_e2e_hook_enabled():
        return
    _E2E_HOOKS_WIRED = True
    install_pre_plugin()
    import sglang.srt.plugins.hook_registry as _hr

    _orig_apply = _hr.HookRegistry.apply_hooks

    @classmethod
    def _wrapped_apply(cls, *args, **kwargs):
        res = _orig_apply(*args, **kwargs)
        install_post_plugin()
        return res

    _hr.HookRegistry.apply_hooks = _wrapped_apply
