#!/usr/bin/env python3
"""Graph-safe Humming MegaMoE v3 EP8 plug-in adapter for SGLANG_KIMI32_EXPERTS_IMPL.

Entry point:
    SGLANG_KIMI32_EXPERTS_IMPL=kimi_megamoe_experts:KimiMegaMoEExperts

Placement: replaces ``KimiK32FlashMoE.experts`` directly at the pre-dispatch hook
``routed = self.experts(down, topk_output)``. MegaMoE internally performs symmetric
HIP IPC EP dispatch, local N32 W4A8 expert compute, SwiGLU, INT8 quant, W2 and EP
combine, returning each origin rank's fully combined rows ``[M_dp, hidden_size]``
across all top_k slots (local and remote experts). No outer EP all-to-all or
post-MoE TP/DP all-reduce is needed when moe_tp_size == 1 (DP8EP8).

Key integration properties:
  - Exposes ``self.quant_method = self`` so SGLang's DefaultModelLoader invokes
    ``process_weights_after_loading(module)`` automatically after checkpoint loading.
  - Shares a single process-wide ``HummingMegaMoEPool`` (1 Decode Arena + 1 Prefill
    Arena) across all 45 layers instead of creating 45 separate IPC arenas.
  - Supports both Decode (``HummingMegaMoEDecodePlan``, CUDA-Graph safe, zero host-sync
    during capture/replay, W11 tuned policy ``[16, 320, 160, 240, 160]`` for M_dp <= 32)
    and Prefill (``HummingMegaMoEPrefillPlan`` with automatic multi-chunking and
    uneven per-rank token counts via host-SHM ``pool.all_reduce_int64``).
  - Never returns early on ``m == 0`` alone so idle DP ranks participate in the
    cross-rank IPC barrier alongside active ranks.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Optional


import torch
import torch.distributed as dist

from humming.ops.hip_megamoe import (
    HummingMegaMoEDecodePlan,
    HummingMegaMoEPool,
    HummingMegaMoEPrefillPlan,
    MoESpec,
)
from humming.ops.hip_w4a8 import pack_w4a8_n32
from hcu_sglang.models.kimi_k32_flash.repack_k32_w4a8 import checkpoint_packed_to_humming_words

logger = logging.getLogger(__name__)

_GLOO_GROUPS: dict[tuple[int, ...], dist.ProcessGroup] = {}
_SHARED_POOLS: dict[tuple, HummingMegaMoEPool] = {}

_EPLB_CACHE: dict[str, list[list[int]]] = {}


def _load_eplb_l2p(path: str, num_experts: int) -> list[list[int]]:
    """Load per-layer logical->physical bijection [num_layers, num_experts] from JSON."""
    if path in _EPLB_CACHE:
        return _EPLB_CACHE[path]
    with open(path, "r") as f:
        data = json.load(f)
    if "logical_to_physical" in data:
        l2p = [[int(x) for x in row] for row in data["logical_to_physical"]]
    elif "physical_to_logical" in data:
        p2l = data["physical_to_logical"]
        l2p = []
        for row in p2l:
            inv = [-1] * num_experts
            for phys, logi in enumerate(row):
                inv[int(logi)] = int(phys)
            l2p.append(inv)
    else:
        raise ValueError(f"EPLB JSON {path} missing logical_to_physical / physical_to_logical")
    for li, row in enumerate(l2p):
        if len(row) != num_experts or sorted(row) != list(range(num_experts)):
            raise ValueError(f"EPLB layer {li} in {path} is not a valid bijection of 0..{num_experts - 1}")
    _EPLB_CACHE[path] = l2p
    return l2p


def _resolve_sglang_ep_groups():
    """Return (device_group, cpu_group, rank, size) from SGLang distributed if active."""
    try:
        from sglang.srt.distributed import get_tp_group

        tp = get_tp_group()
        if tp is not None and tp.world_size > 1:
            return tp.device_group, getattr(tp, "cpu_group", None), tp.rank_in_group, tp.world_size
    except Exception:
        pass
    return None, None, None, None


def _get_gloo_group(ep_group, cpu_group=None) -> Optional[dist.ProcessGroup]:
    if cpu_group is not None:
        return cpu_group
    if ep_group is None or not dist.is_initialized():
        return None
    ranks = tuple(dist.get_process_group_ranks(ep_group))
    grp = _GLOO_GROUPS.get(ranks)
    if grp is None:
        grp = dist.new_group(ranks=list(ranks), backend="gloo")
        _GLOO_GROUPS[ranks] = grp
    return grp


def _get_shared_pool(
    ep_group,
    device: torch.device,
    *,
    control_group=None,
    peer_memory_mode: str = "ipc",
) -> HummingMegaMoEPool:
    ranks = tuple(dist.get_process_group_ranks(ep_group)) if (ep_group is not None and dist.is_initialized()) else ()
    key = (ranks, device.index, peer_memory_mode)
    pool = _SHARED_POOLS.get(key)
    if pool is None or pool._closed:
        gloo_grp = _get_gloo_group(ep_group, control_group)
        pool = HummingMegaMoEPool(
            ep_group,
            device,
            control_group=gloo_grp,
            peer_memory_mode=peer_memory_mode,
        )
        _SHARED_POOLS[key] = pool
    return pool


def _resolve_ep_rank_size(ep_rank: Optional[int], ep_size: Optional[int]) -> tuple[int, int]:
    if ep_rank is not None and ep_size is not None:
        return int(ep_rank), int(ep_size)
    if ep_rank is None:
        ep_rank = int(os.environ["KIMI32_EP_RANK"]) if "KIMI32_EP_RANK" in os.environ else None
    if ep_size is None:
        ep_size = int(os.environ["KIMI32_EP_SIZE"]) if "KIMI32_EP_SIZE" in os.environ else None
    if ep_rank is None or ep_size is None:
        if dist.is_available() and dist.is_initialized():
            world = dist.get_world_size()
            r = dist.get_rank()
            size_v = int(ep_size) if ep_size is not None else world
            return (r % size_v if ep_rank is None else int(ep_rank)), size_v
    return int(ep_rank or 0), int(ep_size or 8)


class _MegaMoEWorkspace:
    def __init__(self, m: int, h_spec: int, h_log: int, topk: int, device: torch.device):
        self.m = m
        self.h_spec = h_spec
        self.h_log = h_log
        self.x_static = torch.zeros((m, h_spec), dtype=torch.bfloat16, device=device)
        self.ids_static = torch.zeros((m, topk), dtype=torch.int32, device=device)
        self.tw_static = torch.zeros((m, topk), dtype=torch.float32, device=device)
        self.out_static = torch.zeros((m, h_spec), dtype=torch.bfloat16, device=device)


class _MegaMoEQuantMethod:
    def __init__(self, owner: "KimiMegaMoEExperts") -> None:
        self._owner = owner

    def process_weights_after_loading(self, layer=None) -> None:
        self._owner.process_weights_after_loading(layer)


class KimiMegaMoEExperts(torch.nn.Module):
    """FusedMoE-compatible EP8 MegaMoE experts factory for Kimi-K3.2-Flash."""

    should_fuse_routed_scaling_factor_in_topk = False
    requires_all_ranks_collective = True
    runner_backend = None

    def __init__(
        self,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        layer_id: int = 0,
        reduce_results: bool = False,
        quant_config=None,
        routed_scaling_factor: float = 1.0,
        activation: str = "silu",
        gate_up_interleaved: bool = False,
        prefix: str = "",
        ep_rank: Optional[int] = None,
        ep_size: Optional[int] = None,
        ep_group=None,
        device: Optional[torch.device] = None,
        **kwargs,
    ) -> None:
        super().__init__()
        if activation != "silu":
            raise ValueError(f"KimiMegaMoEExperts only supports silu, got {activation!r}")
        if gate_up_interleaved:
            raise ValueError("gate_up_interleaved=True is not supported (w13 = cat([w1, w3]))")

        sg_dev_grp, sg_cpu_grp, sg_rank, sg_size = _resolve_sglang_ep_groups()
        if ep_group is None:
            ep_group = sg_dev_grp if sg_dev_grp is not None else (dist.group.WORLD if dist.is_initialized() else None)
        self._cpu_group = sg_cpu_grp
        if ep_rank is None and sg_rank is not None:
            ep_rank = sg_rank
        if ep_size is None and sg_size is not None:
            ep_size = sg_size
        if ep_rank is None and ep_size is None and ep_group is not None and dist.is_initialized():
            ep_size = dist.get_world_size(ep_group)
            ep_rank = dist.get_rank(ep_group)
        ep_rank, ep_size = _resolve_ep_rank_size(ep_rank, ep_size)

        self.ep_group = ep_group
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.layer_id = int(layer_id)
        self.ep_rank = int(ep_rank)
        self.ep_size = int(ep_size)
        self.reduce_results = bool(reduce_results)
        self.routed_scaling_factor = float(routed_scaling_factor)
        self._device_override = device
        if self.num_experts % self.ep_size:
            raise ValueError(f"num_experts={self.num_experts} not divisible by ep_size={self.ep_size}")
        self.E_local = self.num_experts // self.ep_size

        self._pool: Optional[HummingMegaMoEPool] = None
        self._plan: Optional[HummingMegaMoEDecodePlan] = None
        self._prefill_plan: Optional[HummingMegaMoEPrefillPlan] = None
        self._staging: dict = {}
        self._ws: dict[int, _MegaMoEWorkspace] = {}
        self._w13: Optional[tuple] = None
        self._w2: Optional[tuple] = None
        self.h_spec = 0
        self.h_log = 0
        self._decode_cap = int(os.environ.get("KIMI_MEGAMOE_MAX_CAP", 128))
        self._prefill_cap = int(os.environ.get("KIMI_MEGAMOE_PREFILL_CAP", 1024))
        self._use_tuned_policy = os.environ.get("KIMI_MEGAMOE_TUNED_POLICY", "1") == "1"
        self._l2p_list: Optional[list[int]] = None
        self._l2p_u16: Optional[torch.Tensor] = None
        self._l2p_i32: Optional[torch.Tensor] = None
        eplb_path = os.environ.get("K32_EPLB_PATH", os.environ.get("EPLB_PATH", "")).strip()
        if eplb_path:
            all_l2p = _load_eplb_l2p(eplb_path, self.num_experts)
            if 0 <= self.layer_id < len(all_l2p):
                self._l2p_list = all_l2p[self.layer_id]

        # Hook into SGLang DefaultModelLoader post-load pass (non-nn.Module proxy to avoid submodule cycle)
        self.quant_method = _MegaMoEQuantMethod(self)

        self.w13_weight = torch.nn.Parameter(torch.empty(0, dtype=torch.int8), requires_grad=False)
        self.w13_weight_scale = torch.nn.Parameter(torch.empty(0, dtype=torch.float32), requires_grad=False)
        self.w2_weight = torch.nn.Parameter(torch.empty(0, dtype=torch.int8), requires_grad=False)
        self.w2_weight_scale = torch.nn.Parameter(torch.empty(0, dtype=torch.float32), requires_grad=False)
        self.w13_weight.weight_loader = self._load_w13_weight
        self.w13_weight_scale.weight_loader = self._load_w13_scale
        self.w2_weight.weight_loader = self._load_w2_weight
        self.w2_weight_scale.weight_loader = self._load_w2_scale

    def _local_slot(self, expert_id):
        eid = int(expert_id)
        phys = self._l2p_list[eid] if self._l2p_list is not None else eid
        local = phys - self.ep_rank * self.E_local
        if not 0 <= local < self.E_local:
            return None, None
        slot = self._staging.get(local)
        if slot is None:
            k13 = self.hidden_size // 2
            i2 = self.intermediate_size // 2
            device = self.w13_weight.device if self.ep_size == 4 else "cpu"
            slot = {
                "w13": torch.empty((2 * self.intermediate_size, k13), dtype=torch.uint8, device=device),
                "sw13": torch.empty((2 * self.intermediate_size,), dtype=torch.float32),
                "w2": torch.empty((self.hidden_size, i2), dtype=torch.uint8, device=device),
                "sw2": torch.empty((self.hidden_size,), dtype=torch.float32),
            }
            self._staging[local] = slot
        return local, slot

    def _load_w13_weight(self, param, loaded_weight, mapped_name="", shard_id=None, expert_id=None, **kw):
        local, slot = self._local_slot(expert_id)
        if slot is None:
            return
        off = 0 if shard_id == "w1" else self.intermediate_size
        w = loaded_weight.to(torch.uint8).contiguous()
        slot["w13"][off : off + self.intermediate_size].copy_(w)

    def _load_w13_scale(self, param, loaded_weight, mapped_name="", shard_id=None, expert_id=None, **kw):
        local, slot = self._local_slot(expert_id)
        if slot is None:
            return
        s = loaded_weight.to(torch.float32).reshape(-1).contiguous()
        off = 0 if shard_id == "w1" else self.intermediate_size
        slot["sw13"][off : off + self.intermediate_size].copy_(s)

    def _load_w2_weight(self, param, loaded_weight, mapped_name="", shard_id=None, expert_id=None, **kw):
        local, slot = self._local_slot(expert_id)
        if slot is None:
            return
        slot["w2"].copy_(loaded_weight.to(torch.uint8).contiguous())

    def _load_w2_scale(self, param, loaded_weight, mapped_name="", shard_id=None, expert_id=None, **kw):
        local, slot = self._local_slot(expert_id)
        if slot is None:
            return
        slot["sw2"].copy_(loaded_weight.to(torch.float32).reshape(-1).contiguous())

    @torch.no_grad()
    def process_weights_after_loading(self, layer=None) -> None:
        if self._plan is not None:
            return
        if len(self._staging) != self.E_local:
            raise RuntimeError(
                f"KimiMegaMoEExperts layer {self.layer_id}: loaded {len(self._staging)}/{self.E_local} local experts"
            )
        w13_u8 = torch.stack([self._staging[e]["w13"] for e in range(self.E_local)])
        w2_u8 = torch.stack([self._staging[e]["w2"] for e in range(self.E_local)])
        s13 = torch.stack([self._staging[e]["sw13"] for e in range(self.E_local)]).unsqueeze(-1)
        s2 = torch.stack([self._staging[e]["sw2"] for e in range(self.E_local)]).unsqueeze(-1)
        self._staging.clear()

        dev = self._device_override or torch.device("cuda", torch.cuda.current_device())
        h_log = self.hidden_size
        mode = os.environ.get("KIMI_MEGAMOE_H_MODE", "auto").lower()
        h_spec = h_log
        if mode == "pad512" or (mode == "auto" and (h_log % 512) != 0):
            try:
                cand = MoESpec(self.ep_size, self.num_experts, self.top_k, h_log, self.intermediate_size, 1)
                cand.validate()
                h_spec = h_log
            except ValueError:
                h_spec = (h_log + 511) // 512 * 512
        elif mode == "zeropad":
            h_spec = h_log

        h_w2_pack = (h_log + 511) // 512 * 512
        w13_pack_bytes = w13_u8
        if h_spec != h_log:
            pad_k_bytes = h_spec // 2 - w13_u8.shape[-1]
            if pad_k_bytes > 0:
                w13_pack_bytes = torch.nn.functional.pad(w13_u8, (0, pad_k_bytes)).contiguous()
        if h_w2_pack != h_log:
            w2_phys_bytes = torch.nn.functional.pad(w2_u8, (0, 0, 0, h_w2_pack - h_log)).contiguous()
            s2_phys = torch.cat([s2.float(), torch.zeros((self.E_local, h_w2_pack - h_log, 1))], dim=1)
        else:
            w2_phys_bytes = w2_u8.contiguous()
            s2_phys = s2.float()

        words13 = checkpoint_packed_to_humming_words(w13_pack_bytes.to(dev).view(torch.int8))
        words2 = checkpoint_packed_to_humming_words(w2_phys_bytes.to(dev).view(torch.int8))
        w13_pack = pack_w4a8_n32(words13).contiguous()
        w2_pack = pack_w4a8_n32(words2).contiguous()
        del words13, words2, w13_u8, w2_u8, w13_pack_bytes, w2_phys_bytes
        sw13 = (s13.float() * 16.0).view(self.E_local, -1).contiguous().to(dev)
        if h_spec != h_log:
            sw2_plan = (s2_phys * 16.0).view(self.E_local, -1).contiguous().to(dev)
        else:
            sw2_plan = (s2.float() * 16.0).view(self.E_local, -1).contiguous().to(dev)

        decode_spec = MoESpec(
            ep_size=self.ep_size,
            num_experts=self.num_experts,
            topk=self.top_k,
            hidden=h_spec,
            inter=self.intermediate_size,
            capacity=self._decode_cap,
            activation_clamp_mode="hard",
        )
        decode_spec.validate()
        prefill_spec = MoESpec(
            ep_size=self.ep_size,
            num_experts=self.num_experts,
            topk=self.top_k,
            hidden=h_spec,
            inter=self.intermediate_size,
            capacity=self._prefill_cap,
            activation_clamp_mode="hard",
        )
        prefill_spec.validate()

        peer_mode = os.environ.get("KIMI_MEGAMOE_PEER_MEMORY", "ipc")
        self._pool = _get_shared_pool(
            self.ep_group,
            dev,
            control_group=self._cpu_group,
            peer_memory_mode=peer_mode,
        )
        self._plan = self._pool.get_decode_plan(decode_spec)
        self._prefill_plan = self._pool.get_prefill_plan(prefill_spec)
        self._w13 = (w13_pack, sw13)
        self._w2 = (w2_pack, sw2_plan)
        self.h_spec = h_spec
        self.h_log = h_log
        if self._l2p_list is not None:
            self._l2p_u16 = torch.tensor(self._l2p_list, dtype=torch.uint16, device=dev)
            self._l2p_i32 = torch.tensor(self._l2p_list, dtype=torch.int32, device=dev)
            if self.layer_id == 0 and self.ep_rank == 0:
                print(f"[KimiMegaMoEExperts] Static 0-redundant EPLB active (layer0[0:8]={self._l2p_list[:8]})", flush=True)
        if self.layer_id == 0 and self.ep_rank == 0:
            logger.info(
                "KimiMegaMoEExperts initialized: ep=%d E_local=%d H_log=%d H_spec=%d I=%d decode_cap=%d prefill_cap=%d peer=%s tuned=%s",
                self.ep_size,
                self.E_local,
                self.h_log,
                self.h_spec,
                self.intermediate_size,
                self._decode_cap,
                self._prefill_cap,
                peer_mode,
                self._use_tuned_policy,
            )

    def allocate_workspace(self, m: int) -> _MegaMoEWorkspace:
        if self._plan is None:
            raise RuntimeError("process_weights_after_loading must run before allocate_workspace")
        ws = self._ws.get(m)
        if ws is None:
            dev = self._plan.device
            ws = _MegaMoEWorkspace(int(m), self.h_spec, self.h_log, self.top_k, dev)
            if self.h_spec > self.h_log:
                ws.x_static[:, self.h_log:].zero_()
            self._ws[int(m)] = ws
        return ws

    def _run_decode(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        m = int(hidden_states.shape[0])
        policy_kw = {}
        if self._use_tuned_policy and 0 < m <= 32:
            use_hi_ctas = (os.environ.get("K32_V3_ADAPTIVE_CTAS", "0") == "1") and (m >= 7)
            policy_kw = dict(
                tile_bm=16,
                gather_ctas=320,
                w13_ctas=320 if use_hi_ctas else 160,
                quant_ctas=320 if use_hi_ctas else 240,
                w2_ctas=320 if use_hi_ctas else 160,
            )
        if self.h_spec == self.h_log:
            x_in = hidden_states.contiguous()
            ids_in = topk_ids.contiguous()
            tw_in = topk_weights.contiguous()
            return self._plan.forward(
                x_in,
                ids_in,
                tw_in,
                self._w13,
                self._w2,
                routed_scale=1.0,
                l2p_lut=(self._l2p_u16 if self._l2p_list is None else (self._l2p_u16 if self._l2p_u16 is not None else (_ for _ in ()).throw(RuntimeError('EPLB _l2p_u16 not initialized!')))),
                **policy_kw,
            )
        # Step A padded fallback (h_spec > h_log)
        ws = self._ws.get(m)
        if ws is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(f"allocate_workspace({m}) must be called before graph capture")
            ws = self.allocate_workspace(m)
        if m > 0:
            ws.x_static[:, : self.h_log].copy_(hidden_states)
            ws.ids_static.copy_(topk_ids)
            ws.tw_static.copy_(topk_weights)
        self._plan.forward(
            ws.x_static,
            ws.ids_static,
            ws.tw_static,
            self._w13,
            self._w2,
            out=ws.out_static,
            routed_scale=1.0,
            **policy_kw,
        )
        return ws.out_static[:, : self.h_log]

    def _run_prefill(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        m_global: int,
    ) -> torch.Tensor:
        m = int(hidden_states.shape[0])
        if self.h_spec == self.h_log:
            x_in = hidden_states.contiguous()
        else:
            x_in = torch.zeros((m, self.h_spec), dtype=hidden_states.dtype, device=hidden_states.device)
            if m > 0:
                x_in[:, : self.h_log].copy_(hidden_states)
        p_ids = topk_ids.contiguous()
        if self._l2p_i32 is not None and m > 0:
            p_ids = self._l2p_i32[p_ids.long()].to(p_ids.dtype)
        out = self._prefill_plan.forward(
            None,
            None,
            p_ids,
            topk_weights.contiguous(),
            self._w13,
            self._w2,
            x_bf16=x_in,
            routed_scale=1.0,
            global_max_tokens=m_global,
        )
        return out if self.h_spec == self.h_log else out[:, : self.h_log]

    def forward(self, hidden_states: torch.Tensor, topk_output) -> torch.Tensor:
        if self._plan is None:
            raise RuntimeError("process_weights_after_loading must run before forward")
        m = int(hidden_states.shape[0])
        topk_weights = getattr(topk_output, "topk_weights", None)
        topk_ids = getattr(topk_output, "topk_ids", None)
        if topk_weights is None or topk_ids is None:
            topk_weights, topk_ids = topk_output[0], topk_output[1]

        # During HIP/CUDA Graph capture, all EP ranks capture the same decode bucket in lockstep.
        if torch.cuda.is_current_stream_capturing():
            return self._run_decode(hidden_states, topk_ids, topk_weights)

        # Eager path: agree on global max tokens across all EP ranks via sub-us host SHM collective.
        m_global = self._pool.all_reduce_int64(m, op_is_max=True, channel=0)
        if m_global == 0:
            return hidden_states
        if m_global <= self._decode_cap:
            return self._run_decode(hidden_states, topk_ids, topk_weights)
        return self._run_prefill(hidden_states, topk_ids, topk_weights, m_global)

    def forward_with_shared_down(
        self,
        hidden_states: torch.Tensor,
        topk_output,
        gu_out: torch.Tensor,
        shared_experts,
        kdf,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """W17b Attack 2: overlap shared silu_mul_quant with Phase-0 arrival and fuse shared down_proj into IPC gather."""
        if self._plan is None:
            raise RuntimeError("process_weights_after_loading must run before forward")
        down = getattr(shared_experts, "down_proj", None)
        can_gd = (
            self.h_spec == self.h_log == 2048
            and self.intermediate_size == 2048
            and self.ep_size == 8
            and self.top_k == 16
            and down is not None
            and getattr(down, "_kimi_w8", None) is not None
            and getattr(down, "_kimi_nk8", None) == (4352, 4096)
            and hasattr(self._plan, "forward_opt2048_gather_down")
            and os.environ.get("HUMMING_OPT2048", "1") != "0"
        )
        if not can_gd:
            return self.forward(hidden_states, topk_output), None

        m = int(hidden_states.shape[0])
        topk_weights = getattr(topk_output, "topk_weights", None)
        topk_ids = getattr(topk_output, "topk_ids", None)
        if topk_weights is None or topk_ids is None:
            topk_weights, topk_ids = topk_output[0], topk_output[1]

        capturing = torch.cuda.is_current_stream_capturing()
        if not capturing:
            m_global = self._pool.all_reduce_int64(m, op_is_max=True, channel=0)
            if m_global == 0:
                return hidden_states, None
            if m_global > self._decode_cap:
                return self._run_prefill(hidden_states, topk_ids, topk_weights, m_global), None

        if m <= 0 or m > 32:
            return self._run_decode(hidden_states, topk_ids, topk_weights), None

        policy_kw = {}
        if self._use_tuned_policy and 0 < m <= 32:
            use_hi_ctas = (os.environ.get("K32_V3_ADAPTIVE_CTAS", "0") == "1") and (m >= 7)
            policy_kw = dict(
                tile_bm=16,
                gather_ctas=320,
                w13_ctas=320 if use_hi_ctas else 160,
                quant_ctas=320 if use_hi_ctas else 240,
                w2_ctas=320 if use_hi_ctas else 160,
            )
        shared_out = torch.empty((m, 4352), dtype=torch.bfloat16, device=hidden_states.device)
        qa_buf = torch.empty((m, 4096), dtype=torch.int8, device=hidden_states.device)
        sa_buf = torch.empty((m,), dtype=torch.float32, device=hidden_states.device)

        def _pre_plan():
            kdf.kdo.silu_mul_quant_i8(gu_out, qa_buf, sa_buf)
            return qa_buf, sa_buf

        gwaves = int(os.environ.get("K32_W17B_GD_WAVES", "64"))
        gsched = int(os.environ.get("K32_W17B_GD_SCHED", "0"))
        routed = self._plan.forward_opt2048_gather_down(
            hidden_states.contiguous(),
            topk_ids.contiguous(),
            topk_weights.contiguous(),
            self._w13,
            self._w2,
            pre_plan_cb=_pre_plan,
            shared_w=down._kimi_w8,
            shared_sw=down._kimi_sw8,
            shared_out=shared_out,
            shared_n=4352,
            shared_k=4096,
            gather_waves=gwaves,
            shared_sched=gsched,
            l2p_lut=(self._l2p_u16 if self._l2p_list is None else (self._l2p_u16 if self._l2p_u16 is not None else (_ for _ in ()).throw(RuntimeError('EPLB _l2p_u16 not initialized!')))),
            routed_scale=1.0,
            **policy_kw,
        )
        return routed, shared_out

    def close(self) -> None:
        self._plan = None
        self._prefill_plan = None
        self._pool = None
