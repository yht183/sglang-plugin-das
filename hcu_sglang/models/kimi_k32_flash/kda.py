# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from importlib.util import find_spec

import torch
from torch import nn

from sglang.kernels.ops.attention.fla.fused_norm_gate import FusedRMSNormGated
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.model_loader.weight_utils import sharded_weight_loader
from sglang.srt.runtime_context import get_parallel, linear_attn_parallel_group, linear_attn_tp_size

from .serving import fast_prefill


class KimiK32DeltaAttention(nn.Module):
    def __init__(self, config, layer_id, quant_config, prefix):
        super().__init__()
        cfg = config.linear_attn_config
        group = linear_attn_parallel_group()
        heads, k, v = cfg["num_heads"], cfg["head_dim"], cfg["head_v_dim"]
        latent, hidden = cfg["latent_dim"], config.hidden_size
        if heads % linear_attn_tp_size():
            raise ValueError("K3.2 requires whole KDA heads per TP rank")
        self.local_heads = heads // linear_attn_tp_size()
        self.v_dim = v
        self.reuse_quant = fast_prefill()
        self.fuse_conv = (
            fast_prefill()
            and find_spec("flash_kda") is not None
            and linear_attn_tp_size() in (2, 4, 8)
            and getattr(torch.cuda.get_device_properties(torch.cuda.current_device()),
                        "gcnArchName", "").startswith("gfx936")
        )
        self.c_proj = ReplicatedLinear(
            hidden, latent, bias=False, quant_config=quant_config, prefix=f"{prefix}.c_proj"
        )
        activation = cfg.get("latent_activation", "none")
        norm = cfg.get("latent_norm", "rms")
        if activation not in ("none", "gelu") or norm not in ("none", "rms"):
            raise ValueError(f"Unsupported KDA latent activation={activation}, norm={norm}")
        self.latent_act = nn.GELU() if activation == "gelu" else nn.Identity()
        self.latent_norm = (
            RMSNorm(latent, eps=config.rms_norm_eps) if norm == "rms" else nn.Identity()
        )

        def column(name, width, out, quant):
            return ColumnParallelLinear(
                width, out, bias=False, parallel_group=group,
                quant_config=quant, prefix=f"{prefix}.{name}",
            )

        self.q_proj = column("q_proj", latent, heads * k, quant_config)
        self.k_proj = column("k_proj", latent, heads * k, quant_config)
        self.v_proj = column("v_proj", hidden, heads * v, quant_config)
        self.g_proj = column("g_proj", latent, heads * v, quant_config)
        self.f_a_proj = ReplicatedLinear(latent, k, bias=False, prefix=f"{prefix}.f_a_proj")
        self.f_b_proj = column("f_b_proj", k, heads * k, None)
        self.b_proj = column("b_proj", latent, heads, None)
        self.qkv_conv1d = MergedColumnParallelLinear(
            cfg["short_conv_kernel_size"], [heads * k, heads * k, heads * v],
            bias=False, params_dtype=torch.float32, parallel_group=group,
            prefix=f"{prefix}.qkv_conv1d",
        )
        self.A_log = nn.Parameter(torch.empty(self.local_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.empty(self.local_heads * k, dtype=torch.float32))
        for param in (self.A_log, self.dt_bias):
            set_weight_attrs(param, {"weight_loader": sharded_weight_loader(0, parallel_group=group)})
        self.attn = RadixLinearAttention(
            layer_id=layer_id,
            num_q_heads=self.local_heads, num_k_heads=self.local_heads, num_v_heads=self.local_heads,
            head_q_dim=k, head_k_dim=k, head_v_dim=v,
            conv_weights=self.qkv_conv1d.weight.view(-1, cfg["short_conv_kernel_size"]),
            A_log=self.A_log, dt_bias=self.dt_bias, lower_bound=cfg.get("gate_lower_bound"),
        )
        self.attn.use_hcu_conv1d_update = get_parallel().pp_size == 1
        self.o_norm = FusedRMSNormGated(v, activation="sigmoid", dtype=torch.float32)
        self.o_proj = RowParallelLinear(
            heads * v, hidden, bias=False, quant_config=quant_config,
            use_dp_attention_reduce=get_parallel().attn_dp_size > 1,
            parallel_group=group, prefix=f"{prefix}.o_proj",
        )

    def forward(self, x, batch, *, skip_all_reduce=False, input_quant_args=None):
        if self.reuse_quant and x.size(0) >= 1024 and batch.forward_mode.is_extend_without_speculative():
            from .prefill import project_with_shared_quant

            c, v = project_with_shared_quant(x, self.c_proj, self.v_proj, codes=input_quant_args)
            latent = self.latent_norm(self.latent_act(c))
            q, k, gate = project_with_shared_quant(latent, self.q_proj, self.k_proj, self.g_proj)
        else:
            latent = self.latent_norm(self.latent_act(self.c_proj(x)[0]))
            q, k, v = self.q_proj(latent)[0], self.k_proj(latent)[0], self.v_proj(x)[0]
            gate = None
        forget = self.f_b_proj(self.f_a_proj(latent)[0])[0]
        beta = self.b_proj(latent)[0].unsqueeze(0)
        if gate is None:
            gate = self.g_proj(latent)[0]
        gate = gate.view(1, x.size(0), self.local_heads, self.v_dim)
        y = None
        if self.fuse_conv and x.size(0) >= 1024:
            from .conv import conv_prefill

            y = conv_prefill(self.attn, batch, q, k, v, forget, beta, packed=True)
        if y is None:
            y = self.attn(batch, mixed_qkv=torch.cat((q, k, v), dim=-1), a=forget, b=beta)
        hidden = self.o_norm(y, gate).squeeze(0).flatten(1)
        return self.o_proj(hidden, skip_all_reduce=skip_all_reduce)[0]
