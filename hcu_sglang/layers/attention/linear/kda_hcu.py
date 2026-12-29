import os
from typing import Optional

import torch

from sglang.srt.layers.attention.linear.kernels.kernel_backend import (
    LinearAttnKernelBase,
)
from sglang.srt.utils import is_cpu

if not is_cpu():
    from hcu_sglang.layers.attention.linear.kda_kernels.fused_sigmoid_gating_recurrent import (
        fused_sigmoid_gating_delta_rule_update,
    )
    from hcu_sglang.layers.attention.linear.kda_kernels.kda import chunk_kda
    from hcu_sglang.layers.attention.linear.kda_kernels.kda_tilelang_verify import (
        tilelang_target_verify_or_none,
    )
else:
    tilelang_target_verify_or_none = None


class HcuKDAKernel(LinearAttnKernelBase):
    """Triton-based kernel for KDA (Kimi Delta Attention) linear attention."""

    flash_prefill = None

    def configure_backends(self, decode, prefill, verify):
        if not decode.is_triton() or not verify.is_triton():
            raise ValueError("HCU KDA requires Triton decode and verify")
        if prefill.is_triton():
            return
        if not prefill.is_flashkda():
            raise ValueError("HCU KDA prefill requires Triton or FlashKDA")
        from sglang.srt.layers.attention.linear.kernels.kda_flashkda import FlashKDAKernel

        self.flash_prefill = FlashKDAKernel()

    def decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        return fused_sigmoid_gating_delta_rule_update(
            A_log=A_log,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            initial_state_source=ssm_states,
            initial_state_indices=cache_indices,
            cu_seqlens=query_start_loc,
            use_qk_l2norm_in_kernel=True,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            is_kda=True,
            lower_bound=kwargs.get("lower_bound", None),
            beta_scale=kwargs.get("beta_scale", 1.0),
        )

    def extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        A_log: Optional[torch.Tensor] = None,
        dt_bias: Optional[torch.Tensor] = None,
        lower_bound: Optional[float] = None,
        return_intermediate_state: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        if kwargs.get("beta_is_raw", False):
            beta = beta.reshape(1, q.shape[1], -1)
            scale = kwargs.get("beta_scale", 1.0)
            batch = kwargs.get("forward_batch")
            native = q.shape[-1] == 64 and os.getenv("HCU_K32_NATIVE_FLASHKDA") == "1"
            if (
                q.shape[-1] == 64 and v.shape[-1] == 128
                and (native or (
                    os.getenv("HCU_K32_PAD_FLASHKDA") == "1"
                    and os.getenv("HCU_K32_BENCHMARK") == "prefill"
                ))
                and not return_intermediate_state and scale == 1.0
                and batch is not None and batch.forward_mode.is_extend_without_speculative()
                and q.shape[0] == 1 and q.shape[1] > 0 and batch.batch_size > 0
                and q.dtype == v.dtype == k.dtype == torch.bfloat16
                and q.shape == k.shape == g.shape and q.shape[:-1] == v.shape[:-1]
                and A_log is not None and dt_bias is not None and lower_bound == -5.0
                and cache_indices is not None and cache_indices.numel() == batch.batch_size
                and ssm_states.shape[1:] == (q.shape[2], 128, 64)
                and not torch.cuda.is_current_stream_capturing()
            ):
                if (
                    native and ssm_states.is_contiguous()
                    and ssm_states.dtype in (torch.float32, torch.bfloat16)
                    and (batch.batch_size == 1 or (
                        query_start_loc is not None and query_start_loc.ndim == 1
                        and query_start_loc.numel() == batch.batch_size + 1
                    ))
                    and getattr(torch.cuda.get_device_properties(q.device), "gcnArchName", "").startswith("gfx936")
                ):
                    from hcu_sglang.models.kimi_k32_flash.prefill import native_kda

                    out = native_kda(q, k, v, g, beta, A_log, dt_bias, ssm_states, cache_indices, query_start_loc)
                    if not getattr(self, "_logged_k32_native", False):
                        import logging

                        logging.getLogger(__name__).info(
                            "K3.2 native FlashKDA prefill q=%s state=%s batch=%s",
                            tuple(q.shape), ssm_states.dtype, batch.batch_size,
                        )
                        self._logged_k32_native = True
                    return out
                if not native and batch.batch_size == 1:
                    from hcu_sglang.models.kimi_k32_flash.prefill import padded_kda

                    out = padded_kda(q, k, v, g, beta, A_log, dt_bias, ssm_states, cache_indices)
                    if not getattr(self, "_logged_k32_flash", False):
                        import logging

                        logging.getLogger(__name__).info("K3.2 padded FlashKDA prefill q=%s", tuple(q.shape))
                        self._logged_k32_flash = True
                    return out
            if (
                self.flash_prefill is not None
                and not return_intermediate_state
                and scale == 1.0
                and batch.forward_mode.is_extend_without_speculative()
                and q.dtype == torch.bfloat16
                and q.shape == k.shape == v.shape == g.shape
                and q.shape[-1] == 128
                and not torch.cuda.is_current_stream_capturing()
                and not self.flash_prefill._should_fall_back(
                    lower_bound, False, query_start_loc, batch.extend_seq_lens_cpu
                )
            ):
                out = self.flash_prefill._flashkda_extend(
                    q, k, v, g.to(q.dtype), beta, ssm_states=ssm_states,
                    cache_indices=cache_indices, query_start_loc=query_start_loc,
                    A_log=A_log, dt_bias=dt_bias, lower_bound=lower_bound, beta_is_raw=True,
                )
                if not getattr(self, "_logged_flash", False):
                    import logging

                    logging.getLogger(__name__).info("HCU FlashKDA prefill q=%s", tuple(q.shape))
                    self._logged_flash = True
                return out
            beta = beta.float().sigmoid() * scale
        return chunk_kda(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=ssm_states,
            initial_state_indices=cache_indices,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=query_start_loc,
            A_log=A_log,
            dt_bias=dt_bias,
            lower_bound=lower_bound,
            return_intermediate_state=return_intermediate_state,
        )

    def target_verify(
        self,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        intermediate_states_buffer: torch.Tensor,
        intermediate_state_indices: torch.Tensor,
        cache_steps: int,
        retrieve_parent_token: Optional[torch.Tensor],
        lower_bound: Optional[float] = None,
        beta_scale: float = 1.0,
        **kwargs,
    ) -> torch.Tensor:
        if tilelang_target_verify_or_none is not None:
            out = tilelang_target_verify_or_none(
                A_log=A_log,
                dt_bias=dt_bias,
                q=q,
                k=k,
                v=v,
                a=a,
                b=b,
                initial_state_source=ssm_states,
                initial_state_indices=cache_indices,
                cu_seqlens=query_start_loc,
                lower_bound=lower_bound,
                beta_scale=beta_scale,
                cache_steps=cache_steps,
                retrieve_parent_token=retrieve_parent_token,
                cache_replayssm_inputs=kwargs.get("cache_replayssm_inputs", False),
                replayssm_rawv=kwargs.get("replayssm_rawv"),
                replayssm_rawk=kwargs.get("replayssm_rawk"),
                replayssm_g=kwargs.get("replayssm_g"),
                replayssm_beta=kwargs.get("replayssm_beta"),
                replayssm_pending=kwargs.get("replayssm_pending"),
            )
            if out is not None:
                return out
        if kwargs.get("replayssm_pending") is not None:
            raise RuntimeError("Deferred KDA ReplaySSM requires a TileLang Verify launch")
        return fused_sigmoid_gating_delta_rule_update(
            A_log=A_log,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            initial_state_source=ssm_states,
            initial_state_indices=cache_indices,
            cu_seqlens=query_start_loc,
            use_qk_l2norm_in_kernel=True,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            is_kda=True,
            lower_bound=lower_bound,
            beta_scale=beta_scale,
            disable_state_update=True,
            intermediate_states_buffer=intermediate_states_buffer,
            intermediate_state_indices=intermediate_state_indices,
            cache_steps=cache_steps,
            retrieve_parent_token=retrieve_parent_token,
            cache_replayssm_inputs=kwargs.get("cache_replayssm_inputs", False),
            replayssm_rawv=kwargs.get("replayssm_rawv"),
            replayssm_rawk=kwargs.get("replayssm_rawk"),
            replayssm_g=kwargs.get("replayssm_g"),
            replayssm_beta=kwargs.get("replayssm_beta"),
        )
