#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the Kimi-K3.2-Flash W4A8 checkpoint directory}"
PORT="${PORT:-30100}"
HOST="${HOST:-0.0.0.0}"
FAKE_PREFILL="${FAKE_PREFILL:-0}"
MEM_FRACTION="${MEM_FRACTION:-0.91}"
CONTEXT_LEN="${CONTEXT_LEN:-266240}"
CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-32768}"
CUDA_GRAPH_MAX_BS="${CUDA_GRAPH_MAX_BS:-64}"
CUDA_GRAPH_BS_DECODE="${CUDA_GRAPH_BS_DECODE:-1 2 4 6 8 12 16 24 32}"

export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1

export SGLANG_KIMI32_EXPERTS_IMPL="hcu_sglang.models.kimi_k32_flash.megamoe_experts:KimiMegaMoEExperts"
export KIMI_MEGAMOE_MAX_CAP="${KIMI_MEGAMOE_MAX_CAP:-64}"
export KIMI_MEGAMOE_PREFILL_CAP="${KIMI_MEGAMOE_PREFILL_CAP:-4096}"
export KIMI_MEGAMOE_TUNED_POLICY="${KIMI_MEGAMOE_TUNED_POLICY:-1}"
export KIMI_MEGAMOE_PEER_MEMORY="${KIMI_MEGAMOE_PEER_MEMORY:-ipc}"
export HUMMING_OPT2048="${HUMMING_OPT2048:-1}"

export SGLANG_USE_INT4_W4A8=1
export SGLANG_USE_LIGHTOP_W4A8_MARLIN_MOE=0
export SGLANG_W4A8_TPMOE_BACKEND=triton
export SGLANG_W4A8_TPMOE_FUSED_ACT_QUANT=1
export SGLANG_KDA_USE_HCU_OP=1
export HCU_K32_NATIVE_FLASHKDA="${HCU_K32_NATIVE_FLASHKDA:-1}"
export SGLANG_OPT_USE_JIT_KERNEL_FUSED_TOPK=0
export SGLANG_KDA_USE_CAUSAL_CONV1D_HCU="${KDA_CONV_HCU:-false}"

export SGLANG_HCU_SHARED_KV=1
export HCU_KIMI32_FUSED_RMS_NORM_GATED=1
export SGLANG_HCU_MQA_SHARED_KV_HIP=1
export SGLANG_HCU_MQA_SHARED_KV_DECODE=1
export MQA_W15=1
export MQA_NATIVE_PS64=1

export K32_DENSE_HIP="${K32_DENSE_HIP:-fused}"
export K32_DENSE_HIP_BF16="${K32_DENSE_HIP_BF16:-1}"
export K32_W20_FUSIONS=1
export K32_W20_ATTN_RES=1
export K32_W20_ATTN_RES_FUSED_ADD=1
export K32_W20_ATTN_RES_I8=1
export K32_W20_ROUTER=1
export K32_W20_ROUTER_MMAC=1
export K32_W20_NORM_QUANT=1

export K32_V3_FUSED_RES_ADD=1
export K32_V3_KDA_ZERO_CAT=1
export K32_V3_FA_PERM_Q=1
export K32_V3_FA_BIAS_FUSE=1
export K32_W17B_GATHER_DOWN=1
export K32_V3_KDA_CORE_FB=1
export K32_V3_ADAPTIVE_CTAS=0
export K32_HOST_GAP_OPT=1

export HSA_FORCE_FINE_GRAIN_PCIE="${HSA_FORCE_FINE_GRAIN_PCIE:-1}"
export HSA_USERPTR_FOR_PAGED_MEM="${HSA_USERPTR_FOR_PAGED_MEM:-0}"
export HSA_KERNARG_POOL_SIZE="${HSA_KERNARG_POOL_SIZE:-8388608}"
export ROC_AQL_QUEUE_SIZE="${ROC_AQL_QUEUE_SIZE:-131072}"
export HIP_KERNEL_BATCH_CEILING="${HIP_KERNEL_BATCH_CEILING:-100}"
export ACCUMULATE_DISPATCH_PROFILE_LEVEL="${ACCUMULATE_DISPATCH_PROFILE_LEVEL:-0}"
export HIP_BUFFER_EXTRA_SIZE="${HIP_BUFFER_EXTRA_SIZE:-0}"
export HIP_GRAPH_USE_CMD_CACHE="${HIP_GRAPH_USE_CMD_CACHE:-1}"
export SGLANG_NCCL_ALL_GATHER_IN_OVERLAP_SCHEDULER_SYNC_BATCH=0
export SGLANG_USE_AITER=0
export SGLANG_USE_AITER_AG=0
export SGLANG_ROCM_USE_AITER_MOE=0
export SGLANG_OPT_SWIGLU_CLAMP_FUSION=false

ARGS=(
  --model-path "$MODEL_PATH"
  --host "$HOST"
  --port "$PORT"
  --dtype bfloat16
  --quantization slimquant_w4a8_marlin
  --tp-size 8
  --attn-dp-size 8
  --ep-size 8
  --moe-a2a-backend none
  --context-length "$CONTEXT_LEN"
  --chunked-prefill-size "$CHUNKED_PREFILL_SIZE"
  --page-size 64
  --trust-remote-code
  --mem-fraction-static "$MEM_FRACTION"
  --disable-radix-cache
  --disable-prefill-cuda-graph
  --disable-custom-all-reduce
  --enable-single-batch-overlap
  --cuda-graph-max-bs-decode "$CUDA_GRAPH_MAX_BS"
  --reasoning-parser kimi_k3
  --tool-call-parser kimi_k3
)

if [ -n "$CUDA_GRAPH_BS_DECODE" ]; then
  # shellcheck disable=SC2206
  BS_ARR=($CUDA_GRAPH_BS_DECODE)
  ARGS+=(--cuda-graph-bs-decode "${BS_ARR[@]}")
fi

if [ "$FAKE_PREFILL" = "1" ]; then
  ARGS+=(
    --disaggregation-mode decode
    --disaggregation-transfer-backend fake
  )
fi

if [ -n "${K32_EPLB_PATH:-}" ]; then
  export K32_EPLB_PATH
fi

exec python3 -m sglang.launch_server "${ARGS[@]}" "$@"
