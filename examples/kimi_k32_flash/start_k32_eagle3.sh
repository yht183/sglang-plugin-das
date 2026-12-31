#!/usr/bin/env bash
# Single node, 8 gfx936 HCUs. Run in the foreground after wheel installation.
set -euo pipefail
MODEL_DIR=${MODEL_DIR:-/public/share/rogon_admin/yyn/k32-flash-w4a8-v2}
DRAFT_DIR=${DRAFT_DIR:-/public/share/rogon_admin/yyn/k32-flash-draft-w8a8}
for dir in "$MODEL_DIR" "$DRAFT_DIR"; do
    [[ -r "$dir/config.json" ]] || { echo "Missing $dir/config.json" >&2; exit 1; }
done
# Use Triton verify for concurrent requests. Never simulate speculative acceptance.
exec env -u PYTHONPATH -u FAKE_PREFILL -u SGLANG_SIMULATE_ACC_LEN \
  PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 W30_STEP_PROFILE=0 \
  SGLANG_KIMI32_EXPERTS_IMPL="hcu_sglang.models.kimi_k32_flash.megamoe_experts:KimiMegaMoEExperts" \
  KIMI_MEGAMOE_MAX_CAP=64 KIMI_MEGAMOE_PREFILL_CAP=4096 KIMI_MEGAMOE_TUNED_POLICY=1 KIMI_MEGAMOE_PEER_MEMORY=ipc HUMMING_OPT2048=1 \
  SGLANG_USE_INT4_W4A8=1 SGLANG_USE_LIGHTOP_W4A8_MARLIN_MOE=0 SGLANG_W4A8_TPMOE_BACKEND=triton SGLANG_W4A8_TPMOE_FUSED_ACT_QUANT=1 \
  SGLANG_KDA_USE_HCU_OP=1 HCU_K32_NATIVE_FLASHKDA=1 SGLANG_OPT_USE_JIT_KERNEL_FUSED_TOPK=0 SGLANG_KDA_USE_CAUSAL_CONV1D_HCU=false \
  SGLANG_HCU_SHARED_KV=1 HCU_KIMI32_FUSED_RMS_NORM_GATED=1 \
  MQA_W15=0 SGLANG_HCU_MQA_SHARED_KV_HIP=0 SGLANG_HCU_MQA_SHARED_KV_DECODE=0 MQA_NATIVE_PS64=0 \
  K32_DENSE_HIP=off K32_W20_FUSIONS=0 K32_HOST_GAP_OPT=0 \
  K32_V3_FUSED_RES_ADD=0 K32_V3_KDA_ZERO_CAT=0 K32_V3_FA_PERM_Q=0 K32_V3_FA_BIAS_FUSE=0 K32_W17B_GATHER_DOWN=0 K32_V3_KDA_CORE_FB=0 K32_V3_ADAPTIVE_CTAS=0 \
  HSA_FORCE_FINE_GRAIN_PCIE=1 HSA_USERPTR_FOR_PAGED_MEM=0 HSA_KERNARG_POOL_SIZE=8388608 ROC_AQL_QUEUE_SIZE=131072 \
  HIP_KERNEL_BATCH_CEILING=100 ACCUMULATE_DISPATCH_PROFILE_LEVEL=0 HIP_BUFFER_EXTRA_SIZE=0 HIP_GRAPH_USE_CMD_CACHE=1 \
  SGLANG_NCCL_ALL_GATHER_IN_OVERLAP_SCHEDULER_SYNC_BATCH=0 SGLANG_USE_AITER=0 SGLANG_USE_AITER_AG=0 SGLANG_ROCM_USE_AITER_MOE=0 SGLANG_OPT_SWIGLU_CLAMP_FUSION=false \
  python3 -m sglang.launch_server \
    --model-path "$MODEL_DIR" \
    --speculative-algorithm EAGLE3 \
    --speculative-draft-model-path "$DRAFT_DIR" \
    --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
    --host "${HOST:-0.0.0.0}" --port "${PORT:-30100}" --dtype bfloat16 --quantization slimquant_w4a8_marlin \
    --tp-size 8 --attn-dp-size 8 --ep-size 8 --moe-a2a-backend none \
    --max-running-requests 64 --context-length 133120 --chunked-prefill-size 16384 --page-size 64 \
    --trust-remote-code --mem-fraction-static 0.86 \
    --disable-radix-cache --disable-prefill-cuda-graph --disable-custom-all-reduce \
    --cuda-graph-max-bs-decode 64 --cuda-graph-bs-decode 1 2 4 6 8 \
    --reasoning-parser kimi_k3 --tool-call-parser kimi_k3
