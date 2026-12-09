// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
//
// Qwen4 GDN decode core: conv1d + SiLU + l2norm as one kernel, and the gated
// delta rule + gated RMS norm + int8 quantise as a second.
//
// The served Triton path issues four launches per GDN layer per decode step
// (conv1d, fused_gating_delta_rule, gated norm, per-token quant). These two
// kernels do the same work in two, and the second keeps the fp32 state in
// shared memory across the recurrence, the norm and the quantisation so the
// intermediate never round-trips through global memory.
//
// Qwen4-35B-A3B geometry: 16 key heads, 32 value heads (rep 2), head_dim 128,
// 4 conv taps. The conv row is q | k | v = 16*128 + 16*128 + 32*128 = 8192.

#include <torch/extension.h>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

namespace {

constexpr int kKeyHeads = 16;
constexpr int kValueHeads = 32;
constexpr int kHeadDim = 128;
constexpr int kTaps = 4;
// q | k | v: 16 key heads of 128 for q, the same for k, 32 value heads for v.
constexpr int kConvDim = 2 * kKeyHeads * kHeadDim + kValueHeads * kHeadDim;  // 8192
constexpr int kThreads = 256;

__device__ __forceinline__ float bf2f(__hip_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ __hip_bfloat16 f2bf(float v) { return __float2bfloat16(v); }
__device__ __forceinline__ float silu_f(float v) { return v / (1.0f + __expf(-v)); }

// ---------------------------------------------------------------------------
// Kernel 1: conv1d (4 taps, causal) + SiLU, then l2 norm of q and k in place.
//
// Grid: one workgroup per pair of heads (256 elements). A workgroup owns the
// whole 128-wide head it normalises, so the conv, the SiLU and the norm all
// happen inside one block with no cross-block hand-off.
//
// x          [conv_dim]      this token's q|k|v row
// wconv      [conv_dim, 4]   depthwise taps
// conv_state [4, conv_dim]   history rows 0..2 (oldest first); row 3 scratch.
//                            On return rows 0..2 hold the next window.
// proj       [conv_dim]      output

__global__ void conv_silu_qknorm_kernel(const __hip_bfloat16* __restrict__ x,
                                        const __hip_bfloat16* __restrict__ wconv,
                                        __hip_bfloat16* __restrict__ conv_state,
                                        __hip_bfloat16* __restrict__ proj,
                                        int conv_dim,
                                        int key_heads,
                                        int head_dim,
                                        float q_scale) {
    __shared__ float red[kThreads];
    const int tid = threadIdx.x;
    // This workgroup covers [base, base + kThreads) of the conv row.
    const int base = blockIdx.x * kThreads;

    for (int i = tid; i < kThreads && base + i < conv_dim; i += blockDim.x) {
        conv_state[3 * conv_dim + base + i] = x[base + i];
    }
    __syncthreads();

    for (int i = tid; i < kThreads && base + i < conv_dim; i += blockDim.x) {
        const int c = base + i;
        float acc = 0.0f;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const float w = bf2f(wconv[c * 4 + t]);
            const float v = bf2f(conv_state[t * conv_dim + c]);
            acc += bf2f(f2bf(w * v));
        }
        proj[c] = f2bf(silu_f(acc));
    }
    __syncthreads();

    // slide the window for this workgroup's slice (rows 0..2 <- rows 1..3)
    for (int i = tid; i < kThreads && base + i < conv_dim; i += blockDim.x) {
        const int c = base + i;
#pragma unroll
        for (int t = 0; t < 3; ++t) {
            conv_state[t * conv_dim + c] = conv_state[(t + 1) * conv_dim + c];
        }
    }
    __syncthreads();

    // l2 norm of each q head and each k head this workgroup owns, in place
    const int heads_per_block = kThreads / 128;   // 2 heads at 256 threads
    const int first_head = base / head_dim;
    for (int hi = 0; hi < heads_per_block; ++hi) {
        const int h = first_head + hi;
        if (h >= 2 * key_heads) break;             // v heads stay unnormalised
        const int off = h * head_dim;
        const float scale = (h < key_heads) ? q_scale : 1.0f;
        float acc = 0.0f;
        for (int i = tid; i < head_dim; i += blockDim.x) {
            const float v = bf2f(proj[off + i]);
            acc += v * v;
        }
        red[tid] = acc;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) red[tid] += red[tid + s];
            __syncthreads();
        }
        const float factor = rsqrtf(red[0] + 1e-6f) * scale;
        __syncthreads();
        for (int i = tid; i < head_dim; i += blockDim.x) {
            proj[off + i] = f2bf(bf2f(proj[off + i]) * factor);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: gated delta rule + gated RMS norm + per-token int8 quantise.
// One workgroup per value head; 128 threads, one per state column.
//
// proj    [conv_dim]              normalised q|k|v
// state   [value_heads, 128, 128] fp32, updated in place
// beta    [value_heads]           f32
// decay   [value_heads]           f32 = exp(g)
// out     [value_heads, 128]      bf16 gate-branch product buffer
// out_i8  [value_heads, 128]      int8 result
// scale   [value_heads]           f32 per-token scale
// z       [value_heads, 128]      bf16 gate branch
// norm_w  [128]                   bf16 gated-norm weight

__global__ void delta_gated_norm_quant_kernel(
    const __hip_bfloat16* __restrict__ proj,
    float* __restrict__ state,
    const float* __restrict__ beta,
    const float* __restrict__ decay,
    __hip_bfloat16* __restrict__ out,
    int8_t* __restrict__ out_i8,
    float* __restrict__ scale,
    const __hip_bfloat16* __restrict__ z,
    const __hip_bfloat16* __restrict__ norm_w,
    int key_heads,
    int value_heads,
    int head_dim,
    int conv_dim,
    float eps) {
    const int vh = blockIdx.x;
    const int tid = threadIdx.x;
    const int kh = vh % key_heads;

    const __hip_bfloat16* q = proj + kh * head_dim;
    const __hip_bfloat16* krow = proj + key_heads * head_dim + kh * head_dim;
    const __hip_bfloat16* vin = proj + 2 * key_heads * head_dim + vh * head_dim;

    const float bta = beta[vh];
    const float dec = decay[vh];

    float* S = state + (size_t)vh * head_dim * head_dim;
    __hip_bfloat16* row = out + (size_t)vh * head_dim;

    __shared__ float sq[kHeadDim];
    __shared__ float sk[kHeadDim];
    __shared__ float skv[kHeadDim];
    __shared__ float red[kThreads];

    for (int i = tid; i < head_dim; i += blockDim.x) {
        sq[i] = bf2f(q[i]);
        sk[i] = bf2f(krow[i]);
    }
    __syncthreads();

    // S *= dec, kv = k . S
    for (int v = tid; v < head_dim; v += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < head_dim; ++k) {
            const float s = S[k * head_dim + v] * dec;
            S[k * head_dim + v] = s;
            acc += sk[k] * s;
        }
        skv[v] = acc;
    }
    __syncthreads();

    // S += k (x) e, out = q . S
    for (int v = tid; v < head_dim; v += blockDim.x) {
        const float e = (bf2f(vin[v]) - skv[v]) * bta;
        float acc = 0.0f;
        for (int k = 0; k < head_dim; ++k) {
            const float s = S[k * head_dim + v] + sk[k] * e;
            S[k * head_dim + v] = s;
            acc += sq[k] * s;
        }
        row[v] = f2bf(acc);
    }
    __syncthreads();

    // gated RMS norm over this head's 128 values
    float ss = 0.0f;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        const float v = bf2f(row[i]);
        ss += v * v;
    }
    red[tid] = ss;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    const float inv = rsqrtf(red[0] / (float)head_dim + eps);
    __syncthreads();

    float local_max = 0.0f;
    const __hip_bfloat16* zrow = z + (size_t)vh * head_dim;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        const float xv = bf2f(row[i]);
        const float gate = 1.0f / (1.0f + __expf(-bf2f(zrow[i])));
        const float y = bf2f(f2bf(gate * bf2f(norm_w[i]) * (xv * inv)));
        row[i] = f2bf(y);
        local_max = fmaxf(local_max, fabsf(y));
    }
    red[tid] = local_max;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] = fmaxf(red[tid], red[tid + s]);
        __syncthreads();
    }
    const float amax = fmaxf(red[0], 1e-12f);
    if (tid == 0) scale[vh] = amax / 127.0f;
    __syncthreads();

    const float mul = 127.0f / amax;
    int8_t* dst = out_i8 + (size_t)vh * head_dim;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        float qv = roundf(bf2f(row[i]) * mul);
        qv = fminf(fmaxf(qv, -127.0f), 127.0f);
        dst[i] = (int8_t)qv;
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// Host entry points

torch::Tensor gdn_conv_silu_qknorm(torch::Tensor x,
                                   torch::Tensor wconv,
                                   torch::Tensor conv_state,
                                   double q_scale) {
    const int conv_dim = static_cast<int>(x.numel());
    auto proj = torch::empty_like(x);
    // One workgroup per kThreads elements: 32 blocks for the 8192-wide row.
    const int blocks = (conv_dim + kThreads - 1) / kThreads;
    conv_silu_qknorm_kernel<<<blocks, kThreads>>>(
        reinterpret_cast<const __hip_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __hip_bfloat16*>(wconv.data_ptr()),
        reinterpret_cast<__hip_bfloat16*>(conv_state.data_ptr()),
        reinterpret_cast<__hip_bfloat16*>(proj.data_ptr()),
        conv_dim, kKeyHeads, kHeadDim, static_cast<float>(q_scale));
    return proj;
}

std::vector<torch::Tensor> gdn_delta_gated_norm_quant(
    torch::Tensor proj,
    torch::Tensor state,
    torch::Tensor beta,
    torch::Tensor decay,
    torch::Tensor z,
    torch::Tensor norm_w,
    double eps) {
    const int value_heads = static_cast<int>(beta.numel());
    auto out = torch::empty({value_heads, kHeadDim},
                            proj.options().dtype(torch::kBFloat16));
    auto out_i8 = torch::empty({value_heads, kHeadDim},
                               proj.options().dtype(torch::kChar));
    auto scale = torch::empty({value_heads},
                              proj.options().dtype(torch::kFloat32));
    delta_gated_norm_quant_kernel<<<value_heads, kThreads>>>(
        reinterpret_cast<const __hip_bfloat16*>(proj.data_ptr()),
        state.data_ptr<float>(),
        beta.data_ptr<float>(),
        decay.data_ptr<float>(),
        reinterpret_cast<__hip_bfloat16*>(out.data_ptr()),
        out_i8.data_ptr<int8_t>(),
        scale.data_ptr<float>(),
        reinterpret_cast<const __hip_bfloat16*>(z.data_ptr()),
        reinterpret_cast<const __hip_bfloat16*>(norm_w.data_ptr()),
        kKeyHeads, value_heads, kHeadDim, kConvDim, static_cast<float>(eps));
    return {out_i8, scale, out};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gdn_conv_silu_qknorm", &gdn_conv_silu_qknorm,
          "conv1d + SiLU + l2norm(q,k)");
    m.def("gdn_delta_gated_norm_quant", &gdn_delta_gated_norm_quant,
          "gated delta rule + gated RMS norm + int8 quantise");
}
