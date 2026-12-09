// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
//
// HIP equivalents of the three Triton kernels the Qwen4 GDN decode path runs,
// one for one, so each can be A/B'd against its Triton counterpart:
//
//   causal_conv1d_update(activation="silu")  -> conv1d_silu
//   fused_sigmoid_gating_delta_rule_update   -> sigmoid_gating_delta_rule
//   RMSNormGated + per-token int8 quantise   -> rmsnorm_gated_quant
//
// Qwen4-35B-A3B geometry: 16 key heads, 32 value heads (rep 2), head dim 128,
// 4 conv taps. The conv row is q|k|v = 16*128 + 16*128 + 32*128 = 8192.

#include <torch/extension.h>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

namespace qwen4_gdn_stages {

constexpr int kKeyHeads = 16;
constexpr int kValueHeads = 32;
constexpr int kHeadDim = 128;
constexpr int kTaps = 4;
constexpr int kConvDim = 2 * kKeyHeads * kHeadDim + kValueHeads * kHeadDim;  // 8192
constexpr int kThreads = 256;

__device__ __forceinline__ float bf2f(__hip_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ __hip_bfloat16 f2bf(float v) { return __float2bfloat16(v); }
__device__ __forceinline__ float silu_f(float v) { return v / (1.0f + __expf(-v)); }

// ---------------------------------------------------------------------------
// 1. conv1d_silu  ==  causal_conv1d_update(..., activation="silu")
//
// x          [conv_dim]      this decode token's q|k|v row
// w          [conv_dim, 4]   depthwise taps
// conv_state [4, conv_dim]   rows 0..2 history oldest-first, row 3 scratch;
//                            on return rows 0..2 hold the next window
// out        [conv_dim]      conv + SiLU
//
// The reference rounds every tap product to bf16 and accumulates in fp32 in tap
// order. That rounding is reproduced here (`f2bf(w * win)` before the add).

__global__ void conv1d_silu_kernel(const __hip_bfloat16* __restrict__ x,
                                   const __hip_bfloat16* __restrict__ w,
                                   __hip_bfloat16* __restrict__ conv_state,
                                   __hip_bfloat16* __restrict__ out,
                                   int conv_dim) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    conv_state[3 * conv_dim + c] = x[c];
    __syncthreads();
    float win[kTaps];
#pragma unroll
    for (int t = 0; t < kTaps; ++t) win[t] = bf2f(conv_state[t * conv_dim + c]);
    float acc = 0.0f;
#pragma unroll
    for (int t = 0; t < kTaps; ++t) {
        acc += bf2f(f2bf(bf2f(w[c * kTaps + t]) * win[t]));
    }
    out[c] = f2bf(silu_f(acc));
    __syncthreads();
#pragma unroll
    for (int t = 0; t < kTaps - 1; ++t) {
        conv_state[t * conv_dim + c] = conv_state[(t + 1) * conv_dim + c];
    }
}

// ---------------------------------------------------------------------------
// 2. sigmoid_gating_delta_rule  ==  fused_sigmoid_gating_delta_rule_update
//
// q       [H, K]      q for all key heads (l2-normed in kernel, as reference)
// k       [H, K]
// v       [HV, V]
// a, b    [HV]
// A_log, dt_bias  [HV]
// state   [HV, V, K]  fp32, updated in place
//
//   g    = -exp(A_log) * softplus(a + dt_bias)
//   beta = sigmoid(b)
//   S   *= exp(g);  kv = k . S;  e = (v - kv) * beta
//   S   += k (x) e;  out = q . S
//
// One workgroup per value head. A state slice is 128x128 fp32 = 64 KiB, i.e.
// the whole LDS on this device, so it is streamed: each thread owns a set of V
// columns and walks K for them.

__global__ void sigmoid_gating_delta_rule_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ k,
    const __hip_bfloat16* __restrict__ v,
    const __hip_bfloat16* __restrict__ a,
    const __hip_bfloat16* __restrict__ b,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ state,
    __hip_bfloat16* __restrict__ out,
    int key_heads,
    int value_heads,
    int head_dim,
    float q_scale,
    float softplus_beta,
    float softplus_threshold) {
    const int vh = blockIdx.x;
    const int tid = threadIdx.x;
    const int kh = vh % key_heads;

    __shared__ float sq[kHeadDim];
    __shared__ float sk[kHeadDim];
    __shared__ float skv[kHeadDim];
    __shared__ float red[kThreads];

    for (int i = tid; i < head_dim; i += blockDim.x) {
        sq[i] = bf2f(q[kh * head_dim + i]);
        sk[i] = bf2f(k[kh * head_dim + i]);
    }
    __syncthreads();

    // l2 norm of this head's q and k, in place in shared memory
    float lq = 0.0f, lk = 0.0f;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        lq += sq[i] * sq[i];
        lk += sk[i] * sk[i];
    }
    red[tid] = lq;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    const float nq = rsqrtf(red[0] + 1e-6f) * q_scale;
    __syncthreads();
    red[tid] = lk;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    const float nk = rsqrtf(red[0] + 1e-6f);
    __syncthreads();
    for (int i = tid; i < head_dim; i += blockDim.x) {
        sq[i] *= nq;
        sk[i] *= nk;
    }
    __syncthreads();

    const float av = bf2f(a[vh]);
    const float bv = bf2f(b[vh]);
    const float gx = av + dt_bias[vh];
    // softplus with the reference's threshold
    const float bx = softplus_beta * gx;
    const float sp = (bx > softplus_threshold)
                         ? gx
                         : log1pf(__expf(bx)) / softplus_beta;
    const float g = -__expf(A_log[vh]) * sp;
    const float beta = 1.0f / (1.0f + __expf(-bv));
    const float dec = __expf(g);

    // State layout follows the mamba pool: [K][V] with V contiguous, so the
    // inner walk over K is strided by head_dim.
    float* S = state + (size_t)vh * head_dim * head_dim;
    for (int j = tid; j < head_dim; j += blockDim.x) {
        float acc = 0.0f;
        for (int i = 0; i < head_dim; ++i) {
            const float s = S[i * head_dim + j] * dec;
            S[i * head_dim + j] = s;
            acc += sk[i] * s;
        }
        skv[j] = acc;
    }
    __syncthreads();
    for (int j = tid; j < head_dim; j += blockDim.x) {
        const float e = (bf2f(v[vh * head_dim + j]) - skv[j]) * beta;
        float acc = 0.0f;
        for (int i = 0; i < head_dim; ++i) {
            const float s = S[i * head_dim + j] + sk[i] * e;
            S[i * head_dim + j] = s;
            acc += sq[i] * s;
        }
        out[vh * head_dim + j] = f2bf(acc);
    }
}

// ---------------------------------------------------------------------------
// 3. rmsnorm_gated_quant  ==  RMSNormGated + per-token int8 quantise
//
//   y   = sigmoid(z) * w * x * rsqrt(mean(x^2) + eps)
//   q8  = round(y * 127 / max|y|),  scale = max|y| / 127
//
// One workgroup per value head, 128 values.

__global__ void rmsnorm_gated_quant_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ z,
    const __hip_bfloat16* __restrict__ w,
    __hip_bfloat16* __restrict__ out_bf,
    int8_t* __restrict__ out_i8,
    float* __restrict__ scale,
    int value_heads,
    int head_dim,
    float eps) {
    const int vh = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float red[kThreads];

    const __hip_bfloat16* xr = x + (size_t)vh * head_dim;
    const __hip_bfloat16* zr = z + (size_t)vh * head_dim;

    float ss = 0.0f;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        const float xv = bf2f(xr[i]);
        ss += xv * xv;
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
    __hip_bfloat16* orow = out_bf + (size_t)vh * head_dim;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        const float gate = 1.0f / (1.0f + __expf(-bf2f(zr[i])));
        // the reference rounds the gated value to bf16 before quantising
        const float y = bf2f(f2bf(gate * bf2f(w[i]) * (bf2f(xr[i]) * inv)));
        orow[i] = f2bf(y);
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
    int8_t* drow = out_i8 + (size_t)vh * head_dim;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        const float qv = roundf(bf2f(orow[i]) * mul);
        drow[i] = (int8_t)fminf(fmaxf(qv, -127.0f), 127.0f);
    }
}

}  // namespace qwen4_gdn_stages

// ---------------------------------------------------------------------------
// Host entry points

torch::Tensor gdn_conv1d_silu(torch::Tensor x, torch::Tensor w,
                              torch::Tensor conv_state) {
    using namespace qwen4_gdn_stages;
    const int conv_dim = static_cast<int>(x.numel());
    auto out = torch::empty_like(x);
    const int blocks = (conv_dim + kThreads - 1) / kThreads;
    conv1d_silu_kernel<<<blocks, kThreads>>>(
        reinterpret_cast<const __hip_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __hip_bfloat16*>(w.data_ptr()),
        reinterpret_cast<__hip_bfloat16*>(conv_state.data_ptr()),
        reinterpret_cast<__hip_bfloat16*>(out.data_ptr()), conv_dim);
    return out;
}

torch::Tensor gdn_sigmoid_gating_delta_rule(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor a, torch::Tensor b,
    torch::Tensor A_log, torch::Tensor dt_bias,
    torch::Tensor state, double q_scale,
    double softplus_beta, double softplus_threshold) {
    using namespace qwen4_gdn_stages;
    const int value_heads = static_cast<int>(v.numel()) / kHeadDim;
    auto out = torch::empty({value_heads, kHeadDim},
                            q.options().dtype(torch::kBFloat16));
    sigmoid_gating_delta_rule_kernel<<<value_heads, kThreads>>>(
        reinterpret_cast<const __hip_bfloat16*>(q.data_ptr()),
        reinterpret_cast<const __hip_bfloat16*>(k.data_ptr()),
        reinterpret_cast<const __hip_bfloat16*>(v.data_ptr()),
        reinterpret_cast<const __hip_bfloat16*>(a.data_ptr()),
        reinterpret_cast<const __hip_bfloat16*>(b.data_ptr()),
        A_log.data_ptr<float>(), dt_bias.data_ptr<float>(),
        state.data_ptr<float>(),
        reinterpret_cast<__hip_bfloat16*>(out.data_ptr()),
        kKeyHeads, value_heads, kHeadDim,
        static_cast<float>(q_scale), static_cast<float>(softplus_beta),
        static_cast<float>(softplus_threshold));
    return out;
}

std::vector<torch::Tensor> gdn_rmsnorm_gated_quant(
    torch::Tensor x, torch::Tensor z, torch::Tensor w, double eps) {
    using namespace qwen4_gdn_stages;
    const int value_heads = static_cast<int>(x.numel()) / kHeadDim;
    auto out_bf = torch::empty({value_heads, kHeadDim},
                               x.options().dtype(torch::kBFloat16));
    auto out_i8 = torch::empty({value_heads, kHeadDim},
                               x.options().dtype(torch::kChar));
    auto scale = torch::empty({value_heads},
                              x.options().dtype(torch::kFloat32));
    rmsnorm_gated_quant_kernel<<<value_heads, kThreads>>>(
        reinterpret_cast<const __hip_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __hip_bfloat16*>(z.data_ptr()),
        reinterpret_cast<const __hip_bfloat16*>(w.data_ptr()),
        reinterpret_cast<__hip_bfloat16*>(out_bf.data_ptr()),
        out_i8.data_ptr<int8_t>(), scale.data_ptr<float>(),
        value_heads, kHeadDim, static_cast<float>(eps));
    return {out_i8, scale, out_bf};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("conv1d_silu", &gdn_conv1d_silu, "conv1d(4 taps) + SiLU");
    m.def("sigmoid_gating_delta_rule", &gdn_sigmoid_gating_delta_rule,
          "sigmoid gating delta rule with in-kernel l2 norm");
    m.def("rmsnorm_gated_quant", &gdn_rmsnorm_gated_quant,
          "gated RMS norm + per-token int8 quantise");
}
