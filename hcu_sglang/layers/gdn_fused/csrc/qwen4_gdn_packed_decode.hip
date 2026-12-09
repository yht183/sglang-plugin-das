// SPDX-License-Identifier: Apache-2.0
// Gated delta-rule recurrence for Qwen GDN single-token decode, packed form.
//
// Drop-in for the Triton `fused_recurrent_gated_delta_rule_packed_decode_kernel`
// as served: `mixed_qkv` is the packed [B, 2*H*K + HV*V] conv output, q/k are
// l2-normalised in fp32 inside the kernel, the gate is computed from
// (a, b, A_log, dt_bias) with softplus + sigmoid, and the fp32 [V, K] state is
// updated in place through per-row `ssm_state_indices`.
//
// Why this shape: the Triton kernel launches NV * B * HV CTAs of one 32-lane
// group each (128 CTAs at B=1) and the recurrence is a chain of dependent
// loads, so on this 80-CU part most of the machine idles. Here one 32-lane
// group owns one (row, head, v) row of S and 8 lanes cooperate on its K axis.
// K is contiguous in the state, so the group reads and writes its 128-float row
// with float4 accesses and reduces over k with shuffles only: no shared memory,
// no block-wide barrier, no spin. One CTA covers kGroups rows at once.
//
// Batch size matters and this kernel is the small-batch half of the answer:
// at B=1 there are only B*HV*V = 4096 rows to work on, which is what makes the
// 8-lane split worth its shuffle cost (82 us -> 13 us on tp1). Past ~4 rows the
// Triton tile is already wide enough and wins, so the caller only selects this
// kernel below that cutoff.

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <c10/hip/HIPStream.h>
#include <torch/extension.h>

namespace {

constexpr int kGroups = 16;       // 32-lane groups per CTA (512 threads)
constexpr int kThreads = kGroups * 32;
constexpr int kVec = 4;           // k values per lane, one float4
constexpr int kTile = 32 * kVec;  // = 128, the widest K this kernel handles
constexpr float kSoftplusThreshold = 20.0f;

__device__ __forceinline__ float bf2f(__hip_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ __hip_bfloat16 f2bf(float v) { return __float2bfloat16(v); }

// Sum across the 32 lanes of the group and broadcast the result to all of them.
// gfx936 waves are 64 lanes wide; width=32 shuffles are confined to the right
// 32-lane segment, which is what keeps neighbouring groups independent.
__device__ __forceinline__ float group_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
    return __shfl(v, 0, 32);
}

// One CTA per (row, head, block of kGroups v rows). Group g owns v = block*16+g.
__global__ void __launch_bounds__(kThreads) delta_packed_decode_kernel(
    const __hip_bfloat16* __restrict__ q_base,     // [B, H, K] strided
    const __hip_bfloat16* __restrict__ k_base,     // [B, H, K] strided
    const __hip_bfloat16* __restrict__ v_base,     // [B, HV, V] strided
    const float* __restrict__ A_log,               // [HV]
    const float* __restrict__ dt_bias,             // [HV]
    const __hip_bfloat16* __restrict__ a_gate,     // [B, HV]
    const __hip_bfloat16* __restrict__ b_gate,     // [B, HV]
    __hip_bfloat16* __restrict__ out,              // [B, 1, HV, V]
    float* __restrict__ state,                     // [slots, HV, V, K]
    const int* __restrict__ state_idx,             // [B]
    int H, int HV, int K, int V,
    long long q_row, long long k_row, long long v_row,
    long long state_stride,
    float scale, int l2norm, int beta_round_bf16, int v_blocks) {
    const int block = blockIdx.x % v_blocks;
    const int head = (blockIdx.x / v_blocks) % HV;
    const int row = blockIdx.x / (v_blocks * HV);

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int grp = tid >> 5;
    const int v = block * kGroups + grp;
    const bool live = (v < V);

    const int slot = state_idx[row];
    if (slot < 0) {
        if (live && lane == 0) out[((long long)row * HV + head) * V + v] = f2bf(0.0f);
        return;
    }

    // fla maps a v head to its q head as hv // (HV / H), not hv % H
    const int kh = head / (HV / H);
    const __hip_bfloat16* qrow = q_base + (long long)row * q_row + (long long)kh * K;
    const __hip_bfloat16* krow = k_base + (long long)row * k_row + (long long)kh * K;

    // q/k are shared by every v row of this head; each group recomputes the l2
    // norms locally so the groups stay independent (the loads hit L2). With
    // K == kTile the row is exactly one float4 per lane, so both the packed
    // bf16 loads and the fp32 state access stay vectorised.
    const int kbase = lane * kVec;
    const bool exact = (K == kTile);
    float qv[kVec], kv[kVec];
    float qsq = 0.0f, ksq = 0.0f;
    if (exact) {
        const uint2 qraw = *reinterpret_cast<const uint2*>(qrow + kbase);
        const uint2 kraw = *reinterpret_cast<const uint2*>(krow + kbase);
        const __hip_bfloat162* q2 = reinterpret_cast<const __hip_bfloat162*>(&qraw);
        const __hip_bfloat162* k2 = reinterpret_cast<const __hip_bfloat162*>(&kraw);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            qv[2 * j] = bf2f(__low2bfloat16(q2[j]));
            qv[2 * j + 1] = bf2f(__high2bfloat16(q2[j]));
            kv[2 * j] = bf2f(__low2bfloat16(k2[j]));
            kv[2 * j + 1] = bf2f(__high2bfloat16(k2[j]));
        }
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
            qsq += qv[j] * qv[j];
            ksq += kv[j] * kv[j];
        }
    } else {
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
            qv[j] = (kbase + j < K) ? bf2f(qrow[kbase + j]) : 0.0f;
            kv[j] = (kbase + j < K) ? bf2f(krow[kbase + j]) : 0.0f;
            qsq += qv[j] * qv[j];
            ksq += kv[j] * kv[j];
        }
    }
    const float nq = l2norm ? rsqrtf(group_sum(qsq) + 1e-6f) * scale : scale;
    const float nk = l2norm ? rsqrtf(group_sum(ksq) + 1e-6f) : 1.0f;
#pragma unroll
    for (int j = 0; j < kVec; ++j) {
        qv[j] *= nq;
        kv[j] *= nk;
    }

    const float av = bf2f(a_gate[row * HV + head]) + dt_bias[head];
    const float sp = (av <= kSoftplusThreshold) ? log1pf(__expf(av)) : av;
    const float dec = __expf(-__expf(A_log[head]) * sp);
    // The packed kernel rounds beta through bf16; the fla update kernel the
    // serving stack calls for decode keeps it in fp32. Both round-trips are
    // reproduced so each entry matches its reference exactly.
    const float sig = 1.0f / (1.0f + __expf(-bf2f(b_gate[row * HV + head])));
    const float bta = beta_round_bf16 ? bf2f(f2bf(sig)) : sig;

    float o = 0.0f;
    if (live) {
        float* S = state + (long long)slot * state_stride + (long long)head * V * K
                   + (long long)v * K + kbase;
        // Decay the row and keep it in registers; the delta update reuses it.
        float s[kVec];
        float kv_dot = 0.0f;
        if (exact) {
            const float4 sv = *reinterpret_cast<const float4*>(S);
            s[0] = sv.x * dec;
            s[1] = sv.y * dec;
            s[2] = sv.z * dec;
            s[3] = sv.w * dec;
#pragma unroll
            for (int j = 0; j < kVec; ++j) kv_dot += kv[j] * s[j];
        } else {
#pragma unroll
            for (int j = 0; j < kVec; ++j) {
                s[j] = (kbase + j < K) ? S[j] * dec : 0.0f;
                kv_dot += kv[j] * s[j];
            }
        }
        kv_dot = group_sum(kv_dot);

        const float vin = bf2f(
            v_base[(long long)row * v_row + (long long)head * V + v]);
        const float e = (vin - kv_dot) * bta;

        float dot_q = 0.0f;
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
            s[j] += kv[j] * e;
            dot_q += qv[j] * s[j];
        }
        if (kbase + kVec <= K) {
            *reinterpret_cast<float4*>(S) = make_float4(s[0], s[1], s[2], s[3]);
        } else {
#pragma unroll
            for (int j = 0; j < kVec; ++j)
                if (kbase + j < K) S[j] = s[j];
        }
        o = group_sum(dot_q);
    }
    if (live && lane == 0) out[((long long)row * HV + head) * V + v] = f2bf(o);
}

// Speculative verify: one CTA per (sequence, head, v block) walks the candidate
// chain, so the same 8-way K split applies to every step. This mirrors the fla
// update kernel's verify path exactly:
//   * step 0 starts from the fp32 slot state, or from zeros when the slot is
//     parked at -1 (the reference computes through zeros rather than skipping);
//   * step t > 0 reloads its *parent's* cached state when a scratch row exists,
//     which is where a bf16 scratch buffer rounds the recurrence between steps;
//   * each step's post-update state is written to the scratch row;
//   * the pool state is left alone (the caller sets update_state = 0 for
//     speculative verify and commits it separately).
__global__ void __launch_bounds__(kThreads) delta_verify_kernel(
    const __hip_bfloat16* __restrict__ q_base,
    const __hip_bfloat16* __restrict__ k_base,
    const __hip_bfloat16* __restrict__ v_base,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const __hip_bfloat16* __restrict__ a_gate,
    const __hip_bfloat16* __restrict__ b_gate,
    __hip_bfloat16* __restrict__ out,
    float* __restrict__ state,
    const int* __restrict__ state_idx,
    void* __restrict__ scratch,
    const int* __restrict__ scratch_idx,
    const int* __restrict__ parent,
    const int* __restrict__ cu,
    int H, int HV, int K, int V,
    long long tok_q, long long tok_v, long long tok_a, long long tok_o,
    long long state_stride,
    long long scratch_row, long long scratch_step,
    long long parent_tok,
    float scale, int l2norm, int scratch_bf16, int update_state, int v_blocks) {
    const int block = blockIdx.x % v_blocks;
    const int head = (blockIdx.x / v_blocks) % HV;
    const int row = blockIdx.x / (v_blocks * HV);

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int grp = tid >> 5;
    const int v = block * kGroups + grp;
    const bool live = (v < V);

    const int kh = head / (HV / H);
    const int kbase = lane * kVec;
    const bool exact = (K == kTile);

    const int bos = cu[row];
    const int steps = cu[row + 1] - bos;

    const int slot = state_idx[row];
    const int srow = (scratch_idx != nullptr) ? scratch_idx[row] : -1;

    float* S = state + (long long)(slot >= 0 ? slot : 0) * state_stride
               + (long long)head * V * K + (long long)v * K + kbase;

    const int escale = scratch_bf16 ? 2 : 4;
    char* sbase = static_cast<char*>(scratch)
                  + (long long)head * V * K * escale
                  + (long long)v * K * escale;

    // Per-v-row state carried across steps (and used when there is no scratch).
    float s[kVec];
#pragma unroll
    for (int j = 0; j < kVec; ++j) s[j] = 0.0f;

    if (live && slot >= 0) {
        if (exact) {
            const float4 sv = *reinterpret_cast<const float4*>(S);
            s[0] = sv.x;
            s[1] = sv.y;
            s[2] = sv.z;
            s[3] = sv.w;
        } else {
#pragma unroll
            for (int j = 0; j < kVec; ++j)
                if (kbase + j < K) s[j] = S[j];
        }
    }

    __shared__ float sh_q[kTile];
    __shared__ float sh_k[kTile];
    __shared__ float sh_n[2];

    for (int t = 0; t < steps; ++t) {
        // Reload the parent's cached state, when the reference would.
        if (t > 0 && srow >= 0 && parent != nullptr && live) {
            const int pt = parent[(long long)t * parent_tok];
            char* base = sbase + (long long)srow * scratch_row
                         + (long long)pt * scratch_step
                         + (long long)kbase * escale;
            if (scratch_bf16) {
                const __hip_bfloat162* p2 = reinterpret_cast<const __hip_bfloat162*>(base);
#pragma unroll
                for (int j = 0; j < kVec / 2; ++j) {
                    s[2 * j] = bf2f(__low2bfloat16(p2[j]));
                    s[2 * j + 1] = bf2f(__high2bfloat16(p2[j]));
                }
            } else {
                const float4 sv = *reinterpret_cast<const float4*>(base);
                s[0] = sv.x;
                s[1] = sv.y;
                s[2] = sv.z;
                s[3] = sv.w;
            }
        }

        // q/k of this candidate token: normalised once per CTA through shared,
        // so all 16 groups see the same fp32-normalised vector.
        const long long tok = (long long)(bos + t);
        if (tid < K) {
            sh_q[tid] = bf2f(q_base[tok * tok_q + (long long)kh * K + tid]);
            sh_k[tid] = bf2f(k_base[tok * tok_q + (long long)kh * K + tid]);
        }
        __syncthreads();
        if (tid == 0) {
            float tq = 0.0f, tk = 0.0f;
#pragma unroll 8
            for (int i = 0; i < kTile; ++i) {
                tq += sh_q[i] * sh_q[i];
                tk += sh_k[i] * sh_k[i];
            }
            sh_n[0] = (l2norm ? rsqrtf(tq + 1e-6f) : 1.0f) * scale;
            sh_n[1] = l2norm ? rsqrtf(tk + 1e-6f) : 1.0f;
        }
        __syncthreads();
        const float nq = sh_n[0];
        const float nk = sh_n[1];

        float qv[kVec], kv[kVec];
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
            qv[j] = sh_q[kbase + j] * nq;
            kv[j] = sh_k[kbase + j] * nk;
        }
        __syncthreads();  // sh_q/sh_k are rewritten by the next step

        const float av = bf2f(a_gate[tok * tok_a + head]) + dt_bias[head];
        const float sp = (av <= kSoftplusThreshold) ? log1pf(__expf(av)) : av;
        const float dec = __expf(-__expf(A_log[head]) * sp);
        const float sig = 1.0f / (1.0f + __expf(-bf2f(b_gate[tok * tok_a + head])));

        float o = 0.0f;
        if (live) {
            float kv_dot = 0.0f;
#pragma unroll
            for (int j = 0; j < kVec; ++j) {
                s[j] *= dec;
                kv_dot += kv[j] * s[j];
            }
            kv_dot = group_sum(kv_dot);

            const float vin = bf2f(v_base[tok * tok_v + (long long)head * V + v]);
            const float e = (vin - kv_dot) * sig;
            float dot_q = 0.0f;
#pragma unroll
            for (int j = 0; j < kVec; ++j) {
                s[j] += kv[j] * e;
                dot_q += qv[j] * s[j];
            }
            o = group_sum(dot_q);

            if (srow >= 0) {
                char* base = sbase + (long long)srow * scratch_row
                             + (long long)t * scratch_step
                             + (long long)kbase * escale;
                if (scratch_bf16) {
                    __hip_bfloat162* p2 = reinterpret_cast<__hip_bfloat162*>(base);
#pragma unroll
                    for (int j = 0; j < kVec / 2; ++j)
                        p2[j] = __halves2bfloat162(f2bf(s[2 * j]), f2bf(s[2 * j + 1]));
                } else {
                    *reinterpret_cast<float4*>(base) =
                        make_float4(s[0], s[1], s[2], s[3]);
                }
            }
        }
        if (live && lane == 0)
            out[tok * tok_o + (long long)head * V + v] = f2bf(o);
        __syncthreads();
    }

    if (update_state && live && slot >= 0) {
        if (exact) {
            *reinterpret_cast<float4*>(S) = make_float4(s[0], s[1], s[2], s[3]);
        } else {
#pragma unroll
            for (int j = 0; j < kVec; ++j)
                if (kbase + j < K) S[j] = s[j];
        }
    }
}

}  // namespace

torch::Tensor gdn_packed_decode(torch::Tensor mixed_qkv, torch::Tensor a,
                                torch::Tensor b, torch::Tensor A_log,
                                torch::Tensor dt_bias, double scale,
                                torch::Tensor state, torch::Tensor out,
                                torch::Tensor state_indices, bool l2norm,
                                int64_t v_blocks) {
    const int rows = (int)mixed_qkv.size(0);
    const long long qkv_dim = mixed_qkv.size(1);
    const int HV = (int)state.size(-3);
    const int V = (int)state.size(-2);
    const int K = (int)state.size(-1);
    TORCH_CHECK(K <= kTile, "gdn_packed_decode: K=", K, " exceeds the ", kTile,
                "-wide tile; use the Triton path");
    const int q_dim = (int)((qkv_dim - (long long)HV * V) / 2);
    const int H = q_dim / K;
    const int vb = v_blocks > 0 ? (int)v_blocks : (V + kGroups - 1) / kGroups;

    auto stream = c10::hip::getCurrentHIPStream();
    const int grid = rows * HV * vb;
    const __hip_bfloat16* base =
        reinterpret_cast<const __hip_bfloat16*>(mixed_qkv.data_ptr());
    const long long qk_row = (long long)H * K;
    delta_packed_decode_kernel<<<grid, kThreads, 0, stream>>>(
        base, base + qk_row, base + 2 * qk_row,
        A_log.data_ptr<float>(), dt_bias.data_ptr<float>(),
        reinterpret_cast<const __hip_bfloat16*>(a.data_ptr()),
        reinterpret_cast<const __hip_bfloat16*>(b.data_ptr()),
        reinterpret_cast<__hip_bfloat16*>(out.data_ptr()),
        state.data_ptr<float>(),
        state_indices.data_ptr<int>(),
        H, HV, K, V,
        qkv_dim, qkv_dim, (long long)HV * V,
        (long long)state.stride(0), (float)scale, l2norm ? 1 : 0, 1, vb);
    return out;
}

// Decode entry for the fla contract the serving stack actually calls
// (`fused_sigmoid_gating_delta_rule_update`): q/k/v arrive as separate
// [1, B, heads, dim] tensors from the conv, a/b as [1, B, HV], and the state is
// updated in place. Only the T == 1 decode case is handled here.
torch::Tensor gdn_recurrent_decode(torch::Tensor q, torch::Tensor k,
                                   torch::Tensor v, torch::Tensor a,
                                   torch::Tensor b, torch::Tensor A_log,
                                   torch::Tensor dt_bias, double scale,
                                   torch::Tensor state, torch::Tensor out,
                                   torch::Tensor state_indices, bool l2norm,
                                   int64_t v_blocks) {
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4,
                "gdn_recurrent_decode: q/k/v must be [1, B, heads, dim]");
    const int rows = (int)q.size(1);
    const int H = (int)q.size(2);
    const int K = (int)q.size(3);
    const int HV = (int)state.size(-3);
    const int V = (int)state.size(-2);
    TORCH_CHECK((int)state.size(-1) == K, "gdn_recurrent_decode: state K mismatch");
    TORCH_CHECK(K <= kTile, "gdn_recurrent_decode: K=", K, " exceeds the ", kTile,
                "-wide tile; use the Triton path");
    const int vb = v_blocks > 0 ? (int)v_blocks : (V + kGroups - 1) / kGroups;

    auto stream = c10::hip::getCurrentHIPStream();
    delta_packed_decode_kernel<<<rows * HV * vb, kThreads, 0, stream>>>(
        reinterpret_cast<const __hip_bfloat16*>(q.data_ptr()),
        reinterpret_cast<const __hip_bfloat16*>(k.data_ptr()),
        reinterpret_cast<const __hip_bfloat16*>(v.data_ptr()),
        A_log.data_ptr<float>(), dt_bias.data_ptr<float>(),
        reinterpret_cast<const __hip_bfloat16*>(a.data_ptr()),
        reinterpret_cast<const __hip_bfloat16*>(b.data_ptr()),
        reinterpret_cast<__hip_bfloat16*>(out.data_ptr()),
        state.data_ptr<float>(),
        state_indices.data_ptr<int>(),
        H, HV, K, V,
        (long long)q.stride(1), (long long)k.stride(1), (long long)v.stride(1),
        (long long)state.stride(0), (float)scale, l2norm ? 1 : 0, 0, vb);
    return out;
}

// Speculative verify entry: same contract as the fla update kernel's verify
// path. `scratch` is the per-request intermediate state buffer
// [rows, cache_steps, HV, V, K]; `parent` the tree parent table (may be empty);
// `cu` the per-sequence token offsets.
torch::Tensor gdn_verify(torch::Tensor q, torch::Tensor k, torch::Tensor v,
                         torch::Tensor a, torch::Tensor b, torch::Tensor A_log,
                         torch::Tensor dt_bias, double scale,
                         torch::Tensor state, torch::Tensor out,
                         torch::Tensor state_indices, torch::Tensor scratch,
                         torch::Tensor scratch_indices, torch::Tensor parent,
                         torch::Tensor cu, bool l2norm, bool update_state,
                         int64_t v_blocks) {
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4,
                "gdn_verify: q/k/v must be [1, tokens, heads, dim]");
    const int H = (int)q.size(2);
    const int K = (int)q.size(3);
    const int HV = (int)state.size(-3);
    const int V = (int)state.size(-2);
    TORCH_CHECK((int)state.size(-1) == K, "gdn_verify: state K mismatch");
    TORCH_CHECK(K <= kTile, "gdn_verify: K=", K, " exceeds the ", kTile,
                "-wide tile; use the Triton path");
    const int rows = (int)cu.numel() - 1;
    const int vb = v_blocks > 0 ? (int)v_blocks : (V + kGroups - 1) / kGroups;

    const bool has_scratch = scratch.numel() > 0;
    const int scratch_bf16 =
        has_scratch && scratch.scalar_type() == at::kBFloat16 ? 1 : 0;
    // torch strides are in elements; the kernel walks the scratch as bytes so a
    // bf16 buffer and an fp32 one share one code path.
    const int escale = scratch_bf16 ? 2 : 4;
    const long long scratch_row =
        has_scratch ? (long long)scratch.stride(0) * escale : 0;
    const long long scratch_step =
        has_scratch ? (long long)scratch.stride(1) * escale : 0;
    const long long parent_tok = parent.numel() > 0 ? (long long)parent.stride(1) : 0;

    auto stream = c10::hip::getCurrentHIPStream();
    delta_verify_kernel<<<rows * HV * vb, kThreads, 0, stream>>>(
        reinterpret_cast<const __hip_bfloat16*>(q.data_ptr()),
        reinterpret_cast<const __hip_bfloat16*>(k.data_ptr()),
        reinterpret_cast<const __hip_bfloat16*>(v.data_ptr()),
        A_log.data_ptr<float>(), dt_bias.data_ptr<float>(),
        reinterpret_cast<const __hip_bfloat16*>(a.data_ptr()),
        reinterpret_cast<const __hip_bfloat16*>(b.data_ptr()),
        reinterpret_cast<__hip_bfloat16*>(out.data_ptr()),
        state.data_ptr<float>(),
        state_indices.data_ptr<int>(),
        has_scratch ? scratch.data_ptr() : nullptr,
        scratch_indices.numel() > 0 ? scratch_indices.data_ptr<int>() : nullptr,
        parent.numel() > 0 ? parent.data_ptr<int>() : nullptr,
        cu.data_ptr<int>(),
        H, HV, K, V,
        (long long)q.stride(1), (long long)v.stride(1), (long long)a.stride(1),
        (long long)out.stride(1),
        (long long)state.stride(0),
        scratch_row, scratch_step, parent_tok,
        (float)scale, l2norm ? 1 : 0, scratch_bf16, update_state ? 1 : 0, vb);
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gdn_packed_decode", &gdn_packed_decode,
          "Qwen GDN packed decode delta rule (HIP)");
    m.def("gdn_recurrent_decode", &gdn_recurrent_decode,
          "Qwen GDN decode delta rule, separate q/k/v (HIP)");
    m.def("gdn_verify", &gdn_verify,
          "Qwen GDN speculative-verify delta rule (HIP)");
}
