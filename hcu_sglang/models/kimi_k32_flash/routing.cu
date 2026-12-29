#include <hip/hip_runtime.h>

template <bool FromLogits>
__global__ void k32_select16(const float *__restrict__ ranking, const float *__restrict__ scores,
                             int *__restrict__ ids, float *__restrict__ weights) {
    int row = blockIdx.x * 4 + threadIdx.x / 64;
    int lane = threadIdx.x % 64;
    float data[9], weight = 0.f;
    int selected = 0;
#pragma unroll
    for (int i = 0; i < 9; i++)
        data[i] = ranking[row * 576 + i * 64 + lane];
#pragma unroll 4
    for (int pos = 0; pos < 16; pos++) {
        float m = data[0];
#pragma unroll
        for (int i = 1; i < 9; i++)
            m = fmaxf(m, data[i]);
#pragma unroll
        for (int i = 32; i; i >>= 1)
            m = fmaxf(m, __shfl_xor(m, i, 64));
        int index = 1024;
#pragma unroll
        for (int i = 8; i >= 0; i--)
            index = data[i] == m ? i * 64 + lane : index;
#pragma unroll
        for (int i = 32; i; i >>= 1)
            index = min(index, __shfl_xor(index, i, 64));
#pragma unroll
        for (int i = 0; i < 9; i++)
            data[i] = index == i * 64 + lane ? -INFINITY : data[i];
        if (lane == pos)
            selected = index < 576 ? index : 0;
    }
    if (lane < 16) {
        ids[16 * row + lane] = selected;
        weight = scores[row * 576 + selected];
        if constexpr (FromLogits)
            weight = 1.f / (1.f + expf(-weight));
        float total = weight;
#pragma unroll
        for (int i = 8; i; i >>= 1)
            total += __shfl_xor(total, i, 16);
        weights[16 * row + lane] = weight / fmaxf(1.e-20f, total);
    }
    return;
}

extern "C" int select16(void *stream, const float *r, const float *s, int *ids, float *w,
                        int rows, int from_logits) {
    if (rows % 4)
        return -1;
    if (from_logits)
        k32_select16<true><<<rows / 4, 256, 0, (hipStream_t)stream>>>(r, s, ids, w);
    else
        k32_select16<false><<<rows / 4, 256, 0, (hipStream_t)stream>>>(r, s, ids, w);
    return hipGetLastError();
}

__global__ void k32_align_hist(const int *ids, int n, int *scratch, int *out, int cap) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int id = ids[i];
        if (unsigned(id) < 576)
            atomicAdd(scratch + id, 1);
    }
    if (i < cap)
        out[i] = n;
    return;
}

__global__ __launch_bounds__(1024) void k32_align_scan(int *scratch, int *exp, int *total, int bm) {
    __shared__ int p[1024];
    int i = threadIdx.x;
    int x = i < 576 ? (scratch[i] + bm - 1) / bm : 0;
    p[i] = x;
    __syncthreads();
#pragma unroll
    for (int j = 1; j < 1024; j *= 2) {
        int a = i >= j ? p[i - j] : 0;
        __syncthreads();
        p[i] += a;
        __syncthreads();
    }
    if (i < 576) {
        int start = p[i] - x;
        scratch[i] = start * bm;
        if (i == 575)
            *total = p[i] * bm;
        for (int j = start; j < p[i]; j++)
            exp[j] = i;
    }
    return;
}

__global__ void k32_align_scatter(const int *ids, int n, int *scratch, int *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int id = ids[i];
        if (unsigned(id) < 576)
            out[atomicAdd(scratch + id, 1)] = i;
    }
    return;
}

extern "C" int align576(void *stream, const int *ids, int *scratch, int *out, int *exp, int *total,
                        int n, int bm) {
    auto s = (hipStream_t)stream;
    int cap = n + 576 * (bm - 1);
    k32_align_hist<<<(cap + 255) / 256, 256, 0, s>>>(ids, n, scratch, out, cap);
    k32_align_scan<<<1, 1024, 0, s>>>(scratch, exp, total, bm);
    k32_align_scatter<<<(n + 255) / 256, 256, 0, s>>>(ids, n, scratch, out);
    return hipGetLastError();
}
