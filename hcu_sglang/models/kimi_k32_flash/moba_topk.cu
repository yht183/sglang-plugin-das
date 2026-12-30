#include <hip/hip_runtime.h>
namespace {
using U = unsigned;

template <int T> __device__ __forceinline__ U inclusive_scan(U x, U *scratch) {
    const int t = threadIdx.x, w = t >> 6, l = t & 63;
#pragma unroll
    for (int i = 1; i < 64; i *= 2) {
        U y = __shfl_up(x, i);
        if (l >= i)
            x += y;
    }
    if (l == 63)
        scratch[w] = x;
    __syncthreads();
    if (w == 0) {
        U a = l < T / 64 ? scratch[l] : 0;
#pragma unroll
        for (int i = 1; i < T / 64; i *= 2) {
            U y = __shfl_up(a, i);
            if (l >= i)
                a += y;
        }
        if (l < T / 64)
            scratch[l] = a;
    }
    __syncthreads();
    return x + (w ? scratch[w - 1] : 0);
}

template <int C, int T = 1024>
__global__ __launch_bounds__(T) void k32_moba_rank(const U *__restrict__ scores, int *__restrict__ out,
                                                   int n, int rows, int width, int start, int prefix) {
    constexpr int V = C / T, waves = C / 64;
    int t = threadIdx.x, b = blockIdx.x;
    int current = (prefix + start + b % rows) >> 2;
    int limit = current < n ? current : n;
    scores += b * n;
    out += ((b / rows) * width + start + b % rows) * 512;
    __shared__ U histogram[2048], scratch[16], selection[2];
    U keys[V];
    histogram[t] = histogram[t + 1024] = 0;
#pragma unroll
    for (int i = 0; i < V; i++) {
        int c = t + i * T;
        U u = c < limit ? scores[c] : 0;
        if ((u & 0x7fffffffu) > 0x7f800000u)
            u = 0x7fffffffu;
        keys[i] = c < limit ? (u ^ ((int(u) >> 31) | 0x80000000u)) : 0;
    }
    U base = 0, mask = 0, remaining = 511;
#pragma unroll
    for (int pass = 0; pass < 3; pass++) {
        constexpr int N = 2048;
        int shift = pass == 0 ? 21 : pass == 1 ? 10 : 0;
        int digit_mask = pass == 2 ? 1023 : 2047;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < V; i++) {
            U r = keys[i];
            if ((r & mask) == base)
                atomicAdd(&histogram[(r >> shift) & digit_mask], 1u);
        }
        __syncthreads();
        U h1 = histogram[N - 1 - t * 2], h2 = histogram[N - 2 - t * 2];
        U cumulative = inclusive_scan<T>(h1 + h2, scratch);
        if (cumulative >= remaining && cumulative - h1 - h2 < remaining) {
            U upper_bin = cumulative - h2 >= remaining;
            selection[0] = base | ((N - 2 - t * 2 + upper_bin) << shift);
            selection[1] = remaining - (cumulative - h2 - h1 * upper_bin);
        }
        histogram[t] = histogram[t + 1024] = 0;
        __syncthreads();
        base = selection[0];
        remaining = selection[1];
        mask = ~0u << shift;
    }
    const int lane = t & 63;
#pragma unroll
    for (int i = 0; i < V; i++) {
        U a = __popcll(__ballot(keys[i] > base)), e = __popcll(__ballot(keys[i] == base));
        if (!lane)
            histogram[(i * T + t) >> 6] = (e << 16) | a;
    }
    __syncthreads();
    U count = t < waves ? histogram[t] : 0;
    U offsets = inclusive_scan<T>(count, scratch) - count;
    if (t < waves)
        histogram[t] = offsets;
    if (!t)
        out[511] = current;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < V; i++) {
        U r = keys[i], p = histogram[(i * T + t) >> 6];
        unsigned long long earlier_lanes = (1ull << lane) - 1;
        U j = (p & 65535) + __popcll(__ballot(r > base) & earlier_lanes);
        U e = (p >> 16) + __popcll(__ballot(r == base) & earlier_lanes);
        if (r > base)
            out[j] = i * T + t;
        if (r == base && e < remaining)
            out[511 - remaining + e] = i * T + t;
    }
    return;
}
}

extern "C" int select511(void *stream, const U *x, int *out, int b, int w, int n, int rows, int start,
                         int p) {
    if (b < 1 || rows < 1 || start < 0 || start + rows > w || n < 4096 || n > 65535 || p < 2048 ||
        (p + w - 1) / 4 != n)
        return -1;
    if (n <= 16384)
        k32_moba_rank<16384><<<b * rows, 1024, 0, (hipStream_t)stream>>>(x, out, n, rows, w, start, p);
    else if (n <= 32768)
        k32_moba_rank<32768><<<b * rows, 1024, 0, (hipStream_t)stream>>>(x, out, n, rows, w, start, p);
    else
        k32_moba_rank<65536><<<b * rows, 1024, 0, (hipStream_t)stream>>>(x, out, n, rows, w, start, p);
    return hipGetLastError();
}
