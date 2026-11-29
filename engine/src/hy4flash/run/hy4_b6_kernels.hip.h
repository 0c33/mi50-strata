// hy4_b6_kernels.hip.h - raw-fp16 GEMV primitives for the B6 drafter (gfx906 fdot2).
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
namespace hy4 { namespace b6k {

__device__ __forceinline__ float dot2(unsigned a, unsigned b, float c) {
    __half2 ha, hb;
    __builtin_memcpy(&ha, &a, 4); __builtin_memcpy(&hb, &b, 4);
    return __builtin_amdgcn_fdot2(ha, hb, c, false);
}

// y[M][N] = X[M][K] * W[N][K]^T ; W and X are row-major fp16, Y is fp32.
// One CTA per (N-row, M) pair; 256 threads reduce K with fdot2 + wave64 xor tree.
__global__ void k_gemv16(const __half* __restrict__ W, const __half* __restrict__ X,
                         float* __restrict__ Y, int N, int K, int M) {
    const int row = blockIdx.x;
    const int m = blockIdx.y;
    if (row >= N || m >= M) return;
    const __half* w = W + (size_t)row * K;
    const __half* x = X + (size_t)m * K;
    float acc = 0.f;
    const int lane = threadIdx.x & 31;
    for (int k = lane * 2; k < K; k += 64) {
        unsigned wv = *(const unsigned*)(w + k);
        unsigned xv = *(const unsigned*)(x + k);
        acc = dot2(wv, xv, acc);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor(acc, o);
    if (lane == 0) Y[(size_t)m * N + row] = acc;
}

inline void gemv16(hipStream_t st, const __half* W, const __half* X, float* Y,
                   int N, int K, int M) {
    hipLaunchKernelGGL(k_gemv16, dim3(N, M), dim3(256), 0, st, W, X, Y, N, K, M);
}

// Batched variant: one CTA computes 8 output rows for one token; X is staged once in LDS.
__global__ void k_gemv16x8(const __half* __restrict__ W, const __half* __restrict__ X,
                           float* __restrict__ Y, int N, int K, int M) {
    const int m = blockIdx.y;
    if (m >= M) return;
    const int n0 = blockIdx.x * 8;
    if (n0 >= N) return;
    extern __shared__ uint4 sx[];
    const int n4 = K >> 3;
    for (int i = threadIdx.x; i < n4; i += 256) sx[i] = *(const uint4*)(X + (size_t)m * K + i * 8);
    __syncthreads();
    const int g = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = n0 + g;
    if (row >= N) return;
    const __half* w = W + (size_t)row * K;
    float acc = 0.f;
    const uint4* xv = sx;
    for (int k = lane * 2; k < K; k += 64) {
        unsigned wv = *(const unsigned*)(w + k);
        const uint4 q = xv[k >> 3];
        const unsigned* hp = (const unsigned*)(&q) + ((k >> 1) & 3);
        acc = dot2(wv, *hp, acc);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor(acc, o);
    if (lane == 0) Y[(size_t)m * N + row] = acc;
}

inline void gemv16x8(hipStream_t st, const __half* W, const __half* X, float* Y,
                     int N, int K, int M) {
    hipLaunchKernelGGL(k_gemv16x8, dim3((N + 7) / 8, M), dim3(256), (size_t)K * 2, st, W, X, Y, N, K, M);
}

}} // namespace hy4::b6k
