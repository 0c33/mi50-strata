// sk_gemv906.hip.h - gfx906 (wave64, no matrix cores, power-capped clocks) trunk GEMV for M = 1, bit-identical to k_gemv / gemv_body.
//
// Same arithmetic as gemv_body<FMT, 1, ...>: lane u of a 32-lane group owns weights 8u..8u+7 of every 256-weight super-block of its row, the
// super-blocks are accumulated in order (acc += eff * dot2-chain), then the same xor tree. What changes is only how the work is fed:
//   - the whole x vector (K <= 16384 halves, 32 KB) sits in LDS after ONE barrier (gemv_body: 2 barriers per 4096-wide chunk);
//   - the raw words of the next PF super-blocks are loaded before the current one is computed (bytes in flight to cover HBM latency);
//   - the q -> (1024 + q) half-pair patterns of S4 / S5 / S8 are built with byte permutes and a carry-free multiply spread of the high bits
//     (~18 VALU per super-block instead of ~34); the half values are identical, so the fp16 / fp32 results are too.
#pragma once
#include "skfast.hip.h"

namespace hy4 {
namespace skd {

// patterns 0x6400|q(2i) | (0x6400|q(2i+1)) << 16 of the 8 weights of this lane, from the raw words a / b of load_q_raw<FMT>
template <int FMT>
__device__ __forceinline__ void pat906(uint32_t a, uint32_t b, uint32_t (&pat)[4]) {
    if constexpr (FMT == FMT_S4 || FMT == FMT_S5) {
        // t = low nibbles (q0, q2, q4, q6 in bytes 0..3), u = high nibbles (q1, q3, q5, q7)
        uint32_t t = a & 0x0F0F0F0Fu, u = (a >> 4) & 0x0F0F0F0Fu;
        if constexpr (FMT == FMT_S5) {
            // bit k of b is bit 4 of q[k]: even bits -> bit 4 of the bytes of t, odd bits -> of u. x * 0x410410 moves bit 2i to 8i + 4; the extra
            // copies only collide at 10/16/22 (carries stop at 11/17/23), so bits 4/12/20/28 are exact.
            t |= ((b & 0x55u) * 0x410410u) & 0x10101010u;
            u |= (((b >> 1) & 0x55u) * 0x410410u) & 0x10101010u;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) pat[i] = __builtin_amdgcn_perm(u, t, 0x0c040c00u + (uint32_t)i * 0x00010001u) | 0x64006400u;
    } else if constexpr (FMT == FMT_S8) {
        // q = byte ^ 0x80; pair i = bytes 2i, 2i+1 of (a, b); 0x6400 | (byte ^ 0x80) = (byte, 0) ^ 0x6480
        pat[0] = __builtin_amdgcn_perm(0u, a, 0x0c010c00u) ^ 0x64806480u;
        pat[1] = __builtin_amdgcn_perm(0u, a, 0x0c030c02u) ^ 0x64806480u;
        pat[2] = __builtin_amdgcn_perm(0u, b, 0x0c010c00u) ^ 0x64806480u;
        pat[3] = __builtin_amdgcn_perm(0u, b, 0x0c030c02u) ^ 0x64806480u;
    } else {
        uint32_t q[8];
        q_from_raw<FMT>(a, b, q);
#pragma unroll
        for (int i = 0; i < 4; ++i) pat[i] = 0x64006400u | q[2 * i] | (q[2 * i + 1] << 16);
    }
}

template <int FMT>
__device__ __forceinline__ void w906(uint32_t a, uint32_t b, uint32_t (&wp)[4]) {
    uint32_t pat[4];
    pat906<FMT>(a, b, pat);
    const uint32_t mag = h2_splat(FMT == FMT_S8 ? 1152.0f : 1024.0f);
    const uint32_t hh = h2_splat(sk_half<FMT>());
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t w = h2_sub(pat[i], mag);
        if (FMT != FMT_S8) w = h2_sub(w, hh);
        wp[i] = w;
    }
}

template <int FMT>
struct Raw906 {
    uint32_t d, ub, a, b;
};
template <int FMT>
__device__ __forceinline__ Raw906<FMT> raw906(const uint8_t* blk, int lane) {
    Raw906<FMT> r;
    r.d = ld16(blk);
    r.ub = blk[2 + (lane >> 3)];
    load_q_raw<FMT>(blk + 6, lane, r.a, r.b);
    return r;
}

template <int FMT>
__device__ __forceinline__ float sb906(const Raw906<FMT>& r, const uint4 xv) {
    const float D = h2f_bits((uint16_t)r.d);
    const float eff = D * ((float)r.ub * (1.0f / 255.0f));  // = sk_eff<FMT>
    uint32_t wp[4];
    w906<FMT>(r.a, r.b, wp);
    float p = dot2f(wp[0], xv.x, 0.f);
    p = dot2f(wp[1], xv.y, p);
    p = dot2f(wp[2], xv.z, p);
    p = dot2f(wp[3], xv.w, p);
    return eff * p;  // caller: acc += (contracted to one fma like gemv_body)
}

// grid = ceil(N / NW), block = NW * 32, dynamic LDS = K * 2 bytes (K <= 16384, K % 256 == 0). M = 1.
template <int FMT, int NW, int PF>
__global__ void __launch_bounds__(NW * 32) k_gemv906_m1(const uint8_t* __restrict__ W, int N, int K, const __half* __restrict__ X, float* __restrict__ Y) {
    extern __shared__ uint4 xs906[];
    const int n8 = K >> 3;
    for (int i = threadIdx.x; i < n8; i += NW * 32) xs906[i] = *(const uint4*)(X + (size_t)i * 8);
    __syncthreads();
    constexpr int SB = sk_sb_bytes(FMT);
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * NW + wave;
    const int nsb = K >> 8;
    const uint8_t* rp = W + (size_t)(row < N ? row : N - 1) * nsb * SB;
    float acc = 0.f;
    Raw906<FMT> ring[PF];
#pragma unroll
    for (int j = 0; j < PF; ++j) ring[j] = raw906<FMT>(rp + (size_t)(j < nsb ? j : nsb - 1) * SB, lane);
    for (int s0 = 0; s0 < nsb; s0 += PF) {
#pragma unroll
        for (int j = 0; j < PF; ++j) {
            const int s = s0 + j;
            const Raw906<FMT> cur = ring[j];
            if (s + PF < nsb) ring[j] = raw906<FMT>(rp + (size_t)(s + PF) * SB, lane);
            if (s < nsb) acc += sb906<FMT>(cur, xs906[s * 32 + lane]);
        }
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor(acc, off);
    if (lane == 0 && row < N) Y[row] = acc;
}

}  // namespace skd
}  // namespace hy4

// ---------------------------------------------------------------- v2: buffer loads + 512-based patterns (one exact fp16 subtraction per pair)
// (512 + q) - (512 + H) = q - H exactly in fp16 (the spacing in [512, 1024) is 0.5 and every value involved is a multiple of 0.5), the same value
// the engine gets from ((1024 + q) - 1024) - H. Pattern for 512 + q: 0x6000 | (2q).
namespace hy4 {
namespace skd {

template <int FMT>
__device__ __forceinline__ void w906b(uint32_t a, uint32_t b, uint32_t (&wp)[4]) {
    if constexpr (FMT == FMT_S4 || FMT == FMT_S5) {
        uint32_t t = (a << 1) & 0x1E1E1E1Eu, u = (a >> 3) & 0x1E1E1E1Eu;  // 2 * low / high nibble per byte
        if constexpr (FMT == FMT_S5) {
            t |= __umul24(b & 0x55u, 0x820820u) & 0x20202020u;  // bit 2i of b -> bit 8i+5 (the extra product terms carry only into bits 11/17/23 +1)
            u |= __umul24((b >> 1) & 0x55u, 0x820820u) & 0x20202020u;
        }
        const uint32_t c = h2_splat(512.0f + sk_half<FMT>());
#pragma unroll
        for (int i = 0; i < 4; ++i) wp[i] = h2_sub(__builtin_amdgcn_perm(u, t, 0x0c040c00u + (uint32_t)i * 0x00010001u) | 0x60006000u, c);
    } else if constexpr (FMT == FMT_S8) {
        const uint32_t mag = h2_splat(1152.0f);
        wp[0] = h2_sub(__builtin_amdgcn_perm(0u, a, 0x0c010c00u) ^ 0x64806480u, mag);
        wp[1] = h2_sub(__builtin_amdgcn_perm(0u, a, 0x0c030c02u) ^ 0x64806480u, mag);
        wp[2] = h2_sub(__builtin_amdgcn_perm(0u, b, 0x0c010c00u) ^ 0x64806480u, mag);
        wp[3] = h2_sub(__builtin_amdgcn_perm(0u, b, 0x0c030c02u) ^ 0x64806480u, mag);
    } else {
        w906<FMT>(a, b, wp);
    }
}

// per-lane byte offsets inside a super-block (relative to the row start + s * SB)
template <int FMT>
struct Off906 {
    int ub, a, b;
    __device__ Off906(int lane) {
        ub = 2 + (lane >> 3);
        if constexpr (FMT == FMT_S8) { a = 6 + 8 * lane; b = 6 + 8 * lane + 4; }
        else if constexpr (FMT == FMT_S6) { a = 6 + 4 * lane; b = 6 + 128 + 2 * lane; }
        else if constexpr (FMT == FMT_S5) { a = 6 + 4 * lane; b = 6 + 128 + lane; }
        else if constexpr (FMT == FMT_S4) { a = 6 + 4 * lane; b = 0; }
        else { a = 0; b = 0; }
    }
};

template <int FMT>
__device__ __forceinline__ Raw906<FMT> rawb(__amdgpu_buffer_rsrc_t rs, int row_off, const Off906<FMT>& o, int soff) {
    Raw906<FMT> r;
    r.d = __builtin_amdgcn_raw_buffer_load_b16(rs, row_off, soff, 0);
    r.ub = __builtin_amdgcn_raw_buffer_load_b8(rs, row_off + o.ub, soff, 0);
    if constexpr (FMT == FMT_S4 || FMT == FMT_S5 || FMT == FMT_S6 || FMT == FMT_S8)
        r.a = __builtin_amdgcn_raw_buffer_load_b32(rs, row_off + o.a, soff, 0);  // 2-byte aligned for half of the super-blocks: gfx9 unaligned mode
    else r.a = 0;
    if constexpr (FMT == FMT_S5) r.b = __builtin_amdgcn_raw_buffer_load_b8(rs, row_off + o.b, soff, 0);
    else if constexpr (FMT == FMT_S6) r.b = __builtin_amdgcn_raw_buffer_load_b16(rs, row_off + o.b, soff, 0);
    else if constexpr (FMT == FMT_S8) r.b = __builtin_amdgcn_raw_buffer_load_b32(rs, row_off + o.b, soff, 0);
    else r.b = 0;
    return r;
}

template <int FMT>
__device__ __forceinline__ float sb906b(const Raw906<FMT>& r, const uint4 xv) {
    const float D = h2f_bits((uint16_t)r.d);
    const float eff = D * ((float)r.ub * (1.0f / 255.0f));
    uint32_t wp[4];
    w906b<FMT>(r.a, r.b, wp);
    float p = dot2f(wp[0], xv.x, 0.f);
    p = dot2f(wp[1], xv.y, p);
    p = dot2f(wp[2], xv.z, p);
    p = dot2f(wp[3], xv.w, p);
    return eff * p;
}

// M = 1, S4 / S5 / S8 (others: k_gemv). grid = ceil(N / NW), block = NW * 32, dynamic LDS = K * 2 bytes (K <= 16384), weights < 4 GB.
template <int FMT, int NW, int PF>
__global__ void __launch_bounds__(NW * 32) k_gemv906b_m1(const uint8_t* __restrict__ W, int N, int K, const __half* __restrict__ X, float* __restrict__ Y) {
    extern __shared__ uint4 xs906b[];
    const int n8 = K >> 3;
    for (int i = threadIdx.x; i < n8; i += NW * 32) xs906b[i] = *(const uint4*)(X + (size_t)i * 8);
    __syncthreads();
    constexpr int SB = sk_sb_bytes(FMT);
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * NW + wave;
    const int nsb = K >> 8;
    const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc((void*)W, (short)0, (int)((size_t)N * nsb * SB), 0x00027000);
    const int row_off = (row < N ? row : N - 1) * nsb * SB;
    const Off906<FMT> o(lane);
    float acc = 0.f;
    Raw906<FMT> ring[PF];
#pragma unroll
    for (int j = 0; j < PF; ++j) ring[j] = rawb<FMT>(rs, row_off, o, (j < nsb ? j : nsb - 1) * SB);
    for (int s0 = 0; s0 < nsb; s0 += PF) {
#pragma unroll
        for (int j = 0; j < PF; ++j) {
            const int s = s0 + j;
            if (s < nsb) acc += sb906b<FMT>(ring[j], xs906b[s * 32 + lane]);  // consume the slot first, then refill it (no register copies)
            if (s + PF < nsb) ring[j] = rawb<FMT>(rs, row_off, o, (s + PF) * SB);
        }
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor(acc, off);
    if (lane == 0 && row < N) Y[row] = acc;
}


// M = 2..8 (verify windows): the x tile of MT rows in LDS by chunks of KC (a barrier pair per chunk, as gemv_body), weights through buffer loads with
// a ring one chunk deep (consume, then refill: the loads run across the chunk barriers), one decode per super-block shared by all rows. Per (row,
// token) the same order as gemv_body<FMT, MT, 1, 8>: per super-block p = dot2 chain, acc += eff * p; then the same xor tree. Bit-identical.
template <int FMT, int MT, int NW, int KC>
__device__ __forceinline__ void gemv906b_body(const uint8_t* __restrict__ W, int N, int K, const __half* __restrict__ X, float* __restrict__ Y, int M, int bidx) {
    constexpr int SB = sk_sb_bytes(FMT);
    constexpr int NS = KC / 256;
    __shared__ uint4 xs[MT * KC / 8];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = bidx * NW + wave;
    const int nsb = K >> 8;
    const __amdgpu_buffer_rsrc_t rs = __builtin_amdgcn_make_buffer_rsrc((void*)W, (short)0, (int)((size_t)N * nsb * SB), 0x00027000);
    const int row_off = (row < N ? row : N - 1) * nsb * SB;
    const Off906<FMT> o(lane);
    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.f;
    Raw906<FMT> ring[NS];
#pragma unroll
    for (int j = 0; j < NS; ++j) ring[j] = rawb<FMT>(rs, row_off, o, (j < nsb ? j : nsb - 1) * SB);
    for (int k0 = 0, sb0 = 0; k0 < K; k0 += KC, sb0 += NS) {
        const int kc = (K - k0) < KC ? (K - k0) : KC;
        const int n8 = kc >> 3;
        for (int i = threadIdx.x; i < MT * n8; i += NW * 32) {
            const int mm = i / n8, c = i - mm * n8;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (mm < M) v = *(const uint4*)(X + (size_t)mm * K + k0 + c * 8);
            xs[mm * (KC / 8) + c] = v;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < NS; ++j) {
            const int sg = sb0 + j;
            if (sg < nsb) {
                const float D = h2f_bits((uint16_t)ring[j].d);
                const float eff = D * ((float)ring[j].ub * (1.0f / 255.0f));
                uint32_t wp[4];
                w906b<FMT>(ring[j].a, ring[j].b, wp);
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const uint4 xv = xs[m * (KC / 8) + j * 32 + lane];
                    float p = dot2f(wp[0], xv.x, 0.f);
                    p = dot2f(wp[1], xv.y, p);
                    p = dot2f(wp[2], xv.z, p);
                    p = dot2f(wp[3], xv.w, p);
                    acc[m] += eff * p;
                }
                if (sg + NS < nsb) ring[j] = rawb<FMT>(rs, row_off, o, (sg + NS) * SB);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        float v = acc[m];
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor(v, off);
        if (lane == 0 && m < M && row < N) Y[(size_t)m * N + row] = v;
    }
}

template <int FMT, int MT, int KC>
__global__ void __launch_bounds__(256) k_gemv906b(const uint8_t* __restrict__ W, int N, int K, const __half* __restrict__ X, float* __restrict__ Y, int M) {
    gemv906b_body<FMT, MT, 8, KC>(W, N, K, X, Y, M, blockIdx.x);
}
template <int FMT, int MT, int KC>
__global__ void __launch_bounds__(256) k_gemv906b_multi(const LinJob* __restrict__ jobs, int njobs, int K, const __half* __restrict__ X, int M) {
    int j = 0;
    while (j + 1 < njobs && (int)blockIdx.x >= jobs[j + 1].blk0) ++j;
    const LinJob jb = jobs[j];
    gemv906b_body<FMT, MT, 8, KC>(jb.W, jb.N, K, X, jb.Y, M, (int)blockIdx.x - jb.blk0);
}

}  // namespace skd
}  // namespace hy4
