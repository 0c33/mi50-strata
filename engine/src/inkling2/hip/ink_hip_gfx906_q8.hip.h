// ink_hip_gfx906_q8.hip.h - 2026-11-23 (Strata-GFX906: Inkling-2-Mini on 2x MI50, gfx906): decode (B=1) trunk GEMVs on
// the GGUF's own Q8_0 blocks. STRATA-INKLING-3 Build D.
//
// Why:
// - The GGUF stores attn_q/rel/gate/k/v/output and output.weight as Q8_0, but the GGUF adapter expands them to bf16
//   (copy_mat_bf16). Decode then reads 2.57 GB of bf16 trunk plus a 0.93 GB bf16 output head per token, and the bf16
//   copy is less precise than the source: q * d needs up to 19 bits, bf16 keeps 8.
// - Measured, split 0.5: qkvrg 2.54 + wo 1.37 + k/v 0.59 + unembed 2.34 ms/token.
//
// Here:
// - The raw Q8_0 rows (fp16 d + 32 int8 per block, 34 bytes, so 2-byte aligned) are uploaded next to the bf16 copies.
// - Lanes: 8 lanes per row, lane q takes blocks q, q+8, ...; 9 aligned dwords per block, realigned with v_alignbyte.
// - Math: exact int8 x fp32. Each int8 is offset to a uint8 (xor 0x80) and converted with v_cvt_f32_ubyteN, then
//   sum (q + 128) * x - 128 * sum x, using per-32 block sums kept in LDS next to x.
// - Outputs and epilogues equal the stock kernels': the qkvrg scatter + fp32 sinks, the wo short-conv/residual
//   epilogue, and softcap * tanh(z / softcap) for the output head.
// - HIP-graph safe.
#pragma once

#include <cstdlib>

#include "ink_hip_codecs.hip.h"

namespace strata::inkling2::hip {
namespace ink906 {
namespace q8 {

constexpr int kRowsPerWG = 8;     // 8 x 32-lane groups (256 threads), one row each: the stock bf16 GEMV mapping
constexpr int kMaxK = 4096;       // LDS x capacity (floats)
constexpr int kMaxIt = kMaxK / 512;

// Planar Q8_0 row (repacked at upload): [q: K int8][d: K/32 fp16], 16-byte aligned rows of K + K/16 bytes. The GGUF's
// interleaved 34-byte blocks made every dword load of 8 lanes touch ~35 cache lines (measured 180-260 GB/s); planar
// rows let 32 lanes read 512 contiguous bytes per load, as the bf16 kernels do.
__host__ __device__ constexpr size_t row_bytes(int K) { return static_cast<size_t>(K) + static_cast<size_t>(K / 32) * 2u; }

// x [K] fp32 -> LDS: fp32 copy (sink rows only, may be null), fp16 copy for fdot2, and the fp32 sum of every 16-chunk of
// the fp16 values (4 threads per chunk, one float4 each).
__device__ __forceinline__ void load_x(const float* __restrict__ x, int K, float* sX, uint2* sXh, float* sSum16) {
    const int k4 = K >> 2;
    for (int t = threadIdx.x; t < k4; t += blockDim.x) {
        const float4 v = reinterpret_cast<const float4*>(x)[t];
        if (sX) reinterpret_cast<float4*>(sX)[t] = v;
        const half_t h0 = static_cast<half_t>(v.x), h1 = static_cast<half_t>(v.y);
        const half_t h2 = static_cast<half_t>(v.z), h3 = static_cast<half_t>(v.w);
        sXh[t] = make_uint2(static_cast<uint32_t>(__builtin_bit_cast(uint16_t, h0)) | (static_cast<uint32_t>(__builtin_bit_cast(uint16_t, h1)) << 16),
                            static_cast<uint32_t>(__builtin_bit_cast(uint16_t, h2)) | (static_cast<uint32_t>(__builtin_bit_cast(uint16_t, h3)) << 16));
        float s = (static_cast<float>(h0) + static_cast<float>(h1)) + (static_cast<float>(h2) + static_cast<float>(h3));
        s += __shfl_xor(s, 1);
        s += __shfl_xor(s, 2);
        if ((t & 3) == 0) sSum16[t >> 2] = s;
    }
}

// Row dot by the 32 lanes l of a row group: lane l takes 16-element chunks c = l, l+32, ...; all q loads and their
// scales issued before any math. Each int8 q becomes fp16(0x6400 | (q ^ 0x80)) = 1024 + 128 + q exactly (v_perm, the
// pth_dec cvt4 trick without the subtract), fdot2 against fp16 x in two chains, then sum q*x = dot - 1152 * sum x.
__device__ __forceinline__ float row_dot(const uint8_t* __restrict__ row, int K, const uint2* sXh, const float* sSum16,
                                         int l) {
    const int n16 = K >> 4;
    const half_t* dp = reinterpret_cast<const half_t*>(row + K);
    uint4 wq[kMaxIt];
    float dd[kMaxIt];
#pragma unroll
    for (int i = 0; i < kMaxIt; ++i) {
        const int c = l + 32 * i;
        if (c < n16) {
            wq[i] = *reinterpret_cast<const uint4*>(row + 16 * c);
            dd[i] = static_cast<float>(dp[c >> 1]);
        }
    }
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < kMaxIt; ++i) {
        const int c = l + 32 * i;
        if (c < n16) {
            const uint4 xa = *reinterpret_cast<const uint4*>(sXh + 4 * c);      // halves 16c .. 16c+7
            const uint4 xb = *reinterpret_cast<const uint4*>(sXh + 4 * c + 2);  // halves 16c+8 .. 16c+15
            const uint32_t w0 = wq[i].x ^ 0x80808080u, w1 = wq[i].y ^ 0x80808080u;
            const uint32_t w2 = wq[i].z ^ 0x80808080u, w3 = wq[i].w ^ 0x80808080u;
            float a0 = 0.0f, a1 = 0.0f;
            a0 = fdot2_f32(__builtin_amdgcn_perm(0x64646464u, w0, 0x04010400u), xa.x, a0);
            a1 = fdot2_f32(__builtin_amdgcn_perm(0x64646464u, w0, 0x04030402u), xa.y, a1);
            a0 = fdot2_f32(__builtin_amdgcn_perm(0x64646464u, w1, 0x04010400u), xa.z, a0);
            a1 = fdot2_f32(__builtin_amdgcn_perm(0x64646464u, w1, 0x04030402u), xa.w, a1);
            a0 = fdot2_f32(__builtin_amdgcn_perm(0x64646464u, w2, 0x04010400u), xb.x, a0);
            a1 = fdot2_f32(__builtin_amdgcn_perm(0x64646464u, w2, 0x04030402u), xb.y, a1);
            a0 = fdot2_f32(__builtin_amdgcn_perm(0x64646464u, w3, 0x04010400u), xb.z, a0);
            a1 = fdot2_f32(__builtin_amdgcn_perm(0x64646464u, w3, 0x04030402u), xb.w, a1);
            acc = fmaf(dd[i], fmaf(-1152.0f, sSum16[c], a0 + a1), acc);
        }
    }
    acc += __shfl_xor(acc, 1);
    acc += __shfl_xor(acc, 2);
    acc += __shfl_xor(acc, 4);
    acc += __shfl_xor(acc, 8);
    acc += __shfl_xor(acc, 16);
    return acc;
}

// fp32 weight row . fp16 x by the 32 lanes of a row group (the 24 attention-sink rows).
__device__ __forceinline__ float row_dot_f32(const float* __restrict__ w, int K, const uint2* sXh, int l) {
    float acc = 0.0f;
    for (int k = 4 * l; k < K; k += 128) {
        const float4 a = *reinterpret_cast<const float4*>(w + k);
        const uint2 hb = sXh[k >> 2];
        const float x0 = static_cast<float>(__builtin_bit_cast(half_t, static_cast<uint16_t>(hb.x & 0xFFFFu)));
        const float x1 = static_cast<float>(__builtin_bit_cast(half_t, static_cast<uint16_t>(hb.x >> 16)));
        const float x2 = static_cast<float>(__builtin_bit_cast(half_t, static_cast<uint16_t>(hb.y & 0xFFFFu)));
        const float x3 = static_cast<float>(__builtin_bit_cast(half_t, static_cast<uint16_t>(hb.y >> 16)));
        acc = fmaf(a.x, x0, fmaf(a.y, x1, fmaf(a.z, x2, fmaf(a.w, x3, acc))));
    }
    acc += __shfl_xor(acc, 1);
    acc += __shfl_xor(acc, 2);
    acc += __shfl_xor(acc, 4);
    acc += __shfl_xor(acc, 8);
    acc += __shfl_xor(acc, 16);
    return acc;
}

// = k_bf16_gemv1_qkvrg on Q8_0 rows [q; r; gate; k; v] (rb bytes each), same scatter + fp32 sinks.
__global__ void __launch_bounds__(256) k906_q8_gemv1_qkvrg(
    const uint8_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Q, float* __restrict__ R,
    float* __restrict__ G, float* __restrict__ K_out, float* __restrict__ V_out, const float* __restrict__ W_sink,
    float* __restrict__ Sinks_out, int q_dim, int r_dim, int kv_dim, int tot_n, int n_sink, int K) {
    __shared__ alignas(16) uint2 sXh[kMaxK / 4];
    __shared__ float sSum[kMaxK / 16];
    load_x(X, K, nullptr, sXh, sSum);
    __syncthreads();
    const int q = threadIdx.x & 31;
    const int row = blockIdx.x * kRowsPerWG + (threadIdx.x >> 5);
    if (row >= tot_n + n_sink) return;
    if (row >= tot_n) {
        const int sr = row - tot_n;
        const float s = row_dot_f32(W_sink + static_cast<size_t>(sr) * K, K, sXh, q);
        if (q == 0) Sinks_out[sr] = s;
        return;
    }
    const float sum = row_dot(W + static_cast<size_t>(row) * row_bytes(K), K, sXh, sSum, q);
    if (q == 0) {
        if (row < q_dim) Q[row] = sum;
        else if (row < q_dim + r_dim) R[row - q_dim] = sum;
        else if (row < 2 * q_dim + r_dim) G[row - (q_dim + r_dim)] = sum;
        else if (K_out && row < 2 * q_dim + r_dim + kv_dim) K_out[row - (2 * q_dim + r_dim)] = sum;
        else if (V_out) V_out[row - (2 * q_dim + r_dim + kv_dim)] = sum;
    }
}

// Y[row] = W[row] . x (+ bias[row]) for N Q8_0 rows (= the B=1 launch_bf16_opt / k_bf16_gemv1_lds).
__global__ void __launch_bounds__(256) k906_q8_gemv1(const uint8_t* __restrict__ W, const float* __restrict__ X,
                                                     const float* __restrict__ bias, float* __restrict__ Y, int N,
                                                     int K) {
    __shared__ alignas(16) uint2 sXh[kMaxK / 4];
    __shared__ float sSum[kMaxK / 16];
    load_x(X, K, nullptr, sXh, sSum);
    __syncthreads();
    const int q = threadIdx.x & 31;
    const int row = blockIdx.x * kRowsPerWG + (threadIdx.x >> 5);
    if (row >= N) return;
    const float sum = row_dot(W + static_cast<size_t>(row) * row_bytes(K), K, sXh, sSum, q);
    if (q == 0) Y[row] = sum + (bias ? bias[row] : 0.0f);
}

// = k_bf16_gemv1_wo_sconv on Q8_0 wo_ud [D rows, K cols], identical short-conv / residual / block-boundary epilogue.
__global__ void __launch_bounds__(256) k906_q8_gemv1_wo_sconv(
    const uint8_t* __restrict__ W, const float* __restrict__ X, const float* __restrict__ static_w,
    const int32_t* __restrict__ slot_ids, uint16_t* __restrict__ hist_pool, float* __restrict__ cur,
    float* __restrict__ blk_save, int D, int K) {
    __shared__ alignas(16) uint2 sXh[kMaxK / 4];
    __shared__ float sSum[kMaxK / 16];
    load_x(X, K, nullptr, sXh, sSum);
    __syncthreads();
    const int q = threadIdx.x & 31;
    const int row = blockIdx.x * kRowsPerWG + (threadIdx.x >> 5);
    if (row >= D) return;
    const float x0 = row_dot(W + static_cast<size_t>(row) * row_bytes(K), K, sXh, sSum, q);
    if (q == 0) {
        const int slot = slot_ids[0];
        uint16_t* h_slot = hist_pool + static_cast<size_t>(slot) * 3 * D;
        const float h0 = bf16_to_f32(h_slot[0 * D + row]);
        const float h1 = bf16_to_f32(h_slot[1 * D + row]);
        const float h2 = bf16_to_f32(h_slot[2 * D + row]);
        const float4 sw = *reinterpret_cast<const float4*>(static_w + static_cast<size_t>(row) * 4);
        const float y = (x0 + sw.x * h0 + sw.y * h1 + sw.z * h2 + sw.w * x0) * 0.44721359549995793f;
        h_slot[0 * D + row] = h_slot[1 * D + row];
        h_slot[1 * D + row] = h_slot[2 * D + row];
        h_slot[2 * D + row] = f32_to_bf16(x0);
        if (blk_save != nullptr) {
            blk_save[row] = cur[row];
            cur[row] = y;
        } else {
            cur[row] += y;
        }
    }
}

// = k_unembed_softcap for a planar Q8_0 head: one wanted token per blockIdx.y, 8 vocab rows per workgroup.
__global__ void __launch_bounds__(256) k906_q8_unembed_softcap(const uint8_t* __restrict__ Wq,
                                                               const float* __restrict__ h_norm,
                                                               const int32_t* __restrict__ want_idx,
                                                               float* __restrict__ logits_out, int V, int D,
                                                               float softcap) {
    __shared__ alignas(16) uint2 sXh[kMaxK / 4];
    __shared__ float sSum[kMaxK / 16];
    const int t = blockIdx.y;
    load_x(h_norm + static_cast<size_t>(want_idx[t]) * D, D, nullptr, sXh, sSum);
    __syncthreads();
    const int q = threadIdx.x & 31;
    const int v = blockIdx.x * kRowsPerWG + (threadIdx.x >> 5);
    if (v >= V) return;
    const float z = row_dot(Wq + static_cast<size_t>(v) * row_bytes(D), D, sXh, sSum, q);
    if (q == 0) logits_out[static_cast<size_t>(t) * V + v] = softcap * tanhf(z * (1.0f / softcap));
}

inline bool on() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_INK906_Q8");
        if (e && e[0] == '0') return false;
        const char* g = std::getenv("STRATA_INK906");
        return !(g && g[0] == '0');
    }();
    return v;
}

inline dim3 grid_rows(int n) { return dim3((n + kRowsPerWG - 1) / kRowsPerWG); }

}  // namespace q8
}  // namespace ink906
}  // namespace strata::inkling2::hip
