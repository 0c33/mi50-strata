// ink_hip_gfx906_dec.hip.h - 2026-11-23 (Strata-GFX906: Inkling-2-Mini on 2x MI50, gfx906): decode (B <= 4) expert
// GEMVs. STRATA-INKLING-3 Build B. Replaces k_moe_direct_w13_situ / k_moe_direct_w2_par when every expert is
// S4_K gate/up + S6_K down (the AtomicChat AD-Q4_K GGUF's Q4_K / Q5_0 experts, transcoded at load) and the device is
// gfx906. Opt-out: STRATA_INK906=0. Shadow check: STRATA_INK906_CHECK=1 (first 3 calls per card, stock kernel on the
// same inputs, one [ink906-check] line per call).
//
// Why the stock kernels lose:
// - Measured with rocprofv3, split 0.5, B=1: w13 113-174 us/call and w2 78-122 us/call, i.e. 60-106 GB/s, ~10-15 % of
//   HBM.
// - Each 32-lane group handles one row and decodes 8 weights per call through decode_sk_8_unscaled_f16, with
//   byte/short loads and a format switch per 8 weights, then dots them against fp16 x.
//
// Here (the owner's exp906 recipe, adapted to S_K):
// - Lanes: 8 lanes per row. Lane q takes slice q (32 weights) of each 256-weight S_K block of the row (w13), or every
//   8th 32-weight slice of the row's sub-groups (w2, rows stored in pairs).
// - Loads: S_K blocks are 134 / 198 bytes, so only 2-byte aligned. The 16 payload bytes come in as 5 aligned dwords and
//   are realigned with v_alignbyte_b32; the 6-byte header (fp16 D, u[4]) as 2 dwords.
// - Activation: quantized once per workgroup to int8 per 32 values (q8_1 style: d and the integer sum), stored in LDS
//   in an even/odd order. A payload word's low nibbles are weights 0,2,4,6 and its high nibbles 1,3,5,7, so each word
//   is two sdot4s.
// - Per slice, with u = u[g]/255 and eff = 0.5 * D * u (the stock decode_sk_sub_eff_i8):
//     S4_K (w = eff * (2q - 15)):            sum_j w_j x_j = eff * d_x * (2 * sum q*qx - 15 * sum qx)
//     S6_K (w = eff * (2q - 63), 6-bit q):   sum_j w_j x_j = eff * d_x * (2 * sum q*qx - 63 * sum qx)
//   fp32 across slices, then an xor shuffle over the 8 lanes.
// - Precision: int8 activations, the same compromise as exp906 (measured 1-2e-3 max rel there). The weights decode
//   exactly.
// - HIP-graph safe: no host sync, no allocation, no printf outside the check mode.
#pragma once

#include <cstdio>
#include <cstdlib>

#include "ink_hip_gfx906.hip.h"

namespace strata::inkling2::hip {
namespace ink906 {

// Set by the loader: every expert's gate/up code is S4_K and its down code is S6_K.
inline bool& dec_formats_ok_ref() { static bool v = false; return v; }

namespace dec {

constexpr int kRowsPerWG = 32;     // 4 wave64 x 8 rows
constexpr int kMaxK = 2304;        // largest K quantized into LDS (D for w13, inter for w2)
constexpr int kSbS4 = 134;         // S4_K block bytes (6 header + 128 nibbles)
constexpr int kSbS6 = 198;         // S6_K block bytes (6 header + 128 nibbles + 64 two-bit highs)

// n bytes from a 2-byte aligned address as dwords: aligned loads, then v_alignbyte_b32 (shift 0 or 2 bytes).
__device__ __forceinline__ void ld16_a2(const uint8_t* p, uint32_t w[4]) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const uint32_t* q = reinterpret_cast<const uint32_t*>(a & ~static_cast<uintptr_t>(3));
    const uint32_t sh = static_cast<uint32_t>(a & 3u);
    const uint32_t d0 = q[0], d1 = q[1], d2 = q[2], d3 = q[3], d4 = q[4];
    w[0] = __builtin_amdgcn_alignbyte(d1, d0, sh);
    w[1] = __builtin_amdgcn_alignbyte(d2, d1, sh);
    w[2] = __builtin_amdgcn_alignbyte(d3, d2, sh);
    w[3] = __builtin_amdgcn_alignbyte(d4, d3, sh);
}
__device__ __forceinline__ void ld8_a2(const uint8_t* p, uint32_t w[2]) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const uint32_t* q = reinterpret_cast<const uint32_t*>(a & ~static_cast<uintptr_t>(3));
    const uint32_t sh = static_cast<uint32_t>(a & 3u);
    const uint32_t d0 = q[0], d1 = q[1], d2 = q[2];
    w[0] = __builtin_amdgcn_alignbyte(d1, d0, sh);
    w[1] = __builtin_amdgcn_alignbyte(d2, d1, sh);
}
// S_K block header: fp16 D at [0..1], u[0..3] at [2..5]. Returns D and the four u bytes packed u0 | u1<<8 | ...
__device__ __forceinline__ void ld_hdr(const uint8_t* blk, float& D, uint32_t& u4) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(blk);
    const uint32_t* q = reinterpret_cast<const uint32_t*>(a & ~static_cast<uintptr_t>(3));
    const uint32_t sh = static_cast<uint32_t>(a & 3u);
    const uint32_t h0 = q[0], h1 = q[1];
    const uint32_t w01 = __builtin_amdgcn_alignbyte(h1, h0, sh);       // blk[0..3]
    const uint32_t w45 = (sh ? (h1 >> 16) : h1) & 0xFFFFu;             // blk[4..5]
    D = static_cast<float>(__builtin_bit_cast(half_t, static_cast<uint16_t>(w01 & 0xFFFFu)));
    u4 = (w01 >> 16) | (w45 << 16);
}

// Quantize n fp16 values (n % 32 == 0, 16-byte aligned) into LDS: 4 threads per 32-block, 8 values each.
// sQ word (k*8 + 2*part)   = int8x4(x[k*32 + part*8 + {0,2,4,6}])
// sQ word (k*8 + 2*part+1) = int8x4(x[k*32 + part*8 + {1,3,5,7}])
// sD[k] = max|x| / 127 of the block, sS[k] = sum of its 32 int8 values.
__device__ __forceinline__ void quant_q8_lds(const half_t* __restrict__ x, int n, int32_t* sQ, float* sD, int32_t* sS) {
    const int nq = (n >> 5) << 2;
    for (int t = threadIdx.x; t < nq; t += blockDim.x) {
        const int k = t >> 2, part = t & 3;
        const uint4 raw = *reinterpret_cast<const uint4*>(x + (k << 5) + (part << 3));
        const uint32_t rw[4] = {raw.x, raw.y, raw.z, raw.w};
        float v[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[2 * i]     = static_cast<float>(__builtin_bit_cast(half_t, static_cast<uint16_t>(rw[i] & 0xFFFFu)));
            v[2 * i + 1] = static_cast<float>(__builtin_bit_cast(half_t, static_cast<uint16_t>(rw[i] >> 16)));
        }
        float am = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[i]));
        am = fmaxf(am, __shfl_xor(am, 1));
        am = fmaxf(am, __shfl_xor(am, 2));
        const float id = am > 0.0f ? 127.0f / am : 0.0f;
        int qv[8];
        int s = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int qi = __float2int_rn(v[i] * id);
            qi = qi > 127 ? 127 : (qi < -127 ? -127 : qi);
            qv[i] = qi;
            s += qi;
        }
        const uint32_t ev = (static_cast<uint32_t>(qv[0]) & 0xFFu) | ((static_cast<uint32_t>(qv[2]) & 0xFFu) << 8) |
                            ((static_cast<uint32_t>(qv[4]) & 0xFFu) << 16) | ((static_cast<uint32_t>(qv[6]) & 0xFFu) << 24);
        const uint32_t od = (static_cast<uint32_t>(qv[1]) & 0xFFu) | ((static_cast<uint32_t>(qv[3]) & 0xFFu) << 8) |
                            ((static_cast<uint32_t>(qv[5]) & 0xFFu) << 16) | ((static_cast<uint32_t>(qv[7]) & 0xFFu) << 24);
        sQ[(k << 3) + (part << 1)]     = static_cast<int32_t>(ev);
        sQ[(k << 3) + (part << 1) + 1] = static_cast<int32_t>(od);
        s += __shfl_xor(s, 1);
        s += __shfl_xor(s, 2);
        if (part == 0) {
            sD[k] = am * (1.0f / 127.0f);
            sS[k] = s;
        }
    }
}

// Copy n fp16 values (16-byte aligned, n % 32 == 0) into LDS as-is and store each 32-block's fp32 sum (exact variant).
__device__ __forceinline__ void copy_f16_lds(const half_t* __restrict__ x, int n, uint4* sX, float* sSum) {
    const uint4* src = reinterpret_cast<const uint4*>(x);
    for (int t = threadIdx.x; t < (n >> 3); t += blockDim.x) {
        const uint4 v = src[t];
        sX[t] = v;
        const uint32_t rw[4] = {v.x, v.y, v.z, v.w};
        float sm = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sm += static_cast<float>(__builtin_bit_cast(half_t, static_cast<uint16_t>(rw[i] & 0xFFFFu)));
            sm += static_cast<float>(__builtin_bit_cast(half_t, static_cast<uint16_t>(rw[i] >> 16)));
        }
        sm += __shfl_xor(sm, 1);
        sm += __shfl_xor(sm, 2);
        if ((t & 3) == 0) sSum[t >> 2] = sm;
    }
}
// Bytes i of lo6 / hi6 (6-bit weight codes of weights 2i / 2i+1) -> half2 (code + 1024) via v_perm | 0x6400.
__device__ __forceinline__ uint32_t pair_bits(uint32_t ev, uint32_t od, int i) {
    const uint32_t sel = static_cast<uint32_t>(i) | (0x0Cu << 8) | ((4u + static_cast<uint32_t>(i)) << 16) | (0x0Cu << 24);
    return __builtin_amdgcn_perm(od, ev, sel) | 0x64006400u;
}
// Exact weight code pair: (1024 + q) - 1024 = q (one packed op, exact). The per-weight 2q - off becomes, per 32-slice,
// 2 * sum q*x - off * sum x with the block sum from copy_f16_lds (off = 15 for S4_K, 63 for S6_K).
__device__ __forceinline__ uint32_t pair_code(uint32_t bits) {
    typedef half_t h2 __attribute__((ext_vector_type(2)));
    const h2 h = __builtin_bit_cast(h2, bits);
    const h2 k1024 = {static_cast<half_t>(1024.0f), static_cast<half_t>(1024.0f)};
    return __builtin_bit_cast(uint32_t, h - k1024);
}

// Gate/up + SITU for one (token, expert) pair per blockIdx.y; 32 interleaved rows (16 j) per workgroup.
// Grid ((2*inter + 31) / 32, B * top_k), block 256. Same inputs/outputs as k_moe_direct_w13_situ.
template <bool F16>
__global__ void __launch_bounds__(256) k906_dec_w13(
    const GpuExpertDesc* __restrict__ exps, const int32_t* __restrict__ topk_ids, const half_t* __restrict__ X,
    half_t* __restrict__ act_out, int B, int top_k, int D, int inter, float beta, float lb) {
    const int slot_k = blockIdx.y;
    if (slot_k >= B * top_k) return;
    const GpuExpertDesc desc = exps[topk_ids[slot_k]];
    if (!desc.body) return;  // expert on the other card: the stock kernel does not write act either
    __shared__ int32_t sQ[kMaxK / 2];   // int8: first kMaxK/4 words; F16: kMaxK halves (4608 B) of exact activations
    __shared__ float sD[kMaxK / 32];
    __shared__ int32_t sS[kMaxK / 32];
    const half_t* xrow = X + static_cast<size_t>(slot_k / top_k) * D;
    if (F16) copy_f16_lds(xrow, D, reinterpret_cast<uint4*>(sQ), sD);
    else quant_q8_lds(xrow, D, sQ, sD, sS);
    __syncthreads();

    const int lane = threadIdx.x & 63;
    const int r8 = lane >> 3, q = lane & 7, g = q >> 1;
    const int row = blockIdx.x * kRowsPerWG + (threadIdx.x >> 6) * 8 + r8;  // 2j = gate, 2j+1 = up
    const int nsb = D >> 8;
    const bool live = row < 2 * inter;
    const uint8_t* rowp = desc.body + static_cast<size_t>(inter) * 2 +
                          static_cast<size_t>(live ? row : 0) * nsb * kSbS4;
    float acc = 0.0f;
    for (int s = 0; s < nsb; ++s) {
        const uint8_t* blk = rowp + s * kSbS4;
        float Dk;
        uint32_t u4;
        ld_hdr(blk, Dk, u4);
        uint32_t w[4];
        ld16_a2(blk + 6 + 16 * q, w);
        const float eff = 0.5f * Dk * static_cast<float>((u4 >> (8 * g)) & 0xFFu) * (1.0f / 255.0f);
        const int kb = (s << 3) + q;
        if (F16) {
            // weights 256s + 32q + 8i + {0..7}; x pairs at the same indices (natural order)
            const uint4* xs = reinterpret_cast<const uint4*>(sQ) + (kb << 2);
            float d = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint4 xv = xs[i];
                const uint32_t ev = w[i] & 0x0F0F0F0Fu, od = (w[i] >> 4) & 0x0F0F0F0Fu;
                d = fdot2_f32(pair_code(pair_bits(ev, od, 0)), xv.x, d);
                d = fdot2_f32(pair_code(pair_bits(ev, od, 1)), xv.y, d);
                d = fdot2_f32(pair_code(pair_bits(ev, od, 2)), xv.z, d);
                d = fdot2_f32(pair_code(pair_bits(ev, od, 3)), xv.w, d);
            }
            acc = fmaf(eff, fmaf(2.0f, d, -15.0f * sD[kb]), acc);
        } else {
            const int32_t* qa = sQ + (kb << 3);
            int dot = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                dot = __builtin_amdgcn_sdot4(static_cast<int>(w[i] & 0x0F0F0F0Fu), qa[2 * i], dot, false);
                dot = __builtin_amdgcn_sdot4(static_cast<int>((w[i] >> 4) & 0x0F0F0F0Fu), qa[2 * i + 1], dot, false);
            }
            acc = fmaf(eff * sD[kb], static_cast<float>(2 * dot - 15 * sS[kb]), acc);
        }
    }
    acc += __shfl_xor(acc, 1);
    acc += __shfl_xor(acc, 2);
    acc += __shfl_xor(acc, 4);
    const float partner = __shfl_xor(acc, 8);  // gate row <-> up row of the same j
    if (live && q == 0 && (r8 & 1) == 0) {
        const int j = row >> 1;
        float v = situ_f32(acc, partner, beta, lb);
        v /= static_cast<float>(reinterpret_cast<const half_t*>(desc.body)[j]);  // S_K per-j pre-scale (stock)
        act_out[static_cast<size_t>(slot_k) * inter + j] = static_cast<half_t>(v);
    }
}

// Down projection for one pair per blockIdx.y; 32 output rows per workgroup. Rows are stored in pairs: rows 2p, 2p+1
// share (2*inter)/256 S6_K blocks; the odd row starts at sub-group inter/64. Grid ((D + 31) / 32, B * top_k), block 256.
// Same inputs/outputs as k_moe_direct_w2_par (writes 0 for an expert on the other card).
template <bool F16>
__global__ void __launch_bounds__(256) k906_dec_w2(
    const GpuExpertDesc* __restrict__ exps, const int32_t* __restrict__ topk_ids, const half_t* __restrict__ act_in,
    float* __restrict__ y_part, int B, int top_k, int D, int inter) {
    const int slot_k = blockIdx.y;
    if (slot_k >= B * top_k) return;
    const GpuExpertDesc desc = exps[topk_ids[slot_k]];
    const int lane = threadIdx.x & 63;
    const int r8 = lane >> 3, q = lane & 7;
    const int row = blockIdx.x * kRowsPerWG + (threadIdx.x >> 6) * 8 + r8;
    if (!desc.body) {
        if (q == 0 && row < D) y_part[static_cast<size_t>(slot_k) * D + row] = 0.0f;
        return;
    }
    __shared__ int32_t sQ[kMaxK / 2];   // int8: first kMaxK/4 words; F16: kMaxK halves
    __shared__ float sD[kMaxK / 32];
    __shared__ int32_t sS[kMaxK / 32];
    const half_t* arow = act_in + static_cast<size_t>(slot_k) * inter;
    if (F16) copy_f16_lds(arow, inter, reinterpret_cast<uint4*>(sQ), sD);
    else quant_q8_lds(arow, inter, sQ, sD, sS);
    __syncthreads();
    if (row >= D) return;

    const int pair = row >> 1, is_odd = row & 1;
    const int sb_per_pair = (2 * inter) >> 8;
    const int sub_per_row = inter >> 6;
    const uint8_t* pr = desc.body + desc.dn_offset + static_cast<size_t>(pair) * sb_per_pair * kSbS6;
    const int n_sl = inter >> 5;
    float acc = 0.0f;
    for (int sl = q; sl < n_sl; sl += 8) {
        const int sub = is_odd * sub_per_row + (sl >> 1);
        const uint8_t* blk = pr + static_cast<size_t>(sub >> 2) * kSbS6;
        const int g = sub & 3, hf = sl & 1;
        float Dk;
        uint32_t u4;
        ld_hdr(blk, Dk, u4);
        uint32_t w[4], h[2];
        ld16_a2(blk + 6 + 32 * g + 16 * hf, w);        // low nibbles of weights 64g + 32hf .. +31
        ld8_a2(blk + 6 + 128 + 16 * g + 8 * hf, h);    // their 2-bit highs
        const float eff = 0.5f * Dk * static_cast<float>((u4 >> (8 * g)) & 0xFFu) * (1.0f / 255.0f);
        if (F16) {
            const uint4* xs = reinterpret_cast<const uint4*>(sQ) + (sl << 2);
            float d = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t t = (h[i >> 1] >> (16 * (i & 1))) & 0xFFFFu;
                const uint32_t E = ((t & 0x3u) << 4) | ((t & 0x30u) << 8) | ((t & 0x300u) << 12) | ((t & 0x3000u) << 16);
                const uint32_t O = ((t & 0xCu) << 2) | ((t & 0xC0u) << 6) | ((t & 0xC00u) << 10) | ((t & 0xC000u) << 14);
                const uint32_t ev = (w[i] & 0x0F0F0F0Fu) | E, od = ((w[i] >> 4) & 0x0F0F0F0Fu) | O;
                const uint4 xv = xs[i];
                d = fdot2_f32(pair_code(pair_bits(ev, od, 0)), xv.x, d);
                d = fdot2_f32(pair_code(pair_bits(ev, od, 1)), xv.y, d);
                d = fdot2_f32(pair_code(pair_bits(ev, od, 2)), xv.z, d);
                d = fdot2_f32(pair_code(pair_bits(ev, od, 3)), xv.w, d);
            }
            acc = fmaf(eff, fmaf(2.0f, d, -63.0f * sD[sl]), acc);
        } else {
            const int32_t* qa = sQ + (sl << 3);
            int dot = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t t = (h[i >> 1] >> (16 * (i & 1))) & 0xFFFFu;  // 2 bits per weight, weights 8i .. 8i+7
                const uint32_t E = ((t & 0x3u) << 4) | ((t & 0x30u) << 8) | ((t & 0x300u) << 12) | ((t & 0x3000u) << 16);
                const uint32_t O = ((t & 0xCu) << 2) | ((t & 0xC0u) << 6) | ((t & 0xC00u) << 10) | ((t & 0xC000u) << 14);
                dot = __builtin_amdgcn_sdot4(static_cast<int>((w[i] & 0x0F0F0F0Fu) | E), qa[2 * i], dot, false);
                dot = __builtin_amdgcn_sdot4(static_cast<int>(((w[i] >> 4) & 0x0F0F0F0Fu) | O), qa[2 * i + 1], dot, false);
            }
            acc = fmaf(eff * sD[sl], static_cast<float>(2 * dot - 63 * sS[sl]), acc);
        }
    }
    acc += __shfl_xor(acc, 1);
    acc += __shfl_xor(acc, 2);
    acc += __shfl_xor(acc, 4);
    if (q == 0) y_part[static_cast<size_t>(slot_k) * D + row] = acc;
}

}  // namespace dec

inline bool dec_f16() {
    static const bool v = [] { const char* e = std::getenv("STRATA_INK906_DEC_F16"); return !(e && e[0] == '0'); }();
    return v;
}

inline bool dec_fast_ok(int D, int inter) {
    int dev = 0;
    hipGetDevice(&dev);
    return dec_formats_ok_ref() && formats_ok() && enabled_for_device(dev) && (D % 256 == 0) && D <= dec::kMaxK &&
           (inter % 64 == 0) && inter <= dec::kMaxK && ((2 * inter) % 256 == 0);
}

inline void direct_w13(const GpuExpertDesc* exps, const int32_t* topk_ids, const half_t* x, half_t* act, int B,
                       int top_k, int D, int inter, float beta, float lb, hipStream_t st) {
    if (!dec_fast_ok(D, inter)) {
        k_moe_direct_w13_situ<<<dim3((inter + 3) / 4, B * top_k), 256, 0, st>>>(exps, topk_ids, x, act, B, top_k, D,
                                                                                inter, beta, lb);
        return;
    }
    const dim3 g((2 * inter + dec::kRowsPerWG - 1) / dec::kRowsPerWG, B * top_k);
    static CheckState cs[2];
    int dev = 0;
    hipGetDevice(&dev);
    CheckState& ck = cs[dev & 1];
    if (check_on() && ck.calls < 3) {
        const size_t n = static_cast<size_t>(B) * top_k * inter;
        ck.ensure(n * sizeof(half_t));
        hipMemsetAsync(act, 0, n * sizeof(half_t), st);
        hipMemsetAsync(ck.buf, 0, n * sizeof(half_t), st);
        k_moe_direct_w13_situ<<<dim3((inter + 3) / 4, B * top_k), 256, 0, st>>>(
            exps, topk_ids, x, reinterpret_cast<half_t*>(ck.buf), B, top_k, D, inter, beta, lb);
        (dec_f16() ? dec::k906_dec_w13<true> : dec::k906_dec_w13<false>)<<<g, 256, 0, st>>>(exps, topk_ids, x, act, B, top_k, D, inter, beta, lb);
        k906_cmp<half_t><<<1, 256, 0, st>>>(act, reinterpret_cast<const half_t*>(ck.buf), n, 2, dev, B, inter);
        ++ck.calls;
        return;
    }
    (dec_f16() ? dec::k906_dec_w13<true> : dec::k906_dec_w13<false>)<<<g, 256, 0, st>>>(exps, topk_ids, x, act, B, top_k, D, inter, beta, lb);
}

inline void direct_w2(const GpuExpertDesc* exps, const int32_t* topk_ids, const half_t* act, float* y, int B,
                      int top_k, int D, int inter, hipStream_t st) {
    if (!dec_fast_ok(D, inter)) {
        k_moe_direct_w2_par<<<dim3((D + 7) / 8, B * top_k), 256, 0, st>>>(exps, topk_ids, act, y, B, top_k, D, inter);
        return;
    }
    const dim3 g((D + dec::kRowsPerWG - 1) / dec::kRowsPerWG, B * top_k);
    static CheckState cs[2];
    int dev = 0;
    hipGetDevice(&dev);
    CheckState& ck = cs[dev & 1];
    if (check_on() && ck.calls < 3) {
        const size_t n = static_cast<size_t>(B) * top_k * D;
        ck.ensure(n * sizeof(float));
        k_moe_direct_w2_par<<<dim3((D + 7) / 8, B * top_k), 256, 0, st>>>(exps, topk_ids, act,
                                                                         reinterpret_cast<float*>(ck.buf), B, top_k,
                                                                         D, inter);
        (dec_f16() ? dec::k906_dec_w2<true> : dec::k906_dec_w2<false>)<<<g, 256, 0, st>>>(exps, topk_ids, act, y, B, top_k, D, inter);
        k906_cmp<float><<<1, 256, 0, st>>>(y, reinterpret_cast<const float*>(ck.buf), n, 3, dev, B, D);
        ++ck.calls;
        return;
    }
    (dec_f16() ? dec::k906_dec_w2<true> : dec::k906_dec_w2<false>)<<<g, 256, 0, st>>>(exps, topk_ids, act, y, B, top_k, D, inter);
}

}  // namespace ink906
}  // namespace strata::inkling2::hip
