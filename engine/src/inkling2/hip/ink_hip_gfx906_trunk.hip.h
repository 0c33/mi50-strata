// ink_hip_gfx906_trunk.hip.h - 2026-11-23 (Strata-GFX906: Inkling-2-Mini on 2x MI50, gfx906): the decode (B=1) trunk
// kernels that ran as ONE workgroup per token. Same signatures and outputs as the stock kernels in ink_hip_ops.hip.h;
// the launch sites pick them with trunk_on() (gfx906 and STRATA_INK906 != 0).
//
// Why the stock kernels lose (rocprofv3, split 0.5, B=1, per token):
// - k1_attn_res_mix_norm_fused 44 x 18.7 us, k1_attn_res_mix 44 x 16.8 us, k1_attn_res_mix_multi<4> 24 x 21.4 us.
//   Pass 1 loops over up to 13 depth states with two __syncthreads() each (up to 26 rounds on one CU) for a few KB.
// - k4_moe_router_topk 48 x 16.3 us. Top-8 is 8 rounds of shuffle argmax + 2 __syncthreads() each.
//
// Here:
// - AttnRes pass 1 is one sweep over D that keeps ss and the query dots of every state in registers, then ONE block
//   reduction. Pass 2 (softmax, mix, norm) is the stock code.
// - The router is a rank-based top-k: each of the 128 lanes counts the scores that beat its own (ties: smaller expert id
//   wins, as stock), so ranks 0..K-1 write themselves; one barrier.
// - Outputs equal the stock ones up to fp32 summation order (AttnRes pass 1, router weight sum); the router picks the
//   same experts in the same order.
#pragma once

#include <cstdlib>
#include <cstring>

#include "ink_hip_ops.hip.h"

namespace strata::inkling2::hip {
namespace ink906 {

inline bool trunk_on() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_INK906");
        if (e && e[0] == '0') return false;
        int dev = 0;
        (void)hipGetDevice(&dev);
        hipDeviceProp_t p{};
        if (hipGetDeviceProperties(&p, dev) != hipSuccess) return false;
        return std::strncmp(p.gcnArchName, "gfx906", 6) == 0;
    }();
    return v;
}

// The AttnRes rewrites below are NOT faster at B=1 (measured 17.8-37 us vs stock 16.8-21.4 us): a single workgroup on
// one CU is bound by that CU's memory-level parallelism and the dependent load/reduce/load chain, not by syncs or
// shuffle reductions. Kept for a later multi-workgroup (Gram-matrix) version; off unless STRATA_INK906_ATTNRES=1.
inline bool attnres_on() {
    static const bool v = [] { const char* e = std::getenv("STRATA_INK906_ATTNRES"); return trunk_on() && e && e[0] == '1'; }();
    return v;
}

namespace trunk {

constexpr int kMaxStates = 13;  // BlockPtrs12 + cur

// Wave64 sum by DPP (kernels/pth_dec/pth_dec.cu, proven on gfx906): butterfly in rows of 16, row_bcast15/31, total in
// lane 63, returned wave-uniform. The stock wave32_sum is 5 chained ds_bpermute shuffles; pass 1 reduces up to 65
// values with it one after another (~11 us of the 18-28 us these kernels took at B=1).
template <int CTRL, int ROW_MASK>
__device__ __forceinline__ float t906_dpp(float old, float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(__builtin_bit_cast(int, old), __builtin_bit_cast(int, v),
                                                                 CTRL, ROW_MASK, 0xF, false));
}
__device__ __forceinline__ float t906_wave_sum(float v) {
    v += t906_dpp<0xB1, 0xF>(0.f, v);
    v += t906_dpp<0x4E, 0xF>(0.f, v);
    v += t906_dpp<0x141, 0xF>(0.f, v);
    v += t906_dpp<0x140, 0xF>(0.f, v);
    v += t906_dpp<0x142, 0xA>(0.f, v);
    v += t906_dpp<0x143, 0xC>(0.f, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 63));
}


// Pass 1 of every AttnRes kernel: s_ir[s] = 1/rms(state s), s_w[q][s] = dot(state s, query q) * s_ir[s] / sqrt(D).
template <int NQ>
__device__ __forceinline__ void attnres_pass1(const BlockPtrs12& bp, int n_blocks, const float* __restrict__ cur,
                                              const float* const (&qrow)[NQ], int m, int D, float* s_ir,
                                              float (*s_w)[16]) {
    const int tid = threadIdx.x;
    const int n_states = n_blocks + 1;
    const int d4 = D >> 2;
    // All state rows of an iteration are loaded before any math (the stock loop over a runtime n_states serialises a
    // full memory latency per state on one CU). Unused slots (s >= n_states) read cur and are masked to 0.
    const float* sp[kMaxStates];
#pragma unroll
    for (int s = 0; s < kMaxStates; ++s)
        sp[s] = ((s < n_blocks) ? bp.p[s < 12 ? s : 11] : cur) + static_cast<size_t>(m) * D;
    float ss[kMaxStates];
    float dt[NQ][kMaxStates];
#pragma unroll
    for (int s = 0; s < kMaxStates; ++s) {
        ss[s] = 0.0f;
#pragma unroll
        for (int q = 0; q < NQ; ++q) dt[q][s] = 0.0f;
    }
    for (int i = tid; i < d4; i += 256) {
        float4 x[kMaxStates];
#pragma unroll
        for (int s = 0; s < kMaxStates; ++s) x[s] = reinterpret_cast<const float4*>(sp[s])[i];
        float4 qv[NQ];
#pragma unroll
        for (int q = 0; q < NQ; ++q) qv[q] = reinterpret_cast<const float4*>(qrow[q])[i];
#pragma unroll
        for (int s = 0; s < kMaxStates; ++s) {
            const float mk = (s < n_states) ? 1.0f : 0.0f;
            const float4 v = x[s];
            ss[s] = fmaf(mk, fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w))), ss[s]);
#pragma unroll
            for (int q = 0; q < NQ; ++q)
                dt[q][s] = fmaf(mk, fmaf(v.x, qv[q].x, fmaf(v.y, qv[q].y, fmaf(v.z, qv[q].z, v.w * qv[q].w))), dt[q][s]);
        }
    }
    __shared__ float s_red[4][kMaxStates * (NQ + 1)];
    const int w64 = tid >> 6;
#pragma unroll
    for (int s = 0; s < kMaxStates; ++s) {
        const float a = t906_wave_sum(ss[s]);
        if ((tid & 63) == 0) s_red[w64][s * (NQ + 1)] = a;
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            const float b = t906_wave_sum(dt[q][s]);
            if ((tid & 63) == 0) s_red[w64][s * (NQ + 1) + 1 + q] = b;
        }
    }
    __syncthreads();
    if (tid < n_states) {
        const int s = tid;
        float tss = 0.0f;
        for (int w = 0; w < 4; ++w) tss += s_red[w][s * (NQ + 1)];
        const float ir = rsqrtf(tss / static_cast<float>(D) + kRmsEps);
        s_ir[s] = ir;
        const float inv_sqrt_d = rsqrtf(static_cast<float>(D));
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            float td = 0.0f;
            for (int w = 0; w < 4; ++w) td += s_red[w][s * (NQ + 1) + 1 + q];
            s_w[q][s] = td * ir * inv_sqrt_d;
        }
    }
    __syncthreads();
}

// Pass 2 for one float4 index i: sum_s w[s] * state_s[i], all loads issued before the FMAs.
__device__ __forceinline__ float4 attnres_mix4(const BlockPtrs12& bp, int n_blocks, const float* __restrict__ cur,
                                               int m, int D, int i, const float* w /* LDS, [16] */) {
    const int n_states = n_blocks + 1;
    float4 x[kMaxStates];
#pragma unroll
    for (int s = 0; s < kMaxStates; ++s) {
        const float* p = ((s < n_blocks) ? bp.p[s < 12 ? s : 11] : cur) + static_cast<size_t>(m) * D;
        x[s] = reinterpret_cast<const float4*>(p)[i];
    }
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
    for (int s = 0; s < kMaxStates; ++s) {
        const float ws = (s < n_states) ? w[s] : 0.0f;
        a0 = fmaf(ws, x[s].x, a0); a1 = fmaf(ws, x[s].y, a1);
        a2 = fmaf(ws, x[s].z, a2); a3 = fmaf(ws, x[s].w, a3);
    }
    return make_float4(a0, a1, a2, a3);
}

// = k1_attn_res_mix (grid (n_queries, M), block 256).
__global__ void __launch_bounds__(256) k906_attn_res_mix(BlockPtrs12 bp, int n_blocks, const float* __restrict__ cur,
                                                         const float* __restrict__ queries, float* __restrict__ out,
                                                         int M, int n_queries, int D) {
    const int q = blockIdx.x;
    const int m = blockIdx.y;
    if (q >= n_queries || m >= M) return;
    const int tid = threadIdx.x;
    const int n_states = n_blocks + 1;
    __shared__ float s_scores[1][16];
    __shared__ float s_inv_rms[16];
    const float* qr[1] = {queries + static_cast<size_t>(q) * D};
    attnres_pass1<1>(bp, n_blocks, cur, qr, m, D, s_inv_rms, s_scores);
    if (tid == 0) {
        float mx = -1e30f;
        for (int s = 0; s < n_states; ++s) mx = fmaxf(mx, s_scores[0][s]);
        float sum = 0.0f;
        for (int s = 0; s < n_states; ++s) {
            s_scores[0][s] = __expf(s_scores[0][s] - mx);
            sum += s_scores[0][s];
        }
        const float inv = 1.0f / fmaxf(sum, 1e-30f);
        for (int s = 0; s < n_states; ++s) s_scores[0][s] = (s_scores[0][s] * inv) * s_inv_rms[s];
    }
    __syncthreads();
    const int d4 = D >> 2;
    float4* dst4 = reinterpret_cast<float4*>(out + (static_cast<size_t>(m) * n_queries + q) * D);
    for (int i = tid; i < d4; i += 256) dst4[i] = attnres_mix4(bp, n_blocks, cur, m, D, i, s_scores[0]);
}

// = k1_attn_res_mix_norm_fused (grid (M,), block 256, D <= 4096).
__global__ void __launch_bounds__(256) k906_attn_res_mix_norm_fused(BlockPtrs12 bp, int n_blocks,
                                                                    const float* __restrict__ cur,
                                                                    const float* __restrict__ query,
                                                                    const float* __restrict__ norm_w,
                                                                    float* __restrict__ out, int M, int D,
                                                                    float rms_eps) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int n_states = n_blocks + 1;
    const int d4 = D >> 2;
    __shared__ float s_ss[4];
    __shared__ float s_scores[1][16];
    __shared__ float s_inv_rms[16];
    __shared__ float s_out_inv;
    const float* qr[1] = {query};
    attnres_pass1<1>(bp, n_blocks, cur, qr, m, D, s_inv_rms, s_scores);
    if (tid == 0) {
        float mx = -1e30f;
        for (int s = 0; s < n_states; ++s) mx = fmaxf(mx, s_scores[0][s]);
        float sum = 0.0f;
        for (int s = 0; s < n_states; ++s) {
            s_scores[0][s] = __expf(s_scores[0][s] - mx);
            sum += s_scores[0][s];
        }
        const float inv = 1.0f / fmaxf(sum, 1e-30f);
        for (int s = 0; s < n_states; ++s) s_scores[0][s] = (s_scores[0][s] * inv) * s_inv_rms[s];
    }
    __syncthreads();
    float4 reg[4];
    float oss = 0.0f;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int i = tid + it * 256;
        if (i < d4) {
            const float4 a = attnres_mix4(bp, n_blocks, cur, m, D, i, s_scores[0]);
            reg[it] = a;
            oss = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, oss))));
        }
    }
    oss = t906_wave_sum(oss);
    if ((tid & 63) == 0) s_ss[tid >> 6] = oss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 4; ++w) tot += s_ss[w];
        s_out_inv = rsqrtf(tot / static_cast<float>(D) + rms_eps);
    }
    __syncthreads();
    const float oinv = s_out_inv;
    const float4* nw4 = reinterpret_cast<const float4*>(norm_w);
    float4* dst4 = reinterpret_cast<float4*>(out + static_cast<size_t>(m) * D);
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int i = tid + it * 256;
        if (i < d4) {
            const float4 v = reg[it];
            const float4 ww = nw4[i];
            dst4[i] = make_float4(v.x * oinv * ww.x, v.y * oinv * ww.y, v.z * oinv * ww.z, v.w * oinv * ww.w);
        }
    }
}

// = k1_attn_res_mix_multi<NQ> (grid (M,), block 256).
template <int NQ>
__global__ void __launch_bounds__(256) k906_attn_res_mix_multi(BlockPtrs12 bp, int n_blocks,
                                                               const float* __restrict__ cur,
                                                               const float* __restrict__ queries,
                                                               float* __restrict__ out, int M, int D) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int n_states = n_blocks + 1;
    const int d4 = D >> 2;
    __shared__ float s_w[NQ][16];
    __shared__ float s_ir[16];
    const float* qr[NQ];
#pragma unroll
    for (int q = 0; q < NQ; ++q) qr[q] = queries + static_cast<size_t>(q) * D;
    attnres_pass1<NQ>(bp, n_blocks, cur, qr, m, D, s_ir, s_w);
    if (tid < NQ) {
        const int q = tid;
        float mx = -1e30f;
        for (int s = 0; s < n_states; ++s) mx = fmaxf(mx, s_w[q][s]);
        float sum = 0.0f;
        for (int s = 0; s < n_states; ++s) {
            s_w[q][s] = __expf(s_w[q][s] - mx);
            sum += s_w[q][s];
        }
        const float inv = 1.0f / fmaxf(sum, 1e-30f);
        for (int s = 0; s < n_states; ++s) s_w[q][s] = (s_w[q][s] * inv) * s_ir[s];
    }
    __syncthreads();
    for (int i = tid; i < d4; i += 256) {
        float a0[NQ], a1[NQ], a2[NQ], a3[NQ];
#pragma unroll
        for (int q = 0; q < NQ; ++q) { a0[q] = 0.0f; a1[q] = 0.0f; a2[q] = 0.0f; a3[q] = 0.0f; }
        float4 x[kMaxStates];
#pragma unroll
        for (int s = 0; s < kMaxStates; ++s) {
            const float* p = ((s < n_blocks) ? bp.p[s < 12 ? s : 11] : cur) + static_cast<size_t>(m) * D;
            x[s] = reinterpret_cast<const float4*>(p)[i];
        }
#pragma unroll
        for (int s = 0; s < kMaxStates; ++s) {
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                const float w = (s < n_states) ? s_w[q][s] : 0.0f;
                a0[q] = fmaf(w, x[s].x, a0[q]); a1[q] = fmaf(w, x[s].y, a1[q]);
                a2[q] = fmaf(w, x[s].z, a2[q]); a3[q] = fmaf(w, x[s].w, a3[q]);
            }
        }
#pragma unroll
        for (int q = 0; q < NQ; ++q)
            reinterpret_cast<float4*>(out + (static_cast<size_t>(m) * NQ + q) * D)[i] = make_float4(a0[q], a1[q], a2[q], a3[q]);
    }
}

// = k4_moe_router_topk (grid (M,), block 128, 128 experts, K_top <= 16): rank-based top-k, identical selection/order.
__global__ void __launch_bounds__(128) k906_router_topk(const float* __restrict__ logits, const float* __restrict__ bias,
                                                        int32_t* __restrict__ topk_ids,
                                                        float* __restrict__ topk_weights, int M, int K_top,
                                                        float route_scale) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int e = threadIdx.x;
    __shared__ float s_sc[128];
    __shared__ float s_prob[128];
    __shared__ int32_t s_id[16];
    const float lg = logits[static_cast<size_t>(m) * 128 + e];
    float p = 1.0f / (1.0f + __expf(-lg));
    if (!(p == p)) p = 0.0f;
    float sc = p + (bias ? bias[e] : 0.0f);
    if (!(sc == sc)) sc = -1e29f;
    s_sc[e] = sc;
    s_prob[e] = p;
    __syncthreads();
    int rank = 0;
#pragma unroll 8
    for (int j = 0; j < 128; ++j) {
        const float o = s_sc[j];
        rank += (o > sc || (o == sc && j < e)) ? 1 : 0;
    }
    if (rank < K_top) s_id[rank] = e;
    __syncthreads();
    if (e < 64) {  // wave 0: the K_top <= 16 winners and their weight sum
        const int k = e;
        const int id = (k < K_top) ? s_id[k] : 0;
        const float w = (k < K_top) ? s_prob[id] : 0.0f;
        const float wsum = t906_wave_sum(w);
        if (k < K_top) {
            topk_ids[m * K_top + k] = id;
            topk_weights[m * K_top + k] = w * (route_scale / (wsum + 1e-20f));
        }
    }
}

}  // namespace trunk
}  // namespace ink906
}  // namespace strata::inkling2::hip
