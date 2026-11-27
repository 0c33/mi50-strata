// ink_hip_gfx906_attn.hip.h - 2026-11-23 (Strata-GFX906: Inkling-2-Mini on 2x MI50, gfx906): flash-decoding for long
// contexts at B <= 4. STRATA-INKLING-3 Build C.
//
// Why the stock kernel loses (k3_flash_splitkv_part<.,4> + k3_flash_splitkv_reduce<4>):
// - Measured, split 0.5: decode 44.5 tok/s at 512, 32.2 at 16k, 13.9 at 61k; the global layers cost +0.8 ms per 1k
//   tokens of context per token.
// - The grid is (24 query heads, B, 4 splits) = 96 workgroups. Each 32-lane group walks one token at a time (paged
//   K/V load, 5-shuffle dot, online softmax), so every token is a dependent HBM round trip (~2 us measured).
// - Each KV head is read again by each of its 3 query heads (GQA 24/8).
//
// Here:
// - Workgroups: one per (KV head, split), serving the G = 3 query heads of the KV head, so K/V is read once.
//   Splits = ceil(kv / 512), up to 128, i.e. ~960 workgroups at 61k.
// - Tiles of 64 tokens, three phases:
//   A: scores; 4 threads per token, 32 dims each, all G heads, + relative-position bias.
//   B: online softmax; one wave64 per head, DPP max/sum over the 64 tokens.
//   C: V accumulation; 64 dim pairs x 4 token groups, the G heads share each V load.
// - Output: the stock partial format [M, n_q, splits, 130] (o[128], max, sum), with the sink as the split-0 initial
//   (max = sink, sum = 1).
// - Reduce: runtime split count, skips empty splits, applies sigmoid(gate). Same math as stock; fp32 throughout.
//
// The dispatch uses it for global layers once the context passes 2048 tokens. SWA layers (window 1024) keep stock.
#pragma once

#include "ink_hip_ops.hip.h"

namespace strata::inkling2::hip {
namespace ink906 {
namespace attn {

constexpr int kTile = 64;
constexpr int kMaxG = 4;
constexpr int kMaxSplits = 128;

inline int splits_for(int total_kv) {
    const int s = (total_kv + 511) / 512;
    return s < 1 ? 1 : (s > kMaxSplits ? kMaxSplits : s);
}

template <int CTRL, int ROW_MASK>
__device__ __forceinline__ float dpp_f(float old, float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(__builtin_bit_cast(int, old), __builtin_bit_cast(int, v),
                                                                 CTRL, ROW_MASK, 0xF, false));
}
__device__ __forceinline__ float wave_sum(float v) {
    v += dpp_f<0xB1, 0xF>(0.f, v);
    v += dpp_f<0x4E, 0xF>(0.f, v);
    v += dpp_f<0x141, 0xF>(0.f, v);
    v += dpp_f<0x140, 0xF>(0.f, v);
    v += dpp_f<0x142, 0xA>(0.f, v);
    v += dpp_f<0x143, 0xC>(0.f, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 63));
}
__device__ __forceinline__ float wave_max(float v) {
    const float ninf = -1e30f;
    v = fmaxf(v, dpp_f<0xB1, 0xF>(ninf, v));
    v = fmaxf(v, dpp_f<0x4E, 0xF>(ninf, v));
    v = fmaxf(v, dpp_f<0x141, 0xF>(ninf, v));
    v = fmaxf(v, dpp_f<0x140, 0xF>(ninf, v));
    v = fmaxf(v, dpp_f<0x142, 0xA>(ninf, v));
    v = fmaxf(v, dpp_f<0x143, 0xC>(ninf, v));
    return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 63));
}

template <bool FP8_KV>
__global__ void __launch_bounds__(256) k906_flashdec_part(
    const float* __restrict__ Q, const float* __restrict__ rel_bias, const float* __restrict__ sink_logit,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ pos, const int32_t* __restrict__ page_table,
    int max_pages_per_slot, const void* __restrict__ k_pool, const void* __restrict__ v_pool,
    const float* __restrict__ k_scales, const float* __restrict__ v_scales, float* __restrict__ partials, int M,
    int n_q_heads, int n_kv_heads, int swa_window, int max_rel, int n_splits) {
    const int kvh = blockIdx.x, m = blockIdx.y, sp = blockIdx.z;
    if (kvh >= n_kv_heads || m >= M || sp >= n_splits) return;
    const int G = n_q_heads / n_kv_heads;
    const int tid = threadIdx.x;
    const int slot = slot_ids[m];
    const int cur_pos = pos[m];
    const int k_start = (swa_window > 0 && cur_pos >= swa_window) ? (cur_pos - swa_window + 1) : 0;
    const int total_kv = cur_pos - k_start + 1;
    const int chunk = (total_kv + n_splits - 1) / n_splits;
    const int sp_beg = k_start + sp * chunk;
    const int sp_end = min(cur_pos + 1, sp_beg + chunk);
    const int elems = n_kv_heads * 128;
    const int32_t* pt_row = page_table + slot * max_pages_per_slot;

    __shared__ float sQ[kMaxG][128];
    __shared__ float sSc[kMaxG][kTile];
    __shared__ float sP[kMaxG][kTile];
    __shared__ float sAlpha[kMaxG], sMax[kMaxG], sSum[kMaxG];
    __shared__ int sTok[kTile];
    __shared__ float sKs[kTile], sVs[kTile];
    __shared__ float sO[4][kMaxG][128];

    const float qscale = rsqrtf(128.0f);
    for (int i = tid; i < G * 128; i += 256) {
        const int h = i >> 7, d = i & 127;
        sQ[h][d] = Q[(static_cast<size_t>(m) * n_q_heads + kvh * G + h) * 128 + d] * qscale;
    }
    if (tid < G) {
        const bool has_sink = (sp == 0 && sink_logit != nullptr);
        sMax[tid] = has_sink ? sink_logit[static_cast<size_t>(m) * n_q_heads + kvh * G + tid] : -1e30f;
        sSum[tid] = has_sink ? 1.0f : 0.0f;
    }
    const int dp = tid & 63, tg = tid >> 6;
    float o[kMaxG][2];
#pragma unroll
    for (int h = 0; h < kMaxG; ++h) { o[h][0] = 0.0f; o[h][1] = 0.0f; }
    __syncthreads();

    for (int t0 = sp_beg; t0 < sp_end; t0 += kTile) {
        const int nt = min(kTile, sp_end - t0);
        if (tid < kTile) {
            int tb = -1;
            if (tid < nt) {
                const int kp = t0 + tid;
                const int ring_p = (swa_window > 0) ? (kp % swa_window) : kp;
                const int phys = pt_row[ring_p >> 6];
                tb = phys * 64 + (ring_p & 63);
                if constexpr (FP8_KV) {
                    sKs[tid] = k_scales ? k_scales[tb] : 1.0f;
                    sVs[tid] = v_scales ? v_scales[tb] : 1.0f;
                }
            }
            sTok[tid] = tb;
        }
        __syncthreads();

        // Phase A: scores for the G heads; token j = tid >> 2, dims 32*part .. +31.
        {
            const int j = tid >> 2, part = tid & 3;
            const int tb = sTok[j];
            float acc[kMaxG];
#pragma unroll
            for (int h = 0; h < kMaxG; ++h) acc[h] = 0.0f;
            if (tb >= 0) {
                const size_t base = static_cast<size_t>(tb) * elems + kvh * 128 + 32 * part;
                float kf[32];
                if constexpr (FP8_KV) {
                    const uint4* kp4 = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(k_pool) + base);
                    const uint4 a = kp4[0], b = kp4[1];
                    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                    const float ks = sKs[j];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        kf[4 * i + 0] = e4m3fn_to_f32(static_cast<uint8_t>(w[i] & 0xFFu)) * ks;
                        kf[4 * i + 1] = e4m3fn_to_f32(static_cast<uint8_t>((w[i] >> 8) & 0xFFu)) * ks;
                        kf[4 * i + 2] = e4m3fn_to_f32(static_cast<uint8_t>((w[i] >> 16) & 0xFFu)) * ks;
                        kf[4 * i + 3] = e4m3fn_to_f32(static_cast<uint8_t>(w[i] >> 24)) * ks;
                    }
                } else {
                    const uint4* kp4 = reinterpret_cast<const uint4*>(static_cast<const half_t*>(k_pool) + base);
                    const uint4 a = kp4[0], b = kp4[1], c = kp4[2], e = kp4[3];
                    const uint32_t w[16] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, c.x, c.y, c.z, c.w, e.x, e.y, e.z, e.w};
#pragma unroll
                    for (int i = 0; i < 16; ++i) h2_unpack(w[i], kf[2 * i], kf[2 * i + 1]);
                }
#pragma unroll
                for (int h = 0; h < kMaxG; ++h) {
                    if (h < G) {
                        const float* qh = &sQ[h][32 * part];
                        float s = 0.0f;
#pragma unroll
                        for (int d = 0; d < 32; ++d) s = fmaf(qh[d], kf[d], s);
                        acc[h] = s;
                    }
                }
            }
#pragma unroll
            for (int h = 0; h < kMaxG; ++h) {
                acc[h] += __shfl_xor(acc[h], 1);
                acc[h] += __shfl_xor(acc[h], 2);
            }
            if (part == 0) {
#pragma unroll
                for (int h = 0; h < kMaxG; ++h) {
                    if (h < G) {
                        float sc = -1e30f;
                        if (tb >= 0) {
                            sc = acc[h];
                            const int dist = cur_pos - (t0 + j);
                            if (rel_bias && dist < max_rel)
                                sc += rel_bias[(static_cast<size_t>(m) * n_q_heads + kvh * G + h) * max_rel + dist];
                        }
                        sSc[h][j] = sc;
                    }
                }
            }
        }
        __syncthreads();

        // Phase B: online softmax; wave w = head w, lane = token.
        {
            const int w = tid >> 6, l = tid & 63;
            if (w < G) {
                const bool valid = l < nt;
                const float sc = valid ? sSc[w][l] : -1e30f;
                const float tmax = wave_max(sc);
                const float old_max = sMax[w];
                const float new_max = fmaxf(old_max, tmax);
                const float p = valid ? __expf(sc - new_max) : 0.0f;
                const float tsum = wave_sum(p);
                sP[w][l] = p;
                if (l == 0) {
                    const float alpha = __expf(old_max - new_max);
                    sAlpha[w] = alpha;
                    sSum[w] = fmaf(sSum[w], alpha, tsum);
                    sMax[w] = new_max;
                }
            }
        }
        __syncthreads();

        // Phase C: V accumulation; thread = dims 2dp, 2dp+1 of token group tg.
        {
#pragma unroll
            for (int h = 0; h < kMaxG; ++h) {
                if (h < G) {
                    const float a = sAlpha[h];
                    o[h][0] *= a;
                    o[h][1] *= a;
                }
            }
            for (int j = tg; j < nt; j += 4) {
                const int tb = sTok[j];
                const size_t base = static_cast<size_t>(tb) * elems + kvh * 128 + 2 * dp;
                float v0, v1;
                if constexpr (FP8_KV) {
                    const uint16_t vw = *reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(v_pool) + base);
                    const float vs = sVs[j];
                    v0 = e4m3fn_to_f32(static_cast<uint8_t>(vw & 0xFFu)) * vs;
                    v1 = e4m3fn_to_f32(static_cast<uint8_t>(vw >> 8)) * vs;
                } else {
                    const uint32_t vw = *reinterpret_cast<const uint32_t*>(static_cast<const half_t*>(v_pool) + base);
                    h2_unpack(vw, v0, v1);
                }
#pragma unroll
                for (int h = 0; h < kMaxG; ++h) {
                    if (h < G) {
                        const float p = sP[h][j];
                        o[h][0] = fmaf(p, v0, o[h][0]);
                        o[h][1] = fmaf(p, v1, o[h][1]);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int h = 0; h < kMaxG; ++h) {
        if (h < G) {
            sO[tg][h][2 * dp] = o[h][0];
            sO[tg][h][2 * dp + 1] = o[h][1];
        }
    }
    __syncthreads();
    for (int i = tid; i < G * 128; i += 256) {
        const int h = i >> 7, d = i & 127;
        float* dst = partials + ((static_cast<size_t>(m) * n_q_heads + kvh * G + h) * n_splits + sp) * 130;
        dst[d] = sO[0][h][d] + sO[1][h][d] + sO[2][h][d] + sO[3][h][d];
    }
    if (tid < G) {
        float* dst = partials + ((static_cast<size_t>(m) * n_q_heads + kvh * G + tid) * n_splits + sp) * 130;
        dst[128] = sMax[tid];
        dst[129] = sSum[tid];
    }
}

// = k3_flash_splitkv_reduce with a runtime split count. Grid (n_q_heads, M), block 128 (one thread per dim).
__global__ void __launch_bounds__(128) k906_flashdec_reduce(const float* __restrict__ partials,
                                                            const float* __restrict__ gate_attn,
                                                            float* __restrict__ O_out, int M, int n_q_heads,
                                                            int n_splits) {
    const int qh = blockIdx.x, m = blockIdx.y, d = threadIdx.x;
    if (qh >= n_q_heads || m >= M || d >= 128) return;
    const float* base = partials + (static_cast<size_t>(m) * n_q_heads + qh) * n_splits * 130;
    float gmax = -1e30f;
    for (int s = 0; s < n_splits; ++s) gmax = fmaxf(gmax, base[s * 130 + 128]);
    float tot = 0.0f, r = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float ls = base[s * 130 + 129];
        if (ls > 0.0f) {
            const float wt = __expf(base[s * 130 + 128] - gmax);
            tot = fmaf(wt, ls, tot);
            r = fmaf(wt, base[s * 130 + d], r);
        }
    }
    r *= 1.0f / fmaxf(tot, 1e-30f);
    if (gate_attn != nullptr) r *= 1.0f / (1.0f + __expf(-gate_attn[(static_cast<size_t>(m) * n_q_heads + qh) * 128 + d]));
    O_out[(static_cast<size_t>(m) * n_q_heads + qh) * 128 + d] = r;
}

inline bool on() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_INK906_FLASHDEC");
        if (e && e[0] == '0') return false;
        const char* g = std::getenv("STRATA_INK906");
        return !(g && g[0] == '0');
    }();
    return v;
}

}  // namespace attn
}  // namespace ink906
}  // namespace strata::inkling2::hip
