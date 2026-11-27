// ink_hip_gfx906_fa.hip.h - Strata-GFX906: tiled flash-attention for prompt reading on gfx906 (2026-11-24).
//
// Why: on gfx906 a prompt chunk's attention runs k3_flash_swa_gqa (the RDNA WMMA prefill kernel is off for gfx906):
// "1 Wave32 per (qh, m) ... ZERO LDS", so every query of every head walks its whole window key by key and re-reads K/V
// (~3 GB per SWA visit per 512-token chunk). Profile, 2k prompt: 1.17 s of card 0's 4.12 s (28 %), ~0.8 TFLOPS.
//
// This kernel: one 256-thread block per (KV head, 32 consecutive queries) holds the 32 x G query rows of that KV head's
// GQA group (G = 3 for Inkling: 96 rows), scaled to fp16 in LDS. Key tiles of 64 positions: K and V dequantized to fp16
// in LDS (rows padded to 65 words). Scores: lane = key, 64 fdot2 per row; mask, relative bias and an online softmax per
// row with wave64 reductions; P.V: lane = 2 output dims, P broadcast by readlane. Semantics copied from k3_flash_swa_gqa:
// q * 1/sqrt(128), keys [k_start(pos), pos] with k_start = pos - swa + 1 for SWA, the ring index kp % swa, 64-token pages,
// per-token FP8 scales, rel_bias[m, qh, dist] for dist < max_rel, the sink as the softmax's starting max with weight 1,
// sigmoid gate, fp32 output. Differences: Q and K are rounded to fp16 for fdot2 (the stock kernel keeps fp32); P.V in
// fp32. Needs one slot and contiguous positions (prompt chunks); else the stock kernel runs.
// STRATA_INK906_FA=0 turns it off; STRATA_INK906_CHECK=1 compares its first 3 calls with the stock kernel.
#pragma once

#include <cstdlib>
#include <cstring>

namespace strata::inkling2::hip {
namespace ink906 {
namespace fa {

constexpr int QT = 32;        // queries per block (G = 3 uses 16: 24 rows per wave spilled 110 VGPRs)
template <int G> constexpr int qt_for() { return G == 3 ? 16 : QT; }
constexpr int KT = 64;        // keys per tile = lanes of a wave
constexpr int HD = 128;       // head_dim
constexpr int HW = HD / 2;    // fp16-pair words per row
constexpr int KS = HW + 1;    // LDS stride (words) of K and V rows: lane-per-row reads hit distinct banks

inline bool on() {
    static const bool v = [] {
        const char* a = std::getenv("STRATA_INK906");
        const char* b = std::getenv("STRATA_INK906_FA");
        return !(a && a[0] == '0') && !(b && b[0] == '0');
    }();
    return v;
}

typedef _Float16 fh2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ uint32_t f2h2(float a, float b) {
    fh2 v;
    v.x = static_cast<_Float16>(a);
    v.y = static_cast<_Float16>(b);
    return __builtin_bit_cast(uint32_t, v);
}
__device__ __forceinline__ float2 h2f2(uint32_t w) {
    const fh2 v = __builtin_bit_cast(fh2, w);
    return make_float2(static_cast<float>(v.x), static_cast<float>(v.y));
}
__device__ __forceinline__ float fa_wave_max(float v) {
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 64));
    return v;
}
__device__ __forceinline__ float fa_wave_sum(float v) {
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
    return v;
}
__device__ __forceinline__ uint32_t fp8x2_h2(uint32_t w, int sh, float sc) {   // bytes sh/8, sh/8+1 of w -> fp16 pair
    return f2h2(e4m3fn_to_f32(static_cast<uint8_t>((w >> sh) & 0xFFu)) * sc,
                e4m3fn_to_f32(static_cast<uint8_t>((w >> (sh + 8)) & 0xFFu)) * sc);
}

template <bool FP8, int G>
__global__ void __launch_bounds__(256) k906_fa_prefill(
    const float* __restrict__ Q, const float* __restrict__ gate, const float* __restrict__ rel_bias,
    const float* __restrict__ sink_logit, int slot, int pos0,
    const int32_t* __restrict__ page_table, int max_pages_per_slot,
    const void* __restrict__ k_pool, const void* __restrict__ v_pool,
    const float* __restrict__ k_scales, const float* __restrict__ v_scales,
    float* __restrict__ O, int M, int n_q_heads, int n_kv_heads, int swa_window, int max_rel) {
    constexpr int QB = qt_for<G>();
    constexpr int R = QB * G;     // rows of this block: row r = query qi * G + head g
    constexpr int RW = R / 4;     // rows per wave
    static_assert(R % 4 == 0, "rows must split over the 4 waves");
    static_assert(R * HW * 4 + 2 * KT * KS * 4 <= 65536, "LDS budget");
    __shared__ uint32_t sQ[R * HW];
    __shared__ uint32_t sK[KT * KS];
    __shared__ uint32_t sV[KT * KS];

    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const int kvh = blockIdx.x;
    const int m0 = blockIdx.y * QB;
    const int nq = (M - m0 < QB) ? (M - m0) : QB;
    if (nq <= 0) return;
    const int p_first = pos0 + m0, p_last = pos0 + m0 + nq - 1;
    const int kv_elems = n_kv_heads * HD;
    const float scale = rsqrtf(static_cast<float>(HD));

    for (int i = tid; i < R * (HD / 4); i += 256) {     // Q rows -> LDS, scaled, fp16
        const int r = i / (HD / 4), c4 = i % (HD / 4);
        const int qi = r / G, g = r % G;
        float4 qv = make_float4(0.f, 0.f, 0.f, 0.f);
        if (qi < nq)
            qv = *reinterpret_cast<const float4*>(Q + (static_cast<size_t>(m0 + qi) * n_q_heads + kvh * G + g) * HD + c4 * 4);
        sQ[r * HW + c4 * 2] = f2h2(qv.x * scale, qv.y * scale);
        sQ[r * HW + c4 * 2 + 1] = f2h2(qv.z * scale, qv.w * scale);
    }

    float mrow[RW], lrow[RW], o0[RW], o1[RW];
#pragma unroll
    for (int i = 0; i < RW; ++i) {
        const int r = wave * RW + i, qi = r / G, g = r % G;
        const bool ok = qi < nq;
        mrow[i] = (sink_logit && ok) ? sink_logit[static_cast<size_t>(m0 + qi) * n_q_heads + kvh * G + g] : -1e30f;
        lrow[i] = (sink_logit && ok) ? 1.0f : 0.0f;
        o0[i] = 0.f;
        o1[i] = 0.f;
    }

    const int k_lo = (swa_window > 0 && p_first >= swa_window) ? (p_first - swa_window + 1) : 0;
    const int k_hi = p_last;
    const int32_t* pt = page_table + static_cast<size_t>(slot) * max_pages_per_slot;

    for (int kt0 = k_lo; kt0 <= k_hi; kt0 += KT) {
        __syncthreads();                                   // the previous tile's reads (and the Q writes) are done
        {   // K and V tile -> LDS: thread t loads key j = t >> 2, dims (t & 3) * 32 .. +31
            const int j = tid >> 2, c = tid & 3;
            const int kp = kt0 + j;
            uint32_t* dk = &sK[j * KS + c * 16];
            uint32_t* dv = &sV[j * KS + c * 16];
            if (kp <= k_hi) {
                const int ring_p = (swa_window > 0) ? (kp % swa_window) : kp;
                const int phys = pt[ring_p >> 6];
                const size_t tok = static_cast<size_t>(phys) * 64 + (ring_p & 63);
                const size_t base = tok * kv_elems + static_cast<size_t>(kvh) * HD + c * 32;
                if constexpr (FP8) {
                    const float ks = k_scales ? k_scales[tok] : 1.0f;
                    const float vs = v_scales ? v_scales[tok] : 1.0f;
                    const uint4* kq = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(k_pool) + base);
                    const uint4* vq = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(v_pool) + base);
                    const uint4 ka = kq[0], kb = kq[1], va = vq[0], vb = vq[1];
                    const uint32_t kw[8] = {ka.x, ka.y, ka.z, ka.w, kb.x, kb.y, kb.z, kb.w};
                    const uint32_t vw[8] = {va.x, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w};
#pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        dk[2 * w] = fp8x2_h2(kw[w], 0, ks);
                        dk[2 * w + 1] = fp8x2_h2(kw[w], 16, ks);
                        dv[2 * w] = fp8x2_h2(vw[w], 0, vs);
                        dv[2 * w + 1] = fp8x2_h2(vw[w], 16, vs);
                    }
                } else {
                    const uint4* kq = reinterpret_cast<const uint4*>(static_cast<const half_t*>(k_pool) + base);
                    const uint4* vq = reinterpret_cast<const uint4*>(static_cast<const half_t*>(v_pool) + base);
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const uint4 a = kq[w], b = vq[w];
                        dk[4 * w] = a.x; dk[4 * w + 1] = a.y; dk[4 * w + 2] = a.z; dk[4 * w + 3] = a.w;
                        dv[4 * w] = b.x; dv[4 * w + 1] = b.y; dv[4 * w + 2] = b.z; dv[4 * w + 3] = b.w;
                    }
                }
            } else {
#pragma unroll
                for (int w = 0; w < 16; ++w) { dk[w] = 0u; dv[w] = 0u; }
            }
        }
        __syncthreads();

        const int kp = kt0 + lane;                         // scores: lane = key
        float s[RW];
#pragma unroll
        for (int i = 0; i < RW; ++i) s[i] = 0.f;
#pragma unroll 2
        for (int w = 0; w < HW; ++w) {
            const fh2 kw = __builtin_bit_cast(fh2, sK[lane * KS + w]);
#pragma unroll
            for (int i = 0; i < RW; ++i)
                s[i] = __builtin_amdgcn_fdot2(__builtin_bit_cast(fh2, sQ[(wave * RW + i) * HW + w]), kw, s[i], false);
        }
#pragma unroll
        for (int i = 0; i < RW; ++i) {                     // mask, relative bias, online softmax per row
            const int r = wave * RW + i, qi = r / G, g = r % G;
            const int pq = pos0 + m0 + qi;
            const int kstart = (swa_window > 0 && pq >= swa_window) ? (pq - swa_window + 1) : 0;
            const bool valid = (qi < nq) && (kp >= kstart) && (kp <= pq);
            float sc = s[i];
            if (valid && rel_bias) {
                const int dist = pq - kp;
                if (dist < max_rel) sc += rel_bias[(static_cast<size_t>(m0 + qi) * n_q_heads + kvh * G + g) * max_rel + dist];
            }
            sc = valid ? sc : -1e30f;
            const float mnew = fmaxf(mrow[i], fa_wave_max(sc));
            const float alpha = __expf(mrow[i] - mnew);
            const float p = valid ? __expf(sc - mnew) : 0.f;
            lrow[i] = fmaf(lrow[i], alpha, fa_wave_sum(p));
            mrow[i] = mnew;
            o0[i] *= alpha;
            o1[i] *= alpha;
            s[i] = p;
        }
        for (int j = 0; j < KT; ++j) {                     // P.V: lane = dims 2*lane, 2*lane + 1
            const float2 v = h2f2(sV[j * KS + lane]);
#pragma unroll
            for (int i = 0; i < RW; ++i) {
                const float pj = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(s[i]), j));
                o0[i] = fmaf(pj, v.x, o0[i]);
                o1[i] = fmaf(pj, v.y, o1[i]);
            }
        }
    }

#pragma unroll
    for (int i = 0; i < RW; ++i) {                         // epilogue: normalize, gate, store fp32
        const int r = wave * RW + i, qi = r / G, g = r % G;
        if (qi >= nq) continue;
        const size_t row = (static_cast<size_t>(m0 + qi) * n_q_heads + kvh * G + g) * HD + 2 * lane;
        const float inv = 1.0f / fmaxf(lrow[i], 1e-30f);
        float a = o0[i] * inv, b = o1[i] * inv;
        if (gate) {
            const float2 gv = *reinterpret_cast<const float2*>(gate + row);
            a *= 1.0f / (1.0f + __expf(-gv.x));
            b *= 1.0f / (1.0f + __expf(-gv.y));
        }
        *reinterpret_cast<float2*>(O + row) = make_float2(a, b);
    }
}

// The shapes this kernel covers: head_dim 128, G = n_q / n_kv in {1, 2, 3}, a prompt chunk of >= 32 tokens.
inline bool usable(int n_q_heads, int n_kv_heads, int head_dim, int B) {
    if (!on() || head_dim != HD || n_kv_heads <= 0 || n_q_heads % n_kv_heads != 0 || B < 32) return false;
    const int g = n_q_heads / n_kv_heads;
    return g >= 1 && g <= 3;
}

template <bool FP8>
inline void launch(const float* Q, const float* gate, const float* rel_bias, const float* sink_logit, int slot, int pos0,
                   const int32_t* page_table, int max_pages_per_slot, const void* k_pool, const void* v_pool,
                   const float* k_scales, const float* v_scales, float* O, int M, int n_q_heads, int n_kv_heads,
                   int swa_window, int max_rel, hipStream_t st) {
    const int g = n_q_heads / n_kv_heads;
    const int qb = (g == 3) ? qt_for<3>() : QT;
    const dim3 grid(n_kv_heads, (M + qb - 1) / qb);
#define INK906_FA_LAUNCH(GG) k906_fa_prefill<FP8, GG><<<grid, 256, 0, st>>>(Q, gate, rel_bias, sink_logit, slot, pos0, \
        page_table, max_pages_per_slot, k_pool, v_pool, k_scales, v_scales, O, M, n_q_heads, n_kv_heads, swa_window, max_rel)
    if (g == 3) INK906_FA_LAUNCH(3);
    else if (g == 2) INK906_FA_LAUNCH(2);
    else INK906_FA_LAUNCH(1);
#undef INK906_FA_LAUNCH
}

}  // namespace fa
}  // namespace ink906
}  // namespace strata::inkling2::hip
