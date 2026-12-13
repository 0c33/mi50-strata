// exp906.cuh - 2026-11-11 (Strata on 2x MI50, gfx906): the grouped decode experts of a verify window (the VRAM hits:
// gate/up, SwiGLU + q8_1, down) as gfx906 kernels.  Included by iq_kernels.cu (inside an anonymous namespace, after the
// existing kernels).  Opt-in: STRATA_EXP_MODE=9.
//
// Why: mode 7 (the gfx906 default) runs the gate/up at ~110 GB/s and the down at ~80-140 GB/s on an MI50 (native_expert_bench,
// real layers, 14 groups x 2 tokens: ~200 us per layer against ~26 us of weight bytes).  Measured (same bench, T 2): layer 3
// IQ2_S/IQ4_NL 161 vs 224 us, layer 20 IQ3_XXS/Q2_0 137 vs 224 us (the down 46-48 vs 70-80 us; the gate/up 93-111 vs
// 104-113 us); outputs within max|diff|/max 1-2e-3 (q8_1 requantized h flips an LSB here and there).  Formats it does not
// take (IQ4_XS gate/up) run mode 7.  Its lanes walk a row 32 at a time
// with small dependent loads per dot.  Here:
//   gate/up (grid 1280 / 32 rows x groups): 32 rows x 8 lanes per block; lane kq of a row takes slice kq (32 values) of
//     every 256-value block of the row, its raw words loaded whole (the 8 lanes of a row read adjacent bytes), decoded
//     once with the grid table in LDS, and dotted (dot4) against the group's entries' q8_1 rows, which the block copies
//     into LDS once; the row's 8 partial sums meet by DPP.
//   down (grid 2560 / 64 rows x groups): 64 rows x 4 lanes per block, 5 of the row's 20 slices per lane, the entries'
//     q8_1 h in LDS, a quad sum.
// Per 32 values (16 for IQ2_S's two scales) an int32 dot4 sum, times the weight scale and the activation's d in fp32 -
// the stock kernels' integers, another float summation order (rounding level).  The decoders are k8/gcn_tile.cuh's.
#pragma once

namespace exp906 {

struct Raw { int a, b, c, e, d; };
__device__ __forceinline__ int ld32(const void* p) { int v; __builtin_memcpy(&v, p, 4); return v; }
__device__ __forceinline__ float h2f(const int bits) { return __half2float(__ushort_as_half((unsigned short) (bits & 0xFFFF))); }
__device__ __forceinline__ int signs4(const int g, const uint32_t b4) {
    const uint32_t m01 = (b4 * 0x204081u) & 0x01010101u;
    return (int) (((uint32_t) g ^ ((m01 << 8) - m01)) + m01);
}

template <int TYPE> struct fmt;

template <> struct fmt<21> {   // IQ3_S
    static constexpr int slices_per_block = 8, table_words = 512;
    static constexpr bool two_scales = false;
    static __device__ __forceinline__ const int* table() { return (const int*) iq3s_grid; }
    static __device__ __forceinline__ int word_of(int h, int q) { return 4 * h + q; }
    static __device__ __forceinline__ Raw load(const char* x, const int blk, const int kq, const int h) {
        const block_iq3_s* b = (const block_iq3_s*) x + blk;
        Raw r;
        r.a = ld32(b->qs + 8 * kq + 4 * h);
        r.b = ld32(b->qh + (kq & 4));
        r.c = ld32(b->signs + 4 * kq);
        r.e = ld32(b->scales);
        r.d = ld32(b);
        return r;
    }
    static __device__ __forceinline__ float scale(const Raw& r, const int kq, const int) {
        return (float) (1 + 2 * ((r.e >> (4 * kq)) & 0x0F)) * h2f(r.d);
    }
    static __device__ __forceinline__ void words(const Raw& r, const int kq, const int h, const int* tab, int w[4]) {
        const int qh = (r.b >> (8 * (kq & 3))) & 0xFF;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int l = 2 * h + p;
            const int i0 = ((r.a >> (16 * p)) & 0xFF) | ((qh << (8 - 2 * l)) & 0x100);
            const int i1 = ((r.a >> (16 * p + 8)) & 0xFF) | ((qh << (7 - 2 * l)) & 0x100);
            const uint32_t s = ((uint32_t) r.c >> (8 * l)) & 0xFFu;
            w[2 * p + 0] = signs4(tab[i0], s & 0xFu);
            w[2 * p + 1] = signs4(tab[i1], s >> 4);
        }
    }
};

template <> struct fmt<22> {   // IQ2_S
    static constexpr int slices_per_block = 8, table_words = 2048;
    static constexpr bool two_scales = true;
    static __device__ __forceinline__ const int* table() { return (const int*) iq2s_grid; }
    static __device__ __forceinline__ int word_of(int h, int q) { return 4 * h + q; }
    static __device__ __forceinline__ Raw load(const char* x, const int blk, const int kq, const int) {
        const block_iq2_s* b = (const block_iq2_s*) x + blk;
        Raw r;
        r.a = ld32(b->qs + 4 * kq);
        r.b = ld32(b->qh + (kq & 4));
        r.c = ld32(b->qs + QK_K / 8 + 4 * kq);
        r.e = ld32(b->scales + (kq & 4));
        r.d = ld32(b);
        return r;
    }
    static __device__ __forceinline__ float scale(const Raw& r, const int kq, const int h) {
        const float d = h2f(r.d);
        return ((float) ((r.e >> (8 * (kq & 3) + 4 * h)) & 0x0F) * d + d / 2) / 4;
    }
    static __device__ __forceinline__ void words(const Raw& r, const int kq, const int h, const int* tab, int w[4]) {
        const int qh = (r.b >> (8 * (kq & 3))) & 0xFF;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int l = 2 * h + p;
            const int i = ((r.a >> (8 * l)) & 0xFF) | ((qh << (8 - 2 * l)) & 0x300);
            const uint32_t s = ((uint32_t) r.c >> (8 * l)) & 0xFFu;
            w[2 * p + 0] = signs4(tab[2 * i + 0], s & 0xFu);
            w[2 * p + 1] = signs4(tab[2 * i + 1], s >> 4);
        }
    }
};

template <> struct fmt<18> {   // IQ3_XXS
    static constexpr int slices_per_block = 8, table_words = 256;
    static constexpr bool two_scales = false;
    static __device__ __forceinline__ const int* table() { return (const int*) iq3xxs_grid; }
    static __device__ __forceinline__ int word_of(int h, int q) { return 4 * h + q; }
    static __device__ __forceinline__ Raw load(const char* x, const int blk, const int kq, const int h) {
        const block_iq3_xxs* b = (const block_iq3_xxs*) x + blk;
        Raw r;
        r.a = ld32(b->qs + 8 * kq + 4 * h);
        r.c = ld32(b->qs + QK_K / 4 + 4 * kq);
        r.b = 0; r.e = 0;
        r.d = ld32(b);
        return r;
    }
    static __device__ __forceinline__ float scale(const Raw& r, const int, const int) {
        const float d = h2f(r.d);
        return ((float) ((uint32_t) r.c >> 28) * d + d / 2) / 2;
    }
    static __device__ __forceinline__ void words(const Raw& r, const int, const int h, const int* tab, int w[4]) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int l = 2 * h + p;
            const uint32_t v = ((uint32_t) r.c >> (7 * l)) & 0x7Fu;
            const uint32_t s = v | ((__popc(v) & 1u) << 7);
            w[2 * p + 0] = signs4(tab[(r.a >> (16 * p)) & 0xFF], s & 0xFu);
            w[2 * p + 1] = signs4(tab[(r.a >> (16 * p + 8)) & 0xFF], s >> 4);
        }
    }
};

template <> struct fmt<20> {   // IQ4_NL
    static constexpr int slices_per_block = 1, table_words = 0;
    static constexpr bool two_scales = false;
    static __device__ __forceinline__ const int* table() { return nullptr; }
    static __device__ __forceinline__ int word_of(int h, int q) { return 2 * h + (q & 1) + 4 * (q >> 1); }
    static __device__ __forceinline__ Raw load(const char* x, const int blk, const int, const int h) {
        const block_iq4_nl* b = (const block_iq4_nl*) x + blk;
        Raw r;
        r.a = ld32(b->qs + 8 * h);
        r.b = ld32(b->qs + 8 * h + 4);
        r.c = 0; r.e = 0;
        r.d = ld32(b);
        return r;
    }
    static __device__ __forceinline__ float scale(const Raw& r, const int, const int) { return h2f(r.d); }
    static __device__ __forceinline__ void words(const Raw& r, const int, const int, const int*, int w[4]) {
        const int2 v0 = get_int_from_table_16(r.a, kvalues_iq4nl);
        const int2 v1 = get_int_from_table_16(r.b, kvalues_iq4nl);
        w[0] = v0.x; w[1] = v1.x; w[2] = v0.y; w[3] = v1.y;
    }
};

template <> struct fmt<42> {   // Q2_0
    static constexpr int slices_per_block = 2, table_words = 0;
    static constexpr bool two_scales = false;
    static __device__ __forceinline__ const int* table() { return nullptr; }
    static __device__ __forceinline__ int word_of(int h, int q) { return 4 * h + q; }
    static __device__ __forceinline__ Raw load(const char* x, const int blk, const int kq, const int h) {
        const block_q2_0* b = (const block_q2_0*) x + blk;
        Raw r;
        r.a = ld32(b->qs + 8 * kq + 4 * h);
        r.b = 0; r.c = 0; r.e = 0;
        r.d = ld32(b);
        return r;
    }
    static __device__ __forceinline__ float scale(const Raw& r, const int, const int) { return h2f(r.d); }
    static __device__ __forceinline__ void words(const Raw& r, const int, const int, const int*, int w[4]) {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t q = ((uint32_t) r.a >> (8 * p)) & 0xFFu;
            const uint32_t idx = (q & 0x03) | ((q & 0x0C) << 6) | ((q & 0x30) << 12) | ((q & 0xC0) << 18);
            w[p] = (int) __builtin_amdgcn_perm(0x020100FF, 0x020100FF, idx);
        }
    }
};

template <int CTRL>
__device__ __forceinline__ float dpp(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), CTRL, 0xF, 0xF, false));
}
__device__ __forceinline__ float sum8_lanes(float v) {   // over each aligned group of 8 lanes
    v += dpp<0x141>(v);   // row_half_mirror
    v += dpp<0xB1>(v);    // quad_perm [1,0,3,2]
    v += dpp<0x4E>(v);    // quad_perm [2,3,0,1]
    return v;
}
__device__ __forceinline__ float sum4_lanes(float v) {
    v += dpp<0xB1>(v);
    v += dpp<0x4E>(v);
    return v;
}

// one slice (32 values) of a weight row against the cn entries' q8_1 blocks `xs` (9 ints each, `stride` ints apart)
template <typename F, int MAXT>
__device__ __forceinline__ void slice_dot(const Raw& r0, const Raw& r1, const int kq, const int* tab, const int* xs, const int stride,
                                          const int cn, float (&acc)[MAXT]) {
    int w[8], t4[4];
    F::words(r0, kq, 0, tab, t4);
#pragma unroll
    for (int q = 0; q < 4; ++q) w[F::word_of(0, q)] = t4[q];
    F::words(r1, kq, 1, tab, t4);
#pragma unroll
    for (int q = 0; q < 4; ++q) w[F::word_of(1, q)] = t4[q];
    const float s0 = F::scale(r0, kq, 0);
    const float s1 = F::two_scales ? F::scale(r1, kq, 1) : s0;
#pragma unroll
    for (int j = 0; j < MAXT; ++j) {
        if (j < cn) {
            const int* x = xs + j * stride;
            const float dy = h2f(x[0]);
            int a0 = 0, a1 = 0;
#pragma unroll
            for (int q = 0; q < 4; ++q) a0 = __builtin_amdgcn_sdot4(w[q], x[1 + q], a0, false);
#pragma unroll
            for (int q = 4; q < 8; ++q) a1 = __builtin_amdgcn_sdot4(w[q], x[1 + q], a1, false);
            acc[j] += (F::two_scales ? (float) a0 * s0 + (float) a1 * s1 : (float) (a0 + a1) * s0) * dy;
        }
    }
}

constexpr int NE = 2560, NF = 640;          // the model's geometry (checked by the launcher)
constexpr int GU_RB = 32;                   // gate/up rows per block: 32 rows x 8 lanes
constexpr int D_RB = 64;                    // down rows per block: 64 rows x 4 lanes

__device__ __forceinline__ float sum16_lanes(float v) {   // over each row of 16 lanes
    v += dpp<0x128>(v);   // row_ror:8
    return sum8_lanes(v);
}

// STRATA_EXP906_LN=8 (default) / 16: lanes per gate/up row (16, every load of 5 blocks first: IQ2_S 143.5 vs 110.9 us)
inline int gu_lanes() {
    static const int v = [] { const char* e = std::getenv("STRATA_EXP906_LN"); return e != nullptr && std::atoi(e) == 16 ? 16 : 8; }();
    return v;
}

template <int TG, int MAXT, int LN = 8>
__global__ void __launch_bounds__(256) gu_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                 const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                                                 const block_q8_1* __restrict__ X, NativeExpertLayout L,
                                                 float* __restrict__ gate, float* __restrict__ up) {
    using F = fmt<TG>;
    constexpr int TW = F::table_words > 0 ? F::table_words : 1;
    constexpr int XB = NE / 32;                 // 80 q8_1 blocks per entry
    __shared__ int sTab[TW];
    __shared__ int sX[MAXT * XB * 9];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int tid = threadIdx.x;
    const int e0 = grp_start[g], ne = grp_start[g + 1] - e0;
    if constexpr (F::table_words > 0) {
        const int* tab = F::table();
        for (int q = tid; q < TW; q += 256) sTab[q] = tab[q];
    }
    constexpr int RB = 256 / LN;                // rows per block: 32 (8 lanes a row) or 16 (16 lanes)
    const int r = blockIdx.x * RB + tid / LN, kq = tid & 7, hb = (tid % LN) >> 3;
    const bool is_up = r >= NF;
    const char* row = (const char*) grp_ptr[g] + (is_up ? L.up_off : 0) + (size_t) (is_up ? r - NF : r) * L.gu_row;
    constexpr int NB = NE / 256 / (LN / 8);     // the lane's blocks of 256 values: 10 (8 lanes) or 5 (16 lanes)
    for (int c0 = 0; c0 < ne; c0 += MAXT) {
        const int cn = min(MAXT, ne - c0);
        __syncthreads();
        for (int j = 0; j < cn; ++j) {
            const int* src = (const int*) (X + (size_t) ent_tok[e0 + c0 + j] * XB);
            for (int i = tid; i < XB * 9; i += 256) sX[j * XB * 9 + i] = src[i];
        }
        __syncthreads();
        float acc[MAXT];
#pragma unroll
        for (int j = 0; j < MAXT; ++j) acc[j] = 0.0f;
        if constexpr (LN == 16) {   // 5 blocks: every load first, then the products
            Raw ra[NB][2];
#pragma unroll
            for (int i = 0; i < NB; ++i) {
                ra[i][0] = F::load(row, hb * NB + i, kq, 0);
                ra[i][1] = F::load(row, hb * NB + i, kq, 1);
            }
#pragma unroll
            for (int i = 0; i < NB; ++i)
                slice_dot<F, MAXT>(ra[i][0], ra[i][1], kq, sTab, sX + ((hb * NB + i) * 8 + kq) * 9, XB * 9, cn, acc);
        } else {
            // pipelined: block i+1's words are loaded before block i's products, so the loads overlap the arithmetic
            Raw r0 = F::load(row, 0, kq, 0);
            Raw r1 = F::load(row, 0, kq, 1);
#pragma unroll 2
            for (int i = 0; i < NB; ++i) {
                Raw n0, n1;
                if (i + 1 < NB) {
                    n0 = F::load(row, i + 1, kq, 0);
                    n1 = F::load(row, i + 1, kq, 1);
                }
                slice_dot<F, MAXT>(r0, r1, kq, sTab, sX + (i * 8 + kq) * 9, XB * 9, cn, acc);
                if (i + 1 < NB) {
                    r0 = n0;
                    r1 = n1;
                }
            }
        }
#pragma unroll
        for (int j = 0; j < MAXT; ++j) {
            if (j < cn) {
                const float v = LN == 16 ? sum16_lanes(acc[j]) : sum8_lanes(acc[j]);
                if ((tid % LN) == 0) (is_up ? up : gate)[(size_t) (e0 + c0 + j) * NF + (is_up ? r - NF : r)] = v;
            }
        }
    }
}

template <int TD, int MAXT>
__global__ void __launch_bounds__(256) down_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                   const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                                                   const block_q8_1* __restrict__ hq, NativeExpertLayout L, float* __restrict__ out) {
    using F = fmt<TD>;
    constexpr int HB = NF / 32;                 // 20 q8_1 blocks per entry (= 20 slices)
    constexpr int SPB = F::slices_per_block;
    __shared__ int sH[MAXT * HB * 9];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int tid = threadIdx.x;
    const int e0 = grp_start[g], ne = grp_start[g + 1] - e0;
    const int r = blockIdx.x * D_RB + (tid >> 2), l = tid & 3;
    const char* row = (const char*) grp_ptr[g] + L.down_off + (size_t) r * L.d_row;
    for (int c0 = 0; c0 < ne; c0 += MAXT) {
        const int cn = min(MAXT, ne - c0);
        __syncthreads();
        {
            const int* src = (const int*) (hq + (size_t) (e0 + c0) * HB);   // the group's entries are contiguous
            for (int i = tid; i < cn * HB * 9; i += 256) sH[i] = src[i];
        }
        __syncthreads();
        float acc[MAXT];
#pragma unroll
        for (int j = 0; j < MAXT; ++j) acc[j] = 0.0f;
        // pipelined: slice s+4's words are loaded before slice s's products, so the loads overlap the arithmetic
        Raw r0 = F::load(row, l / SPB, l % SPB, 0);
        Raw r1 = F::load(row, l / SPB, l % SPB, 1);
#pragma unroll
        for (int k = 0; k < HB / 4; ++k) {      // 5 slices per lane: l, l + 4, ...
            const int s = 4 * k + l;
            if (k + 1 < HB / 4) {               // the next slice of this lane is s + 4
                const Raw n0 = F::load(row, (s + 4) / SPB, (s + 4) % SPB, 0);
                const Raw n1 = F::load(row, (s + 4) / SPB, (s + 4) % SPB, 1);
                slice_dot<F, MAXT>(r0, r1, s % SPB, nullptr, sH + s * 9, HB * 9, cn, acc);
                r0 = n0;
                r1 = n1;
            } else {
                slice_dot<F, MAXT>(r0, r1, s % SPB, nullptr, sH + s * 9, HB * 9, cn, acc);
            }
        }
#pragma unroll
        for (int j = 0; j < MAXT; ++j) {
            if (j < cn) {
                const float v = sum4_lanes(acc[j]);
                if (l == 0) out[(size_t) ent_dst[e0 + c0 + j] * NE + r] = v;
            }
        }
    }
}

template <int MAXT>
inline bool launch_t(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                     const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const block_q8_1* X,
                     float* gate, float* up, block_q8_1* hq, float* out, cudaStream_t s, int phase) {
    const dim3 gd((unsigned) (NE / D_RB), (unsigned) cap_groups);
    if (phase != 2) {
        if (gu_lanes() == 16) {
            const dim3 ggu((unsigned) (2 * NF / 16), (unsigned) cap_groups);
            switch (L.gu_type) {
                case 21: gu_kernel<21, MAXT, 16><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
                case 22: gu_kernel<22, MAXT, 16><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
                default: gu_kernel<18, MAXT, 16><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
            }
        } else {
            const dim3 ggu((unsigned) (2 * NF / GU_RB), (unsigned) cap_groups);
            switch (L.gu_type) {
                case 21: gu_kernel<21, MAXT, 8><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
                case 22: gu_kernel<22, MAXT, 8><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
                default: gu_kernel<18, MAXT, 8><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
            }
        }
        if (phase == 3) return true;
        const long long nh = cap_entries * NF;
        swiglu_q8_1_entries_kernel<<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(gate, up, grp_start, n_groups, NF, hq);
        if (phase == 1) return true;
    }
    if (L.d_type == 20) down_kernel<20, MAXT><<<gd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    else down_kernel<42, MAXT><<<gd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    return true;
}

// true when it ran: the model's geometry, an IQ3_S / IQ2_S / IQ3_XXS gate/up and an IQ4_NL / Q2_0 down, no Hadamard fold,
// no 4-bit slots.  A group holds at most cap_entries / 10 entries (top-10 routing); MAXT covers that or loops.
inline bool launch(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                   const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const void* x_q8_1,
                   float* gate, float* up, void* hq, float* out, cudaStream_t s, int phase) {
    if (L.n_embd != NE || L.n_ff != NF || L.had_block > 0 || L.gu_nib) return false;
    if (!(L.gu_type == 21 || L.gu_type == 22 || L.gu_type == 18) || !(L.d_type == 20 || L.d_type == 42)) return false;
    const int64_t tmax = (cap_entries + 9) / 10;
    const block_q8_1* X = (const block_q8_1*) x_q8_1;
    block_q8_1* H = (block_q8_1*) hq;
    if (tmax <= 2) return launch_t<2>(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, X, gate, up, H, out, s, phase);
    if (tmax <= 4) return launch_t<4>(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, X, gate, up, H, out, s, phase);
    return launch_t<8>(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, X, gate, up, H, out, s, phase);
}

}  // namespace exp906
