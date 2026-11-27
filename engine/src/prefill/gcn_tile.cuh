// gcn_tile.cuh - 2026-11-09 (Strata on 2x MI50): mul_mat_q for GCN cards (gfx906, wave64, no matrix cores), built the way
// Tensile builds its GEMMs instead of the way llama.cpp's MMQ is built.
//
// MMQ keeps a 256-value tile of I weight rows in LDS (33 KB for I = 128) and gives every thread 2 x 8 outputs, so its
// inner loop reads two LDS words per 6.4 dot4 and a card runs the IQ formats at a quarter of its int8 rate.  Here every
// thread holds an 8 x 8 micro tile in registers and the tile in LDS is only 32 values deep (one sub-block of the IQ
// formats, one scale of the activations), read as 128-bit words that each feed 8 dot4: 4 LDS reads per 64 dot4.
// Measured on gfx906 (k8/op_cost.hip): 64 dot4 0.27 us; + their 4 LDS reads 0.33 us; the scale fold of a slice 0.9 us;
// a barrier 0.5 us - so the fill of a slice is fetched a slice ahead (its global loads fly behind the products), its
// table lookups come from an LDS copy of the grid, and a block of the widest shape syncs once per two slices.
//
// The same numbers as MMQ up to the order of the float sums: the same int8 weight values and scales, the same Q8_1
// activations (block_q8_1_mmq, one scale per 32 values), int32 sums per 32 (or 16) values, then scale products in fp32.
//
// A block of 256 threads computes I x J outputs with I * J = 16384: J = 128 columns x 128 rows, 64 x 256 or 32 x 512 -
// few columns per expert take the narrow shapes (a block's time does not shrink with its live columns).
// Launch: grid (rows / I, ceil(max columns of an expert / J), experts).  Rows a multiple of I, the K a multiple of
// 32 * NS (NS = 2 for the 128-column shape of the one-scale formats).  Weights: expert z at x + z * stride_channel_x blocks, row i at + i * stride_row_x blocks.
#pragma once

namespace gcn_tile {

constexpr int NT = 256;          // threads per block
constexpr int TI = 8, TJ = 8;    // a thread's micro tile: 8 weight rows x 8 activation columns
constexpr int NW = 8;            // words (of 4 int8) per slice: 32 values

template <int J> struct geo {
    static constexpr int I = 16384 / J;            // weight rows per block: 128, 256, 512
    static constexpr int RG = I / TI;              // row groups: 16, 32, 64 (threads ti = tid % RG, tj = tid / RG)
    static constexpr int UA = 2 * I / NT;          // weight units (4 words of a row's slice) a thread decodes per slice: 1, 2, 4
    static constexpr int NS2 = J == 128 ? 2 : 1;   // slices per LDS fill where the registers allow it (one barrier per fill)
};

static __device__ __forceinline__ int ld32(const void * p) { int v; __builtin_memcpy(&v, p, 4); return v; }
static __device__ __forceinline__ float half_bits_to_float(const int bits) {
    const uint16_t u = (uint16_t) bits;
    _Float16 h;
    __builtin_memcpy(&h, &u, 2);
    return (float) h;
}

// ---- the formats: one unit = (row, slice, half) = 4 words of int8 values and the float scale of those 16 values --------
// `load` only loads - whole 32-bit words that lie inside the block, nothing computed from them (it is issued a fill
// ahead, and whatever touched a loaded value there would make the block wait for memory before its products); `scale`
// and `words` turn the raw words into values after the products, with the LDS copy of the format's grid table.
struct Raw { int a, b, c, e, d; };   // d: the block's first word (its half scale in the low 16 bits)

template <ggml_type type> struct fmt;

// IQ3_S: 256-value blocks, 8 sub-blocks of 32; per sub-block 8 grid indices (9 bits: qs + a bit of qh), 4 sign bytes,
// a 4-bit scale: value = d * (1 + 2 * scale) * grid * sign
template <> struct fmt<GGML_TYPE_IQ3_S> {
    static constexpr int slices_per_block = 8, table_words = 512;
    static constexpr bool two_scales = false;
    static __device__ __forceinline__ const void * table() { return iq3s_grid; }
    static __device__ __forceinline__ int word_of(int h, int q) { return 4 * h + q; }
    static __device__ __forceinline__ Raw load(const char * x, const int64_t blk, const int kq, const int h) {
        const block_iq3_s * b = (const block_iq3_s *) x + blk;
        Raw r;
        r.a = ld32(b->qs + 8 * kq + 4 * h);        // 4 grid index bytes: l = 2h, 2h + 1
        r.b = ld32(b->qh + (kq & 4));              // qh[kq] is its byte kq & 3
        r.c = ld32(b->signs + 4 * kq);             // the sub-block's 4 sign bytes: half h takes bytes 2h, 2h + 1
        r.e = ld32(b->scales);                     // scales[kq / 2] is its byte kq / 2
        r.d = ld32(b);
        return r;
    }
    static __device__ __forceinline__ float scale(const Raw & r, const int kq, const int) {
        return (float) (1 + 2 * ((r.e >> (4 * kq)) & 0x0F)) * half_bits_to_float(r.d);
    }
    static __device__ __forceinline__ void words(const Raw & r, const int kq, const int h, const int * tab, int w[4]) {
        const int qh = (r.b >> (8 * (kq & 3))) & 0xFF;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int l = 2 * h + p;
            const int i0 = ((r.a >> (16 * p)) & 0xFF) | ((qh << (8 - 2 * l)) & 0x100);
            const int i1 = ((r.a >> (16 * p + 8)) & 0xFF) | ((qh << (7 - 2 * l)) & 0x100);
            const uint32_t s = ((uint32_t) r.c >> (8 * l)) & 0xFFu;
            w[2 * p + 0] = ggml_iq_apply_signs4(tab[i0], s & 0xFu);
            w[2 * p + 1] = ggml_iq_apply_signs4(tab[i1], s >> 4);
        }
    }
};

// IQ2_S: 256-value blocks, 8 sub-blocks of 32; per sub-block 4 grid indices (10 bits) of 8 values each, 4 sign bytes and
// TWO 4-bit scales (one per 16 values): value = d * (0.5 + scale) / 4 * grid * sign
template <> struct fmt<GGML_TYPE_IQ2_S> {
    static constexpr int slices_per_block = 8, table_words = 2048;
    static constexpr bool two_scales = true;
    static __device__ __forceinline__ const void * table() { return iq2s_grid; }
    static __device__ __forceinline__ int word_of(int h, int q) { return 4 * h + q; }
    static __device__ __forceinline__ Raw load(const char * x, const int64_t blk, const int kq, const int) {
        const block_iq2_s * b = (const block_iq2_s *) x + blk;
        Raw r;
        r.a = ld32(b->qs + 4 * kq);                // the sub-block's 4 grid index bytes: half h takes bytes 2h, 2h + 1
        r.b = ld32(b->qh + (kq & 4));              // qh[kq] is its byte kq & 3
        r.c = ld32(b->qs + QK_K / 8 + 4 * kq);     // its 4 sign bytes (the signs follow the 32 index bytes)
        r.e = ld32(b->scales + (kq & 4));          // scales[kq] is its byte kq & 3
        r.d = ld32(b);
        return r;
    }
    static __device__ __forceinline__ float scale(const Raw & r, const int kq, const int h) {
        const float d = half_bits_to_float(r.d);
        return ((float) ((r.e >> (8 * (kq & 3) + 4 * h)) & 0x0F) * d + d / 2) / 4;
    }
    static __device__ __forceinline__ void words(const Raw & r, const int kq, const int h, const int * tab, int w[4]) {
        const int qh = (r.b >> (8 * (kq & 3))) & 0xFF;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int l = 2 * h + p;
            const int i = ((r.a >> (8 * l)) & 0xFF) | ((qh << (8 - 2 * l)) & 0x300);
            const uint32_t s = ((uint32_t) r.c >> (8 * l)) & 0xFFu;
            w[2 * p + 0] = ggml_iq_apply_signs4(tab[2 * i + 0], s & 0xFu);
            w[2 * p + 1] = ggml_iq_apply_signs4(tab[2 * i + 1], s >> 4);
        }
    }
};

// IQ3_XXS: 256-value blocks, 8 sub-blocks of 32; per sub-block 8 grid indices (8 bits) and one 32-bit word of 4 x 7 sign
// bits (the 8th sign of each is their parity) and a 4-bit scale: value = d * (0.5 + scale) / 2 * grid * sign
template <> struct fmt<GGML_TYPE_IQ3_XXS> {
    static constexpr int slices_per_block = 8, table_words = 256;
    static constexpr bool two_scales = false;
    static __device__ __forceinline__ const void * table() { return iq3xxs_grid; }
    static __device__ __forceinline__ int word_of(int h, int q) { return 4 * h + q; }
    static __device__ __forceinline__ Raw load(const char * x, const int64_t blk, const int kq, const int h) {
        const block_iq3_xxs * b = (const block_iq3_xxs *) x + blk;
        Raw r;
        r.a = ld32(b->qs + 8 * kq + 4 * h);        // 4 grid index bytes
        r.c = ld32(b->qs + QK_K / 4 + 4 * kq);     // the sub-block's signs and scale
        r.b = 0; r.e = 0;
        r.d = ld32(b);
        return r;
    }
    static __device__ __forceinline__ float scale(const Raw & r, const int, const int) {
        const float d = half_bits_to_float(r.d);
        return ((float) ((uint32_t) r.c >> 28) * d + d / 2) / 2;
    }
    static __device__ __forceinline__ void words(const Raw & r, const int, const int h, const int * tab, int w[4]) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int l = 2 * h + p;
            const uint32_t v = ((uint32_t) r.c >> (7 * l)) & 0x7Fu;
            const uint32_t s = v | ((__popc(v) & 1u) << 7);
            w[2 * p + 0] = ggml_iq_apply_signs4(tab[(r.a >> (16 * p)) & 0xFF], s & 0xFu);
            w[2 * p + 1] = ggml_iq_apply_signs4(tab[(r.a >> (16 * p + 8)) & 0xFF], s >> 4);
        }
    }
};

// IQ4_NL: 32-value blocks: a half scale and 32 nibbles into a 16-entry table (values 0..15 the low nibbles of the 16
// bytes, 16..31 the high ones).  Half h takes bytes 8h..8h+7: words 2h, 2h+1 (low nibbles) and 2h+4, 2h+5 (high).
template <> struct fmt<GGML_TYPE_IQ4_NL> {
    static constexpr int slices_per_block = 1, table_words = 0;
    static constexpr bool two_scales = false;
    static __device__ __forceinline__ const void * table() { return nullptr; }
    static __device__ __forceinline__ int word_of(int h, int q) { return 2 * h + (q & 1) + 4 * (q >> 1); }
    static __device__ __forceinline__ Raw load(const char * x, const int64_t blk, const int, const int h) {
        const block_iq4_nl * b = (const block_iq4_nl *) x + blk;
        Raw r;
        r.a = ld32(b->qs + 8 * h);
        r.b = ld32(b->qs + 8 * h + 4);
        r.c = 0; r.e = 0;
        r.d = ld32(b);
        return r;
    }
    static __device__ __forceinline__ float scale(const Raw & r, const int, const int) { return half_bits_to_float(r.d); }
    static __device__ __forceinline__ void words(const Raw & r, const int, const int, const int *, int w[4]) {
        const int2 v0 = get_int_from_table_16(r.a, kvalues_iq4nl);
        const int2 v1 = get_int_from_table_16(r.b, kvalues_iq4nl);
        w[0] = v0.x; w[1] = v1.x; w[2] = v0.y; w[3] = v1.y;
    }
};

// Q2_0: 64-value blocks: a half scale and 64 crumbs, value = d * {-1, 0, 1, 2}[crumb].  A slice is half a block.
template <> struct fmt<GGML_TYPE_Q2_0> {
    static constexpr int slices_per_block = 2, table_words = 0;
    static constexpr bool two_scales = false;
    static __device__ __forceinline__ const void * table() { return nullptr; }
    static __device__ __forceinline__ int word_of(int h, int q) { return 4 * h + q; }
    static __device__ __forceinline__ Raw load(const char * x, const int64_t blk, const int kq, const int h) {
        const block_q2_0 * b = (const block_q2_0 *) x + blk;
        Raw r;
        r.a = ld32(b->qs + 8 * kq + 4 * h);        // 16 crumbs
        r.b = 0; r.c = 0; r.e = 0;
        r.d = ld32(b);
        return r;
    }
    static __device__ __forceinline__ float scale(const Raw & r, const int, const int) { return half_bits_to_float(r.d); }
    static __device__ __forceinline__ void words(const Raw & r, const int, const int, const int *, int w[4]) {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t q = ((uint32_t) r.a >> (8 * p)) & 0xFFu;
            const uint32_t idx = (q & 0x03) | ((q & 0x0C) << 6) | ((q & 0x30) << 12) | ((q & 0xC0) << 18);
            w[p] = (int) __builtin_amdgcn_perm(0x020100FF, 0x020100FF, idx);
        }
    }
};

template <ggml_type type, int J>
__launch_bounds__(NT, 1)
static __global__ void mul_mat_q(
        const char * __restrict__ x, const int * __restrict__ y, const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds, float * __restrict__ dst,
        const int nslices, const int ncols_dst, const int stride_row_x, const int ncols_y, const int stride_col_dst,
        const int stride_channel_x) {
    typedef fmt<type> F;
    typedef geo<J> G;
    constexpr int I = G::I, RG = G::RG, UA = G::UA;
    constexpr int NSC = F::two_scales ? 2 : 1;
    constexpr int NS = F::two_scales ? 1 : G::NS2;   // (IQ2_S's two folds per slice leave no registers for a second slice's fetch)
    constexpr int TW = F::table_words > 0 ? F::table_words : 1;
    constexpr int sz = 36;                         // ints per block_q8_1_mmq: 4 scales, 128 values
    __shared__ int   sA[2][NS][NW * I];            // [buffer][slice][word][row]: a thread's 8 rows of a word are two 128-bit reads
    __shared__ int   sB[2][NS][NW * J];            // [buffer][slice][word][column]
    __shared__ float sSW[2][NS][NSC * I];          // the rows' scales of a slice (one per 16 values where the format has two)
    __shared__ float sSX[2][NS][J];                // the columns' scales of a slice
    __shared__ int   sIds[J];
    __shared__ int   sTab[TW];

    const int tid = threadIdx.x;
    const int ti = tid % RG, tj = tid / RG;        // the micro tile: rows ti * 8.., columns tj * 8.. (a wave: whole column groups)
    const int it = blockIdx.x, jt = blockIdx.y, zt = blockIdx.z;

    int col_low = 0, col_diff = ncols_dst;
    if (ids_dst) {
        col_low  = expert_bounds[zt + 0];
        col_diff = expert_bounds[zt + 1] - col_low;
    }
    if (jt * J >= col_diff) return;
    const int col_max = col_diff - jt * J - 1;     // the last column of this tile that exists
    const bool bfill = tid < 2 * J;                // this thread fills a column's half slice
    const int bc = tid % J, bh = tid / J;          // ... column bc, half bh
    const int ycol = col_low + jt * J + min(bc, col_max);
    if (tid < J) sIds[tid] = ids_dst ? ids_dst[ycol] : ycol;
    if constexpr (F::table_words > 0) {
        const int * tab = (const int *) F::table();
#pragma unroll
        for (int q = 0; q < (TW + NT - 1) / NT; ++q)
            if (q * NT + tid < TW) sTab[q * NT + tid] = tab[q * NT + tid];
    }

    const int64_t xtile = (int64_t) zt * stride_channel_x + (int64_t) (it * I) * stride_row_x;   // in blocks
    const bool live = tj * TJ <= col_max;          // this thread has a column to compute

    // what the fill of slice s needs from global memory: loads only (see `fmt`)
    auto fetch = [&](const int s, Raw rw[UA], int yw[4], float & ysc) {
#pragma unroll
        for (int q = 0; q < UA; ++q) {
            const int u = q * NT + tid, row = u % I, h = u / I;
            rw[q] = F::load(x, xtile + (int64_t) row * stride_row_x + s / F::slices_per_block, s % F::slices_per_block, h);
        }
        if (bfill) {
            const int * yb = y + ((int64_t) (s / 4) * ncols_y + ycol) * sz;
            const int * yq = yb + 4 + NW * (s % 4) + 4 * bh;
            yw[0] = yq[0]; yw[1] = yq[1]; yw[2] = yq[2]; yw[3] = yq[3];
            ysc = ((const float *) yb)[s % 4];
        }
    };
    auto store = [&](const int buf, const int n, const int s, const Raw rw[UA], const int yw[4], const float ysc) {
#pragma unroll
        for (int q = 0; q < UA; ++q) {
            const int u = q * NT + tid, row = u % I, h = u / I;
            const int kq = s % F::slices_per_block;
            int w[4];
            F::words(rw[q], kq, h, sTab, w);
#pragma unroll
            for (int p = 0; p < 4; ++p) sA[buf][n][F::word_of(h, p) * I + row] = w[p];
            if (F::two_scales) sSW[buf][n][h * I + row] = F::scale(rw[q], kq, h);
            else if (h == 0) sSW[buf][n][row] = F::scale(rw[q], kq, 0);
        }
        if (bfill) {
#pragma unroll
            for (int p = 0; p < 4; ++p) sB[buf][n][(4 * bh + p) * J + bc] = yw[p];
            if (bh == 0) sSX[buf][n][bc] = ysc;
        }
    };

    float accf[TI][TJ];
#pragma unroll
    for (int r = 0; r < TI; ++r)
#pragma unroll
        for (int c = 0; c < TJ; ++c) accf[r][c] = 0.0f;

    Raw rw[NS][UA]; int yw[NS][4]; float ysc[NS];
    __syncthreads();                               // the table and the ids are in LDS
#pragma unroll
    for (int n = 0; n < NS; ++n) fetch(n, rw[n], yw[n], ysc[n]);
#pragma unroll
    for (int n = 0; n < NS; ++n) store(0, n, n, rw[n], yw[n], ysc[n]);
    __syncthreads();

    for (int s0 = 0; s0 < nslices; s0 += NS) {
        const int buf = (s0 / NS) & 1;
        const bool more = s0 + NS < nslices;
        if (more) {                                // issued before this fill's products: their latency hides behind them
#pragma unroll
            for (int n = 0; n < NS; ++n) fetch(s0 + NS + n, rw[n], yw[n], ysc[n]);
        }
        if (live) {
#pragma unroll
            for (int n = 0; n < NS; ++n) {
                float fc[TJ];
#pragma unroll
                for (int c = 0; c < TJ; ++c) fc[c] = sSX[buf][n][tj * TJ + c];
#pragma unroll
                for (int part = 0; part < NSC; ++part) {
                    int acc[TI][TJ];
#pragma unroll
                    for (int r = 0; r < TI; ++r)
#pragma unroll
                        for (int c = 0; c < TJ; ++c) acc[r][c] = 0;
#pragma unroll
                    for (int w = part * (NW / NSC); w < (part + 1) * (NW / NSC); ++w) {
                        int a[TI], b[TJ];
#pragma unroll
                        for (int r = 0; r < TI; ++r) a[r] = sA[buf][n][w * I + ti * TI + r];
#pragma unroll
                        for (int c = 0; c < TJ; ++c) b[c] = sB[buf][n][w * J + tj * TJ + c];
#pragma unroll
                        for (int r = 0; r < TI; ++r)
#pragma unroll
                            for (int c = 0; c < TJ; ++c) acc[r][c] = __builtin_amdgcn_sdot4(a[r], b[c], acc[r][c], false);
                    }
                    float fr[TI];
#pragma unroll
                    for (int r = 0; r < TI; ++r) fr[r] = sSW[buf][n][part * I + ti * TI + r];
#pragma unroll
                    for (int r = 0; r < TI; ++r)
#pragma unroll
                        for (int c = 0; c < TJ; ++c) accf[r][c] += (float) acc[r][c] * fr[r] * fc[c];
                }
            }
        }
        if (more) {                                // the other buffer: nobody reads it during this fill's products
#pragma unroll
            for (int n = 0; n < NS; ++n) store(buf ^ 1, n, s0 + NS + n, rw[n], yw[n], ysc[n]);
        }
        __syncthreads();
    }

    if (!live) return;
#pragma unroll
    for (int c = 0; c < TJ; ++c) {
        const int col = tj * TJ + c;
        if (col > col_max) continue;
        float * o = dst + (int64_t) sIds[col] * stride_col_dst + it * I + ti * TI;
#pragma unroll
        for (int r = 0; r < TI; ++r) o[r] = accf[r][c];
    }
}

}  // namespace gcn_tile
