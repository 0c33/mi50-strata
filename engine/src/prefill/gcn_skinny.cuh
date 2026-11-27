// gcn_skinny.cuh - 2026-11-11 (Strata on 2x MI50): the prompt experts' products when every expert of a launch has only a
// few rows of activations (an agent turn: a 500-token append gives each expert ~9; MMQ's small tiles then decode every
// weight into LDS for a handful of products and the card runs them at ~1.5 TOPS - window 15: 39 % of a turn's GPU time).
//
// One wave per block; a weight row per quad of lanes, 16 rows per wave.  Lane j of a quad takes the row's 32-value
// slices 4t + j (t = 0, 1, ...): the quad's loads of a step are adjacent bytes (coalesced), and the activations of a step
// are one block_q8_1_mmq per column, which the wave copies into LDS a step ahead (coalesced) and reads back as 4-address
// broadcasts.  A lane decodes its slice once (the format's LDS grid table) and multiplies it against up to CG columns;
// at the end the quad adds its four partial sums (DPP quad permutes).  The same values and scale products as MMQ
// (gcn_tile.cuh's formats), summed per 32 (or 16) values in int32, then in fp32.
//
// Launch: grid (rows / 16, experts), 64 threads; an expert with more than CG columns takes several passes (its weights
// decoded again per pass).  Rows a multiple of 16, the K a multiple of 128.
#pragma once

#include "gcn_tile.cuh"

namespace gcn_skinny {

constexpr int NT = 64;   // one wave
constexpr int RW = 16;   // rows per block: one per quad
constexpr int SZ = 36;   // ints per block_q8_1_mmq: 4 scales, 128 values

static __device__ __forceinline__ float quad_sum(float v) {
    // xor 1 then xor 2 inside each quad of lanes: every lane of the quad ends with the sum
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, false));   // quad_perm [1,0,3,2]
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, false));   // quad_perm [2,3,0,1]
    return v;
}

template <ggml_type type, int CG>
__launch_bounds__(NT, 2)
static __global__ void mul_mat_q(
        const char * __restrict__ x, const int * __restrict__ y, const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ expert_bounds, float * __restrict__ dst,
        const int nslices, const int ncols_dst, const int stride_row_x, const int ncols_y, const int stride_col_dst,
        const int stride_channel_x) {
    typedef gcn_tile::fmt<type> F;
    constexpr int NSC = F::two_scales ? 2 : 1;
    constexpr int TW = F::table_words > 0 ? F::table_words : 1;
    constexpr int SPB = F::slices_per_block;
    constexpr int YW = CG * SZ;                     // ints of one 128-value step of the columns
    constexpr int YL = (YW + NT - 1) / NT;          // ... per lane
    __shared__ int sTab[TW];
    __shared__ int sY[2][YW];

    const int lane = threadIdx.x;
    const int j = lane & 3, rr = lane >> 2;         // the slice in the step, the row in the block
    const int zt = blockIdx.y;
    int col_low = 0, col_diff = ncols_dst;
    if (ids_dst) {
        col_low  = expert_bounds[zt + 0];
        col_diff = expert_bounds[zt + 1] - col_low;
    }
    if (col_diff <= 0) return;
    if constexpr (F::table_words > 0) {
        const int * tab = (const int *) F::table();
#pragma unroll 4
        for (int q = lane; q < TW; q += NT) sTab[q] = tab[q];
    }
    const int row = blockIdx.x * RW + rr;
    const int64_t xrow = (int64_t) zt * stride_channel_x + (int64_t) row * stride_row_x;   // in blocks
    const int nsteps = nslices / 4;                 // 128-value steps: lane j takes slice 4t + j

    for (int cg0 = 0; cg0 < col_diff; cg0 += CG) {
        const int ncg = min(CG, col_diff - cg0);    // uniform
        // step t's activations of the columns cg0.. as one span of ncg * SZ ints (the columns are adjacent in y)
        auto yfetch = [&](const int t, int r[YL]) {
            const int * src = y + ((int64_t) t * ncols_y + col_low + cg0) * SZ;
#pragma unroll
            for (int q = 0; q < YL; ++q) {
                const int i = q * NT + lane;
                r[q] = i < ncg * SZ ? src[i] : 0;
            }
        };
        auto ystore = [&](const int buf, const int r[YL]) {
#pragma unroll
            for (int q = 0; q < YL; ++q) {
                const int i = q * NT + lane;
                if (i < YW) sY[buf][i] = r[q];
            }
        };
        float accf[CG];
#pragma unroll
        for (int c = 0; c < CG; ++c) accf[c] = 0.0f;

        int yr[YL];
        yfetch(0, yr);
        ystore(0, yr);
        if (nsteps > 1) yfetch(1, yr);
        // this lane's raw bits of the next PF steps: their loads fly while the current step is computed
        constexpr int PF = 2;
        gcn_tile::Raw rq[PF][2];
#pragma unroll
        for (int p = 0; p < PF; ++p) {
            const int s = 4 * p + j;
#pragma unroll
            for (int h = 0; h < 2; ++h)
                rq[p][h] = p < nsteps ? F::load(x, xrow + s / SPB, s % SPB, h) : gcn_tile::Raw{0, 0, 0, 0, 0};
        }
        __syncthreads();                            // (one wave: orders the table's and step 0's LDS writes)

        for (int t0 = 0; t0 < nsteps; t0 += PF) {
#pragma unroll
            for (int p = 0; p < PF; ++p) {
                const int t = t0 + p;               // uniform
                if (t >= nsteps) break;
                const int buf = t & 1;
                const int s = 4 * t + j;            // this lane's slice
                const int k = s % SPB;
                const gcn_tile::Raw r0 = rq[p][0], r1 = rq[p][1];
                if (t + PF < nsteps) {
                    const int sn = s + 4 * PF;
                    rq[p][0] = F::load(x, xrow + sn / SPB, sn % SPB, 0);
                    rq[p][1] = F::load(x, xrow + sn / SPB, sn % SPB, 1);
                }
                int w[8];
                F::words(r0, k, 0, sTab, w + 0);
                F::words(r1, k, 1, sTab, w + 4);
                int v[8];                           // word_of(h, q): where half h's word q sits in the slice
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int q = 0; q < 4; ++q) v[F::word_of(h, q)] = w[4 * h + q];
                float sw[NSC];
                sw[0] = F::scale(r0, k, 0);
                if (NSC > 1) sw[NSC - 1] = F::scale(r1, k, 1);
#pragma unroll
                for (int c = 0; c < CG; ++c) {
                    if (c < ncg) {                  // uniform
                        const int * yc = &sY[buf][c * SZ];
                        const float dy = __int_as_float(yc[j]);
                        const int4 a0 = *(const int4 *) (yc + 4 + 8 * j);
                        const int4 a1 = *(const int4 *) (yc + 8 + 8 * j);
                        const int a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
                        for (int part = 0; part < NSC; ++part) {
                            int acc = 0;
#pragma unroll
                            for (int q = part * (8 / NSC); q < (part + 1) * (8 / NSC); ++q)
                                acc = __builtin_amdgcn_sdot4(v[q], a[q], acc, false);
                            accf[c] += (float) acc * (sw[part] * dy);
                        }
                    }
                }
                if (t + 1 < nsteps) {
                    ystore(buf ^ 1, yr);            // step t + 1 (fetched a step ago); nobody reads that buffer now
                    if (t + 2 < nsteps) yfetch(t + 2, yr);
                }
                __syncthreads();
            }
        }
        // the quad's four partial sums; lane j writes the columns c = j (mod 4)
#pragma unroll
        for (int c = 0; c < CG; ++c) {
            if (c < ncg) {
                const float v = quad_sum(accf[c]);
                if ((c & 3) == j) {
                    const int col = col_low + cg0 + c;
                    const int id = ids_dst ? ids_dst[col] : col;
                    dst[(int64_t) id * stride_col_dst + row] = v;
                }
            }
        }
    }
}

}  // namespace gcn_skinny
