// gr906.cuh - 2026-11-11 (Strata on 2x MI50, gfx906): the hyper-connection read (norm + down + up) of a decode window
// in three launches spread over the whole card.  gr906_bench (cold weights, graph replay, apply + inject): T 1/2/3/4
// 34.2/44.4/51.2/58.7 us against the stock read's 56.3/67.8/82.8/95.8 (x1.53-1.65), outputs within ~2e-7.  Included by fused_gr.cu inside its anonymous namespace (N, HC, D, LR,
// GrMulti, sigmoidf_ come from there).  Opt-in: STRATA_GR906=1 (fused_gr_set_906 for the bench).
//
// Why: the stock read is three launches sized for NVIDIA - the norm one block per token (2-3 blocks busy on 60 CUs),
// the down 41 blocks, the up 80 - and on gfx906 it takes ~65-95 us per read at 2-4 tokens against ~17 us of weight
// bytes (13.2 MB bf16 at ~0.8 TB/s).  Here:
//   down: a wave takes R (8) rows of [w_down; w_inject] (324 rows) x one 512-column slice (20 slices, 5 per stream);
//     every lane builds its 8 values of r' = R + gw * bo_prev and r' * w_norm itself (no norm pass: the stream's
//     rsqrt factors out of a slice's dot), keeps the R rows' loads in flight, and the wave writes R rows x T partial
//     dots plus the slice's sums of squares (the reductions: xor 32 / 16 exchanges, then DPP inside the row).
//     (A wave over a whole stream, 5 chunks accumulated in registers, spilled: 2-5x slower.)
//   reduce (a thread per token and row): rs (4 per token), lo (silu, 320 per token) and inject_out from the 20
//     slices' partials, once (summing them in every up block cost ~26 KB of L2 reads per token per block).
//   up (160 blocks): lo and rs into LDS, then a quad of lanes takes one row of w_up (320 values, 10 loads per lane in
//     flight), and the block's 16 columns x 4 streams end in `mixed` with the same epilogue as gr_up_kernel.
// The arithmetic per value is the stock one; only the summation order of the dots differs (rounding level).  Not for
// STRATA_HC_REQ8 / STRATA_HC_Q8 weights or a q8_1 image of `mixed` (STRATA_QFUSE): those keep the stock kernels.
#pragma once

namespace gr906 {

constexpr int SL = 512;                       // columns per chunk: 64 lanes x 8
constexpr int SPS = N / SL;                   // 5 slices per stream
constexpr int NS = D / SL;                    // 20 slices
constexpr int NROW = LR + HC;                 // 324: the 320 down rows, then the 4 inject rows
constexpr int WPB = 4;                        // waves per block
constexpr int UP_COLS = 16;                   // columns per `up` block (x 4 streams = 64 rows, a quad each)
constexpr int UP_GRID = N / UP_COLS;          // 160
static_assert(N % SL == 0 && LR % 8 == 0 && N % UP_COLS == 0, "gr906 geometry");

// scratch (the caller's xn scratch, n_tok * D floats): part[t][s][NROW], then ssq[t][s]
__host__ __device__ constexpr int part_floats(int T) { return T * NS * NROW + T * NS; }
static_assert(part_floats(8) <= 8 * D, "gr906 partials fit the xn scratch");

// STRATA_GR906_DV=2: the down kernel with the block's activations built once in LDS (down2_kernel, default: T 2
// 17.9 vs 19.8 us, T 4 24.1 vs 29.6); 1 = per wave
inline int down_variant() {
    static const int v = [] { const char* e = std::getenv("STRATA_GR906_DV"); return e != nullptr ? std::atoi(e) : 2; }();
    return v;
}
// STRATA_GR906_UV=2: two rows per quad in the up kernel (up2_kernel: the LDS reads of lo shared by 2 rows, but half the
// blocks: slower, 22.3 vs 19.3 us at T 2); 1 = one row per quad (default)
inline int up_variant() {
    static const int v = [] { const char* e = std::getenv("STRATA_GR906_UV"); return e != nullptr ? std::atoi(e) : 1; }();
    return v;
}
// rows per down wave: STRATA_GR906_RPW=4 or 8 (default 8)
inline int rpw() {
    static const int v = [] { const char* e = std::getenv("STRATA_GR906_RPW"); return e != nullptr && std::atoi(e) == 4 ? 4 : 8; }();
    return v;
}

__device__ __forceinline__ void unpack8f(const uint4 w, float (&f)[8]) {
    f[0] = __uint_as_float(w.x << 16); f[1] = __uint_as_float(w.x & 0xffff0000u);
    f[2] = __uint_as_float(w.y << 16); f[3] = __uint_as_float(w.y & 0xffff0000u);
    f[4] = __uint_as_float(w.z << 16); f[5] = __uint_as_float(w.z & 0xffff0000u);
    f[6] = __uint_as_float(w.w << 16); f[7] = __uint_as_float(w.w & 0xffff0000u);
}

template <int CTRL>
__device__ __forceinline__ float dpp(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), CTRL, 0xF, 0xF, false));
}
// the sum over each aligned group of 8 lanes, in every lane: half-row mirror (i <-> 7 - i), then the quad's xor 1, 2
__device__ __forceinline__ float sum8_lanes(float v) {
    v += dpp<0x141>(v);   // row_half_mirror
    v += dpp<0xB1>(v);    // quad_perm [1,0,3,2]
    v += dpp<0x4E>(v);    // quad_perm [2,3,0,1]
    return v;
}
// ... over each row of 16 lanes: rotate by 8 inside the row, then the 8-lane sum
__device__ __forceinline__ float sum16_lanes(float v) {
    v += dpp<0x128>(v);   // row_ror:8
    return sum8_lanes(v);
}
__device__ __forceinline__ float quad_sum(float v) {   // xor 1 then xor 2 inside each quad
    v += dpp<0xB1>(v);
    v += dpp<0x4E>(v);
    return v;
}

// R values summed over the 64 lanes at once.  R = 8: lane L ends with value (L >> 3) & 7's total; R = 4: (L >> 4) & 3.
// The top levels exchange only the half the partner keeps (xor 32, 16, and for 8 rows xor 8 = row_ror:8), the rest is
// a DPP all-reduce inside the lane group.
template <int R>
__device__ __forceinline__ float wave_sum_rows(const float (&a)[R], int lane) {
    const bool h5 = (lane & 32) != 0, h4 = (lane & 16) != 0;
    if constexpr (R == 8) {
        const bool h3 = (lane & 8) != 0;
        float b[4], c[2];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float send = h5 ? a[j] : a[j + 4], keep = h5 ? a[j + 4] : a[j];
            b[j] = keep + __shfl_xor(send, 32);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float send = h4 ? b[j] : b[j + 2], keep = h4 ? b[j + 2] : b[j];
            c[j] = keep + __shfl_xor(send, 16);
        }
        const float send = h3 ? c[0] : c[1], keep = h3 ? c[1] : c[0];
        return sum8_lanes(keep + dpp<0x128>(send));   // xor 8 inside a 16-lane row = row_ror:8
    } else {
        float b[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float send = h5 ? a[j] : a[j + 2], keep = h5 ? a[j + 2] : a[j];
            b[j] = keep + __shfl_xor(send, 32);
        }
        const float send = h4 ? b[0] : b[1], keep = h4 ? b[1] : b[0];
        return sum16_lanes(keep + __shfl_xor(send, 16));
    }
}
__device__ __forceinline__ float wave_sum(float v) {
    v += __shfl_xor(v, 32);
    v += __shfl_xor(v, 16);
    return sum16_lanes(v);
}

// one wave: R rows x one 512-column slice (20 slices, 5 per stream); 8 loads... R loads in flight per lane, the token's
// activations built in registers, one reduction per token (the slice partials are summed by reduce_kernel)
template <int T, int R>
__global__ void __launch_bounds__(256) down_kernel(GrMulti m, float* __restrict__ part) {
    constexpr int NRG = (NROW + R - 1) / R;
    const int lane = threadIdx.x & 63;
    const int wave = blockIdx.x * WPB + (threadIdx.x >> 6);
    if (wave >= NRG * NS) return;
    const int s = wave % NS, rg = wave / NS;
    const int c = s / SPS;
    const int e = s * SL + lane * 8;            // this lane's first column of the 10240
    const int dc = e - c * N;                   // ... within its stream
    const FusedGrArgs& a0 = m.a[0];
    const bool inj = a0.w_inject != nullptr;
    uint4 wv[R];
#pragma unroll
    for (int j = 0; j < R; ++j) {
        const int row = rg * R + j;
        const uint16_t* w = row < LR ? a0.w_down + (size_t) row * D
                          : (row < NROW && inj) ? a0.w_inject + (size_t) (row - LR) * D : nullptr;
        wv[j] = w != nullptr ? __ldg(reinterpret_cast<const uint4*>(w + e)) : make_uint4(0u, 0u, 0u, 0u);
    }
    const float4 n0 = *reinterpret_cast<const float4*>(a0.w_norm + e);
    const float4 n1 = *reinterpret_cast<const float4*>(a0.w_norm + e + 4);
    const float nw[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
    constexpr int SH = R == 8 ? 3 : 4;          // the lanes that hold a row's total: every 8th / 16th
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const FusedGrArgs& a = m.a[t];
        const float4 r0 = *reinterpret_cast<const float4*>(a.R + e);
        const float4 r1 = *reinterpret_cast<const float4*>(a.R + e + 4);
        float r[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
            const float4 b0 = *reinterpret_cast<const float4*>(a.bo_prev + dc);
            const float4 b1 = *reinterpret_cast<const float4*>(a.bo_prev + dc + 4);
            const float b[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) r[i] = fmaf(b[i], gw, r[i]);
        }
        float q = 0.0f, xp[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            q = fmaf(r[i], r[i], q);
            xp[i] = r[i] * nw[i];
        }
        float acc[R];
#pragma unroll
        for (int j = 0; j < R; ++j) {
            float w[8];
            unpack8f(wv[j], w);
            float d = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) d = fmaf(w[i], xp[i], d);
            acc[j] = d;
        }
        const float tot = wave_sum_rows<R>(acc, lane);
        const int row = rg * R + ((lane >> SH) & (R - 1));
        if ((lane & ((1 << SH) - 1)) == 0 && row < NROW) part[((size_t) t * NS + s) * NROW + row] = tot;
        if (rg == 0) {
            const float qq = wave_sum(q);
            if (lane == 0) part[(size_t) T * NS * NROW + (size_t) t * NS + s] = qq;
        }
    }
}

// down, block-shared activations: a block = one slice x 32 rows (4 waves x 8 rows, 220 blocks); wave w builds
// tokens w, w + 4, ... of the slice's r' * w_norm into LDS (and their sums of squares), the waves' weight loads already in
// flight, then every wave takes its 8 rows against all tokens.  The activations come from L2 once per 32 rows instead of
// once per 8 (down_kernel: ~3.3 MB of L2 reads per token).
constexpr int RB2 = WPB * 8;                    // 32 rows per block
constexpr int NRB2 = (NROW + RB2 - 1) / RB2;    // 11 row blocks
template <int T>
__global__ void __launch_bounds__(256) down2_kernel(GrMulti m, float* __restrict__ part) {
    __shared__ __align__(16) float s_xp[T][SL];
    const int s = blockIdx.x % NS, rb = blockIdx.x / NS;
    const int wave = threadIdx.x >> 6, lane = threadIdx.x & 63;
    const int c = s / SPS;
    const int e = s * SL + lane * 8, dc = e - c * N;
    const FusedGrArgs& a0 = m.a[0];
    const bool inj = a0.w_inject != nullptr;
    const int row0 = rb * RB2 + wave * 8;
    uint4 wv[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int row = row0 + j;
        const uint16_t* w = row < LR ? a0.w_down + (size_t) row * D
                          : (row < NROW && inj) ? a0.w_inject + (size_t) (row - LR) * D : nullptr;
        wv[j] = w != nullptr ? __ldg(reinterpret_cast<const uint4*>(w + e)) : make_uint4(0u, 0u, 0u, 0u);
    }
    const float4 n0 = *reinterpret_cast<const float4*>(a0.w_norm + e);
    const float4 n1 = *reinterpret_cast<const float4*>(a0.w_norm + e + 4);
    const float nw[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
    for (int t = wave; t < T; t += WPB) {
        const FusedGrArgs& a = m.a[t];
        const float4 r0 = *reinterpret_cast<const float4*>(a.R + e);
        const float4 r1 = *reinterpret_cast<const float4*>(a.R + e + 4);
        float r[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
            const float4 b0 = *reinterpret_cast<const float4*>(a.bo_prev + dc);
            const float4 b1 = *reinterpret_cast<const float4*>(a.bo_prev + dc + 4);
            const float b[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) r[i] = fmaf(b[i], gw, r[i]);
        }
        float q = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) q = fmaf(r[i], r[i], q);
        *reinterpret_cast<float4*>(&s_xp[t][lane * 8]) = make_float4(r[0] * nw[0], r[1] * nw[1], r[2] * nw[2], r[3] * nw[3]);
        *reinterpret_cast<float4*>(&s_xp[t][lane * 8 + 4]) = make_float4(r[4] * nw[4], r[5] * nw[5], r[6] * nw[6], r[7] * nw[7]);
        if (rb == 0) {
            const float qq = wave_sum(q);
            if (lane == 0) part[(size_t) T * NS * NROW + (size_t) t * NS + s] = qq;
        }
    }
    __syncthreads();
    if (row0 >= NROW) return;
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float4 x0 = *reinterpret_cast<const float4*>(&s_xp[t][lane * 8]);
        const float4 x1 = *reinterpret_cast<const float4*>(&s_xp[t][lane * 8 + 4]);
        const float xp[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        float acc[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float w[8];
            unpack8f(wv[j], w);
            float d = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) d = fmaf(w[i], xp[i], d);
            acc[j] = d;
        }
        const float tot = wave_sum_rows<8>(acc, lane);
        const int row = row0 + ((lane >> 3) & 7);
        if ((lane & 7) == 0 && row < NROW) part[((size_t) t * NS + s) * NROW + row] = tot;
    }
}

// the slices' partials summed once: a thread per (token, row) - rs (4 per token), lo (silu of the 320 down rows / HC)
// and the 4 inject rows, into the read's own outputs (lo and rs are its workspace, the up kernel reads them back)
template <int T>
__global__ void __launch_bounds__(256) reduce_kernel(GrMulti m, const float* __restrict__ part) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= T * NROW) return;
    const int t = idx / NROW, k = idx - t * NROW;
    const FusedGrArgs& a = m.a[t];
    if (k >= LR && a.w_inject == nullptr) return;
    const float* q = part + (size_t) T * NS * NROW + (size_t) t * NS;
    const float* p = part + (size_t) t * NS * NROW + k;
    float acc = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        float sq = 0.0f, sc = 0.0f;
#pragma unroll
        for (int j = 0; j < SPS; ++j) {
            sq += q[c * SPS + j];
            sc += p[(size_t) (c * SPS + j) * NROW];
        }
        const float rs = rsqrtf(sq / (float) N + a.eps);
        if (k == c) a.rs[c] = rs;
        acc = fmaf(rs, sc, acc);
    }
    if (k < LR) {
        const float x = acc / (float) HC;
        a.lo[k] = x / (1.0f + __expf(-x));
    } else {
        a.inject_out[k - LR] = acc;
    }
}

template <int T>
__global__ void __launch_bounds__(256) up_kernel(GrMulti m) {
    __shared__ __align__(16) float s_lo[T][LR];
    __shared__ float s_rs[T][HC];
    __shared__ float s_g[T][HC][UP_COLS];
    const int tid = threadIdx.x;
    const FusedGrArgs& a0 = m.a[0];
    // a quad a row: wave w takes columns d0 + 4w .. + 4 of the four streams (16 rows); the weights first
    const int wave = tid >> 6, lane = tid & 63, q = lane & 3, qd = lane >> 2;
    const int c = qd >> 2, dd = wave * 4 + (qd & 3);
    const int d = blockIdx.x * UP_COLS + dd;
    const int i = c * N + d;
    const uint16_t* wr = a0.w_up + (size_t) i * LR;
    constexpr int NCH = LR / 8 / 4;             // 10 chunks of 8 values per lane
    uint4 wv[NCH];
#pragma unroll
    for (int k = 0; k < NCH; ++k) wv[k] = __ldg(reinterpret_cast<const uint4*>(wr + (4 * k + q) * 8));
    for (int idx = tid; idx < T * LR; idx += 256) {
        const int t = idx / LR, k = idx - t * LR;
        s_lo[t][k] = m.a[t].lo[k];
    }
    if (tid < T * HC) s_rs[tid / HC][tid % HC] = m.a[tid / HC].rs[tid % HC];
    __syncthreads();
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
#pragma unroll
    for (int k = 0; k < NCH; ++k) {
        float w[8];
        unpack8f(wv[k], w);
        const int ch = (4 * k + q) * 8;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 l0 = *reinterpret_cast<const float4*>(&s_lo[t][ch]);
            const float4 l1 = *reinterpret_cast<const float4*>(&s_lo[t][ch + 4]);
            float dsum = 0.0f;
            dsum = fmaf(w[0], l0.x, dsum); dsum = fmaf(w[1], l0.y, dsum);
            dsum = fmaf(w[2], l0.z, dsum); dsum = fmaf(w[3], l0.w, dsum);
            dsum = fmaf(w[4], l1.x, dsum); dsum = fmaf(w[5], l1.y, dsum);
            dsum = fmaf(w[6], l1.z, dsum); dsum = fmaf(w[7], l1.w, dsum);
            acc[t] += dsum;
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = quad_sum(acc[t]);
    if (q == 0) {
        const float wn = a0.w_norm[i];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const FusedGrArgs& a = m.a[t];
            float rv = a.R[i];
            if (a.apply) {
                rv = fmaf(a.bo_prev[d], 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC), rv);
                a.R_out[i] = rv;
            }
            const float x = rv * wn * s_rs[t][c];
            s_g[t][c][dd] = x * sigmoidf_(acc[t]);
        }
    }
    __syncthreads();
    if (tid < T * UP_COLS) {
        const int t = tid / UP_COLS, dd2 = tid - t * UP_COLS;
        float sum = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) sum += s_g[t][cc][dd2];
        m.a[t].mixed[blockIdx.x * UP_COLS + dd2] = sum / (float) HC;
    }
}

// up, two rows per quad (80 blocks of 32 columns): a lo chunk read from LDS once feeds both rows' dots
constexpr int UP2_COLS = 32;
template <int T>
__global__ void __launch_bounds__(256) up2_kernel(GrMulti m) {
    __shared__ __align__(16) float s_lo[T][LR];
    __shared__ float s_rs[T][HC];
    __shared__ float s_g[T][HC][UP2_COLS];
    const int tid = threadIdx.x;
    const FusedGrArgs& a0 = m.a[0];
    const int wave = tid >> 6, lane = tid & 63, q = lane & 3, qd = lane >> 2;
    const int c = qd >> 2, dd0 = wave * 8 + (qd & 3) * 2;   // columns dd0, dd0 + 1 of the block, stream c
    const int d0 = blockIdx.x * UP2_COLS + dd0;
    const int i0 = c * N + d0;
    const uint16_t* wr0 = a0.w_up + (size_t) i0 * LR;
    const uint16_t* wr1 = wr0 + LR;
    constexpr int NCH = LR / 8 / 4;
    uint4 wv0[NCH], wv1[NCH];
#pragma unroll
    for (int k = 0; k < NCH; ++k) {
        wv0[k] = __ldg(reinterpret_cast<const uint4*>(wr0 + (4 * k + q) * 8));
        wv1[k] = __ldg(reinterpret_cast<const uint4*>(wr1 + (4 * k + q) * 8));
    }
    for (int idx = tid; idx < T * LR; idx += 256) {
        const int t = idx / LR, k = idx - t * LR;
        s_lo[t][k] = m.a[t].lo[k];
    }
    if (tid < T * HC) s_rs[tid / HC][tid % HC] = m.a[tid / HC].rs[tid % HC];
    __syncthreads();
    float acc0[T], acc1[T];
#pragma unroll
    for (int t = 0; t < T; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
#pragma unroll
    for (int k = 0; k < NCH; ++k) {
        float w0[8], w1[8];
        unpack8f(wv0[k], w0);
        unpack8f(wv1[k], w1);
        const int ch = (4 * k + q) * 8;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 l0 = *reinterpret_cast<const float4*>(&s_lo[t][ch]);
            const float4 l1 = *reinterpret_cast<const float4*>(&s_lo[t][ch + 4]);
            const float l[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
            float a = 0.0f, b = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) { a = fmaf(w0[i], l[i], a); b = fmaf(w1[i], l[i], b); }
            acc0[t] += a;
            acc1[t] += b;
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) { acc0[t] = quad_sum(acc0[t]); acc1[t] = quad_sum(acc1[t]); }
    if (q == 0) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int i = i0 + h, d = d0 + h;
            const float wn = a0.w_norm[i];
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const FusedGrArgs& a = m.a[t];
                float rv = a.R[i];
                if (a.apply) {
                    rv = fmaf(a.bo_prev[d], 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC), rv);
                    a.R_out[i] = rv;
                }
                const float x = rv * wn * s_rs[t][c];
                s_g[t][c][dd0 + h] = x * sigmoidf_(h ? acc1[t] : acc0[t]);
            }
        }
    }
    __syncthreads();
    if (tid < T * UP2_COLS) {
        const int t = tid / UP2_COLS, dd2 = tid - t * UP2_COLS;
        float sum = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) sum += s_g[t][cc][dd2];
        m.a[t].mixed[blockIdx.x * UP2_COLS + dd2] = sum / (float) HC;
    }
}

// the profile's three slots: "norm" = the down kernel, "down" = the reduce, "up" = the up kernel (the caller's stamp).
// `only` (fused_gr_set_906 2/3/4, the bench): just the down / reduce / up kernel, to time each alone.
template <int T>
inline void launch_t(const GrMulti& m, float* part, cudaStream_t st, unsigned long long* stamp_buf, int stamp_i0, int only) {
    if (only == 0 || only == 2) {
        if (down_variant() == 2) down2_kernel<T><<<NS * NRB2, 256, 0, st>>>(m, part);
        else if (rpw() == 4) down_kernel<T, 4><<<((NROW + 3) / 4 * NS + WPB - 1) / WPB, 256, 0, st>>>(m, part);
        else down_kernel<T, 8><<<((NROW + 7) / 8 * NS + WPB - 1) / WPB, 256, 0, st>>>(m, part);
    }
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
    if (only == 0 || only == 3) reduce_kernel<T><<<(T * NROW + 255) / 256, 256, 0, st>>>(m, part);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
    if (only == 0 || only == 4) {
        if (up_variant() == 2) up2_kernel<T><<<N / UP2_COLS, 256, 0, st>>>(m);
        else up_kernel<T><<<UP_GRID, 256, 0, st>>>(m);
    }
}

inline void launch(const GrMulti& m, float* part, cudaStream_t st, unsigned long long* stamp_buf, int stamp_i0, int only = 0) {
    switch (m.T) {
        case 1: launch_t<1>(m, part, st, stamp_buf, stamp_i0, only); break;
        case 2: launch_t<2>(m, part, st, stamp_buf, stamp_i0, only); break;
        case 3: launch_t<3>(m, part, st, stamp_buf, stamp_i0, only); break;
        case 4: launch_t<4>(m, part, st, stamp_buf, stamp_i0, only); break;
        case 5: launch_t<5>(m, part, st, stamp_buf, stamp_i0, only); break;
        case 6: launch_t<6>(m, part, st, stamp_buf, stamp_i0, only); break;
        case 7: launch_t<7>(m, part, st, stamp_buf, stamp_i0, only); break;
        default: launch_t<8>(m, part, st, stamp_buf, stamp_i0, only); break;
    }
}

}  // namespace gr906
