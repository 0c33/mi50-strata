// qsa_topk906_gfx906.hip.h - gfx906 chunked weighted radix top-k, integrated from the lab kernel
// (kernels/qsa_topk906/qsa_topk906.cu). Bit-identical ids; 3.4-5.9x faster than the stock wide kernel.
// Opt-in: STRATA_TOPK906=1 in qsa_block_topk(). Default path is unchanged.
#include <atomic>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <climits>
// topk906 launch geometry / scratch layout (shared by the kernels and the launcher).
constexpr int kG = 32;             // chunks per row: 32*nq workgroups fills 60 CUs at nq 1-2
constexpr int kHist1 = 1024;       // level-1 bins: key bits 31:22 (10 bits)
constexpr int kHist2 = 2048;       // level-2 bins: key bits 21:11 (11 bits)
constexpr int kHist3 = 2048;       // level-3 bins: key bits 10:0  (11 bits)
constexpr int kStateInts = 32;     // per-row state ints (indexed by kP10..kArr3 below)
constexpr int kChunkT = 512;       // K1 threads: at nq<=2 the grid is 32*nq blocks on 60 CUs, so a
//                                  256-thread block leaves only 2 warps/SIMD and the chunk pass is
//                                  pure load latency; 512 halves the per-thread chain.
constexpr int kSelT = 512;         // K2 threads: its tail streams the candidates
constexpr int kEmitT = 256;        // K3/K4 threads
// Scratch: 3*nq arrival counters | nq*kHist1 level-1 hist | nq*kHist2 level-2 hist | per-row state.
// The two histogram planes are row-major and adjacent, so one memset clears the counters and both
// histograms; the per-row part is: state | 2*kG gt/eq counts (then bases) | candidates.
// No constant offset: the planes start right after the 3*nq arrival counters, because a NaN
// score has order_key 0 (qsa_select.cu:30-35), so bin 0 of the level-1 histogram is live and
// must not share words with the counters.
constexpr int kCkOff = kStateInts;
constexpr int kCandOff = kCkOff + 2 * kG;
// State ints.
constexpr int kP10 = 0;            // level-1 digit (key >> 22)
constexpr int kAbove0 = 1;         // weight of keys strictly above the level-1 digit
constexpr int kBudget0 = 2;        // width - above0: cells still to take at/below P10
constexpr int kNCand = 3;          // candidates in the P10 bin (K1 zeroes, K2 fills)
constexpr int kD2 = 4;             // level-2 digit, kAbove2 = 5, kBudget1 = 6
constexpr int kAbove2 = 5;
constexpr int kBudget1 = 6;
constexpr int kD3 = 7;             // level-3 digit, kAbove3 = 8
constexpr int kAbove3 = 8;
constexpr int kEqBudget = 9;       // cells of the exact tie to take
constexpr int kThr = 10;           // exact 32-bit threshold key (as int32 bits)
constexpr int kEpoch = 14;         // per-launch epoch word for the device-side scratch init
constexpr int kArr1 = 11;          // per-launch arrival counters: scratch[kArr* x nq + row],
constexpr int kArr2 = 12;          // zeroed by one hipMemsetAsync of 3*nq ints per call
constexpr int kArr3 = 13;          // (any nonzero start would break the `old & (kG-1)` test)
constexpr int R = 4;
constexpr int kStepNKv = 1, kStepNBid = 2, kStepWidth = 3, kStepCount = 4;
__device__ __forceinline__ uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
namespace strata::kernels::qsa906 {

// Static device scratch: allocated with the module, never at runtime. The engine captures a graph at startup,
// where hipMalloc/hipHostMalloc are illegal. Sized for 8 query rows and 131072 blocks per row (max-context 204800
// has 51200 cells/4 + padding, so this leaves wide headroom). ~4.5 MB of VRAM.
constexpr int kMaxScratchRows = 8;
constexpr int kMaxScratchBlocks = 131072;
constexpr int kFixedScratchInts = kMaxScratchRows * (kCandOff + kMaxScratchBlocks) +
                                  kMaxScratchRows * (kHist1 + kHist2) + 4 * kMaxScratchRows;
// One slot per (card, stream): the pipelined verifiers of one card may run on different streams, and the
// in-kernel init handshake (per-launch epoch) must never see another launch's epoch.  4 x ~4.5 MB per card.
constexpr int kScratchSlots = 4;
__device__ int32_t g_topk906_scratch[kScratchSlots * kFixedScratchInts];
inline int topk906_fixed_scratch_ints() { return kFixedScratchInts; }
__device__ __forceinline__ int block_weight(int b, int n_bid, int n_kv) {
    return b < n_bid ? R : (n_kv - n_bid * R);
}

// Exclusive prefix sum of `v` over the block (ascending threadIdx) and the block total.
// 32-lane half-wave scans (width 32) + a 32-entry LDS combine: one barrier, no wave64 shuffle.
template <int T>
__device__ __forceinline__ int block_scan_excl(int v, int* s_wave, int* total) {
    const int t = threadIdx.x, lane = t & 31, half = (t >> 5) & 1, wave = t >> 6;
    __syncthreads();                                  // s_wave may still be read by a previous call
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up(x, o, 32);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_wave[wave * 2 + half] = x;
    __syncthreads();
    constexpr int NH = (T / 64) * 2;
    int base = 0, tot = 0;
#pragma unroll
    for (int i = 0; i < NH; ++i) {
        const int s = s_wave[i];
        if (i < wave * 2 + half) base += s;
        tot += s;
    }
    *total = tot;
    return base + x - v;
}

template <int T>
__device__ __forceinline__ int block_max(int v, int* s_wave) {
    const int t = threadIdx.x, lane = t & 31, half = (t >> 5) & 1, wave = t >> 6;
    __syncthreads();
    int m = v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = max(m, __shfl_xor(m, o, 32));
    if (lane == 0) s_wave[wave * 2 + half] = m;
    __syncthreads();
    constexpr int NH = (T / 64) * 2;
    int best = -1;
#pragma unroll
    for (int i = 0; i < NH; ++i) best = max(best, s_wave[i]);
    return best;
}

// hist[0..NB) in LDS holds weights.  Return the largest bin b with hist[b] > 0 and
// sum(hist[0..b)) <= tot - need, i.e. the bin that holds the threshold key; *total gets tot.
template <int T, int NB>
__device__ __forceinline__ int find_bin(const int* hist, int* s_pre, int* s_wave, int need, int* total) {
    const int t = threadIdx.x;
    constexpr int PER = NB / T;
    int s = 0;
#pragma unroll
    for (int i = 0; i < PER; ++i) s += hist[t * PER + i];
    int tot;
    const int pre = block_scan_excl<T>(s, s_wave, &tot);
    s_pre[t] = pre;
    const int rem = tot - need;
    int cand = -1, acc = pre;
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int b = t * PER + i;
        if (hist[b] > 0 && acc <= rem) cand = b;
        acc += hist[b];
    }
    *total = tot;
    return block_max<T>(cand, s_wave);
}

// Weight of the bins strictly above `bstar` (needs s_pre from the matching find_bin call).
template <int T, int NB>
__device__ __forceinline__ int weight_above(const int* hist, const int* s_pre, int bstar, int tot) {
    constexpr int PER = NB / T;
    const int bt = bstar / PER;
    int pb = s_pre[bt];
    for (int i = 0; i < bstar - bt * PER; ++i) pb += hist[bt * PER + i];
    return tot - pb - hist[bstar];
}

// Level-1 histogram over a chunk of blocks, then (in the last-arriving chunk of the row) the
// level-1 select: sum the kG chunk histograms, find the bin holding the width-th weight.
__global__ void __launch_bounds__(kChunkT) k1_hist(const float* __restrict__ scores,
                                                   const int32_t* __restrict__ steps,
                                                   int32_t* __restrict__ scratch, int64_t max_blocks,
                                                   int row_stride, int epoch, int do_init) {
    const int row = blockIdx.y, c = blockIdx.x, t = threadIdx.x;
    const int32_t* st = steps + row * kStepCount;
    const int n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    if (n_kv <= width) return;                        // identity row: K4 writes it
    const int nb = n_bid + 1;
    const int lo = (int) ((int64_t) c * nb / kG), hi = (int) ((int64_t) (c + 1) * nb / kG);
    int32_t* gh1 = scratch + 4 * (int64_t) gridDim.y + (int64_t) row * kHist1;
    int32_t* rowp = scratch + 4 * (int64_t) gridDim.y + (int64_t) gridDim.y * (kHist1 + kHist2) +
                    (int64_t) row * row_stride;
    __shared__ int hist[kHist1];
    __shared__ int s_pre[kChunkT];
    __shared__ int s_wave[32];
    __shared__ int s_last;
    const float* sc = scores + (int64_t) row * max_blocks;
    // Scratch init in place of the old hipMemsetAsync: a 1.6 KB memset costs a full dispatch
    // (~4.5 us here), i.e. as much as a kernel launch.  Chunk 0 of the row clears its four counter
    // bands and both histogram planes, then publishes a per-launch epoch in rowp[kEpoch]; the other
    // chunks spin on that word.  Chunk 0 never waits on anybody, so the handshake cannot deadlock
    // (and every row has its chunk 0 resident: kG*nq <= 256 blocks, ~720 block slots).
    if (do_init) {
        if (c == 0) {
            if (t < 4) scratch[(int64_t) t * gridDim.y + row] = 0;
            for (int j = t; j < kHist1; j += kChunkT) gh1[j] = 0;
            int32_t* gh2z = scratch + 4 * (int64_t) gridDim.y + (int64_t) gridDim.y * kHist1 +
                            (int64_t) row * kHist2;
            for (int j = t; j < kHist2; j += kChunkT) gh2z[j] = 0;
            __syncthreads();
            __threadfence();
            if (t == 0) atomicExch(&rowp[kEpoch], epoch);
        } else {
            if (t == 0) {
                while (atomicAdd(&rowp[kEpoch], 0) != epoch) {}
            }
            __syncthreads();
            __threadfence();
        }
    }
    // Per-chunk histogram in LDS, then flush only the nonzero bins into the row-global plane.
    // One global atomic per *block* (the naive form) serialises badly: `order_key` maps a NaN score
    // to 0 and a nonnegative score to 0x80000000|bits, so a row's weights sit in a handful of the
    // 1024 bins and every chunk hammers the same L2 lines.  A chunk touches at most kHist1 bins, so
    // the flush is a few dozen atomics instead of nb/kG.
    for (int j = t; j < kHist1; j += kChunkT) hist[j] = 0;
    __syncthreads();
    for (int b = lo + t; b < hi; b += kChunkT) {
        const int w = block_weight(b, n_bid, n_kv);
        if (w == 0) continue;                         // past the end of the block list
        atomicAdd(&hist[order_key(sc[b]) >> 22], w);
    }
    __syncthreads();
    for (int j = t; j < kHist1; j += kChunkT) {
        const int v = hist[j];
        if (v) atomicAdd(&gh1[j], v);
    }
    __threadfence();                                  // level-1 adds visible before arriving
    __syncthreads();
    if (t == 0) {
        const int old = atomicAdd(&scratch[(int64_t) 0 * gridDim.y + row], 1);
        s_last = ((old & (kG - 1)) == (kG - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (s_last == 0) return;
    // Last chunk of this row: select the level-1 digit from the combined histogram.
    for (int j = t; j < kHist1; j += kChunkT) hist[j] = gh1[j];
    __syncthreads();
    int tot;
    const int bstar = find_bin<kChunkT, kHist1>(hist, s_pre, s_wave, width, &tot);
    if (t == 0) {
        const int above = weight_above<kChunkT, kHist1>(hist, s_pre, bstar, tot);
        rowp[kP10] = bstar;
        rowp[kAbove0] = above;
        rowp[kBudget0] = width - above;
        rowp[kNCand] = 0;                             // K2 fills the candidate counter
    }
}

// Compact the blocks of the P10 bin, then (last chunk) two more 11-bit radix levels over the
// candidates: the level-2 histogram is built in the compaction pass (row-global L2 atomics), so the
// single tail block only reads a 8 KB histogram plus the packed candidate array.
__global__ void __launch_bounds__(kSelT) k2_select(const float* __restrict__ scores,
                                                   const int32_t* __restrict__ steps,
                                                   int32_t* __restrict__ scratch, int64_t max_blocks,
                                                   int row_stride) {
    const int row = blockIdx.y, c = blockIdx.x, t = threadIdx.x;
    const int32_t* st = steps + row * kStepCount;
    const int n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    if (n_kv <= width) return;
    int32_t* rowp = scratch + 4 * (int64_t) gridDim.y + (int64_t) gridDim.y * (kHist1 + kHist2) + (int64_t) row * row_stride;
    const int p10 = rowp[kP10];
    const int nb = n_bid + 1;
    const int lo = (int) ((int64_t) c * nb / kG), hi = (int) ((int64_t) (c + 1) * nb / kG);
    const float* sc = scores + (int64_t) row * max_blocks;
    int32_t* gh2 = scratch + 4 * (int64_t) gridDim.y + (int64_t) gridDim.y * kHist1 + (int64_t) row * kHist2;
    __shared__ int s_wave[32];
    __shared__ int s_base, s_last, s_d2, s_ab2;
    int cnt = 0;
    for (int b = lo + t; b < hi; b += kSelT) {
        const int w = block_weight(b, n_bid, n_kv);
        if (w == 0) continue;
        if ((int) (order_key(sc[b]) >> 22) == p10) ++cnt;
    }
    int tot;
    const int pre = block_scan_excl<kSelT>(cnt, s_wave, &tot);
    if (t == 0) s_base = atomicAdd(&rowp[kNCand], tot);  // one atomic per chunk
    __syncthreads();
    int32_t* cand = rowp + kCandOff;
    int pos = s_base + pre;                           // order is irrelevant: only weights are summed
    for (int b = lo + t; b < hi; b += kSelT) {
        const int w = block_weight(b, n_bid, n_kv);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if ((int) (k >> 22) != p10) continue;
        if (pos < max_blocks) cand[pos] = (int32_t) (((uint32_t) w << 22) | (k & 0x3FFFFFu));
        atomicAdd(&gh2[(k >> 11) & (kHist2 - 1)], w);  // level-2 histogram, row-global
        ++pos;
    }
    __threadfence();                                  // candidates + level-2 adds visible
    __syncthreads();
    if (t == 0) {
        const int old = atomicAdd(&scratch[(int64_t) 1 * gridDim.y + row], 1);
        s_last = ((old & (kG - 1)) == (kG - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (s_last == 0) return;
    // Atomic read: this line (kP10/kBudget0/kNCand) was cached in L1 at kernel entry, so a plain
    // load can return the pre-compaction 0 instead of the count the other chunks just added.
    const int ncand = atomicAdd(&rowp[kNCand], 0);
    if (ncand <= 0) return;
    const int budget0 = rowp[kBudget0];
    __shared__ int hist[kHist2];
    __shared__ int s_pre[kSelT];
    for (int j = t; j < kHist2; j += kSelT) hist[j] = gh2[j];
    __syncthreads();
    int tot2;
    const int d2 = find_bin<kSelT, kHist2>(hist, s_pre, s_wave, budget0, &tot2);
    if (t == 0) {
        s_d2 = d2;
        s_ab2 = weight_above<kSelT, kHist2>(hist, s_pre, d2, tot2);
    }
    __syncthreads();
    for (int j = t; j < kHist2; j += kSelT) hist[j] = 0;
    __syncthreads();
    for (int i = t; i < ncand; i += kSelT) {          // level 3: key bits 10:0
        const int p = cand[i];
        if (((p >> 11) & (kHist2 - 1)) == s_d2) atomicAdd(&hist[p & (kHist3 - 1)], p >> 22);
    }
    __syncthreads();
    int tot3;
    const int d3 = find_bin<kSelT, kHist3>(hist, s_pre, s_wave, budget0 - s_ab2, &tot3);
    if (t == 0) {
        const int ab3 = weight_above<kSelT, kHist3>(hist, s_pre, d3, tot3);
        rowp[kD2] = d2;
        rowp[kAbove2] = s_ab2;
        rowp[kD3] = d3;
        rowp[kAbove3] = ab3;
        rowp[kThr] = (int32_t) (((uint32_t) p10 << 22) | ((uint32_t) d2 << 11) | (uint32_t) d3);
        rowp[kEqBudget] = budget0 - s_ab2 - ab3;
    }
}

// Count + emit in one launch.  A launch costs ~4.5 us on this box, so the old k3_count and k4_emit
// are fused with a device-side handshake: every chunk counts its weights above / at the threshold,
// the last arriving chunk turns those counts into per-chunk output bases (gt cells first, then the
// eq tie, so one scan of the 32 chunks), publishes them with a threadfence and sets the row's ready
// flag; the other chunks spin on that flag and then emit their slice at their own bases in ascending
// cell order.  All kG*nq blocks of a row are resident at once (<= 256 blocks, 256 threads), so the
// spin cannot deadlock; the flag is cleared by the stream memset before the launch.
__global__ void __launch_bounds__(kEmitT) k34_emit(const float* __restrict__ scores,
                                                   const int32_t* __restrict__ steps, int64_t max_blocks,
                                                   int64_t cap, int32_t* __restrict__ ids,
                                                   int32_t* __restrict__ scratch, int row_stride) {
    const int row = blockIdx.y, c = blockIdx.x, t = threadIdx.x;
    const int32_t* st = steps + row * kStepCount;
    const int n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + (int64_t) row * cap;
    if (n_kv <= width) {                              // identity row: chunk 0 writes it, no handshake
        if (c != 0) return;
        for (int j = t; j < n_kv; j += kEmitT) out[j] = j;
        return;
    }
    int32_t* rowp = scratch + 4 * (int64_t) gridDim.y + (int64_t) gridDim.y * (kHist1 + kHist2) + (int64_t) row * row_stride;
    const uint32_t thr = (uint32_t) rowp[kThr];
    const int nb = n_bid + 1;
    const int cLo = (int) ((int64_t) c * nb / kG), cHi = (int) ((int64_t) (c + 1) * nb / kG);
    const int nbc = cHi - cLo;
    const int per = (nbc + kEmitT - 1) / kEmitT;      // contiguous slice: emit order must be cell order
    const int lo = cLo + (t * per < nbc ? t * per : nbc);
    const int hi = cLo + ((t + 1) * per < nbc ? (t + 1) * per : nbc);
    const float* sc = scores + (int64_t) row * max_blocks;
    __shared__ int s_wave[32];
    __shared__ int s_last, s_gt[kG], s_eq[kG];
    int gt = 0, eq = 0;
    for (int b = lo; b < hi; ++b) {
        const int w = block_weight(b, n_bid, n_kv);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    int tg, te;
    block_scan_excl<kEmitT>(gt, s_wave, &tg);
    block_scan_excl<kEmitT>(eq, s_wave, &te);
    if (t == 0) {
        rowp[kCkOff + c] = tg;
        rowp[kCkOff + kG + c] = te;
    }
    __syncthreads();
    __threadfence();                                  // counts visible before arriving
    __syncthreads();
    if (t == 0) {
        const int old = atomicAdd(&scratch[(int64_t) 2 * gridDim.y + row], 1);
        s_last = ((old & (kG - 1)) == (kG - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (s_last != 0) {                                // block-uniform: last arrival computes the bases
        // 32-step scan over LDS (the counts are one L2 access; a serial walk over global counts cost
        // ~5 us of tail latency).  Read and write the counts in parallel, scan them in one thread.
        if (t < kG) {
            s_gt[t] = rowp[kCkOff + t];
            s_eq[t] = rowp[kCkOff + kG + t];
        }
        __syncthreads();
        if (t == 0) {
            const int eq_budget = rowp[kEqBudget];
            int g = 0, used = 0;
            for (int cc = 0; cc < kG; ++cc) {
                const int gc = s_gt[cc], ec = s_eq[cc];
                const int left = max(eq_budget - used, 0);
                const int take = min(left, ec);
                s_gt[cc] = g;                         // chunk's output base
                s_eq[cc] = take;                      // tie cells this chunk may emit
                g += gc + take;
                used += take;
            }
        }
        __syncthreads();
        if (t < kG) {
            rowp[kCkOff + t] = s_gt[t];
            rowp[kCkOff + kG + t] = s_eq[t];
        }
        __threadfence();                              // bases visible before the ready flag
        __syncthreads();
        if (t == 0) atomicExch(&scratch[(int64_t) 3 * gridDim.y + row], 1);
    }
    if (t == 0) {                                     // wait for the bases: the row emits in full
        while (atomicAdd(&scratch[(int64_t) 3 * gridDim.y + row], 0) == 0) {
        }
    }
    __syncthreads();
    // Emit this chunk's slice, in ascending cell order, at its own base.  The bases are read with an
    // atomic (L1-bypassing) load because another block of this same launch wrote them.
    const int gt_base = (int) atomicAdd(&rowp[kCkOff + c], 0);
    const int eq_left = (int) atomicAdd(&rowp[kCkOff + kG + c], 0);
    int te_e, tg_e;
    const int eq_pre = block_scan_excl<kEmitT>(eq, s_wave, &te_e);
    int allow = eq_left - eq_pre;                     // ties this thread may emit
    if (allow < 0) allow = 0;
    if (allow > eq) allow = eq;
    const int pre_s = block_scan_excl<kEmitT>(gt + allow, s_wave, &tg_e);
    int pos = gt_base + pre_s, left = allow;
    for (int b = lo; b < hi; ++b) {
        const int w = block_weight(b, n_bid, n_kv);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) {
            const int e = pos + w < width ? pos + w : width;
            for (int p = pos; p < e; ++p) out[p] = (int32_t) (b * R + (p - pos));
            pos += w;
        } else if (k == thr) {
            const int tk = left < w ? left : w;
            const int e = pos + tk < width ? pos + tk : width;
            for (int p = pos; p < e; ++p) out[p] = (int32_t) (b * R + (p - pos));
            pos += tk;
            left -= tk;
        }
    }
}

// topk906: chunked three-level radix select (three launches, see the header block above).
// QSA_TOPK906_BASELINE=1 (or any non-'0' first char) forces the stock path at runtime.
hipError_t topk906_launch(const float* scores, const int32_t* steps, int64_t max_blocks, int64_t cap,
                                         int32_t* ids, int32_t* scratch, int nq, int scratch_ints,
                                         hipStream_t stream) {
    if (nq <= 0) return hipSuccess;
    const int64_t row_stride = (int64_t) kCandOff + max_blocks;
    const int64_t hdr = 4 * (int64_t) nq;               // 3 arrival-counter bands + ready flags
    const int64_t hists = (int64_t) nq * (kHist1 + kHist2);  // row-global level-1/2 histograms
    if (scratch == nullptr || (int64_t) scratch_ints < hdr + hists + row_stride * nq) return hipErrorInvalidValue;
    // The test poisons scratch (0x5A5A5A5A); the counters must start aligned for the
    // `old & (kG-1)` last-arrival test and the histograms must start at zero.  k1 chunk 0 of every row
    // now does that clearing in place (a 1.6 KB memset costs a full dispatch, ~4.5 us on this box);
    // the epoch makes the handshake immune to the poison and to a reused buffer.  Rows that do not
    // fit in one residency round keep the old stream memset.
    static std::atomic<uint32_t> s_epoch{0};   // host threads of both stages launch: no torn increments
    uint32_t epoch = s_epoch.fetch_add(1u) + 1u;
    if (epoch == 0u || epoch == 0x5A5A5A5Au) epoch = s_epoch.fetch_add(1u) + 1u;
    const bool dev_init = (int64_t) kG * nq <= 512;
    if (!dev_init) {
        hipError_t e = hipMemsetAsync(scratch, 0, sizeof(int32_t) * (size_t) (hdr + hists), stream);
        if (e != hipSuccess) return e;
    }
    const int rs = (int) row_stride;
    const dim3 g1(kG, (unsigned) nq);
    k1_hist<<<g1, kChunkT, 0, stream>>>(scores, steps, scratch, max_blocks, rs, (int) epoch,
                                        dev_init ? 1 : 0);
    k2_select<<<g1, kSelT, 0, stream>>>(scores, steps, scratch, max_blocks, rs);
    k34_emit<<<g1, kEmitT, 0, stream>>>(scores, steps, max_blocks, cap, ids, scratch, rs);
    return hipGetLastError();
}

// Ints of scratch topk906 needs: 4*nq header ints + per row kCandOff (state, counts, level-1 hists) + max_blocks.
int topk906_scratch_ints(int nq, int64_t max_blocks) {
    const int64_t n = nq > 0 ? nq : 1;
    const int64_t row_stride = (int64_t) kCandOff + (max_blocks > 0 ? max_blocks : 0);
    const int64_t need = 4 * n + n * (kHist1 + kHist2) + row_stride * n;
    return (int) (need > INT32_MAX ? INT32_MAX : need);
}
}  // namespace strata::kernels::qsa906
