// gfx906 (Vega 20 / MI50 / Radeon Pro VII) grouped-MoE GEMM for prefill — STRATA-INKLING-3 Build A.
//
// Replaces (for gfx906 devices and STRATA_INK906 != 0) the two grouped-MoE stage kernels used by the
// non-WMMA prefill path:
//     k_moe_grouped_w13_situ   (gate/up + SITU)   old grid ((inter+3)/4, n_exp),  block 256, 156 VGPR
//     k_moe_grouped_w2         (down projection)  old grid ((D + 7)/8, n_exp),   block 256, 156 VGPR
// Old cost at --ep-split 0.5, 512-token prefill (rocprofv3, lab/strata/ANALYSIS-inkling-speed.md):
// w13 57.6 % of the prefill time (69 ms/call), w2 24.3 % (29 ms/call); ~1.5 % of fp16 dot2 peak.
// Why the stock path loses: one wave streams one expert row at a time from HBM and dequantises per
// lane, re-reading the whole expert for every 8-token tile (m_e/8 passes over the weights), 156 VGPR
// means 1 wave per SIMD, and there is no weight reuse between tokens at all.
//
// New mapping (both kernels): one workgroup = one expert x TM tokens x TN weight rows.
//   block 128 threads (2 waves), 8 row groups x 16 lanes:
//     tg = tid >> 4  (0..7)  -> tokens 4*tg .. 4*tg+3   (4 independent fdot2 accumulators)
//     rg = tid & 15  (0..15) -> rows 8*rg .. 8*rg+7     (8 rows, 4 gate/up pairs)
//   Per K step (KS = 64 = exactly one S_K sub-block, one scale per step):
//     phase 1 (sync):  thread tid dequantises weight row (tid) for 64 K elements -> sW, and its
//                      sub-block scale -> sEff[tid]; threads copy the 4 x KS X tile tokens -> sX.
//     phase 2 (sync):  each thread holds a 4 tokens x 8 rows micro-tile in fp32 registers (32 acc);
//                      per 8 K elements: 8 b128 sW loads + 4 b128 sX loads = 256 MACs;
//                      d = fdot2 chain over the 8 elements, acc += d * sEff[row] in fp32.
//   K loop: D/64 steps (w13, K = D) or inter/64 steps (w2, K = inter).
// Precision: weight tile is stored in LDS *unscaled* fp16 (bit-exact decode of the S_K block, the same
// bytes strided decode_sk_8_unscaled_f16 returns to the stock kernel) and the sub-block scale is applied
// to the fp32 partial sum, exactly like the stock kernel's fmaf(d, eff, acc). fp32 accumulation.
//
// Scratch: 0 VGPR spills by design (target <= 84 VGPR -> 3 waves/SIMD). LDS: w13 23 KB, w2 23 KB.
// HIP-graph safe: no host sync, no allocation, no printf unless STRATA_INK906_CHECK is set.
//
// Shadow check (STRATA_INK906_CHECK=1): the first 3 calls of each launch site on each card also run the
// stock kernel into a scratch buffer; a compare kernel prints
//   [ink906-check] <kernel> card=<n> B=<b> max_rel=<max|d|/max|ref|> rms_rel=<rms(d)/rms(ref)>
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "ink_hip_codecs.hip.h"

namespace strata::inkling2::hip {
namespace ink906 {

// ---------------- host-side gates ----------------

// Set once by the loader (ink_hip_backend.hip.cpp) from the per-expert wire codes: true only when every
// expert's gate/up and down code is one this header implements. Otherwise the stock kernel is used.
inline bool& formats_ok_ref() { static bool v = false; return v; }
inline bool formats_ok() { return formats_ok_ref(); }

inline bool check_on() {
    static const bool v = [] { const char* e = std::getenv("STRATA_INK906_CHECK"); return e && e[0] != '0'; }();
    return v;
}

// true when the current (launch) device is gfx906, cached per device index.
inline bool enabled_for_device(int dev) {
    static bool cache[16] = {};
    static bool init[16] = {};
    if (dev < 0 || dev >= 16) return false;
    if (!init[dev]) {
        init[dev] = true;
        hipDeviceProp_t p{};
        if (hipGetDeviceProperties(&p, dev) == hipSuccess)
            cache[dev] = (std::strstr(p.gcnArchName, "gfx906") != nullptr);
    }
    return cache[dev];
}

// ---------------- kernel ----------------

// Strata-GFX906 (2026-11-24): fast S4_K sub-group decode for the grouped GEMM's weight phase. The probe (2k prompt) showed
// the per-row decode costing as much as the math (2.55 s vs 2.8 s of 6.84 s). Here: one row's 32 nibble bytes from a
// 2-byte aligned address with 9 aligned dword loads + alignbyte, then per byte pair v_perm | 0x6400 magic (fp16 1024 + q)
// and packed fp16 (h - 1024) * 2 - 15: the same exact odd values 2q - 15 as decode_sk_8_unscaled_f16.
typedef _Float16 gfh2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ void ld32_a2(const uint8_t* p, uint32_t w[8]) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const uint32_t* q = reinterpret_cast<const uint32_t*>(a & ~static_cast<uintptr_t>(3));
    const uint32_t sh = static_cast<uint32_t>(a & 3u);
    uint32_t d[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) d[i] = q[i];      // the expert arenas carry +256 bytes, so d[8] stays inside
#pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = __builtin_amdgcn_alignbyte(d[i + 1], d[i], sh);
}
__device__ __forceinline__ uint32_t s4_pair(uint32_t ev, uint32_t od, int i) {
    const uint32_t bits = __builtin_amdgcn_perm(od, ev, static_cast<uint32_t>(i | (0x0C << 8) | ((4 + i) << 16) | (0x0C << 24))) | 0x64006400u;
    gfh2 h = __builtin_bit_cast(gfh2, bits);
    const gfh2 c1024 = {static_cast<_Float16>(1024.0f), static_cast<_Float16>(1024.0f)};
    const gfh2 two = {static_cast<_Float16>(2.0f), static_cast<_Float16>(2.0f)};
    const gfh2 m15 = {static_cast<_Float16>(-15.0f), static_cast<_Float16>(-15.0f)};
    h = (h - c1024) * two + m15;
    return __builtin_bit_cast(uint32_t, h);
}
__device__ __forceinline__ void ld16_a2(const uint8_t* p, uint32_t w[4]) {   // 16 bytes from a 2-byte aligned address
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const uint32_t* q = reinterpret_cast<const uint32_t*>(a & ~static_cast<uintptr_t>(3));
    const uint32_t sh = static_cast<uint32_t>(a & 3u);
    uint32_t d[5];
#pragma unroll
    for (int i = 0; i < 5; ++i) d[i] = q[i];
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = __builtin_amdgcn_alignbyte(d[i + 1], d[i], sh);
}
__device__ __forceinline__ uint32_t spread_nib4(uint32_t x) {   // 4 nibbles (bits 0..15) -> bytes 0..3
    x = (x | (x << 8)) & 0x00FF00FFu;
    return (x | (x << 4)) & 0x0F0F0F0Fu;
}
__device__ __forceinline__ uint32_t s6_pair(uint32_t ev, uint32_t od, int i) {   // S6_K: 6-bit q -> 2q - 63, exact
    const uint32_t bits = __builtin_amdgcn_perm(od, ev, static_cast<uint32_t>(i | (0x0C << 8) | ((4 + i) << 16) | (0x0C << 24))) | 0x64006400u;
    gfh2 h = __builtin_bit_cast(gfh2, bits);
    const gfh2 c1024 = {static_cast<_Float16>(1024.0f), static_cast<_Float16>(1024.0f)};
    const gfh2 two = {static_cast<_Float16>(2.0f), static_cast<_Float16>(2.0f)};
    const gfh2 m63 = {static_cast<_Float16>(-63.0f), static_cast<_Float16>(-63.0f)};
    h = (h - c1024) * two + m63;
    return __builtin_bit_cast(uint32_t, h);
}
inline bool fast_s4() {   // STRATA_INK906_FAST_S4=0: the old per-8 decode in the grouped GEMM
    static const bool v = [] { const char* e = std::getenv("STRATA_INK906_FAST_S4"); return !(e && e[0] == '0'); }();
    return v;
}
__device__ int g_fast_s4 = 1;
__device__ int g_pf_on = 0;   // STRATA_INK906_GROUPED_PF=1: register prefetch of the next K step. BROKEN (2026-11-24: gate KLD 7.75, max_rel 1.4; +3.6 % only): off

__device__ int g_grouped_probe = 0;   // DEBUG: set from STRATA_INK906_GROUPED_PROBE at the first launch
inline void set_grouped_probe() {
    static bool done = false;
    if (done) return;
    done = true;
    const char* pfe = std::getenv("STRATA_INK906_GROUPED_PF");
    const int pf = (pfe && pfe[0] == '1') ? 1 : 0;   // opt-in: the prefetch path is wrong today (see g_pf_on)
    if (pf) for (int d = 0; d < 2; ++d) { int cur = 0; (void)hipGetDevice(&cur); (void)hipSetDevice(d); (void)hipMemcpyToSymbol(HIP_SYMBOL(g_pf_on), &pf, sizeof(pf)); (void)hipSetDevice(cur); }
    const int f = fast_s4() ? 1 : 0;
    if (!f) for (int d = 0; d < 2; ++d) { int cur = 0; (void)hipGetDevice(&cur); (void)hipSetDevice(d); (void)hipMemcpyToSymbol(HIP_SYMBOL(g_fast_s4), &f, sizeof(f)); (void)hipSetDevice(cur); }
    const char* e = std::getenv("STRATA_INK906_GROUPED_PROBE");
    const int v = e ? std::atoi(e) : 0;
    if (v) for (int d = 0; d < 2; ++d) { int cur = 0; (void)hipGetDevice(&cur); (void)hipSetDevice(d); (void)hipMemcpyToSymbol(HIP_SYMBOL(g_grouped_probe), &v, sizeof(v)); (void)hipSetDevice(cur); }
}
inline bool grouped_sr() {   // STRATA_INK906_GROUPED_SR=0: the contiguous-row mapping (16-way LDS bank conflicts)
    static const bool v = [] { const char* e = std::getenv("STRATA_INK906_GROUPED_SR"); return !(e && e[0] == '0'); }();
    return v;
}
inline bool grouped256() {   // STRATA_INK906_GROUPED256=1: the 256-thread variant (2026-11-24: correct but slower, LDS-bound)
    static const bool v = [] { const char* e = std::getenv("STRATA_INK906_GROUPED256"); return e && e[0] == '1'; }();   // opt-in: measured slower (LDS-bound), 239 vs 269.5 tok/s at 2k
    return v;
}

constexpr int kTM  = 32;   // tokens per tile
constexpr int kTN  = 128;  // weight rows per tile (64 gate/up pairs for w13)
constexpr int kKS  = 64;   // K step = one S_K sub-block
constexpr int kXP  = kKS + 8;  // LDS stride in halves (144 B rows: 16-byte padded)

__device__ __forceinline__ bool sk_code_ok(int code) {
    return code == CODE_S2_K || code == CODE_S3_K || code == CODE_S4_K ||
           code == CODE_S5_K || code == CODE_S6_K || code == CODE_S8_K;
}

// MODE 0: gate/up + SITU (writes bucket_act);  MODE 1: down projection (writes bucket_y fp32).
// NT = 128: 4 tokens x 8 rows per thread, one weight row decoded per thread (the first version: 183/169 VGPRs, so one
// wave per SIMD). NT = 256 (2026-11-24): the same 32 x 128 tile and LDS, 2 tokens x 8 rows per thread and two threads per
// weight row (32 values each): half the accumulators and dequant per thread, two waves per SIMD at the same LDS.
// SR (2026-11-24): thread rg takes rows rg + 16 r instead of 8 rg + r. With 144-byte LDS rows the contiguous mapping put
// the 16 lanes of a row group 1,152 bytes apart, the same bank group for every b128 weight read (a 16-way conflict).
template <int MODE, int NT = 128, bool SR = false>
__global__ void __launch_bounds__(NT) k906_moe_grouped(
        const GpuExpertDesc* __restrict__ exps, const int32_t* __restrict__ exp_off,
        const int32_t* __restrict__ bucket_tok, const half_t* __restrict__ src,
        half_t* __restrict__ out_act, float* __restrict__ out_y,
        int D, int inter, float beta, float lb) {
    const int eid = blockIdx.y;
    const int beg = exp_off[eid];
    const int end = exp_off[eid + 1];
    if (beg >= end) return;
    const GpuExpertDesc desc = exps[eid];
    if (!desc.body) return;
    const bool raw = (MODE == 0) && (desc.gu_code == CODE_GGUF_RAW);  // native Q4_K gate/up
    const int code = (MODE == 0) ? static_cast<int>(desc.gu_code) : static_cast<int>(desc.dn_code);
    if (!raw && !sk_code_ok(code)) return;

    const int K      = (MODE == 0) ? D : inter;      // reduction length
    const int rows   = (MODE == 0) ? 2 * inter : D;  // output rows
    const int r0     = blockIdx.x * kTN;
    if (r0 >= rows) return;
    const int t0     = blockIdx.z * kTM;
    const int m_e    = end - beg;
    if (t0 >= m_e) return;
    const int tm     = (m_e - t0 < kTM) ? (m_e - t0) : kTM;
    const int nsb    = K >> 8;              // S_K superblocks (256 elements) per weight row
    const int sb_b   = sk_sb_bytes(code);
    const int sub_per_row = K >> 6;         // 64-element sub-blocks per row

    constexpr int TQ = (NT == 256) ? 2 : 4;    // tokens per thread
    constexpr int UW = (NT == 256) ? 4 : 8;    // 8-element weight vectors decoded per thread per K step
    const int tid = threadIdx.x;
    const int tg  = tid >> 4;               // NT/16 groups -> tokens TQ*tg .. TQ*tg+TQ-1
    const int rg  = tid & 15;               // 0..15 -> rows 8*rg..8*rg+7
    const int tbase = TQ * tg;
    const int wl  = (NT == 256) ? (tid >> 1) : tid;   // the LDS weight row this thread fills
    const int u0  = (NT == 256) ? (tid & 1) * UW : 0; // its first 8-element vector in that row

    __shared__ alignas(16) half_t sW[kTN * kXP];
    __shared__ alignas(16) half_t sX[kTM * kXP];
    __shared__ alignas(16) float  sEff[kTN];

    float acc[TQ][8];
#pragma unroll
    for (int q = 0; q < TQ; ++q)
#pragma unroll
        for (int r = 0; r < 8; ++r) acc[q][r] = 0.0f;

    // row base for this thread's weight row (phase-1 fill, one row per thread)
    const int wrow = r0 + wl;
    const bool w_ok = (wrow < rows) && (wl < kTN);
    const uint8_t* wrow_base = nullptr;
    const HipGgufExpertHeader* hdr = raw ? reinterpret_cast<const HipGgufExpertHeader*>(desc.body) : nullptr;
    size_t wrb = 0;
    int src_row = 0;
    float ext_sc = 1.0f;
    if (w_ok) {
        if (raw) {
            // native Q4_K rows: body + 32 + src_row * row_bytes; gate/up rows alternate
            wrb     = hip_gguf_row_bytes(hdr->gu_type, D);
            src_row = (hdr->flags & 1u) ? wrow : (((wrow & 1) ? inter : 0) + (wrow >> 1));
            ext_sc  = (wrow & 1) ? hdr->up_scale : hdr->gate_scale;
        } else if (MODE == 0) {
            // w13 S_K layout: body = [inter halves sq] then 2*inter row-major rows, gate/up interleaved
            // (row 2j = gate j, row 2j+1 = up j), each row = nsb superblocks of sb_b bytes.
            wrow_base = desc.body + static_cast<size_t>(inter) * 2 + static_cast<size_t>(wrow) * nsb * sb_b;
        } else {
            // w2 S_K layout: body + dn_offset = paired 2-row superblocks (resolved per step below).
            const int sb_per_pair = (2 * inter) >> 8;
            wrow_base = desc.body + desc.dn_offset + static_cast<size_t>(wrow >> 1) * sb_per_pair * sb_b;
        }
    }

    const int ntok = tm - tbase;  // tokens handled by this thread group (may be <= 0 for a partial last tile)
    const bool fast_s4_dev = (g_fast_s4 != 0);
    const int probe = g_grouped_probe;   // DEBUG timing probe (STRATA_INK906_GROUPED_PROBE): 1 = no decode, 2 = no math
    // Strata-GFX906 (2026-11-24): for the fast S4_K / S6_K paths the next K step's raw bytes (nibbles, the S6 high plane,
    // the header) are loaded into registers before the math phase, so their latency hides behind it (the probe after the
    // fast decodes: decode 1.25 s vs math 2.58 s of a 5.5 s 2k prompt; each lane reads its own row, ~1.2 KB apart).
    const bool pf_ok = w_ok && !raw && NT == 128 && fast_s4_dev && g_pf_on != 0 &&
                       ((MODE == 0 && code == CODE_S4_K) || (MODE == 1 && code == CODE_S6_K));
    uint32_t pn[9], phi[5], phd[3];
    uint32_t pn_sh = 0, phi_sh = 0, phd_sh = 0;
    int pf_g = 0;
    auto pf_fetch = [&](int kk) {
        const int sg = kk >> 6;
        const uint8_t* b;
        int gg;
        if (MODE == 0) {
            b = wrow_base + static_cast<size_t>(kk >> 8) * sb_b;
            gg = sg & 3;
        } else {
            const int sub_global = (wrow & 1) * sub_per_row + sg;
            b = wrow_base + static_cast<size_t>(sub_global >> 2) * sb_b;
            gg = sub_global & 3;
        }
        pf_g = gg;
        uintptr_t a = reinterpret_cast<uintptr_t>(b + 6 + (gg << 5));
        const uint32_t* q = reinterpret_cast<const uint32_t*>(a & ~static_cast<uintptr_t>(3));
        pn_sh = static_cast<uint32_t>(a & 3u);
#pragma unroll
        for (int i = 0; i < 9; ++i) pn[i] = q[i];
        if (MODE == 1) {
            a = reinterpret_cast<uintptr_t>(b + 6 + 128 + (gg << 4));
            q = reinterpret_cast<const uint32_t*>(a & ~static_cast<uintptr_t>(3));
            phi_sh = static_cast<uint32_t>(a & 3u);
#pragma unroll
            for (int i = 0; i < 5; ++i) phi[i] = q[i];
        }
        a = reinterpret_cast<uintptr_t>(b);
        q = reinterpret_cast<const uint32_t*>(a & ~static_cast<uintptr_t>(3));
        phd_sh = static_cast<uint32_t>(a & 3u);
        phd[0] = q[0]; phd[1] = q[1]; phd[2] = q[2];
    };
    auto pf_store = [&](half_t* dst) {
        const uint32_t h0 = __builtin_amdgcn_alignbyte(phd[1], phd[0], phd_sh);   // header bytes 0..3
        const uint32_t h1 = __builtin_amdgcn_alignbyte(phd[2], phd[1], phd_sh);   // header bytes 4..7
        const float D = static_cast<float>(__builtin_bit_cast(_Float16, static_cast<uint16_t>(h0 & 0xFFFFu)));
        const uint32_t ub = (pf_g < 2) ? ((h0 >> (16 + 8 * pf_g)) & 0xFFu) : ((h1 >> (8 * (pf_g - 2))) & 0xFFu);
        sEff[wl] = D * (static_cast<float>(ub) * (1.0f / 255.0f));     // as decode_sk_sub_eff_i8
        uint32_t w[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) w[i] = __builtin_amdgcn_alignbyte(pn[i + 1], pn[i], pn_sh);
        if (MODE == 0) {
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const uint32_t ev = w[u] & 0x0F0F0F0Fu, od = (w[u] >> 4) & 0x0F0F0F0Fu;
                *reinterpret_cast<uint2*>(dst + u * 8 + 0) = make_uint2(s4_pair(ev, od, 0), s4_pair(ev, od, 1));
                *reinterpret_cast<uint2*>(dst + u * 8 + 4) = make_uint2(s4_pair(ev, od, 2), s4_pair(ev, od, 3));
            }
        } else {
            uint32_t hw[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) hw[i] = __builtin_amdgcn_alignbyte(phi[i + 1], phi[i], phi_sh);
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const uint32_t hb = (hw[u >> 1] >> (16 * (u & 1))) & 0xFFFFu;
                const uint32_t ev = (w[u] & 0x0F0F0F0Fu) | (spread_nib4(hb & 0x3333u) << 4);
                const uint32_t od = ((w[u] >> 4) & 0x0F0F0F0Fu) | (spread_nib4((hb >> 2) & 0x3333u) << 4);
                *reinterpret_cast<uint2*>(dst + u * 8 + 0) = make_uint2(s6_pair(ev, od, 0), s6_pair(ev, od, 1));
                *reinterpret_cast<uint2*>(dst + u * 8 + 4) = make_uint2(s6_pair(ev, od, 2), s6_pair(ev, od, 3));
            }
        }
    };
    if (pf_ok && probe != 1) pf_fetch(0);
    for (int k0 = 0; k0 < K; k0 += kKS) {
        __syncthreads();
        // ---- phase 1: weight tile (one row per thread) ----
        if (w_ok && probe != 1) {
            half_t* dst = sW + wl * kXP;
            if (pf_ok) {
                pf_store(dst);
            } else if (raw) {
                const uint8_t* wr = desc.body + 32 + static_cast<size_t>(src_row) * wrb;
                if (u0 == 0) sEff[wl] = 1.0f;  // raw decode already carries gate/up scale
#pragma unroll
                for (int u = u0; u < u0 + UW; ++u) {
                    const uint4 wv = hip_gguf_decode_8_f16(hdr->gu_type, wr, k0 + u * 8, ext_sc);
                    *reinterpret_cast<uint2*>(dst + u * 8 + 0) = make_uint2(wv.x, wv.y);
                    *reinterpret_cast<uint2*>(dst + u * 8 + 4) = make_uint2(wv.z, wv.w);
                }
            } else {
                const int sg = k0 >> 6;
                const uint8_t* blk;
                int g;
                if (MODE == 0) {
                    blk = wrow_base + static_cast<size_t>(k0 >> 8) * sb_b;
                    g   = sg & 3;
                } else {
                    const int sub_global = (wrow & 1) * sub_per_row + sg;
                    blk = wrow_base + static_cast<size_t>(sub_global >> 2) * sb_b;
                    g   = sub_global & 3;
                }
                if (u0 == 0) sEff[wl] = decode_sk_sub_eff_i8(blk, code, g);
                if (MODE == 0 && NT == 128 && code == CODE_S4_K && fast_s4_dev) {
                    uint32_t w[8];
                    ld32_a2(blk + 6 + (g << 5), w);
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const uint32_t ev = w[u] & 0x0F0F0F0Fu, od = (w[u] >> 4) & 0x0F0F0F0Fu;
                        *reinterpret_cast<uint2*>(dst + u * 8 + 0) = make_uint2(s4_pair(ev, od, 0), s4_pair(ev, od, 1));
                        *reinterpret_cast<uint2*>(dst + u * 8 + 4) = make_uint2(s4_pair(ev, od, 2), s4_pair(ev, od, 3));
                    }
                } else if (MODE == 1 && NT == 128 && code == CODE_S6_K && fast_s4_dev) {
                    // S6_K sub-group g: low nibbles at pl + 32g (32 bytes), high 2-bit plane at pl + 128 + 16g (16 bytes)
                    uint32_t w[8], hw[4];
                    ld32_a2(blk + 6 + (g << 5), w);
                    ld16_a2(blk + 6 + 128 + (g << 4), hw);
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const uint32_t hb = (hw[u >> 1] >> (16 * (u & 1))) & 0xFFFFu;   // values 8u..8u+7, 2 bits each
                        const uint32_t ev = (w[u] & 0x0F0F0F0Fu) | (spread_nib4(hb & 0x3333u) << 4);
                        const uint32_t od = ((w[u] >> 4) & 0x0F0F0F0Fu) | (spread_nib4((hb >> 2) & 0x3333u) << 4);
                        *reinterpret_cast<uint2*>(dst + u * 8 + 0) = make_uint2(s6_pair(ev, od, 0), s6_pair(ev, od, 1));
                        *reinterpret_cast<uint2*>(dst + u * 8 + 4) = make_uint2(s6_pair(ev, od, 2), s6_pair(ev, od, 3));
                    }
                } else
#pragma unroll
                for (int u = u0; u < u0 + UW; ++u) {
                    const uint4 wv = decode_sk_8_unscaled_f16(blk + 6, code, (g << 6) + u * 8);
                    *reinterpret_cast<uint2*>(dst + u * 8 + 0) = make_uint2(wv.x, wv.y);
                    *reinterpret_cast<uint2*>(dst + u * 8 + 4) = make_uint2(wv.z, wv.w);
                }
            }
        }
        // ---- phase 1: X tile (4 b128 vectors per token) ----
        const int nvec = tm * 8;
        for (int i = tid; i < nvec; i += NT) {
            const int t  = i >> 3;
            const int qv = i & 7;
            const int slot = beg + t0 + t;
            const int tok  = (MODE == 0) ? bucket_tok[slot] : slot;  // MODE 1 reads bucket-ordered rows
            const half_t* xp = src + static_cast<size_t>(tok) * K + k0 + qv * 8;
            *reinterpret_cast<uint4*>(sX + t * kXP + qv * 8) = *reinterpret_cast<const uint4*>(xp);
        }
        __syncthreads();
        if (pf_ok && probe != 1 && k0 + kKS < K) pf_fetch(k0 + kKS);   // flies during the math below
        if (probe == 2) continue;
        // ---- phase 2: 4 tokens x 8 rows micro-tile ----
        uint4 xv[TQ];
        const int wbase = 8 * rg;   // (SR: rows rg + 16 r, see lrow below)
        // Strata-GFX906 (2026-11-24): the sub-block scale covers the whole K step, so the 64-value dot is summed first and
        // scaled once (was one sEff read + one fma per 8 values). STRATA_INK906_FAST_S4=0 also restores the old order.
        float dsum[TQ][8];
#pragma unroll
        for (int q = 0; q < TQ; ++q)
#pragma unroll
            for (int r = 0; r < 8; ++r) dsum[q][r] = 0.0f;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
#pragma unroll
            for (int q = 0; q < TQ; ++q) {
                const int t = (q < ntok) ? (tbase + q) : (tm - 1);
                xv[q] = *reinterpret_cast<const uint4*>(sX + t * kXP + u * 8);
            }
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int lr = SR ? (rg + 16 * r) : (wbase + r);
                const uint4 wv = *reinterpret_cast<const uint4*>(sW + lr * kXP + u * 8);
#pragma unroll
                for (int q = 0; q < TQ; ++q) {
                    float d = fdot2_f32(wv.x, xv[q].x, dsum[q][r]);
                    d = fdot2_f32(wv.y, xv[q].y, d);
                    d = fdot2_f32(wv.z, xv[q].z, d);
                    dsum[q][r] = fdot2_f32(wv.w, xv[q].w, d);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float eff = sEff[SR ? (rg + 16 * r) : (wbase + r)];
#pragma unroll
            for (int q = 0; q < TQ; ++q) acc[q][r] = fmaf(dsum[q][r], eff, acc[q][r]);
        }
    }

    // ---- epilogue ----
    if (MODE == 0 && SR) {
        // rows r0 + rg + 16 r: even rg lanes hold gate rows, the odd neighbour (lane ^ 1) the matching up rows
        const half_t* sq = reinterpret_cast<const half_t*>(desc.body);
        const bool need_sq = (desc.dn_code != CODE_SF4 && desc.dn_code != CODE_MX8 && desc.dn_code != CODE_GGUF_RAW);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = r0 + rg + 16 * r;
            const int j = row >> 1;
            const bool ok = ((rg & 1) == 0) && (row + 1 < rows);
            const float inv_sq = (ok && need_sq) ? (1.0f / static_cast<float>(sq[j])) : 1.0f;
#pragma unroll
            for (int q = 0; q < TQ; ++q) {
                const float up = __shfl_xor(acc[q][r], 1, 64);
                if (ok && q < ntok) {
                    const float v = situ_f32(acc[q][r], up, beta, lb) * inv_sq;
                    out_act[static_cast<size_t>(beg + t0 + tbase + q) * inter + j] = static_cast<half_t>(v);
                }
            }
        }
    } else if (MODE == 0) {
        const half_t* sq = reinterpret_cast<const half_t*>(desc.body);  // per-slot pre-scale
        const int jbase = (r0 + 8 * rg) >> 1;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int row_g = r0 + 8 * rg + 2 * p;
            const int row_u = row_g + 1;
            if (row_g >= rows || row_u >= rows) break;
            const int j = jbase + p;
            const bool need_sq = (desc.dn_code != CODE_SF4 && desc.dn_code != CODE_MX8 && desc.dn_code != CODE_GGUF_RAW);
            const float inv_sq = need_sq ? (1.0f / static_cast<float>(sq[j])) : 1.0f;
#pragma unroll
            for (int q = 0; q < TQ; ++q) {
                if (q < ntok) {
                    const float v = situ_f32(acc[q][2 * p], acc[q][2 * p + 1], beta, lb) * inv_sq;
                    out_act[static_cast<size_t>(beg + t0 + tbase + q) * inter + j] = static_cast<half_t>(v);
                }
            }
        }
    } else {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = r0 + (SR ? (rg + 16 * r) : (8 * rg + r));
            if (row >= rows) continue;
            // acc is [token][row]: index acc[q][r]. A pointer &acc[0][r] stepped by q read acc[0][r+q] (one-row shift per
            // token; planner fix 2026-11-23, found from the [ink906-1stbad] dump: slot 1 = slot 0 shifted by one row).
#pragma unroll
            for (int q = 0; q < TQ; ++q) {
                if (q < ntok)
                    out_y[static_cast<size_t>(beg + t0 + tbase + q) * D + row] = acc[q][r];
            }
        }
    }
}

// ---------------- shadow-check compare (STRATA_INK906_CHECK=1) ----------------
// One block: max|new-ref| / max|ref| and rms(new-ref) / rms(ref) over n outputs, one [ink906-check] line.
// (2026-11-23: the debug probes are removed; one of them printed per element and wrote 9.5 GB of log.)
template <typename T>
__global__ void __launch_bounds__(256) k906_cmp(const T* __restrict__ nw, const T* __restrict__ rf,
                                                size_t n, int which, int card, int b, int rowstride) {
    (void)rowstride;
    float mx = 0.0f, mr = 0.0f;
    double sd = 0.0, sr = 0.0;
    for (size_t i = threadIdx.x; i < n; i += 256) {
        const float a = static_cast<float>(nw[i]);
        const float r = static_cast<float>(rf[i]);
        const float dd = a - r;
        mx = fmaxf(mx, fabsf(dd));
        mr = fmaxf(mr, fabsf(r));
        sd += static_cast<double>(dd) * dd;  // a NaN in nw makes rms_rel NaN, which fails the gate
        sr += static_cast<double>(r) * r;
    }
    __shared__ float s1[256], s2[256];
    __shared__ double s3[256], s4[256];
    s1[threadIdx.x] = mx; s2[threadIdx.x] = mr; s3[threadIdx.x] = sd; s4[threadIdx.x] = sr;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (static_cast<int>(threadIdx.x) < s) {
            s1[threadIdx.x] = fmaxf(s1[threadIdx.x], s1[threadIdx.x + s]);
            s2[threadIdx.x] = fmaxf(s2[threadIdx.x], s2[threadIdx.x + s]);
            s3[threadIdx.x] += s3[threadIdx.x + s];
            s4[threadIdx.x] += s4[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const float max_rel = s1[0] / fmaxf(s2[0], 1e-30f);
        const float rms_rel = sqrtf(static_cast<float>(s3[0] / fmax(s4[0], 1e-30)));
        printf("[ink906-check] %s card=%d B=%d max_rel=%.3e rms_rel=%.3e\n",
               which == 0 ? "k906_moe_grouped_w13_situ" : which == 1 ? "k906_moe_grouped_w2" : which == 2 ? "k906_dec_w13" : which == 3 ? "k906_dec_w2" : "k906_flashdec(B=ctx)",
               card, b, max_rel, rms_rel);
    }
}

struct CheckState {
    int calls = 0;
    void* buf = nullptr;
    size_t bytes = 0;
    CheckState() = default;
    CheckState(const CheckState&) = delete;
    CheckState& operator=(const CheckState&) = delete;
    void ensure(size_t b) {
        if (b <= bytes) return;
        if (buf) hipFree(buf);
        buf = nullptr;
        hipMalloc(&buf, b);
        bytes = b;
    }
};

// ---------------- launch wrappers ----------------

// ---------------- launch wrappers (one per stock kernel, 1:1 replacements) ----------------

inline bool fast_path_ok(int D, int inter) {
    int dev = 0;
    hipGetDevice(&dev);
    // inter=1152 and D=2304 in this model: the S_K pair geometry needs whole 256-weight sub-blocks both ways.
    return formats_ok() && enabled_for_device(dev) && (D % kTN == 0) && (inter % kKS == 0) &&
           ((2 * inter) % 256 == 0) && (D % 256 == 0);
}

inline void grouped_w13(const GpuExpertDesc* exps, const int32_t* exp_off, const int32_t* bucket_tok,
                        const half_t* x, half_t* act, int D, int inter, float beta, float lb,
                        int n_exp, int B, int top_k, hipStream_t st) {
    static int dbg13 = 0;
    if (dbg13++ < 2) {
        int dv = -1; hipGetDevice(&dv);
        std::fprintf(stderr, "[ink906-dbg] w13 B=%d n_exp=%d D=%d inter=%d dev=%d fmt=%d en=%d fast=%d\n",
                     B, n_exp, D, inter, dv, static_cast<int>(formats_ok()),
                     static_cast<int>(enabled_for_device(dv)), static_cast<int>(fast_path_ok(D, inter)));
    }
    if (!fast_path_ok(D, inter)) {
        k_moe_grouped_w13_situ<<<dim3((inter + 3) / 4, n_exp), 256, 0, st>>>(
            exps, exp_off, bucket_tok, x, act, D, inter, beta, lb);
        return;
    }
    static CheckState cs[2];
    const dim3 g((2 * inter) / kTN, n_exp, (B + kTM - 1) / kTM);
    int dev = 0;
    hipGetDevice(&dev);
    CheckState& ck = cs[dev & 1];
    if (check_on() && ck.calls < 3) {
        const size_t n = static_cast<size_t>(B) * top_k * inter;
        ck.ensure(n * sizeof(half_t));
        hipMemsetAsync(act, 0, n * sizeof(half_t), st);
        hipMemsetAsync(ck.buf, 0, n * sizeof(half_t), st);
        k_moe_grouped_w13_situ<<<dim3((inter + 3) / 4, n_exp), 256, 0, st>>>(
            exps, exp_off, bucket_tok, x, reinterpret_cast<half_t*>(ck.buf), D, inter, beta, lb);
        set_grouped_probe(); (grouped256() ? k906_moe_grouped<0, 256> : (grouped_sr() ? k906_moe_grouped<0, 128, true> : k906_moe_grouped<0, 128>))<<<g, grouped256() ? 256 : 128, 0, st>>>(exps, exp_off, bucket_tok, x, act, nullptr, D, inter, beta, lb);
        k906_cmp<half_t><<<1, 256, 0, st>>>(act, reinterpret_cast<const half_t*>(ck.buf), n,
                                            0, dev, B, inter);
        ++ck.calls;
        return;
    }
    set_grouped_probe(); (grouped256() ? k906_moe_grouped<0, 256> : (grouped_sr() ? k906_moe_grouped<0, 128, true> : k906_moe_grouped<0, 128>))<<<g, grouped256() ? 256 : 128, 0, st>>>(exps, exp_off, bucket_tok, x, act, nullptr, D, inter, beta, lb);
}

inline void grouped_w2(const GpuExpertDesc* exps, const int32_t* exp_off, const half_t* act, float* y,
                       int D, int inter, int n_exp, int B, int top_k, hipStream_t st) {
    static int dbg2 = 0;
    if (dbg2++ < 2) {
        int dv = -1; hipGetDevice(&dv);
        std::fprintf(stderr, "[ink906-dbg] w2  B=%d n_exp=%d D=%d inter=%d dev=%d fast=%d\n",
                     B, n_exp, D, inter, dv, static_cast<int>(fast_path_ok(D, inter)));
    }
    if (!fast_path_ok(D, inter)) {
        k_moe_grouped_w2<<<dim3((D + 7) / 8, n_exp), 256, 0, st>>>(exps, exp_off, act, y, D, inter);
        return;
    }
    static CheckState cs[2];
    const dim3 g(D / kTN, n_exp, (B + kTM - 1) / kTM);
    int dev = 0;
    hipGetDevice(&dev);
    CheckState& ck = cs[dev & 1];
    if (check_on() && ck.calls < 3) {
        const size_t n = static_cast<size_t>(B) * top_k * D;
        ck.ensure(n * sizeof(float));
        hipMemsetAsync(y, 0, n * sizeof(float), st);
        hipMemsetAsync(ck.buf, 0, n * sizeof(float), st);
        k_moe_grouped_w2<<<dim3((D + 7) / 8, n_exp), 256, 0, st>>>(
            exps, exp_off, act, reinterpret_cast<float*>(ck.buf), D, inter);
        (grouped256() ? k906_moe_grouped<1, 256> : (grouped_sr() ? k906_moe_grouped<1, 128, true> : k906_moe_grouped<1, 128>))<<<g, grouped256() ? 256 : 128, 0, st>>>(exps, exp_off, nullptr, act, nullptr, y, D, inter, 0.0f, 0.0f);
        k906_cmp<float><<<1, 256, 0, st>>>(y, reinterpret_cast<const float*>(ck.buf), n,
                                           1, dev, B, D);
        ++ck.calls;
        return;
    }
    (grouped256() ? k906_moe_grouped<1, 256> : (grouped_sr() ? k906_moe_grouped<1, 128, true> : k906_moe_grouped<1, 128>))<<<g, grouped256() ? 256 : 128, 0, st>>>(exps, exp_off, nullptr, act, nullptr, y, D, inter, 0.0f, 0.0f);
}

}  // namespace ink906
}  // namespace strata::inkling2::hip
