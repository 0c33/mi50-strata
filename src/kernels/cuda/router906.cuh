// router906.cuh - 2026-11-11 (Strata on 2x MI50, gfx906): the MoE router GEMV of a decode window, logits[t][256] =
// W[256][2048] (bf16) . x[t][2048] (fp32), for 1..8 tokens.  Included by native_bf16.cu inside its anonymous namespace.
// Opt-in: STRATA_ROUTER906=1.
//
// Why: the stock bf16 GEMV launches one 256-thread block per output row (512 blocks of 5 KB each, a block reduction per
// row); router_chain_bench on an MI50 measured ~53 us per layer at T 1 and 2 (2.6 MB of weights: ~50 GB/s), ~23 us at T 4.
// Here a wave takes one row (128 blocks of 4 waves): a lane loads its 5 chunks of 8 bf16 (all in flight), dots them with
// the tokens' x (read through L1, the block's 4 waves share it) and the wave sums with xor 32 / 16 exchanges + DPP.
// Same values per product, another summation order: logits within rounding of the stock kernel's.
#pragma once

namespace router906 {

constexpr int NI = 2048, NO = 256, CH = NI / 8 / 64;   // 4 chunks of 8 per lane

template <int CTRL>
__device__ __forceinline__ float dpp(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), CTRL, 0xF, 0xF, false));
}
__device__ __forceinline__ float wave_sum(float v) {
    v += __shfl_xor(v, 32);
    v += __shfl_xor(v, 16);
    v += dpp<0x128>(v);   // row_ror:8
    v += dpp<0x141>(v);   // row_half_mirror
    v += dpp<0xB1>(v);    // quad_perm [1,0,3,2]
    v += dpp<0x4E>(v);    // quad_perm [2,3,0,1]
    return v;
}

template <int T>
__global__ void __launch_bounds__(256) gemv_kernel(const float* __restrict__ x, int ldx, const uint16_t* __restrict__ w,
                                                   float* __restrict__ y, int ldy) {
    const int lane = threadIdx.x & 63;
    const int row = blockIdx.x * 4 + (threadIdx.x >> 6);
    const uint16_t* wr = w + (size_t) row * NI;
    uint4 wv[CH];
#pragma unroll
    for (int k = 0; k < CH; ++k) wv[k] = __ldg(reinterpret_cast<const uint4*>(wr + (lane + 64 * k) * 8));
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
#pragma unroll
    for (int k = 0; k < CH; ++k) {
        const uint4 q = wv[k];
        const float f[8] = {__uint_as_float(q.x << 16), __uint_as_float(q.x & 0xffff0000u),
                            __uint_as_float(q.y << 16), __uint_as_float(q.y & 0xffff0000u),
                            __uint_as_float(q.z << 16), __uint_as_float(q.z & 0xffff0000u),
                            __uint_as_float(q.w << 16), __uint_as_float(q.w & 0xffff0000u)};
        const int c = (lane + 64 * k) * 8;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 a = __ldg(reinterpret_cast<const float4*>(x + (size_t) t * ldx + c));
            const float4 b = __ldg(reinterpret_cast<const float4*>(x + (size_t) t * ldx + c + 4));
            float d = 0.0f;
            d = fmaf(f[0], a.x, d); d = fmaf(f[1], a.y, d); d = fmaf(f[2], a.z, d); d = fmaf(f[3], a.w, d);
            d = fmaf(f[4], b.x, d); d = fmaf(f[5], b.y, d); d = fmaf(f[6], b.z, d); d = fmaf(f[7], b.w, d);
            acc[t] += d;
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float s = wave_sum(acc[t]);
        if (lane == 0) y[(size_t) t * ldy + row] = s;
    }
}

}  // namespace router906
inline int& router906_override() { static int v = -1; return v; }   // bf16_router906_set (benches)
namespace router906 {
inline bool on() {
    if (router906_override() >= 0) return router906_override() != 0;
    static const bool v = [] { const char* e = std::getenv("STRATA_ROUTER906"); return e != nullptr && std::atoi(e) != 0; }();
    return v;
}

// true when it ran (the router's shape, 1..8 tokens, aligned rows)
inline bool launch(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy, int64_t n_in, int64_t n_out,
                   int n_tok, cudaStream_t st) {
    // 1..3 tokens: router906_bench on an MI50 (48 cold layers, graph): T 1 6.9 vs 53.9 us, T 2 11.1 vs 54.0, T 3 18.5 vs
    // 53.9; from T 4 the stock kernel is as fast (26.7 vs 28.0) or faster (T 8 66.5 vs 77.3), so it keeps those
    if (!on() || n_in != NI || n_out != NO || n_tok < 1 || n_tok > 3 || (ldx & 3) != 0 ||
        (reinterpret_cast<uintptr_t>(x) & 15u) != 0 || (reinterpret_cast<uintptr_t>(w) & 15u) != 0)
        return false;
    const dim3 g(NO / 4);
    switch (n_tok) {
        case 1: gemv_kernel<1><<<g, 256, 0, st>>>(x, (int) ldx, w, y, (int) ldy); break;
        case 2: gemv_kernel<2><<<g, 256, 0, st>>>(x, (int) ldx, w, y, (int) ldy); break;
        case 3: gemv_kernel<3><<<g, 256, 0, st>>>(x, (int) ldx, w, y, (int) ldy); break;
        case 4: gemv_kernel<4><<<g, 256, 0, st>>>(x, (int) ldx, w, y, (int) ldy); break;
        case 5: gemv_kernel<5><<<g, 256, 0, st>>>(x, (int) ldx, w, y, (int) ldy); break;
        case 6: gemv_kernel<6><<<g, 256, 0, st>>>(x, (int) ldx, w, y, (int) ldy); break;
        case 7: gemv_kernel<7><<<g, 256, 0, st>>>(x, (int) ldx, w, y, (int) ldy); break;
        default: gemv_kernel<8><<<g, 256, 0, st>>>(x, (int) ldx, w, y, (int) ldy); break;
    }
    return true;
}

}  // namespace router906
