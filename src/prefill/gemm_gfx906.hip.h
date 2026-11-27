// gemm_gfx906.hip.h - hand-written gfx906 FP16 prompt GEMM (Strata-GFX906, 2026-11-25).
// Ported from the Inkling engine's k906_gemm_bf16w, which gave +40% prefill by using v_dot2_f32_f16
// instead of generic bf16/fp32 paths. Here both operands are FP16; output is FP16 with an ldy stride
// (Gemm::f16_inplace), followed by the existing widen_rows_f16 pass. Opt-in: STRATA_GFX906_GEMM=1.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::prefill::gfx906gemm {

typedef _Float16 gh2 __attribute__((ext_vector_type(2)));
constexpr int BM = 64, BN = 128, BK = 32, LDK = BK + 4, LDW = LDK / 2;  // 18 words per LDS row: no bank conflicts

__global__ void __launch_bounds__(256, 2) k906_f16_gemm(
    const uint16_t* __restrict__ W, const uint16_t* __restrict__ X, uint16_t* __restrict__ Y,
    int M, int N, int K, int ldy) {
    __shared__ alignas(16) uint32_t sX[2][BM * LDW];
    __shared__ alignas(16) uint32_t sW[2][BN * LDW];
    const int tid = threadIdx.x;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int tr = tid >> 4, tc = tid & 15;
    const int xr = tid >> 2, xc = (tid & 3) * 8;      // X tile: 64 rows x 32 halfs, 8 per thread (16 B)
    const int wr = tid >> 1, wc = (tid & 1) * 16;     // W tile: 128 rows x 32 halfs, 16 per thread (32 B)
    // One thread loads 8 FP16 activations (16 B) and 16 FP16 weights (32 B), then stages them in padded LDS.
    auto load_store = [&](int k0, int buf) {
        uint4 lx, wa, wb;
        if (m0 + xr < M) lx = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(m0 + xr) * K + k0 + xc);
        else lx = make_uint4(0u, 0u, 0u, 0u);
        if (n0 + wr < N) {
            wa = *reinterpret_cast<const uint4*>(W + static_cast<size_t>(n0 + wr) * K + k0 + wc);
            wb = *reinterpret_cast<const uint4*>(W + static_cast<size_t>(n0 + wr) * K + k0 + wc + 8);
        } else { wa = make_uint4(0u,0u,0u,0u); wb = wa; }
        uint32_t* dx = &sX[buf][xr * LDW + (xc >> 1)];
        dx[0] = lx.x; dx[1] = lx.y; dx[2] = lx.z; dx[3] = lx.w;
        uint32_t* dw = &sW[buf][wr * LDW + (wc >> 1)];
        dw[0]=wa.x; dw[1]=wa.y; dw[2]=wa.z; dw[3]=wa.w;
        dw[4]=wb.x; dw[5]=wb.y; dw[6]=wb.z; dw[7]=wb.w;
    };
    float acc[4][8];
#pragma unroll
    for (int i=0;i<4;++i)
#pragma unroll
        for (int j=0;j<8;++j) acc[i][j]=0.0f;
    const int nk = K / BK;
    load_store(0, 0);
    __syncthreads();
    for (int kt=0; kt<nk; ++kt) {
        const int cur = kt & 1;
        const uint32_t* bx = sX[cur];
        const uint32_t* bw = sW[cur];
#pragma unroll 1
        for (int kw=0; kw<BK/2; kw+=2) {
            uint2 a[4], b[8];
#pragma unroll
            for (int i=0;i<4;++i) a[i] = *reinterpret_cast<const uint2*>(&bx[(tr*4+i)*LDW + kw]);
#pragma unroll
            for (int j=0;j<8;++j) b[j] = *reinterpret_cast<const uint2*>(&bw[(tc+16*j)*LDW + kw]);
#pragma unroll
            for (int i=0;i<4;++i)
#pragma unroll
                for (int j=0;j<8;++j) {
                    acc[i][j] = __builtin_amdgcn_fdot2(__builtin_bit_cast(gh2, a[i].x), __builtin_bit_cast(gh2, b[j].x), acc[i][j], false);
                    acc[i][j] = __builtin_amdgcn_fdot2(__builtin_bit_cast(gh2, a[i].y), __builtin_bit_cast(gh2, b[j].y), acc[i][j], false);
                }
        }
        if (kt+1<nk) load_store((kt+1)*BK, cur^1);
        __syncthreads();
    }
#pragma unroll
    for (int i=0;i<4;++i) {
        const int m = m0 + tr*4 + i;
        if (m >= M) continue;
#pragma unroll
        for (int j=0;j<8;++j) {
            const int n = n0 + tc + 16*j;
            if (n < N) {
                _Float16 h = static_cast<_Float16>(acc[i][j]);
                uint16_t bits; std::memcpy(&bits, &h, 2);
                Y[static_cast<size_t>(m)*ldy + n] = bits;
            }
        }
    }
}

inline bool on() {
    static const bool v = [] { const char* e = std::getenv("STRATA_GFX906_GEMM"); return e && e[0] == '1'; }();
    if (!v) return false;
    static int is906 = -1;
    if (is906 < 0) {
        hipDeviceProp_t p{};
        int d = 0;
        is906 = (hipGetDevice(&d) == hipSuccess && hipGetDeviceProperties(&p, d) == hipSuccess &&
                 std::strstr(p.gcnArchName, "gfx906") != nullptr) ? 1 : 0;
    }
    return is906 == 1;
}

inline bool usable(const uint16_t* W, const uint16_t* X, int64_t T, int64_t N, int64_t K, int64_t ldy) {
    return on() && T > 8 && N >= 16 && K >= BK && (K % BK) == 0 && ldy >= N &&
           (reinterpret_cast<uintptr_t>(W) & 15u) == 0 && (reinterpret_cast<uintptr_t>(X) & 15u) == 0;
}

inline void launch(const uint16_t* W, const uint16_t* X, uint16_t* Y, int T, int N, int K, int ldy, hipStream_t st) {
    const dim3 grid((N + BN - 1)/BN, (T + BM - 1)/BM);
    k906_f16_gemm<<<grid, 256, 0, st>>>(W, X, Y, T, N, K, ldy);
}

}  // namespace strata::prefill::gfx906gemm
