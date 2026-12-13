// hy4_slimspec.hip.h - opt-in "SlimSpec" drafter head for Hy4-Flash DFly2.
//
// Two opt-in ways to cut T_draft (the DFly2 chain's lm_head scoring time), both
// selected at load time and both completely inert when the environment variable
// is unset (the default path still launches k_dfly_cand_score, so the default
// binary's numbers and text are byte-identical to the release):
//
//   HY4_SLIMSPEC=1|sdot4   Score the top-N lm_head candidates with hardware
//                          INT8 dot4 (v_dot4_i32_i8 on RDNA, __dp4a on NVIDIA)
//                          against the packed S8_K rows already in the model.
//                          Per-8-activation int8 quantization keeps the error
//                          small; no extra weights and no sidecar file needed.
//   HY4_SLIMSPEC=2|lowrank Factor the lm_head offline into U [V][r] and
//                          D [r][3072] int8 (per-row scale), load the sidecar
//                          named by HY4_SLIMSPEC_FILE, and score candidates as
//                          (U[cand] . (D . h)) with the same dot4 primitive.
//                          Build the sidecar with tools/hy4/slimspec_prep.py.
//
// Everything is inline/header-only, matching hy4_dfly2.hip.h. Include this
// header AFTER k_dfly_cand_score is defined (the fallback wrapper calls it).
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace hy4 {

enum SlimSpecMode { SLIM_OFF = 0, SLIM_SDOT4 = 1, SLIM_LOWRANK = 2 };

namespace slim_detail {
inline bool ieq(const char* a, const char* b) {
    while (*a && *b) {
        char ca = *a, cb = *b;
        if (ca >= 'A' && ca <= 'Z') ca = (char)(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = (char)(cb - 'A' + 'a');
        if (ca != cb) return false;
        ++a; ++b;
    }
    return *a == 0 && *b == 0;
}
}  // namespace slim_detail

inline int slimspec_mode() {
    static const int mode = []() -> int {
        const char* e = getenv("HY4_SLIMSPEC");
        if (!e || !*e) return SLIM_OFF;
        if (slim_detail::ieq(e, "0") || slim_detail::ieq(e, "off")) return SLIM_OFF;
        if (slim_detail::ieq(e, "1") || slim_detail::ieq(e, "sdot4")) return SLIM_SDOT4;
        if (slim_detail::ieq(e, "2") || slim_detail::ieq(e, "lowrank")) return SLIM_LOWRANK;
        fprintf(stderr, "[slimspec] unknown HY4_SLIMSPEC=%s; default path kept\n", e);
        return SLIM_OFF;
    }();
    return mode;
}

// 4 packed signed int8 products + int32 accumulate, on both backends.
__device__ __forceinline__ int32_t slim_dot4(uint32_t a, uint32_t b, int32_t c) {
#if defined(HY4_CUDA) && HY4_CUDA
    return hy4_dp4a((int)a, (int)b, c);
#else
    return sdot4_i32((int)a, (int)b, c);
#endif
}

// Round-to-nearest, ties away from zero, clamped to [-127,127] (int8 q8 grid).
__device__ __forceinline__ int32_t slim_q8(float x, float inv_scale) {
    float y = x * inv_scale;
    int32_t q = y >= 0.f ? (int32_t)(y + 0.5f) : -(int32_t)(-y + 0.5f);
    return q > 127 ? 127 : (q < -127 ? -127 : q);
}

// State owned by DFly2. Default construction is inert: mode == SLIM_OFF, all
// device pointers null, no allocation and no launch.
struct SlimSpec {
    int mode = SLIM_OFF;
    int rank = 0;
    int dim = 3072;
    int V = 0;
    const uint8_t* dD = nullptr;   // [rank][dim] signed int8 bytes
    const float* dDs = nullptr;    // [rank] per-row scale
    const uint8_t* dU = nullptr;   // [V][rank] signed int8 bytes
    const float* dUs = nullptr;    // [V] per-row scale
    float* dz = nullptr;           // [rank] low-rank bottleneck scratch

    ~SlimSpec() { clear(); }
    void clear() {
        if (dD) (void)hipFree((void*)dD);
        if (dDs) (void)hipFree((void*)dDs);
        if (dU) (void)hipFree((void*)dU);
        if (dUs) (void)hipFree((void*)dUs);
        if (dz) (void)hipFree(dz);
        dD = nullptr; dDs = nullptr; dU = nullptr; dUs = nullptr; dz = nullptr;
    }

    // Called once from DFly2::init(). Never fails the drafter: a missing or
    // malformed sidecar degrades to the sdot4 path with one log line.
    void init(int vocab) {
        mode = slimspec_mode();
        V = vocab;
        if (mode == SLIM_OFF || mode == SLIM_SDOT4) return;
        const char* path = getenv("HY4_SLIMSPEC_FILE");
        if (!path || !*path) {
            fprintf(stderr, "[slimspec] lowrank needs HY4_SLIMSPEC_FILE; using the sdot4 path\n");
            mode = SLIM_SDOT4;
            return;
        }
        FILE* f = fopen(path, "rb");
        if (!f) { fprintf(stderr, "[slimspec] cannot open %s; using the sdot4 path\n", path); mode = SLIM_SDOT4; return; }
        bool ok = false;
        do {
            char magic[9] = {};
            int32_t header[4] = {};
            if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "SLIMSPC1", 8)) break;
            if (fread(header, 4, 4, f) != 4) break;
            rank = header[0]; dim = header[1];
            if (rank < 4 || rank > 1024 || (rank & 3) || dim != 3072 || header[2] != vocab) break;
            const size_t nr = (size_t)rank, nd = (size_t)dim, nv = (size_t)vocab;
            const size_t szDs = nr * sizeof(float), szD = nr * nd;
            const size_t szUs = nv * sizeof(float), szU = nv * nr;
            std::vector<float> hDs(nr), hUs(nv);
            std::vector<uint8_t> hD(szD), hU(szU);
            if (fread(hDs.data(), 1, szDs, f) != szDs) break;
            if (fread(hD.data(), 1, szD, f) != szD) break;
            if (fread(hUs.data(), 1, szUs, f) != szUs) break;
            if (fread(hU.data(), 1, szU, f) != szU) break;
            uint8_t* pD = nullptr; float* pDs = nullptr;
            uint8_t* pU = nullptr; float* pUs = nullptr; float* pz = nullptr;
            if (hipMalloc((void**)&pD, szD) != hipSuccess || hipMalloc((void**)&pDs, szDs) != hipSuccess ||
                hipMalloc((void**)&pU, szU) != hipSuccess || hipMalloc((void**)&pUs, szUs) != hipSuccess ||
                hipMalloc((void**)&pz, nr * sizeof(float)) != hipSuccess) {
                if (pD) hipFree(pD);
                if (pDs) hipFree(pDs);
                if (pU) hipFree(pU);
                if (pUs) hipFree(pUs);
                if (pz) hipFree(pz);
                break;
            }
            hipMemcpy(pD, hD.data(), szD, hipMemcpyHostToDevice);
            hipMemcpy(pDs, hDs.data(), szDs, hipMemcpyHostToDevice);
            hipMemcpy(pU, hU.data(), szU, hipMemcpyHostToDevice);
            hipMemcpy(pUs, hUs.data(), szUs, hipMemcpyHostToDevice);
            dD = pD; dDs = pDs; dU = pU; dUs = pUs; dz = pz;
            ok = true;
        } while (0);
        fclose(f);
        if (!ok) {
            clear();
            fprintf(stderr, "[slimspec] bad or unsupported sidecar %s (need rank 4..1024 in steps of 4, dim 3072, V=%d); using the sdot4 path\n", path, vocab);
            mode = SLIM_SDOT4;
        } else {
            fprintf(stderr, "[slimspec] lowrank sidecar %s: rank %d, V %d, %.1f MiB of factors\n", path, rank, V,
                    (double)((size_t)rank * dim + (size_t)V * rank) / 1048576.0);
        }
    }
};

// ---- INT8 sdot4 replacement for k_dfly_cand_score --------------------------------
// The S8_K row layout is the one used by k_dfly_cand_score: 12 super-blocks of
// 262 B; per block 2 B half scale, 4 B per-64-weight scales, 256 B of signed
// int8 weights; lane l owns bytes 6+8l .. 13+8l (8 weights, scale byte 2+l/8).
// Raw weight bytes ARE the signed int8 values (the baseline's ^0x80 then -128
// recovers the same integer), so dot4 consumes them with no conversion.
__global__ void __launch_bounds__(256) k_slimspec_sdot4_score(
    const uint8_t* __restrict__ W, const int32_t* __restrict__ cand,
    const __half* __restrict__ h, float* __restrict__ score, int N) {
    __shared__ __align__(16) uint4 sh[384];
    __shared__ uint32_t shq[768];  // 2 packed int8 words per slot (8 activations)
    __shared__ float shs[384];     // per-slot activation scale
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const uint4* h4 = reinterpret_cast<const uint4*>(h);
    for (int i = tid; i < 384; i += 256) sh[i] = h4[i];
    __syncthreads();
    for (int i = tid; i < 384; i += 256) {
        const uint32_t* hw = reinterpret_cast<const uint32_t*>(&sh[i]);
        float f[8];
#pragma unroll
        for (int t = 0; t < 4; ++t) h2_unpack(hw[t], f[2 * t], f[2 * t + 1]);
        float amax = 0.f;
#pragma unroll
        for (int t = 0; t < 8; ++t) amax = fmaxf(amax, fabsf(f[t]));
        const float inv = amax > 0.f ? 127.f / amax : 0.f;
        int32_t q[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) q[t] = slim_q8(f[t], inv);
        uint32_t w0 = 0, w1 = 0;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            w0 |= (uint32_t)(uint8_t)q[t] << (8 * t);
            w1 |= (uint32_t)(uint8_t)q[t + 4] << (8 * t);
        }
        shq[2 * i] = w0; shq[2 * i + 1] = w1;
        shs[i] = amax > 0.f ? amax / 127.f : 1.f / 127.f;
    }
    __syncthreads();
    const int k = blockIdx.x * 8 + wave;
    if (k >= N) return;
    const uint8_t* row = W + (size_t)cand[k] * 12 * 262;
    float acc = 0.f;
#pragma unroll 4
    for (int sb = 0; sb < 12; ++sb) {
        const uint8_t* blk = row + sb * 262;
        uint16_t dbits;
        memcpy(&dbits, blk, 2);
        const float eff = __half2float(__ushort_as_half(dbits)) * ((float)blk[2 + (lane >> 3)] * (1.0f / 255.f));
        uint32_t d0, d1;
        memcpy(&d0, blk + 6 + 8 * lane, 4);
        memcpy(&d1, blk + 6 + 8 * lane + 4, 4);
        const int qi = 2 * (sb * 32 + lane);
        const int32_t dots = slim_dot4(d0, shq[qi], 0) + slim_dot4(d1, shq[qi + 1], 0);
        acc += eff * shs[sb * 32 + lane] * (float)dots;
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor(acc, o);
    if (lane == 0) score[k] = acc;
}

// ---- low-rank factorization path ------------------------------------------------
// z = (D8 * scale_D) . h ; score[cand] = (U8[cand] * scale_U) . z
// Both products use the same dot4 primitive; z is quantized once per block.
__global__ void __launch_bounds__(256) k_slimspec_lr_project(
    const uint8_t* __restrict__ D, const float* __restrict__ Ds,
    const __half* __restrict__ h, float* __restrict__ z, int dim) {
    __shared__ float sred[8], samax;
    const int j = blockIdx.x, tid = threadIdx.x;
    float lm = 0.f;
    for (int i = tid; i < dim; i += 256) { const float v = __half2float(h[i]); lm = fmaxf(lm, fabsf(v)); }
    for (int o = 16; o > 0; o >>= 1) lm = fmaxf(lm, __shfl_xor(lm, o));
    if ((tid & 31) == 0) sred[tid >> 5] = lm;
    __syncthreads();
    if (tid == 0) { float m = 0.f; for (int q = 0; q < 8; ++q) m = fmaxf(m, sred[q]); samax = m; }
    __syncthreads();
    const float inv = samax > 0.f ? 127.f / samax : 0.f;
    const float xs = samax > 0.f ? samax / 127.f : 1.f / 127.f;
    const uint8_t* row = D + (size_t)j * dim;
    int32_t acc = 0;
    for (int b = tid * 4; b < dim; b += 1024) {
        uint32_t qw = 0;
#pragma unroll
        for (int t = 0; t < 4; ++t) qw |= (uint32_t)(uint8_t)slim_q8(__half2float(h[b + t]), inv) << (8 * t);
        uint32_t dw;
        memcpy(&dw, row + b, 4);
        acc = slim_dot4(dw, qw, acc);
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor(acc, o);
    if (tid == 0) z[j] = (float)acc * xs * Ds[j];
}

__global__ void __launch_bounds__(256) k_slimspec_lr_score(
    const uint8_t* __restrict__ U, const float* __restrict__ Us, const float* __restrict__ z,
    const int32_t* __restrict__ cand, float* __restrict__ score, int N, int rank) {
    __shared__ float sz[8], zscale;
    __shared__ uint32_t qz[256];  // rank <= 1024 bytes of quantized bottleneck
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    float lm = 0.f;
    for (int r = tid; r < rank; r += 256) lm = fmaxf(lm, fabsf(z[r]));
    for (int o = 16; o > 0; o >>= 1) lm = fmaxf(lm, __shfl_xor(lm, o));
    if ((tid & 31) == 0) sz[tid >> 5] = lm;
    __syncthreads();
    if (tid == 0) { float m = 0.f; for (int q = 0; q < 8; ++q) m = fmaxf(m, sz[q]); zscale = m > 0.f ? m / 127.f : 1.f / 127.f; }
    __syncthreads();
    uint8_t* qb = reinterpret_cast<uint8_t*>(qz);
    const float zinv = zscale > 0.f ? 1.f / zscale : 0.f;
    for (int r = tid; r < rank; r += 256) qb[r] = (uint8_t)slim_q8(z[r], zinv);
    __syncthreads();
    const int k = blockIdx.x * 8 + wave;
    if (k >= N) return;
    const uint8_t* urow = U + (size_t)cand[k] * rank;
    float acc = 0.f;
    for (int b = lane * 4; b < rank; b += 128) {
        uint32_t uw, qw;
        memcpy(&uw, urow + b, 4);
        qw = (uint32_t)qb[b] | ((uint32_t)qb[b + 1] << 8) | ((uint32_t)qb[b + 2] << 16) | ((uint32_t)qb[b + 3] << 24);
        acc += (float)slim_dot4(uw, qw, 0);
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor(acc, o);
    if (lane == 0) score[k] = acc * zscale * Us[cand[k]];
}

// Drop-in replacement for the four k_dfly_cand_score launch sites in DFly2.
// Off => the exact original kernel, arguments, grid and block (byte-identical).
inline void slimspec_cand_score(hipStream_t st, const uint8_t* W, const int32_t* cand,
                                const __half* h, float* score, int N, const SlimSpec& slim) {
    if (slim.mode == SLIM_LOWRANK && slim.dD) {
        hipLaunchKernelGGL(k_slimspec_lr_project, dim3(slim.rank), dim3(256), 0, st, slim.dD, slim.dDs, h, slim.dz, slim.dim);
        hipLaunchKernelGGL(k_slimspec_lr_score, dim3((N + 7) / 8), dim3(256), 0, st, slim.dU, slim.dUs, slim.dz, cand, score, N, slim.rank);
    } else if (slim.mode != SLIM_OFF && slim.mode != SLIM_LOWRANK) {
        hipLaunchKernelGGL(k_slimspec_sdot4_score, dim3((N + 7) / 8), dim3(256), 0, st, W, cand, h, score, N);
    } else {
        hipLaunchKernelGGL(k_dfly_cand_score, dim3((N + 7) / 8), dim3(256), 0, st, W, cand, h, score, N);
    }
}

}  // namespace hy4
