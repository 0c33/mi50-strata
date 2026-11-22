// src/kernels/router906_bench.cpp - 2026-11-11: the router GEMV (bf16 [512][2560], T tokens), stock against router906
// (bf16_router906_set): logits compared (max |diff| / max |stock|) and the top-10 sets, then us per layer over 48 cold layers
// in a captured graph.     router906_bench [reps 20]
#include "strata/kernels/bf16_gemv.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
namespace K = strata::kernels;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at %d\n", cudaGetErrorString(e_), __LINE__); std::exit(2); } } while (0)
static uint16_t bf16(float x) { uint32_t u; std::memcpy(&u, &x, 4); return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16); }
int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int reps = argc > 1 ? std::atoi(argv[1]) : 20;
    const int NI = 2560, NO = 512, L = 48, TM = 8;
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> w((size_t) L * NO * NI);
    for (auto& v : w) v = bf16(0.02f * nd(rng));
    std::vector<float> x((size_t) TM * NI);
    for (auto& v : x) v = nd(rng);
    uint16_t* dw; float *dx, *dy;
    CK(cudaMalloc((void**) &dw, w.size() * 2)); CK(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc((void**) &dx, x.size() * 4)); CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc((void**) &dy, (size_t) TM * NO * 4));
    cudaStream_t s; CK(cudaStreamCreate(&s));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    int bad = 0;
    for (int T = 1; T <= 8; ++T) {
        std::vector<float> out[2];
        for (int f = 0; f < 2; ++f) {
            K::bf16_router906_set(f);
            CK(cudaMemset(dy, 0, (size_t) TM * NO * 4));
            K::bf16_gemv_fp32_mmvf_multi(dx, NI, dw, dy, NO, NI, NO, T, s);
            CK(cudaStreamSynchronize(s));
            out[f].resize((size_t) T * NO);
            CK(cudaMemcpy(out[f].data(), dy, out[f].size() * 4, cudaMemcpyDeviceToHost));
        }
        double mx = 0, md = 0; int top_diff = 0;
        for (size_t i = 0; i < out[0].size(); ++i) { mx = std::max(mx, (double) std::fabs(out[0][i])); md = std::max(md, (double) std::fabs(out[0][i] - out[1][i])); }
        for (int t = 0; t < T; ++t) {
            std::vector<int> a(NO), b(NO);
            for (int i = 0; i < NO; ++i) a[i] = b[i] = i;
            const float* p = out[0].data() + (size_t) t * NO; const float* q = out[1].data() + (size_t) t * NO;
            std::partial_sort(a.begin(), a.begin() + 10, a.end(), [&](int u, int v) { return p[u] > p[v]; });
            std::partial_sort(b.begin(), b.begin() + 10, b.end(), [&](int u, int v) { return q[u] > q[v]; });
            std::sort(a.begin(), a.begin() + 10); std::sort(b.begin(), b.begin() + 10);
            if (!std::equal(a.begin(), a.begin() + 10, b.begin())) ++top_diff;
        }
        const double rel = mx > 0 ? md / mx : md;
        const bool ok = rel < 1e-5;
        if (!ok) ++bad;
        double us[2];
        for (int f = 0; f < 2; ++f) {
            K::bf16_router906_set(f);
            cudaGraph_t g; cudaGraphExec_t ge;
            CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            for (int l = 0; l < L; ++l) K::bf16_gemv_fp32_mmvf_multi(dx, NI, dw + (size_t) l * NO * NI, dy, NO, NI, NO, T, s);
            CK(cudaStreamEndCapture(s, &g)); CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
            std::vector<float> v;
            for (int r = 0; r < reps; ++r) {
                CK(cudaEventRecord(e0, s)); CK(cudaGraphLaunch(ge, s)); CK(cudaEventRecord(e1, s)); CK(cudaEventSynchronize(e1));
                float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1)); v.push_back(1e3f * ms / L);
            }
            std::sort(v.begin(), v.end()); us[f] = v[v.size() / 2];
            CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g));
        }
        std::printf("T %d | stock %6.2f us  router906 %6.2f us per layer  x%.2f | logits max diff %.1e of max, top-10 sets differ in %d/%d tokens | %s\n",
                    T, us[0], us[1], us[0] / us[1], rel, top_diff, T, ok ? "OK" : "BAD");
    }
    K::bf16_router906_set(-1);
    std::printf("%s\n", bad ? "ROUTER906_BENCH_FAIL" : "ROUTER906_BENCH_OK");
    return bad;
}
