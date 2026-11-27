// src/kernels/gr906_bench.cpp - 2026-11-11: the hyper-connection read, stock (gfx906 fast path) against gr906.cuh's two
// launches (fused_gr_set_906): every output compared (max |diff| over max |stock|, relative RMS) and each one's time per
// read, hot (one weight set) and cold (the weights rotating over `cold` copies, as a layer's are in the engine), each
// read replayed from a captured graph like the verify window's.
//
//     gr906_bench [iters 200] [T min 1] [T max 4] [cold copies 6]
#include "strata/kernels/fused_gr.hpp"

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

static uint16_t bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } } while (0)

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (std::getenv("STRATA_GR_V3") == nullptr) setenv("STRATA_GR_V3", "0", 1);
    const int iters = argc > 1 ? std::atoi(argv[1]) : 200;
    const int t_lo = argc > 2 ? std::atoi(argv[2]) : 1, t_hi = argc > 3 ? std::atoi(argv[3]) : 4;
    const int cold = std::max(1, argc > 4 ? std::atoi(argv[4]) : 6);
    const int N = 2560, HC = 4, D = N * HC, LR = 320, TM = K::kFusedGrMaxT;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto fill = [&](std::vector<float>& v, float sc) { for (auto& x : v) x = sc * nd(rng); };
    std::vector<float> R((size_t) TM * D), bo((size_t) TM * N), inj((size_t) TM * HC), wn(D);
    fill(R, 1.0f); fill(bo, 0.5f); fill(inj, 1.0f); fill(wn, 0.3f);
    for (auto& x : wn) x += 1.0f;
    const size_t nwd = (size_t) LR * D, nwu = (size_t) D * LR, nwi = (size_t) HC * D;
    std::vector<uint16_t> w((nwd + nwu + nwi) * cold);
    for (auto& x : w) x = bf16(0.03f * nd(rng));
    float *dR, *dbo, *dinj, *dwn, *dxn, *dlo, *drs, *dio, *dmix;
    uint16_t* dw;
    CK(cudaMalloc((void**) &dR, R.size() * 4));
    CK(cudaMalloc((void**) &dbo, bo.size() * 4));
    CK(cudaMalloc((void**) &dinj, inj.size() * 4));
    CK(cudaMalloc((void**) &dwn, wn.size() * 4));
    CK(cudaMalloc((void**) &dxn, (size_t) TM * D * 4));
    CK(cudaMalloc((void**) &dlo, (size_t) TM * LR * 4));
    CK(cudaMalloc((void**) &drs, (size_t) TM * HC * 4));
    CK(cudaMalloc((void**) &dio, (size_t) TM * HC * 4));
    CK(cudaMalloc((void**) &dmix, (size_t) TM * N * 4));
    CK(cudaMalloc((void**) &dw, w.size() * 2));
    CK(cudaMemcpy(dbo, bo.data(), bo.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dinj, inj.data(), inj.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dwn, wn.data(), wn.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice));
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    auto args = [&](K::FusedGrArgs* a, int T, int apply, int inject, int set) {
        const uint16_t* base = dw + (size_t) set * (nwd + nwu + nwi);
        for (int t = 0; t < T; ++t) {
            a[t] = K::FusedGrArgs{};
            a[t].R = dR + (size_t) t * D; a[t].R_out = dR + (size_t) t * D; a[t].apply = apply;
            a[t].bo_prev = dbo + (size_t) t * N; a[t].inj_prev = dinj + (size_t) t * HC;
            a[t].w_norm = dwn; a[t].w_down = base; a[t].w_up = base + nwd; a[t].w_inject = inject ? base + nwd + nwu : nullptr;
            a[t].lo = dlo + (size_t) t * LR; a[t].rs = drs + (size_t) t * HC;
            a[t].inject_out = dio + (size_t) t * HC; a[t].mixed = dmix + (size_t) t * N;
        }
    };
    int bad = 0;
    for (int T = t_lo; T <= t_hi; ++T)
        for (int apply = 0; apply < 2; ++apply)
            for (int inject = 0; inject < 2; ++inject) {
                K::FusedGrArgs a[TM];
                args(a, T, apply, inject, 0);
                std::vector<float> out[2];
                for (int f = 0; f < 2; ++f) {
                    CK(cudaMemcpy(dR, R.data(), R.size() * 4, cudaMemcpyHostToDevice));
                    CK(cudaMemset(dlo, 0, (size_t) TM * LR * 4));
                    CK(cudaMemset(drs, 0, (size_t) TM * HC * 4));
                    CK(cudaMemset(dio, 0, (size_t) TM * HC * 4));
                    CK(cudaMemset(dmix, 0, (size_t) TM * N * 4));
                    K::fused_gr_set_906(f);
                    K::fused_gr_read_multi(a, T, dxn, s);
                    CK(cudaStreamSynchronize(s));
                    out[f].resize((size_t) T * (D + LR + HC + HC + N));
                    float* p = out[f].data();
                    CK(cudaMemcpy(p, dR, (size_t) T * D * 4, cudaMemcpyDeviceToHost)); p += (size_t) T * D;
                    CK(cudaMemcpy(p, dlo, (size_t) T * LR * 4, cudaMemcpyDeviceToHost)); p += (size_t) T * LR;
                    CK(cudaMemcpy(p, drs, (size_t) T * HC * 4, cudaMemcpyDeviceToHost)); p += (size_t) T * HC;
                    CK(cudaMemcpy(p, dio, (size_t) T * HC * 4, cudaMemcpyDeviceToHost)); p += (size_t) T * HC;
                    CK(cudaMemcpy(p, dmix, (size_t) T * N * 4, cudaMemcpyDeviceToHost));
                }
                // per output: max |diff| / max |stock| and the relative RMS
                const char* name[5] = {"R", "lo", "rs", "inject", "mixed"};
                const size_t len[5] = {(size_t) T * D, (size_t) T * LR, (size_t) T * HC, (size_t) T * HC, (size_t) T * N};
                size_t off = 0;
                char rep[512];
                int rp = 0;
                bool ok = true;
                for (int k = 0; k < 5; ++k) {
                    double mx = 0, md = 0, num = 0, den = 0;
                    for (size_t i = off; i < off + len[k]; ++i) {
                        const double x = out[0][i], y = out[1][i];
                        mx = std::max(mx, std::fabs(x));
                        md = std::max(md, std::fabs(x - y));
                        num += (x - y) * (x - y);
                        den += x * x;
                    }
                    off += len[k];
                    if (k == 3 && !inject) continue;
                    const double rel = mx > 0 ? md / mx : md, rr = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
                    if (!(rel < 1e-4) || !(rr < 1e-5)) ok = false;
                    rp += std::snprintf(rep + rp, sizeof rep - rp, " %s %.1e/%.1e", name[k], rel, rr);
                }
                if (!ok) ++bad;
                // times: a graph of `iters` reads, hot (one set) and cold (rotating sets)
                double us[2][2] = {{0, 0}, {0, 0}};
                for (int f = 0; f < 2; ++f)
                    for (int c = 0; c < 2; ++c) {
                        K::fused_gr_set_906(f);
                        cudaGraph_t g;
                        cudaGraphExec_t ge;
                        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
                        for (int i = 0; i < iters; ++i) {
                            K::FusedGrArgs b[TM];
                            args(b, T, apply, inject, c ? i % cold : 0);
                            K::fused_gr_read_multi(b, T, dxn, s);
                        }
                        CK(cudaStreamEndCapture(s, &g));
                        CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
                        double best = 1e30;
                        for (int r = 0; r < 3; ++r) {
                            CK(cudaMemcpy(dR, R.data(), R.size() * 4, cudaMemcpyHostToDevice));
                            CK(cudaEventRecord(e0, s));
                            CK(cudaGraphLaunch(ge, s));
                            CK(cudaEventRecord(e1, s));
                            CK(cudaEventSynchronize(e1));
                            float ms = 0;
                            CK(cudaEventElapsedTime(&ms, e0, e1));
                            best = std::min(best, 1e3 * ms / iters);
                        }
                        us[f][c] = best;
                        CK(cudaGraphExecDestroy(ge));
                        CK(cudaGraphDestroy(g));
                    }
                // gr906's kernels one at a time (fused_gr_set_906 2 / 3 / 4: down / reduce / up alone), cold
                double part_us[3] = {0, 0, 0};
                for (int v = 2; v <= 4; ++v) {
                    K::fused_gr_set_906(v);
                    cudaGraph_t g;
                    cudaGraphExec_t ge;
                    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
                    for (int i = 0; i < iters; ++i) {
                        K::FusedGrArgs b[TM];
                        args(b, T, apply, inject, i % cold);
                        K::fused_gr_read_multi(b, T, dxn, s);
                    }
                    CK(cudaStreamEndCapture(s, &g));
                    CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
                    double best = 1e30;
                    for (int r = 0; r < 3; ++r) {
                        CK(cudaEventRecord(e0, s));
                        CK(cudaGraphLaunch(ge, s));
                        CK(cudaEventRecord(e1, s));
                        CK(cudaEventSynchronize(e1));
                        float ms = 0;
                        CK(cudaEventElapsedTime(&ms, e0, e1));
                        best = std::min(best, 1e3 * ms / iters);
                    }
                    part_us[v - 2] = best;
                    CK(cudaGraphExecDestroy(ge));
                    CK(cudaGraphDestroy(g));
                }
                std::printf("T %d apply %d inject %d | stock hot %6.1f cold %6.1f us | gr906 hot %6.1f cold %6.1f us (down %.1f reduce %.1f up %.1f) | x%.2f cold | %s%s\n",
                            T, apply, inject, us[0][0], us[0][1], us[1][0], us[1][1], part_us[0], part_us[1], part_us[2],
                            us[0][1] / us[1][1], ok ? "OK " : "BAD", rep);
            }
    K::fused_gr_set_906(-1);
    std::printf("%s\n", bad ? "GR906_BENCH_FAIL" : "GR906_BENCH_OK");
    return bad ? 1 : 0;
}
