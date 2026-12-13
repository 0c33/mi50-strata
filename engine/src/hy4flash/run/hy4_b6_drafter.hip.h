// hy4_b6_drafter.hip.h - AngelSlim/Hy4-flash-DFly2-B6 as a drop-in Spec drafter.
//
// This is the B6 counterpart of hy4_dfly2.hip.h.  It implements exactly the
// five members the spec controller uses (`rv`, `snap_h`, `can_draft`,
// `draft_tree`, `n_chain_evals`/`n_early_exits`), so Spec can be instantiated
// as Spec<b6::Drafter> without changing a single line of the controller.
//
// Weights come from the verified B6SK container (b6_sk_format.h,
// hy4_b6_sk.hip.h) produced by tools/b6_repack.cpp from the Apache-2.0
// AngelSlim/Hy4-flash-DFly2-B16 safetensors.  Dense projections use the
// engine's S5_K `linear_h_multi` / `linear_h` paths; the 128-expert top-3 MoE
// uses compact S4_K rows with `linear_h(FMT_S4, ...)`.  The drafter writes its
// own KV into the target caches at layers 33/37/41 (1-based), already captured
// by the Runner for the built-in drafter.
//
// NOTE: this is an opt-in path.  The default (no --draft b6) builds and runs
// the untouched DFly2 path.  See the handoff for the GPU gate still required:
// 200/200 identical emitted ids and accepted drafts per step > 1.897.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "hy4_dfly2.hip.h"   // SampleOpts, SparseDist, k_dfly_* helpers, TreeSpec
#include "hy4_b6_sk.hip.h"

namespace hy4 {
namespace b6 {

// B6 reads the target latents/KV of layers 33/37/41 (1-based).  The Runner
// already captures those layers for the built-in drafter (DFly2's last three).
static constexpr int B6_LAYERS[3] = {33, 37, 41};
static constexpr int B6_NLAYER = 3;
static constexpr int B6_NEXPERT = 128;
static constexpr int B6_TOPK = 3;
static constexpr int B6_D = 1536;

// ---- small device helpers ---------------------------------------------------
// Router: score[e] = sigmoid(3.998 * dot(x, gate[e])) + bias[e], top-3 by rank.
__global__ void k_b6_route(const float* __restrict__ W, const float* __restrict__ bias,
                           const __half* __restrict__ x, int32_t* __restrict__ idx,
                           float* __restrict__ w, int Kdim) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= B6_NEXPERT) return;
    float acc = 0.f;
    const float* row = W + (size_t)e * Kdim;
    for (int k = 0; k < Kdim; ++k) acc += row[k] * (float)x[k];
    const float sc = 1.f / (1.f + expf(-3.998f * acc)) + bias[e];
    // top-3 across the block: each thread keeps its own (score,id) top-3 via
    // shared-memory reduction (deterministic, ties to the lower expert id).
    __shared__ float ss[B6_NEXPERT];
    __shared__ int si[B6_NEXPERT];
    ss[e] = sc; si[e] = e;
    __syncthreads();
    for (int round = 0; round < B6_TOPK; ++round) {
        float bs = -3e38f; int bi = B6_NEXPERT;
        for (int i = 0; i < B6_NEXPERT; ++i)
            if (si[i] >= 0 && (ss[i] > bs || (ss[i] == bs && i < bi))) { bs = ss[i]; bi = i; }
        __syncthreads();
        if (e == bi) {
            idx[round] = bi;
            w[round] = 1.f / (1.f + expf(-3.998f * acc));
        }
        if (e == bi) si[e] = -1;
        __syncthreads();
    }
}

__global__ void k_b6_swiglu(const float* __restrict__ g, const float* __restrict__ u,
                            __half* __restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = fminf(g[i], 15.f);
    float sg = x / (1.f + expf(-x));
    out[i] = __float2half(fminf(sg, 10.f) * fmaxf(fminf(u[i], 10.f), -10.f));
}

// weighted sum of the top-3 routed-expert outputs (y[m][D] += wt[s]*ye[m][s][D])
__global__ void k_b6_add_weighted(float* __restrict__ acc, const float* __restrict__ ye,
                                  const float* __restrict__ wt, int D, int S) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (i >= (size_t)D) return;
    float v = 0.f;
    for (int s = 0; s < S; ++s) v += wt[m * S + s] * ye[((size_t)m * S + s) * D + i];
    acc[(size_t)m * D + i] += v;
}

// confidence proxy: B6 has no confidence_head tensor, so use the softmax share
// of the top draft candidate over the top-N candidate set (margin -> [0,1]).
// h_corr[j] = Hf[j] + down(SwiGLU(corrected input)); kept in fp16 for lm_head.
__global__ void k_b6_correct(const float* __restrict__ Hfj, const float* __restrict__ Dn,
                             __half* __restrict__ hc_h, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) hc_h[i] = __float2half(Hfj[i] + Dn[i]);
}

__global__ void k_b6_conf(const float* __restrict__ score, int N, float* __restrict__ out) {
    if (threadIdx.x || blockIdx.x) return;
    if (N < 2) { out[0] = 1.f; return; }
    float s1 = -3e38f, s2 = -3e38f;
    for (int i = 0; i < N; ++i) {
        if (score[i] > s1) { s2 = s1; s1 = score[i]; }
        else if (score[i] > s2) s2 = score[i];
    }
    const float gap = s1 - s2;
    out[0] = 1.f / (1.f + expf(-fminf(fmaxf(gap, -10.f), 10.f) * 0.5f));
}

class Drafter {
public:
    Runner& r;
    const Cfg& c;
    hipStream_t st;
    b6sk::Loader ld;
    std::string path;
    int rv = 256;
    long n_chain_evals = 0, n_early_exits = 0;
    bool ok = false;

    // scratch
    float *H = nullptr, *Hf = nullptr, *F1 = nullptr, *F2 = nullptr, *F3 = nullptr, *F4 = nullptr;
    float *Ec = nullptr, *Dn = nullptr, *G = nullptr, *U = nullptr, *Mo = nullptr, *Ye = nullptr;
    float *hprev_f = nullptr;
    __half *Hf_h = nullptr, *hn = nullptr, *qr_h = nullptr, *qa_h = nullptr, *ctx_h = nullptr;
    __half *o_h = nullptr, *mlp_h = nullptr, *hcin = nullptr, *act = nullptr, *hc_h = nullptr;
    __half *hprev_h = nullptr;
    int32_t *d_bids = nullptr, *d_chain = nullptr, *d_cand = nullptr, *d_prev_one = nullptr;
    int32_t *d_sel = nullptr;
    float *d_cscore = nullptr, *h_cscore = nullptr, *d_conf = nullptr, *h_conf = nullptr;
    float *h_conf_ev = nullptr;  // per-tree-node confidence (separate from backbone slots)
    int32_t *h_bids = nullptr, *h_chain = nullptr, *h_sel = nullptr, *h_cand = nullptr;
    float *d_wt = nullptr;
    int lstride = 0;

    // fused dense descriptors (built from the S5_K container)
    LinMulti lm_eh, lm_hc_gate, lm_hc_up, lm_hc_down;
    LinMulti lm_attn[B6_NLAYER], lm_qb[B6_NLAYER], lm_kva[B6_NLAYER];
    LinMulti lm_lgate[B6_NLAYER], lm_oproj[B6_NLAYER];
    LinMulti lm_sh_gate[B6_NLAYER], lm_sh_up[B6_NLAYER], lm_sh_down[B6_NLAYER];
    int ok_eh = 0, ok_hc = 0;
    int ok_attn[B6_NLAYER] = {}, ok_qb[B6_NLAYER] = {}, ok_kva[B6_NLAYER] = {};
    int ok_lg[B6_NLAYER] = {}, ok_op[B6_NLAYER] = {};
    int ok_sh[B6_NLAYER] = {};

    explicit Drafter(Runner& rr, std::string p, int dev = -1)
        : r(rr), c(rr.c), st(rr.st), path(std::move(p)) {
        if (dev < 0) dev = 0; // B6 arena needs ~1.7 GiB; GPU0 has more free headroom on 2x MI50
        dev_ = dev;
    }
    int dev_ = 0;

    template <class T> T* al(size_t n) { return r.dalloc<T>(n); }
    const char* nm(const std::string& s) const { return s.c_str(); }

    bool init(std::string& err) {
        if (path.empty()) { err = "--draft b6 needs --b6-model FILE.b6sk"; return false; }
        int saved_dev = 0; hipGetDevice(&saved_dev);
        if (!ld.load(path.c_str(), dev_, err)) { hipSetDevice(saved_dev); return false; }
        hipSetDevice(saved_dev);  // the runner's stream/embed pointers belong to the original device
        if (!ld.w("model.mtp_fusion.eh_proj.weight") || !ld.w("model.norm.weight")) {
            err = "B6SK container is missing the draft tensors"; ld.destroy(); return false;
        }
        size_t fr = 0, tot = 0;
        if (hipMemGetInfo(&fr, &tot) == hipSuccess && fr < ((size_t)256 << 20)) {
            err = "insufficient free VRAM for the B6 drafter"; ld.destroy(); return false;
        }
        r.dfly_capture_alloc();
        const int B = DFLY_BMAX;
        H = al<float>((size_t)B * HID);
        Hf = al<float>((size_t)B * HID);
        F1 = al<float>((size_t)B * 16384);
        F2 = al<float>((size_t)B * 16384);
        F3 = al<float>((size_t)B * 16384);
        F4 = al<float>((size_t)B * 16384);
        Ec = al<float>(HID); Dn = al<float>(HID); G = al<float>(HID); U = al<float>(HID);
        hprev_f = al<float>(HID);
        Mo = al<float>((size_t)B * HID);
        Ye = al<float>((size_t)B * B6_TOPK * HID);
        Hf_h = al<__half>((size_t)B * HID);
        hn = al<__half>((size_t)B * HID);
        qr_h = al<__half>((size_t)B * 1024);
        qa_h = al<__half>((size_t)B * 32 * 576);
        ctx_h = al<__half>((size_t)B * 32 * 512);
        o_h = al<__half>((size_t)B * 8192);
        mlp_h = al<__half>((size_t)B * 9216);
        hcin = al<__half>(2 * HID);
        act = al<__half>(HID); hc_h = al<__half>(HID); hprev_h = al<__half>(HID);
        d_bids = al<int32_t>(16); d_chain = al<int32_t>(16);
        d_cand = al<int32_t>((size_t)B * 1024);
        d_cscore = al<float>(1024); d_conf = al<float>(16);
        d_prev_one = al<int32_t>(4); d_sel = al<int32_t>((size_t)B * B6_TOPK);
        d_wt = al<float>((size_t)B * B6_TOPK);
        HCK(hipHostMalloc((void**)&h_bids, 64, hipHostMallocDefault));
        HCK(hipHostMalloc((void**)&h_chain, 64, hipHostMallocDefault));
        HCK(hipHostMalloc((void**)&h_cscore, 1024 * 4, hipHostMallocDefault));
        HCK(hipHostMalloc((void**)&h_conf, 64, hipHostMallocDefault));
        HCK(hipHostMalloc((void**)&h_conf_ev, 64, hipHostMallocDefault));
        HCK(hipHostMalloc((void**)&h_sel, (size_t)B * B6_TOPK * 4, hipHostMallocDefault));
        HCK(hipHostMalloc((void**)&h_cand, (size_t)B * 1024 * 4, hipHostMallocDefault));
        lstride = r.index_topk + 8;
        (void)lstride;  // B6 uses causal attention into the captured target KV

        // fused projection descriptors: each entry bundles same-K S5_K weights
        {
            const char* ns[1] = {"model.mtp_fusion.eh_proj.weight"};
            float* Y[1] = {F1}; int N[1] = {3072};
            lm_eh = ld.build(6144, 1, ns, Y, N, err); ok_eh = lm_eh.d_jobs != 0;
        }
        {
            const char* ns[2] = {"model.hidden_correction.gate_proj.weight", "model.hidden_correction.up_proj.weight"};
            float* Y[2] = {G, U}; int N[2] = {3072, 3072};
            lm_hc_gate = ld.build(6144, 2, ns, Y, N, err);
            const char* nd[1] = {"model.hidden_correction.down_proj.weight"};
            float* Yd[1] = {Dn}; int Nd[1] = {3072};
            lm_hc_down = ld.build(3072, 1, nd, Yd, Nd, err);
            ok_hc = lm_hc_gate.d_jobs && lm_hc_down.d_jobs;
        }
        for (int d = 0; d < B6_NLAYER; ++d) {
            const std::string p = "model.layers." + std::to_string(d) + ".";
            auto build1 = [&](LinMulti& lm, const std::string& name, int Kdim, int Ndim, float* Y, int& flag) {
                const char* ns[1] = {nm(p + name)};
                int NN[1] = {Ndim}; float* YY[1] = {Y};
                lm = ld.build(Kdim, 1, ns, YY, NN, err);
                flag = lm.d_jobs != 0;
            };
            const char* na[1] = {nm(p + "self_attn.q_a_proj.weight")};
            int Na[1] = {1024}; float* Ya[1] = {F1};
            lm_attn[d] = ld.build(HID, 1, na, Ya, Na, err); ok_attn[d] = lm_attn[d].d_jobs != 0;
            build1(lm_qb[d], "self_attn.q_b_proj.weight", 1024, 8192, F2, ok_qb[d]);
            build1(lm_kva[d], "self_attn.kv_a_proj_with_mqa.weight", HID, 576, F3, ok_kva[d]);
            build1(lm_lgate[d], "self_attn.linear_gate.weight", HID, 8192, F4, ok_lg[d]);
            build1(lm_oproj[d], "self_attn.o_proj.weight", 8192, HID, F1, ok_op[d]);
            const char* ns[2] = {nm(p + "mlp.shared_experts.gate_proj.weight"), nm(p + "mlp.shared_experts.up_proj.weight")};
            float* Y[2] = {F1, F2}; int N[2] = {1536, 1536};
            lm_sh_gate[d] = ld.build(HID, 2, ns, Y, N, err);
            const char* nd[1] = {nm(p + "mlp.shared_experts.down_proj.weight")};
            float* Yd[1] = {F3}; int Nd[1] = {HID};
            lm_sh_down[d] = ld.build(B6_D, 1, nd, Yd, Nd, err);
            ok_sh[d] = lm_sh_gate[d].d_jobs && lm_sh_down[d].d_jobs;
        }
        if (!err.empty()) err.clear();
        r.det_mix = true;
        ok = true;
        return true;
    }

    ~Drafter() {
        if (h_bids) hipHostFree(h_bids);
        if (h_chain) hipHostFree(h_chain);
        if (h_cscore) hipHostFree(h_cscore);
        if (h_conf) hipHostFree(h_conf);
        if (h_conf_ev) hipHostFree(h_conf_ev);
        if (h_sel) hipHostFree(h_sel);
        if (h_cand) hipHostFree(h_cand);
        ld.destroy();
    }

    void snap_h(int row) {
        HCK(hipMemcpyAsync(hprev_h, r.hfin + (size_t)row * HID, HID * sizeof(__half),
                           hipMemcpyDeviceToDevice, st));
    }

    bool can_draft(int a, int K) const {
        if (!ok || K < 1 || K > DFLY_KMAX) return false;
        if (!r.kv_ensure(a + K + 2)) return false;
        if (a + K + 1 > r.slots_sparse) return false;
        if (r.cap_p0 < 0) return false;
        const int row = a - 1 - r.cap_p0;
        return row >= 0 && row < r.cap_rows;
    }

private:
    // One MoE MLP layer: router -> top-3 S4_K experts + shared S5_K expert.
    void moe_mlp(int d, int B) {
        const std::string pm = "model.layers." + std::to_string(d) + ".mlp.";
        const float* gw = ld.f(nm(pm + "gate.weight"));
        const float* eb = ld.f(nm(pm + "expert_bias"));
        const uint8_t* gu = ld.w(nm(pm + "experts.gate_up_proj"));
        const uint8_t* dn = ld.w(nm(pm + "experts.down_proj"));
        if (!gw || !eb || !gu || !dn) return;
        const size_t sb = (size_t)hy4::sk_sb_bytes(FMT_S4);   // 134 B per 256-weight superblock
        const size_t gu_stride = (size_t)3072 * (B6_D / 256) * sb;
        const size_t dn_stride = (size_t)B6_D * (B6_D / 256) * sb;
        for (int m = 0; m < B; ++m) {
            const __half* xh = hn + (size_t)m * HID;
            hipLaunchKernelGGL(k_b6_route, dim3((B6_NEXPERT + 255) / 256), dim3(256), 0, st,
                               gw, eb, xh, d_sel + (size_t)m * B6_TOPK, d_wt + (size_t)m * B6_TOPK, HID);
            HCK(hipMemcpyAsync(h_sel + (size_t)m * B6_TOPK, d_sel + (size_t)m * B6_TOPK,
                               B6_TOPK * 4, hipMemcpyDeviceToHost, st));
        }
        HCK(hipStreamSynchronize(st));
        for (int m = 0; m < B; ++m) {
            for (int s = 0; s < B6_TOPK; ++s) {
                const int e = h_sel[m * B6_TOPK + s];
                float* gu_out = F1 + (size_t)m * 3072;
                linear_h(st, FMT_S4, gu + (size_t)e * gu_stride, 3072, B6_D,
                         hn + (size_t)m * HID, gu_out, 1);
                k_b6_swiglu<<<(B6_D + 255) / 256, 256, 0, st>>>(
                    gu_out, gu_out + B6_D, mlp_h + (size_t)m * B6_D, B6_D);
                linear_h(st, FMT_S4, dn + (size_t)e * dn_stride, B6_D, B6_D,
                         mlp_h + (size_t)m * B6_D, Ye + ((size_t)m * B6_TOPK + s) * B6_D, 1);
            }
        }
        hipLaunchKernelGGL(k_b6_add_weighted, dim3((B6_D + 255) / 256, B), dim3(256), 0, st,
                           Mo, Ye, d_wt, B6_D, B6_TOPK);
        // shared expert (dense S5_K)
        if (ok_sh[d]) {
            linear_h_multi(st, lm_sh_gate[d], hn, B);
            k_b6_swiglu<<<((size_t)B * B6_D + 255) / 256, 256, 0, st>>>(
                F1, F2, mlp_h, (size_t)B * B6_D);
            linear_h_multi(st, lm_sh_down[d], mlp_h, B);
            hipLaunchKernelGGL(k_add_inplace, dim3(((size_t)B * HID + 255) / 256), dim3(256), 0, st,
                               Mo, F3, (size_t)B * HID);
        }
        // combine_output_norm (F32) on the MoE sum, then residual add
        const float* cn = ld.f(nm(pm + "combine_output_norm.weight"));
        if (cn) {
            hipLaunchKernelGGL(k_rms_rows, dim3(B), dim3(256), 0, st,
                               (const float*)Mo, cn, (float*)F4, (__half*)nullptr, HID, c.rms_eps);
            HCK(hipMemcpyAsync(Mo, F4, (size_t)B * HID * sizeof(float), hipMemcpyDeviceToDevice, st));
        }
    }

public:
    // Run the three B6 layers over [xa, MASK x K] and fill Hf/Hf_h plus the
    // reduced-vocabulary candidate scores for every slot.
    bool run_block_backbone(int a, int xa, int K, int& N) {
        if (!can_draft(a, K)) return false;
        const int B = K + 1;
        N = std::min(std::max(1, rv), 1024);
        const TInfo& emb = r.ti("model.embed_tokens.weight");
        h_bids[0] = xa;
        for (int i = 1; i <= K; ++i) h_bids[i] = DFLY_MASK_ID;
        HCK(hipMemcpyAsync(d_bids, h_bids, B * 4, hipMemcpyHostToDevice, st));
        HCK(hipMemcpyAsync(d_chain, h_bids, 4, hipMemcpyHostToDevice, st));  // root token
        embed_rows(st, emb.fmt, r.tw("model.embed_tokens.weight"), (int)emb.rows(), (int)emb.cols(),
                   d_bids, H, B);
        // slot 0: mtp_fusion
        hipLaunchKernelGGL(k_dfly_h2f, dim3(1), dim3(256), 0, st, hprev_h, hprev_f, HID);
        hipLaunchKernelGGL(k_dfly_cat2, dim3(1), dim3(256), 0, st,
                           (const float*)H, ld.f("model.mtp_fusion.enorm.weight"),
                           (const float*)hprev_f, ld.f("model.mtp_fusion.hnorm.weight"),
                           hcin, c.rms_eps);
        if (ok_eh) linear_h_multi(st, lm_eh, hcin, 1);
        else linear_h(st, FMT_S5, ld.w("model.mtp_fusion.eh_proj.weight"), 3072, 6144,
                      hcin, F1, 1);
        hipLaunchKernelGGL(k_dfly_fuse, dim3(1), dim3(256), 0, st,
                           H, ld.f("model.mtp_fusion.gate"), (const float*)F1);
        // three draft layers
        for (int d = 0; d < B6_NLAYER; ++d) {
            const int L = B6_LAYERS[d];
            const std::string pa = "model.layers." + std::to_string(d) + ".self_attn.";
            __half* dcache = r.kcache[L];
            hipLaunchKernelGGL(k_rms_rows, dim3(B), dim3(256), 0, st,
                               (const float*)H, ld.f(nm(pa + "input_layernorm.weight")),
                               (float*)nullptr, hn, HID, c.rms_eps);
            if (ok_attn[d]) linear_h_multi(st, lm_attn[d], hn, B);
            else linear_h(st, FMT_S5, ld.w(nm(pa + "q_a_proj.weight")), 1024, HID, hn, F1, B);
            hipLaunchKernelGGL(k_rms_rows, dim3(B), dim3(256), 0, st,
                               (const float*)F1, ld.f(nm(pa + "q_a_layernorm.weight")),
                               (float*)nullptr, qr_h, c.q_lora, c.rms_eps);
            if (ok_qb[d]) linear_h_multi(st, lm_qb[d], qr_h, B);
            else linear_h(st, FMT_S5, ld.w(nm(pa + "q_b_proj.weight")), 8192, 1024, qr_h, F2, B);
            if (ok_kva[d]) linear_h_multi(st, lm_kva[d], hn, B);
            else linear_h(st, FMT_S5, ld.w(nm(pa + "kv_a_proj_with_mqa.weight")), 576, HID, hn, F3, B);
            mla_write_kv(st, F3, ld.f(nm(pa + "kv_a_layernorm.weight")), dcache, r.slots_sparse,
                         B, a, 0, (float)c.theta_sparse, c.rms_eps, TreePos{}, r.kv_q8);
            const int kvfmt = FMT_S5;
            mla_prep_q_dec(st, kvfmt, ld.w(nm(pa + "kv_b_proj.weight")), F2, qa_h, B, 32,
                           a, (float)c.theta_sparse);
            if (ok_lg[d]) linear_h_multi(st, lm_lgate[d], hn, B);
            else linear_h(st, FMT_S5, ld.w(nm(pa + "linear_gate.weight")), 8192, HID, hn, F4, B);
            MlaAttnArgs ma;
            ma.M = B; ma.NH = 32; ma.p0 = a; ma.cache_slots = r.slots_sparse; ma.kv_q8 = r.kv_q8;
            ma.mode = MLA_CAUSAL;
            r.ensure_mla_ws(mla_workspace_bytes(ma));
            mla_attend(st, qa_h, dcache, ld.f(nm(pa + "learnable_sink_param")), ctx_h,
                       ma, r.mla_ws, r.mla_ws_bytes);
            mla_vup_dec(st, kvfmt, ld.w(nm(pa + "kv_b_proj.weight")), ctx_h, F4, o_h, B, 32);
            if (ok_op[d]) linear_h_multi(st, lm_oproj[d], o_h, B);
            else linear_h(st, FMT_S5, ld.w(nm(pa + "o_proj.weight")), HID, 8192, o_h, F1, B);
            hipLaunchKernelGGL(k_dfly_rms_resid, dim3(B), dim3(256), 0, st,
                               (const float*)F1, ld.f(nm(pa + "post_proj_norm.weight")),
                               H, c.rms_eps);
            hipLaunchKernelGGL(k_rms_rows, dim3(B), dim3(256), 0, st,
                               (const float*)H,
                               ld.f(nm("model.layers." + std::to_string(d) + ".post_attention_layernorm.weight")),
                               (float*)nullptr, hn, HID, c.rms_eps);
            HCK(hipMemsetAsync(Mo, 0, (size_t)B * HID * sizeof(float), st));
            moe_mlp(d, B);
            hipLaunchKernelGGL(k_add_inplace, dim3(((size_t)B * HID + 255) / 256), dim3(256), 0, st,
                               H, (const float*)Mo, (size_t)B * HID);
        }
        hipLaunchKernelGGL(k_rms_rows, dim3(B), dim3(256), 0, st, (const float*)H,
                           ld.f("model.norm.weight"), Hf, Hf_h, HID, c.rms_eps);

        // base logits for the drafted rows -> reduced-vocabulary candidate ids
        const TInfo& lm = r.ti("lm_head.weight");
        const void* lmw = r.tw("lm_head.weight");
        if (N > 0) {
            linear_h(st, lm.fmt, lmw, (int)lm.rows(), (int)lm.cols(), Hf_h + HID, r.logits, K);
            hipLaunchKernelGGL(k_dfly_topn, dim3(K), dim3(1024), 0, st,
                               (const float*)r.logits, c.vocab, N, d_cand);
            HCK(hipMemcpyAsync(h_cand, d_cand, (size_t)K * N * 4, hipMemcpyDeviceToHost, st));
        }
        h_chain[0] = xa;
        for (int j = 1; j <= K; ++j) {
            embed_rows(st, emb.fmt, r.tw("model.embed_tokens.weight"), (int)emb.rows(), (int)emb.cols(),
                       d_chain + (j - 1), Ec, 1);
            hipLaunchKernelGGL(k_dfly_cat2, dim3(1), dim3(256), 0, st,
                               (const float*)(Hf + (size_t)j * HID),
                               ld.f("model.hidden_correction.hidden_norm.weight"),
                               (const float*)Ec, ld.f("model.hidden_correction.embed_norm.weight"),
                               hcin, c.rms_eps);
            if (ok_hc) {
                linear_h_multi(st, lm_hc_gate, hcin, 1);
            } else {
                linear_h(st, FMT_S5, ld.w("model.hidden_correction.gate_proj.weight"), 3072, 6144, hcin, G, 1);
                linear_h(st, FMT_S5, ld.w("model.hidden_correction.up_proj.weight"), 3072, 6144, hcin, U, 1);
            }
            k_b6_swiglu<<<(HID + 255) / 256, 256, 0, st>>>(G, U, act, HID);
            if (ok_hc) linear_h_multi(st, lm_hc_down, act, 1);
            else linear_h(st, FMT_S5, ld.w("model.hidden_correction.down_proj.weight"), HID, HID, act, Dn, 1);
            // corrected hidden state (B6 has no confidence head): h_corr = Hf[j] + Dn
            hipLaunchKernelGGL(k_b6_correct, dim3((HID + 255) / 256), dim3(256), 0, st,
                               (const float*)(Hf + (size_t)j * HID), (const float*)Dn, hc_h, HID);
            if (N > 0) {
                hipLaunchKernelGGL(k_dfly_cand_score, dim3((N + 7) / 8), dim3(256), 0, st,
                                   (const uint8_t*)lmw,
                                   (const int32_t*)(d_cand + (size_t)(j - 1) * N), hc_h, d_cscore, N);
                hipLaunchKernelGGL(k_b6_conf, dim3(1), dim3(1), 0, st, d_cscore, N, d_conf + j);
                hipLaunchKernelGGL(k_dfly_cand_argmax, dim3(1), dim3(1024), 0, st,
                                   d_cscore, (const int32_t*)(d_cand + (size_t)(j - 1) * N), N,
                                   d_chain + j);
                HCK(hipMemcpyAsync(h_cscore, d_cscore, (size_t)N * 4, hipMemcpyDeviceToHost, st));
                HCK(hipMemcpyAsync(h_conf + j, d_conf + j, 4, hipMemcpyDeviceToHost, st));
            } else {
                linear_h(st, lm.fmt, lmw, (int)lm.rows(), (int)lm.cols(), Hf_h + (size_t)j * HID,
                         r.logits, 1);
                HCK(hipMemcpyAsync(h_cscore, r.logits, (size_t)c.vocab * 4, hipMemcpyDeviceToHost, st));
                h_conf[j] = 0.8f;
            }
        }
        HCK(hipMemcpyAsync(h_chain, d_chain, B * 4, hipMemcpyDeviceToHost, st));
        HCK(hipStreamSynchronize(st));
        return true;
    }

    // Evaluate one tree node's slot: recompute its correction from the draft
    // chain context, then its candidate scores.  B6 has no confidence head, so
    // confidence is the top-1/top-2 candidate margin (k_b6_conf).
    float eval_slot_host(int j, int32_t prev_tok, int N, std::vector<float>& full_lg) {
        const TInfo& emb = r.ti("model.embed_tokens.weight");
        const void* lmw = r.tw("lm_head.weight");
        const TInfo& lm = r.ti("lm_head.weight");
        const int sj = std::min(j, DFLY_KMAX);
        // d_prev_one is a device pointer; stage the id through pinned scratch.
        static int32_t h_one[1];
        h_one[0] = prev_tok;
        HCK(hipMemcpyAsync(d_prev_one, h_one, 4, hipMemcpyHostToDevice, st));
        embed_rows(st, emb.fmt, r.tw("model.embed_tokens.weight"), (int)emb.rows(), (int)emb.cols(),
                   d_prev_one, Ec, 1);
        hipLaunchKernelGGL(k_dfly_cat2, dim3(1), dim3(256), 0, st,
                           (const float*)(Hf + (size_t)sj * HID),
                           ld.f("model.hidden_correction.hidden_norm.weight"), (const float*)Ec,
                           ld.f("model.hidden_correction.embed_norm.weight"), hcin, c.rms_eps);
        if (ok_hc) {
            linear_h_multi(st, lm_hc_gate, hcin, 1);
        } else {
            linear_h(st, FMT_S5, ld.w("model.hidden_correction.gate_proj.weight"), 3072, 6144, hcin, G, 1);
            linear_h(st, FMT_S5, ld.w("model.hidden_correction.up_proj.weight"), 3072, 6144, hcin, U, 1);
        }
        k_b6_swiglu<<<(HID + 255) / 256, 256, 0, st>>>(G, U, act, HID);
        if (ok_hc) linear_h_multi(st, lm_hc_down, act, 1);
        else linear_h(st, FMT_S5, ld.w("model.hidden_correction.down_proj.weight"), HID, HID, act, Dn, 1);
        hipLaunchKernelGGL(k_b6_correct, dim3((HID + 255) / 256), dim3(256), 0, st,
                           (const float*)(Hf + (size_t)sj * HID), (const float*)Dn, hc_h, HID);
        if (N > 0) {
            hipLaunchKernelGGL(k_dfly_cand_score, dim3((N + 7) / 8), dim3(256), 0, st,
                               (const uint8_t*)lmw, (const int32_t*)(d_cand + (size_t)(sj - 1) * N),
                               hc_h, d_cscore, N);
            hipLaunchKernelGGL(k_b6_conf, dim3(1), dim3(1), 0, st, d_cscore, N, d_conf);
            HCK(hipMemcpyAsync(h_cscore, d_cscore, (size_t)N * 4, hipMemcpyDeviceToHost, st));
            HCK(hipMemcpyAsync(h_conf_ev, d_conf, 4, hipMemcpyDeviceToHost, st));
        } else {
            linear_h(st, lm.fmt, lmw, (int)lm.rows(), (int)lm.cols(), hc_h, r.logits, 1);
            if ((int)full_lg.size() < c.vocab) full_lg.resize((size_t)c.vocab);
            HCK(hipMemcpyAsync(full_lg.data(), r.logits, (size_t)c.vocab * 4, hipMemcpyDeviceToHost, st));
            h_conf_ev[0] = 0.8f;
        }
        HCK(hipStreamSynchronize(st));
        ++n_chain_evals;
        return h_conf_ev[0];
    }

    // Tree emission: identical algorithm to DFly2::draft_tree, independent of
    // the backbone.  Only eval_slot_host above is B6-specific.
    bool draft_tree(int a, int xa, int K, TreeSpec& tree, float* node_conf, float* node_reach,
                    const SampleOpts* samp, const std::vector<int32_t>* tok_hist, std::mt19937_64* rng,
                    std::vector<SparseDist>* node_qdist, float early_cut, bool enable_tree,
                    const std::function<double(float)>& pcal_fn) {
        int N = 0;
        if (!run_block_backbone(a, xa, K, N)) return false;
        const bool prob_mode = samp != nullptr && (!samp->greedy() || samp->penalties());
        tree = TreeSpec{};
        tree.M = 1;
        tree.tok[0] = xa;
        tree.parent[0] = -1;
        tree.depth[0] = 0;
        node_conf[0] = 1.0f;
        node_reach[0] = 1.0f;
        if (node_qdist) { node_qdist->clear(); node_qdist->resize(1); }
        struct Cand {
            int parent; int depth; int32_t tok; float conf; float reach; SparseDist qdist;
        };
        std::vector<Cand> frontier;
        std::vector<float> full_lg;
        std::vector<int32_t> branch_hist;
        auto expand = [&](int u) {
            const int d_next = (int)tree.depth[u] + 1;
            if (d_next > K) return;
            const float cf = eval_slot_host(d_next, tree.tok[u], N, full_lg);
            const double p_acc = std::clamp(pcal_fn(cf), 0.02, 0.995);
            const float r_u = node_reach[u];
            if (!prob_mode) {
                int32_t id1 = 0, id2 = -1;
                float s1 = -3e38f, s2 = -3e38f;
                if (N > 0) {
                    const int32_t* cids = h_cand + (size_t)(d_next - 1) * N;
                    for (int i = 0; i < N; ++i) {
                        const float sc = h_cscore[i];
                        const int32_t id = cids[i];
                        if (sc > s1 || (sc == s1 && id < id1)) { s2 = s1; id2 = id1; s1 = sc; id1 = id; }
                        else if (id != id1 && (sc > s2 || (sc == s2 && id < id2))) { s2 = sc; id2 = id; }
                    }
                } else {
                    for (int i = 0; i < c.vocab; ++i) {
                        const float sc = full_lg[i];
                        if (sc > s1) { s2 = s1; id2 = id1; s1 = sc; id1 = i; }
                        else if (sc > s2) { s2 = sc; id2 = i; }
                    }
                }
                const float r1 = (float)(r_u * p_acc);
                frontier.push_back({u, d_next, id1, cf, r1, {}});
                if (enable_tree && id2 >= 0 && id2 != id1) {
                    const double gap = std::max(0.0, (double)(s1 - s2));
                    const double ratio2 = std::exp(-gap);
                    const double p2 = std::min(1.0 - p_acc, p_acc * ratio2 * 0.85);
                    if (p2 > 0.05)
                        frontier.push_back({u, d_next, id2, (float)std::clamp(p2, 0.01, 0.95), (float)(r_u * p2), {}});
                }
            } else {
                const std::vector<int32_t>* hptr = tok_hist;
                if (samp->penalties() && tok_hist) {
                    branch_hist = *tok_hist;
                    int chain_nodes[8], nc = 0;
                    for (int cur = u; cur > 0; cur = tree.parent[cur]) chain_nodes[nc++] = cur;
                    for (int k = nc - 1; k >= 0; --k) branch_hist.push_back(tree.tok[chain_nodes[k]]);
                    hptr = &branch_hist;
                }
                static const std::vector<int32_t> empty_h;
                SparseDist q1;
                if (N > 0) compute_dist_cand(h_cand + (size_t)(d_next - 1) * N, h_cscore, N, *samp, hptr ? *hptr : empty_h, q1);
                else compute_dist_full(full_lg.data(), c.vocab, *samp, hptr ? *hptr : empty_h, q1);
                if (q1.empty()) return;
                const int32_t y1 = sample_from_dist(q1, *rng);
                frontier.push_back({u, d_next, y1, cf, (float)(r_u * p_acc), q1});
                if (enable_tree && q1.size() >= 2) {
                    SparseDist q2;
                    double z2 = 0.0;
                    for (const auto& kv : q1) if (kv.first != y1) z2 += kv.second;
                    if (z2 > 0.08) {
                        q2.reserve(q1.size() - 1);
                        for (const auto& kv : q1) if (kv.first != y1) q2.push_back({kv.first, kv.second / z2});
                        const int32_t y2 = sample_from_dist(q2, *rng);
                        const double p2 = std::min(1.0 - p_acc, z2 * 0.75);
                        if (p2 > 0.05)
                            frontier.push_back({u, d_next, y2, (float)std::clamp(p2, 0.01, 0.95), (float)(r_u * p2), std::move(q2)});
                    }
                }
            }
        };
        expand(0);
        const int max_nodes = std::min(K + 1, DFLY_BMAX);
        while (tree.M < max_nodes && !frontier.empty()) {
            int best_i = 0;
            for (int i = 1; i < (int)frontier.size(); ++i)
                if (frontier[i].reach > frontier[best_i].reach) best_i = i;
            if (early_cut > 0.f && tree.M > 1 && frontier[best_i].reach < early_cut) {
                ++n_early_exits;
                break;
            }
            Cand chosen = std::move(frontier[best_i]);
            frontier.erase(frontier.begin() + best_i);
            const int idx = tree.M++;
            tree.tok[idx] = chosen.tok;
            tree.parent[idx] = (int8_t)chosen.parent;
            tree.depth[idx] = (uint8_t)chosen.depth;
            node_conf[idx] = chosen.conf;
            node_reach[idx] = chosen.reach;
            if (node_qdist) node_qdist->push_back(std::move(chosen.qdist));
            if (tree.M < max_nodes && chosen.depth < K && (early_cut <= 0.f || chosen.reach >= early_cut))
                expand(idx);
        }
        tree.build_anc();
        return true;
    }

};

}} // namespace hy4::b6
