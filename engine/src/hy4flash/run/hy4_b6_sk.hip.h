// hy4_b6_sk.hip.h - loader for a repacked B6 S_K container (tools/b6_repack.cpp).
//
// The container holds the 88 B6 drafter tensors as S4_K (gfx906 lean MoE),
// S5_K (dense projections) or F32 (norms / gates).  One device allocation,
// no per-tensor hipMalloc.  Builds LinMulti descriptors directly from the
// device pointers so the engine's linear_h_multi path can consume them.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#include "b6_sk_format.h"
#include "skfast.hip.h"  // FMT_*, LinMulti, linear_multi_build

namespace hy4 { namespace b6sk {

class Loader {
public:
    int dev = 1;
    hipStream_t st = nullptr;
    void* d_blob = nullptr;
    size_t nbytes = 0;
    std::unordered_map<std::string, const uint8_t*> ptr;
    std::unordered_map<std::string, int> fmts;

    bool load(const char* path, int device, std::string& err) {
        dev = device;
        FILE* f = std::fopen(path, "rb");
        if (!f) { err = "cannot open B6 S_K container"; return false; }
        hy4::b6::SkFileHeader fh;
        if (std::fread(&fh, sizeof(fh), 1, f) != 1 || std::memcmp(fh.magic, "B6SKv1\0\0", 8) ||
            fh.version != hy4::b6::B6SK_VERSION || fh.count == 0 || fh.count > 256) {
            err = "bad B6SK header"; std::fclose(f); return false;
        }
        std::vector<hy4::b6::SkTensor> tab(fh.count);
        if (std::fread(tab.data(), sizeof(hy4::b6::SkTensor), tab.size(), f) != tab.size()) {
            err = "short B6SK table"; std::fclose(f); return false;
        }
        nbytes = 0;
        for (const auto& t : tab) {
            if (!hy4::b6::sk_sb_bytes(t.fmt) && t.fmt != hy4::b6::SKF_F32) {
                err = "unsupported B6SK format"; std::fclose(f); return false;
            }
            nbytes = std::max(nbytes, (size_t)(t.off + t.nbytes));
        }
        if (hipSetDevice(dev) != hipSuccess) { err = "hipSetDevice failed"; std::fclose(f); return false; }
        size_t b6_fr = 0, b6_tot = 0;
        hipMemGetInfo(&b6_fr, &b6_tot);
        if (hipMalloc(&d_blob, nbytes) != hipSuccess || hipStreamCreate(&st) != hipSuccess) {
            err = "B6SK VRAM allocation failed: dev=" + std::to_string(dev) + " want=" + std::to_string(nbytes) +
                  " free=" + std::to_string(b6_fr) + " total=" + std::to_string(b6_tot);
            std::fclose(f); return false;
        }
        if (std::fseek(f, (long)fh.data_off, SEEK_SET)) { err = "B6SK seek failed"; std::fclose(f); return false; }
        for (const auto& t : tab) {
            if (std::fseek(f, (long)(fh.data_off + t.off), SEEK_SET)) { err = "B6SK tensor seek failed"; std::fclose(f); return false; }
            std::vector<uint8_t> raw((size_t)t.nbytes);
            if (std::fread(raw.data(), 1, raw.size(), f) != raw.size()) { err = "short B6SK tensor"; std::fclose(f); return false; }
            if (hipMemcpyAsync((uint8_t*)d_blob + t.off, raw.data(), raw.size(), hipMemcpyHostToDevice, st) != hipSuccess) {
                err = "B6SK H2D failed"; std::fclose(f); return false;
            }
            std::string name(t.name);
            ptr[name] = (const uint8_t*)d_blob + t.off;
            fmts[name] = t.fmt;
        }
        if (hipStreamSynchronize(st) != hipSuccess) { err = "B6SK sync failed"; std::fclose(f); return false; }
        std::fclose(f);
        size_t sk = 0, f32 = 0;
        for (const auto& t : tab) {
            if (t.fmt == hy4::b6::SKF_F32) f32 += t.nbytes; else sk += t.nbytes;
        }
        std::printf("[b6sk] %u tensors on GPU%d: %.2f MB S_K + %.2f MB F32\n",
                    fh.count, dev, sk / 1e6, f32 / 1e6);
        return true;
    }

    const uint8_t* w(const char* name) const {
        auto it = ptr.find(name);
        return it == ptr.end() ? nullptr : it->second;
    }
    const float* f(const char* name) const { return (const float*)w(name); }
    int fmt(const char* name) const {
        auto it = fmts.find(name);
        return it == fmts.end() ? 0 : it->second;
    }

    // Build a fused projection descriptor from S_K tensors.  `names` are
    // contiguous S_K weights with the same K; outputs Y[i] get N[i] rows.
    LinMulti build(int K, int n, const char** names, float** Y, int* N, std::string& err) const {
        std::vector<const void*> W(n);
        int fmt0 = 0;
        for (int i = 0; i < n; ++i) {
            W[i] = w(names[i]);
            const int fi = fmt(names[i]);
            if (!W[i] || !hy4::b6::sk_sb_bytes(fi)) { err = "missing S_K tensor"; return LinMulti{}; }
            if (i == 0) fmt0 = fi;
            else if (fi != fmt0) { err = "mixed S_K formats"; return LinMulti{}; }
        }
        return linear_multi_build(fmt0, K, n, W.data(), Y, N);
    }

    void destroy() {
        if (st) hipStreamDestroy(st);
        if (d_blob) hipFree(d_blob);
        st = nullptr; d_blob = nullptr; ptr.clear(); fmts.clear();
    }
};

}} // namespace hy4::b6sk
