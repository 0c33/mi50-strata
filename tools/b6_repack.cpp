// b6_repack.cpp - host-only BF16 -> Strata S_K repacker for the B6 drafter.
//
// This is a C++ port of tools/squant/codecs.py:encode_sk / _compute_scales /
// _pack_header (no torch, no GPU, no numpy).  It reads the safetensors header
// of AngelSlim/Hy4-flash-DFly2-B6, encodes the 75 BF16 tensors into exact
// .strata v1.0 S_K super-block bytes (6 B header + payload per 256 weights),
// copies the 13 F32 tensors unchanged, and writes a compact B6SK container
// (engine/src/hy4flash/run/b6_sk_format.h) that the drafter loader can map.
//
// Float semantics match numpy: float32 arithmetic throughout, nearest-even
// rounding (std::nearbyint), and numpy's 8-accumulator pairwise sum for the
// 64-element MSE reductions.  No -ffast-math (gates assume IEEE).
//
// Build:  g++ -O3 -std=c++17 -pthread -o tools/b6_repack tools/b6_repack.cpp
// Run:    tools/b6_repack model.safetensors model.b6sk [--only SUBSTR] [--threads N]
//
// Verification is built in: each encoded tensor is decoded with the same
// formula the engine uses (skgemm.hip.h:sk_dequant / sk_eff) and the max
// absolute error and SQNR vs the original BF16->FP32 values are printed.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "../engine/src/hy4flash/run/b6_sk_format.h"
#include "../engine/src/hy4flash/run/hy4_json.h"

namespace {

constexpr int QK_S = 256, SUB_G = 64, NUM_SUB = 4;

// ---- exact FP16 conversions (round to nearest, ties to even) ---------------
uint16_t f32_to_f16_rn(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    const uint32_t m = x & 0x7FFFFFu;
    if (e >= 31) return (uint16_t)(sign | 0x7C00u | (m ? 0x200u : 0u));
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        const uint32_t mm = m | 0x800000u;
        const int sh = 14 - e;                 // 4..14
        uint32_t t = mm >> sh;
        const uint32_t rem = mm & ((1u << sh) - 1u), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (t & 1u))) ++t;
        return (uint16_t)(sign | t);
    }
    uint32_t t = ((uint32_t)e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (t & 1u))) ++t;
    return (uint16_t)(sign | (uint16_t)t);
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu, m = h & 0x03FFu;
    if (e == 0) {
        float v = (float)m * (1.0f / 16777216.0f);  // m * 2^-24, exact
        return (h & 0x8000u) ? -v : v;
    }
    if (e == 31) {
        if (m) return NAN;
        return (h & 0x8000u) ? -INFINITY : INFINITY;
    }
    const uint32_t bits = sign | ((e + 127u - 15u) << 23) | (m << 13);
    float v;
    std::memcpy(&v, &bits, 4);
    return v;
}

float bf16_to_f32(uint16_t b) {
    const uint32_t bits = (uint32_t)b << 16;
    float v;
    std::memcpy(&v, &bits, 4);
    return v;
}

// numpy's pairwise summation for a contiguous 64-element float32 reduction.
// (Used by np.mean((w - q*s)**2, axis=2) in codecs.py:_compute_scales.)
float pairwise_sum64(const float* a) {
    float r[8];
    for (int j = 0; j < 8; ++j) r[j] = a[j];
    for (int i = 8; i < 64; i += 8)
        for (int j = 0; j < 8; ++j) r[j] += a[i + j];
    return ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
}

struct Code {
    int bits;
    float max_q;       // 7.5 / 15.5 / ... or 127 for S8
    bool half_int;
    int levels;
    std::vector<float> grid;
};

Code code_of(int fmt) {
    Code c;
    c.bits = fmt;
    c.half_int = (fmt != 8);
    if (fmt == 8) { c.max_q = 127.0f; c.levels = 255; c.grid = {1.0f}; return c; }
    c.levels = 1 << fmt;
    c.max_q = (float)(c.levels - 1) * 0.5f;
    if (fmt == 2) c.grid = {0.48f, 0.56f, 0.64f, 0.72f, 0.80f, 0.88f, 1.0f};
    else if (fmt == 3) c.grid = {0.64f, 0.72f, 0.80f, 0.88f, 0.94f, 1.0f};
    else if (fmt == 4) c.grid = {0.78f, 0.86f, 0.93f, 1.0f};
    else c.grid = {0.90f, 0.96f, 1.0f};
    return c;
}

inline float quantize(float w, float inv, const Code& c) {
    if (c.half_int) {
        const float x = std::floor(w * inv + c.max_q + 0.5f);
        return std::min((float)(c.levels - 1), std::max(0.0f, x)) - c.max_q;
    }
    const float x = std::nearbyint(w * inv);
    return std::min(c.max_q, std::max(-c.max_q, x));
}

// Encode one 256-weight super-block into a .strata v1.0 S_K block.
void encode_sb(const float* w, int fmt, const Code& c, uint8_t* out) {
    float amax[NUM_SUB], best_clip[NUM_SUB];
    for (int g = 0; g < NUM_SUB; ++g) {
        float a = 0.0f;
        for (int k = 0; k < SUB_G; ++k) a = std::max(a, std::fabs(w[g * SUB_G + k]));
        amax[g] = a;
        float best_err = INFINITY;
        for (float r : c.grid) {
            const float cand = a * r;
            const float s = cand > 0.0f ? cand / c.max_q : 1.0f;
            const float inv = cand > 0.0f ? c.max_q / cand : 0.0f;
            float errs[SUB_G];
            for (int k = 0; k < SUB_G; ++k) {
                const float q = quantize(w[g * SUB_G + k], inv, c);
                const float d = w[g * SUB_G + k] - q * s;
                errs[k] = d * d;
            }
            const float err = pairwise_sum64(errs) * 0.015625f;  // /64
            if (err < best_err) { best_err = err; best_clip[g] = cand; }
        }
    }
    float amax_sb = 0.0f;
    for (int g = 0; g < NUM_SUB; ++g) amax_sb = std::max(amax_sb, best_clip[g]);
    const uint16_t Dh = f32_to_f16_rn(amax_sb / c.max_q);
    out[0] = (uint8_t)Dh; out[1] = (uint8_t)(Dh >> 8);
    const float D_eff = f16_to_f32(Dh);
    const float denom = amax_sb > 0.0f ? amax_sb : 1.0f;
    float eff[NUM_SUB];
    for (int g = 0; g < NUM_SUB; ++g) {
        int32_t u = (int32_t)std::nearbyint(best_clip[g] / denom * 255.0f);
        u = std::min(255, std::max(0, u));
        if (best_clip[g] > 0.0f && u == 0) u = 1;
        out[2 + g] = (uint8_t)u;
        eff[g] = D_eff * ((float)u / 255.0f);  // np: u / 255.0
    }
    uint8_t q[QK_S];
    for (int k = 0; k < QK_S; ++k) {
        const float inv = eff[k >> 6] > 0.0f ? 1.0f / eff[k >> 6] : 0.0f;
        if (c.half_int) {
            const float x = std::floor(w[k] * inv + c.max_q + 0.5f);
            q[k] = (uint8_t)std::min(c.levels - 1, std::max(0, (int)x));
        } else {
            const int x = (int)std::nearbyint(w[k] * inv);
            q[k] = (uint8_t)(int8_t)std::min(127, std::max(-127, x));
        }
    }
    uint8_t* pl = out + 6;
    if (c.bits == 2) {
        for (int j = 0; j < 64; ++j)
            pl[j] = q[4 * j] | (q[4 * j + 1] << 2) | (q[4 * j + 2] << 4) | (q[4 * j + 3] << 6);
    } else if (c.bits == 3) {
        for (int j = 0; j < 64; ++j)
            pl[j] = (q[4 * j] & 3) | ((q[4 * j + 1] & 3) << 2) | ((q[4 * j + 2] & 3) << 4) | ((q[4 * j + 3] & 3) << 6);
        for (int j = 0; j < 32; ++j) {
            uint8_t b = 0;
            for (int t = 0; t < 8; ++t) b |= ((q[8 * j + t] >> 2) & 1u) << t;
            pl[64 + j] = b;
        }
    } else if (c.bits == 4) {
        for (int j = 0; j < 128; ++j) pl[j] = (q[2 * j] & 15) | ((q[2 * j + 1] & 15) << 4);
    } else if (c.bits == 5) {
        for (int j = 0; j < 128; ++j) pl[j] = (q[2 * j] & 15) | ((q[2 * j + 1] & 15) << 4);
        for (int j = 0; j < 32; ++j) {
            uint8_t b = 0;
            for (int t = 0; t < 8; ++t) b |= ((q[8 * j + t] >> 4) & 1u) << t;
            pl[128 + j] = b;
        }
    } else if (c.bits == 6) {
        for (int j = 0; j < 128; ++j) pl[j] = (q[2 * j] & 15) | ((q[2 * j + 1] & 15) << 4);
        for (int j = 0; j < 64; ++j)
            pl[128 + j] = ((q[4 * j] >> 4) & 3) | (((q[4 * j + 1] >> 4) & 3) << 2) |
                          (((q[4 * j + 2] >> 4) & 3) << 4) | (((q[4 * j + 3] >> 4) & 3) << 6);
    } else {  // S8
        for (int k = 0; k < 256; ++k) pl[k] = q[k];
    }
}

// Decode exactly like skgemm.hip.h (sk_dequant / sk_eff) for the verifier.
float decode_w(const uint8_t* blk, int i, int fmt) {
    const float D = f16_to_f32((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
    const float eff = D * ((float)blk[2 + (i >> 6)] * (1.0f / 255.0f));
    int q;
    const uint8_t* pl = blk + 6;
    if (fmt == 2) q = (pl[i >> 2] >> (2 * (i & 3))) & 3;
    else if (fmt == 3) q = ((pl[i >> 2] >> (2 * (i & 3))) & 3) | (((pl[64 + (i >> 3)] >> (i & 7)) & 1) << 2);
    else if (fmt == 4) q = (pl[i >> 1] >> ((i & 1) * 4)) & 15;
    else if (fmt == 5) q = ((pl[i >> 1] >> ((i & 1) * 4)) & 15) | (((pl[128 + (i >> 3)] >> (i & 7)) & 1) << 4);
    else if (fmt == 6) q = ((pl[i >> 1] >> ((i & 1) * 4)) & 15) | (((pl[128 + (i >> 2)] >> (2 * (i & 3))) & 3) << 4);
    else q = (int)((uint8_t)(pl[i] ^ 0x80u));
    return ((float)q - (fmt == 8 ? 128.0f : (float)((1 << fmt) - 1) * 0.5f)) * eff;
}

struct Desc {
    std::string name;
    int fmt = 0;                  // SKF_*, or SKF_F32
    bool bf16_src = false;        // F32 payload converted from BF16 (1-D norms / gates)
    std::vector<int64_t> shape;
    uint64_t ne = 0, off = 0, nbytes = 0;
};

int fmt_for(const std::string& name, const std::vector<int64_t>& shape) {
    // The drafter's norm/gate vectors are consumed by FP32 kernel arguments
    // (k_rms_rows, k_dfly_fuse, ...), so 1-D BF16 tensors are widened to F32
    // on load; they are tiny (< 0.02 MB) compared with the projections.
    if (shape.size() == 1) return hy4::b6::SKF_F32;
    // gfx906 lean expert kernels (skmoe.hip.h row_dot_sw<MT,true>) compile
    // only S2/S3/S4: the routed-expert MoE tensors must be S4_K.
    if (name.find(".mlp.experts.gate_up_proj") != std::string::npos ||
        name.find(".mlp.experts.down_proj") != std::string::npos) return hy4::b6::SKF_S4;
    return hy4::b6::SKF_S5;  // dense path: linear_h_multi supports S5_K
}

}  // namespace

int main(int argc, char** argv) {
    const char* in = nullptr;
    const char* outp = nullptr;
    std::string only;
    int nth = 8;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--only" && i + 1 < argc) only = argv[++i];
        else if (a == "--threads" && i + 1 < argc) nth = std::atoi(argv[++i]);
        else if (!in) in = argv[i];
        else if (!outp) outp = argv[i];
        else { std::fprintf(stderr, "usage: b6_repack IN OUT [--only SUBSTR] [--threads N]\n"); return 2; }
    }
    if (!in || !outp) { std::fprintf(stderr, "usage: b6_repack IN OUT [--only SUBSTR] [--threads N]\n"); return 2; }
    nth = std::max(1, std::min(32, nth));

    FILE* f = std::fopen(in, "rb");
    if (!f) { std::perror(in); return 1; }
    uint64_t hlen = 0;
    if (std::fread(&hlen, 1, 8, f) != 8 || hlen == 0 || hlen > (1u << 26)) {
        std::fprintf(stderr, "bad safetensors header\n"); return 1;
    }
    std::vector<char> hb((size_t)hlen + 1, 0);
    if (std::fread(hb.data(), 1, (size_t)hlen, f) != hlen) { std::fprintf(stderr, "short header\n"); return 1; }
    hy4::JVal hdr;
    try { hdr = hy4::JsonParser(hb.data(), (size_t)hlen).parse(); }
    catch (const std::exception& e) { std::fprintf(stderr, "json: %s\n", e.what()); return 1; }

    std::vector<Desc> ds;
    uint64_t maxbytes = 0, f32bytes = 0;
    for (const auto& kv : hdr.o) {
        if (kv.first == "__metadata__") continue;
        if (!only.empty() && kv.first.find(only) == std::string::npos) continue;
        const auto& d = kv.second;
        Desc t;
        t.name = kv.first;
        const std::string dt = d.at("dtype").str();
        for (size_t j = 0; j < d.at("shape").size(); ++j) t.shape.push_back(d.at("shape")[j].i());
        if (dt == "F32") t.fmt = hy4::b6::SKF_F32;
        else if (dt == "BF16") { t.fmt = fmt_for(t.name, t.shape); t.bf16_src = (t.fmt == hy4::b6::SKF_F32); }
        else { std::fprintf(stderr, "unsupported dtype %s for %s\n", dt.c_str(), t.name.c_str()); return 1; }
        t.ne = 1;
        for (int64_t x : t.shape) t.ne *= (uint64_t)x;
        const auto& offs = d.at("data_offsets");
        t.off = (uint64_t)offs[0].i();
        const uint64_t raw = (uint64_t)offs[1].i() - t.off;
        const uint64_t want = t.ne * (dt == "F32" ? 4u : 2u);
        if (raw != want) { std::fprintf(stderr, "%s: raw %llu != want %llu\n", t.name.c_str(), (unsigned long long)raw, (unsigned long long)want); return 1; }
        if (t.fmt == hy4::b6::SKF_F32) { t.nbytes = raw; f32bytes += raw; }
        else {
            if (t.ne % QK_S) { std::fprintf(stderr, "%s: ne %llu not a multiple of 256\n", t.name.c_str(), (unsigned long long)t.ne); return 1; }
            t.nbytes = (t.ne / QK_S) * (uint64_t)hy4::b6::sk_sb_bytes(t.fmt);
        }
        maxbytes = std::max(maxbytes, t.nbytes);
        ds.push_back(std::move(t));
    }
    if (ds.empty()) { std::fprintf(stderr, "no tensors selected\n"); return 1; }
    const size_t n_f32 = (size_t)std::count_if(ds.begin(), ds.end(),
                            [](const Desc& d){ return d.fmt == hy4::b6::SKF_F32; });
    std::printf("[repack] %zu tensors (%zu BF16 -> S_K, %zu F32), max tensor %.1f MB\n",
                ds.size(), ds.size() - n_f32, n_f32, maxbytes / 1e6);

    const uint64_t table_bytes = (uint64_t)ds.size() * sizeof(hy4::b6::SkTensor);
    hy4::b6::SkFileHeader fh;
    std::memset(&fh, 0, sizeof(fh));
    std::memcpy(fh.magic, "B6SKv1\0\0", 8);
    fh.version = hy4::b6::B6SK_VERSION;
    fh.count = (uint32_t)ds.size();
    const uint64_t off0 = (sizeof(fh) + table_bytes + 63) & ~63ull;
    fh.data_off = off0;

    FILE* g = std::fopen(outp, "wb");
    if (!g) { std::perror(outp); return 1; }
    if (std::fwrite(&fh, sizeof(fh), 1, g) != 1) { std::perror("write header"); return 1; }

    std::vector<hy4::b6::SkTensor> tab(ds.size());
    uint64_t cur = 0, total_sk = 0, total_f32 = 0;
    std::vector<uint8_t> payload;
    std::vector<uint16_t> bf;
    for (size_t ti = 0; ti < ds.size(); ++ti) {
        Desc& t = ds[ti];
        auto& st = tab[ti];
        std::memset(&st, 0, sizeof(st));
        std::snprintf(st.name, sizeof(st.name), "%s", t.name.c_str());
        st.fmt = (uint8_t)t.fmt;
        st.ndim = (uint8_t)std::min<size_t>(4, t.shape.size());
        for (int j = 0; j < st.ndim; ++j) st.dims[j] = t.shape[j];
        st.off = cur;
        st.nbytes = t.nbytes;
        cur += t.nbytes;
        if (t.fmt == hy4::b6::SKF_F32) total_f32 += t.nbytes; else total_sk += t.nbytes;
    }
    if (std::fwrite(tab.data(), sizeof(hy4::b6::SkTensor), tab.size(), g) != tab.size()) { std::perror("write table"); return 1; }
    const uint64_t pad = off0 - (sizeof(fh) + table_bytes);
    if (pad) { std::vector<uint8_t> z((size_t)pad, 0); std::fwrite(z.data(), 1, (size_t)pad, g); }

    for (size_t ti = 0; ti < ds.size(); ++ti) {
        Desc& t = ds[ti];
        if (std::fseek(g, (long)(off0 + tab[ti].off), SEEK_SET)) { std::perror("fseek"); return 1; }
        if (std::fseek(f, (long)(8 + hlen + t.off), SEEK_SET)) { std::perror("fseek in"); return 1; }
        if (t.fmt == hy4::b6::SKF_F32) {
            std::vector<float> raw((size_t)t.ne);
            if (t.bf16_src) {
                std::vector<uint16_t> bb((size_t)t.ne);
                if (std::fread(bb.data(), 2, bb.size(), f) != bb.size()) { std::fprintf(stderr, "short BF16 %s\n", t.name.c_str()); return 1; }
                for (size_t j = 0; j < bb.size(); ++j) raw[j] = bf16_to_f32(bb[j]);
            } else {
                if (std::fread(raw.data(), 4, raw.size(), f) != raw.size()) { std::fprintf(stderr, "short F32 %s\n", t.name.c_str()); return 1; }
            }
            if (std::fwrite(raw.data(), 4, raw.size(), g) != raw.size()) { std::perror("write F32"); return 1; }
            std::printf("[repack] %-56s F32   %8.2f MB %s\n", t.name.c_str(), t.nbytes / 1e6, t.bf16_src ? "(bf16->f32)" : "");
            continue;
        }
        const Code c = code_of(t.fmt);
        const size_t nsb = (size_t)(t.ne / QK_S);
        const size_t sbb = (size_t)hy4::b6::sk_sb_bytes(t.fmt);
        payload.resize(nsb * sbb);
        bf.resize((size_t)t.ne);
        if (std::fread(bf.data(), 2, (size_t)t.ne, f) != (size_t)t.ne) { std::fprintf(stderr, "short BF16 %s\n", t.name.c_str()); return 1; }
        std::vector<std::thread> ts;
        for (int th = 0; th < nth; ++th) {
            const size_t a = nsb * (size_t)th / nth, b = nsb * (size_t)(th + 1) / nth;
            ts.emplace_back([&, a, b] {
                std::vector<float> lw(QK_S);
                for (size_t s = a; s < b; ++s) {
                    for (int k = 0; k < QK_S; ++k) lw[k] = bf16_to_f32(bf[s * QK_S + k]);
                    encode_sb(lw.data(), t.fmt, c, payload.data() + s * sbb);
                }
            });
        }
        for (auto& th : ts) th.join();
        if (std::fwrite(payload.data(), 1, payload.size(), g) != payload.size()) { std::perror("write S_K"); return 1; }

        // Round-trip check against the engine's decoder (sample 256 blocks).
        double se = 0, mx = 0, sw = 0;
        const size_t stride = std::max<size_t>(1, nsb / 256);
        for (size_t s = 0; s < nsb; s += stride) {
            const uint8_t* blk = payload.data() + s * sbb;
            for (int k = 0; k < QK_S; ++k) {
                const float orig = bf16_to_f32(bf[s * QK_S + k]);
                const float err = decode_w(blk, k, t.fmt) - orig;
                se += (double)err * err; sw += (double)orig * orig;
                mx = std::max(mx, std::fabs((double)err));
            }
        }
        std::printf("[repack] %-56s S%d_K %8.2f MB  maxerr %.5f sqnr %.1f dB\n",
                    t.name.c_str(), t.fmt, t.nbytes / 1e6, mx,
                    sw > 0 ? 10.0 * std::log10(sw / std::max(se, 1e-30)) : 0.0);
    }
    std::fclose(g);
    std::fclose(f);
    std::printf("[repack] wrote %s: %.2f MB S_K + %.2f MB F32\n", outp, total_sk / 1e6, total_f32 / 1e6);
    return 0;
}
