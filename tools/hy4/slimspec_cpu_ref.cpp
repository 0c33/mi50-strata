// slimspec_cpu_ref.cpp - CPU-only numeric reference for the opt-in SlimSpec
// INT8 sdot4 drafter-head kernel (no GPU, no HIP, no model weights needed).
//
// Models one S8_K lm_head candidate scoring exactly as the two HIP kernels do:
//   baseline (k_dfly_cand_score): dequantized int8 weights x fp16 hidden, packed
//                                 fdot2 products accumulated in fp32;
//   sdot4    (k_slimspec_sdot4_score): per-8 int8 activation quantization and
//                                 hardware int8 dot4 (exact integer products).
// Prints the score error and the top-1/top-4 agreement over many candidates.
// Build: g++ -O2 -std=c++17 -o /tmp/slimspec_cpu_ref tools/hy4/slimspec_cpu_ref.cpp
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static uint16_t f2h(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int e = (int)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = x & 0x7FFFFFu;
    if (e <= 0) return (uint16_t)sign;
    if (e >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t h = sign | ((uint32_t)e << 10) | (m >> 13);
    uint32_t rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return (uint16_t)h;
}
static float h2f(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    int e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    if (e == 0) return m ? (sign ? -std::ldexp((float)m, -24) : std::ldexp((float)m, -24)) : (sign ? -0.f : 0.f);
    if (e == 31) return sign ? -INFINITY : INFINITY;
    uint32_t x = sign | ((uint32_t)(e - 15 + 127) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}
static int32_t dot4(uint32_t a, uint32_t b) {
    int32_t s = 0;
    for (int i = 0; i < 4; ++i)
        s += (int32_t)(int8_t)((a >> (8 * i)) & 0xFFu) * (int32_t)(int8_t)((b >> (8 * i)) & 0xFFu);
    return s;
}
static int32_t q8(float x, float inv) {
    float y = x * inv;
    int32_t q = y >= 0.f ? (int32_t)(y + 0.5f) : -(int32_t)(-y + 0.5f);
    return q > 127 ? 127 : (q < -127 ? -127 : q);
}

struct Row { std::vector<uint8_t> b; };
static std::vector<uint8_t> make_row(std::mt19937& rng, std::vector<float>& exact_w, std::vector<float>& eff) {
    std::normal_distribution<float> ns(0.f, 0.05f);
    std::uniform_int_distribution<int> us(96, 192);
    std::uniform_int_distribution<int> ws(-127, 127);
    std::vector<uint8_t> out(12 * 262);
    exact_w.resize(3072);
    eff.resize(1024);
    for (int sb = 0; sb < 12; ++sb) {
        const float hs = ns(rng);
        const uint16_t hb = f2h(hs);
        out[sb * 262] = (uint8_t)(hb & 0xFF);
        out[sb * 262 + 1] = (uint8_t)(hb >> 8);
        for (int s = 0; s < 4; ++s) out[sb * 262 + 2 + s] = (uint8_t)us(rng);
        for (int lane = 0; lane < 32; ++lane) {
            const float sc = (float)out[sb * 262 + 2 + (lane >> 3)] / 255.f;
            eff[sb * 32 + lane] = h2f(hb) * sc;
            for (int t = 0; t < 8; ++t) {
                const int32_t w = ws(rng);
                out[sb * 262 + 6 + 8 * lane + t] = (uint8_t)(int8_t)w;
                exact_w[sb * 256 + lane * 8 + t] = (float)w;
            }
        }
    }
    return out;
}

// baseline: fp16 product rounding (fdot2) + fp32 lane accumulation
static float score_baseline(const std::vector<uint8_t>& row, const std::vector<float>& eff, const uint16_t* h) {
    float acc = 0.f;
    for (int sb = 0; sb < 12; ++sb) {
        const uint8_t* blk = &row[sb * 262];
        for (int lane = 0; lane < 32; ++lane) {
            float p = 0.f;
            for (int t = 0; t < 8; ++t) {
                const int32_t w = (int32_t)(int8_t)blk[6 + 8 * lane + t];
                p += h2f(f2h((float)w * h2f(h[sb * 256 + lane * 8 + t])));
            }
            acc += eff[sb * 32 + lane] * p;
        }
    }
    return acc;
}
// opt-in: per-8 int8 activation quantization + integer dot4
static float score_sdot4(const std::vector<uint8_t>& row, const std::vector<float>& eff, const uint16_t* h) {
    uint32_t qw[768];
    float qs[384];
    for (int i = 0; i < 384; ++i) {
        float f[8], amax = 0.f;
        for (int t = 0; t < 8; ++t) { f[t] = h2f(h[i * 8 + t]); amax = std::fmax(amax, std::fabs(f[t])); }
        const float inv = amax > 0.f ? 127.f / amax : 0.f;
        uint32_t w0 = 0, w1 = 0;
        for (int t = 0; t < 4; ++t) {
            w0 |= (uint32_t)(uint8_t)q8(f[t], inv) << (8 * t);
            w1 |= (uint32_t)(uint8_t)q8(f[t + 4], inv) << (8 * t);
        }
        qw[2 * i] = w0; qw[2 * i + 1] = w1;
        qs[i] = amax > 0.f ? amax / 127.f : 1.f / 127.f;
    }
    float acc = 0.f;
    for (int sb = 0; sb < 12; ++sb) {
        const uint8_t* blk = &row[sb * 262];
        for (int lane = 0; lane < 32; ++lane) {
            uint32_t d0, d1;
            std::memcpy(&d0, blk + 6 + 8 * lane, 4);
            std::memcpy(&d1, blk + 6 + 8 * lane + 4, 4);
            const int qi = 2 * (sb * 32 + lane);
            const int32_t di = dot4(d0, qw[qi]) + dot4(d1, qw[qi + 1]);
            acc += eff[sb * 32 + lane] * qs[sb * 32 + lane] * (float)di;
        }
    }
    return acc;
}

int main() {
    std::mt19937 rng(20261201);
    std::normal_distribution<float> hn(0.f, 1.f);
    const int N = 512;                     // candidate ids per drafted slot (rv=256..1024)
    std::vector<uint16_t> h(3072);
    for (auto& v : h) v = f2h(hn(rng));

    double max_rel = 0, sum_rel = 0;
    int top1 = 0, top4 = 0;
    for (int c = 0; c < 128; ++c) {        // 128 drafted slots x N candidates
        std::vector<float> ew, eff;
        std::vector<uint8_t> row = make_row(rng, ew, eff);
        std::vector<float> sb(N), ss(N);
        for (int i = 0; i < N; ++i) {
            // distinct candidate rows: perturb the scale bytes of this row
            std::vector<uint8_t> r = row;
            const float mul = 0.5f + (float)((i * 37 + c) % 100) / 100.f;
            for (int sb2 = 0; sb2 < 12; ++sb2) {
                const uint16_t hb = (uint16_t)(r[sb2 * 262] | (r[sb2 * 262 + 1] << 8));
                const uint16_t hm = f2h(h2f(hb) * mul);
                r[sb2 * 262] = (uint8_t)(hm & 0xFF);
                r[sb2 * 262 + 1] = (uint8_t)(hm >> 8);
            }
            std::vector<float> eff2(1024);
            for (int sb2 = 0; sb2 < 12; ++sb2) {
                const uint16_t hb = (uint16_t)(r[sb2 * 262] | (r[sb2 * 262 + 1] << 8));
                for (int lane = 0; lane < 32; ++lane) eff2[sb2 * 32 + lane] = h2f(hb) * (float)r[sb2 * 262 + 2 + (lane >> 3)] / 255.f;
            }
            sb[i] = score_baseline(r, eff2, h.data());
            ss[i] = score_sdot4(r, eff2, h.data());
            const float denom = std::fmax(1.f, std::fabs(sb[i]));
            const float rel = std::fabs(ss[i] - sb[i]) / denom;
            max_rel = std::fmax(max_rel, rel);
            sum_rel += rel;
        }
        int ib = 0, is = 0;
        for (int i = 1; i < N; ++i) {
            if (sb[i] > sb[ib]) ib = i;
            if (ss[i] > ss[is]) is = i;
        }
        top1 += (ib == is);
        // top-4 set overlap
        std::vector<int> a(4, -1), b(4, -1);
        for (int i = 0; i < N; ++i) {
            for (int k = 0; k < 4; ++k) {
                if (a[k] < 0 || sb[i] > sb[a[k]]) {
                    for (int j = 3; j > k; --j) a[j] = a[j - 1];
                    a[k] = i;
                    break;
                }
            }
            for (int k = 0; k < 4; ++k) {
                if (b[k] < 0 || ss[i] > ss[b[k]]) {
                    for (int j = 3; j > k; --j) b[j] = b[j - 1];
                    b[k] = i;
                    break;
                }
            }
        }
        int overlap = 0;
        for (int x = 0; x < 4; ++x) for (int y = 0; y < 4; ++y) overlap |= (a[x] == b[y]);
        top4 += overlap;
    }
    printf("sdot4 CPU reference: 128 slots x %d candidates, hidden [3072]\n", N);
    printf("score rel error vs fp16-dot baseline: mean %.5f, max %.5f\n", sum_rel / (128.0 * N), max_rel);
    printf("candidate top-1 agreement: %d/128 (%.2f%%), top-4 set overlap: %d/128 (%.2f%%)\n",
           top1, 100.0 * top1 / 128, top4, 100.0 * top4 / 128);
    return 0;
}
