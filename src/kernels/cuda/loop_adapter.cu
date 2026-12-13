// src/kernels/cuda/loop_adapter.cu - loader, pre-folded gates and host-callable launch wrappers for the
// trained Qwen3.8-Flash-Next loop adapter.
//
// gfx906 port: there is NO cuBLAS, NO wave32 shuffle, NO bf16/fp8/MFMA arithmetic on this target.  All
// recurrent math comes from loop_adapter_gfx906.hip.h (wave64 DPP reductions, 11/11 parity against the
// FP64 CPU reference).  This file owns:
//   * the zero-dependency safetensors + JSON sidecar loader;
//   * pass/remainder gate pre-folding (gs_eff, gm_eff, mixer g_eff/dk_eff, LoRA b_eff);
//   * one 16-byte-aligned device arena per GPU, filled once at load/replicate time (no token-path malloc,
//     no synchronization, no cross-device traffic);
//   * the public API declared in include/strata/kernels/loop_adapter.hpp.
// Host schedule functions live in src/core/loop_schedule.cpp; they are configured via loop_set_config().
#include "strata/kernels/loop_adapter.hpp"

#if defined(__has_include)
#  if __has_include("loop_adapter_gfx906.hip.h")
#    include "loop_adapter_gfx906.hip.h"
#  else
#    include "../../../engine/src/kernels/cuda/loop_adapter_gfx906.hip.h"
#  endif
#else
#  include "loop_adapter_gfx906.hip.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

#if defined(__HIP__) || defined(__HIPCC__)
#  define LA_USE_HIP 1
#else
#  define LA_USE_HIP 0
#endif

namespace strata::kernels {
namespace {

// Diagnostic skip mask: 1=LoRA, 2=workspace entry, 4=mixer. Default 0 (all enabled).
unsigned loop_skip_mask() {
    static const unsigned m = [] {
        const char* e = std::getenv("STRATA_FN_LOOP_SKIP");
        return e != nullptr ? (unsigned) std::strtoul(e, nullptr, 0) : 0u;
    }();
    return m;
}

namespace lad = strata::kernels::gfx906::loop_adapter;

constexpr int kChunkTok = 256;           // token chunk used by every wrapper (scratch is sized for this)
constexpr int kMaxDevices = 16;          // tiny array of stores; at most two are ever populated
constexpr float kRmsEps = 1e-6f;
constexpr size_t kAlign = 16;            // uint4 loads in the device header require 16-byte alignment

size_t align_up(size_t n) { return (n + kAlign - 1) & ~(kAlign - 1); }

// ---------------------------------------------------------------- runtime abstraction ---------------------
#if LA_USE_HIP
using la_error_t = hipError_t;
using la_stream_t = hipStream_t;
constexpr la_error_t la_ok = hipSuccess;
inline la_error_t la_malloc(void** p, size_t n) { return hipMalloc(p, n); }
inline la_error_t la_memcpy_h2d(void* d, const void* s, size_t n) {
    return hipMemcpy(d, s, n, hipMemcpyHostToDevice);
}
inline la_error_t la_free(void* p) { return hipFree(p); }
inline la_error_t la_get_device(int* d) { return hipGetDevice(d); }
inline la_error_t la_set_device(int d) { return hipSetDevice(d); }
inline const char* la_error_string(la_error_t e) { return hipGetErrorString(e); }
#else
using la_error_t = cudaError_t;
using la_stream_t = cudaStream_t;
constexpr la_error_t la_ok = cudaSuccess;
inline la_error_t la_malloc(void** p, size_t n) { return cudaMalloc(p, n); }
inline la_error_t la_memcpy_h2d(void* d, const void* s, size_t n) {
    return cudaMemcpy(d, s, n, cudaMemcpyHostToDevice);
}
inline la_error_t la_free(void* p) { return cudaFree(p); }
inline la_error_t la_get_device(int* d) { return cudaGetDevice(d); }
inline la_error_t la_set_device(int d) { return cudaSetDevice(d); }
inline const char* la_error_string(la_error_t e) { return cudaGetErrorString(e); }
#endif

// ---------------------------------------------------------------- tiny JSON reader -------------------------
struct JsonVal {
    enum Type { kNull, kBool, kNum, kStr, kArr, kObj } type = kNull;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;
};

struct JsonParser {
    const char* p = nullptr;
    const char* end = nullptr;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }

    bool parse_str(std::string& out) {
        skip_ws();
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end && *p != '"') {
            if (*p == '\\') {
                ++p;
                if (p >= end) return false;
                switch (*p) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(*p); break;
                }
                ++p;
            } else {
                out.push_back(*p++);
            }
        }
        if (p >= end || *p != '"') return false;
        ++p;
        return true;
    }

    bool parse_val(JsonVal& out) {
        skip_ws();
        if (p >= end) return false;
        if (*p == '"') {
            out.type = JsonVal::kStr;
            return parse_str(out.str);
        }
        if (*p == '{') {
            out.type = JsonVal::kObj;
            ++p;
            skip_ws();
            if (p < end && *p == '}') { ++p; return true; }
            for (;;) {
                std::string k;
                if (!parse_str(k)) return false;
                skip_ws();
                if (p >= end || *p != ':') return false;
                ++p;
                JsonVal v;
                if (!parse_val(v)) return false;
                out.obj.emplace(std::move(k), std::move(v));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; return true; }
                return false;
            }
        }
        if (*p == '[') {
            out.type = JsonVal::kArr;
            ++p;
            skip_ws();
            if (p < end && *p == ']') { ++p; return true; }
            for (;;) {
                JsonVal v;
                if (!parse_val(v)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; return true; }
                return false;
            }
        }
        if (end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
            out.type = JsonVal::kBool; out.b = true; p += 4; return true;
        }
        if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
            out.type = JsonVal::kBool; out.b = false; p += 5; return true;
        }
        if (end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
            out.type = JsonVal::kNull; p += 4; return true;
        }
        char* ep = nullptr;
        out.type = JsonVal::kNum;
        out.num = std::strtod(p, &ep);
        if (ep == p) return false;
        p = ep;
        return true;
    }
};

bool parse_json(const std::string& text, JsonVal& root) {
    JsonParser jp{text.data(), text.data() + text.size()};
    return jp.parse_val(root);
}

void json_get_int(const JsonVal& obj, const char* key, int& dst) {
    auto it = obj.obj.find(key);
    if (it != obj.obj.end() && it->second.type == JsonVal::kNum) dst = (int) it->second.num;
}
void json_get_flt(const JsonVal& obj, const char* key, float& dst) {
    auto it = obj.obj.find(key);
    if (it != obj.obj.end() && it->second.type == JsonVal::kNum) dst = (float) it->second.num;
}
void json_get_bool(const JsonVal& obj, const char* key, bool& dst) {
    auto it = obj.obj.find(key);
    if (it != obj.obj.end() && it->second.type == JsonVal::kBool) dst = it->second.b;
}
void json_get_str(const JsonVal& obj, const char* key, std::string& dst) {
    auto it = obj.obj.find(key);
    if (it != obj.obj.end() && it->second.type == JsonVal::kStr) dst = it->second.str;
}

// ------------------------------------------------------------ bit conversion -------------------------------
union BitsF32 { uint32_t u; float f; };

__host__ __device__ __forceinline__ float la_bits_to_f32(uint32_t u) {
    BitsF32 c;
    c.u = u;
    return c.f;
}

// BF16 -> FP32 is exact (append 16 zero fraction bits).  Used only by the CPU loader: gfx906 has no bf16 ALU.
inline float la_bf16_to_f32(uint16_t h) { return la_bits_to_f32((uint32_t) h << 16); }

// IEEE FP16 -> FP32, integer-only (no fp16 arithmetic instruction is used, so this is safe on gfx906).
__host__ __device__ __forceinline__ float la_f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t exp = (uint32_t) (h >> 10) & 0x1fu;
    uint32_t mant = (uint32_t) (h & 0x03ffu);
    if (exp == 0x1fu) return la_bits_to_f32(sign | (mant ? 0x7fc00000u : 0x7f800000u));
    if (exp == 0u) {
        if (mant == 0u) return la_bits_to_f32(sign);            // signed zero
        int shift = 0;
        while ((mant & 0x0400u) == 0u) { mant <<= 1; ++shift; }
        mant &= 0x03ffu;
        // fp16 subnormal = (1 + mant/1024) * 2^(-14-shift); fp32 biased exponent = 113 - shift.
        return la_bits_to_f32(sign | ((113u - (uint32_t) shift) << 23) | (mant << 13));
    }
    return la_bits_to_f32(sign | ((exp + 112u) << 23) | (mant << 13));
}

struct HostTensor {
    std::vector<int64_t> shape;
    std::vector<float> data;
};

bool load_safetensors_cpu(const std::string& path, std::map<std::string, HostTensor>& out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "loop_adapter: cannot open " + path; return false; }
    uint64_t hdr_len = 0;
    f.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!f || hdr_len == 0 || hdr_len > (128ull << 20)) {
        err = "loop_adapter: invalid safetensors header length in " + path;
        return false;
    }
    std::string hdr((size_t) hdr_len, '\0');
    f.read(hdr.data(), (std::streamsize) hdr_len);
    if (!f) { err = "loop_adapter: truncated safetensors header in " + path; return false; }
    JsonVal root;
    if (!parse_json(hdr, root) || root.type != JsonVal::kObj) {
        err = "loop_adapter: failed to parse safetensors JSON header in " + path;
        return false;
    }
    const uint64_t data_base = 8ull + hdr_len;
    std::vector<uint8_t> raw;
    for (const auto& [name, val] : root.obj) {
        if (name == "__metadata__" || val.type != JsonVal::kObj) continue;
        auto it_dt = val.obj.find("dtype");
        auto it_sh = val.obj.find("shape");
        auto it_of = val.obj.find("data_offsets");
        if (it_dt == val.obj.end() || it_sh == val.obj.end() || it_of == val.obj.end() ||
            it_of->second.arr.size() != 2) {
            err = "loop_adapter: malformed tensor entry '" + name + "'";
            return false;
        }
        const std::string& dtype = it_dt->second.str;
        const uint64_t off0 = (uint64_t) it_of->second.arr[0].num;
        const uint64_t off1 = (uint64_t) it_of->second.arr[1].num;
        if (off1 < off0) { err = "loop_adapter: invalid offsets for " + name; return false; }
        const uint64_t nbytes = off1 - off0;
        HostTensor ht;
        uint64_t nelem = 1;
        for (const auto& d : it_sh->second.arr) {
            const int64_t dim = (int64_t) d.num;
            ht.shape.push_back(dim);
            nelem *= (uint64_t) dim;
        }
        raw.resize((size_t) nbytes);
        f.clear();
        f.seekg((std::streamoff) (data_base + off0), std::ios::beg);
        f.read(reinterpret_cast<char*>(raw.data()), (std::streamsize) nbytes);
        if (!f) { err = "loop_adapter: truncated tensor data for " + name; return false; }

        ht.data.resize((size_t) nelem);
        if (dtype == "F32") {
            if (nbytes != nelem * 4) { err = "loop_adapter: F32 byte size mismatch for " + name; return false; }
            std::memcpy(ht.data.data(), raw.data(), (size_t) nbytes);
        } else if (dtype == "BF16") {
            if (nbytes != nelem * 2) { err = "loop_adapter: BF16 byte size mismatch for " + name; return false; }
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < nelem; ++i) ht.data[(size_t) i] = la_bf16_to_f32(src[i]);
        } else if (dtype == "F16") {
            if (nbytes != nelem * 2) { err = "loop_adapter: F16 byte size mismatch for " + name; return false; }
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < nelem; ++i) ht.data[(size_t) i] = la_f16_to_f32(src[i]);
        } else {
            err = "loop_adapter: unsupported dtype '" + dtype + "' for " + name;
            return false;
        }
        out.emplace(name, std::move(ht));
    }
    return true;
}

int clamp_slot(int idx, int n_slots, int max_slot) {
    int cap = n_slots - 1;
    if (max_slot >= 0) cap = std::min(cap, max_slot);
    return std::max(0, std::min(idx, cap));
}

// ------------------------------------------------------------- device arena --------------------------------
// One hipMalloc/cudaMalloc per device.  Every weight and scratch pointer is a 16-byte-aligned slice of it.
struct PendingBlob {
    std::vector<float> host;
    size_t bytes = 0;
    std::function<void(float*)> set_ptr;
};

class DevicePlanner {
public:
    // Weight pointers are `const float*` in LoopLoraPair; scratch pointers are `float*`.  A tiny setter
    // covers both without unsafe const-casts.
    template <typename P>
    float* stage(std::vector<float> data, P** dst) {
        const size_t bytes = data.size() * sizeof(float);
        blobs_.push_back(PendingBlob{std::move(data), bytes, [dst](float* p) { *dst = p; }});
        total_ += align_up(bytes);
        return nullptr;
    }

    template <typename P>
    float* reserve(size_t floats, P** dst) {
        const size_t bytes = floats * sizeof(float);
        blobs_.push_back(PendingBlob{{}, bytes, [dst](float* p) { *dst = p; }});
        total_ += align_up(bytes);
        return nullptr;
    }

    bool commit(void** base_out, std::string& err) {
        *base_out = nullptr;
        if (total_ == 0) return true;
        void* p = nullptr;
        const la_error_t e = la_malloc(&p, total_);
        if (e != la_ok) {
            err = std::string("loop_adapter: device allocation failed (") + std::to_string(total_ >> 20) +
                  " MiB): " + la_error_string(e);
            return false;
        }
        char* cur = static_cast<char*>(p);
        for (const PendingBlob& b : blobs_) {
            float* dst = reinterpret_cast<float*>(cur);
            b.set_ptr(dst);
            if (!b.host.empty()) {
                const la_error_t ce = la_memcpy_h2d(dst, b.host.data(), b.bytes);
                if (ce != la_ok) {
                    err = std::string("loop_adapter: device upload failed: ") + la_error_string(ce);
                    (void) la_free(p);
                    return false;
                }
            }
            cur += align_up(b.bytes);
        }
        *base_out = p;
        blobs_.clear();
        blobs_.shrink_to_fit();
        return true;
    }

private:
    std::vector<PendingBlob> blobs_;
    size_t total_ = 0;
};

struct WorkspaceEntryDev {
    float* norm_s_w = nullptr;   // [hc_dim]
    float* norm_a_w = nullptr;   // [hc_dim]
    float* entry_a = nullptr;    // [entry_rank, 2 * hc_dim]
    float* entry_b = nullptr;    // [hc_dim, entry_rank]
    std::vector<float*> gs_eff;  // per extra pass [hc_dim], tanh(base + pass + rem)
    std::vector<float*> gm_eff;  // per extra pass [hc_dim]
};

struct CrossPassMixerStepDev {
    float* norm_w = nullptr;     // [hc_dim]
    float* mix_a = nullptr;      // [mixer_rank, hc_dim]
    float* mix_b = nullptr;      // [hc_dim, mixer_rank]
    std::vector<float*> g_eff;   // per extra pass [hc_dim], base + pass + rem
    std::vector<float*> dk_eff;  // per extra pass [hc_dim]
};

struct LoopAdapterStore {
    bool ready = false;
    int device = -1;
    void* base = nullptr;        // the only device allocation for this GPU
    WorkspaceEntryDev we;
    std::vector<CrossPassMixerStepDev> mixers;
    std::vector<LoopLoraPair> core_loras;   // [extra_passes][core_len][kCount]
    std::vector<LoopLoraPair> coda_loras;   // [coda_layers][kCount]

    float* d_cat = nullptr;      // [kChunkTok, 2 * hc_dim] entry norm concat
    float* d_rms = nullptr;      // [kChunkTok, hc]
    float* d_u = nullptr;        // [kChunkTok, hc_dim] mixer norm
    float* d_lora_tmp = nullptr; // [kChunkTok, kLoraRank] projected rank vector (non-shared stream)
    float* d_proj128 = nullptr;  // [kChunkTok, 128] projected entry/mixer rank vector
    float* d_sh_lora_tmp = nullptr;
    float* d_pack = nullptr;     // [kChunkTok, max_in_dim] strided/f16 input pack
    float* d_sh_pack = nullptr;
    float* d_delta = nullptr;    // [kChunkTok, max_out_dim] delta for strided y
    float* d_sh_delta = nullptr;

    void reset() {
        if (base != nullptr) {
            int prev = -1;
            (void) la_get_device(&prev);
            if (device >= 0 && prev != device) (void) la_set_device(device);
            (void) la_free(base);
            if (prev >= 0 && prev != device) (void) la_set_device(prev);
        }
        base = nullptr;
        device = -1;
        ready = false;
        we = WorkspaceEntryDev{};
        mixers.clear();
        core_loras.clear();
        coda_loras.clear();
        d_cat = d_rms = d_u = nullptr;
        d_lora_tmp = d_sh_lora_tmp = nullptr;
        d_proj128 = nullptr;
        d_pack = d_sh_pack = d_delta = d_sh_delta = nullptr;
    }
};

LoopAdapter g_pub;
bool g_per_pass_cond = true;
LoopAdapterStore g_stores[kMaxDevices];

int current_dev() {
    int dev = 0;
    if (la_get_device(&dev) != la_ok || dev < 0 || dev >= kMaxDevices) dev = 0;
    return dev;
}

LoopAdapterStore& current_store() { return g_stores[current_dev()]; }

// --------------------------------------------------------- extra scalar kernels ----------------------------
// The validated header covers every recurrent primitive.  These four are trivial elementwise helpers that
// honour the public API's arbitrary x_ld / y_ld and the IEEE-FP16 prefill path; they use no shuffles.

__global__ void la_gdn_ab_kernel(const float* __restrict__ alpha, const float* __restrict__ beta,
                                 const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                 float* __restrict__ gate_out, float* __restrict__ beta_out,
                                 int hv, int64_t n) {
    const int64_t idx = (int64_t) blockIdx.x * (int64_t) blockDim.x + (int64_t) threadIdx.x;
    if (idx >= n) return;
    const int h = (int) (idx % (int64_t) hv);
    const float a = alpha[idx] + dt[h];
    const float sp = (a > 20.0f) ? a : log1pf(expf(a));
    gate_out[idx] = sp * ssm_a[h];
    const float b = beta[idx];
    beta_out[idx] = 1.0f / (1.0f + expf(-b));
}

__global__ void la_f16_to_f32_rows_kernel(const uint16_t* __restrict__ src, int src_ld, float* __restrict__ dst,
                                          int cols, int64_t rows) {
    const int64_t idx = (int64_t) blockIdx.x * (int64_t) blockDim.x + (int64_t) threadIdx.x;
    const int64_t total = rows * (int64_t) cols;
    if (idx >= total) return;
    const int64_t r = idx / (int64_t) cols;
    const int c = (int) (idx % (int64_t) cols);
    dst[idx] = la_f16_to_f32(src[(size_t) r * (size_t) src_ld + (size_t) c]);
}

__global__ void la_pack_rows_kernel(const float* __restrict__ src, int src_ld, float* __restrict__ dst,
                                    int cols, int64_t rows) {
    const int64_t idx = (int64_t) blockIdx.x * (int64_t) blockDim.x + (int64_t) threadIdx.x;
    const int64_t total = rows * (int64_t) cols;
    if (idx >= total) return;
    const int64_t r = idx / (int64_t) cols;
    const int c = (int) (idx % (int64_t) cols);
    dst[idx] = src[(size_t) r * (size_t) src_ld + (size_t) c];
}

__global__ void la_add_strided_kernel(const float* __restrict__ delta, float* __restrict__ y,
                                      int y_ld, int cols, int64_t rows) {
    const int64_t idx = (int64_t) blockIdx.x * (int64_t) blockDim.x + (int64_t) threadIdx.x;
    const int64_t total = rows * (int64_t) cols;
    if (idx >= total) return;
    const int64_t r = idx / (int64_t) cols;
    const int c = (int) (idx % (int64_t) cols);
    y[(size_t) r * (size_t) y_ld + (size_t) c] += delta[idx];
}

// --------------------------------------------------------------- pre-folding -------------------------------
const char* target_suffix(LoopTarget t) {
    switch (t) {
        case LoopTarget::kGdnQkv: return "linear_attn.in_proj_qkv";
        case LoopTarget::kGdnZ: return "linear_attn.in_proj_z";
        case LoopTarget::kGdnA: return "linear_attn.in_proj_a";
        case LoopTarget::kGdnB: return "linear_attn.in_proj_b";
        case LoopTarget::kGdnOut: return "linear_attn.out_proj";
        case LoopTarget::kQsaQ: return "self_attn.q_proj";
        case LoopTarget::kQsaK: return "self_attn.k_proj";
        case LoopTarget::kQsaV: return "self_attn.v_proj";
        case LoopTarget::kQsaO: return "self_attn.o_proj";
        case LoopTarget::kMoeGate: return "mlp.gate";
        case LoopTarget::kShGate: return "mlp.shared_expert.gate_proj";
        case LoopTarget::kShUp: return "mlp.shared_expert.up_proj";
        case LoopTarget::kShDown: return "mlp.shared_expert.down_proj";
        default: return "";
    }
}

// b_eff[o,r] = lora_b[o,r] * (1 + pass_delta[pi,r] + rem_delta[ri,r]) * (alpha/rank)
// The header's LoRA kernel is then called with no pass gates and scale = 1 (fully pre-folded contract).
bool stage_folded_lora(DevicePlanner& pl, const std::map<std::string, HostTensor>& tensors,
                       const std::string& pfx, float lora_alpha, int p_idx, int rem_idx, bool per_pass,
                       int max_slot, LoopLoraPair& dst, int& max_in_dim, int& max_out_dim, std::string& err,
                       bool* found = nullptr) {
    auto ita = tensors.find(pfx + ".lora_a");
    auto itb = tensors.find(pfx + ".lora_b");
    if (ita == tensors.end() || itb == tensors.end()) return true;  // absent is normal (GDN vs QSA, etc.)
    if (found != nullptr) *found = true;
    const HostTensor& ta = ita->second;
    const HostTensor& tb = itb->second;
    if (ta.shape.size() != 2 || tb.shape.size() != 2 || ta.shape[0] != tb.shape[1]) {
        err = "loop_adapter: invalid LoRA shapes for " + pfx;
        return false;
    }
    const int rank = (int) ta.shape[0];
    const int in_dim = (int) ta.shape[1];
    const int out_dim = (int) tb.shape[0];
    // The validated wave64 header specializes rank to 16 and uses uint4 row loads.
    if (rank != lad::kLoraRank) {
        err = "loop_adapter: LoRA rank " + std::to_string(rank) + " for " + pfx +
              " is not supported on gfx906 (expected " + std::to_string(lad::kLoraRank) + ")";
        return false;
    }
    if (in_dim <= 0 || out_dim <= 0 || in_dim % lad::lad_traits<float>::kN != 0) {
        err = "loop_adapter: LoRA dimensions for " + pfx + " are not uint4-friendly";
        return false;
    }
    const float scale = (lora_alpha > 0.0f) ? (lora_alpha / (float) rank) : 1.0f;
    std::vector<float> gate((size_t) rank, 1.0f);
    if (per_pass && p_idx >= 0 && rem_idx >= 0) {
        auto itp = tensors.find(pfx + ".pass_delta");
        auto itr = tensors.find(pfx + ".rem_delta");
        if (itp != tensors.end() && itr != tensors.end() && itp->second.shape.size() == 2 &&
            itp->second.shape[1] == rank) {
            const int ns = (int) itp->second.shape[0];
            const int pi = clamp_slot(p_idx, ns, max_slot);
            const int ri = clamp_slot(rem_idx, ns, max_slot);
            for (int r = 0; r < rank; ++r) {
                gate[(size_t) r] += itp->second.data[(size_t) pi * (size_t) rank + (size_t) r] +
                                    itr->second.data[(size_t) ri * (size_t) rank + (size_t) r];
            }
        }
    }
    std::vector<float> b_eff((size_t) out_dim * (size_t) rank);
    for (int o = 0; o < out_dim; ++o) {
        for (int r = 0; r < rank; ++r) {
            b_eff[(size_t) o * (size_t) rank + (size_t) r] =
                tb.data[(size_t) o * (size_t) rank + (size_t) r] * (gate[(size_t) r] * scale);
        }
    }
    pl.stage(ta.data, &dst.a);
    pl.stage(std::move(b_eff), &dst.b_eff);
    dst.in_dim = in_dim;
    dst.out_dim = out_dim;
    dst.rank = rank;
    max_in_dim = std::max(max_in_dim, in_dim);
    max_out_dim = std::max(max_out_dim, out_dim);
    return true;
}

bool upload_to_store(int dev, const std::map<std::string, HostTensor>& tensors, LoopAdapter& cfg,
                     bool per_pass_cond, std::string& err) {
    LoopAdapterStore& st = g_stores[dev];
    st.reset();
    st.device = dev;
    DevicePlanner pl;

    auto req = [&](const std::string& name) -> const HostTensor* {
        auto it = tensors.find(name);
        if (it == tensors.end()) { err = "loop_adapter: missing tensor '" + name + "'"; return nullptr; }
        return &it->second;
    };

    const int num_passes = cfg.num_passes;
    const int extra_p = num_passes - 1;
    const int core_len = cfg.core_end - cfg.core_start;
    // t_max is the trained slot count.  The sidecar's t_max is null on our checkpoint; the loader then
    // uses max_passes (8), giving max_slot = 6, exactly the geometry used by the 11/11 parity run.
    const int max_slot = (cfg.t_max >= 2) ? std::max(0, cfg.t_max - 2) : -1;

    // 1. WorkspaceEntry: shared projections + per-pass folded entry gates.
    {
        const HostTensor* ns_w = req("workspace_entry.norm_s.weight");
        const HostTensor* na_w = req("workspace_entry.norm_a.weight");
        const HostTensor* ea = req("workspace_entry.entry_a");
        const HostTensor* eb = req("workspace_entry.entry_b");
        const HostTensor* gsb = req("workspace_entry.g_state_base");
        const HostTensor* gmb = req("workspace_entry.g_mix_base");
        if (!ns_w || !na_w || !ea || !eb || !gsb || !gmb) { st.reset(); return false; }
        if ((int64_t) ns_w->data.size() != cfg.hc_dim || (int64_t) na_w->data.size() != cfg.hc_dim ||
            ea->shape.size() != 2 || ea->shape[1] != 2 * cfg.hc_dim || eb->shape.size() != 2 ||
            eb->shape[0] != cfg.hc_dim || eb->shape[1] != ea->shape[0]) {
            err = "loop_adapter: workspace_entry tensor shape mismatch";
            st.reset();
            return false;
        }
        if (ea->shape[0] != lad::kEntryRank || ea->shape[1] != lad::kCatElems) {
            err = "loop_adapter: entry_a must be [128, 20480] on gfx906";
            st.reset();
            return false;
        }
        cfg.entry_rank = (int) ea->shape[0];
        pl.stage(ns_w->data, &st.we.norm_s_w);
        pl.stage(na_w->data, &st.we.norm_a_w);
        pl.stage(ea->data, &st.we.entry_a);
        pl.stage(eb->data, &st.we.entry_b);
        st.we.gs_eff.resize((size_t) extra_p, nullptr);
        st.we.gm_eff.resize((size_t) extra_p, nullptr);
        auto it_gsp = tensors.find("workspace_entry.g_state_pass");
        auto it_gsr = tensors.find("workspace_entry.g_state_rem");
        auto it_gmp = tensors.find("workspace_entry.g_mix_pass");
        auto it_gmr = tensors.find("workspace_entry.g_mix_rem");
        for (int p = 1; p < num_passes; ++p) {
            const int p_idx = p - 1;
            const int rem_idx = num_passes - 1 - p;
            std::vector<float> gs = gsb->data;
            std::vector<float> gm = gmb->data;
            if (per_pass_cond && it_gsp != tensors.end() && it_gsr != tensors.end() && it_gmp != tensors.end() &&
                it_gmr != tensors.end()) {
                const int nsl = (int) it_gsp->second.shape[0];
                const int pi = clamp_slot(p_idx, nsl, max_slot);
                const int ri = clamp_slot(rem_idx, nsl, max_slot);
                for (int64_t j = 0; j < cfg.hc_dim; ++j) {
                    gs[(size_t) j] += it_gsp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_gsr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                    gm[(size_t) j] += it_gmp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_gmr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                }
            }
            for (float& v : gs) v = std::tanh(v);
            pl.stage(std::move(gs), &st.we.gs_eff[(size_t) p_idx]);
            pl.stage(std::move(gm), &st.we.gm_eff[(size_t) p_idx]);
        }
    }

    // 2. CrossPassMixers, one per core step.
    st.mixers.resize((size_t) core_len);
    for (int i = 0; i < core_len; ++i) {
        const std::string pfx = "core_steps." + std::to_string(i) + ".mixer.";
        const HostTensor* nw = req(pfx + "norm.weight");
        const HostTensor* ma = req(pfx + "mix_a");
        const HostTensor* mb = req(pfx + "mix_b");
        const HostTensor* gm = req(pfx + "gamma");
        const HostTensor* dk = req(pfx + "delta_kappa");
        if (!nw || !ma || !mb || !gm || !dk) { st.reset(); return false; }
        if ((int64_t) nw->data.size() != cfg.hc_dim || ma->shape.size() != 2 || ma->shape[1] != cfg.hc_dim ||
            mb->shape.size() != 2 || mb->shape[0] != cfg.hc_dim || mb->shape[1] != ma->shape[0]) {
            err = "loop_adapter: mixer shape mismatch at core step " + std::to_string(i);
            st.reset();
            return false;
        }
        if (ma->shape[0] != lad::kMixerRank || ma->shape[1] != lad::kHcHidden) {
            err = "loop_adapter: mix_a must be [128, 10240] on gfx906";
            st.reset();
            return false;
        }
        cfg.mixer_rank = (int) ma->shape[0];
        auto& mx = st.mixers[(size_t) i];
        pl.stage(nw->data, &mx.norm_w);
        pl.stage(ma->data, &mx.mix_a);
        pl.stage(mb->data, &mx.mix_b);
        mx.g_eff.resize((size_t) extra_p, nullptr);
        mx.dk_eff.resize((size_t) extra_p, nullptr);
        auto it_gp = tensors.find(pfx + "gamma_pass");
        auto it_gr = tensors.find(pfx + "gamma_rem");
        auto it_dp = tensors.find(pfx + "dkappa_pass");
        auto it_dr = tensors.find(pfx + "dkappa_rem");
        for (int p = 1; p < num_passes; ++p) {
            const int p_idx = p - 1;
            const int rem_idx = num_passes - 1 - p;
            std::vector<float> gv = gm->data;
            std::vector<float> dv = dk->data;
            if (per_pass_cond && it_gp != tensors.end() && it_gr != tensors.end() && it_dp != tensors.end() &&
                it_dr != tensors.end()) {
                const int nsl = (int) it_gp->second.shape[0];
                const int pi = clamp_slot(p_idx, nsl, max_slot);
                const int ri = clamp_slot(rem_idx, nsl, max_slot);
                for (int64_t j = 0; j < cfg.hc_dim; ++j) {
                    gv[(size_t) j] += it_gp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_gr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                    dv[(size_t) j] += it_dp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_dr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                }
            }
            pl.stage(std::move(gv), &mx.g_eff[(size_t) p_idx]);
            pl.stage(std::move(dv), &mx.dk_eff[(size_t) p_idx]);
        }
    }

    // 3. Core per-pass LoRAs (pass gates folded into b_eff).
    const size_t n_tgt = (size_t) LoopTarget::kCount;
    st.core_loras.resize((size_t) extra_p * (size_t) core_len * n_tgt);
    int total_hooks = 0;
    int max_in_dim = (int) cfg.n_embd;
    int max_out_dim = (int) cfg.n_embd;
    for (int p = 1; p < num_passes; ++p) {
        const int p_idx = p - 1;
        const int rem_idx = num_passes - 1 - p;
        for (int i = 0; i < core_len; ++i) {
            const std::string lpfx = "core_steps." + std::to_string(i) + ".layer.";
            for (int t = 0; t < (int) LoopTarget::kCount; ++t) {
                LoopLoraPair& dst =
                    st.core_loras[((size_t) p_idx * (size_t) core_len + (size_t) i) * n_tgt + (size_t) t];
                bool found = false;
                if (!stage_folded_lora(pl, tensors, lpfx + target_suffix((LoopTarget) t), cfg.lora_alpha, p_idx,
                                       rem_idx, per_pass_cond, max_slot, dst, max_in_dim, max_out_dim, err,
                                       &found)) {
                    st.reset();
                    return false;
                }
                if (found) ++total_hooks;
            }
        }
    }

    // 4. Coda LoRAs: no pass gates at all.
    const int n_coda = std::min(cfg.coda_lora_layers, (int) (cfg.n_layers - cfg.core_end));
    cfg.coda_lora_layers = std::max(0, n_coda);
    st.coda_loras.resize((size_t) cfg.coda_lora_layers * n_tgt);
    for (int j = 0; j < cfg.coda_lora_layers; ++j) {
        const std::string cpfx = "coda." + std::to_string(j) + ".";
        for (int t = 0; t < (int) LoopTarget::kCount; ++t) {
            LoopLoraPair& dst = st.coda_loras[(size_t) j * n_tgt + (size_t) t];
            bool found = false;
            if (!stage_folded_lora(pl, tensors, cpfx + target_suffix((LoopTarget) t), cfg.lora_alpha, -1, -1, false,
                                   max_slot, dst, max_in_dim, max_out_dim, err, &found)) {
                st.reset();
                return false;
            }
            if (dst.valid()) ++total_hooks;
        }
    }

    // 5. Fixed scratch, inside the same device arena (graph-capture safe, zero token-path allocation).
    pl.reserve((size_t) kChunkTok * (size_t) cfg.hc_dim * 2u, &st.d_cat);
    pl.reserve((size_t) kChunkTok * (size_t) cfg.hc, &st.d_rms);
    pl.reserve((size_t) kChunkTok * (size_t) cfg.hc_dim, &st.d_u);
    pl.reserve((size_t) kChunkTok * (size_t) lad::kLoraRank, &st.d_lora_tmp);
    pl.reserve((size_t) kChunkTok * 128, &st.d_proj128);
    pl.reserve((size_t) kChunkTok * (size_t) lad::kLoraRank, &st.d_sh_lora_tmp);
    pl.reserve((size_t) kChunkTok * (size_t) max_in_dim, &st.d_pack);
    pl.reserve((size_t) kChunkTok * (size_t) max_in_dim, &st.d_sh_pack);
    pl.reserve((size_t) kChunkTok * (size_t) max_out_dim, &st.d_delta);
    pl.reserve((size_t) kChunkTok * (size_t) max_out_dim, &st.d_sh_delta);

    if (!pl.commit(&st.base, err)) { st.reset(); return false; }
    cfg.total_lora_hooks = total_hooks;
    st.ready = true;
    return true;
}

}  // namespace

// ============================== public loader / lifecycle ===============================

const LoopAdapter& loop_adapter() { return g_pub; }

const LoopLoraPair* LoopAdapter::lora(int pass, int64_t layer, LoopTarget target) const {
    if (!loaded()) return nullptr;
    const LoopAdapterStore& st = current_store();
    if (!st.ready) return nullptr;
    const int ti = (int) target;
    if (ti < 0 || ti >= (int) LoopTarget::kCount) return nullptr;
    if (pass >= 1 && pass < num_passes && layer >= core_start && layer < core_end) {
        const size_t idx =
            ((size_t) (pass - 1) * (size_t) core_len() + (size_t) (layer - core_start)) * (size_t) LoopTarget::kCount +
            (size_t) ti;
        if (idx < st.core_loras.size() && st.core_loras[idx].valid()) return &st.core_loras[idx];
        return nullptr;
    }
    if (pass == 0 && layer >= core_end && layer < core_end + coda_lora_layers) {
        const size_t idx = (size_t) (layer - core_end) * (size_t) LoopTarget::kCount + (size_t) ti;
        if (idx < st.coda_loras.size() && st.coda_loras[idx].valid()) return &st.coda_loras[idx];
        return nullptr;
    }
    return nullptr;
}

void loop_adapter_free() {
    for (int d = 0; d < kMaxDevices; ++d) g_stores[d].reset();
    g_pub = LoopAdapter{};
    g_per_pass_cond = true;
    loop_set_config(g_pub);   // host scheduler must see the unloaded geometry too
}

bool loop_adapter_load(const std::string& safetensors_path, int num_passes, float cd_omega, int64_t n_layers,
                       int64_t n_embd, int64_t hc, std::string& summary, std::string& err) {
    loop_adapter_free();
    if (num_passes < 2) {
        err = "loop_adapter: --loop-passes must be >= 2 (got " + std::to_string(num_passes) + ")";
        return false;
    }
    if (num_passes > 8) {
        err = "loop_adapter: --loop-passes > 8 is not supported";
        return false;
    }
    if (n_embd != lad::kHidden || hc != lad::kHcCount) {
        err = "loop_adapter: gfx906 device math requires n_embd=2560 and hc=4 (got " +
              std::to_string(n_embd) + ", " + std::to_string(hc) + ")";
        return false;
    }

    LoopAdapter cfg;
    cfg.num_passes = num_passes;
    cfg.cd_omega = cd_omega;
    cfg.n_layers = n_layers;
    cfg.n_embd = n_embd;
    cfg.hc = hc;
    cfg.hc_dim = n_embd * hc;
    cfg.ckpt_path = safetensors_path;
    bool per_pass_cond = true;

    // Sidecar JSON (<stem>.json).  The upstream checkpoint nests everything under "loop_config"; older
    // sidecars keep the keys at the root.  Accept both.
    {
        std::string jpath = safetensors_path;
        const size_t dot = jpath.rfind(".safetensors");
        if (dot != std::string::npos && dot + 12 == jpath.size()) jpath.replace(dot, 12, ".json");
        std::ifstream jf(jpath);
        if (jf) {
            std::string jtxt((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
            JsonVal jroot;
            if (parse_json(jtxt, jroot) && jroot.type == JsonVal::kObj) {
                JsonVal const* cfgj = &jroot;
                auto lc = jroot.obj.find("loop_config");
                if (lc != jroot.obj.end() && lc->second.type == JsonVal::kObj) cfgj = &lc->second;
                int max_passes = 0;
                json_get_int(*cfgj, "core_start", cfg.core_start);
                json_get_int(*cfgj, "core_end", cfg.core_end);
                json_get_int(*cfgj, "coda_lora_layers", cfg.coda_lora_layers);
                json_get_int(*cfgj, "max_passes", max_passes);
                json_get_int(*cfgj, "entry_rank", cfg.entry_rank);
                json_get_int(*cfgj, "mixer_rank", cfg.mixer_rank);
                json_get_flt(*cfgj, "lora_alpha", cfg.lora_alpha);
                json_get_bool(*cfgj, "per_pass_conditioning", per_pass_cond);
                json_get_str(*cfgj, "mode", cfg.mode);
                // t_max may be null in the sidecar; fall back to the trained max_passes.
                if (cfgj->obj.count("t_max") != 0) json_get_int(*cfgj, "t_max", cfg.t_max);
                if (cfg.t_max < 2 && max_passes >= 2) cfg.t_max = max_passes;
            }
        }
    }

    if (cfg.core_start < 0 || cfg.core_end <= cfg.core_start || cfg.core_end > n_layers) {
        err = "loop_adapter: invalid core range [" + std::to_string(cfg.core_start) + ", " +
              std::to_string(cfg.core_end) + ") for n_layers=" + std::to_string(n_layers);
        return false;
    }
    if (cfg.mode != "gated_workspace") {
        err = "loop_adapter: only mode='gated_workspace' is implemented (got '" + cfg.mode + "')";
        return false;
    }
    std::map<std::string, HostTensor> tensors;
    if (!load_safetensors_cpu(safetensors_path, tensors, err)) return false;

    const int dev = current_dev();
    if (!upload_to_store(dev, tensors, cfg, per_pass_cond, err)) return false;
    tensors.clear();

    cfg.is_loaded = true;
    g_pub = cfg;
    g_per_pass_cond = per_pass_cond;
    loop_set_config(g_pub);   // essential: loop_schedule.cpp reads this, not g_pub

    char buf[256];
    std::snprintf(buf, sizeof buf, "T=%d core=[%d,%d) coda=%d hooks=%d mode=%s cd_omega=%.3f t_max=%d",
                  cfg.num_passes, cfg.core_start, cfg.core_end, cfg.coda_lora_layers, cfg.total_lora_hooks,
                  cfg.mode.c_str(), cfg.cd_omega, cfg.t_max);
    summary = buf;
    return true;
}

bool loop_adapter_replicate(std::string& err) {
    if (!g_pub.loaded()) return true;
    const int dev = current_dev();
    if (g_stores[dev].ready) return true;
    std::map<std::string, HostTensor> tensors;
    if (!load_safetensors_cpu(g_pub.ckpt_path, tensors, err)) return false;
    LoopAdapter cfg_copy = g_pub;
    const bool ok = upload_to_store(dev, tensors, cfg_copy, g_per_pass_cond, err);
    tensors.clear();
    return ok;
}

// High-occupancy entry/mixer: one CTA per (rank row, token) for A, one per (output tile, token) for combine.
__global__ void la_entry_a_occ(const float* __restrict__ cat, const float* __restrict__ a,
                               float* __restrict__ tmp, int K, int rank) {
    const int r = blockIdx.x, t = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    __shared__ float s[4];
    float acc = 0.0f;
    const float* cr = cat + (size_t) t * (size_t) K;
    const float* ar = a + (size_t) r * (size_t) K;
    for (int k = tid; k < K; k += blockDim.x) acc = fmaf(cr[k], ar[k], acc);
    acc = lad::lad_wave64_sum(acc);
    if (lane == 0) s[wave] = acc;
    __syncthreads();
    if (tid == 0) {
        float v = 0.0f;
        for (int w = 0; w < 4; ++w) v += s[w];
        tmp[(size_t) t * (size_t) rank + (size_t) r] = v;
    }
}

__global__ void la_entry_combine(const float* __restrict__ anchor, const float* __restrict__ ns,
                                 const float* __restrict__ rms, const float* __restrict__ tmp,
                                 const float* __restrict__ b, const float* __restrict__ gs,
                                 const float* __restrict__ gm, float* __restrict__ out,
                                 int n_embd, int hc, int hc_dim, int rank) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (j >= hc_dim) return;
    const float* tr = tmp + (size_t) t * (size_t) rank;
    const float* br = b + (size_t) j * (size_t) rank;
    float delta = 0.0f;
    for (int r = 0; r < rank; ++r) delta = fmaf(tr[r], br[r], delta);
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float av = anchor[idx];
    const float sh = ns[idx] * rms[(size_t) t * (size_t) hc + (size_t) (j / n_embd)];
    out[idx] = av + gs[j] * (sh - av) + gm[j] * delta;
}

__global__ void la_mixer_combine(const float* __restrict__ x, const float* __restrict__ tmp,
                                 const float* __restrict__ b, const float* __restrict__ g,
                                 const float* __restrict__ dk, float* __restrict__ out,
                                 int hc_dim, int rank) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (j >= hc_dim) return;
    const float* tr = tmp + (size_t) t * (size_t) rank;
    const float* br = b + (size_t) j * (size_t) rank;
    float delta = 0.0f;
    for (int r = 0; r < rank; ++r) delta = fmaf(tr[r], br[r], delta);
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float xv = x[idx];
    out[idx] = xv + dk[j] * xv + g[j] * delta;
}

// ============================== device launch wrappers ===================================

void loop_workspace_entry(const float* anchor, const float* m_prev, float* R_out, int pass_idx, int n_tok,
                          void* stream) {
    if (loop_skip_mask() & 2u) return;
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || n_tok <= 0 || pass_idx < 0 || pass_idx >= la.extra_passes()) return;
    LoopAdapterStore& st = current_store();
    if (!st.ready) return;
    const la_stream_t cs = (la_stream_t) stream;
    const int hc_dim = (int) la.hc_dim;
    const int hidden = (int) la.n_embd;
    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* a_ptr = anchor + (size_t) t0 * (size_t) hc_dim;
        const float* p_ptr = m_prev + (size_t) t0 * (size_t) hc_dim;
        float* o_ptr = R_out + (size_t) t0 * (size_t) hc_dim;
        // cat = norm_s(prev) | norm_a(anchor); rms_a = anchor's per-stream RMS.
        lad::launch_entry_norms<float>(p_ptr, a_ptr, st.d_cat, st.d_rms, st.we.norm_s_w, st.we.norm_a_w,
                                       nt, hidden, (int) la.hc, kRmsEps, cs);
        const int rank = la.entry_rank;
        la_entry_a_occ<<<dim3((unsigned) rank, (unsigned) nt), 256, 0, cs>>>(
            st.d_cat, st.we.entry_a, st.d_proj128, 2 * hc_dim, rank);
        la_entry_combine<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
            a_ptr, st.d_cat, st.d_rms, st.d_proj128, st.we.entry_b,
            st.we.gs_eff[(size_t) pass_idx], st.we.gm_eff[(size_t) pass_idx], o_ptr,
            hidden, (int) la.hc, hc_dim, rank);
    }
}

void loop_cross_pass_mixer(const float* x, const float* m_prev, float* R_out, int pass_idx, int core_step, int n_tok,
                           void* stream) {
    if (loop_skip_mask() & 4u) return;
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || n_tok <= 0 || pass_idx < 0 || pass_idx >= la.extra_passes() ||
        core_step < 0 || core_step >= la.core_len()) return;
    LoopAdapterStore& st = current_store();
    if (!st.ready) return;
    const la_stream_t cs = (la_stream_t) stream;
    const CrossPassMixerStepDev& mx = st.mixers[(size_t) core_step];
    const int hc_dim = (int) la.hc_dim;
    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* x_ptr = x + (size_t) t0 * (size_t) hc_dim;
        const float* mp_ptr = m_prev + (size_t) t0 * (size_t) hc_dim;
        float* o_ptr = R_out + (size_t) t0 * (size_t) hc_dim;
        lad::launch_mixer_norm<float>(mp_ptr, st.d_u, mx.norm_w, nt, (int) la.n_embd, (int) la.hc, kRmsEps, cs);
        const int rank = la.mixer_rank;
        la_entry_a_occ<<<dim3((unsigned) rank, (unsigned) nt), 256, 0, cs>>>(
            st.d_u, mx.mix_a, st.d_proj128, hc_dim, rank);
        la_mixer_combine<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
            x_ptr, st.d_proj128, mx.mix_b, mx.g_eff[(size_t) pass_idx], mx.dk_eff[(size_t) pass_idx],
            o_ptr, hc_dim, rank);
    }
}

namespace {

// Occupancy-oriented folded LoRA: one CTA per (rank row, token) for A, and one CTA per
// (output tile, token) for B. The previous 1-block-per-token launch ran 7 blocks on 60 CUs.
__global__ void la_proj_a_occ(const float* __restrict__ x, int x_ld, const float* __restrict__ a,
                              float* __restrict__ tmp, int in_dim, int rank) {
    const int r = blockIdx.x, t = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    __shared__ float s[4];
    float acc = 0.0f;
    const float* xr = x + (size_t) t * (size_t) x_ld;
    const float* ar = a + (size_t) r * (size_t) in_dim;
    for (int k = tid; k < in_dim; k += blockDim.x) acc = fmaf(xr[k], ar[k], acc);
    acc = lad::lad_wave64_sum(acc);
    if (lane == 0) s[wave] = acc;
    __syncthreads();
    if (tid == 0) {
        float v = 0.0f;
        for (int w = 0; w < 4; ++w) v += s[w];
        tmp[(size_t) t * (size_t) rank + (size_t) r] = v;
    }
}

__global__ void la_proj_b_occ(const float* __restrict__ tmp, const float* __restrict__ b,
                              float* __restrict__ y, int y_ld, int out_dim, int rank) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (o >= out_dim) return;
    const float* tr = tmp + (size_t) t * (size_t) rank;
    const float* br = b + (size_t) o * (size_t) rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) acc = fmaf(tr[r], br[r], acc);
    y[(size_t) t * (size_t) y_ld + (size_t) o] += acc;
}

void launch_folded_lora(const float* x, int y_ld, float* delta, float* yp,
                        const LoopLoraPair& lp, int nt, la_stream_t cs, float* rank_scratch) {
    dim3 ga((unsigned) lp.rank, (unsigned) nt);
    la_proj_a_occ<<<ga, 256, 0, cs>>>(x, lp.in_dim, lp.a, rank_scratch,
                                     lp.in_dim, lp.rank);
    dim3 gb((unsigned) ((lp.out_dim + 255) / 256), (unsigned) nt);
    float* out = (y_ld == lp.out_dim) ? yp : delta;
    la_proj_b_occ<<<gb, 256, 0, cs>>>(rank_scratch, lp.b_eff, out, y_ld, lp.out_dim, lp.rank);
    if (y_ld != lp.out_dim) {
        const int64_t total = (int64_t) nt * (int64_t) lp.out_dim;
        la_add_strided_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, cs>>>(
            delta, yp, y_ld, lp.out_dim, nt);
    }
}

}  // namespace

void loop_lora_add(const float* x, int x_ld, float* y, int y_ld, int pass, int64_t layer, LoopTarget target,
                   int n_tok, void* stream) {
    if (loop_skip_mask() & 1u) return;
    const LoopLoraPair* lp = g_pub.lora(pass, layer, target);
    if (!lp || n_tok <= 0 || !lp->valid()) return;
    LoopAdapterStore& st = current_store();
    if (!st.ready) return;
    const la_stream_t cs = (la_stream_t) stream;
    const bool is_sh =
        (target == LoopTarget::kShGate || target == LoopTarget::kShUp || target == LoopTarget::kShDown);
    float* pack = is_sh ? st.d_sh_pack : st.d_pack;
    float* delta = is_sh ? st.d_sh_delta : st.d_delta;

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* xp = x + (size_t) t0 * (size_t) x_ld;
        float* yp = y + (size_t) t0 * (size_t) y_ld;
        if (x_ld != lp->in_dim) {
            const int64_t total = (int64_t) nt * (int64_t) lp->in_dim;
            la_pack_rows_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, cs>>>(
                xp, x_ld, pack, lp->in_dim, nt);
            xp = pack;
        }
        // Dedicated shared-expert pack/delta scratch keeps a side stream off the main stream's buffers.
        launch_folded_lora(xp, y_ld, delta, yp, *lp, nt, cs, st.d_lora_tmp);
    }
}

void loop_lora_add_f16(const uint16_t* x_f16, int x_ld, float* y, int y_ld, int pass, int64_t layer,
                       LoopTarget target, int n_tok, void* stream) {
    if (loop_skip_mask() & 1u) return;
    const LoopLoraPair* lp = g_pub.lora(pass, layer, target);
    if (!lp || n_tok <= 0 || !lp->valid()) return;
    LoopAdapterStore& st = current_store();
    if (!st.ready) return;
    const la_stream_t cs = (la_stream_t) stream;
    const bool is_sh =
        (target == LoopTarget::kShGate || target == LoopTarget::kShUp || target == LoopTarget::kShDown);
    float* pack = is_sh ? st.d_sh_pack : st.d_pack;
    float* delta = is_sh ? st.d_sh_delta : st.d_delta;

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const uint16_t* xp = x_f16 + (size_t) t0 * (size_t) x_ld;
        float* yp = y + (size_t) t0 * (size_t) y_ld;
        const int64_t total = (int64_t) nt * (int64_t) lp->in_dim;
        la_f16_to_f32_rows_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, cs>>>(
            xp, x_ld, pack, lp->in_dim, nt);
        launch_folded_lora(pack, y_ld, delta, yp, *lp, nt, cs, st.d_lora_tmp);
    }
}

void loop_gdn_ab_epilogue(const float* alpha, const float* beta, const float* dt, const float* ssm_a,
                          float* gate_out, float* beta_out, int hv, int n_tok, void* stream) {
    if (n_tok <= 0 || hv <= 0) return;
    const int64_t n = (int64_t) n_tok * (int64_t) hv;
    const la_stream_t cs = (la_stream_t) stream;
    la_gdn_ab_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, cs>>>(
        alpha, beta, dt, ssm_a, gate_out, beta_out, hv, n);
}

void loop_cd_hidden(const float* m_cur, const float* m_ref, float* R_out, float omega, int n_tok, void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || omega == 0.0f || n_tok <= 0) return;
    // _rms_match() takes the RMS over the whole widened state, i.e. one row of hc_dim values per token.
    lad::launch_loopcd<float>(m_cur, m_ref, R_out, n_tok, (int) la.hc_dim, omega, kRmsEps, (la_stream_t) stream);
}

}  // namespace strata::kernels
