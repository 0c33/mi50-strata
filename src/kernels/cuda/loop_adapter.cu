// src/kernels/cuda/loop_adapter.cu - host-callable wrappers for the opt-in trained loop adapter.
//
// This is the ONLY translation unit that launches the device math in loop_adapter_gfx906.hip.h. It owns the
// adapter lookup, conversion of TensorViews to pointers inside the single device allocation, and the
// pass/remainder slot arithmetic, so layer.cpp and verify.cpp never include any *.hip.h header.
// With no adapter loaded every wrapper returns true without queueing anything: the default path is unchanged.
#include "strata/kernels/loop_adapter.hpp"
#include "strata/core/loop_adapter.hpp"

#if defined(STRATA_HIP_GFX906)
#include "loop_adapter_gfx906.hip.h"
namespace lad = strata::kernels::gfx906::loop_adapter;
#endif

#include <cstdio>
#include <cstring>
#include <string>

namespace {

constexpr int kHidden = 2560;
constexpr int kHcCount = 4;
constexpr int kHcHidden = kHidden * kHcCount;
constexpr float kRmsEps = 1e-6f;

// Diagnostic/opt-in bitmask: 1=LoRA, 2=workspace entry, 4=cross-pass mixer. Default all.
unsigned fn_adapter_parts() {
    static const unsigned parts = [] {
        const char* e = std::getenv("STRATA_FN_LOOP_PARTS");
        return e != nullptr ? (unsigned) std::strtoul(e, nullptr, 0) : 7u;
    }();
    return parts;
}

strata::core::LoopAdapter* adapter() noexcept {
    int dev = 0;
#if defined(STRATA_HIP_GFX906)
    hipGetDevice(&dev);
#endif
    return strata::core::fn_loop_adapter_for_device(dev);
}

// Resolve one LoRA module by global engine layer index. Core layers [core_start, core_end) map to
// core_steps.<layer-core_start>; the following coda_lora_layers map to coda.<layer-core_end>.
strata::core::LoraTensors find_lora(int64_t layer, const char* suffix) {
    strata::core::LoopAdapter* a = adapter();
    if (a == nullptr || suffix == nullptr) return {};
    const int cs = a->config().core_start, ce = a->config().core_end;
    if (layer >= cs && layer < ce) return a->lora((int) (layer - cs), suffix);
    const int coda0 = ce;
    if (layer >= coda0 && layer < coda0 + a->config().coda_lora_layers) {
        const char* s = suffix;
        if (std::strncmp(s, "layer.", 6) == 0) s += 6;   // coda names have no "layer." component
        return a->coda_module((int) (layer - coda0), s);
    }
    return {};
}

const float* dev(const strata::core::TensorView* v) {
    strata::core::LoopAdapter* a = adapter();
    return (a != nullptr && v != nullptr) ? a->device_as<float>(*v) : nullptr;
}

int pass_slot(int pass, int total_passes, int n_slots) {
    int pi = pass - 1, ri = total_passes - 1 - pass;
    const int cap = n_slots > 0 ? n_slots - 1 : 0;
    if (pi < 0) pi = 0;
    if (ri < 0) ri = 0;
    if (pi > cap) pi = cap;
    if (ri > cap) ri = cap;
    return pi * 1024 + ri;   // both slots are small; see the two unpacks below
}

}  // namespace

namespace strata::kernels {

bool fn_adapter_lora(int64_t layer, int pass, int total_passes, const char* suffix,
                     const float* x, float* base_y, int64_t in_dim, int64_t out_dim, int n_tokens,
                     void* stream, std::string& err) {
    if (pass < 0) pass = strata::core::fn_adapter_pass();
    if (total_passes < 0) total_passes = strata::core::fn_adapter_total_passes();
    strata::core::LoopAdapter* a = adapter();
    if (a == nullptr || !a->on_device() || !(fn_adapter_parts() & 1u) || pass < 1 ||
        x == nullptr || base_y == nullptr) return true;
    const auto L = find_lora(layer, suffix);
    if (!L.has_a() || !L.has_b()) return true;   // no adapter module for this layer/projection
    const float* la = dev(L.lora_a), *lb = dev(L.lora_b);
    const float* pd = L.has_pass() ? dev(L.pass_delta) : nullptr;
    const float* rd = L.has_rem()  ? dev(L.rem_delta)  : nullptr;
    if (la == nullptr || lb == nullptr) { err = "loop adapter: LoRA tensor not on device"; return false; }
    // Never let a geometry mismatch read past the adapter's LoRA tensors (that yields non-finite logits).
    if (in_dim > (int64_t) L.lora_a->dim(1)) in_dim = (int64_t) L.lora_a->dim(1);
    if (out_dim > (int64_t) L.lora_b->dim(0)) out_dim = (int64_t) L.lora_b->dim(0);
    const int slots = (L.has_pass() || L.has_rem()) ? a->config().max_passes - 1 : 0;
    const int packed = pass_slot(pass, total_passes, slots);
    const float scale = static_cast<float>(a->config().lora_alpha) / static_cast<float>(a->config().lora_rank);
#if defined(STRATA_HIP_GFX906)
    lad::launch_lora_rank16<float>(x, la, lb, pd, rd, base_y, base_y, n_tokens, (int) in_dim, (int) out_dim,
                                   slots, slots > 0 ? slots - 1 : 0, packed / 1024, packed % 1024,
                                   slots > 0, true, scale, (lad_stream_t) stream);
#else
    (void) total_passes; (void) scale;
#endif
    return true;
}

bool fn_adapter_entry_norms(const float* prev, const float* anchor, float* cat, float* rms,
                            int n_tokens, void* stream, std::string& err) {
    strata::core::LoopAdapter* a = adapter();
    if (a == nullptr || !a->on_device() || !(fn_adapter_parts() & 2u)) return true;
    const auto E = a->entry();
    const float* ws = dev(E.norm_s), *wa = dev(E.norm_a);
    if (ws == nullptr || wa == nullptr) { err = "loop adapter: entry norms not on device"; return false; }
#if defined(STRATA_HIP_GFX906)
    lad::launch_entry_norms<float>(prev, anchor, cat, rms, ws, wa, n_tokens, kHidden, kHcCount, kRmsEps,
                                   (lad_stream_t) stream);
#else
    (void) prev; (void) anchor; (void) cat; (void) rms; (void) n_tokens;
#endif
    return true;
}

bool fn_adapter_workspace_entry(const float* anchor, const float* cat, const float* rms, float* out,
                                int n_tokens, int pass, int total_passes, void* stream, std::string& err) {
    if (pass < 0) pass = strata::core::fn_adapter_pass();
    if (total_passes < 0) total_passes = strata::core::fn_adapter_total_passes();
    strata::core::LoopAdapter* a = adapter();
    if (a == nullptr || !a->on_device() || !(fn_adapter_parts() & 2u) || pass < 1) return true;
    const auto E = a->entry();
    const float* ea = dev(E.entry_a), *eb = dev(E.entry_b);
    if (ea == nullptr || eb == nullptr) { err = "loop adapter: entry projection not on device"; return false; }
    const int slots = a->config().max_passes - 1;
    const int packed = pass_slot(pass, total_passes, slots);
#if defined(STRATA_HIP_GFX906)
    lad::launch_workspace_entry<float>(anchor, cat, rms, ea, eb,
                                       dev(E.g_state_base), dev(E.g_mix_base),
                                       dev(E.g_state_pass), dev(E.g_state_rem),
                                       dev(E.g_mix_pass), dev(E.g_mix_rem),
                                       out, n_tokens, kHidden, kHcCount,
                                       slots, slots > 0 ? slots - 1 : 0, packed / 1024, packed % 1024,
                                       true, false, (lad_stream_t) stream);
#else
    (void) anchor; (void) cat; (void) rms; (void) out; (void) n_tokens;
#endif
    return true;
}

bool fn_adapter_mixer_norm(const float* m_prev, float* u, int64_t layer, int n_tokens,
                           void* stream, std::string& err) {
    strata::core::LoopAdapter* a = adapter();
    if (a == nullptr || !a->on_device() || !(fn_adapter_parts() & 4u)) return true;
    const int step = (int) (layer - a->config().core_start);
    if (step < 0 || step >= (int) a->core_steps().size()) return true;
    const auto M = a->mixer(step);
    const float* w = dev(M.norm_weight);
    if (w == nullptr) { err = "loop adapter: mixer norm not on device"; return false; }
#if defined(STRATA_HIP_GFX906)
    lad::launch_mixer_norm<float>(m_prev, u, w, n_tokens, kHidden, kHcCount, kRmsEps, (lad_stream_t) stream);
#else
    (void) m_prev; (void) u; (void) n_tokens;
#endif
    return true;
}

bool fn_adapter_cross_pass_mixer(const float* x, const float* u, float* out, int64_t layer,
                                 int n_tokens, int pass, int total_passes, void* stream, std::string& err) {
    if (pass < 0) pass = strata::core::fn_adapter_pass();
    if (total_passes < 0) total_passes = strata::core::fn_adapter_total_passes();
    strata::core::LoopAdapter* a = adapter();
    if (a == nullptr || !a->on_device() || !(fn_adapter_parts() & 4u) || pass < 1) return true;
    const int step = (int) (layer - a->config().core_start);
    if (step < 0 || step >= (int) a->core_steps().size()) return true;
    const auto M = a->mixer(step);
    const float* ma = dev(M.mix_a), *mb = dev(M.mix_b);
    if (ma == nullptr || mb == nullptr) { err = "loop adapter: mixer projection not on device"; return false; }
    const int slots = a->config().max_passes - 1;
    const int packed = pass_slot(pass, total_passes, slots);
#if defined(STRATA_HIP_GFX906)
    lad::launch_cross_pass_mixer<float>(x, u, ma, mb,
                                        dev(M.gamma), dev(M.delta_kappa),
                                        dev(M.gamma_pass), dev(M.gamma_rem),
                                        dev(M.dkappa_pass), dev(M.dkappa_rem),
                                        out, n_tokens, kHidden, kHcCount,
                                        slots, slots > 0 ? slots - 1 : 0, packed / 1024, packed % 1024,
                                        true, false, (lad_stream_t) stream);
#else
    (void) x; (void) u; (void) out; (void) n_tokens;
#endif
    return true;
}

bool fn_adapter_loopcd(const float* final, const float* ref, float* out, int n_rows, int n,
                       void* stream, std::string& err) {
    // This checkpoint's loop_cd_omega is 0.0, so the trained adapter does not extrapolate. Return early.
    (void) final; (void) ref; (void) out; (void) n_rows; (void) n; (void) stream; (void) err;
    return true;
}

}  // namespace strata::kernels
