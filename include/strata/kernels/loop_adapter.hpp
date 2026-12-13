// include/strata/kernels/loop_adapter.hpp - host-callable entry points for the opt-in trained loop adapter.
//
// Every function here is a NO-OP returning true when no adapter is loaded (the default path) or when the
// current pass is 0. The device math lives in engine/src/kernels/cuda/loop_adapter_gfx906.hip.h; these wrappers
// own the adapter lookup, tensor-to-device-pointer conversion and pass/remainder slot arithmetic so callers in
// layer.cpp / verify.cpp never touch the loader directly.
#pragma once

#include <cstdint>
#include <string>

namespace strata::kernels {

/// Apply one rank-16 LoRA delta to a projection output (out may alias x_in/out base_y).
/// `suffix` is the adapter module suffix, e.g. "layer.linear_attn.in_proj_qkv" for a core step or
/// "linear_attn.in_proj_qkv" for a coda layer (`layer.` is stripped for coda automatically).
/// `layer` is the GLOBAL engine layer index. n_tokens is normally 1 (decode) but may be >1.
/// Returns true when nothing was queued (no adapter / pass 0 / module absent), false on error.
bool fn_adapter_lora(int64_t layer, int pass, int total_passes, const char* suffix,
                     const float* x, float* base_y, int64_t in_dim, int64_t out_dim, int n_tokens,
                     void* stream, std::string& err);

/// Build the concat scratch cat=[n_tokens,2*hc_hidden] and the anchor RMS for the workspace entry.
bool fn_adapter_entry_norms(const float* prev, const float* anchor, float* cat, float* rms,
                            int n_tokens, void* stream, std::string& err);

/// Apply the trained workspace entry, writing the pass-1 input residual.
bool fn_adapter_workspace_entry(const float* anchor, const float* cat, const float* rms, float* out,
                                int n_tokens, int pass, int total_passes, void* stream, std::string& err);

/// Grouped-RMS scratch for one core step's cross-pass mixer.
bool fn_adapter_mixer_norm(const float* m_prev, float* u, int64_t layer, int n_tokens,
                           void* stream, std::string& err);

/// Apply one core step's cross-pass mixer.
bool fn_adapter_cross_pass_mixer(const float* x, const float* u, float* out, int64_t layer,
                                 int n_tokens, int pass, int total_passes, void* stream, std::string& err);

/// LoopCD-hidden extrapolation using the checkpoint omega. Returns true (no-op) if omega==0.
bool fn_adapter_loopcd(const float* final, const float* ref, float* out, int n_rows, int n,
                       void* stream, std::string& err);

}  // namespace strata::kernels
