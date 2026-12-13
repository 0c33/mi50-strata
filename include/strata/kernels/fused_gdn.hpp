// include/strata/kernels/fused_gdn.hpp - plan v0.3 P3: the gated delta-net step and its output norm in ONE kernel.
//
// The native step (after llama.cpp's gated_delta_net.cu) gives each warp one (head, column) and strides its 32
// lanes over the 128 ROWS of the state, which is stored `[row][head][col]`: every lane's load is 24.5 KB from its
// neighbour's, so each 32 B sector delivers 4 useful bytes - 47.6 us per layer for 6.3 MB of state traffic.  Here a
// block owns one whole head, its 512 threads are (row group of 32, column), and a row's 128 columns are one
// contiguous 512 B load.  With the head in one block, the per-head RMS norm, the norm weight and the sigmoid(z)
// gate of `gdn_out_norm` run in the same kernel.
//
//   S <- g S + k (beta (v - g S^T k))^T      (g = exp(gate[head]), per value head; q/k shared by h_v / h_k heads)
//   o  = (S^T q) / sqrt(128)
//   y  = rmsnorm(o) * gamma * sigmoid(z)
#pragma once

#include <cstdint>

namespace strata::kernels {

/// The 4-tap causal conv + SiLU over all `channels` (history is `[channel][3]`, updated), then the L2 norm of
/// each of the first `qk_heads` 128-channel heads (q then k), eps as the native `l2_norm` (x / sqrt(sum + eps)).
/// One block per 128-channel head; replaces conv_silu + two l2_norm launches.
void fused_gdn_conv_l2(float* history, const float* qkv, const float* conv_w, float* h, int channels, int qk_heads,
                       float eps, void* stream);

/// alpha and beta, both `(h_v, n_embd)` BF16 against the FP32 activation, with their epilogues:
/// gate = softplus(alpha + dt) * ssm_a,  beta = sigmoid(beta).  One warp per row; replaces two MMVF launches and
/// two elementwise kernels.
void fused_gdn_ab(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, void* stream);

void fused_gdn_step_norm(float* state, const float* q, const float* k, const float* v, const float* gate,
                         const float* beta, const float* z, const float* gamma, float eps, float* y, int h_k, int h_v,
                         void* stream);

/// The same step with the SiLU output gate, y = rmsnorm(o) * gamma * silu(z): Qwen3.6-35B-A3B's (qwen35moe) GDN
/// (CUDA / HIP; the SYCL port has no qwen35moe path).
void fused_gdn_step_norm_silu(float* state, const float* q, const float* k, const float* v, const float* gate,
                              const float* beta, const float* z, const float* gamma, float eps, float* y, int h_k,
                              int h_v, void* stream);

#if defined(STRATA_HIP_GFX906)
// ---- Opt-in window-resident GDN state path (STRATA_GDN_WINDOW_STATE=1), gfx906 only -------------------------
// The deployed STRATA_GDN_FUSED_VERIFY kernel already holds the S tile in VGPRs across a window's W tokens, but
// its persistent state is FP32-only and it never writes back.  The functions below use the same wave64 arithmetic
// and add (a) a block-scaled FP16 state representation and (b) a same-launch write-back.  The state is read once
// per call and all W tokens' recurrence runs on the resident tile.  Nothing here is called on the default path:
// with the env unset the existing gdn_step_norm_multi / gdn_verify_fused_multi paths are byte-identical.

/// Read STRATA_GDN_WINDOW_STATE once (nonzero = use the window-resident path).  Declared (and defined) only when
/// STRATA_HIP_GFX906 is set, so callers must guard on that macro exactly as for gdn_verify_fused_multi.
bool gdn_window_state_enabled();

/// Verify half: read state once, run n_tok tokens with the tile resident, write y; leave state untouched.
/// Same buffers, restrictions (S=128, h_k=16, h_v=48, 1<=n_tok<=8, no keep / batch / q8_1) and bitwise math as
/// gdn_verify_fused_multi.  With fp16_state=true, `state` is a __half [S][HV][S] tile followed by float
/// scale[HV][512]; the exact byte layout is documented in engine/src/kernels/cuda/gdn_window_state_gfx906.hip.h.
void gdn_window_state_verify(float* state, const float* h, int conv_channels, const float* gate, const float* beta,
                             const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int n_tok,
                             void* stream, bool fp16_state = false);

/// Commit-all half: read state once, replay n_tok tokens (recurrence only - no q readout or RMSNorm), write the
/// advanced tile back once.  Equivalent to gdn_step_norm_multi's no-output commit when n_tok == n_keep.  Use the
/// existing commit kernel when a state after a prefix (n_keep < n_tok) is needed.
void gdn_window_state_commit(float* state, const float* h, int conv_channels, const float* gate, const float* beta,
                             int h_k, int h_v, int n_tok, void* stream, bool fp16_state = false);

#endif  // STRATA_HIP_GFX906
}  // namespace strata::kernels
