# Fresh port: trained loop adapter on gfx906

Status: **starting 2026-12-02**. Clean worktree at `/root/gfx-build/portfolio/mi50-strata-loopport`
(branch `gfx906-loopport-fresh`, from unmodified `582b548ee`).

## Why this restart

The earlier attempt patched `verify.cpp` incrementally and produced non-finite logits on the
2-GPU `--layer-split 25` config even with all adapter math off. The authoritative source is
`alesha-pro/Strata@feat/looped-qwen4exp`, cloned read-only at
`/root/gfx-build/portfolio/refs-upstream/alesha-looped`. This port follows it structurally.

## Source map (upstream → this tree)

| Upstream | Local |
|---|---|
| `engine/include/strata/kernels/loop_adapter.hpp` | `include/strata/kernels/loop_adapter.hpp` |
| `engine/src/kernels/cuda/loop_adapter.cu` | `src/kernels/cuda/loop_adapter.cu` (device math: reuse wave64 kernels already at 11/11 parity) |
| `engine/src/core/session.cpp` | `src/core/session.cpp` (per-pass GDN/QSA state slots) |
| `engine/src/core/verify.cpp` | `src/core/verify.cpp` (cyclic itinerary driver) |
| `engine/src/prefill/prefill.cpp` | `src/prefill/prefill.cpp` |
| `engine/src/kernels/cuda/shared_expert.cu` | `src/kernels/cuda/shared_expert.cu` (gate/up/down LoRA) |
| `engine/src/program/generate.cpp` | `src/program/generate.cpp` (`--loop-adapter`, `--loop-passes`, pipeline off) |

## Order of work (each step compiles before the next)

1. **Host logic** — port `LoopAdapter`, `LoopStep`, `LoopVisit`, `build_loop_schedule()`,
   `build_loop_itinerary()`, `loop_extra_gdn_slots()`, `loop_extra_qsa_slots()`, `loop_split_cyclic()`,
   `loop_tap_pass()`. These are pure host code and are the part that was wrong before.
2. **Device math** — port loader + pre-folded gates; reuse the wave64 RMS/low-rank/kernels that passed
   parity 11/11 in the earlier tree, adapted to the pre-folded `b_eff`/`gs_eff`/`gm_eff` contract.
3. **Session state** — per-pass GDN/QSA slots per stage, carved in `session_init`, ordered exactly as
   `build_loop_itinerary()` expects (`F(v) + (p-1)*h + r`).
4. **Decode driver** — replace the hand-patched replay with `LoopVisit` iteration; no manual ring renumbering.
5. **Prefill + shared expert + CLI**.
6. **Gates** — parity, default PPL, adapter PPL, paired tok/s; only then deploy.

## Hard rules

Production service stays on the current healthy binary `2b51f69f9895` until every gate passes.
GPU work only via `lab/gpurun`. No commits/pushes. No `--pipeline-windows` with the adapter.
