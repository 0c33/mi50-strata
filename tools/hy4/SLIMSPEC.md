# SlimSpec: opt-in INT8 sdot4 / low-rank drafter head (Hy4-Flash DFly2)

Scope: `engine/src/hy4flash/run/hy4_slimspec.hip.h` (new), wired into
`hy4_dfly2.hip.h` only. Nothing else in the engine, no server/terminal changes.
The default path is byte-identical: with `HY4_SLIMSPEC` unset,
`slimspec_cand_score()` launches the original `k_dfly_cand_score` kernel with
the exact original arguments, grid and block, and no extra allocation or log.

## Opt-in switches (environment of the `strata-hy4` process)

| Setting | Effect |
| --- | --- |
| `HY4_SLIMSPEC` unset / `0` / `off` | Default. Original candidate scorer. |
| `HY4_SLIMSPEC=1` or `sdot4` | Score the top-N lm_head candidates with int8 dot4 (`v_dot4_i32_i8` on RDNA, `__dp4a` on NVIDIA) over the existing S8_K packed rows. Per-8 int8 activation quantization. No extra weights. |
| `HY4_SLIMSPEC=2` or `lowrank` | Two dot4 products through an offline factorization U[V,r] @ D[r,3072]. Requires `HY4_SLIMSPEC_FILE` pointing at a sidecar built by `tools/hy4/slimspec_prep.py`. A missing/bad sidecar degrades to `sdot4` with one stderr line. |

## Build (needs ROCm; not runnable in this worktree)

```sh
# from the worktree root, with /opt/rocm (or set ROCM_PATH / HY4_ARCH)
bash tools/hy4/build_hy4_hip_linux.sh
```

## Required gates (run on the MI50 with the real model; NOT run here — no GPU/weights)

The gate harness is already in the engine: `hy4_main.hip.cpp` prints an `[ab]`
line (`--ab N`, `--gen 200`) with plain and dfly2 tok/s, accepted/verify-step,
and the identical-prefix id count (lines 1000-1005).

```sh
# 1) default reference (no env), then each opt-in arm, same prompt ids file,
#    same --spec-k / --spec-rv, interleaved, >= 3 rounds:
strata-hy4 --model Hy4-Flash-SQ-64.strata --engram Hy4-Flash-Engram-Q8.strata \
  --tokens ids.txt --gen 200 --ab 3 --spec-k 7 --spec-rv 256

HY4_SLIMSPEC=sdot4 strata-hy4 ...same args...
HY4_SLIMSPEC=lowrank HY4_SLIMSPEC_FILE=Hy4-SlimSpec-R128.bin strata-hy4 ...same args...
```

Acceptance criteria to report for each opt-in arm:

* **200/200 ids**: `[ab] ... identical prefix 200/200 tokens` on every round
  (any short fall means the draft head changed the greedy continuation and the
  arm must be rejected).
* **acceptance > 1.897**: `[ab] ... accepted/verify-step` (equivalently
  `[spec] ... accepted drafts per step` in `hy4_spec.hip.h`'s `report()`) must
  be strictly greater than 1.897, the baseline recorded for this drafter.
* **tok/s**: the dfly2 tok/s on the `[ab]` line must be at least the default
  arm's under the same conditions; report both plus the speedup field. Cutting
  `T_draft` only pays if the controller does not back off more often.

Also run `--spec-check` once per arm: it recomputes accepted verify rows one
token at a time; `chk_bad` should stay at 0.

## CPU-only evidence produced here

* `g++ -O2 -std=c++17 -o /tmp/slimspec_cpu_ref tools/hy4/slimspec_cpu_ref.cpp && /tmp/slimspec_cpu_ref`
  (128 slots x 512 candidates, random S8_K rows): 128/128 top-1 and top-4
  candidate agreement against the fp16-dot baseline; mean relative score
  error 0.0195 (small absolute differences on near-zero scores). This is a
  numeric model, not a GPU measurement.
* `g++ -std=c++17 -c /tmp/slimspec_syntax.cpp -I engine/src/hy4flash/run`
  with stubbed HIP intrinsics: the new header type-checks. A real HIP build
  was not possible here (no `hipcc`/ROCm, no `cmake`).
