# Hy4 gfx906 prefill 182.8 -> 500 tok/s: patch status and precise plans

Branch `gfx906-hy4-0223`, 2026-12-01. No deploy, no GPU run, no commit in this worktree.
This note records what was changed, what was deliberately **not** scaffolded, and the exact gates.

## 1. Strict NUMA node-1 + 2 MiB hugepages — implemented (guarded, default off)

New host-only helper: `hy4_numa1_hugepage.h`.
Env switch `HY4_NUMA1_STRICT`: `0`/unset = off (release path byte-identical), `1` = best effort
(try real `MAP_HUGETLB | MAP_HUGE_2MB`, then 2 MiB-aligned 4 KiB map with `MADV_HUGEPAGE`;
try `mbind(MPOL_BIND, node 1, MPOL_MF_STRICT | MPOL_MF_MOVE)`); `2` = require both the hugepages
and a successful strict bind, else fail the allocation.

Call sites:
* `hy4_cpu_experts.cpp:1600` `alloc_arena()` — host-resident expert tensors. The switch is ignored
  (with a printed warning) when `HY4_NUMA0_GB` splits the arena across nodes; the existing two-node
  first-touch path is kept. `mlock` is skipped only for hugetlb-backed pages.
* `hy4_graph.hip.h:790` prefill staging-ring allocation — the pinned PCIe "bounce" ring is instead
  `mmap`ed on node 1 with 2 MiB pages and `hipHostRegister`ed for DMA. Best effort falls back to
  the existing `hipHostMalloc` ring; `2` disables prefill streaming if the register/bind fails.
  `pf_bounce_free()` (`hy4_graph.hip.h:575`) is used both on allocation rollback and in both
  `~Runner()` bodies, so the registered mappings are released correctly.

Verification added: `engine/tests/hy4flash/hy4_numa1_hugepage_test.cpp`, wired next to
`hy4_uma_pool_test` in `engine/CMakeLists.txt:446-448`. It runs without GPU, hugetlb pool or privileges.

Bit-exactness: the switch changes page placement only; no kernel, rounding or routing changes.
Expected `--eval` result is 200/200 ids on both sides of the A/B.

## 2. CPU-GPU routing syncs in MoE prefill — not implementable as a safe drop-in; staged plan

### Where the sync and the host-side work actually are

* `hy4_graph.hip.h:2798` copies `moe_idx` (T*16 int32) device -> host, `hy4_graph.hip.h:2806`
  records `ev_hyb`, and `hy4_graph.hip.h:2818` blocks on `hipEventSynchronize(ev_hyb)` so the host can
  build `ecnt[512]` (`hy4_graph.hip.h:2819`) and choose which host experts to DMA into the bounce
  ring (`hy4_graph.hip.h:2828` onward). The same host wait is repeated at lines 2921, 2937, 3011,
  3721 for route stats / CPU pass / vcache scoring.
* The real histogram + prefix-scan + row-scatter is `CpuExperts::Impl::plan()` at
  `hy4_cpu_experts.cpp:2355`: `cnt[e]` (line 2357), `aoff[e]` prefix sum (2364-2378), and the
  scatter into `pair_tok[p]` / `posof[t,s]` (2440-2458). Its output is consumed immediately by host
  threads in `gu_unit()` / `dn_unit()` / `combine_unit()` (`hy4_cpu_experts.cpp:2494` onward), which
  read expert bodies from the host arena and write host activations.
* The GPU MoE entry point is already host-sync free: `skmoe.hip.h:10` ("all device pointers, no host
  sync") and `moe_experts()` at `skmoe.hip.h:1603`. There is no host histogram to remove on that path.

### Why a one-patch "move it to GPU" is not feasible

The host must know the per-expert counts **before** it can pack the DMA bounce buffer, and the CPU
expert compute consumes the scatter on the host. GPU-side histogram/scan/scatter would still have to
publish the result to pinned host memory and a host wait would remain — the wait is a real data
dependency, not an accidental `hipEventSynchronize`. Removing it requires either (a) making every
expert VRAM-resident so the CPU path disappears, or (b) GPU-driven host staging with mapped
descriptors and a driver thread. Both change the architecture and cannot be validated without a card.

### Precise staged plan (each stage opt-in, default off, bit-exactness gated)

1. **Stage A — GPU histogram, small D2H** (`HY4_PF_ROUTE_HIST_GPU=1`).
   Add a kernel in `skmoe.hip.h` (near line 10) `k_route_hist906(const int32_t* idx, int n, int*
   hist512)`: one block per 256 routes, `atomicAdd(&hist[e])` for `0 <= e < 512`. Run it on `st`
   immediately after the router in `moe_hybrid_tail()` (`hy4_graph.hip.h:2980`-ish router block)
   so it is queued before the D2H. For the `pf_use_gather(T)` case with `has_cold == false`
   (`hy4_graph.hip.h:2815`), copy only the 512-int histogram (2 KiB) to a pinned host buffer instead
   of the full `moe_idx` array; build `ecnt[]` from it and update `vscore[]` from the same counts
   (replacing the per-route `vscore` loop at 2821). Route stats (`HY4_ROUTE_STATS`) can use the same
   histogram. Keep `hipEventSynchronize` for now — this stage removes PCIe bytes (e.g. 256 KiB at
   T=4096), not the stall. Expected win is modest; measure before proceeding.
2. **Stage B — GPU prefix-scan + row-scatter for VRAM-only layers**
   (`HY4_PF_ROUTE_GPU_SCATTER=1`). Extend Stage A with an exclusive scan over `hist512` and a stable
   scatter of `(row, slot, weight)` triples into a device permutation table; feed `moe_experts()` a
   gathered activation tile. Enable only when every routed expert of the layer is in VRAM/vcache
   (so `need_cpu_pass == false` and `do_pf_cpu == false`). Keep the existing path as fallback.
   Bit-exactness risk: the reduction order inside `moe_experts` changes; gate on 200/200 ids.
3. **Stage C — eliminate the host wait** (`HY4_PF_ROUTE_ASYNC=1`). Reuse the mechanism from commit
   `b5dd6c44e` (HY4_ASYNC_HYB: stream write/wait-value flags + CPU driver thread) so the host packs
   staging buffers as soon as a GPU-written "route ready" flag appears in mapped pinned memory.
   This removes the `hipEventSynchronize` from the critical path but **not** the dependency. Only
   worth it if Stages A/B show the wait dominates.
4. Not attempted: moving the host-expert scatter (`hy4_cpu_experts.cpp:2355`) to GPU. It would require
   moving the expert weights and the gate/up/down compute to the device; on a 32 GB MI50 the SQ-64
   expert set lives in host RAM, which is the whole point of that path.

## 3. Fuse dequant into grouped prefill GEMM — plan, not implemented

Current gfx906 prefill dense path: `skhy4.hip.h:58-59` selects `linear_h_cublas()`
(`sk_cublas_cuda.hip.h:65`) for `M >= HY4_CUBLAS_MIN_M`. That function dequantizes S_K weights into
a 2 x 32 MiB FP16 scratch with `k_dequant_sk_to_fp16` (`sk_cublas_cuda.hip.h:27`) on a side stream,
then calls hipBLAS `cublasGemmEx` with events for the double buffer (`sk_cublas_ctx.hip.h:35`,
`CublasPfState`). It is a separate pass over the weights, not a fused GEMM.

Fused code already exists for other lanes: `skgemm.hip.h:132` (`k_linear_sk`, dequant inline, fp32
math), `skwmma.hip.h:65` (`dequant8_h` into LDS) and the grouped MoE mainloops at
`skmoe.hip.h:627` (RDNA2 sdot4) and `skmoe.hip.h:762/967` (WMMA). On gfx906 there is no WMMA, and
the dequant-in-kernel no-WMMA fallback (`linear_h_rdna2`) measured ~3.3 TFLOPS, which is why the BLAS
route was added (commit `97556e31b`).

A safe fusion is not a flag flip: it needs a new S_K-decoding mainloop for the grouped shapes
(`M >= HY4_CUBLAS_MIN_M`, S2..S8, K multiple of 256) that matches hipBLAS's fp16 rounding closely
enough to keep the 200/200 gate. It also needs a real gfx906 A/B to know it beats hipBLAS.

Plan:
1. Add `linear_h_fused906()` in `sk_cublas_cuda.hip.h`, opt-in `HY4_PF_FUSED_DQ=1`, default 0.
   Reuse `RawSub` / `load_raw` / `raw_eff` (`skfast.hip.h:433-475`) and `dequant_sub`
   (`skwmma.hip.h:160`) so the S_K decode is bit-identical to the side-stream kernel, and use the
   sdot4 grouped mainloop shape from `skmoe.hip.h:627`. No new quant math.
2. Keep `linear_h_cublas()` as the fallback for unsupported formats, `K % 256 != 0`, UMA cards,
   stream-capture and any BLAS failure (`skhy4.hip.h:58-59` already has this structure).
3. Gate before any default change: `gemm_dequant_side_parity`, `--eval` 200/200 ids, and an A/B
   prefill tok/s run on the same gfx906 host. Change the default only if the measured gain is real
   and the ids are unchanged (repo contribution rule: no unmeasured default changes).

## Gates (exact)

* **200/200 ids**: `strata-hy4 --model <same .strata> --engram <same> --tokens <200-id prompt> --eval eval.txt`.
  Compare column 2 (argmax id, see `hy4_main.hip.cpp:799-825`) of all 200 rows against the
  baseline dump. Any mismatch fails the patch. Run with the switch off and on.
* **prefill tok/s**: same binary, same prompt file, same `--chunk`, `--ctx`, `--gpus`, temperature 0,
  median of at least 3 runs; baseline 182.8 tok/s, target >= 500 tok/s. Report the A/B table, not
  a single run. `HY4_NUMA1_STRICT` only changes placement, so its A/B must be run on the same
  process setup (fresh process per run, no warm cache reuse).
* **host test**: `hy4_numa1_hugepage_test` must pass (it does in this container with g++).

## Build blocker status

No `cmake`, `nvcc`, `hipcc` in this container and `/opt/rocm` has no `hip_runtime.h`; HIP/CUDA
translation units cannot be compiled here. The standalone
`engine/src/hy4flash/run/CMakeLists.txt:2,6` is CUDA-only (`project(... CUDA)`,
`find_package(CUDAToolkit REQUIRED)`) and cannot configure on a gfx906-only host — use the root
`engine/CMakeLists.txt:948` target instead, configured with
`-DSTRATA_BUILD_HY4=ON -DSTRATA_ENABLE_CUDA=ON -DSTRATA_HIP_GFX906=ON -DSTRATA_BUILD_TESTS=ON`
(`STRATA_HIP_GFX906` forces `STRATA_ENABLE_CUDA` and is exclusive with `STRATA_ENABLE_HIP`,
`engine/CMakeLists.txt:98-103`; HIP language selection for the Hy4 sources at 989-991).

Checks actually run here:
* `g++ -std=c++20 -mavx2 -mfma -mf16c -Iengine/include -Iengine/src/hy4flash/run -fsyntax-only
  engine/src/hy4flash/run/hy4_cpu_experts.cpp` — clean.
* `g++ -std=c++20 -O2 -Iengine/src/hy4flash/run -o /tmp/hy4_numa1_test
  engine/tests/hy4flash/hy4_numa1_hugepage_test.cpp && /tmp/hy4_numa1_test` — pass.
* `hy4_graph.hip.h` edits were reviewed by inspection only (HIP headers unavailable).
