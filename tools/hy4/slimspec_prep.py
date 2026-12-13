#!/usr/bin/env python3
"""Build the optional low-rank SlimSpec sidecar for the Hy4 drafter lm_head.

The engine's HY4_SLIMSPEC=2 path factors the draft head's lm_head into
    W[V,3072] ~= U[V,r] @ D[r,3072]
and scores the top-N candidates with two int8 dot4 products. This tool does the
offline factorization and writes the little-endian sidecar the engine loads:

    magic "SLIMSPC1" | int32 rank, dim, V, reserved
    float32[rank]                 D row scales
    uint8[rank * dim]             D int8 bytes  (row-major)
    float32[V]                    U row scales
    uint8[V * rank]               U int8 bytes  (row-major)

Inputs: a float16/float32 lm_head matrix saved as .npy, .npz (key
"lm_head.weight") or a single-tensor safetensors file. Requires numpy; the
safetensors reader is optional (pip install safetensors). The factorization is
a randomized SVD with power iterations and is deterministic for a fixed seed.

Example (on a machine with the model weights and numpy):
    python tools/hy4/slimspec_prep.py \
        --lm-head /models/Hy4-Flash/lm_head.weight.npy \
        --rank 128 --out /models/Hy4-Flash/Hy4-SlimSpec-R128.bin
    HY4_SLIMSPEC=lowrank HY4_SLIMSPEC_FILE=/models/Hy4-Flash/Hy4-SlimSpec-R128.bin \
        strata launch --family hy4 ...            # (engine flag wired in hy4_kind.py by the owner)

The resulting text must still pass the 200/200 token-id and acceptance gates;
lower ranks are faster but lose more accuracy. Start with rank 128.
"""
from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

try:
    import numpy as np
except ImportError:
    sys.exit("slimspec_prep.py needs numpy: pip install numpy")

MAGIC = b"SLIMSPC1"
HEADER = struct.Struct("<4i")


def load_lm_head(path: Path) -> "np.ndarray":
    if path.suffix == ".npy":
        w = np.load(path)
    elif path.suffix == ".npz":
        z = np.load(path)
        key = "lm_head.weight" if "lm_head.weight" in z else z.files[0]
        w = z[key]
    elif path.suffix == ".safetensors":
        try:
            from safetensors.numpy import load_file
        except ImportError:
            sys.exit("safetensors input needs: pip install safetensors")
        z = load_file(str(path))
        key = "lm_head.weight" if "lm_head.weight" in z else next(iter(z))
        w = z[key]
    else:
        sys.exit(f"unsupported input {path}: use .npy, .npz or .safetensors")
    w = np.asarray(w, dtype=np.float32)
    if w.ndim != 2:
        sys.exit(f"expected a 2-D lm_head, got shape {w.shape}")
    return w


def randomized_svd(w: "np.ndarray", rank: int, oversample: int, power_iters: int, seed: int):
    """Return U[V,rank], D[rank,dim] with W ~ U @ D."""
    V, dim = w.shape
    if rank + oversample >= min(V, dim):
        sys.exit(f"rank {rank} + oversample {oversample} must be < min({V},{dim})")
    rng = np.random.default_rng(seed)
    Q = rng.standard_normal((dim, rank + oversample), dtype=np.float32)
    Q, _ = np.linalg.qr(Q)
    for _ in range(power_iters):
        Q, _ = np.linalg.qr(w @ Q)
        Q, _ = np.linalg.qr(w.T @ Q)
    B = w @ Q                                # [V, rank+os]
    Ub, s, Vb = np.linalg.svd(B, full_matrices=False)
    U = np.ascontiguousarray(Ub[:, :rank], dtype=np.float32)
    D = np.ascontiguousarray((s[:rank, None] * Vb[:rank, :]) @ Q.T, dtype=np.float32)
    return U, D


def q8_rows(a: "np.ndarray"):
    """Per-row symmetric int8 with float32 scale; returns (uint8 bytes, scales)."""
    amax = np.maximum(np.abs(a).max(axis=1), 1e-12)
    scale = (amax / 127.0).astype(np.float32)
    q = np.clip(np.rint(a / scale[:, None]), -127, 127).astype(np.int16)
    return (q.astype(np.int8).view(np.uint8), scale)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lm-head", type=Path, required=True, help="lm_head weight matrix (.npy/.npz/.safetensors)")
    ap.add_argument("--rank", type=int, default=128, help="bottleneck rank (default 128; engine allows 1..1024)")
    ap.add_argument("--oversample", type=int, default=16)
    ap.add_argument("--power-iters", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", type=Path, required=True, help="sidecar output path")
    a = ap.parse_args()

    w = load_lm_head(a.lm_head)
    if a.rank < 4 or a.rank > 1024 or a.rank % 4:
        sys.exit("rank must be 4..1024 and a multiple of 4 (the dot4 kernel reads 4 int8 bytes at a time)")
    if w.shape[1] != 3072:
        sys.exit(f"expected lm_head with dim 3072, got {w.shape}")
    U, D = randomized_svd(w, a.rank, a.oversample, a.power_iters, a.seed)
    rel = float(np.linalg.norm(w - U @ D) / np.linalg.norm(w))
    dq, ds = q8_rows(D)
    uq, us = q8_rows(U)
    rel_q = float(np.linalg.norm(w - (us[:, None] * uq.astype(np.float32)) @
                                     (ds[:, None] * dq.astype(np.float32))) / np.linalg.norm(w))

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("wb") as f:
        f.write(MAGIC)
        f.write(HEADER.pack(a.rank, w.shape[1], w.shape[0], 0))
        f.write(ds.astype("<f4").tobytes())
        f.write(dq.tobytes())
        f.write(us.astype("<f4").tobytes())
        f.write(uq.tobytes())

    size = 8 + HEADER.size + ds.nbytes + dq.nbytes + us.nbytes + uq.nbytes
    print(f"wrote {a.out}: rank={a.rank} V={w.shape[0]} dim={w.shape[1]} bytes={size}")
    print(f"relative factorization error: fp32 {rel:.5f}, int8 {rel_q:.5f}")
    print("check the 200/200 token-id and acceptance > 1.897 gates before enabling in production")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
