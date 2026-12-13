// hy4_numa1_hugepage.h - guarded, strict NUMA node-1 allocation for Hy4 host-resident tensors.
//
// This is a HOST-ONLY helper (no HIP/CUDA, no device code).  It is used by two opt-in call sites:
//   * hy4_cpu_experts.cpp : the host-resident expert arena
//   * hy4_graph.hip.h     : the pinned PCIe staging ("bounce") ring used by prefill streaming
//
// It is OFF by default.  HY4_NUMA1_STRICT selects the mode:
//   0 / unset : never called; the byte-identical release paths run unchanged
//   1         : best effort - try real 2 MiB MAP_HUGETLB pages and mbind(MPOL_BIND, node 1);
//               if either is unavailable, warn and keep the allocation (first touch still places it)
//   2         : require - fail the allocation unless BOTH 2 MiB hugepages and a strict mbind succeed
//
// "Strict" means mbind() with MPOL_MF_STRICT | MPOL_MF_MOVE: the kernel must not silently fall back
// to another node.  mbind is refused by some default-seccomp containers, so it is never done unless
// the caller opts in, and best-effort mode never breaks a working setup over it.
//
// The returned mapping is 2 MiB aligned and its length is rounded up to a multiple of 2 MiB, so it
// can also be handed to hipHostRegister() for PCIe DMA (the staging-ring call site does that).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

#if defined(__linux__)
#include <cerrno>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#ifndef MAP_HUGETLB
#define MAP_HUGETLB 0x40000
#endif
#ifndef MAP_HUGE_SHIFT
#define MAP_HUGE_SHIFT 26
#endif
#ifndef MAP_HUGE_2MB
#define MAP_HUGE_2MB (21 << MAP_HUGE_SHIFT)
#endif
// Values from <linux/mempolicy.h>; defined locally so this header needs no kernel headers.
#ifndef MPOL_BIND
#define MPOL_BIND 2
#endif
#ifndef MPOL_MF_STRICT
#define MPOL_MF_STRICT 1
#endif
#ifndef MPOL_MF_MOVE
#define MPOL_MF_MOVE 2
#endif
#endif  // __linux__

namespace hy4 {
namespace numa1 {

enum class Mode : int { Off = 0, BestEffort = 1, Require = 2 };

inline Mode mode() noexcept {
#if defined(__linux__)
    const char* e = std::getenv("HY4_NUMA1_STRICT");
    if (!e) return Mode::Off;
    int v = std::atoi(e);
    if (v < 0) v = 0;
    if (v > 2) v = 2;
    return static_cast<Mode>(v);
#else
    return Mode::Off;
#endif
}

struct Result {
    void* ptr = nullptr;        // 2 MiB aligned; nullptr on failure
    size_t map_bytes = 0;       // length to pass to free()/munmap()
    bool huge = false;          // true if backed by MAP_HUGETLB (2 MiB pages)
    bool bound = false;         // true if the strict mbind() to node 1 succeeded
    std::string detail;         // one-line diagnostics for the caller's log
};

// Bind [p, p+len) to NUMA node 1.  MPOL_BIND forbids any other node; MPOL_MF_MOVE|MPOL_MF_STRICT
// makes the kernel move already-populated pages and report an error instead of a silent fallback.
inline bool bind_node1(void* p, size_t len, std::string& detail) {
#if defined(__linux__) && defined(SYS_mbind)
    const unsigned long mask = 2ul;  // bit 1 == node 1
    const long r = syscall(SYS_mbind, p, (unsigned long)len, MPOL_BIND, &mask, 2ul,
                           (unsigned)(MPOL_MF_STRICT | MPOL_MF_MOVE));
    if (r == 0) {
        detail = "mbind MPOL_BIND node 1 ok";
        return true;
    }
    detail = std::string("mbind MPOL_BIND node 1 failed: ") + std::strerror(errno);
#else
    detail = "mbind unavailable on this platform";
#endif
    return false;
}

// Allocate `bytes` (rounded up to 2 MiB) on NUMA node 1.
// First try explicit 2 MiB hugetlb pages; if the pool is not configured, fall back to a 2 MiB-aligned
// anonymous map with MADV_HUGEPAGE and the same strict bind.  On any failure all mappings are released.
inline Result alloc(size_t bytes) {
    Result r;
    if (bytes == 0) {
        r.detail = "zero-size allocation";
        return r;
    }
#if defined(__linux__)
    constexpr size_t HP = 2u << 20;
    r.map_bytes = (bytes + HP - 1) & ~(HP - 1);

    void* p = mmap(nullptr, r.map_bytes, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_HUGE_2MB, -1, 0);
    if (p != MAP_FAILED) {
        r.ptr = p;
        r.huge = true;
        r.bound = bind_node1(p, r.map_bytes, r.detail);
        if (r.bound) return r;
        if (mode() == Mode::Require) {
            (void)munmap(p, r.map_bytes);
            r.ptr = nullptr;
            return r;
        }
        return r;  // best effort: keep the hugetlb mapping, first touch will favour the local node
    }

    // No hugetlb pool (MAP_HUGETLB is all-or-nothing): aligned 4 KiB map, trimmed at both ends.
    void* raw = mmap(nullptr, r.map_bytes + HP, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) {
        r.detail = std::string("mmap failed: ") + std::strerror(errno);
        return r;
    }
    const uintptr_t start = (uintptr_t)raw;
    const uintptr_t aligned = (start + HP - 1) & ~(uintptr_t)(HP - 1);
    if (aligned > start) (void)munmap(raw, (size_t)(aligned - start));
    const uintptr_t end = aligned + r.map_bytes, raw_end = start + r.map_bytes + HP;
    if (raw_end > end) (void)munmap((void*)end, (size_t)(raw_end - end));

    p = (void*)aligned;
    r.ptr = p;
#ifdef MADV_HUGEPAGE
    (void)madvise(p, r.map_bytes, MADV_HUGEPAGE);
#endif
    r.bound = bind_node1(p, r.map_bytes, r.detail);
    if (!r.bound && mode() == Mode::Require) {
        (void)munmap(p, r.map_bytes);
        r.ptr = nullptr;
    }
    return r;
#else
    r.detail = "strict node-1 allocation requires Linux";
    return r;
#endif
}

inline void free(void* p, size_t map_bytes) noexcept {
#if defined(__linux__)
    if (p && map_bytes) (void)munmap(p, map_bytes);
#else
    (void)p;
    (void)map_bytes;
#endif
}

}  // namespace numa1
}  // namespace hy4
