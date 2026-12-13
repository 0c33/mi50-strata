// hy4_numa1_hugepage_test.cpp - host-only checks for the guarded HY4_NUMA1_STRICT allocator.
// No GPU, no model, no hugetlb pool required: best effort must always return a usable 2 MiB-aligned
// mapping and release it; require mode must never return a mapping that is not node-1-bound.
#include "hy4_numa1_hugepage.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++fails; }
}
}  // namespace

int main() {
    using namespace hy4::numa1;

    unsetenv("HY4_NUMA1_STRICT");
    check(mode() == Mode::Off, "unset => off");
    setenv("HY4_NUMA1_STRICT", "0", 1);
    check(mode() == Mode::Off, "0 => off");
    setenv("HY4_NUMA1_STRICT", "1", 1);
    check(mode() == Mode::BestEffort, "1 => best effort");
    setenv("HY4_NUMA1_STRICT", "2", 1);
    check(mode() == Mode::Require, "2 => require");
    setenv("HY4_NUMA1_STRICT", "9", 1);
    check(mode() == Mode::Require, "clamp >2 => require");

    setenv("HY4_NUMA1_STRICT", "1", 1);
    const size_t bytes = 3u << 20;  // not a multiple of 2 MiB on purpose
    Result r = alloc(bytes);
    check(r.ptr != nullptr, "best effort alloc succeeds without a hugetlb pool");
    if (r.ptr) {
        check(((uintptr_t)r.ptr & ((2u << 20) - 1)) == 0, "2 MiB alignment");
        check(r.map_bytes >= bytes && (r.map_bytes & ((2u << 20) - 1)) == 0, "rounded mapping length");
        std::memset(r.ptr, 0x5a, bytes);
        check(((const uint8_t*)r.ptr)[bytes - 1] == 0x5a, "mapping is writable to the last byte");
        free(r.ptr, r.map_bytes);
    }

    Result z = alloc(0);
    check(z.ptr == nullptr, "zero-size alloc fails cleanly");

    setenv("HY4_NUMA1_STRICT", "2", 1);
    Result q = alloc(bytes);
    if (q.ptr) {
        check(q.bound, "require mode never returns an unbound mapping");
        check(q.huge, "require mode never returns a 4 KiB mapping");
        free(q.ptr, q.map_bytes);
    }

    unsetenv("HY4_NUMA1_STRICT");
    check(mode() == Mode::Off, "unset again => off");

    if (!fails) std::printf("hy4_numa1_hugepage_test: OK\n");
    return fails ? 1 : 0;
}
