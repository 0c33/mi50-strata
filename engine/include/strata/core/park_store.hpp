#pragma once
// park_store.hpp - 2026-11-15 (2x MI50 box, k15): parked conversations on the drive instead of in RAM.
//
// STRATA_PARK_DIR=<directory on a real filesystem (a bind mount, not the container's overlay)>: every
// ConversationBuffer segment of 1 MiB or more (the K/V of parked and retained conversations: ~90 % of a long
// conversation's image) is an unlinked file in that directory (O_TMPFILE: nothing is left behind when the engine ends,
// even after a crash), its blocks reserved up front with fallocate (a full drive refuses the allocation - the park is
// skipped as on a RAM shortage - instead of failing a later write), and mapped MAP_SHARED for the CPU code that reads
// a buffer through its pointers.  The bulk copies do not go through the mapping (page faults: ~0.5 GB/s measured):
// conversation_snapshot.cpp's transfer() moves a park's K/V into the file with pwrite and a restore's out of it with
// pread, through a pinned 4 MiB piece (so the GPU runtime never pins file pages on the fly either).  The page cache
// keeps the mapping and the file coherent.  settle() (after a park) writes the file back and drops its pages from RAM:
// the K/V then lives on the drive, and a restore reads it back (prefetch starts the reads for the whole image).
//
// STRATA_PARK_DIR_MIN_FREE_GIB (default 16): an allocation that would leave less free space on that filesystem fails.
// STRATA_PARK_SWAP: a parked image's checkpoints (the GDN running state, ordinary RAM: ~0.1 GB each, ~0.7 GB for a long
// conversation) go to swap (MADV_PAGEOUT) - unset/2: only when the server's RAM gate runs short, before any parked
// conversation is evicted (the default); 1: after every park as well (measured ~0.43 GB/s here); 0: never.
// Unset STRATA_PARK_DIR: everything as before (ordinary allocations, no extra work).

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <new>
#include <string>

#ifndef MADV_PAGEOUT
#define MADV_PAGEOUT 21
#endif

namespace strata::core::park_store {

struct Config {
    bool on = false;
    int swap = 2;   // 0 never, 1 after every park, 2 when the RAM gate runs short
    std::string dir;
    uint64_t min_free = uint64_t(16) << 30;
    size_t min_bytes = size_t(1) << 20;
};

inline const Config& config() {
    static const Config c = [] {
        Config c;
        const char* d = std::getenv("STRATA_PARK_DIR");
        if (!d || !*d) return c;
        c.dir = d;
        if (const char* f = std::getenv("STRATA_PARK_DIR_MIN_FREE_GIB"); f && *f)
            c.min_free = uint64_t(std::strtoull(f, nullptr, 10)) << 30;
        if (const char* s = std::getenv("STRATA_PARK_SWAP"); s && *s >= '0' && *s <= '2') c.swap = *s - '0';
        // one probe file: the directory must take O_TMPFILE + fallocate + pwrite/pread + a shared mapping
        const int fd = ::open(c.dir.c_str(), O_TMPFILE | O_RDWR | O_CLOEXEC, 0600);
        bool ok = fd >= 0;
        int why = ok ? 0 : errno;
        if (ok && ::fallocate(fd, 0, 0, 1 << 20) != 0) { ok = false; why = errno; }
        if (ok) {
            const uint64_t v = 0x5a5a5a5a12345678ull;
            uint64_t back = 0;
            void* p = ::mmap(nullptr, 1 << 20, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            if (p == MAP_FAILED) { ok = false; why = errno; }
            else {
                if (::pwrite(fd, &v, sizeof v, 4096) != (ssize_t) sizeof v ||
                    std::memcmp(static_cast<uint8_t*>(p) + 4096, &v, sizeof v) != 0) { ok = false; why = EIO; }
                static_cast<volatile uint8_t*>(p)[8192] = 7;
                if (ok && (::pread(fd, &back, 1, 8192) != 1 || (back & 0xff) != 7)) { ok = false; why = EIO; }
                ::munmap(p, 1 << 20);
            }
        }
        if (fd >= 0) ::close(fd);
        if (!ok) {
            std::fprintf(stderr, "strata: STRATA_PARK_DIR=%s cannot hold parked conversations (%s); they stay in RAM\n",
                         c.dir.c_str(), std::strerror(why));
            return Config{};
        }
        struct rlimit nofile {};
        ::getrlimit(RLIMIT_NOFILE, &nofile);
        c.on = true;
        std::fprintf(stderr, "strata: parked conversations' K/V go to unlinked files in %s (keeping %llu GiB free there; "
                             "one open file per 16 MiB, limit %llu)%s\n",
                     c.dir.c_str(), (unsigned long long) (c.min_free >> 30), (unsigned long long) nofile.rlim_cur,
                     c.swap == 1 ? "; checkpoints to swap after every park" :
                     c.swap == 2 ? "; checkpoints to swap when RAM runs short" : "; no swap");
        return c;
    }();
    return c;
}

inline bool on() { return config().on; }

struct Mapping { size_t len = 0; int fd = -1; };
struct Registry {
    std::mutex m;
    std::map<uintptr_t, Mapping> maps;   // mapping start -> length and its file
    std::atomic<uint64_t> bytes{0};
};
inline Registry& registry() { static Registry r; return r; }

/// Whether `p` lies in one of the file mappings (its start, length and file when it does).
inline bool find(const void* p, uintptr_t* start = nullptr, size_t* len = nullptr, int* fd = nullptr) {
    if (!on() || p == nullptr) return false;
    Registry& r = registry();
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    std::lock_guard<std::mutex> g(r.m);
    auto it = r.maps.upper_bound(a);
    if (it == r.maps.begin()) return false;
    --it;
    if (a >= it->first + it->second.len) return false;
    if (start) *start = it->first;
    if (len) *len = it->second.len;
    if (fd) *fd = it->second.fd;
    return true;
}

inline uint64_t file_bytes() { return registry().bytes.load(); }

inline void* allocate(size_t n) {
    const Config& c = config();
    if (!c.on || n < c.min_bytes) return ::operator new(n);
    struct statvfs s {};
    if (::statvfs(c.dir.c_str(), &s) != 0) throw std::bad_alloc();
    const uint64_t avail = uint64_t(s.f_bavail) * uint64_t(s.f_frsize);
    if (avail < c.min_free + n) throw std::bad_alloc();
    const int fd = ::open(c.dir.c_str(), O_TMPFILE | O_RDWR | O_CLOEXEC, 0600);
    if (fd < 0) throw std::bad_alloc();
    if (::fallocate(fd, 0, 0, off_t(n)) != 0) { ::close(fd); throw std::bad_alloc(); }
    void* p = ::mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) { ::close(fd); throw std::bad_alloc(); }
    Registry& r = registry();
    {
        std::lock_guard<std::mutex> g(r.m);
        r.maps[reinterpret_cast<uintptr_t>(p)] = Mapping{n, fd};
    }
    r.bytes += n;
    return p;
}

inline void deallocate(void* p, size_t n) noexcept {
    if (p == nullptr) return;
    if (on() && n >= config().min_bytes) {
        Registry& r = registry();
        Mapping m;
        {
            std::lock_guard<std::mutex> g(r.m);
            auto it = r.maps.find(reinterpret_cast<uintptr_t>(p));
            if (it != r.maps.end()) { m = it->second; r.maps.erase(it); }
        }
        if (m.len) {
            ::munmap(p, m.len);
            ::close(m.fd);   // the last reference: the unlinked file and its blocks go
            r.bytes -= m.len;
            return;
        }
    }
    ::operator delete(p);
}

/// A fresh file mapping already reads as zeros (fallocate), so filling it with zeros can be skipped.
inline bool zero_filled_fresh(const void* p) { return find(p); }

/// The bulk copies: [p, p + n) inside one mapping, to or from `buf` with pwrite / pread (no page faults).
inline bool write_at(void* p, const void* buf, size_t n) {
    uintptr_t start = 0; size_t len = 0; int fd = -1;
    if (!find(p, &start, &len, &fd) || reinterpret_cast<uintptr_t>(p) + n > start + len) return false;
    off_t off = off_t(reinterpret_cast<uintptr_t>(p) - start);
    const uint8_t* b = static_cast<const uint8_t*>(buf);
    while (n) {
        const ssize_t w = ::pwrite(fd, b, n, off);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return false;
        b += w; off += w; n -= size_t(w);
    }
    return true;
}
inline bool read_at(void* buf, const void* p, size_t n) {
    uintptr_t start = 0; size_t len = 0; int fd = -1;
    if (!find(p, &start, &len, &fd) || reinterpret_cast<uintptr_t>(p) + n > start + len) return false;
    off_t off = off_t(reinterpret_cast<uintptr_t>(p) - start);
    uint8_t* b = static_cast<uint8_t*>(buf);
    while (n) {
        const ssize_t r = ::pread(fd, b, n, off);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        b += r; off += r; n -= size_t(r);
    }
    return true;
}

/// After a park: the file written back and its pages dropped from RAM (the mapping's own pages first: MADV_DONTNEED on
/// a shared file mapping keeps the data in the file).  Also what a RAM shortage and a finished restore call.
inline void settle(void* p, size_t len, int fd) {
    if (!p || !len || fd < 0) return;
    ::madvise(p, len, MADV_DONTNEED);
    ::fdatasync(fd);
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
}

/// Before a restore: start reading the whole file back (asynchronous readahead).
inline void prefetch(int fd) {
    if (fd >= 0) ::posix_fadvise(fd, 0, 0, POSIX_FADV_WILLNEED);
}

/// STRATA_PARK_SWAP: page out the page-aligned interior of ordinary (anonymous) memory.
inline void swap_out(const void* p, size_t n) {
    if (!config().swap || !p || n == 0) return;   // (the callers decide when: after a park with 1, when short with 1/2)
    const uintptr_t page = uintptr_t(::sysconf(_SC_PAGESIZE));
    const uintptr_t lo = (reinterpret_cast<uintptr_t>(p) + page - 1) & ~(page - 1);
    const uintptr_t hi = (reinterpret_cast<uintptr_t>(p) + n) & ~(page - 1);
    if (hi > lo) ::madvise(reinterpret_cast<void*>(lo), size_t(hi - lo), MADV_PAGEOUT);
}

} // namespace strata::core::park_store
