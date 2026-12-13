// src/core/expert_async_prefetch.cpp - host side of the opt-in async PCIe expert prefetch.
// See include/strata/core/expert_async_prefetch.hpp for the graph-capture contract and integration.
//
// The DMA itself is plain HIP: one persistent non-blocking copy stream per PCIe link / MI50, pinned
// NUMA-node1 source buffers and preallocated VRAM landing slots, a pool of preallocated events and a
// pool of preallocated "operation" descriptors.  submit() only enqueues copies, publishes a generation
// word into a device ready flag and records events; query() is an event query.  No allocation, no
// synchronization and no driver call that waits in either path.
//
// In a non-HIP build (or with the env switch unset) this file is a stub: the engine's default expert
// path is untouched, as the contributing rules require for a new feature.
#include "strata/core/expert_async_prefetch.hpp"

#if defined(STRATA_HIP_GFX906) || defined(STRATA_USE_HIP)
#include "strata/core/pin_budget.hpp"

#include <cuda_runtime.h>

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#ifndef MPOL_BIND
#define MPOL_BIND 2
#endif
#ifndef MPOL_MF_MOVE
#define MPOL_MF_MOVE 2
#endif
#endif
#endif  // HIP

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <string>

namespace strata::core {
namespace {

bool switch_off(const char* v) {
    if (v == nullptr) return false;
    if (*v == '\0') return true;
    const std::string s(v);
    return s == "0" || s == "off" || s == "OFF" || s == "false" || s == "False" || s == "no";
}

}  // namespace

bool expert_async_prefetch_requested() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_EXPERT_ASYNC_PREFETCH");
        return e != nullptr && !switch_off(e);
    }();
    return on;
}

#if defined(STRATA_HIP_GFX906) || defined(STRATA_USE_HIP)

namespace {

// NUMA node 1 is the RAM local to the cards' PCIe root complexes on the dual-socket MI50 box.  mbind()
// is tried first (it also migrates pages faulted in by hipHostMalloc); when the kernel refuses it, the
// pinned buffer is faulted from a thread pinned to a node-1 CPU instead.  Neither path is fatal: a
// single-node host simply gets local memory, and note() says what actually happened.
bool bind_to_node(void* p, size_t bytes, int node, std::string& note) {
#if defined(__linux__) && defined(SYS_mbind)
    if (node < 0 || node >= 64) return false;
    unsigned long mask = 1ul << node;
    const long r = ::syscall(SYS_mbind, p, bytes, MPOL_BIND, &mask, (unsigned long) 64,
                             (unsigned int) MPOL_MF_MOVE);
    if (r == 0) {
        note = "mbind to NUMA node " + std::to_string(node);
        return true;
    }
    note = std::string("mbind to node ") + std::to_string(node) + " refused (" + std::strerror(errno) + ")";
    return false;
#else
    (void) p; (void) bytes; (void) node; (void) note;
    return false;
#endif
}

int first_cpu_of_node(int node) {
#if defined(__linux__)
    std::ifstream f("/sys/devices/system/node/node" + std::to_string(node) + "/cpulist");
    std::string text;
    if (!std::getline(f, text)) return -1;
    // The first token of a cpulist ("0-15,32-47" or "2,4,6") names its lowest CPU.
    const size_t stop = text.find_first_of(",-");
    const std::string first = text.substr(0, stop);
    char* end = nullptr;
    const long v = std::strtol(first.c_str(), &end, 10);
    return end != first.c_str() && v >= 0 ? (int) v : -1;
#else
    (void) node;
    return -1;
#endif
}

bool touch_on_node(void* p, size_t bytes, int node, std::string& note) {
#if defined(__linux__)
    const int cpu = first_cpu_of_node(node);
    if (cpu < 0) return false;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    volatile uint8_t* q = static_cast<volatile uint8_t*>(p);
    bool pinned = false;
    std::thread t([&] {
        pinned = sched_setaffinity(0, sizeof set, &set) == 0;
        for (size_t off = 0; off < bytes; off += 4096) q[off] = 0;   // one touch per page
    });
    t.join();
    note = pinned ? std::string("first-touch on node ") + std::to_string(node) + " CPU " + std::to_string(cpu)
                  : std::string("first-touch could not pin to node ") + std::to_string(node);
    return pinned;
#else
    (void) p; (void) bytes; (void) node; (void) note;
    return false;
#endif
}

void place_on_node(void* p, size_t bytes, int node, std::string& note) {
    if (p == nullptr || bytes == 0 || node < 0) return;
    std::string mbind_note, touch_note;
    const bool bound = bind_to_node(p, bytes, node, mbind_note);
    const bool touched = touch_on_node(p, bytes, node, touch_note);
    note = bound ? mbind_note : touched ? touch_note : mbind_note;
    if (bound && touched) note += "; " + touch_note;
}

std::string runtime_error(const char* what, cudaError_t e) {
    return std::string(what) + ": " + cudaGetErrorString(e);
}

}  // namespace

/// One lane = one GPU = one PCIe 3.0 x16 link.  All vectors are sized in init() and never grow after.
struct ExpertAsyncPrefetch::Impl {
    struct Lane {
        int device = -1;
        cudaStream_t stream = nullptr;
        uint8_t* host = nullptr;       ///< pinned node-1 staging, slots * blob_bytes
        uint8_t* dev = nullptr;        ///< VRAM staging, slots * blob_bytes
        int32_t* flags = nullptr;      ///< VRAM ready words, slots (device address)
        uint32_t* gen_words = nullptr; ///< pinned source for the async publication copy, slots
        std::vector<cudaEvent_t> events;
        std::vector<uint32_t> gen;     ///< 0 = slot free, else the generation currently occupying it
        std::vector<uint8_t> refs;     ///< live submissions still using this slot (no reuse before query)
        int next_slot = 0;
    };
    /// A submission can span both links; one handle owns all its (lane, slot) pieces.
    struct Op {
        uint32_t gen = 0;
        int n = 0;
        bool in_use = false;
        std::vector<uint16_t> lane, slot;
    };

    ExpertPrefetchConfig cfg;
    int lanes = 0;
    int saved_device = 0;
    std::vector<Lane> ln;
    std::vector<Op> ops;
    uint64_t op_rot = 0;
    uint32_t seq = 0;
    mutable std::mutex mu;
    mutable std::string note, last_error;
    std::atomic<uint64_t> submitted_blobs{0}, submitted_bytes{0}, busy_rejects{0}, errors{0};
};

namespace {

// Draining here is fine: init() failure and close() are the only callers.  submit()/query() never
// synchronise with the device.
void release_lane(ExpertAsyncPrefetch::Impl::Lane& L) {
    if (L.stream != nullptr) {
        (void) cudaSetDevice(L.device);
        (void) cudaStreamSynchronize(L.stream);
        for (cudaEvent_t e : L.events) if (e != nullptr) (void) cudaEventDestroy(e);
        (void) cudaStreamDestroy(L.stream);
    }
    if (L.dev != nullptr) (void) cudaFree(L.dev);
    if (L.flags != nullptr) (void) cudaFree(L.flags);
    if (L.gen_words != nullptr) (void) cudaFreeHost(L.gen_words);
    if (L.host != nullptr) (void) cudaFreeHost(L.host);
    L = ExpertAsyncPrefetch::Impl::Lane{};
}

}  // namespace

bool ExpertAsyncPrefetch::init(const ExpertPrefetchConfig& cfg, std::string& err) {
    close();
    if (!expert_async_prefetch_requested()) {
        err = "async expert prefetch is off (set STRATA_EXPERT_ASYNC_PREFETCH=1)";
        return false;
    }
    if (cfg.lanes < 1 || cfg.lanes > 2 || cfg.slots_per_lane < 1 || cfg.blob_bytes == 0) {
        err = "async expert prefetch: invalid lanes / slots_per_lane / blob_bytes";
        return false;
    }
    std::unique_ptr<Impl> p(new Impl());
    p->cfg = cfg;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        err = "async expert prefetch: no GPU visible";
        return false;
    }
    if (cfg.lanes == 2 && cfg.device[0] == cfg.device[1]) {
        err = "async expert prefetch: two lanes on one device would share one PCIe link";
        return false;
    }
    if (cfg.lanes == 2 && ndev < 2) {
        p->lanes = 1;
        p->note = "only one GPU visible: one PCIe link";
    } else {
        p->lanes = cfg.lanes;
    }
    for (int i = 0; i < p->lanes; ++i) {
        if (cfg.device[i] < 0 || cfg.device[i] >= ndev) {
            err = "async expert prefetch: device[" + std::to_string(i) + "] = " +
                  std::to_string(cfg.device[i]) + " is not visible (count " + std::to_string(ndev) + ")";
            return false;
        }
    }

    if (cudaGetDevice(&p->saved_device) != cudaSuccess) p->saved_device = 0;
    p->ln.resize(p->lanes);
    const size_t pool_bytes = (size_t) cfg.slots_per_lane * (size_t) cfg.blob_bytes;

    // All allocation happens here, never in submit()/query().  A failure unwinds the lanes already made.
    auto setup_lane = [&](int i) -> bool {
        Impl::Lane& L = p->ln[(size_t) i];
        L.device = cfg.device[i];
        if (cudaSetDevice(L.device) != cudaSuccess) {
            err = "async expert prefetch: set device " + std::to_string(L.device) + " failed";
            return false;
        }
        int prio_lo = 0, prio_hi = 0;
        if (cfg.high_priority && cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi) != cudaSuccess)
            prio_hi = 0;
        const cudaError_t se = cfg.high_priority
            ? cudaStreamCreateWithPriority(&L.stream, cudaStreamNonBlocking, prio_hi)
            : cudaStreamCreateWithFlags(&L.stream, cudaStreamNonBlocking);
        if (se != cudaSuccess) { err = runtime_error("async expert prefetch: copy stream create", se); return false; }
        if (cudaMalloc(reinterpret_cast<void**>(&L.dev), pool_bytes) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&L.flags),
                       (size_t) cfg.slots_per_lane * sizeof(int32_t)) != cudaSuccess) {
            err = runtime_error("async expert prefetch: VRAM staging allocation", cudaErrorMemoryAllocation);
            return false;
        }
        if (cudaMemset(L.flags, 0, (size_t) cfg.slots_per_lane * sizeof(int32_t)) != cudaSuccess) {
            err = "async expert prefetch: ready flag init failed";
            return false;
        }
        if (host_alloc_guarded(reinterpret_cast<void**>(&L.gen_words),
                               (size_t) cfg.slots_per_lane * sizeof(uint32_t), cudaHostAllocDefault) != cudaSuccess) {
            err = runtime_error("async expert prefetch: pinned generation buffer", cudaErrorMemoryAllocation);
            return false;
        }
        std::memset(L.gen_words, 0, (size_t) cfg.slots_per_lane * sizeof(uint32_t));
        if (cfg.host_staging) {
            if (host_alloc_guarded(reinterpret_cast<void**>(&L.host), pool_bytes,
                                   cudaHostAllocPortable) != cudaSuccess) {
                err = runtime_error("async expert prefetch: pinned NUMA staging", cudaErrorMemoryAllocation);
                return false;
            }
            std::string place_note;
            place_on_node(L.host, pool_bytes, cfg.numa_node, place_note);
            if (!place_note.empty())
                p->note += (p->note.empty() ? "" : "; ") + std::string("lane ") + std::to_string(i) + ": " + place_note;
        }
        L.events.resize(cfg.slots_per_lane);
        L.gen.assign(cfg.slots_per_lane, 0);
        L.refs.assign(cfg.slots_per_lane, 0);
        for (int s = 0; s < cfg.slots_per_lane; ++s) {
            const cudaError_t ee = cudaEventCreateWithFlags(&L.events[(size_t) s], cudaEventDisableTiming);
            if (ee != cudaSuccess) { err = runtime_error("async expert prefetch: copy event create", ee); return false; }
        }
        return true;
    };
    for (int i = 0; i < p->lanes; ++i) {
        if (!setup_lane(i)) {
            for (Impl::Lane& L : p->ln) release_lane(L);
            (void) cudaSetDevice(p->saved_device);
            return false;
        }
    }
    {
        const int max_pieces = p->lanes * cfg.slots_per_lane;
        p->ops.resize(64);
        for (Impl::Op& op : p->ops) {
            op.lane.resize(max_pieces);
            op.slot.resize(max_pieces);
        }
    }
    (void) cudaSetDevice(p->saved_device);
    if (p->note.empty()) p->note = std::string(p->lanes) + " PCIe link(s), pinned staging on NUMA node " +
                                    std::to_string(cfg.numa_node);
    impl_ = p.release();
    return true;
}

bool ExpertAsyncPrefetch::submit(const ExpertPrefetchSubmit& req, ExpertPrefetchHandle& out, std::string& err) {
    out = kInvalidExpertPrefetch;
    Impl* p = impl_;
    if (p == nullptr) {
        err = "async expert prefetch: not initialised";
        return false;
    }
    const int max_pieces = p->lanes * p->cfg.slots_per_lane;
    if (req.count <= 0 || req.count > max_pieces) {
        err = "async expert prefetch: count " + std::to_string(req.count) + " outside 1.." +
              std::to_string(max_pieces);
        p->errors.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const size_t bytes = req.bytes != 0 ? (size_t) req.bytes : p->cfg.blob_bytes;
    if (req.src == nullptr && req.src_base == nullptr && !p->cfg.host_staging) {
        err = "async expert prefetch: no source (src, src_base or host_staging required)";
        p->errors.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (req.src == nullptr && req.src_base == nullptr && req.ids == nullptr) {
        err = "async expert prefetch: ids required when using the internal staging pool";
        p->errors.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const size_t src_blob = req.src_blob_stride != 0 ? (size_t) req.src_blob_stride : bytes;
    const size_t dst_blob = req.dst_blob_stride != 0 ? (size_t) req.dst_blob_stride : bytes;

    std::lock_guard<std::mutex> lk(p->mu);
    auto set_error = [&](const std::string& msg, bool busy = false) {
        err = msg;
        p->last_error = msg;
        if (busy) p->busy_rejects.fetch_add(1, std::memory_order_relaxed);
        else p->errors.fetch_add(1, std::memory_order_relaxed);
    };
    // Find a free operation descriptor; an operation is free again once query() saw all its events.
    size_t oi = (size_t) (p->op_rot++ % p->ops.size());
    Impl::Op* op = nullptr;
    for (size_t k = 0; k < p->ops.size(); ++k) {
        Impl::Op& c = p->ops[(oi + k) % p->ops.size()];
        if (!c.in_use) { op = &c; oi = (oi + k) % p->ops.size(); break; }
    }
    if (op == nullptr) {
        set_error("async expert prefetch: no free operation slot (call query() to release completed ones)", true);
        return false;
    }
    // A failed submit can leave DMAs already enqueued (it has no handle to query).  Their slots stay
    // claimed until a later submit sees their event complete AND no live operation references them.
    auto slot_has_live_owner = [&](int lane, int slot) {
        for (const Impl::Op& c : p->ops) {
            if (!c.in_use) continue;
            for (int i = 0; i < c.n; ++i)
                if (c.lane[(size_t) i] == lane && c.slot[(size_t) i] == slot) return true;
        }
        return false;
    };

    int saved = p->saved_device;
    (void) cudaGetDevice(&saved);
    op->n = 0;
    for (int j = 0; j < req.count; ++j) {
        const int32_t first_id = req.ids != nullptr ? req.ids[j] : 0;
        if (req.hot != nullptr && req.n_expert > 0 && first_id >= 0 && first_id < req.n_expert &&
            req.hot[(size_t) first_id] != 0)
            continue;   // hot experts stay where they are: only cold misses cross the PCIe links
        const int li = (int) ((p->op_rot + (uint64_t) j) % (uint64_t) p->lanes);
        Impl::Lane& L = p->ln[(size_t) li];
        const int slot = L.next_slot;
        if (cudaSetDevice(L.device) != cudaSuccess) {
            set_error("async expert prefetch: set device " + std::to_string(L.device) + " for copy failed");
            (void) cudaSetDevice(saved);
            return false;
        }
        // A slot stays reserved until query() released the submission that used it: an event can be
        // complete while a slow caller has not queried yet, and reusing it then would make that caller's
        // query observe the NEW copy's event.  An orphaned slot (a submit that failed after enqueueing)
        // is reclaimed here once its DMA is complete and no live operation names it.
        if (L.refs[(size_t) slot] != 0) {
            const cudaError_t q = cudaEventQuery(L.events[(size_t) slot]);
            if (q == cudaErrorNotReady || q != cudaSuccess) {
                set_error(q == cudaErrorNotReady
                              ? "async expert prefetch: lane " + std::to_string(li) + " staging slot " +
                                    std::to_string(slot) + " is still in flight"
                              : runtime_error("async expert prefetch: staging event query", q),
                          q == cudaErrorNotReady);
                (void) cudaSetDevice(saved);
                return false;
            }
            if (slot_has_live_owner(li, slot)) {
                set_error("async expert prefetch: lane " + std::to_string(li) + " slot " + std::to_string(slot) +
                          " awaits query()", true);
                (void) cudaSetDevice(saved);
                return false;
            }
            L.refs[(size_t) slot] = 0;   // completed orphan from a failed submission
            L.gen[(size_t) slot] = 0;
        }
        const int32_t id = first_id;
        const uint8_t* src = nullptr;
        if (req.src != nullptr) src = req.src[j];
        else if (req.src_base != nullptr)
            src = req.src_base + (size_t) req.layer * (size_t) req.src_layer_stride + (size_t) id * src_blob;
        else
            src = L.host + (size_t) slot * (size_t) p->cfg.blob_bytes;
        if (src == nullptr) {
            set_error("async expert prefetch: null source for item " + std::to_string(j));
            (void) cudaSetDevice(saved);
            return false;
        }
        uint8_t* dst = req.dst[li] != nullptr ? (uint8_t*) req.dst[li] + (size_t) slot * dst_blob
                                              : L.dev + (size_t) slot * (size_t) p->cfg.blob_bytes;
        cudaError_t e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, L.stream);
        if (e == cudaSuccess) {
            const uint32_t gen = req.generation != 0 ? req.generation : ++p->seq;
            L.gen_words[(size_t) slot] = gen;
            // Publication write: after the DMA lands on this stream, the device-visible ready word
            // carries the generation.  Both calls are capture-safe async enqueues.
            e = cudaMemcpyAsync(L.flags + slot, L.gen_words + slot, sizeof(uint32_t),
                                cudaMemcpyHostToDevice, L.stream);
            if (e == cudaSuccess) e = cudaEventRecord(L.events[(size_t) slot], L.stream);
            if (e == cudaSuccess) {
                L.gen[(size_t) slot] = gen;
                ++L.refs[(size_t) slot];
                L.next_slot = (slot + 1) % p->cfg.slots_per_lane;
                op->lane[(size_t) op->n] = (uint16_t) li;
                op->slot[(size_t) op->n] = (uint16_t) slot;
                ++op->n;
            }
        }
        if (e != cudaSuccess) {
            set_error(runtime_error("async expert DMA", e));
            (void) cudaSetDevice(saved);
            return false;
        }
    }
    if (op->n == 0) {   // every routed expert was hot - nothing was enqueued, no handle to wait on
        op->in_use = false;
        err = "async expert prefetch: all routed experts are hot (nothing to prefetch)";
        return false;
    }
    const uint32_t gen = req.generation != 0 ? req.generation : p->seq;
    op->gen = gen;
    op->in_use = true;
    out = ((uint64_t) gen << 16) | (uint64_t) oi;
    p->submitted_blobs.fetch_add((uint64_t) op->n, std::memory_order_relaxed);
    p->submitted_bytes.fetch_add((uint64_t) op->n * (uint64_t) bytes, std::memory_order_relaxed);
    (void) cudaSetDevice(saved);
    return true;
}

ExpertPrefetchStatus ExpertAsyncPrefetch::query(ExpertPrefetchHandle h, std::string* err) const {
    Impl* p = impl_;
    if (p == nullptr || h == kInvalidExpertPrefetch) {
        if (err != nullptr) *err = "async expert prefetch: invalid handle or uninitialised";
        return ExpertPrefetchStatus::Disabled;
    }
    const uint32_t gen = (uint32_t) (h >> 16);
    const size_t oi = (size_t) (h & 0xffffu);
    if (gen == 0 || oi >= p->ops.size()) {
        if (err != nullptr) *err = "async expert prefetch: malformed handle";
        return ExpertPrefetchStatus::Failed;
    }
    std::lock_guard<std::mutex> lk(p->mu);
    Impl::Op& op = p->ops[oi];
    if (!op.in_use || op.gen != gen) {
        if (err != nullptr) *err = "async expert prefetch: stale handle";
        return ExpertPrefetchStatus::Failed;
    }
    int saved = p->saved_device;
    (void) cudaGetDevice(&saved);
    ExpertPrefetchStatus st = ExpertPrefetchStatus::Ready;
    for (int i = 0; i < op.n; ++i) {
        Impl::Lane& L = p->ln[(size_t) op.lane[(size_t) i]];
        if (cudaSetDevice(L.device) != cudaSuccess) { st = ExpertPrefetchStatus::Failed; break; }
        const cudaError_t e = cudaEventQuery(L.events[(size_t) op.slot[(size_t) i]]);
        if (e == cudaErrorNotReady) { st = ExpertPrefetchStatus::Pending; break; }
        if (e != cudaSuccess) {
            if (err != nullptr) *err = runtime_error("async expert prefetch: completion event query", e);
            st = ExpertPrefetchStatus::Failed;
            break;
        }
    }
    (void) cudaSetDevice(saved);
    if (st == ExpertPrefetchStatus::Ready) {
        for (int i = 0; i < op.n; ++i) {
            Impl::Lane& L = p->ln[(size_t) op.lane[(size_t) i]];
            const size_t s = (size_t) op.slot[(size_t) i];
            if (L.refs[s] > 0) --L.refs[s];            // staging slot reusable
            L.gen[s] = 0;
        }
        op.in_use = false;
        op.n = 0;
    }
    return st;
}

int ExpertAsyncPrefetch::pieces(ExpertPrefetchHandle h, int* lanes, int* slots, int cap) const {
    Impl* p = impl_;
    if (p == nullptr) return 0;
    const size_t oi = (size_t) (h & 0xffffu);
    if ((h >> 16) == 0 || oi >= p->ops.size()) return 0;
    std::lock_guard<std::mutex> lk(p->mu);
    const Impl::Op& op = p->ops[oi];
    if (!op.in_use || op.gen != (uint32_t) (h >> 16)) return 0;
    const int n = std::min(op.n, cap);
    for (int i = 0; i < n; ++i) {
        if (lanes != nullptr) lanes[i] = op.lane[(size_t) i];
        if (slots != nullptr) slots[i] = op.slot[(size_t) i];
    }
    return op.n;
}

void ExpertAsyncPrefetch::close() {
    Impl* p = impl_;
    if (p == nullptr) return;
    impl_ = nullptr;
    std::lock_guard<std::mutex> lk(p->mu);
    for (Impl::Lane& L : p->ln) release_lane(L);
    (void) cudaSetDevice(p->saved_device);
    delete p;
}

bool ExpertAsyncPrefetch::enabled() const { return impl_ != nullptr && impl_->lanes > 0; }
int ExpertAsyncPrefetch::lanes() const { return impl_ != nullptr ? impl_->lanes : 0; }
const std::string& ExpertAsyncPrefetch::note() const {
    static const std::string empty;
    return impl_ != nullptr ? impl_->note : empty;
}
const std::string& ExpertAsyncPrefetch::last_error() const {
    static const std::string empty;
    return impl_ != nullptr ? impl_->last_error : empty;
}
void* ExpertAsyncPrefetch::stream(int lane) const {
    if (impl_ == nullptr || lane < 0 || lane >= impl_->lanes) return nullptr;
    return impl_->ln[(size_t) lane].stream;
}
void* ExpertAsyncPrefetch::event(int lane, int slot) const {
    if (impl_ == nullptr || lane < 0 || lane >= impl_->lanes || slot < 0 || slot >= impl_->cfg.slots_per_lane)
        return nullptr;
    return impl_->ln[(size_t) lane].events[(size_t) slot];
}
volatile int32_t* ExpertAsyncPrefetch::ready_flag_device(int lane, int slot) const {
    if (impl_ == nullptr || lane < 0 || lane >= impl_->lanes || slot < 0 || slot >= impl_->cfg.slots_per_lane)
        return nullptr;
    return impl_->ln[(size_t) lane].flags + slot;
}
uint8_t* ExpertAsyncPrefetch::host_staging(int lane, int slot) const {
    if (impl_ == nullptr || lane < 0 || lane >= impl_->lanes || slot < 0 || slot >= impl_->cfg.slots_per_lane)
        return nullptr;
    return impl_->ln[(size_t) lane].host + (size_t) slot * (size_t) impl_->cfg.blob_bytes;
}
uint8_t* ExpertAsyncPrefetch::device_staging(int lane, int slot) const {
    if (impl_ == nullptr || lane < 0 || lane >= impl_->lanes || slot < 0 || slot >= impl_->cfg.slots_per_lane)
        return nullptr;
    return impl_->ln[(size_t) lane].dev + (size_t) slot * (size_t) impl_->cfg.blob_bytes;
}
uint64_t ExpertAsyncPrefetch::submitted_blobs() const {
    return impl_ != nullptr ? impl_->submitted_blobs.load(std::memory_order_relaxed) : 0;
}
uint64_t ExpertAsyncPrefetch::submitted_bytes() const {
    return impl_ != nullptr ? impl_->submitted_bytes.load(std::memory_order_relaxed) : 0;
}
uint64_t ExpertAsyncPrefetch::busy_rejects() const {
    return impl_ != nullptr ? impl_->busy_rejects.load(std::memory_order_relaxed) : 0;
}
uint64_t ExpertAsyncPrefetch::errors() const {
    return impl_ != nullptr ? impl_->errors.load(std::memory_order_relaxed) : 0;
}

#else  // !HIP: the feature is compiled out; every entry point is an inert stub.

struct ExpertAsyncPrefetch::Impl {};

bool ExpertAsyncPrefetch::init(const ExpertPrefetchConfig&, std::string& err) {
    err = "async expert prefetch needs a HIP build";
    return false;
}
bool ExpertAsyncPrefetch::submit(const ExpertPrefetchSubmit&, ExpertPrefetchHandle&, std::string& err) {
    err = "async expert prefetch needs a HIP build";
    return false;
}
ExpertPrefetchStatus ExpertAsyncPrefetch::query(ExpertPrefetchHandle, std::string*) const {
    return ExpertPrefetchStatus::Disabled;
}
int ExpertAsyncPrefetch::pieces(ExpertPrefetchHandle, int*, int*, int) const { return 0; }
void ExpertAsyncPrefetch::close() {}
bool ExpertAsyncPrefetch::enabled() const { return false; }
int ExpertAsyncPrefetch::lanes() const { return 0; }
const std::string& ExpertAsyncPrefetch::note() const { static const std::string s; return s; }
const std::string& ExpertAsyncPrefetch::last_error() const { static const std::string s; return s; }
void* ExpertAsyncPrefetch::stream(int) const { return nullptr; }
void* ExpertAsyncPrefetch::event(int, int) const { return nullptr; }
volatile int32_t* ExpertAsyncPrefetch::ready_flag_device(int, int) const { return nullptr; }
uint8_t* ExpertAsyncPrefetch::host_staging(int, int) const { return nullptr; }
uint8_t* ExpertAsyncPrefetch::device_staging(int, int) const { return nullptr; }
uint64_t ExpertAsyncPrefetch::submitted_blobs() const { return 0; }
uint64_t ExpertAsyncPrefetch::submitted_bytes() const { return 0; }
uint64_t ExpertAsyncPrefetch::busy_rejects() const { return 0; }
uint64_t ExpertAsyncPrefetch::errors() const { return 0; }

#endif

}  // namespace strata::core
