// include/strata/core/expert_async_prefetch.hpp - opt-in async PCIe expert prefetch (gfx906 / 2x MI50).
//
// WHAT THIS IS
// ------------
// After a layer's router has chosen its experts, this primitive DMAs the upcoming COLD experts from
// page-locked NUMA-node1 RAM into preallocated VRAM staging slots, asynchronously, on two dedicated
// non-blocking HIP copy streams - one stream per PCIe 3.0 x16 link / MI50.  The engine's attention and
// dense kernels keep running on their own stream(s) while the copies are in flight; at the use site the
// caller waits on the copy stream's event (hipStreamWaitEvent) or polls query(), and consumes the staged
// bytes.  CPUs on node 1 are close to the cards' PCIe root complexes, so both links read local memory.
//
// opt-in: nothing runs unless STRATA_EXPERT_ASYNC_PREFETCH=1 is set and init() succeeds.  With the switch
// unset, or in a non-HIP build, every call is a stub and enabled() stays false; the default path is the
// engine's existing expert source, byte for byte.
//
// GRAPH CAPTURE CONTRACT
// ----------------------
// init()/close() are the ONLY places that allocate or free pinned/device memory, create streams/events,
// or synchronise.  submit() and query() do no host allocation, no hipMalloc/hipHostMalloc, no
// hipMemcpy (synchronous), no hipStreamSynchronize and no hipEventSynchronize.  They only enqueue
// hipMemcpyAsync/hipMemsetAsync, record/query preallocated events, and set current device (not a sync).
// All buffers and streams live at fixed addresses for the engine's lifetime.  submit() may therefore be
// called inside a HIP graph capture region; query() is a pure event query at any time.
//
// INTEGRATION (two call sites, no default-path change)
// -----------------------------------------------------
//   1. once at session setup:
//        ExpertPrefetchConfig c; ...; std::string err;
//        if (expert_async_prefetch_requested() && prefetch.init(c, err)) { ... }
//   2. immediately after the layer's router has produced ids (host array from the router chain,
//      or the cold list produced by engine/src/kernels/cuda/expert_async_prefetch_gfx906.hip.h):
//        ExpertPrefetchSubmit r; r.layer = l; r.count = n; r.ids = ids; r.src = pinned_arena_ptrs;
//        ExpertPrefetchHandle h; std::string err;
//        if (prefetch.enabled() && prefetch.submit(r, h, err)) { /* attention runs meanwhile */ }
//      later, at the first layer that needs the bytes: prefetch.query(h) / hipStreamWaitEvent on
//      prefetch.stream(lane) or check prefetch.ready_flag_device(lane, slot).
//
// The engine is not wired to this header yet: an integrating source file adds the calls above, and the
// CMake target that owns it adds src/core/expert_async_prefetch.cpp to its sources (see report).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::core {

enum class ExpertPrefetchStatus : int {
    Disabled = 0,  ///< feature off, never initialised, or closed
    Pending = 1,   ///< DMA still in flight (event not complete)
    Ready = 2,     ///< staging bytes are complete, safe to consume
    Failed = 3,    ///< runtime error, stale handle, or slot overwritten
};

/// Immutable configuration; everything is allocated once in init().
struct ExpertPrefetchConfig {
    /// One lane per PCIe link.  lane i uses device[i] and a persistent copy stream on that device.
    int device[2] = {0, 1};
    int lanes = 2;                         ///< 1 or 2; 2 is lowered to 1 when only one GPU is visible
    size_t blob_bytes = 1382400;           ///< Qwen3.8-Flash-Next expert blob (H=2560, FF=640, q8)
    int slots_per_lane = 8;                ///< VRAM staging slots + pinned host staging slots per link
    int numa_node = 1;                     ///< NUMA node whose RAM is used for the pinned staging pool
    bool host_staging = true;              ///< allocate a pinned node-1 staging pool callers may fill
    bool high_priority = false;            ///< create the copy streams at the highest available priority
};

/// One submission: `count` experts, each `bytes` bytes (config.blob_bytes when 0).
struct ExpertPrefetchSubmit {
    int64_t layer = -1;
    uint32_t generation = 0;               ///< caller's sequence number; echoed in query()'s validity check
    int count = 0;
    const int32_t* ids = nullptr;          ///< [count] expert ids; required unless src[] is given
    /// Optional residency filter: `hot[id] != 0` means the expert is already in VRAM (or already being
    /// prefetched) and must NOT be DMA'd again.  Indexed by expert id; require `n_expert > 0`.  This is
    /// the host-side mirror of the device header's plan_cold_kernel.
    const uint8_t* hot = nullptr;
    int64_t n_expert = 0;                  ///< length of `hot`; 0 disables the filter
    /// Optional [count] page-locked source addresses.  When null, `src_base` (flat arena) is used; when
    /// that is null too, the engine's own pinned staging slot for the assigned (lane, slot) is used.
    const uint8_t* const* src = nullptr;
    const uint8_t* src_base = nullptr;     ///< flat pinned arena base: src = base + layer*stride + id*blob
    uint64_t src_layer_stride = 0;
    uint64_t src_blob_stride = 0;
    /// Optional per-lane destination base in VRAM.  The expert assigned to lane i's slot k lands at
    /// dst[i] + k * dst_blob_stride.  Null: use the engine's preallocated VRAM staging slot.
    void* dst[2] = {nullptr, nullptr};
    uint64_t dst_blob_stride = 0;          ///< 0 = config.blob_bytes
    uint64_t bytes = 0;                    ///< 0 = config.blob_bytes
};

/// Encodes (generation, operation index).  Zero is invalid; stale handles are reported as Failed.
/// pieces() maps an operation back to the (lane, slot) pairs it enqueued.
using ExpertPrefetchHandle = uint64_t;
constexpr ExpertPrefetchHandle kInvalidExpertPrefetch = 0;

/// The env switch, read once.  Unset / "0" / "off" / "false" => off.
bool expert_async_prefetch_requested();

class ExpertAsyncPrefetch {
public:
    ExpertAsyncPrefetch() = default;
    ~ExpertAsyncPrefetch();
    ExpertAsyncPrefetch(const ExpertAsyncPrefetch&) = delete;
    ExpertAsyncPrefetch& operator=(const ExpertAsyncPrefetch&) = delete;

    /// Allocate everything and create the persistent streams/events.  The only failing calls are here.
    /// `err` names the failing resource on failure; on success `note()` says which NUMA placement and
    /// which links were obtained (diagnostics, no timing claim).
    bool init(const ExpertPrefetchConfig& cfg, std::string& err);
    /// Enqueue the copies.  No sync, no allocation; see the contract above.  False with `err` when the
    /// request is malformed, a lane's staging slot is still in flight, or a runtime enqueue fails.
    /// A false return may still leave earlier copies in flight - callers keep their fallback path.
    bool submit(const ExpertPrefetchSubmit& req, ExpertPrefetchHandle& out, std::string& err);
    /// Non-blocking completion query.  Never waits; call repeatedly if Pending.
    ExpertPrefetchStatus query(ExpertPrefetchHandle h, std::string* err = nullptr) const;
    /// Which (lane, slot) pairs a submission used.  Lets a compute stream wait on every copy stream with
    /// hipStreamWaitEvent(compute, event(lane, slot)) before consuming the staged bytes.  `lanes`/`slots`
    /// are caller-owned arrays of at least `cap` ints; the return value is the full piece count (0 for a
    /// stale/invalid handle), so cap < count means the arrays were too small.
    int pieces(ExpertPrefetchHandle h, int* lanes, int* slots, int cap) const;
    /// Release streams, events and buffers.  Drains the copy streams once (not in the hot path).
    void close();

    bool enabled() const;
    int lanes() const;
    const std::string& note() const;
    const std::string& last_error() const;

    /// For ordering with an external stream: hipStreamWaitEvent(compute, prefetch.event(lane, slot)).
    void* stream(int lane) const;
    void* event(int lane, int slot) const;
    /// Device address of the 32-bit ready word published after the DMA; device consumers may spin on it.
    /// The host wrapper writes generation (or 1) there with a capture-safe async publication copy.
    volatile int32_t* ready_flag_device(int lane, int slot) const;
    /// Preallocated node-1 pinned staging slot, for callers with no pinned arena of their own.  Fill
    /// before submit(), and do not touch until query() says Ready.
    uint8_t* host_staging(int lane, int slot) const;
    /// Preallocated VRAM landing slot (when the submit request gave no dst[]).
    uint8_t* device_staging(int lane, int slot) const;

    uint64_t submitted_blobs() const;
    uint64_t submitted_bytes() const;
    uint64_t busy_rejects() const;
    uint64_t errors() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace strata::core
