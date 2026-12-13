// include/strata/core/loop_adapter.hpp - host-only loader for a looped-flashnext LoRA adapter.
//
// WHAT THIS IS
// ------------
// Loads the trained adapter produced by the looped-flashnext trainer:
//
//   ckpt_final.safetensors   863 F32 tensors, 280891904 bytes of tensor data
//   ckpt_final.json          loop_config (core_start, core_end, max_passes, ranks, ...)
//
// No torch, numpy, protobuf or safetensors library is used.  A small JSON reader in
// loop_adapter.cpp parses both the safetensors header and the config file.  All 863 tensors
// are read into ONE contiguous host vector (std::vector<float>), and each TensorView is a
// name + shape + byte offset into that single blob.  The host vector is never split up.
//
// DEVICE UPLOAD
// -------------
// upload() copies the entire blob in ONE allocation and ONE copy through a caller-supplied
// DeviceOps.  HostDeviceOps is a host-only implementation (one ::operator new, one memcpy)
// so the whole path is testable without a GPU.  A HIP/CUDA backend only has to implement
// DeviceOps::alloc/copy_h2d/free; the loader itself has no GPU dependency.  device_as<T>()
// turns a TensorView into a typed pointer at the matching offset inside that allocation.
//
// TYPED ACCESSORS
// ---------------
// The checkpoint alternates two attention families (linear_attn / self_attn) and coda
// layers do not store rem_delta, so accessors are name-based and return structs of nullable
// TensorView pointers instead of hard-coding one module path.  core_modules()/coda_modules()
// enumerate the actual module prefixes found in the file; pass those strings to lora().
//
// INTEGRATION
// -----------
// This is a new, opt-in file.  Nothing in the engine is wired to it and no existing source
// or CMakeLists is modified by this change.  A consumer adds these two files to its target
// and includes this header.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace strata::core {

/// loop_config from ckpt_final.json.  The six leading fields are the ones the loader and
/// kernels need; the rest are kept because they describe the same checkpoint.
struct LoopConfig {
    int core_start = 16;
    int core_end = 32;
    int max_passes = 8;
    int mixer_rank = 128;
    int entry_rank = 128;
    int lora_rank = 16;

    int num_passes = 0;             // 4 in the shipped checkpoint (inference pass count)
    double lora_alpha = 0.0;        // 32.0
    std::string lora_targets;       // "routing_and_out"
    int coda_lora_layers = 0;       // 8
    std::vector<int> dflash_tap_layers;  // 5, 15, 25, 35, 45
};

enum class TensorDType : uint8_t { F32 };

/// A view of one tensor inside the single host blob (or the single device allocation).
struct TensorView {
    std::string name;
    TensorDType dtype = TensorDType::F32;
    std::vector<int64_t> shape;
    size_t offset_bytes = 0;  ///< byte offset from the start of the blob / device allocation
    size_t numel = 0;
    size_t bytes = 0;
    const float* host = nullptr;  ///< blob_.data() + offset_bytes/4; null until load() succeeds

    bool valid() const noexcept { return !name.empty() && host != nullptr; }
    explicit operator bool() const noexcept { return valid(); }
    size_t rank() const noexcept { return shape.size(); }
    int64_t dim(size_t i) const noexcept { return i < shape.size() ? shape[i] : 0; }
    const float* f32() const noexcept { return host; }
};

/// One contiguous device-side copy of the whole adapter.
struct DeviceAllocation {
    void* data = nullptr;
    size_t bytes = 0;
};

/// Minimal backend interface used by LoopAdapter::upload().  One alloc + one copy.
class DeviceOps {
public:
    virtual ~DeviceOps() = default;
    virtual bool alloc(size_t bytes, void** out, std::string* err) = 0;
    virtual bool copy_h2d(void* dst, const void* src, size_t bytes, std::string* err) = 0;
    virtual bool free(void* p, std::string* err) = 0;
};

/// Host-only DeviceOps: a single ::operator new and one memcpy.  Useful for tests and for
/// keeping the adapter resident in one pinned host buffer on machines without a GPU.
class HostDeviceOps final : public DeviceOps {
public:
    bool alloc(size_t bytes, void** out, std::string* err) override;
    bool copy_h2d(void* dst, const void* src, size_t bytes, std::string* err) override;
    bool free(void* p, std::string* err) override;
};

struct LoadOptions {
    size_t expected_tensors = 863;     ///< 863 for this checkpoint; 0 disables the check
    bool expect_f32_only = true;
    bool verify_contiguity = true;     ///< tensor offsets tile [0, data_bytes) with no gaps
    bool print_summary = true;
    size_t max_header_bytes = 64u << 20;
};

struct LoopAdapterLoadReport {
    size_t tensor_count = 0;
    size_t header_bytes = 0;
    size_t data_bytes = 0;
    uint64_t data_fnv1a64 = 0;

    // Parsed loop_config, echoed here so the summary is self-contained.
    int core_start = 0;
    int core_end = 0;
    int max_passes = 0;
    int mixer_rank = 0;
    int entry_rank = 0;
    int lora_rank = 0;

    size_t entry_tensors = 0;
    size_t core_tensors = 0;
    size_t coda_tensors = 0;
    size_t bridge_tensors = 0;
    size_t core_steps = 0;
    size_t coda_layers = 0;
    size_t bridge_layers = 0;
    size_t pass_rows = 0;  ///< rows in a [7, R] pass_delta tensor (max_passes - 1)

    std::string first_name;
    std::string last_name;
    std::vector<int64_t> first_shape;
    std::vector<int64_t> last_shape;

    std::string summary() const;  ///< human-readable multi-line summary
};

/// LoRA tensors for one module prefix, e.g. "core_steps.0.layer.linear_attn.in_proj_a"
/// or "coda.0.mlp.gate".  rem_delta is absent in coda checkpoints: that pointer is null.
struct LoraTensors {
    const TensorView* lora_a = nullptr;  ///< [lora_rank, in_features]
    const TensorView* lora_b = nullptr;  ///< [out_features, lora_rank]
    const TensorView* pass_delta = nullptr;  ///< [max_passes-1, lora_rank]
    const TensorView* rem_delta = nullptr;   ///< [max_passes-1, lora_rank], optional

    bool has_a() const noexcept { return lora_a != nullptr; }
    bool has_b() const noexcept { return lora_b != nullptr; }
    bool has_pass() const noexcept { return pass_delta != nullptr; }
    bool has_rem() const noexcept { return rem_delta != nullptr; }
    explicit operator bool() const noexcept { return has_a() && has_b(); }
};

struct EntryTensors {
    const TensorView* entry_a = nullptr;      ///< [entry_rank, 20480]
    const TensorView* entry_b = nullptr;      ///< [10240, entry_rank]
    const TensorView* g_mix_base = nullptr;   ///< [10240]
    const TensorView* g_mix_pass = nullptr;   ///< [7, 10240]
    const TensorView* g_mix_rem = nullptr;    ///< [7, 10240]
    const TensorView* g_state_base = nullptr;
    const TensorView* g_state_pass = nullptr;
    const TensorView* g_state_rem = nullptr;
    const TensorView* norm_a = nullptr;
    const TensorView* norm_s = nullptr;
};

struct MixerTensors {
    const TensorView* delta_kappa = nullptr;  ///< [10240]
    const TensorView* dkappa_pass = nullptr;  ///< [7, 10240]
    const TensorView* dkappa_rem = nullptr;
    const TensorView* gamma = nullptr;
    const TensorView* gamma_pass = nullptr;
    const TensorView* gamma_rem = nullptr;
    const TensorView* mix_a = nullptr;        ///< [mixer_rank, 10240]
    const TensorView* mix_b = nullptr;        ///< [10240, mixer_rank]
    const TensorView* norm_weight = nullptr;
    explicit operator bool() const noexcept { return mix_a && mix_b && delta_kappa; }
};

struct BridgeTensors {
    const TensorView* norm = nullptr;
    const TensorView* proj_a = nullptr;  ///< [64, 2560]
    const TensorView* proj_b = nullptr;  ///< [2560, 64]
    explicit operator bool() const noexcept { return proj_a && proj_b; }
};

class LoopAdapter;

/// Process-wide adapter instance.  Null on the default path; the engine CLI sets this once, after load() and
/// upload() succeeded, and the pointed-to object must outlive every engine thread.  Device-only hooks read this
/// to decide whether to apply the trained math; a null pointer must always leave the default path byte-identical.
LoopAdapter* fn_loop_adapter() noexcept;
void set_fn_loop_adapter(LoopAdapter* adapter) noexcept;
/// Per-device instance: the engine uploads a separate copy of the blob to every GPU used by a layer split.
LoopAdapter* fn_loop_adapter_for_device(int device) noexcept;
void set_fn_loop_adapter_for_device(int device, LoopAdapter* adapter) noexcept;

/// Current/total pass of the opt-in 2-pass loop.  The verify driver sets these during CAPTURE, once per pass,
/// so each captured LoRA launch bakes in its own pass slot; no device pointer or host sync is needed at replay.
int fn_adapter_pass() noexcept;
int fn_adapter_total_passes() noexcept;
void set_fn_adapter_pass(int pass, int total_passes) noexcept;
/// Core-layer range of the loaded adapter, or (0,0) when none is loaded. Used by the doorbell ring renumbering.
int64_t fn_adapter_core_lo() noexcept;
int64_t fn_adapter_core_hi() noexcept;

class LoopAdapter {
public:
    static constexpr size_t kExpectedTensors = 863;

    LoopAdapter() = default;
    ~LoopAdapter();
    LoopAdapter(const LoopAdapter&) = delete;
    LoopAdapter& operator=(const LoopAdapter&) = delete;

    /// Parse loop_config alone (useful for checking a config before loading 268 MB).
    static bool parse_loop_config(const std::string& json_path, LoopConfig* out, std::string* err);

    /// Read header + data, verify, build the index.  On failure the adapter stays unloaded.
    bool load(const std::string& safetensors_path, const std::string& json_path,
              std::string* err, const LoadOptions& options = LoadOptions{});

    bool loaded() const noexcept { return !blob_.empty(); }
    const LoopConfig& config() const noexcept { return config_; }
    const LoopAdapterLoadReport& report() const noexcept { return report_; }
    const LoadOptions& options() const noexcept { return options_; }
    const std::vector<TensorView>& tensors() const noexcept { return tensors_; }
    const std::vector<float>& host_blob() const noexcept { return blob_; }
    size_t host_bytes() const noexcept { return blob_.size() * sizeof(float); }

    // ---- one device allocation ---------------------------------------------------------
    /// Allocate once and copy the whole blob once through `ops`.  Call release_device()
    /// before uploading again.  `ops` must outlive the adapter (or call release_device()).
    bool upload(DeviceOps& ops, std::string* err);
    bool release_device(std::string* err);
    const DeviceAllocation& device() const noexcept { return device_; }
    bool on_device() const noexcept { return device_.data != nullptr; }

    /// Typed pointer at `view`'s offset inside the device allocation; null if unloaded or
    /// if the requested type does not divide the view's byte range.
    template <typename T>
    const T* device_as(const TensorView& view) const noexcept {
        const size_t off = view.offset_bytes;
        if (!device_.data || off > device_.bytes || view.bytes > device_.bytes - off ||
            (off % sizeof(T)) != 0 || (view.bytes % sizeof(T)) != 0) {
            return nullptr;
        }
        return reinterpret_cast<const T*>(static_cast<const uint8_t*>(device_.data) + off);
    }

    // ---- generic lookup ----------------------------------------------------------------
    const TensorView* find(std::string_view name) const noexcept;
    const TensorView& at(std::string_view name) const;  ///< throws std::out_of_range if absent

    /// One row of a [rows, R] pass_delta / g_*_pass tensor.  Row index is 0-based.
    static const float* pass_row(const TensorView* view, size_t row) noexcept;

    // ---- typed accessors ----------------------------------------------------------------
    EntryTensors entry() const;
    MixerTensors mixer(int core_step) const;

    /// Full module prefix, e.g. "core_steps.0.layer.linear_attn.in_proj_a".
    LoraTensors lora(std::string_view module_prefix) const;
    /// Convenience: builds "core_steps.<step>.<suffix>", e.g. suffix="layer.mlp.gate".
    LoraTensors lora(int core_step, std::string_view suffix) const;

    /// Full module prefixes actually present in a core step / coda layer.
    std::vector<std::string> core_modules(int core_step) const;
    std::vector<std::string> coda_modules(int layer) const;
    LoraTensors coda_module(int layer, std::string_view suffix) const;

    BridgeTensors bridge(int layer) const;
    std::vector<int> core_steps() const;
    std::vector<int> coda_layers() const;
    std::vector<int> bridge_layers() const;

private:
    void clear();
    void build_groups();

    LoadOptions options_{};
    LoopAdapterLoadReport report_{};
    LoopConfig config_{};
    std::vector<float> blob_;
    std::vector<TensorView> tensors_;
    std::map<std::string, size_t, std::less<>> index_;
    std::map<int, std::vector<std::string>> core_modules_;
    std::map<int, std::vector<std::string>> coda_modules_;
    std::vector<int> core_steps_;
    std::vector<int> coda_layers_;
    std::vector<int> bridge_layers_;
    DeviceAllocation device_{};
    DeviceOps* device_ops_ = nullptr;
};

}  // namespace strata::core
