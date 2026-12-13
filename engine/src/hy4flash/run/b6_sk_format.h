// b6_sk_format.h - on-disk container for the repacked B6 drafter weights.
//
// The B6 checkpoint is BF16 safetensors.  gfx906 has no BF16 math, and the
// raw-fp16 path (hy4_b6_kernels.hip.h) needs ~17 ms per draft step, over the
// ~7.6 ms budget.  Repacking once with tools/b6_repack.cpp (a host port of
// tools/squant/codecs.py:encode_sk) lets the loader hand S_K pointers to the
// engine's existing linear_h_multi / moe_experts kernels.
//
// Layout (all little-endian, x86 host):
//   [SkFileHeader] [count x SkTensor] [pad to 64 B] [count x tensor payload]
// Offsets in SkTensor are relative to SkFileHeader::data_off.  No mallocs or
// allocations are needed when loading: one device allocation for all data.
#pragma once
#include <cstdint>

namespace hy4 { namespace b6 {

enum SkFmt : uint8_t { SKF_S2 = 2, SKF_S3 = 3, SKF_S4 = 4, SKF_S5 = 5, SKF_S6 = 6, SKF_S8 = 8, SKF_F32 = 101 };

struct SkFileHeader {
    char magic[8];        // "B6SKv1\0\0"
    uint32_t version;     // 1
    uint32_t count;
    uint64_t data_off;    // absolute byte offset of the first payload
};

struct SkTensor {
    char name[128];
    uint8_t fmt;          // SkFmt
    uint8_t ndim;
    uint16_t flags;       // 0
    int64_t dims[4];      // trailing dims; unused entries are 0
    uint64_t off;         // relative to data_off
    uint64_t nbytes;      // exact size of the S_K or F32 payload
};

constexpr uint32_t B6SK_VERSION = 1;
inline constexpr int sk_sb_bytes(int fmt) {
    return fmt == 2 ? 70 : fmt == 3 ? 102 : fmt == 4 ? 134 : fmt == 5 ? 166 :
           fmt == 6 ? 198 : fmt == 8 ? 262 : 0;
}

}} // namespace hy4::b6
