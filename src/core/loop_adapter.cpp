// src/core/loop_adapter.cpp - host-only safetensors/config loader for the looped adapter.
// See include/strata/core/loop_adapter.hpp for the public API and invariants.
//
// The two JSON documents (safetensors header and ckpt_final.json) are read by the tiny
// self-contained JParser below.  Tensor bytes are read straight into one std::vector<float>;
// TensorView objects are offsets into that vector.  Nothing here links against torch, numpy,
// HIP or CUDA.
#include "strata/core/loop_adapter.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace strata::core {
namespace {

// ---------------------------------------------------------------------------------------------
// Minimal JSON reader (objects, arrays, numbers, strings, bool, null).  Only used at load time.
// ---------------------------------------------------------------------------------------------
struct JMember;  // forward declaration (JValue holds vector<JMember>)
struct JValue {
    enum class Kind { Null, Bool, Number, String, Array, Object };

    Kind kind = Kind::Null;
    bool boolean = false;
    double number = 0.0;
    std::string text;
    std::vector<JValue> array;
    std::vector<JMember> object;

    const JValue* member(std::string_view key) const noexcept;
};
struct JMember {
    std::string first;
    JValue second;
    JMember(std::string k, JValue v) : first(std::move(k)), second(std::move(v)) {}
};
inline const JValue* JValue::member(std::string_view key) const noexcept {
    if (kind != Kind::Object) return nullptr;
    for (const auto& kv : object) if (kv.first == key) return &kv.second;
    return nullptr;
}

void append_utf8(uint32_t cp, std::string* out) {
    if (cp <= 0x7f) {
        out->push_back(static_cast<char>(cp));
    } else if (cp <= 0x7ff) {
        out->push_back(static_cast<char>(0xc0 | (cp >> 6)));
        out->push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else if (cp <= 0xffff) {
        out->push_back(static_cast<char>(0xe0 | (cp >> 12)));
        out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
        out->push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else {
        out->push_back(static_cast<char>(0xf0 | (cp >> 18)));
        out->push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3f)));
        out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
        out->push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    }
}

class JParser {
public:
    JParser(const char* data, size_t size) noexcept : s_(data), n_(size) {}

    bool parse(JValue* out, std::string* err) {
        skip_ws();
        if (!value(0, out, err)) return false;
        skip_ws();
        if (p_ != n_) return fail(err, "trailing characters in JSON");
        return true;
    }

private:
    static bool fail(std::string* err, const char* msg) {
        if (err) *err = msg;
        return false;
    }

    void skip_ws() noexcept {
        while (p_ < n_ && (s_[p_] == ' ' || s_[p_] == '\t' || s_[p_] == '\n' || s_[p_] == '\r')) {
            ++p_;
        }
    }

    static bool digit(char c) noexcept { return c >= '0' && c <= '9'; }

    bool value(int depth, JValue* out, std::string* err) {
        if (depth > 32) return fail(err, "JSON nesting too deep");
        if (p_ >= n_) return fail(err, "unexpected end of JSON");
        const char c = s_[p_];
        if (c == '{') return object(depth, out, err);
        if (c == '[') return array(depth, out, err);
        if (c == '"') {
            out->kind = JValue::Kind::String;
            return string(&out->text, err);
        }
        if (c == 't') return literal("true", JValue::Kind::Bool, true, out, err);
        if (c == 'f') return literal("false", JValue::Kind::Bool, false, out, err);
        if (c == 'n') return literal("null", JValue::Kind::Null, false, out, err);
        if (c == '-' || digit(c)) return number(out, err);
        return fail(err, "unexpected character in JSON");
    }

    bool literal(const char* lit, JValue::Kind kind, bool b, JValue* out, std::string* err) {
        const size_t len = std::strlen(lit);
        if (p_ + len > n_ || std::memcmp(s_ + p_, lit, len) != 0) {
            return fail(err, "invalid JSON literal");
        }
        p_ += len;
        out->kind = kind;
        out->boolean = b;
        return true;
    }

    bool hex4(uint32_t* out, std::string* err) {
        if (p_ + 4 > n_) return fail(err, "truncated JSON unicode escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = s_[p_++];
            v <<= 4;
            if (digit(c)) {
                v |= static_cast<uint32_t>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                v |= static_cast<uint32_t>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                v |= static_cast<uint32_t>(c - 'A' + 10);
            } else {
                return fail(err, "invalid JSON unicode escape");
            }
        }
        *out = v;
        return true;
    }

    bool string(std::string* out, std::string* err) {
        if (p_ >= n_ || s_[p_] != '"') return fail(err, "expected JSON string");
        ++p_;
        out->clear();
        while (p_ < n_) {
            const uint8_t c = static_cast<uint8_t>(s_[p_++]);
            if (c == '"') return true;
            if (c == '\\') {
                if (p_ >= n_) break;
                const char e = s_[p_++];
                switch (e) {
                    case '"': out->push_back('"'); break;
                    case '\\': out->push_back('\\'); break;
                    case '/': out->push_back('/'); break;
                    case 'b': out->push_back('\b'); break;
                    case 'f': out->push_back('\f'); break;
                    case 'n': out->push_back('\n'); break;
                    case 'r': out->push_back('\r'); break;
                    case 't': out->push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!hex4(&cp, err)) return false;
                        if (cp >= 0xd800 && cp <= 0xdbff) {
                            if (p_ + 2 > n_ || s_[p_] != '\\' || s_[p_ + 1] != 'u') {
                                return fail(err, "bad JSON surrogate pair");
                            }
                            p_ += 2;
                            uint32_t lo = 0;
                            if (!hex4(&lo, err)) return false;
                            if (lo < 0xdc00 || lo > 0xdfff) return fail(err, "bad JSON surrogate pair");
                            cp = 0x10000 + ((cp - 0xd800) << 10) + (lo - 0xdc00);
                        }
                        append_utf8(cp, out);
                        break;
                    }
                    default: return fail(err, "invalid JSON escape");
                }
            } else {
                if (c < 0x20) return fail(err, "control character in JSON string");
                out->push_back(static_cast<char>(c));
            }
        }
        return fail(err, "unterminated JSON string");
    }

    bool number(JValue* out, std::string* err) {
        const size_t start = p_;
        if (s_[p_] == '-') ++p_;
        if (p_ >= n_) return fail(err, "truncated JSON number");
        if (s_[p_] == '0') {
            ++p_;
        } else if (s_[p_] >= '1' && s_[p_] <= '9') {
            while (p_ < n_ && digit(s_[p_])) ++p_;
        } else {
            return fail(err, "invalid JSON number");
        }
        if (p_ < n_ && s_[p_] == '.') {
            ++p_;
            if (p_ >= n_ || !digit(s_[p_])) return fail(err, "invalid JSON fraction");
            while (p_ < n_ && digit(s_[p_])) ++p_;
        }
        if (p_ < n_ && (s_[p_] == 'e' || s_[p_] == 'E')) {
            ++p_;
            if (p_ < n_ && (s_[p_] == '+' || s_[p_] == '-')) ++p_;
            if (p_ >= n_ || !digit(s_[p_])) return fail(err, "invalid JSON exponent");
            while (p_ < n_ && digit(s_[p_])) ++p_;
        }
        const std::string text(s_ + start, p_ - start);
        char* end = nullptr;
        const double d = std::strtod(text.c_str(), &end);
        if (end != text.c_str() + text.size() || !std::isfinite(d)) {
            return fail(err, "invalid JSON number");
        }
        out->kind = JValue::Kind::Number;
        out->number = d;
        return true;
    }

    bool object(int depth, JValue* out, std::string* err) {
        ++p_;  // '{'
        out->kind = JValue::Kind::Object;
        skip_ws();
        if (p_ < n_ && s_[p_] == '}') {
            ++p_;
            return true;
        }
        for (;;) {
            skip_ws();
            std::string key;
            if (!string(&key, err)) return false;
            skip_ws();
            if (p_ >= n_ || s_[p_] != ':') return fail(err, "expected ':' in JSON object");
            ++p_;
            skip_ws();
            JValue v;
            if (!value(depth + 1, &v, err)) return false;
            out->object.emplace_back(std::move(key), std::move(v));
            skip_ws();
            if (p_ >= n_) return fail(err, "unterminated JSON object");
            if (s_[p_] == '}') {
                ++p_;
                return true;
            }
            if (s_[p_] != ',') return fail(err, "expected ',' or '}' in JSON object");
            ++p_;
        }
    }

    bool array(int depth, JValue* out, std::string* err) {
        ++p_;  // '['
        out->kind = JValue::Kind::Array;
        skip_ws();
        if (p_ < n_ && s_[p_] == ']') {
            ++p_;
            return true;
        }
        for (;;) {
            skip_ws();
            JValue v;
            if (!value(depth + 1, &v, err)) return false;
            out->array.push_back(std::move(v));
            skip_ws();
            if (p_ >= n_) return fail(err, "unterminated JSON array");
            if (s_[p_] == ']') {
                ++p_;
                return true;
            }
            if (s_[p_] != ',') return fail(err, "expected ',' or ']' in JSON array");
            ++p_;
        }
    }

    const char* s_;
    size_t n_;
    size_t p_ = 0;
};

// ---------------------------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------------------------
bool set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

bool read_file(const std::string& path, std::string* out, std::string* err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return set_err(err, "cannot open " + path);
    const std::streamoff sz = f.tellg();
    if (sz < 0) return set_err(err, "cannot size " + path);
    out->resize(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    if (sz > 0) {
        f.read(out->data(), static_cast<std::streamsize>(sz));
        if (f.gcount() != sz) return set_err(err, "short read of " + path);
    }
    return true;
}

bool json_int(const JValue& obj, const char* key, bool required, int* out, std::string* err) {
    const JValue* v = obj.member(key);
    if (!v) {
        if (required) return set_err(err, std::string("loop_config missing ") + key);
        return true;
    }
    if (v->kind != JValue::Kind::Number || std::floor(v->number) != v->number ||
        v->number < static_cast<double>(std::numeric_limits<int>::min()) ||
        v->number > static_cast<double>(std::numeric_limits<int>::max())) {
        return set_err(err, std::string("loop_config.") + key + " is not an int");
    }
    *out = static_cast<int>(v->number);
    return true;
}

bool json_double(const JValue& obj, const char* key, bool required, double* out, std::string* err) {
    const JValue* v = obj.member(key);
    if (!v) {
        if (required) return set_err(err, std::string("loop_config missing ") + key);
        return true;
    }
    if (v->kind != JValue::Kind::Number) {
        return set_err(err, std::string("loop_config.") + key + " is not a number");
    }
    *out = v->number;
    return true;
}

bool json_string(const JValue& obj, const char* key, bool required, std::string* out, std::string* err) {
    const JValue* v = obj.member(key);
    if (!v) {
        if (required) return set_err(err, std::string("loop_config missing ") + key);
        return true;
    }
    if (v->kind != JValue::Kind::String) {
        return set_err(err, std::string("loop_config.") + key + " is not a string");
    }
    *out = v->text;
    return true;
}

bool json_u64(const JValue& v, uint64_t* out, std::string* err, const char* what) {
    // 2^64 is exactly representable as a double but cannot be cast to uint64_t.
    if (v.kind != JValue::Kind::Number || v.number < 0.0 || std::floor(v.number) != v.number ||
        v.number >= std::ldexp(1.0, 64)) {
        return set_err(err, std::string(what) + " is not a non-negative integer");
    }
    *out = static_cast<uint64_t>(v.number);
    return true;
}

uint64_t fnv1a64(const void* data, size_t bytes) noexcept {
    uint64_t h = 14695981039346656037ULL;
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < bytes; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

bool parse_int_sv(std::string_view s, int* out) noexcept {
    if (s.empty()) return false;
    size_t i = 0;
    bool neg = false;
    if (s[0] == '-') {
        neg = true;
        i = 1;
    }
    if (i == s.size()) return false;
    long long v = 0;
    for (; i < s.size(); ++i) {
        if (s[i] < '0' || s[i] > '9') return false;
        v = v * 10 + (s[i] - '0');
        if (v > 1000000000LL) return false;
    }
    *out = neg ? static_cast<int>(-v) : static_cast<int>(v);
    return true;
}

std::string strip_lora_suffix(std::string_view s) {
    static constexpr std::string_view suffixes[] = {".lora_a", ".lora_b", ".pass_delta", ".rem_delta"};
    for (std::string_view suf : suffixes) {
        if (s.size() > suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0) {
            return std::string(s.substr(0, s.size() - suf.size()));
        }
    }
    return {};
}

std::string prefixed(std::string_view base, std::string_view field) {
    std::string s(base);
    s.push_back('.');
    s.append(field);
    return s;
}

uint64_t host_le_test() noexcept {
    const uint16_t one = 1;
    return *reinterpret_cast<const uint8_t*>(&one);
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// HostDeviceOps
// ---------------------------------------------------------------------------------------------
bool HostDeviceOps::alloc(size_t bytes, void** out, std::string* err) {
    if (!out) return set_err(err, "HostDeviceOps::alloc: null out");
    if (bytes == 0) return set_err(err, "HostDeviceOps::alloc: zero bytes");
    void* p = ::operator new(bytes);
    if (!p) return set_err(err, "HostDeviceOps::alloc: out of memory");
    *out = p;
    return true;
}

bool HostDeviceOps::copy_h2d(void* dst, const void* src, size_t bytes, std::string* err) {
    if (!dst || !src) return set_err(err, "HostDeviceOps::copy_h2d: null pointer");
    std::memcpy(dst, src, bytes);
    return true;
}

bool HostDeviceOps::free(void* p, std::string* err) {
    if (!p) return set_err(err, "HostDeviceOps::free: null pointer");
    ::operator delete(p);
    return true;
}

// ---------------------------------------------------------------------------------------------
// Config parsing
// ---------------------------------------------------------------------------------------------
bool LoopAdapter::parse_loop_config(const std::string& json_path, LoopConfig* out, std::string* err) {
    if (err) err->clear();
    if (!out) return set_err(err, "parse_loop_config: null output");
    std::string text;
    if (!read_file(json_path, &text, err)) return false;
    JValue root;
    if (!JParser(text.data(), text.size()).parse(&root, err)) {
        if (err) *err = "ckpt_final.json: " + *err;
        return false;
    }
    const JValue* lc = root.member("loop_config");
    if (!lc || lc->kind != JValue::Kind::Object) {
        return set_err(err, "ckpt_final.json has no loop_config object");
    }
    LoopConfig c;
    if (!json_int(*lc, "core_start", true, &c.core_start, err) ||
        !json_int(*lc, "core_end", true, &c.core_end, err) ||
        !json_int(*lc, "max_passes", true, &c.max_passes, err) ||
        !json_int(*lc, "mixer_rank", true, &c.mixer_rank, err) ||
        !json_int(*lc, "entry_rank", true, &c.entry_rank, err) ||
        !json_int(*lc, "lora_rank", true, &c.lora_rank, err)) {
        return false;
    }
    // Optional descriptive fields; their absence is not a load failure.  Keep their
    // diagnostics in a scratch string so a successful parse never leaves a stale *err.
    std::string optional_err;
    json_int(*lc, "num_passes", false, &c.num_passes, &optional_err);
    optional_err.clear();
    json_int(*lc, "coda_lora_layers", false, &c.coda_lora_layers, &optional_err);
    optional_err.clear();
    json_double(*lc, "lora_alpha", false, &c.lora_alpha, &optional_err);
    optional_err.clear();
    json_string(*lc, "lora_targets", false, &c.lora_targets, &optional_err);
    if (const JValue* taps = lc->member("dflash_tap_layers")) {
        if (taps->kind != JValue::Kind::Array) {
            return set_err(err, "loop_config.dflash_tap_layers is not an array");
        }
        for (const JValue& t : taps->array) {
            uint64_t v = 0;
            if (!json_u64(t, &v, err, "dflash_tap_layers entry") || v > 1000000) {
                return false;
            }
            c.dflash_tap_layers.push_back(static_cast<int>(v));
        }
    }
    if (c.core_start < 0 || c.core_end <= c.core_start || c.max_passes <= 1 ||
        c.mixer_rank <= 0 || c.entry_rank <= 0 || c.lora_rank <= 0) {
        return set_err(err, "loop_config has inconsistent ranks/ranges");
    }
    *out = c;
    return true;
}

// ---------------------------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------------------------
namespace {

struct TensorMeta {
    std::string name;
    std::vector<int64_t> shape;
    uint64_t start = 0;
    uint64_t end = 0;
    uint64_t bytes = 0;
};

bool read_safetensors_header(const std::string& path, size_t max_header, size_t* header_len,
                             std::string* header, std::string* err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return set_err(err, "cannot open " + path);
    uint8_t le[8] = {};
    f.read(reinterpret_cast<char*>(le), 8);
    if (f.gcount() != 8) return set_err(err, "safetensors file shorter than header prefix");
    uint64_t n = 0;
    for (int i = 0; i < 8; ++i) n |= static_cast<uint64_t>(le[i]) << (8 * i);
    if (n > max_header) return set_err(err, "safetensors header too large");
    if (n > static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max())) {
        return set_err(err, "safetensors header exceeds streamsize");
    }
    header->resize(static_cast<size_t>(n));
    if (n > 0) {
        f.read(header->data(), static_cast<std::streamsize>(n));
        if (f.gcount() != static_cast<std::streamsize>(n)) {
            return set_err(err, "short safetensors header read");
        }
    }
    *header_len = static_cast<size_t>(n);
    return true;
}

bool meta_from_json(const std::string& name, const JValue& v, uint64_t data_bytes, bool f32_only,
                    TensorMeta* m, std::string* err) {
    if (v.kind != JValue::Kind::Object) {
        return set_err(err, "safetensors entry " + name + " is not an object");
    }
    const JValue* dtype = v.member("dtype");
    if (!dtype || dtype->kind != JValue::Kind::String) {
        return set_err(err, "safetensors entry " + name + " has no dtype");
    }
    if (dtype->text != "F32") {
        if (f32_only) return set_err(err, "unsupported dtype " + dtype->text + " for " + name);
        return set_err(err, "only F32 tensors are supported (" + name + ")");
    }
    const JValue* shape = v.member("shape");
    if (!shape || shape->kind != JValue::Kind::Array) {
        return set_err(err, "safetensors entry " + name + " has no shape");
    }
    uint64_t numel = 1;
    for (const JValue& d : shape->array) {
        uint64_t dim = 0;
        if (!json_u64(d, &dim, err, "shape dim") || dim == 0 ||
            dim > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            return set_err(err, "invalid shape dim in " + name);
        }
        if (numel > std::numeric_limits<uint64_t>::max() / dim) {
            return set_err(err, "shape overflow in " + name);
        }
        numel *= dim;
        m->shape.push_back(static_cast<int64_t>(dim));
    }
    if (shape->array.empty() || numel > std::numeric_limits<uint64_t>::max() / 4) {
        return set_err(err, "invalid shape in " + name);
    }
    const JValue* off = v.member("data_offsets");
    if (!off || off->kind != JValue::Kind::Array || off->array.size() != 2) {
        return set_err(err, "safetensors entry " + name + " has no data_offsets");
    }
    if (!json_u64(off->array[0], &m->start, err, "data_offsets[0]") ||
        !json_u64(off->array[1], &m->end, err, "data_offsets[1]")) {
        return false;
    }
    m->name = name;
    m->bytes = numel * 4;
    if (m->start > m->end || m->end > data_bytes || m->end - m->start != m->bytes) {
        return set_err(err, "data_offsets disagree with shape for " + name);
    }
    return true;
}

}  // namespace

bool LoopAdapter::load(const std::string& safetensors_path, const std::string& json_path,
                       std::string* err, const LoadOptions& options) {
    clear();
    if (err) err->clear();
    if (host_le_test() != 1) return set_err(err, "safetensors F32 requires a little-endian host");
    options_ = options;

    LoopConfig cfg;
    if (!parse_loop_config(json_path, &cfg, err)) return false;

    size_t header_len = 0;
    std::string header;
    if (!read_safetensors_header(safetensors_path, options_.max_header_bytes, &header_len, &header, err)) {
        return false;
    }
    JValue root;
    if (!JParser(header.data(), header.size()).parse(&root, err)) {
        if (err) *err = "safetensors header: " + *err;
        return false;
    }
    if (root.kind != JValue::Kind::Object) {
        return set_err(err, "safetensors header is not a JSON object");
    }

    std::ifstream sized(safetensors_path, std::ios::binary | std::ios::ate);
    if (!sized) return set_err(err, "cannot size " + safetensors_path);
    const std::streamoff file_size = sized.tellg();
    if (file_size < 0 || static_cast<uint64_t>(file_size) < 8 + header_len) {
        return set_err(err, "safetensors file too short for its header");
    }
    const uint64_t data_bytes = static_cast<uint64_t>(file_size) - 8 - header_len;
    if (data_bytes == 0 || (data_bytes % 4) != 0 ||
        data_bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return set_err(err, "invalid safetensors data size");
    }

    std::vector<TensorMeta> metas;
    metas.reserve(root.object.size());
    std::set<std::string> names;
    for (const auto& kv : root.object) {
        if (kv.first == "__metadata__") continue;
        if (kv.first.empty()) return set_err(err, "empty tensor name");
        if (!names.insert(kv.first).second) return set_err(err, "duplicate tensor name " + kv.first);
        TensorMeta m;
        if (!meta_from_json(kv.first, kv.second, data_bytes, options_.expect_f32_only, &m, err)) {
            return false;
        }
        metas.push_back(std::move(m));
    }
    if (options_.expected_tensors && metas.size() != options_.expected_tensors) {
        return set_err(err, "tensor count " + std::to_string(metas.size()) + " != expected " +
                                std::to_string(options_.expected_tensors));
    }

    std::sort(metas.begin(), metas.end(), [](const TensorMeta& a, const TensorMeta& b) {
        return a.start < b.start;
    });
    if (options_.verify_contiguity) {
        uint64_t cursor = 0;
        for (const TensorMeta& m : metas) {
            if (m.start != cursor) {
                return set_err(err, "tensor offsets are not contiguous at " + m.name);
            }
            cursor = m.end;
        }
        if (cursor != data_bytes) return set_err(err, "tensor offsets do not cover the data section");
    }

    // One host allocation for every tensor.
    blob_.resize(static_cast<size_t>(data_bytes / 4));
    std::ifstream data(safetensors_path, std::ios::binary);
    if (!data) return set_err(err, "cannot reopen " + safetensors_path);
    data.seekg(static_cast<std::streamoff>(8 + header_len), std::ios::beg);
    data.read(reinterpret_cast<char*>(blob_.data()), static_cast<std::streamsize>(data_bytes));
    if (data.gcount() != static_cast<std::streamsize>(data_bytes)) {
        return set_err(err, "short tensor data read");
    }

    tensors_.clear();
    index_.clear();
    tensors_.reserve(metas.size());
    for (const TensorMeta& m : metas) {
        TensorView v;
        v.name = m.name;
        v.dtype = TensorDType::F32;
        v.shape = m.shape;
        v.offset_bytes = static_cast<size_t>(m.start);
        v.numel = static_cast<size_t>(m.bytes / 4);
        v.bytes = static_cast<size_t>(m.bytes);
        v.host = blob_.data() + m.start / 4;
        index_.emplace(v.name, tensors_.size());
        tensors_.push_back(std::move(v));
    }

    config_ = cfg;
    build_groups();

    auto first = std::min_element(tensors_.begin(), tensors_.end(),
                                  [](const TensorView& a, const TensorView& b) { return a.name < b.name; });
    auto last = std::max_element(tensors_.begin(), tensors_.end(),
                                 [](const TensorView& a, const TensorView& b) { return a.name < b.name; });
    report_.tensor_count = tensors_.size();
    report_.header_bytes = header_len;
    report_.data_bytes = static_cast<size_t>(data_bytes);
    report_.core_start = cfg.core_start;
    report_.core_end = cfg.core_end;
    report_.max_passes = cfg.max_passes;
    report_.mixer_rank = cfg.mixer_rank;
    report_.entry_rank = cfg.entry_rank;
    report_.lora_rank = cfg.lora_rank;
    report_.data_fnv1a64 = fnv1a64(blob_.data(), blob_.size() * sizeof(float));
    report_.entry_tensors = static_cast<size_t>(std::count_if(tensors_.begin(), tensors_.end(), [](const TensorView& v) {
        return v.name.rfind("workspace_entry.", 0) == 0;
    }));
    report_.core_tensors = static_cast<size_t>(std::count_if(tensors_.begin(), tensors_.end(), [](const TensorView& v) {
        return v.name.rfind("core_steps.", 0) == 0;
    }));
    report_.coda_tensors = static_cast<size_t>(std::count_if(tensors_.begin(), tensors_.end(), [](const TensorView& v) {
        return v.name.rfind("coda.", 0) == 0;
    }));
    report_.bridge_tensors = static_cast<size_t>(std::count_if(tensors_.begin(), tensors_.end(), [](const TensorView& v) {
        return v.name.rfind("dflash_bridges.", 0) == 0;
    }));
    report_.core_steps = core_steps_.size();
    report_.coda_layers = coda_layers_.size();
    report_.bridge_layers = bridge_layers_.size();
    if (first != tensors_.end()) {
        report_.first_name = first->name;
        report_.first_shape = first->shape;
    }
    if (last != tensors_.end()) {
        report_.last_name = last->name;
        report_.last_shape = last->shape;
    }
    for (const TensorView& v : tensors_) {
        if (v.name.size() > 11 && v.name.compare(v.name.size() - 11, 11, ".pass_delta") == 0) {
            report_.pass_rows = static_cast<size_t>(v.dim(0));
            break;
        }
    }
    if (options_.print_summary) std::cout << report_.summary();
    return true;
}

void LoopAdapter::build_groups() {
    core_modules_.clear();
    coda_modules_.clear();
    core_steps_.clear();
    coda_layers_.clear();
    bridge_layers_.clear();

    std::set<int> core, coda, bridges;
    for (const TensorView& v : tensors_) {
        const std::string_view n(v.name);
        const size_t dot = n.find('.');
        if (dot == std::string_view::npos) continue;
        const std::string_view group = n.substr(0, dot);
        if (group == "core_steps" || group == "coda") {
            const size_t dot2 = n.find('.', dot + 1);
            if (dot2 == std::string_view::npos) continue;
            int idx = 0;
            if (!parse_int_sv(n.substr(dot + 1, dot2 - dot - 1), &idx)) continue;
            const std::string module = strip_lora_suffix(n.substr(dot2 + 1));
            if (module.empty()) continue;
            auto& map = (group == "core_steps") ? core_modules_ : coda_modules_;
            map[idx].push_back(module);
            (group == "core_steps" ? core : coda).insert(idx);
        } else if (group == "dflash_bridges") {
            std::string_view rest = n.substr(dot + 1);
            const size_t und = rest.find("layer_");
            if (und != 0) continue;
            const size_t dot3 = rest.find('.', 6);
            if (dot3 == std::string_view::npos) continue;
            int idx = 0;
            if (!parse_int_sv(rest.substr(6, dot3 - 6), &idx)) continue;
            bridges.insert(idx);
        }
    }
    for (auto& kv : core_modules_) {
        auto& mods = kv.second;
        std::sort(mods.begin(), mods.end());
        mods.erase(std::unique(mods.begin(), mods.end()), mods.end());
    }
    for (auto& kv : coda_modules_) {
        auto& mods = kv.second;
        std::sort(mods.begin(), mods.end());
        mods.erase(std::unique(mods.begin(), mods.end()), mods.end());
    }
    core_steps_.assign(core.begin(), core.end());
    coda_layers_.assign(coda.begin(), coda.end());
    bridge_layers_.assign(bridges.begin(), bridges.end());
}

void LoopAdapter::clear() {
    if (device_.data && device_ops_) {
        std::string ignored;
        device_ops_->free(device_.data, &ignored);
    }
    device_ = DeviceAllocation{};
    device_ops_ = nullptr;
    blob_.clear();
    blob_.shrink_to_fit();
    tensors_.clear();
    index_.clear();
    core_modules_.clear();
    coda_modules_.clear();
    core_steps_.clear();
    coda_layers_.clear();
    bridge_layers_.clear();
    report_ = LoopAdapterLoadReport{};
    config_ = LoopConfig{};
}

LoopAdapter::~LoopAdapter() { clear(); }

namespace {
LoopAdapter* g_fn_loop_adapter = nullptr;
int g_fn_adapter_pass = 0;
int g_fn_adapter_total_passes = 1;
LoopAdapter* g_fn_adapter_per_dev[16] = {};
}

LoopAdapter* fn_loop_adapter() noexcept { return g_fn_loop_adapter; }
void set_fn_loop_adapter(LoopAdapter* adapter) noexcept { g_fn_loop_adapter = adapter; }
LoopAdapter* fn_loop_adapter_for_device(int device) noexcept {
    return (device >= 0 && device < 16) ? g_fn_adapter_per_dev[device] : nullptr;
}
void set_fn_loop_adapter_for_device(int device, LoopAdapter* adapter) noexcept {
    if (device >= 0 && device < 16) g_fn_adapter_per_dev[device] = adapter;
}
int fn_adapter_pass() noexcept { return g_fn_adapter_pass; }
int fn_adapter_total_passes() noexcept { return g_fn_adapter_total_passes; }
void set_fn_adapter_pass(int pass, int total_passes) noexcept {
    g_fn_adapter_pass = pass;
    g_fn_adapter_total_passes = total_passes > 0 ? total_passes : 1;
}
int64_t fn_adapter_core_lo() noexcept {
    return g_fn_loop_adapter != nullptr ? g_fn_loop_adapter->config().core_start : 0;
}
int64_t fn_adapter_core_hi() noexcept {
    return g_fn_loop_adapter != nullptr ? g_fn_loop_adapter->config().core_end : 0;
}

// ---------------------------------------------------------------------------------------------
// Device allocation
// ---------------------------------------------------------------------------------------------
bool LoopAdapter::upload(DeviceOps& ops, std::string* err) {
    if (!loaded()) return set_err(err, "upload before load");
    if (device_.data) return set_err(err, "already uploaded; release_device() first");
    const size_t bytes = host_bytes();
    void* p = nullptr;
    if (!ops.alloc(bytes, &p, err)) return false;
    if (!p) return set_err(err, "DeviceOps::alloc returned null");
    if (!ops.copy_h2d(p, blob_.data(), bytes, err)) {
        std::string ignored;
        ops.free(p, &ignored);
        return false;
    }
    device_.data = p;
    device_.bytes = bytes;
    device_ops_ = &ops;
    return true;
}

bool LoopAdapter::release_device(std::string* err) {
    if (!device_.data) return true;
    DeviceOps* ops = device_ops_;
    void* p = device_.data;
    device_ = DeviceAllocation{};
    device_ops_ = nullptr;
    if (!ops) return set_err(err, "device allocation has no owning DeviceOps");
    return ops->free(p, err);
}

// ---------------------------------------------------------------------------------------------
// Lookups and typed accessors
// ---------------------------------------------------------------------------------------------
const TensorView* LoopAdapter::find(std::string_view name) const noexcept {
    const auto it = index_.find(name);
    return it == index_.end() ? nullptr : &tensors_[it->second];
}

const TensorView& LoopAdapter::at(std::string_view name) const {
    const TensorView* v = find(name);
    if (!v) throw std::out_of_range("LoopAdapter: no tensor " + std::string(name));
    return *v;
}

const float* LoopAdapter::pass_row(const TensorView* view, size_t row) noexcept {
    if (!view || !view->host || view->rank() != 2) return nullptr;
    if (view->shape[0] <= 0 || row >= static_cast<size_t>(view->shape[0])) return nullptr;
    return view->host + row * static_cast<size_t>(view->shape[1]);
}

EntryTensors LoopAdapter::entry() const {
    EntryTensors e;
    const std::string p = "workspace_entry.";
    e.entry_a = find(p + "entry_a");
    e.entry_b = find(p + "entry_b");
    e.g_mix_base = find(p + "g_mix_base");
    e.g_mix_pass = find(p + "g_mix_pass");
    e.g_mix_rem = find(p + "g_mix_rem");
    e.g_state_base = find(p + "g_state_base");
    e.g_state_pass = find(p + "g_state_pass");
    e.g_state_rem = find(p + "g_state_rem");
    e.norm_a = find(p + "norm_a.weight");
    e.norm_s = find(p + "norm_s.weight");
    return e;
}

MixerTensors LoopAdapter::mixer(int core_step) const {
    MixerTensors m;
    const std::string p = "core_steps." + std::to_string(core_step) + ".mixer.";
    m.delta_kappa = find(p + "delta_kappa");
    m.dkappa_pass = find(p + "dkappa_pass");
    m.dkappa_rem = find(p + "dkappa_rem");
    m.gamma = find(p + "gamma");
    m.gamma_pass = find(p + "gamma_pass");
    m.gamma_rem = find(p + "gamma_rem");
    m.mix_a = find(p + "mix_a");
    m.mix_b = find(p + "mix_b");
    m.norm_weight = find(p + "norm.weight");
    return m;
}

LoraTensors LoopAdapter::lora(std::string_view module_prefix) const {
    LoraTensors l;
    l.lora_a = find(prefixed(module_prefix, "lora_a"));
    l.lora_b = find(prefixed(module_prefix, "lora_b"));
    l.pass_delta = find(prefixed(module_prefix, "pass_delta"));
    l.rem_delta = find(prefixed(module_prefix, "rem_delta"));
    return l;
}

LoraTensors LoopAdapter::lora(int core_step, std::string_view suffix) const {
    std::string p = "core_steps." + std::to_string(core_step) + ".";
    p.append(suffix);
    return lora(p);
}

std::vector<std::string> LoopAdapter::core_modules(int core_step) const {
    const auto it = core_modules_.find(core_step);
    return it == core_modules_.end() ? std::vector<std::string>{} : it->second;
}

std::vector<std::string> LoopAdapter::coda_modules(int layer) const {
    const auto it = coda_modules_.find(layer);
    return it == coda_modules_.end() ? std::vector<std::string>{} : it->second;
}

LoraTensors LoopAdapter::coda_module(int layer, std::string_view suffix) const {
    std::string p = "coda." + std::to_string(layer) + ".";
    p.append(suffix);
    return lora(p);
}

BridgeTensors LoopAdapter::bridge(int layer) const {
    BridgeTensors b;
    const std::string p = "dflash_bridges.layer_" + std::to_string(layer) + ".";
    b.norm = find(p + "norm.weight");
    b.proj_a = find(p + "proj_a");
    b.proj_b = find(p + "proj_b");
    return b;
}

std::vector<int> LoopAdapter::core_steps() const { return core_steps_; }
std::vector<int> LoopAdapter::coda_layers() const { return coda_layers_; }
std::vector<int> LoopAdapter::bridge_layers() const { return bridge_layers_; }

// ---------------------------------------------------------------------------------------------
// Summary
// ---------------------------------------------------------------------------------------------
std::string LoopAdapterLoadReport::summary() const {
    std::ostringstream o;
    o << "LoopAdapter summary\n"
      << "  loop_config  : core " << core_start << ".." << core_end << ", max_passes " << max_passes
      << ", ranks mixer/entry/lora " << mixer_rank << '/' << entry_rank << '/' << lora_rank << "\n"
      << "  tensors      : " << tensor_count << " F32, header " << header_bytes << " B, data "
      << data_bytes << " B (" << std::fixed << std::setprecision(2) << double(data_bytes) / 1048576.0
      << " MiB)\n"
      << "  data FNV1a64 : 0x" << std::hex << data_fnv1a64 << std::dec << "\n"
      << "  groups       : workspace_entry " << entry_tensors << ", core_steps " << core_tensors
      << " (" << core_steps << " steps), coda " << coda_tensors << " (" << coda_layers
      << " layers), bridges " << bridge_tensors << " (" << bridge_layers << " layers)\n"
      << "  pass rows    : " << pass_rows << "\n"
      << "  first        : " << first_name << " [";
    for (size_t i = 0; i < first_shape.size(); ++i) {
        if (i) o << ',';
        o << first_shape[i];
    }
    o << "]\n  last         : " << last_name << " [";
    for (size_t i = 0; i < last_shape.size(); ++i) {
        if (i) o << ',';
        o << last_shape[i];
    }
    o << "]\n";
    return o.str();
}

}  // namespace strata::core
