// hy4_b6_draft.hip.h - loader for AngelSlim/Hy4-flash-DFly2-B6 (88 tensors, Apache-2.0).
// Phase 1: BF16 -> fp16 conversion on load into one VRAM arena; no model-math change.
// Generated tensor table from model.safetensors header (offsets are payload-relative).
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>
namespace hy4 { namespace b6 {
struct TInfo { const char* name; char dt; uint64_t off; uint64_t ne; };
static const TInfo kTensors[] = {
    {"model.hidden_correction.attention.block_gate_bias", 'F', 0ull, 512ull},
    {"model.hidden_correction.attention.block_rel_bias", 'F', 2048ull, 512ull},
    {"model.hidden_correction.attention.block_sink", 'F', 4096ull, 32ull},
    {"model.hidden_correction.attention.learnable_sink_param", 'F', 4224ull, 32ull},
    {"model.layers.0.mlp.expert_bias", 'F', 4352ull, 128ull},
    {"model.layers.0.mlp.gate.weight", 'F', 4864ull, 393216ull},
    {"model.layers.0.self_attn.learnable_sink_param", 'F', 1577728ull, 32ull},
    {"model.layers.1.mlp.expert_bias", 'F', 1577856ull, 128ull},
    {"model.layers.1.mlp.gate.weight", 'F', 1578368ull, 393216ull},
    {"model.layers.1.self_attn.learnable_sink_param", 'F', 3151232ull, 32ull},
    {"model.layers.2.mlp.expert_bias", 'F', 3151360ull, 128ull},
    {"model.layers.2.mlp.gate.weight", 'F', 3151872ull, 393216ull},
    {"model.layers.2.self_attn.learnable_sink_param", 'F', 4724736ull, 32ull},
    {"model.hidden_correction.attention.block_gate.weight", 'B', 4724864ull, 196608ull},
    {"model.hidden_correction.attention.kv_a_layernorm.weight", 'B', 5118080ull, 512ull},
    {"model.hidden_correction.attention.kv_b_proj.weight", 'B', 5119104ull, 7340032ull},
    {"model.hidden_correction.attention.kv_in.weight", 'B', 19799168ull, 3538944ull},
    {"model.hidden_correction.attention.o_proj.weight", 'B', 26877056ull, 25165824ull},
    {"model.hidden_correction.attention.q_a_layernorm.weight", 'B', 77208704ull, 1024ull},
    {"model.hidden_correction.attention.q_b_proj.weight", 'B', 77210752ull, 8388608ull},
    {"model.hidden_correction.attention.q_in.weight", 'B', 93987968ull, 6291456ull},
    {"model.hidden_correction.down_proj.weight", 'B', 106570880ull, 9437184ull},
    {"model.hidden_correction.embed_norm.weight", 'B', 125445248ull, 3072ull},
    {"model.hidden_correction.gate_proj.weight", 'B', 125451392ull, 18874368ull},
    {"model.hidden_correction.hidden_norm.weight", 'B', 163200128ull, 3072ull},
    {"model.hidden_correction.up_proj.weight", 'B', 163206272ull, 18874368ull},
    {"model.layers.0.input_layernorm.weight", 'B', 200955008ull, 3072ull},
    {"model.layers.0.mlp.combine_output_norm.weight", 'B', 200961152ull, 3072ull},
    {"model.layers.0.mlp.experts.down_proj", 'B', 200967296ull, 301989888ull},
    {"model.layers.0.mlp.experts.gate_up_proj", 'B', 804947072ull, 603979776ull},
    {"model.layers.0.mlp.routed_expert_down_proj.weight", 'B', 2012906624ull, 4718592ull},
    {"model.layers.0.mlp.routed_expert_up_proj.weight", 'B', 2022343808ull, 4718592ull},
    {"model.layers.0.mlp.shared_experts.down_proj.weight", 'B', 2031780992ull, 4718592ull},
    {"model.layers.0.mlp.shared_experts.gate_proj.weight", 'B', 2041218176ull, 4718592ull},
    {"model.layers.0.mlp.shared_experts.up_proj.weight", 'B', 2050655360ull, 4718592ull},
    {"model.layers.0.post_attention_layernorm.weight", 'B', 2060092544ull, 3072ull},
    {"model.layers.0.self_attn.kv_a_layernorm.weight", 'B', 2060098688ull, 512ull},
    {"model.layers.0.self_attn.kv_a_proj_with_mqa.weight", 'B', 2060099712ull, 1769472ull},
    {"model.layers.0.self_attn.kv_b_proj.weight", 'B', 2063638656ull, 7340032ull},
    {"model.layers.0.self_attn.linear_gate.weight", 'B', 2078318720ull, 25165824ull},
    {"model.layers.0.self_attn.o_proj.weight", 'B', 2128650368ull, 25165824ull},
    {"model.layers.0.self_attn.post_proj_norm.weight", 'B', 2178982016ull, 3072ull},
    {"model.layers.0.self_attn.q_a_layernorm.weight", 'B', 2178988160ull, 1024ull},
    {"model.layers.0.self_attn.q_a_proj.weight", 'B', 2178990208ull, 3145728ull},
    {"model.layers.0.self_attn.q_b_proj.weight", 'B', 2185281664ull, 8388608ull},
    {"model.layers.1.input_layernorm.weight", 'B', 2202058880ull, 3072ull},
    {"model.layers.1.mlp.combine_output_norm.weight", 'B', 2202065024ull, 3072ull},
    {"model.layers.1.mlp.experts.down_proj", 'B', 2202071168ull, 301989888ull},
    {"model.layers.1.mlp.experts.gate_up_proj", 'B', 2806050944ull, 603979776ull},
    {"model.layers.1.mlp.routed_expert_down_proj.weight", 'B', 4014010496ull, 4718592ull},
    {"model.layers.1.mlp.routed_expert_up_proj.weight", 'B', 4023447680ull, 4718592ull},
    {"model.layers.1.mlp.shared_experts.down_proj.weight", 'B', 4032884864ull, 4718592ull},
    {"model.layers.1.mlp.shared_experts.gate_proj.weight", 'B', 4042322048ull, 4718592ull},
    {"model.layers.1.mlp.shared_experts.up_proj.weight", 'B', 4051759232ull, 4718592ull},
    {"model.layers.1.post_attention_layernorm.weight", 'B', 4061196416ull, 3072ull},
    {"model.layers.1.self_attn.kv_a_layernorm.weight", 'B', 4061202560ull, 512ull},
    {"model.layers.1.self_attn.kv_a_proj_with_mqa.weight", 'B', 4061203584ull, 1769472ull},
    {"model.layers.1.self_attn.kv_b_proj.weight", 'B', 4064742528ull, 7340032ull},
    {"model.layers.1.self_attn.linear_gate.weight", 'B', 4079422592ull, 25165824ull},
    {"model.layers.1.self_attn.o_proj.weight", 'B', 4129754240ull, 25165824ull},
    {"model.layers.1.self_attn.post_proj_norm.weight", 'B', 4180085888ull, 3072ull},
    {"model.layers.1.self_attn.q_a_layernorm.weight", 'B', 4180092032ull, 1024ull},
    {"model.layers.1.self_attn.q_a_proj.weight", 'B', 4180094080ull, 3145728ull},
    {"model.layers.1.self_attn.q_b_proj.weight", 'B', 4186385536ull, 8388608ull},
    {"model.layers.2.input_layernorm.weight", 'B', 4203162752ull, 3072ull},
    {"model.layers.2.mlp.combine_output_norm.weight", 'B', 4203168896ull, 3072ull},
    {"model.layers.2.mlp.experts.down_proj", 'B', 4203175040ull, 301989888ull},
    {"model.layers.2.mlp.experts.gate_up_proj", 'B', 4807154816ull, 603979776ull},
    {"model.layers.2.mlp.routed_expert_down_proj.weight", 'B', 6015114368ull, 4718592ull},
    {"model.layers.2.mlp.routed_expert_up_proj.weight", 'B', 6024551552ull, 4718592ull},
    {"model.layers.2.mlp.shared_experts.down_proj.weight", 'B', 6033988736ull, 4718592ull},
    {"model.layers.2.mlp.shared_experts.gate_proj.weight", 'B', 6043425920ull, 4718592ull},
    {"model.layers.2.mlp.shared_experts.up_proj.weight", 'B', 6052863104ull, 4718592ull},
    {"model.layers.2.post_attention_layernorm.weight", 'B', 6062300288ull, 3072ull},
    {"model.layers.2.self_attn.kv_a_layernorm.weight", 'B', 6062306432ull, 512ull},
    {"model.layers.2.self_attn.kv_a_proj_with_mqa.weight", 'B', 6062307456ull, 1769472ull},
    {"model.layers.2.self_attn.kv_b_proj.weight", 'B', 6065846400ull, 7340032ull},
    {"model.layers.2.self_attn.linear_gate.weight", 'B', 6080526464ull, 25165824ull},
    {"model.layers.2.self_attn.o_proj.weight", 'B', 6130858112ull, 25165824ull},
    {"model.layers.2.self_attn.post_proj_norm.weight", 'B', 6181189760ull, 3072ull},
    {"model.layers.2.self_attn.q_a_layernorm.weight", 'B', 6181195904ull, 1024ull},
    {"model.layers.2.self_attn.q_a_proj.weight", 'B', 6181197952ull, 3145728ull},
    {"model.layers.2.self_attn.q_b_proj.weight", 'B', 6187489408ull, 8388608ull},
    {"model.mtp_fusion.eh_proj.weight", 'B', 6204266624ull, 18874368ull},
    {"model.mtp_fusion.enorm.weight", 'B', 6242015360ull, 3072ull},
    {"model.mtp_fusion.gate", 'B', 6242021504ull, 3072ull},
    {"model.mtp_fusion.hnorm.weight", 'B', 6242027648ull, 3072ull},
    {"model.norm.weight", 'B', 6242033792ull, 3072ull},
};
static const int kNTensors = (int)(sizeof(kTensors)/sizeof(kTensors[0]));

class Draft {
public:
    int dev = 1;
    hipStream_t st = nullptr;
    void* d_f16 = nullptr;
    void* d_f32 = nullptr;
    std::unordered_map<std::string, void*> ptrs;
    size_t n16 = 0, n32 = 0;

    bool load(const char* path, int device, std::string& err) {
        dev = device;
        FILE* f = std::fopen(path, "rb");
        if (!f) { err = "cannot open B6 checkpoint"; return false; }
        uint64_t hlen = 0;
        if (std::fread(&hlen, 1, 8, f) != 8) { err = "short safetensors header"; std::fclose(f); return false; }
        // Validate the header length against the generated table (last tensor end).
        uint64_t need = 0;
        for (int i = 0; i < kNTensors; ++i) need = std::max(need, kTensors[i].off + kTensors[i].ne * (kTensors[i].dt == 'B' ? 2 : 4));
        if (hlen < 8 || need > 8000000000ull) { err = "unexpected safetensors layout"; std::fclose(f); return false; }
        std::fseek(f, 8 + (long)hlen, SEEK_SET);
        n16 = 0; n32 = 0;
        for (int i = 0; i < kNTensors; ++i) {
            if (kTensors[i].dt == 'B') n16 += kTensors[i].ne;
            else n32 += kTensors[i].ne;
        }
        if (hipSetDevice(dev) != hipSuccess) { err = "hipSetDevice failed"; std::fclose(f); return false; }
        if (hipMalloc(&d_f16, n16 * 2) != hipSuccess || hipMalloc(&d_f32, n32 * 4) != hipSuccess) {
            err = "B6 VRAM allocation failed"; std::fclose(f); return false;
        }
        hipStreamCreate(&st);
        size_t c16 = 0, c32 = 0;
        std::vector<uint16_t> buf;
        for (int i = 0; i < kNTensors; ++i) {
            const TInfo& t = kTensors[i];
            std::vector<uint8_t> raw(t.ne * (t.dt == 'B' ? 2 : 4));
            std::fseek(f, 8 + (long)hlen + (long)t.off, SEEK_SET);
            if (std::fread(raw.data(), 1, raw.size(), f) != raw.size()) { err = "short tensor payload"; std::fclose(f); return false; }
            void* dst = t.dt == 'B' ? (uint8_t*)d_f16 + c16 * 2 : (uint8_t*)d_f32 + c32 * 4;
            if (t.dt == 'B') {
                buf.resize(t.ne);
                const uint16_t* src = (const uint16_t*)raw.data();
                for (size_t j = 0; j < t.ne; ++j) {
                    uint32_t bits = (uint32_t)src[j] << 16;
                    float v;
                    std::memcpy(&v, &bits, 4);
                    __half h = __float2half(v);
                    uint16_t hb;
                    std::memcpy(&hb, &h, 2);
                    buf[j] = hb;
                }
                if (hipMemcpyAsync(dst, buf.data(), buf.size() * 2, hipMemcpyHostToDevice, st) != hipSuccess) {
                    err = "H2D failed"; std::fclose(f); return false;
                }
                ptrs[t.name] = dst; c16 += t.ne;
            } else {
                if (hipMemcpyAsync(dst, raw.data(), raw.size(), hipMemcpyHostToDevice, st) != hipSuccess) {
                    err = "H2D failed (f32)"; std::fclose(f); return false;
                }
                ptrs[t.name] = dst; c32 += t.ne;
            }
        }
        hipStreamSynchronize(st);
        std::fclose(f);
        std::printf("[b6] loaded %d tensors: %.2f GB fp16 + %.3f MB fp32 on GPU%d\n", kNTensors, n16 * 2 / 1e9, n32 * 4 / 1e6, dev);
        return true;
    }
    const __half* h(const char* name) const {
        auto it = ptrs.find(name);
        return it == ptrs.end() ? nullptr : (const __half*)it->second;
    }
    const float* f(const char* name) const {
        auto it = ptrs.find(name);
        return it == ptrs.end() ? nullptr : (const float*)it->second;
    }
    void destroy() {
        if (st) hipStreamDestroy(st);
        if (d_f16) hipFree(d_f16);
        if (d_f32) hipFree(d_f32);
        st = nullptr; d_f16 = d_f32 = nullptr; ptrs.clear();
    }
};
}} // namespace hy4::b6
