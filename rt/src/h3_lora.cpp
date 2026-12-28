// h3_lora.cpp -- community MiniMax-H3 LoRA parsing for the rt runtime.
#include "h3_lora.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <tuple>

namespace {

bool starts_with(const std::string &s, const char *p) {
    const size_t n = std::strlen(p);
    return s.size() >= n && s.compare(0, n, p) == 0;
}
bool ends_with(const std::string &s, const char *p) {
    const size_t n = std::strlen(p);
    return s.size() >= n && s.compare(s.size() - n, n, p) == 0;
}
bool contains(const std::string &s, const char *p) { return s.find(p) != std::string::npos; }

uint16_t rn_bf16(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7f800000u) == 0x7f800000u) return uint16_t(u >> 16);
    u += 0x7fffu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
float f16_to_f32(uint16_t h) {
    const uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    float v = e == 0 ? std::ldexp(float(m), -24) : std::ldexp(float(m | 0x400u), int(e) - 25);
    return s ? -v : v;
}
uint16_t f32_to_bf16_rn(float v) { return rn_bf16(v); }

enum class FactorType { NONE, A, B, ALPHA };

struct FactorKey {
    std::string stem;
    FactorType type = FactorType::NONE;
    std::string slot;
};

bool parse_factor_key(const std::string &key, FactorKey &out) {
    out = FactorKey();
    struct Exact { const char *suf; FactorType t; };
    static const Exact exact[] = {
            {".alpha", FactorType::ALPHA},
            {".lora_alpha", FactorType::ALPHA},
            {".lora_A.weight", FactorType::A},
            {".lora_B.weight", FactorType::B},
            {".lora_down.weight", FactorType::A},
            {".lora_up.weight", FactorType::B},
    };
    for (auto &e : exact) {
        if (ends_with(key, e.suf)) {
            out.stem = key.substr(0, key.size() - std::strlen(e.suf));
            out.type = e.t;
            return true;
        }
    }
    struct Mid { const char *marker; FactorType t; };
    static const Mid mid[] = {
            {".lora_A.", FactorType::A},
            {".lora_B.", FactorType::B},
            {".lora_down.", FactorType::A},
            {".lora_up.", FactorType::B},
    };
    for (auto &e : mid) {
        const std::string marker(e.marker);
        const size_t pos = key.rfind(marker);
        if (pos == std::string::npos) continue;
        if (!ends_with(key, ".weight")) continue;
        const std::string tail = key.substr(pos + marker.size(), key.size() - pos - marker.size() - 7);
        if (tail.empty()) continue;
        out.stem = key.substr(0, pos);
        out.type = e.t;
        out.slot = tail;
        return true;
    }
    return false;
}

// Removes the PEFT / Diffusers component wrappers.  `transformer.` and
// `transformer_ref.` are component prefixes, not module paths; the latter is
// rejected by h3_lora_load.
bool normalize_key(const std::string &raw, std::string &norm, std::string &component) {
    std::string s = raw;
    component.clear();
    bool changed = true;
    int guard = 0;
    while (changed && guard++ < 8) {
        changed = false;
        static const char *wrappers[] = {
                "peft_model.base_model.model.",
                "model.diffusion_model.",
                "base_model.model.",
                "diffusion_model.",
        };
        for (auto p : wrappers) {
            if (starts_with(s, p)) {
                s.erase(0, std::strlen(p));
                changed = true;
                break;
            }
        }
        if (changed) continue;
        if (starts_with(s, "transformer_ref.")) {
            if (!component.empty() && component != "transformer_ref") return false;
            component = "transformer_ref";
            s.erase(0, std::strlen("transformer_ref."));
            changed = true;
        } else if (starts_with(s, "transformer.")) {
            if (!component.empty() && component != "transformer") return false;
            component = "transformer";
            s.erase(0, std::strlen("transformer."));
            changed = true;
        }
    }
    if (component.empty()) component = "transformer";
    norm = std::move(s);
    return true;
}

bool is_native_stem(const std::string &s) {
    if (starts_with(s, "blocks.") || starts_with(s, "token_refiner.blocks.") ||
            starts_with(s, "final_layer."))
        return true;
    static const char *exact[] = {
            "video_patch_proj", "audio_patch_proj", "condition_proj",
            "time_embedder.proj_in", "time_embedder.proj_out",
            "final_layer.video_out", "final_layer.audio_out",
    };
    for (auto p : exact)
        if (s == p) return true;
    return false;
}

bool is_diffusers_stem(const std::string &s) {
    if (starts_with(s, "transformer_blocks.") || starts_with(s, "token_refiner.refiner_blocks."))
        return true;
    static const char *exact[] = {
            "norm_out.linear", "proj_in", "audio_proj_in", "context_embedder",
            "time_embedder.linear_1", "time_embedder.linear_2",
            "proj_out", "audio_proj_out",
    };
    for (auto p : exact)
        if (s == p) return true;
    return false;
}

bool unflatten_musubi(const std::string &in, std::string &out) {
    std::string s = in;
    if (starts_with(s, "lora_unet_")) s.erase(0, std::strlen("lora_unet_"));
    struct Rule { const char *re; const char *rep; };
    static const Rule rules[] = {
            {R"(blocks_(\d+)_attn_(qkv|out)_proj)", "blocks.$1.attn.$2_proj"},
            {R"(blocks_(\d+)_mlp_fc([12]))", "blocks.$1.mlp.fc$2"},
            {R"(blocks_(\d+)_adaln_proj_linear)", "blocks.$1.adaln_proj.linear"},
            {R"(token_refiner_blocks_(\d+)_attn_(qkv|out)_proj)", "token_refiner.blocks.$1.attn.$2_proj"},
            {R"(token_refiner_blocks_(\d+)_mlp_fc([12]))", "token_refiner.blocks.$1.mlp.fc$2"},
            {R"((video|audio)_patch_proj)", "$1_patch_proj"},
            {R"(condition_proj)", "condition_proj"},
            {R"(time_embedder_proj_(in|out))", "time_embedder.proj_$1"},
            {R"(final_layer_adaln_proj_linear)", "final_layer.adaln_proj.linear"},
            {R"(final_layer_(video|audio)_out)", "final_layer.$1_out"},
    };
    for (auto &r : rules) {
        const std::regex re(r.re);
        if (std::regex_match(s, re)) {
            out = std::regex_replace(s, re, r.rep);
            return true;
        }
    }
    return false;
}

bool scalar_f32(const StTensor &t, float &out) {
    if (!t.data || t.nbytes < 2) return false;
    if (t.dtype == "F32") {
        if (t.nbytes < 4) return false;
        std::memcpy(&out, t.data, 4);
        return true;
    }
    if (t.dtype == "BF16") {
        uint16_t u;
        std::memcpy(&u, t.data, 2);
        out = bf16_to_f32(u);
        return true;
    }
    if (t.dtype == "F16") {
        uint16_t u;
        std::memcpy(&u, t.data, 2);
        out = f16_to_f32(u);
        return true;
    }
    return false;
}

int find_ts(const std::vector<float> &ts, float t) {
    const auto it = std::lower_bound(ts.begin(), ts.end(), t);
    if (it == ts.end() || *it != t) return -1;
    return int(it - ts.begin());
}

bool parse_float_text(const std::string *s, float &out) {
    if (!s) return false;
    char *end = nullptr;
    errno = 0;
    const float v = std::strtof(s->c_str(), &end);
    if (errno || end == s->c_str() || !std::isfinite(v)) return false;
    out = v;
    return true;
}

// Copy `rows` rows of `cols` elements from `src` to `dst`, optionally through a
// row permutation, converting to the runtime compute dtype.
bool copy_rows(const StTensor &src, uint8_t *dst, int rows, int cols, H3LoraCompute dt,
        const std::vector<int> *row_map, std::string &err) {
    const size_t se = src.dtype == "F32" ? 4 : 2;
    const size_t de = dt == H3LoraCompute::F32 ? 4 : 2;
    if (src.nbytes != size_t(rows) * size_t(cols) * se) {
        err = "tensor byte size does not match shape";
        return false;
    }
    const bool same = (dt == H3LoraCompute::BF16 && src.dtype == "BF16") ||
                      (dt == H3LoraCompute::F32 && src.dtype == "F32");
    if (same && !row_map) {
        std::memcpy(dst, src.data, size_t(rows) * size_t(cols) * de);
        return true;
    }
    const uint8_t *base = src.data;
    for (int r = 0; r < rows; ++r) {
        const int sr = row_map ? (*row_map)[size_t(r)] : r;
        if (sr < 0 || sr >= rows) { err = "bad row permutation"; return false; }
        const uint8_t *sp = base + size_t(sr) * size_t(cols) * se;
        uint8_t *dp = dst + size_t(r) * size_t(cols) * de;
        if (src.dtype == "BF16" && dt == H3LoraCompute::BF16) {
            std::memcpy(dp, sp, size_t(cols) * 2);
        } else if (src.dtype == "F32" && dt == H3LoraCompute::F32) {
            std::memcpy(dp, sp, size_t(cols) * 4);
        } else if (src.dtype == "F32" && dt == H3LoraCompute::BF16) {
            const float *f = reinterpret_cast<const float *>(sp);
            uint16_t *d = reinterpret_cast<uint16_t *>(dp);
            for (int j = 0; j < cols; ++j) d[j] = f32_to_bf16_rn(f[j]);
        } else if (src.dtype == "BF16" && dt == H3LoraCompute::F32) {
            const uint16_t *h = reinterpret_cast<const uint16_t *>(sp);
            float *d = reinterpret_cast<float *>(dp);
            for (int j = 0; j < cols; ++j) d[j] = bf16_to_f32(h[j]);
        } else if (src.dtype == "F16") {
            const uint16_t *h = reinterpret_cast<const uint16_t *>(sp);
            if (dt == H3LoraCompute::F32) {
                float *d = reinterpret_cast<float *>(dp);
                for (int j = 0; j < cols; ++j) d[j] = f16_to_f32(h[j]);
            } else {
                uint16_t *d = reinterpret_cast<uint16_t *>(dp);
                for (int j = 0; j < cols; ++j) d[j] = f32_to_bf16_rn(f16_to_f32(h[j]));
            }
        } else {
            err = "unsupported source dtype " + src.dtype;
            return false;
        }
    }
    return true;
}

struct Rec {
    const StTensor *a = nullptr;
    const StTensor *b = nullptr;
    const StTensor *alpha = nullptr;
    bool has_slot = false;
    std::string slot;
};

enum class TF { NONE, QKV_PER_HEAD, FC1_SWAP };

struct TargetSpec {
    H3LoraTargetKind kind = H3LoraTargetKind::BlockQKV;
    bool refiner = false;
    int layer = -1;
    int slot = -1;
    int in = 0;
    int out_total = 0;
    int out_begin = 0;
    int out_rows = 0;
    TF tf = TF::NONE;
    bool host = false;
    bool supported = true;
};

enum class MapResult { OK, UNKNOWN, MISSING, UNSUPPORTED };

bool parse_layer(const std::string &s, const char *prefix, int &layer, std::string &rest) {
    if (!starts_with(s, prefix)) return false;
    const size_t at = std::strlen(prefix);
    size_t p = at;
    if (p >= s.size() || s[p] < '0' || s[p] > '9') return false;
    long v = 0;
    while (p < s.size() && s[p] >= '0' && s[p] <= '9') {
        v = v * 10 + (s[p] - '0');
        if (v > 100000) return false;
        ++p;
    }
    if (p >= s.size() || s[p] != '.') return false;
    layer = int(v);
    rest = s.substr(p + 1);
    return true;
}

MapResult map_native(const std::string &s, const RealDims &d, H3LoraFormat fmt, TargetSpec &t) {
    auto set_common = [&](H3LoraTargetKind kind, bool refiner, int layer) {
        t.kind = kind;
        t.refiner = refiner;
        t.layer = layer;
        if (refiner) {
            if (layer < 0 || layer >= d.refiner) return false;
            t.slot = d.layers + layer;
        } else {
            if (layer < 0 || layer >= d.layers) return false;
            t.slot = layer;
        }
        t.host = false;
        return true;
    };
    int layer = -1;
    std::string rest;
    if (parse_layer(s, "blocks.", layer, rest)) {
        if (rest == "attn.qkv_proj") {
            if (!set_common(H3LoraTargetKind::BlockQKV, false, layer)) return MapResult::MISSING;
            t.in = d.d; t.out_total = 3 * d.di; t.out_rows = 3 * d.di;
            t.tf = fmt == H3LoraFormat::DIFFSYNTH_PEFT ? TF::QKV_PER_HEAD : TF::NONE;
            return MapResult::OK;
        }
        if (rest == "attn.out_proj") {
            if (!set_common(H3LoraTargetKind::BlockAttnOut, false, layer)) return MapResult::MISSING;
            t.in = d.di; t.out_total = d.d; t.out_rows = d.d;
            return MapResult::OK;
        }
        if (rest == "mlp.fc1") {
            if (!set_common(H3LoraTargetKind::BlockMLPFC1, false, layer)) return MapResult::MISSING;
            t.in = d.d; t.out_total = 2 * d.F; t.out_rows = 2 * d.F;
            t.tf = fmt == H3LoraFormat::DIFFUSERS_PEFT ? TF::NONE : TF::FC1_SWAP;
            return MapResult::OK;
        }
        if (rest == "mlp.fc2") {
            if (!set_common(H3LoraTargetKind::BlockMLPFC2, false, layer)) return MapResult::MISSING;
            t.in = d.F; t.out_total = d.d; t.out_rows = d.d;
            return MapResult::OK;
        }
        if (rest == "adaln_proj.linear") {
            if (layer < 0 || layer >= d.layers) return MapResult::MISSING;
            t.kind = H3LoraTargetKind::BlockAdaLN;
            t.layer = layer; t.slot = -1; t.host = true;
            t.in = d.temb_dim; t.out_total = d.adaln_n; t.out_rows = d.adaln_n;
            return MapResult::OK;
        }
        return MapResult::UNKNOWN;
    }
    if (parse_layer(s, "token_refiner.blocks.", layer, rest)) {
        if (rest == "attn.qkv_proj") {
            if (!set_common(H3LoraTargetKind::RefinerQKV, true, layer)) return MapResult::MISSING;
            t.in = d.d; t.out_total = 3 * d.di; t.out_rows = 3 * d.di;
            t.tf = fmt == H3LoraFormat::DIFFSYNTH_PEFT ? TF::QKV_PER_HEAD : TF::NONE;
            return MapResult::OK;
        }
        if (rest == "attn.out_proj") {
            if (!set_common(H3LoraTargetKind::RefinerAttnOut, true, layer)) return MapResult::MISSING;
            t.in = d.di; t.out_total = d.d; t.out_rows = d.d;
            return MapResult::OK;
        }
        if (rest == "mlp.fc1") {
            if (!set_common(H3LoraTargetKind::RefinerMLPFC1, true, layer)) return MapResult::MISSING;
            t.in = d.d; t.out_total = 2 * d.F; t.out_rows = 2 * d.F;
            t.tf = fmt == H3LoraFormat::DIFFUSERS_PEFT ? TF::NONE : TF::FC1_SWAP;
            return MapResult::OK;
        }
        if (rest == "mlp.fc2") {
            if (!set_common(H3LoraTargetKind::RefinerMLPFC2, true, layer)) return MapResult::MISSING;
            t.in = d.F; t.out_total = d.d; t.out_rows = d.d;
            return MapResult::OK;
        }
        return MapResult::UNKNOWN;
    }
    if (s == "final_layer.adaln_proj.linear") {
        t.kind = H3LoraTargetKind::FinalAdaLN;
        t.layer = -1; t.slot = -1; t.host = true;
        t.in = d.temb_dim; t.out_total = 2 * d.d; t.out_rows = 2 * d.d;
        return MapResult::OK;
    }
    if (s == "video_patch_proj") {
        t.kind = H3LoraTargetKind::VideoPatchProj; t.host = true;
        t.in = d.patch; t.out_total = d.d; t.out_rows = d.d; return MapResult::OK;
    }
    if (s == "audio_patch_proj") {
        t.kind = H3LoraTargetKind::AudioPatchProj; t.host = true;
        t.in = d.audio_ch; t.out_total = d.d; t.out_rows = d.d; return MapResult::OK;
    }
    if (s == "condition_proj") {
        t.kind = H3LoraTargetKind::ConditionProj; t.host = true;
        t.in = d.text_dim; t.out_total = d.d; t.out_rows = d.d; return MapResult::OK;
    }
    if (s == "time_embedder.proj_in") {
        t.kind = H3LoraTargetKind::TimeEmbedIn; t.host = true;
        t.in = d.freq_dim; t.out_total = d.temb_hidden; t.out_rows = d.temb_hidden; return MapResult::OK;
    }
    if (s == "time_embedder.proj_out") {
        t.kind = H3LoraTargetKind::TimeEmbedOut; t.host = true;
        t.in = d.temb_hidden; t.out_total = d.temb_dim; t.out_rows = d.temb_dim; return MapResult::OK;
    }
    if (s == "final_layer.video_out") {
        t.kind = H3LoraTargetKind::VideoOut; t.host = true;
        t.in = d.d; t.out_total = d.patch; t.out_rows = d.patch; return MapResult::OK;
    }
    if (s == "final_layer.audio_out") {
        t.kind = H3LoraTargetKind::AudioOut; t.host = true;
        t.in = d.d; t.out_total = d.audio_ch; t.out_rows = d.audio_ch; return MapResult::OK;
    }
    return MapResult::UNKNOWN;
}

MapResult map_diffusers(const std::string &s, const RealDims &d, TargetSpec &t) {
    auto set_common = [&](H3LoraTargetKind kind, bool refiner, int layer) {
        t.kind = kind;
        t.refiner = refiner;
        t.layer = layer;
        if (refiner) {
            if (layer < 0 || layer >= d.refiner) return false;
            t.slot = d.layers + layer;
        } else {
            if (layer < 0 || layer >= d.layers) return false;
            t.slot = layer;
        }
        t.host = false;
        return true;
    };
    int layer = -1;
    std::string rest;
    if (parse_layer(s, "transformer_blocks.", layer, rest)) {
        if (rest == "attn.to_q") {
            if (!set_common(H3LoraTargetKind::BlockQKV, false, layer)) return MapResult::MISSING;
            t.in = d.d; t.out_total = 3 * d.di; t.out_begin = 0; t.out_rows = d.di;
            return MapResult::OK;
        }
        if (rest == "attn.to_k") {
            if (!set_common(H3LoraTargetKind::BlockQKV, false, layer)) return MapResult::MISSING;
            t.in = d.d; t.out_total = 3 * d.di; t.out_begin = d.di; t.out_rows = d.di;
            return MapResult::OK;
        }
        if (rest == "attn.to_v") {
            if (!set_common(H3LoraTargetKind::BlockQKV, false, layer)) return MapResult::MISSING;
            t.in = d.d; t.out_total = 3 * d.di; t.out_begin = 2 * d.di; t.out_rows = d.di;
            return MapResult::OK;
        }
        if (rest == "attn.to_out.0") {
            if (!set_common(H3LoraTargetKind::BlockAttnOut, false, layer)) return MapResult::MISSING;
            t.in = d.di; t.out_total = d.d; t.out_rows = d.d; return MapResult::OK;
        }
        if (rest == "ff.net.0.proj") {
            if (!set_common(H3LoraTargetKind::BlockMLPFC1, false, layer)) return MapResult::MISSING;
            t.in = d.d; t.out_total = 2 * d.F; t.out_rows = 2 * d.F; return MapResult::OK;
        }
        if (rest == "ff.net.2") {
            if (!set_common(H3LoraTargetKind::BlockMLPFC2, false, layer)) return MapResult::MISSING;
            t.in = d.F; t.out_total = d.d; t.out_rows = d.d; return MapResult::OK;
        }
        if (rest == "adaln_proj.linear") {
            if (layer < 0 || layer >= d.layers) return MapResult::MISSING;
            t.kind = H3LoraTargetKind::BlockAdaLN; t.layer = layer; t.slot = -1; t.host = true;
            t.in = d.temb_dim; t.out_total = d.adaln_n; t.out_rows = d.adaln_n;
            return MapResult::OK;
        }
        return MapResult::UNKNOWN;
    }
    if (parse_layer(s, "token_refiner.refiner_blocks.", layer, rest)) {
        if (rest == "attn.to_q") {
            if (!set_common(H3LoraTargetKind::RefinerQKV, true, layer)) return MapResult::MISSING;
            t.in = d.d; t.out_total = 3 * d.di; t.out_begin = 0; t.out_rows = d.di;
            return MapResult::OK;
        }
        if (rest == "attn.to_k") {
            if (!set_common(H3LoraTargetKind::RefinerQKV, true, layer)) return MapResult::MISSING;
            t.in = d.d; t.out_total = 3 * d.di; t.out_begin = d.di; t.out_rows = d.di;
            return MapResult::OK;
        }
        if (rest == "attn.to_v") {
            if (!set_common(H3LoraTargetKind::RefinerQKV, true, layer)) return MapResult::MISSING;
            t.in = d.d; t.out_total = 3 * d.di; t.out_begin = 2 * d.di; t.out_rows = d.di;
            return MapResult::OK;
        }
        if (rest == "attn.to_out.0") {
            if (!set_common(H3LoraTargetKind::RefinerAttnOut, true, layer)) return MapResult::MISSING;
            t.in = d.di; t.out_total = d.d; t.out_rows = d.d; return MapResult::OK;
        }
        if (rest == "ff.net.0.proj") {
            if (!set_common(H3LoraTargetKind::RefinerMLPFC1, true, layer)) return MapResult::MISSING;
            t.in = d.d; t.out_total = 2 * d.F; t.out_rows = 2 * d.F; return MapResult::OK;
        }
        if (rest == "ff.net.2") {
            if (!set_common(H3LoraTargetKind::RefinerMLPFC2, true, layer)) return MapResult::MISSING;
            t.in = d.F; t.out_total = d.d; t.out_rows = d.d; return MapResult::OK;
        }
        return MapResult::UNKNOWN;
    }
    if (s == "norm_out.linear") {
        t.kind = H3LoraTargetKind::FinalAdaLN; t.layer = -1; t.slot = -1; t.host = true;
        t.in = d.temb_dim; t.out_total = 2 * d.d; t.out_rows = 2 * d.d; return MapResult::OK;
    }
    if (s == "proj_in") {
        t.kind = H3LoraTargetKind::VideoPatchProj; t.host = true;
        t.in = d.patch; t.out_total = d.d; t.out_rows = d.d; return MapResult::OK;
    }
    if (s == "audio_proj_in") {
        t.kind = H3LoraTargetKind::AudioPatchProj; t.host = true;
        t.in = d.audio_ch; t.out_total = d.d; t.out_rows = d.d; return MapResult::OK;
    }
    if (s == "context_embedder") {
        t.kind = H3LoraTargetKind::ConditionProj; t.host = true;
        t.in = d.text_dim; t.out_total = d.d; t.out_rows = d.d; return MapResult::OK;
    }
    if (s == "time_embedder.linear_1") {
        t.kind = H3LoraTargetKind::TimeEmbedIn; t.host = true;
        t.in = d.freq_dim; t.out_total = d.temb_hidden; t.out_rows = d.temb_hidden; return MapResult::OK;
    }
    if (s == "time_embedder.linear_2") {
        t.kind = H3LoraTargetKind::TimeEmbedOut; t.host = true;
        t.in = d.temb_hidden; t.out_total = d.temb_dim; t.out_rows = d.temb_dim; return MapResult::OK;
    }
    if (s == "proj_out") {
        t.kind = H3LoraTargetKind::VideoOut; t.host = true;
        t.in = d.d; t.out_total = d.patch; t.out_rows = d.patch; return MapResult::OK;
    }
    if (s == "audio_proj_out") {
        t.kind = H3LoraTargetKind::AudioOut; t.host = true;
        t.in = d.d; t.out_total = d.audio_ch; t.out_rows = d.audio_ch; return MapResult::OK;
    }
    return MapResult::UNKNOWN;
}

struct Parsed {
    const StTensor *a = nullptr;
    const StTensor *b = nullptr;
    TargetSpec t;
    int rank = 0;
    int in = 0;
    int out_rows = 0;
    float alpha = 0.0f;
    TF tf = TF::NONE;
};

}  // namespace

const char *h3_lora_format_name(H3LoraFormat f) {
    switch (f) {
        case H3LoraFormat::H3_NATIVE: return "H3_NATIVE";
        case H3LoraFormat::MUSUBI_KOHYA: return "MUSUBI_KOHYA";
        case H3LoraFormat::DIFFSYNTH_PEFT: return "DIFFSYNTH_PEFT";
        case H3LoraFormat::DIFFUSERS_PEFT: return "DIFFUSERS_PEFT";
        default: return "UNKNOWN";
    }
}
const char *h3_lora_kind_name(H3LoraTargetKind k) {
    switch (k) {
        case H3LoraTargetKind::BlockQKV: return "block.qkv";
        case H3LoraTargetKind::BlockAttnOut: return "block.out";
        case H3LoraTargetKind::BlockMLPFC1: return "block.fc1";
        case H3LoraTargetKind::BlockMLPFC2: return "block.fc2";
        case H3LoraTargetKind::BlockAdaLN: return "block.adaln";
        case H3LoraTargetKind::RefinerQKV: return "refiner.qkv";
        case H3LoraTargetKind::RefinerAttnOut: return "refiner.out";
        case H3LoraTargetKind::RefinerMLPFC1: return "refiner.fc1";
        case H3LoraTargetKind::RefinerMLPFC2: return "refiner.fc2";
        case H3LoraTargetKind::FinalAdaLN: return "final.adaln";
        case H3LoraTargetKind::VideoPatchProj: return "video_patch_proj";
        case H3LoraTargetKind::AudioPatchProj: return "audio_patch_proj";
        case H3LoraTargetKind::ConditionProj: return "condition_proj";
        case H3LoraTargetKind::TimeEmbedIn: return "time_embed_in";
        case H3LoraTargetKind::TimeEmbedOut: return "time_embed_out";
        case H3LoraTargetKind::VideoOut: return "video_out";
        case H3LoraTargetKind::AudioOut: return "audio_out";
    }
    return "?";
}
const char *h3_lora_qkv_layout_name(H3LoraQkvLayout l) {
    switch (l) {
        case H3LoraQkvLayout::CONTIGUOUS: return "contiguous";
        case H3LoraQkvLayout::PER_HEAD: return "per-head";
        default: return "auto";
    }
}
const char *h3_lora_compute_name(H3LoraCompute c) {
    switch (c) {
        case H3LoraCompute::BF16: return "bf16";
        case H3LoraCompute::F32: return "f32";
        default: return "auto";
    }
}

void H3LoraAdaLnDelta::gather_block(int used_layers, int T, const float *unique_ts,
        std::vector<float> &out) const {
    out.clear();
    if (!has_block || T <= 0) return;
    const int L = std::min(used_layers, layers);
    out.assign(size_t(L) * size_t(T) * size_t(adaln_n), 0.0f);
    for (int t = 0; t < T; ++t) {
        const int s = find_ts(ts, unique_ts[t]);
        if (s < 0) continue;
        for (int l = 0; l < L; ++l) {
            const float *src = block.data() + (size_t(l) * size_t(slots) + size_t(s)) * size_t(adaln_n);
            float *dst = out.data() + (size_t(l) * size_t(T) + size_t(t)) * size_t(adaln_n);
            std::memcpy(dst, src, size_t(adaln_n) * sizeof(float));
        }
    }
}

void H3LoraAdaLnDelta::gather_final(int T, const float *unique_ts,
        std::vector<float> &out) const {
    out.clear();
    if (!has_final || T <= 0) return;
    const int N = 2 * d;
    out.assign(size_t(T) * size_t(N), 0.0f);
    for (int t = 0; t < T; ++t) {
        const int s = find_ts(ts, unique_ts[t]);
        if (s < 0) continue;
        std::memcpy(out.data() + size_t(t) * size_t(N),
                final_lin.data() + size_t(s) * size_t(N), size_t(N) * sizeof(float));
    }
}

bool h3_lora_adaln_compute(const H3LoraAdapter &a, const RealDims &dims,
        const RealWeights &w, int layers_used, const std::vector<float> &ts,
        H3LoraAdaLnDelta &out, std::string &err) {
    out = H3LoraAdaLnDelta();
    out.ts = ts;
    out.d = dims.d;
    out.adaln_n = dims.adaln_n;
    out.layers = std::min(layers_used, dims.layers);
    out.slots = int(ts.size());
    out.has_block = false;
    out.has_final = false;
    bool any_block = false, any_final = false;
    for (const auto &m : a.modules) {
        if (m.kind == H3LoraTargetKind::BlockAdaLN) any_block = true;
        if (m.kind == H3LoraTargetKind::FinalAdaLN) any_final = true;
    }
    out.has_block = any_block;
    out.has_final = any_final;
    if (!any_block && !any_final) return true;
    if (out.slots == 0) return true;
    if (any_block)
        out.block.assign(size_t(out.layers) * size_t(out.slots) * size_t(out.adaln_n), 0.0f);
    if (any_final)
        out.final_lin.assign(size_t(out.slots) * size_t(2 * dims.d), 0.0f);

    std::vector<uint16_t> sbf;
    real_adaln_sbf(dims, out.slots, ts, w, sbf);
    const bool f32 = a.compute == H3LoraCompute::F32;
    const size_t es = f32 ? 4 : 2;
    auto readf = [&](size_t off, size_t idx) -> float {
        if (f32) return reinterpret_cast<const float *>(a.factors.data() + off)[idx];
        uint16_t h;
        std::memcpy(&h, a.factors.data() + off + idx * 2, 2);
        return bf16_to_f32(h);
    };
    (void)es;
    std::vector<float> A, B, x, h;
    for (const auto &m : a.modules) {
        if (m.kind != H3LoraTargetKind::BlockAdaLN && m.kind != H3LoraTargetKind::FinalAdaLN)
            continue;
        if (m.kind == H3LoraTargetKind::BlockAdaLN && m.layer >= out.layers) continue;
        const int in = m.in;
        const int rank = m.rank;
        const int outn = m.out_rows;
        if (in <= 0 || rank <= 0 || outn <= 0) continue;
        const float scale = a.strength * (m.alpha / float(rank));
        if (scale == 0.0f) continue;
        A.resize(size_t(rank) * size_t(in));
        B.resize(size_t(outn) * size_t(rank));
        for (size_t i = 0; i < A.size(); ++i) A[i] = readf(m.a_off, i);
        for (size_t i = 0; i < B.size(); ++i) B[i] = readf(m.b_off, i);
        h.resize(size_t(rank));
        for (int t = 0; t < out.slots; ++t) {
            x.resize(size_t(in));
            const uint16_t *xp = sbf.data() + size_t(t) * size_t(in);
            for (int k = 0; k < in; ++k) x[size_t(k)] = bf16_to_f32(xp[k]);
            for (int r = 0; r < rank; ++r) {
                double sum = 0.0;
                const float *ar = A.data() + size_t(r) * size_t(in);
                for (int k = 0; k < in; ++k) sum += double(ar[k]) * double(x[size_t(k)]);
                h[size_t(r)] = float(sum);
            }
            float *dst;
            const bool block = m.kind == H3LoraTargetKind::BlockAdaLN;
            if (block)
                dst = out.block.data() + (size_t(m.layer) * size_t(out.slots) + size_t(t)) *
                                           size_t(outn);
            else
                dst = out.final_lin.data() + size_t(t) * size_t(outn);
            const int D = dims.d;
            for (int n = 0; n < outn; ++n) {
                double sum = 0.0;
                const float *br = B.data() + size_t(n) * size_t(rank);
                for (int r = 0; r < rank; ++r) sum += double(br[r]) * double(h[size_t(r)]);
                if (block) {
                    // The projection's flat output is [m][p][j] (6*d*3 per
                    // timestep); RealAdaLN::tab stores [p][m][j] at p*3+m.
                    const int mi = n / (6 * D);
                    const int rem = n % (6 * D);
                    const int p = rem / D;
                    const int j = rem % D;
                    dst[size_t(p * 3 + mi) * size_t(D) + size_t(j)] += scale * float(sum);
                } else {
                    dst[n] += scale * float(sum);
                }
            }
        }
    }
    (void)err;
    return true;
}

bool H3LoraAdapter::has_host_targets() const {
    for (auto &m : modules)
        if (m.slot < 0) return true;
    return false;
}

H3LoraRuntimeDims h3_lora_runtime_dims(const H3LoraAdapter &a) {
    H3LoraRuntimeDims d;
    d.max_slot_bytes = a.max_slot_bytes;
    for (auto &m : a.modules) {
        if (m.slot < 0) continue;
        d.max_in = std::max(d.max_in, m.in);
        d.max_rank = std::max(d.max_rank, m.rank);
        d.max_out_rows = std::max(d.max_out_rows, m.out_rows);
    }
    return d;
}

const H3LoraModule *h3_lora_find(const H3LoraAdapter &a, H3LoraTargetKind kind,
        bool refiner, int layer) {
    for (auto &m : a.modules)
        if (m.kind == kind && m.refiner == refiner && m.layer == layer) return &m;
    return nullptr;
}

std::string h3_lora_report_text(const H3LoraAdapter &a) {
    const H3LoraReport &r = a.report;
    std::ostringstream s;
    s << "format=" << h3_lora_format_name(r.format)
      << " qkv_layout=" << (r.layout_desc.empty() ? h3_lora_qkv_layout_name(r.qkv_layout) : r.layout_desc)
      << (r.layout_inferred ? " (inferred)" : " (declared)")
      << " compute=" << (r.compute_name.empty() ? h3_lora_compute_name(r.compute) : r.compute_name)
      << " delta=" << (a.delta == H3LoraDeltaDtype::BF16 ? "bf16" : "f32") << "\n";
    s << "tensors=" << r.total_tensor_keys << " modules=" << r.adapter_modules
      << " mapped=" << r.mapped_modules << " missing=" << r.missing_modules
      << " unsupported=" << r.unsupported_modules << " shape_mismatch=" << r.shape_mismatches
      << " unknown=" << r.unknown_keys << " coverage=" << (r.coverage * 100.0f) << "%\n";
    s << "alpha=" << (r.alpha_source.empty() ? "?" : r.alpha_source)
      << " factors=" << (a.factors.size() / (1024.0 * 1024.0)) << " MiB"
      << " max_slot=" << (a.max_slot_bytes / (1024.0 * 1024.0)) << " MiB";
    return s.str();
}

bool h3_lora_load(const std::string &path, const RealDims &dims, const H3LoraOptions &opt,
        H3LoraAdapter &out, std::string &err) {
    out = H3LoraAdapter();
    out.path = path;
    out.strength = opt.strength;
    out.delta = opt.delta;
    out.layers = dims.layers;
    out.refiner_layers = dims.refiner;
    out.report.format = H3LoraFormat::UNKNOWN;
    out.report.compute = opt.compute;
    if (!std::isfinite(opt.strength)) {
        err = "LoRA strength must be finite";
        return false;
    }
    if (opt.delta == H3LoraDeltaDtype::BF16) {
        err = "--lora-delta-dtype=bf16 is not implemented in v1 (use f32)";
        return false;
    }

    SafeTensors file;
    if (!file.open(path, err)) return false;
    std::vector<std::string> keys = file.names;

    // ---- prefix/component normalisation -----------------------------------
    std::vector<std::string> nkeys;
    nkeys.reserve(keys.size());
    std::string component;
    for (auto &k : keys) {
        std::string n, c;
        if (!normalize_key(k, n, c)) {
            err = "mixed transformer/transformer_ref components in " + path;
            return false;
        }
        if (component.empty()) component = c;
        if (component != c) {
            err = "mixed transformer/transformer_ref components in " + path;
            return false;
        }
        nkeys.push_back(n);
    }
    if (component == "transformer_ref") {
        err = "MiniMax-H3 transformer_ref LoRA is not supported by this runtime";
        return false;
    }
    if (!opt.component.empty() && opt.component != "transformer") {
        err = "only the transformer component is supported";
        return false;
    }

    // ---- unsupported adapter families -------------------------------------
    for (auto &k : nkeys) {
        if (contains(k, "lora_magnitude_vector") || contains(k, "dora_scale") ||
                contains(k, ".hada_") || contains(k, ".lokr_") || contains(k, "lora_mid") ||
                ends_with(k, ".diff") || ends_with(k, ".diff_b") || ends_with(k, ".set_weight")) {
            err = "unsupported H3 adapter type at key " + k;
            return false;
        }
    }

    // ---- dialect detection ------------------------------------------------
    bool has_unet = false, has_native = false, has_diffusers = false, has_default = false;
    int factor_keys = 0;
    for (auto &k : nkeys) {
        if (starts_with(k, "lora_unet_")) has_unet = true;
        FactorKey fk;
        if (!parse_factor_key(k, fk)) continue;
        if (fk.type == FactorType::NONE) continue;
        factor_keys++;
        if (fk.slot == "default") has_default = true;
        if (fk.slot.empty() || fk.slot == "default") {
            if (is_native_stem(fk.stem)) has_native = true;
            if (is_diffusers_stem(fk.stem)) has_diffusers = true;
        }
    }
    if (factor_keys == 0) {
        err = "no LoRA tensors found in " + path;
        return false;
    }
    if (has_unet && (has_native || has_diffusers)) {
        err = "ambiguous LoRA namespace: Musubi flattened and native/Diffusers keys coexist";
        return false;
    }
    if (has_native && has_diffusers) {
        err = "ambiguous LoRA namespace: native and Diffusers keys coexist";
        return false;
    }
    H3LoraFormat fmt = H3LoraFormat::UNKNOWN;
    if (has_unet) fmt = H3LoraFormat::MUSUBI_KOHYA;
    else if (has_diffusers) fmt = H3LoraFormat::DIFFUSERS_PEFT;
    else if (has_native) fmt = has_default ? H3LoraFormat::DIFFSYNTH_PEFT : H3LoraFormat::H3_NATIVE;
    else {
        err = "unknown LoRA module namespace in " + path;
        return false;
    }
    out.format = fmt;
    out.report.format = fmt;

    // ---- QKV layout resolution (decision: flag > envelope unless conflict) --
    H3LoraQkvLayout env_layout = H3LoraQkvLayout::CONTIGUOUS;
    if (fmt == H3LoraFormat::DIFFSYNTH_PEFT) env_layout = H3LoraQkvLayout::PER_HEAD;
    if (fmt == H3LoraFormat::DIFFUSERS_PEFT) env_layout = H3LoraQkvLayout::AUTO;
    if (fmt == H3LoraFormat::DIFFUSERS_PEFT) {
        if (opt.qkv_layout != H3LoraQkvLayout::AUTO) {
            err = "--lora-qkv-layout cannot be used with a Diffusers split to_q/k/v LoRA";
            return false;
        }
        out.qkv_layout = H3LoraQkvLayout::AUTO;
        out.layout_desc = "split";
        out.report.qkv_layout = H3LoraQkvLayout::AUTO;
        out.report.layout_desc = "split";
        out.report.layout_inferred = true;
    } else {
        if (opt.qkv_layout != H3LoraQkvLayout::AUTO && opt.qkv_layout != env_layout) {
            err = std::string("layout conflict: --lora-qkv-layout=") +
                  h3_lora_qkv_layout_name(opt.qkv_layout) + " but envelope implies " +
                  h3_lora_qkv_layout_name(env_layout);
            return false;
        }
        const H3LoraQkvLayout eff = opt.qkv_layout != H3LoraQkvLayout::AUTO ? opt.qkv_layout : env_layout;
        out.qkv_layout = eff;
        out.layout_desc = h3_lora_qkv_layout_name(eff);
        out.report.qkv_layout = eff;
        out.report.layout_desc = out.layout_desc;
        out.report.layout_inferred = opt.qkv_layout == H3LoraQkvLayout::AUTO;
    }

    // ---- factor pairs -----------------------------------------------------
    std::map<std::string, Rec> recs;
    int unknown_keys = 0;
    for (size_t ki = 0; ki < nkeys.size(); ++ki) {
        const std::string &k = nkeys[ki];
        FactorKey fk;
        if (!parse_factor_key(k, fk) || fk.type == FactorType::NONE) {
            ++unknown_keys;
            continue;
        }
        if (!fk.slot.empty() && fk.slot != "default") {
            err = "unsupported PEFT adapter slot '" + fk.slot + "' at key " + k;
            return false;
        }
        std::string stem = fk.stem;
        if (fmt == H3LoraFormat::MUSUBI_KOHYA) {
            std::string uf;
            if (!unflatten_musubi(stem, uf)) {
                err = "unknown Musubi module name: " + stem;
                return false;
            }
            stem = uf;
        }
        const StTensor *t = file.find(keys[ki]);
        if (!t) {
            err = "safetensors key disappeared: " + keys[ki];
            return false;
        }
        Rec &r = recs[stem];
        if (fk.type == FactorType::ALPHA) {
            if (r.alpha) { err = "duplicate alpha for " + stem; return false; }
            r.alpha = t;
        } else if (fk.type == FactorType::A) {
            if (r.a) { err = "duplicate lora_A for " + stem; return false; }
            r.a = t;
        } else {
            if (r.b) { err = "duplicate lora_B for " + stem; return false; }
            r.b = t;
        }
        if (!fk.slot.empty()) {
            if (r.has_slot && r.slot != fk.slot) { err = "mixed adapter slots for " + stem; return false; }
            r.has_slot = true;
            r.slot = fk.slot;
        }
    }

    bool any_alpha = false;
    for (auto &kv : recs)
        if (kv.second.a && kv.second.b && kv.second.alpha) any_alpha = true;
    float global_alpha = 0.0f;
    bool have_global = false;
    std::string alpha_source = "per-module";
    if (!any_alpha) {
        const char *mkeys[] = {"alpha", "network_alpha", "lora_alpha"};
        for (auto mk : mkeys) {
            float v = 0.0f;
            if (parse_float_text(file.meta(mk), v)) {
                global_alpha = v;
                have_global = true;
                break;
            }
        }
        alpha_source = have_global ? "metadata" : "fallback";
    }
    out.report.alpha_source = alpha_source;

    // ---- resolve targets and validate shapes ------------------------------
    std::vector<Parsed> parsed;
    int adapter_modules = 0;
    int mapped = 0, missing = 0, unsupported = 0, shape_bad = 0;
    std::vector<std::string> warnings;
    std::vector<std::string> skipped;
    for (auto &kv : recs) {
        Rec &r = kv.second;
        if (!r.a || !r.b) {
            if (r.alpha) warnings.push_back("alpha without A/B for " + kv.first);
            continue;
        }
        ++adapter_modules;
        TargetSpec ts;
        MapResult mr;
        if (fmt == H3LoraFormat::DIFFUSERS_PEFT) mr = map_diffusers(kv.first, dims, ts);
        else mr = map_native(kv.first, dims, fmt, ts);
        if (mr == MapResult::MISSING) { ++missing; skipped.push_back(kv.first); continue; }
        if (mr == MapResult::UNKNOWN) { ++unknown_keys; skipped.push_back(kv.first); continue; }
        if (mr == MapResult::UNSUPPORTED) { ++unsupported; skipped.push_back(kv.first); continue; }

        const StTensor &A = *r.a, &B = *r.b;
        const int rank = A.shape.empty() ? 0 : int(A.shape[0]);
        const int in = A.shape.size() > 1 ? int(A.cols()) : 0;
        if (int(B.shape.size()) != 2 || B.shape[1] != rank) {
            ++shape_bad; warnings.push_back("A/B rank mismatch for " + kv.first); continue;
        }
        if (in != ts.in || int(B.shape[0]) != ts.out_rows || int(A.shape[0]) != rank) {
            ++shape_bad;
            warnings.push_back("target shape mismatch for " + kv.first);
            continue;
        }
        float alpha = 1.0f;
        if (r.alpha) {
            if (!scalar_f32(*r.alpha, alpha)) {
                ++shape_bad; warnings.push_back("bad alpha scalar for " + kv.first); continue;
            }
        } else if (have_global) {
            alpha = global_alpha;
        } else {
            alpha = float(rank);
        }
        Parsed p;
        p.a = r.a;
        p.b = r.b;
        p.t = ts;
        p.rank = rank;
        p.in = in;
        p.out_rows = ts.out_rows;
        p.alpha = alpha;
        p.tf = ts.tf;
        parsed.push_back(p);
        ++mapped;
    }

    // The per-step slots are block layers followed by refiner layers.  Host
    // targets (slot < 0) are packed after the per-step blob.
    std::sort(parsed.begin(), parsed.end(), [](const Parsed &a, const Parsed &b) {
        const int sa = a.t.slot < 0 ? 1000000 : a.t.slot;
        const int sb = b.t.slot < 0 ? 1000000 : b.t.slot;
        if (sa != sb) return sa < sb;
        if (int(a.t.kind) != int(b.t.kind)) return int(a.t.kind) < int(b.t.kind);
        if (a.t.layer != b.t.layer) return a.t.layer < b.t.layer;
        return a.t.out_begin < b.t.out_begin;
    });

    H3LoraCompute comp = opt.compute;
    if (comp == H3LoraCompute::AUTO) {
        comp = H3LoraCompute::BF16;
        for (const auto &p : parsed)
            if (p.a->dtype == "F32" || p.b->dtype == "F32") { comp = H3LoraCompute::F32; break; }
    }
    const size_t elem = (comp == H3LoraCompute::F32) ? 4 : 2;
    size_t total = 0;
    for (auto &p : parsed) {
        total += size_t(p.rank) * size_t(p.in) * elem;
        total += size_t(p.out_rows) * size_t(p.rank) * elem;
    }
    out.factors.resize(total);
    out.slot_off.assign(size_t(dims.layers + dims.refiner), 0);
    out.slot_bytes.assign(size_t(dims.layers + dims.refiner), 0);
    out.modules.reserve(parsed.size());

    size_t off = 0;
    const H3LoraCompute dt = comp;
    for (auto &p : parsed) {
        const size_t a_bytes = size_t(p.rank) * size_t(p.in) * elem;
        const size_t b_bytes = size_t(p.out_rows) * size_t(p.rank) * elem;
        if (p.t.slot >= 0 && out.slot_bytes[size_t(p.t.slot)] == 0)
            out.slot_off[size_t(p.t.slot)] = off;
        std::vector<int> map;
        if (p.tf == TF::QKV_PER_HEAD) {
            if (p.out_rows != 3 * dims.di || dims.H * dims.dh != dims.di) {
                err = "per-head QKV transform shape mismatch";
                return false;
            }
            map.resize(size_t(p.out_rows));
            for (int ph = 0; ph < 3; ++ph)
                for (int h = 0; h < dims.H; ++h)
                    for (int i = 0; i < dims.dh; ++i) {
                        const int out_row = ph * dims.di + h * dims.dh + i;
                        const int src_row = (h * 3 + ph) * dims.dh + i;
                        map[size_t(out_row)] = src_row;
                    }
        } else if (p.tf == TF::FC1_SWAP) {
            if (p.out_rows % 2) { err = "fc1 rows must be even"; return false; }
            const int half = p.out_rows / 2;
            map.resize(size_t(p.out_rows));
            for (int r = 0; r < p.out_rows; ++r) map[size_t(r)] = (r + half) % p.out_rows;
        }
        uint8_t *dst = out.factors.data() + off;
        H3LoraModule m;
        m.kind = p.t.kind;
        m.refiner = p.t.refiner;
        m.layer = p.t.layer;
        m.slot = p.t.slot;
        m.in = p.in;
        m.rank = p.rank;
        m.out_begin = p.t.out_begin;
        m.out_rows = p.out_rows;
        m.alpha = p.alpha;
        m.a_off = off;
        std::string e2;
        if (!copy_rows(*p.a, dst, p.rank, p.in, dt, nullptr, e2)) {
            err = "copy A: " + e2;
            return false;
        }
        off += a_bytes;
        if (!copy_rows(*p.b, out.factors.data() + off, p.out_rows, p.rank, dt,
                    map.empty() ? nullptr : &map, e2)) {
            err = "copy B: " + e2;
            return false;
        }
        m.b_off = off;
        off += b_bytes;
        if (p.t.slot >= 0)
            out.slot_bytes[size_t(p.t.slot)] = off - out.slot_off[size_t(p.t.slot)];
        out.modules.push_back(m);
    }
    out.max_slot_bytes = 0;
    for (auto b : out.slot_bytes) out.max_slot_bytes = std::max(out.max_slot_bytes, b);

    if (dims.layers + dims.refiner > 0) {
        // diagnostics
        const float cov = adapter_modules ? float(mapped) / float(adapter_modules) : 0.0f;
        out.report.total_tensor_keys = int(keys.size());
        out.report.adapter_modules = adapter_modules;
        out.report.mapped_modules = mapped;
        out.report.missing_modules = missing;
        out.report.unsupported_modules = unsupported;
        out.report.shape_mismatches = shape_bad;
        out.report.unknown_keys = unknown_keys;
        out.report.coverage = cov;
        out.report.compute = dt;
        out.report.compute_name = h3_lora_compute_name(dt);
        out.report.warnings = warnings;
        out.report.skipped_keys = skipped;
        out.compute = dt;
    }

    if (mapped == 0) {
        err = "no MiniMax-H3 LoRA module could be mapped";
        return false;
    }
    if (opt.strict && (missing || unsupported || shape_bad || unknown_keys)) {
        err = ::fmt("strict LoRA load rejected: missing=%d unsupported=%d shape=%d unknown=%d",
                missing, unsupported, shape_bad, unknown_keys);
        return false;
    }
    if (shape_bad) {
        std::ostringstream s;
        s << "LoRA has " << shape_bad << " shape/alpha mismatch(es); first: "
          << (warnings.empty() ? "?" : warnings.front());
        err = s.str();
        return false;
    }
    if (!opt.allow_partial && (missing || unsupported || unknown_keys)) {
        err = ::fmt("partial LoRA load rejected (mapped=%d of %d)", mapped, adapter_modules);
        return false;
    }
    if (out.report.coverage < 0.50f) {
        err = ::fmt("LoRA coverage %.1f%% is below the 50%% threshold", out.report.coverage * 100.0f);
        return false;
    }
    file.close();
    return true;
}
