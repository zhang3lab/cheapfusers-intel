// real.cpp -- real-input host side: checkpoint, fixtures, tables, encoding.
#include "real.h"

#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <thread>
#include <unordered_map>

#include <unistd.h>

#include "cinfba/cinfba_schemeB.hpp"
#include "h3_input_pack.h"
#include "l0.h"
#include "torch_rng.h"

static const char *TAG = "real";

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------
static inline uint16_t f32_to_bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return uint16_t(u >> 16);
}
static inline float bf16_to_f32_word(uint16_t u) {
    uint32_t b = uint32_t(u) << 16;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}
// round-to-nearest-even f32 -> bf16, the rounding `torch.to(bfloat16)` does
static inline uint16_t f32_to_bf16_rn(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) return uint16_t(u >> 16);   // inf/nan
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return uint16_t(u >> 16);
}

// oneDNN's matmul wants the weights as [K][N]; the checkpoint stores [N][K]
template <typename T>
static void to_kn(const std::vector<T> &src, std::vector<T> &dst, int N, int K) {
    dst.resize(src.size());
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k) dst[size_t(k) * N + n] = src[size_t(n) * K + k];
}

// ---------------------------------------------------------------------------
// checkpoint
// ---------------------------------------------------------------------------
const StTensor *RealWeights::get(const std::string &name) const {
    std::string shard = idx.shard_for(name);
    if (shard.empty()) return nullptr;
    for (auto &s : shards) {
        const StTensor *t = s->find(name);
        if (t) return t;
    }
    return nullptr;
}

const uint16_t *RealWeights::adaln_w_bf16(int l) const {
    std::string n = "transformer_blocks." + std::to_string(l) + ".adaln_proj.linear.weight";
    const StTensor *t = get(n);
    if (!t || t->dtype != "BF16") die("adaln_w_bf16: %s missing", n.c_str());
    return (const uint16_t *)t->data;
}

std::vector<std::string> RealWeights::block_names(int l) const {
    return idx.with_prefix("transformer_blocks." + std::to_string(l) + ".");
}
std::vector<std::string> RealWeights::refiner_names(int l) const {
    return idx.with_prefix("token_refiner.refiner_blocks." + std::to_string(l) + ".");
}

namespace {

std::string lower_ascii(std::string s) {
    for (char &c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool normalize_variant(const std::string &in, std::string &out) {
    const std::string v = lower_ascii(in);
    if (v == "fl2va") { out = "fl2va"; return true; }
    if (v == "ref2va") { out = "ref2va"; return true; }
    return false;
}

std::string strip_trailing_slashes(std::string s) {
    while (s.size() > 1 && s.back() == '/') s.pop_back();
    return s;
}

std::string path_basename(const std::string &path) {
    const size_t slash = path.find_last_of('/');
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

std::string path_parent(const std::string &path) {
    const size_t slash = path.find_last_of('/');
    if (slash == std::string::npos) return ".";
    if (slash == 0) return "/";
    return path.substr(0, slash);
}

bool readable_file(const std::string &path) {
    return ::access(path.c_str(), R_OK) == 0;
}

// Return false only on a hard metadata error; `found=false` means no authoritative
// variant metadata was available.
bool probe_variant(const std::string &model_dir, std::string &variant, std::string &source,
        bool &found, std::string &err) {
    found = false;
    // Optional per-model sidecar, e.g. {"variant":"ref2va"}.  This is useful for
    // merged/renamed checkpoints whose path no longer identifies the partition.
    const std::string sidecar = model_dir + "/h3_variant.json";
    if (readable_file(sidecar)) {
        std::string val;
        bool have = false;
        std::string jerr;
        if (!json_file_get_string(sidecar, "variant", val, have, jerr) ||
            (!have && !json_file_get_string(sidecar, "partition", val, have, jerr))) {
            err = "h3_variant.json: " + jerr;
            return false;
        }
        if (!have) {
            err = "h3_variant.json: no \"variant\" or \"partition\" string";
            return false;
        }
        if (!normalize_variant(val, variant)) {
            err = "h3_variant.json: unknown variant \"" + val + "\"";
            return false;
        }
        source = "h3_variant.json";
        found = true;
        return true;
    }

    const std::string parent = path_parent(model_dir);
    const std::string index = parent + "/model_index.json";
    if (readable_file(index)) {
        std::string val;
        bool have = false;
        std::string jerr;
        if (!json_file_get_string(index, "_minimax_h3.partition", val, have, jerr)) {
            err = "model_index.json: " + jerr;
            return false;
        }
        if (have) {
            if (!normalize_variant(val, variant)) {
                err = "model_index.json: unknown partition \"" + val + "\"";
                return false;
            }
            source = "model_index.json:_minimax_h3.partition";
            found = true;
            return true;
        }
        // The top-level Diffusers pipeline has both entries and no partition
        // field.  The entry name is the model-card convention: `transformer_ref`
        // is the Ref2VA specialist, `transformer` is the FL2VA one.
        const std::string base = path_basename(model_dir);
        std::string kind;
        bool has_ref = false;
        if (!json_file_get_kind(index, "transformer_ref", kind, has_ref, jerr)) {
            err = "model_index.json: " + jerr;
            return false;
        }
        if (has_ref && base == "transformer_ref") {
            variant = "ref2va";
            source = "model_index.json:transformer_ref";
            found = true;
            return true;
        }
        bool has_plain = false;
        if (base == "transformer") {
            if (!json_file_get_kind(index, "transformer", kind, has_plain, jerr)) {
                err = "model_index.json: " + jerr;
                return false;
            }
            if (has_ref && has_plain) {
                variant = "fl2va";
                source = "model_index.json:transformer (with transformer_ref)";
                found = true;
                return true;
            }
        }
    }
    return true;
}

}  // namespace

bool RealWeights::load(const std::string &model_dir, const std::string &variant_request,
        std::string &err) {
    const std::string dir = strip_trailing_slashes(model_dir);
    std::string detected, detected_source;
    bool detected_found = false;
    if (!probe_variant(dir, detected, detected_source, detected_found, err)) return false;
    const std::string req = lower_ascii(variant_request.empty() ? "auto" : variant_request);
    if (req != "auto") {
        std::string explicit_variant;
        if (!normalize_variant(req, explicit_variant)) {
            err = "unknown --model-variant \"" + variant_request +
                  "\" (expected auto, fl2va or ref2va)";
            return false;
        }
        if (detected_found && detected != explicit_variant) {
            err = "model-variant mismatch: --model-variant " + explicit_variant +
                  " but " + detected_source + " says " + detected;
            return false;
        }
        variant = explicit_variant;
        variant_source = detected_found ? ("--model-variant (matches " + detected_source + ")")
                                        : "--model-variant (no independent metadata)";
    } else {
        if (!detected_found) {
            err = "cannot infer the H3 model variant from " + dir +
                  " (no h3_variant.json and no model_index.json partition); "
                  "pass --model-variant fl2va|ref2va";
            return false;
        }
        variant = detected;
        variant_source = detected_source;
    }
    this->model_dir = dir;
    logf("%s: model variant %s (%s)", TAG, variant.c_str(), variant_source.c_str());
    if (!idx.load(dir + "/diffusion_pytorch_model.safetensors.index.json", err)) return false;
    // one mmap per shard, kept for the whole run: the encoder reads them layer by layer
    std::vector<std::string> shard_names;
    for (auto &kv : idx.map)
        if (std::find(shard_names.begin(), shard_names.end(), kv.second) == shard_names.end())
            shard_names.push_back(kv.second);
    for (auto &sn : shard_names) {
        shards.emplace_back(new SafeTensors);
        if (!shards.back()->open(model_dir + "/" + sn, err)) {
            err = sn + ": " + err;
            return false;
        }
        logf("%s: mmap %-45s %6zu tensors, %6.2f GiB", TAG, sn.c_str(), shards.back()->names.size(),
                shards.back()->map_bytes / 1073741824.0);
    }

    auto need_bf16 = [&](const char *n, std::vector<uint16_t> &dst) -> const StTensor * {
        const StTensor *t = get(n);
        if (!t) { err = std::string("missing tensor ") + n; return nullptr; }
        if (!st_to_bf16(*t, dst, err)) return nullptr;
        return t;
    };
    auto need_f32 = [&](const char *n, std::vector<float> &dst) -> const StTensor * {
        const StTensor *t = get(n);
        if (!t) { err = std::string("missing tensor ") + n; return nullptr; }
        if (!st_to_f32(*t, dst, err)) return nullptr;
        return t;
    };

    // prelude
    {
        const StTensor *t = need_f32("proj_in.weight", proj_in_w);
        if (!t) return false;
        if (t->rows() != dims.d || t->cols() != dims.patch) { err = "proj_in shape"; return false; }
        if (!need_f32("proj_in.bias", proj_in_b)) return false;
        if (!need_f32("audio_proj_in.weight", aproj_in_w)) return false;
        if (!need_f32("audio_proj_in.bias", aproj_in_b)) return false;
        if (!need_bf16("context_embedder.weight", cemb_w)) return false;
        if (!need_bf16("context_embedder.bias", cemb_b)) return false;
        if (!need_f32("time_embedder.linear_1.weight", temb1_w)) return false;
        if (!need_f32("time_embedder.linear_1.bias", temb1_b)) return false;
        if (!need_f32("time_embedder.linear_2.weight", temb2_w)) return false;
        if (!need_f32("time_embedder.linear_2.bias", temb2_b)) return false;
        if (!need_bf16("norm_out.linear.weight", normout_lin_w)) return false;
        if (!need_bf16("norm_out.linear.bias", normout_lin_b)) return false;
        if (!need_bf16("norm_out.norm.weight", normout_w)) return false;
        normout_lin_b_f.resize(normout_lin_b.size());
        for (size_t i = 0; i < normout_lin_b.size(); ++i)
            normout_lin_b_f[i] = bf16_to_f32_word(normout_lin_b[i]);
        normout_w_f.resize(normout_w.size());
        for (size_t i = 0; i < normout_w.size(); ++i) normout_w_f[i] = bf16_to_f32_word(normout_w[i]);
        if (!need_f32("proj_out.weight", proj_out_w)) return false;
        if (!need_f32("proj_out.bias", proj_out_b)) return false;
        if (!need_f32("audio_proj_out.weight", aproj_out_w)) return false;
        if (!need_f32("audio_proj_out.bias", aproj_out_b)) return false;
        // shape checks against the constants
        if (proj_in_w.size() != size_t(dims.d) * dims.patch || proj_in_b.size() != size_t(dims.d)) {
            err = "proj_in shape mismatch";
            return false;
        }
        if (aproj_in_w.size() != size_t(dims.d) * dims.audio_ch) { err = "audio_proj_in shape"; return false; }
        if (cemb_w.size() != size_t(dims.d) * dims.text_dim) { err = "context_embedder shape"; return false; }
        if (temb1_w.size() != size_t(dims.temb_hidden) * dims.freq_dim) { err = "time_embedder.linear_1 shape"; return false; }
        if (temb2_w.size() != size_t(dims.temb_dim) * dims.temb_hidden) { err = "time_embedder.linear_2 shape"; return false; }
        if (normout_lin_w.size() != size_t(2 * dims.d) * dims.temb_dim) { err = "norm_out.linear shape"; return false; }
        if (proj_out_w.size() != size_t(dims.patch) * dims.d) { err = "proj_out shape"; return false; }
        if (aproj_out_w.size() != size_t(dims.audio_ch) * dims.d) { err = "audio_proj_out shape"; return false; }
        // transpose the projection weights into the [K][N] layout run_plain() wants
        {
            std::vector<float> t;
            to_kn(proj_in_w, t, dims.d, dims.patch);
            proj_in_w.swap(t);
            to_kn(aproj_in_w, t, dims.d, dims.audio_ch);
            aproj_in_w.swap(t);
            to_kn(proj_out_w, t, dims.patch, dims.d);
            proj_out_w.swap(t);
            to_kn(aproj_out_w, t, dims.audio_ch, dims.d);
            aproj_out_w.swap(t);
            std::vector<uint16_t> tb;
            to_kn(cemb_w, tb, dims.d, dims.text_dim);
            cemb_w.swap(tb);
            // normout_lin_w stays [N][K]: it is only read by the host AdaLN pass
        }
    }

    // per-layer small tensors
    normw.assign(size_t(dims.layers) * 2 * dims.d, 0.0f);
    qkw.assign(size_t(dims.layers) * 2 * dims.dh, 0.0f);
    adaln_bias.assign(size_t(dims.layers) * dims.adaln_n, 0.0f);
    refiner_fnw.assign(size_t(dims.refiner) * dims.d, 0);
    for (int l = 0; l < dims.layers; ++l) {
        const std::string p = "transformer_blocks." + std::to_string(l) + ".";
        std::vector<uint16_t> tmp;
        for (int k = 0; k < 2; ++k) {
            const char *n = k ? "norm2.weight" : "norm1.weight";
            if (!need_bf16((p + n).c_str(), tmp)) return false;
            if (tmp.size() != size_t(dims.d)) { err = p + n + " shape"; return false; }
            for (int j = 0; j < dims.d; ++j)
                normw[(size_t(l) * 2 + size_t(k)) * dims.d + j] = bf16_to_f32_word(tmp[j]);
        }
        for (int k = 0; k < 2; ++k) {
            const char *n = k ? "attn.norm_k.weight" : "attn.norm_q.weight";
            if (!need_bf16((p + n).c_str(), tmp)) return false;
            if (tmp.size() != size_t(dims.dh)) { err = p + n + " shape"; return false; }
            for (int j = 0; j < dims.dh; ++j)
                qkw[(size_t(l) * 2 + size_t(k)) * dims.dh + j] = bf16_to_f32_word(tmp[j]);
        }
        if (!need_bf16((p + "adaln_proj.linear.bias").c_str(), tmp)) return false;
        if (tmp.size() != size_t(dims.adaln_n)) { err = p + "adaln bias shape"; return false; }
        for (int j = 0; j < dims.adaln_n; ++j)
            adaln_bias[size_t(l) * dims.adaln_n + j] = bf16_to_f32_word(tmp[j]);
    }
    {
        std::vector<uint16_t> tmp;
        if (!need_bf16("token_refiner.final_norm.weight", tmp)) return false;
        for (int j = 0; j < dims.d; ++j) refiner_fnw[j] = tmp[j];
    }
    logf("%s: checkpoint loaded: %d blocks, %d refiner blocks, %zu tensors", TAG, dims.layers,
            dims.refiner, idx.map.size());
    return true;
}

// ---------------------------------------------------------------------------
// scheme-B encoding of a real block
// ---------------------------------------------------------------------------
namespace {

// Encode rows [n_off, n_off+n_rows) of an [N_total][K] bf16 weight matrix into
// the tile-major SoA stream.  H is the exponent base; the rare values outside
// [H, H+7] are clamped (snapped) to the nearest representable magnitude.
void encode_rows(uint8_t *stream, const uint16_t *W, int n_off, int n_rows, int N_total, int K, int H,
        int nthreads, EncodeStats &st) {
    (void)N_total;
    const int tiles = n_rows / cinfbaB::kRowsPerTile;
    const int nrec = tiles * 4 * (K / 2);
    std::atomic<int> next{0};
    std::atomic<uint64_t> snapped{0}, huge{0};
    int nt = std::max(1, std::min(nthreads, tiles));
    auto worker = [&]() {
        uint64_t ls = 0, lh = 0;
        for (;;) {
            int t = next.fetch_add(1);
            if (t >= tiles) break;
            const int n0 = n_off + t * cinfbaB::kRowsPerTile;
            for (int g = 0; g < 4; ++g) {
                const int nn = n0 + 4 * g;
                for (int p = 0; p < K / 2; ++p) {
                    uint16_t w[4][2];
                    int8_t q[4][2];
                    bool esc = false;
                    for (int r = 0; r < 4; ++r) {
                        // W is the tensor's own [N][K] matrix: rows are offset by
                        // n0 inside the *stream*, so subtract n_off here
                        const uint16_t *row = W + size_t(nn - n_off + r) * K;
                        for (int j = 0; j < 2; ++j) {
                            uint16_t v = row[2 * p + j];
                            w[r][j] = v;
                            const int E = int((v >> 7) & 0xFF);
                            int qq = (E >> 1) - H;
                            if (qq < 0) { qq = 0; esc = true; ls++; }
                            else if (qq > 7) { qq = 7; esc = true; lh++; }
                            q[r][j] = int8_t(qq);
                        }
                    }
                    uint8_t rec[cinfbaB::kRecordBytes];
                    if (esc) {
                        // rebuild the bf16 word from the snapped exponent, keeping
                        // sign, the low exponent bit and the mantissa
                        uint16_t ws[4][2];
                        for (int r = 0; r < 4; ++r)
                            for (int j = 0; j < 2; ++j) {
                                uint16_t v = w[r][j];
                                const int E = int((v >> 7) & 0xFF);
                                const uint16_t E2 = uint16_t((2 * (H + q[r][j])) | (E & 1));
                                ws[r][j] = uint16_t((v & 0x807Fu) | (E2 << 7));
                            }
                        int Hv[4] = {H, H, H, H};
                        cinfbaB::packRecord(ws, Hv, rec);
                    } else {
                        int Hv[4] = {H, H, H, H};
                        cinfbaB::packRecord(w, Hv, rec);
                    }
                    cinfbaB::storeRecordSoA(stream, nn, 2 * p, K, rec);
                }
            }
        }
        snapped += ls;
        huge += lh;
    };
    std::vector<std::thread> th;
    for (int i = 0; i < nt; ++i) th.emplace_back(worker);
    for (auto &x : th) x.join();
    st.values += uint64_t(nrec) * 8;
    st.snapped += snapped;
    st.huge += huge;
}

const uint16_t *tensor_rows(const RealWeights &w, const char *name, int &N, int &K, std::string &err,
        bool *dummy = nullptr) {
    const StTensor *t = w.get(name);
    if (!t) {
        err = std::string("missing tensor ") + name;
        return nullptr;
    }
    if (t->dtype != "BF16") {
        err = std::string(name) + " is " + t->dtype + ", expected BF16";
        return nullptr;
    }
    N = int(t->rows());
    K = int(t->cols());
    (void)dummy;
    return (const uint16_t *)t->data;
}

}  // namespace

void RealWeights::scan_hrep(int nthreads, const std::string &cache, bool skip_adaln) {
    // cache: "hrep 56 56 58 57 56" (+ the observed ranges, for the log)
    auto load_cache = [&]() -> bool {
        if (cache.empty()) return false;
        FILE *f = std::fopen(cache.c_str(), "r");
        if (!f) return false;
        int mn[5], mx[5], hr[5];
        int got = std::fscanf(f, "hrep %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d", &hr[0], &hr[1],
                &hr[2], &hr[3], &hr[4], &mn[0], &mn[1], &mn[2], &mn[3], &mn[4], &mx[0], &mx[1],
                &mx[2], &mx[3], &mx[4]);
        std::fclose(f);
        if (got != 15) return false;
        for (int i = 0; i < 5; ++i) {
            hrep[i] = hr[i];
            hrep_min[i] = mn[i];
            hrep_max[i] = mx[i];
        }
        logf("%s: hrep from cache: qkv %d out %d ff %d down %d adaln %d", TAG, hrep[0], hrep[1],
                hrep[2], hrep[3], hrep[4]);
        return true;
    };
    if (load_cache()) return;

    const int NT = 5;
    std::atomic<int> mn[NT], mx[NT];
    for (int i = 0; i < NT; ++i) {
        mn[i] = 255;
        mx[i] = -1;
    }
    auto scan_one = [&](const uint16_t *W, int64_t n, int ty) {
        int lo = 255, hi = -1;
        for (int64_t i = 0; i < n; ++i) {
            const uint32_t e = (W[i] >> 7) & 0xFFu;
            if (!e) continue;                       // zero / subnormal: ignore
            const int p = int(e >> 1);
            lo = std::min(lo, p);
            hi = std::max(hi, p);
        }
        if (hi < 0) return;
        int cur = mn[ty].load();
        while (lo < cur && !mn[ty].compare_exchange_weak(cur, lo)) {}
        cur = mx[ty].load();
        while (hi > cur && !mx[ty].compare_exchange_weak(cur, hi)) {}
    };
    const int layers = dims.layers;
    std::atomic<int> next{0};
    auto worker = [&]() {
        for (;;) {
            const int t = next.fetch_add(1);
            if (t >= layers * NT) break;
            const int l = t / NT, ty = t % NT;
            if (skip_adaln && ty == 4) continue;
            const std::string p = "transformer_blocks." + std::to_string(l) + ".";
            std::string err;
            int N = 0, K = 0;
            if (ty == 0) {
                const char *names[3] = {"attn.to_q.weight", "attn.to_k.weight", "attn.to_v.weight"};
                for (int i = 0; i < 3; ++i) {
                    const uint16_t *W = tensor_rows(*this, (p + names[i]).c_str(), N, K, err);
                    if (!W) die("scan_hrep: %s", err.c_str());
                    scan_one(W, int64_t(N) * K, 0);
                }
            } else {
                const char *nm = ty == 1 ? "attn.to_out.0.weight"
                        : ty == 2         ? "ff.net.0.proj.weight"
                        : ty == 3         ? "ff.net.2.weight"
                                          : "adaln_proj.linear.weight";
                const uint16_t *W = tensor_rows(*this, (p + nm).c_str(), N, K, err);
                if (!W) die("scan_hrep: %s", err.c_str());
                scan_one(W, int64_t(N) * K, ty);
            }
        }
    };
    double t0 = now_sec();
    std::vector<std::thread> th;
    for (int i = 0; i < std::max(1, nthreads); ++i) th.emplace_back(worker);
    for (auto &x : th) x.join();
    for (int i = 0; i < NT; ++i) {
        hrep_min[i] = mn[i].load();
        hrep_max[i] = mx[i].load();
        if (hrep_max[i] < 0) {          // no data (should not happen)
            hrep[i] = kCinfbaH;
            hrep_min[i] = hrep_max[i] = 0;
        } else {
            hrep[i] = std::max(hrep_min[i], hrep_max[i] - 7);
        }
    }
    logf("%s: exponent scan %.1f s: qkv [%d,%d]->H=%d  out [%d,%d]->H=%d  ff [%d,%d]->H=%d  "
         "down [%d,%d]->H=%d  adaln [%d,%d]->H=%d", TAG, now_sec() - t0, hrep_min[0], hrep_max[0],
            hrep[0], hrep_min[1], hrep_max[1], hrep[1], hrep_min[2], hrep_max[2], hrep[2],
            hrep_min[3], hrep_max[3], hrep[3], hrep_min[4], hrep_max[4], hrep[4]);
    if (!cache.empty()) {
        FILE *f = std::fopen(cache.c_str(), "w");
        if (f) {
            std::fprintf(f, "hrep %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d\n", hrep[0], hrep[1],
                    hrep[2], hrep[3], hrep[4], hrep_min[0], hrep_min[1], hrep_min[2], hrep_min[3],
                    hrep_min[4], hrep_max[0], hrep_max[1], hrep_max[2], hrep_max[3], hrep_max[4]);
            std::fclose(f);
        }
    }
}

void encode_rows_public(uint8_t *stream, const uint16_t *W, int n_off, int n_rows, int N_total,
        int K, int H, int nthreads, EncodeStats &st) {
    encode_rows(stream, W, n_off, n_rows, N_total, K, H, nthreads, st);
}

void real_encode_block(uint8_t *dst, const Shapes &s, const WLayout &L, int layer, const RealWeights &w,
        int nthreads, EncodeStats &st) {
    const int *Hv = w.hrep;
    const int H = Hv[0];
    const std::string p = "transformer_blocks." + std::to_string(layer) + ".";
    std::string err;

    // QKV: three [di][d] tensors concatenated along N (Q at 0, K at di, V at 2di)
    {
        const char *names[3] = {"attn.to_q.weight", "attn.to_k.weight", "attn.to_v.weight"};
        for (int i = 0; i < 3; ++i) {
            int N = 0, K = 0;
            const uint16_t *t = tensor_rows(w, (p + names[i]).c_str(), N, K, err);
            if (!t) die("real_encode_block: %s", err.c_str());
            if (N != s.di || K != s.d) die("real_encode_block: %s is %dx%d", names[i], N, K);
            encode_rows(dst + L.off_qkv, t, i * s.di, s.di, s.qkv_n, s.d, H, nthreads, st);
        }
    }
    {
        int N = 0, K = 0;
        const uint16_t *t = tensor_rows(w, (p + "attn.to_out.0.weight").c_str(), N, K, err);
        if (!t) die("real_encode_block: %s", err.c_str());
        if (N != s.d || K != s.di) die("real_encode_block: to_out is %dx%d", N, K);
        encode_rows(dst + L.off_out, t, 0, N, N, K, Hv[1], nthreads, st);
    }
    {
        int N = 0, K = 0;
        const uint16_t *t = tensor_rows(w, (p + "ff.net.0.proj.weight").c_str(), N, K, err);
        if (!t) die("real_encode_block: %s", err.c_str());
        if (N != s.ff_n || K != s.d) die("real_encode_block: ff proj is %dx%d", N, K);
        encode_rows(dst + L.off_ff, t, 0, N, N, K, Hv[2], nthreads, st);
    }
    {
        int N = 0, K = 0;
        const uint16_t *t = tensor_rows(w, (p + "ff.net.2.weight").c_str(), N, K, err);
        if (!t) die("real_encode_block: %s", err.c_str());
        if (N != s.d || K != s.F) die("real_encode_block: ff down is %dx%d", N, K);
        encode_rows(dst + L.off_down, t, 0, N, N, K, Hv[3], nthreads, st);
    }
    if (s.w_adaln) {
        int N = 0, K = 0;
        const uint16_t *t = tensor_rows(w, (p + "adaln_proj.linear.weight").c_str(), N, K, err);
        if (!t) die("real_encode_block: %s", err.c_str());
        if (N != s.adaln_n || K != s.temb_dim) die("real_encode_block: adaln is %dx%d", N, K);
        encode_rows(dst + L.off_adaln, t, 0, N, N, K, Hv[4], nthreads, st);
    }
}

void real_encode_refiner(uint8_t *dst, const Shapes &s, const WLayout &L, int layer, const RealWeights &w,
        int nthreads, EncodeStats &st) {
    const int *Hv = w.hrep;
    const int H = Hv[0];
    const std::string p = "token_refiner.refiner_blocks." + std::to_string(layer) + ".";
    std::string err;
    {
        const char *names[3] = {"attn.to_q.weight", "attn.to_k.weight", "attn.to_v.weight"};
        for (int i = 0; i < 3; ++i) {
            int N = 0, K = 0;
            const uint16_t *t = tensor_rows(w, (p + names[i]).c_str(), N, K, err);
            if (!t) die("real_encode_refiner: %s", err.c_str());
            if (N != s.di || K != s.d) die("real_encode_refiner: %s is %dx%d", names[i], N, K);
            encode_rows(dst + L.off_qkv, t, i * s.di, s.di, s.qkv_n, s.d, H, nthreads, st);
        }
    }
    {
        int N = 0, K = 0;
        const uint16_t *t = tensor_rows(w, (p + "attn.to_out.0.weight").c_str(), N, K, err);
        if (!t) die("real_encode_refiner: %s", err.c_str());
        encode_rows(dst + L.off_out, t, 0, N, N, K, Hv[1], nthreads, st);
    }
    {
        int N = 0, K = 0;
        const uint16_t *t = tensor_rows(w, (p + "ff.net.0.proj.weight").c_str(), N, K, err);
        if (!t) die("real_encode_refiner: %s", err.c_str());
        encode_rows(dst + L.off_ff, t, 0, N, N, K, Hv[2], nthreads, st);
    }
    {
        int N = 0, K = 0;
        const uint16_t *t = tensor_rows(w, (p + "ff.net.2.weight").c_str(), N, K, err);
        if (!t) die("real_encode_refiner: %s", err.c_str());
        encode_rows(dst + L.off_down, t, 0, N, N, K, Hv[3], nthreads, st);
    }
}

// ---------------------------------------------------------------------------
// case fixtures
// ---------------------------------------------------------------------------
static bool compute_case_S(const Config &cfg, int S_real, int &S, std::string &err) {
    if (getenv("RT_S_POW2")) {           // A/B against pre-2026-12-11 artifacts only
        int tiles = 1;
        while (tiles * 32 < S_real) tiles <<= 1;
        S = tiles * 32;
    } else {
        S = ((S_real + 127) / 128) * 128;
    }
    if (S < S_real || S % 128 || (S / 32) % std::max(1, cfg.attn_segments)) {
        err = "padded S does not fit the attention split";
        return false;
    }
    return true;
}

static void build_rope_tables(const RealDims &dims, int S_real, int S, const double *pos,
                              std::vector<float> &rope_c, std::vector<float> &rope_s) {
    const int F = dims.rope_freq, R = dims.rope_dim;
    std::vector<float> inv(F);
    for (int i = 0; i < F; ++i)
        inv[i] = 1.0f / std::pow(dims.rope_theta, float(2 * i) / float(2 * F));
    rope_c.assign(size_t(S) * R, 0.0f);
    rope_s.assign(size_t(S) * R, 0.0f);
    for (int r = 0; r < S_real; ++r) {
        const double *p = pos + size_t(r) * 3;
        float ang[3 * F];
        for (int ax = 0; ax < 3; ++ax)
            for (int i = 0; i < F; ++i) ang[ax * F + i] = float(p[ax]) * inv[i];
        for (int j = 0; j < R; ++j) {
            const int jj = j % (3 * F);
            rope_c[size_t(r) * R + j] = std::cos(ang[jj]);
            rope_s[size_t(r) * R + j] = std::sin(ang[jj]);
        }
    }
    // padding rows repeat row 0 so the table stays finite
    for (int r = S_real; r < S; ++r)
        for (int j = 0; j < R; ++j) {
            rope_c[size_t(r) * R + j] = rope_c[j];
            rope_s[size_t(r) * R + j] = rope_s[j];
        }
}

// P1 input pack: clean reference latents/audio + target geometry + sampling
// parameters.  The packed layout, the two schedules and the initial noise are
// constructed here natively.
static bool load_input_pack_case(const Config &cfg, const RealWeights &w, RealCase &rc,
                                 std::string &err) {
    h3::InputPack pack;
    if (!h3::load_input_pack(cfg.real_case, pack, err)) return false;
    RealCase base;
    base.dims = w.dims;
    if (pack.prompt_embeds.size() != size_t(pack.text_tokens) * w.dims.text_dim) {
        err = "input pack: prompt embedding width does not match the checkpoint";
        return false;
    }
    base.n_text = pack.text_tokens;
    base.prompt = pack.prompt_embeds;

    h3::Layout layout;
    if (!h3::build_layout_from_pack(pack, layout, err)) return false;

    base.input_pack = true;
    base.S_real = layout.S_real;
    if (!compute_case_S(cfg, base.S_real, base.S, err)) return false;
    base.tags.assign(layout.tags.begin(), layout.tags.end());
    base.video_of.assign(size_t(base.S), -1);
    base.audio_of.assign(size_t(base.S), -1);
    for (int r = 0; r < layout.S_real; ++r) {
        base.video_of[size_t(r)] = layout.video_of[size_t(r)];
        base.audio_of[size_t(r)] = layout.audio_of[size_t(r)];
    }
    base.n_cond = layout.n_cond_video;
    base.n_audio_cond = layout.n_cond_audio;
    base.n_video = layout.n_video;
    base.n_audio = layout.n_audio;
    base.target_latent_t = pack.target_latent_t;
    base.target_latent_h = pack.target_latent_h;
    base.target_latent_w = pack.target_latent_w;
    base.target_audio_t = pack.target_audio_t;
    base.rows_per_frame = (base.target_latent_h / 2) * (base.target_latent_w / 2);
    base.target_video_start = layout.target_video_start;
    base.target_audio_start = layout.target_audio_start;
    base.video_runs = layout.video_runs;
    base.audio_runs = layout.audio_runs;
    base.audio_start = layout.target_audio_start;
    base.video_start = layout.target_video_start;
    build_rope_tables(w.dims, base.S_real, base.S, layout.positions.data(), base.rope_c,
                      base.rope_s);

    h3::generate_schedule(pack.num_inference_steps, pack.flow_shift, base.sig_v, base.ts_v);
    h3::generate_schedule(pack.num_inference_steps, pack.audio_flow_shift, base.sig_a,
                          base.ts_a);
    if (base.ts_v.empty() || base.ts_v.size() != base.ts_a.size() ||
        base.sig_v.size() != base.ts_v.size() + 1 ||
        base.sig_a.size() != base.ts_a.size() + 1) {
        err = "input pack: schedule geometry mismatch";
        return false;
    }
    base.cond_video_aug = float(pack.imgvid_cond_noise_aug);
    base.cond_audio_aug = float(pack.audio_cond_noise_aug);

    std::vector<float> xv, av;
    if (!h3::build_initial_noise(pack, layout, 1, 2, 2, w.dims.patch, xv, av, err,
                                 cfg.noise_policy))
        return false;
    base.x_video = std::move(xv);
    base.a_audio = std::move(av);
    base.adaln_idx.assign(size_t(base.S), 0);
    base.ts_idx.assign(size_t(base.S_real), 0);
    rc = std::move(base);
    if (cfg.noise_policy != "auto")
        logf("%s: input pack noise policy: %s", TAG, cfg.noise_policy.c_str());
    logf("%s: input pack: %d rows (%d text, %d cond video, %d cond audio, %d target audio, "
         "%d target video), %zu schedule steps, seed %d, noise policy %s",
         TAG, rc.S_real, rc.n_text, rc.n_cond, rc.n_audio_cond, rc.n_audio - rc.n_audio_cond,
         rc.n_video - rc.n_cond, rc.ts_v.size(), pack.seed, cfg.noise_policy.c_str());
    return true;
}

bool RealCase::load(const Config &cfg, const RealWeights &w, std::string &err) {
    dims = w.dims;
    {
        std::ifstream probe(cfg.real_case + "/pack.json", std::ios::binary);
        if (probe.good()) {
            probe.close();
            return load_input_pack_case(cfg, w, *this, err);
        }
    }
    const std::string dir = cfg.real_case;
    const std::string ladder = cfg.real_steps_dir.empty() ? dir + "/denoise_steps_57_b50_cuda_ladder" : cfg.real_steps_dir;

    // prompt embeddings: the text stream (rows [0, n_text)).
    // I2VA/fl2va fixtures carry the vision presentation in
    // `prompt_embeds_vision_bfloat16.npz`; a plain T2VA fixture has only the
    // text tokens in `prompt_embeds_bfloat16.npz`.
    NpyArray pe;
    {
        std::string e1;
        if (!npz_read(dir + "/prompt_embeds_vision_bfloat16.npz", "prompt_embeds.npy", pe, e1)) {
            std::string e2;
            if (!npz_read(dir + "/prompt_embeds_bfloat16.npz", "prompt_embeds.npy", pe, e2)) {
                err = "prompt_embeds: " + e1 + " | " + e2;
                return false;
            }
        }
    }
    if (pe.dtype != NpDtype::F32 || pe.shape.size() != 2 || pe.shape[1] != dims.text_dim) {
        err = "prompt_embeds shape/dtype";
        return false;
    }
    n_text = int(pe.shape[0]);
    prompt.assign(pe.f32(), pe.f32() + pe.count());

    // layout: tags + position ids of the real rows
    NpyArray tg;
    if (!npy_read(ladder + "/token_tags.npy", tg, err)) return false;
    if (tg.dtype != NpDtype::I64 || tg.shape.size() != 1) { err = "token_tags"; return false; }
    S_real = int(tg.shape[0]);
    tags.assign(tg.i64(), tg.i64() + S_real);

    // segments: [text | conditions | audio | video]
    audio_start = -1;
    for (int r = 0; r < S_real; ++r)
        if (tags[r] == 2) { audio_start = r; break; }
    if (audio_start < 0) { err = "no audio rows in token_tags"; return false; }
    video_start = audio_start;
    while (video_start < S_real && tags[video_start] == 2) ++video_start;
    n_cond = audio_start - n_text;
    n_audio = video_start - audio_start;
    n_video = n_cond + (S_real - video_start);
    // T2VA has no keyframe-conditioned block (n_cond == 0); I2VA/fl2va has one.
    if (n_cond < 0 || n_audio <= 0 || S_real - video_start <= 0) {
        err = "bad packed layout (n_cond=" + std::to_string(n_cond) + " n_audio=" + std::to_string(n_audio) +
              ")";
        return false;
    }
    rows_per_frame = 1008;     // packed rows per latent frame (48x84 / 2x2)
    input_pack = false;
    n_audio_cond = 0;
    target_latent_h = 48;
    target_latent_w = 84;
    target_audio_t = n_audio / 2;
    if (n_audio % 2 || (n_video - n_cond) % rows_per_frame) {
        err = "fixture layout has non-integral target latent geometry";
        return false;
    }
    target_latent_t = (n_video - n_cond) / rows_per_frame;
    target_video_start = video_start;
    target_audio_start = audio_start;
    cond_video_aug = dims.anchor_t;
    cond_audio_aug = 1.0f;
    video_runs.clear();
    if (audio_start > n_text) video_runs.push_back({n_text, audio_start, 0});
    video_runs.push_back({video_start, S_real, n_cond});
    audio_runs.clear();
    if (video_start > audio_start) audio_runs.push_back({audio_start, video_start, 0});

    // Padded length: the sequence is padded to the next 128 rows (61,039 -> 61,056 for
    // this case), not to the next power of two (65,536).  All the attention needs is
    // that every one of the `attn_segments` segments gets whole 32-row K/V tiles and
    // whole 64-row Q panels (S % 128 == 0 with (S/32) % segments == 0); the old
    // power-of-two rule came from the kernel wrapping its tile counter with
    // `tile & (seg_tiles-1)`, and the host now passes a covering mask instead
    // (TODO_07_attn_tile_dispatch.md).  That removes 4,480 padding rows from the
    // planes, the A2A, the packers and the GEMMs; RT_S_POW2=1 restores the old
    // padding for A/B against pre-2026-12-11 artifacts.
    if (!compute_case_S(cfg, S_real, S, err)) return false;

    // position ids -> 3-axis rotary table [S][96]
    NpyArray pos;
    if (!npy_read(ladder + "/position_ids.npy", pos, err)) return false;
    if (pos.dtype != NpDtype::F64 || pos.shape.size() != 2 || pos.shape[1] != 3 || pos.shape[0] != S_real) {
        err = "position_ids shape/dtype";
        return false;
    }
    build_rope_tables(dims, S_real, S, pos.f64(), rope_c, rope_s);

    // schedule
    {
        NpyArray a;
        if (!npz_read(dir + "/schedule.npz", "sigmas_video.npy", a, err)) return false;
        sig_v.assign(a.f32(), a.f32() + a.shape[0]);
        if (!npz_read(dir + "/schedule.npz", "sigmas_audio.npy", a, err)) return false;
        sig_a.assign(a.f32(), a.f32() + a.shape[0]);
        if (!npz_read(dir + "/schedule.npz", "timesteps_video.npy", a, err)) return false;
        ts_v.assign(a.f32(), a.f32() + a.shape[0]);
        if (!npz_read(dir + "/schedule.npz", "timesteps_audio.npy", a, err)) return false;
        ts_a.assign(a.f32(), a.f32() + a.shape[0]);
        if (sig_v.size() < 2 || ts_v.size() + 1 != sig_v.size()) { err = "schedule size"; return false; }
    }

    // row -> modality row maps (over the padded S)
    video_of.assign(S, -1);
    audio_of.assign(S, -1);
    for (int r = 0; r < S_real; ++r) {
        if (r >= n_text && r < audio_start) video_of[r] = r - n_text;
        else if (r >= video_start) video_of[r] = n_cond + (r - video_start);
        else if (r >= audio_start && r < video_start) audio_of[r] = r - audio_start;
    }
    adaln_idx.assign(S, 0);
    ts_idx.assign(S_real, 0);
    logf("%s: case S_real=%d -> S=%d rows: text %d + cond %d + audio %d + video %d (gen %d)", TAG, S_real,
            S, n_text, n_cond, n_audio, n_video, n_video - n_cond);
    logf("%s: rows start: text 0, cond %d, audio %d, video %d", TAG, n_text, audio_start, video_start);
    return true;
}

bool RealCase::begin_step(const Config &cfg, int kk, const RealWeights &w, std::string &err) {
    (void)w;
    k = kk;
    if (kk < 0 || size_t(kk) >= ts_v.size()) { err = "step out of range"; return false; }
    const std::string dir = cfg.real_case +
            (cfg.real_steps_dir.empty() ? "/denoise_steps_57_b50_cuda_ladder" : "");
    const std::string ladder = cfg.real_steps_dir.empty() ? dir : cfg.real_steps_dir;

    t_video = ts_v[size_t(kk)];
    t_audio = ts_a[size_t(kk)];
    // Reference visual/audio rows are pinned at their noise-augmentation
    // timestep; text, target video and target audio follow the schedules.
    t_cond = n_cond > 0 ? std::max(t_video, cond_video_aug) : t_video;
    t_audio_cond = n_audio_cond > 0 ? std::max(t_audio, cond_audio_aug) : t_audio;

    // per-row timestep: use the explicit row->modality maps so interleaved
    // multi-reference audio rows and target rows are classified correctly.
    {
        std::vector<float> rt(S_real);
        for (int r = 0; r < S_real; ++r) {
            const int vo = video_of[size_t(r)];
            const int ao = audio_of[size_t(r)];
            if (vo >= 0 && vo < n_cond) rt[r] = t_cond;
            else if (ao >= 0) rt[r] = (ao < n_audio_cond) ? t_audio_cond : t_audio;
            else rt[r] = t_video;
        }
        std::vector<float> u = rt;
        std::sort(u.begin(), u.end());
        u.erase(std::unique(u.begin(), u.end()), u.end());
        if (u.size() > 8) { err = "too many distinct timesteps"; return false; }
        T = int(u.size());
        for (int i = 0; i < T; ++i) unique_ts[i] = u[size_t(i)];
        for (int r = 0; r < S_real; ++r) {
            int ix = 0;
            while (ix < T && unique_ts[ix] != rt[r]) ++ix;
            if (ix == T) { err = "timestep not found"; return false; }
            ts_idx[size_t(r)] = ix;
            adaln_idx[size_t(r)] = int16_t(ix * 3 + int(tags[size_t(r)]));
        }
    }

    // the step's latents.  A rollout starts at step 0's recorded initial noise and
    // then uses its own previous x_out; a validation ladder instead reads each
    // step's recorded x_in_k so every step is independent.
    if (!input_pack && !(cfg.real_rollout && kk > 0)) {
        const std::string xin = ladder + "/x_in_" + std::to_string(kk) + ".npy";
        const std::string ain = ladder + "/a_x_in_" + std::to_string(kk) + ".npy";
        NpyArray x, a;
        if (!npy_read(xin, x, err)) return false;
        if (x.dtype != NpDtype::F32 || x.shape.size() != 2 || x.shape[0] != n_video || x.shape[1] != dims.patch) {
            err = "x_in shape";
            return false;
        }
        if (!npy_read(ain, a, err)) return false;
        if (a.dtype != NpDtype::F32 || a.shape.size() != 2 || a.shape[0] != n_audio ||
            a.shape[1] != dims.audio_ch) {
            err = "a_x_in shape";
            return false;
        }
        x_video.assign(x.f32(), x.f32() + x.count());
        a_audio.assign(a.f32(), a.f32() + a.count());
    }

    // temb (host, fp32)
    temb.assign(size_t(T) * dims.temb_dim, 0.0f);
    real_time_embedding(dims, unique_ts, T, w, temb.data());
    logf("%s: step %d: t_video %.9g t_audio %.9g t_cond %.9g t_audio_cond %.9g -> %d distinct timesteps",
            TAG, kk, t_video, t_audio, t_cond, t_audio_cond, T);
    return true;
}

// ---------------------------------------------------------------------------
// host math
// ---------------------------------------------------------------------------
void real_time_embedding(const RealDims &d, const float *ts, int T, const RealWeights &w, float *temb) {
    const int half = d.freq_dim / 2;
    std::vector<float> emb(static_cast<size_t>(half));
    std::vector<float> ex(static_cast<size_t>(half));
    for (int i = 0; i < half; ++i)
        ex[size_t(i)] = float(-std::log(10000.0) * double(i) / double(half));
    for (int i = 0; i < half; ++i) emb[size_t(i)] = std::exp(ex[size_t(i)]);
    std::vector<double> h1(size_t(d.temb_hidden));
    std::vector<float> in(size_t(d.freq_dim));
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < half; ++i) {
            const float a = ts[t] * emb[size_t(i)];
            in[size_t(i)] = std::sin(a);                        // sin half ...
            in[size_t(half + i)] = std::cos(a);                 // ... then cos
        }
        // flip_sin_to_cos: [cos | sin]
        for (int i = 0; i < half; ++i) {
            std::swap(in[size_t(i)], in[size_t(half + i)]);
        }
        // linear_1: y[j] = sum_k W1[j][k] x[k] + b1[j]
        for (int j = 0; j < d.temb_hidden; ++j) {
            const float *wr = w.temb1_w.data() + size_t(j) * d.freq_dim;
            double acc = 0;
            for (int i = 0; i < d.freq_dim; ++i) acc += double(wr[i]) * double(in[size_t(i)]);
            const float y = float(acc) + w.temb1_b[size_t(j)];
            h1[size_t(j)] = double(y / (1.0f + std::exp(-y)));   // silu
        }
        // linear_2
        float *out = temb + size_t(t) * d.temb_dim;
        for (int j = 0; j < d.temb_dim; ++j) {
            const float *wr = w.temb2_w.data() + size_t(j) * d.temb_hidden;
            double acc = 0;
            for (int i = 0; i < d.temb_hidden; ++i) acc += double(wr[i]) * h1[size_t(i)];
            out[j] = float(acc) + w.temb2_b[size_t(j)];
        }
    }
}

void real_adaln_tables(const RealDims &d, int T, int stride, const float *out, const float *bias,
        const float *norm1w, const float *norm2w, float *tab) {
    // tab[p][t*3+m][j]; the AdaLN projection's flat layout within one timestep is
    // [m][p][j] (the reference views [T][6*d*3] as [T*3][6*d] and chunks).
    const int row = d.d;
    for (int p = 0; p < 6; ++p)
        for (int t = 0; t < T; ++t)
            for (int m = 0; m < 3; ++m) {
                const size_t src = size_t(t) * d.adaln_n + size_t(m) * size_t(6 * d.d) + size_t(p * d.d);
                // the bias is one [adaln_n] vector per layer, shared by every timestep
                const size_t bsrc = size_t(m) * size_t(6 * d.d) + size_t(p * d.d);
                float *dst = tab + (size_t(p) * size_t(stride) + size_t(t * 3 + m)) * row;
                for (int j = 0; j < d.d; ++j) {
                    const float v = bf16_to_f32_word(
                            f32_to_bf16_rn(out[src + size_t(j)] + bias[bsrc + size_t(j)]));
                    if (p == 1) dst[j] = norm1w[j] * (1.0f + v);
                    else if (p == 4) dst[j] = norm2w[j] * (1.0f + v);
                    else dst[j] = v;
                }
            }
}

void real_normout_tables(const RealDims &d, int T, int stride, const float *lin_out, const float *bias,
        const float *normw, float *tab) {
    // lin_out[t][2d]: [shift | scale];  tab[0] = shift (b), tab[1] = normw*(1+scale) (a)
    for (int t = 0; t < T; ++t) {
        const float *s0 = lin_out + size_t(t) * 2 * d.d;
        const float *s1 = s0 + d.d;
        float *b = tab + size_t(0 * stride + t) * d.d;
        float *a = tab + size_t(1 * stride + t) * d.d;
        for (int j = 0; j < d.d; ++j) {
            const float shift = bf16_to_f32_word(f32_to_bf16_rn(s0[j] + bias[j]));
            const float scale = bf16_to_f32_word(f32_to_bf16_rn(s1[j] + bias[d.d + j]));
            b[j] = shift;
            a[j] = normw[j] * (1.0f + scale);
        }
    }
}

// silu(temb) as bf16 -> f32 rows.  The reference feeds silu(temb).to(bf16) to the
// AdaLN projection and to norm_out.linear alike, so one row per timestep is all
// either of them needs.
static void real_sbf_rows(int T, int temb_dim, const float *temb, std::vector<float> &sbf,
        std::vector<uint16_t> *sbf16 = nullptr) {
    sbf.resize(size_t(T) * temb_dim);
    if (sbf16) sbf16->assign(size_t(T) * temb_dim, 0);
    for (size_t i = 0; i < sbf.size(); ++i) {
        const float t = temb[i];
        const float v = t / (1.0f + std::exp(-t));
        const uint16_t b = f32_to_bf16_rn(v);
        if (sbf16) (*sbf16)[i] = b;
        sbf[i] = bf16_to_f32_word(b);
    }
}

void real_ntab_tables(const RealDims &d, int T, const float *temb, const RealWeights &w,
        std::vector<float> &ntab, const float *lin_delta) {
    const int D = d.d;
    ntab.assign(size_t(2) * 9 * D, 0.0f);
    std::vector<float> sbf;
    real_sbf_rows(T, d.temb_dim, temb, sbf);
    const int N = 2 * D;
    std::vector<float> lin(size_t(T) * N);
    for (int n = 0; n < N; ++n) {
        const uint16_t *wr = w.normout_lin_w.data() + size_t(n) * d.temb_dim;
        for (int t = 0; t < T; ++t) {
            const float *x = sbf.data() + size_t(t) * d.temb_dim;
            double a = 0;
            for (int k = 0; k < d.temb_dim; ++k) a += double(bf16_to_f32_word(wr[k])) * double(x[k]);
            lin[size_t(t) * N + n] = float(a);
        }
    }
    if (lin_delta)
        for (size_t i = 0; i < lin.size(); ++i) lin[i] += lin_delta[i];
    real_normout_tables(d, T, 9, lin.data(), w.normout_lin_b_f.data(), w.normout_w_f.data(),
            ntab.data());
}

void real_build_tables(const RealDims &d, int layers, int T, const float *temb, const RealWeights &w,
        RealTables &out, int nthreads, const float *block_delta, const float *lin_delta) {
    const int D = d.d;
    out.tab.assign(size_t(layers) * 6 * kAdalnMaxSlots * D, 0.0f);
    std::vector<float> sbf;
    real_sbf_rows(T, d.temb_dim, temb, sbf, &out.sbf);
    real_ntab_tables(d, T, temb, w, out.ntab, lin_delta);
    // per-layer AdaLN tables: out[t][n] = sum_k silu(temb)[t][k] * W_l[n][k] + bias[n]
    std::atomic<int> next{0};
    const int nt = std::max(1, nthreads);
    auto worker = [&]() {
        std::vector<float> lin;
        for (;;) {
            const int l = next.fetch_add(1);
            if (l >= layers) break;
            const float *b = w.adaln_bias.data() + size_t(l) * d.adaln_n;
            const uint16_t *W = w.adaln_w_bf16(l);
            lin.assign(size_t(T) * d.adaln_n, 0.0f);
            for (int n = 0; n < d.adaln_n; ++n) {
                const uint16_t *wr = W + size_t(n) * d.temb_dim;
                for (int t = 0; t < T; ++t) {
                    const float *x = sbf.data() + size_t(t) * d.temb_dim;
                    double a = 0;
                    for (int k = 0; k < d.temb_dim; ++k) a += double(bf16_to_f32_word(wr[k])) * double(x[k]);
                    lin[size_t(t) * d.adaln_n + n] = float(a) + b[n];
                }
            }
            if (block_delta) {
                // block_delta is [layer][T][p*3+m][j] (RealAdaLN::tab order),
                // while `lin` is the projection's flat [m][p][j] input to
                // real_adaln_tables.
                const float *bd = block_delta + size_t(l) * size_t(T) * size_t(d.adaln_n);
                for (int t = 0; t < T; ++t)
                    for (int p = 0; p < 6; ++p)
                        for (int m = 0; m < 3; ++m) {
                            const size_t lin_off = size_t(t) * size_t(d.adaln_n) +
                                    size_t(m) * size_t(6 * d.d) + size_t(p * d.d);
                            const size_t tab_off = size_t(t) * size_t(d.adaln_n) +
                                    size_t(p * 3 + m) * size_t(d.d);
                            for (int j = 0; j < d.d; ++j)
                                lin[lin_off + size_t(j)] += bd[tab_off + size_t(j)];
                        }
            }
            // `real_adaln_tables` adds the bias itself; pass zeros here
            std::vector<float> zbias(size_t(d.adaln_n), 0.0f);
            real_adaln_tables(d, T, kAdalnMaxSlots, lin.data(), zbias.data(), w.normw.data() + size_t(l) * 2 * D,
                    w.normw.data() + (size_t(l) * 2 + 1) * D, out.tab.data() + size_t(l) * 6 * kAdalnMaxSlots * D);
        }
    };
    std::vector<std::thread> th;
    for (int i = 0; i < nt; ++i) th.emplace_back(worker);
    for (auto &x : th) x.join();
}

// ---------------------------------------------------------------------------
// precomputed AdaLN tables (PERF_adaln_and_fetch.md, item 1)
// ---------------------------------------------------------------------------
void RealWeights::drop_page_cache() const {
    for (auto &sh : shards) sh->drop_page_cache();
}

void RealWeights::release_shards() {
    size_t bytes = 0;
    for (auto &sh : shards) {
        bytes += sh->map_bytes;
        sh->drop_page_cache();
        sh->close();
    }
    logf("%s: checkpoint released: %zu shards, %.2f GiB unmapped", TAG, shards.size(),
            bytes / 1073741824.0);
}

bool RealWeights::read_tensor(const std::string &name, void *dst) const {
    for (auto &sh : shards) {
        const StTensor *t = sh->find(name);
        if (t) return sh->read_into(*t, dst);
    }
    return false;
}

void RealWeights::prefetch_tensor(const std::string &name) const {
    for (auto &sh : shards) {
        const StTensor *t = sh->find(name);
        if (t) { sh->prefetch(*t); return; }
    }
}


void real_adaln_timesteps(const RealCase &rc, int k0, int n, std::vector<float> &ts) {
    ts.clear();
    for (int k = k0; k < k0 + n && size_t(k) < rc.ts_v.size(); ++k) {
        const float tv = rc.ts_v[size_t(k)];
        const float ta = rc.ts_a[size_t(k)];
        ts.push_back(tv);
        ts.push_back(ta);
        if (rc.n_cond > 0) ts.push_back(std::max(tv, rc.cond_video_aug));
        if (rc.n_audio_cond > 0) ts.push_back(std::max(ta, rc.cond_audio_aug));
    }
    std::sort(ts.begin(), ts.end());
    ts.erase(std::unique(ts.begin(), ts.end()), ts.end());
}

void real_adaln_sbf(const RealDims &d, int nt, const std::vector<float> &ts, const RealWeights &w,
        std::vector<uint16_t> &sbf) {
    std::vector<float> temb(size_t(nt) * d.temb_dim);
    real_time_embedding(d, ts.data(), nt, w, temb.data());
    std::vector<float> f;
    real_sbf_rows(nt, d.temb_dim, temb.data(), f, &sbf);
}

// ---------------------------------------------------------------------------
// cinfba-12 linear-record cache (TODO_12 item 2)
// ---------------------------------------------------------------------------
// Same element codec as the A2A QKV path: one record is 8 consecutive bf16
// values (12 B), q = (E >> 1) - H must be 0..7, and a code word of 0xffffffff
// also escapes to a 16 B sidecar.  Unlike the weight stream there is no 16x16
// tile: the AdaLN tables are not a GEMM operand, so records stay linear.
static inline bool adaln_encode8(const uint16_t *v, int H, uint32_t rec[3], uint32_t side[4]) {
    uint32_t q[8], s[8];
    bool bad = false;
    for (int i = 0; i < 8; ++i) {
        const uint32_t w = v[i];
        s[i] = (w >> 15) & 1u;
        const int E = int((w >> 7) & 0xFFu);
        const int qq = (E >> 1) - H;
        if (qq < 0 || qq > 7) {
            bad = true;
            q[i] = 0;
        } else {
            q[i] = uint32_t(qq);
        }
    }
    const uint32_t lox = (v[0] & 0xFFu) | ((v[2] & 0xFFu) << 8) | ((v[1] & 0xFFu) << 16) |
                         ((v[3] & 0xFFu) << 24);
    const uint32_t loy = (v[4] & 0xFFu) | ((v[6] & 0xFFu) << 8) | ((v[5] & 0xFFu) << 16) |
                         ((v[7] & 0xFFu) << 24);
    static const int hi0_idx[4] = {3, 0, 2, 1};
    static const int hi1_idx[4] = {7, 4, 6, 5};
    static const int hi1w_idx[4] = {5, 7, 4, 6};
    uint32_t code = 0;
    for (int j = 0; j < 4; ++j) {
        const uint32_t b = (s[hi0_idx[j]] << 7) | q[hi0_idx[j]] |
                           ((q[hi1_idx[j]] & 7u) << 4) | (s[hi1w_idx[j]] << 3);
        code |= b << (8 * j);
    }
    if (bad || code == 0xFFFFFFFFu) {
        side[0] = uint32_t(v[0]) | (uint32_t(v[1]) << 16);
        side[1] = uint32_t(v[2]) | (uint32_t(v[3]) << 16);
        side[2] = uint32_t(v[4]) | (uint32_t(v[5]) << 16);
        side[3] = uint32_t(v[6]) | (uint32_t(v[7]) << 16);
        rec[0] = 0;
        rec[1] = 0;
        rec[2] = 0xFFFFFFFFu;
        return true;
    }
    rec[0] = lox;
    rec[1] = loy;
    rec[2] = code;
    return false;
}

static inline void adaln_decode8(const uint32_t rec[3], const uint32_t *side, int H,
        uint32_t out[4]) {
    const uint32_t lox = rec[0], loy = rec[1], code = rec[2];
    if (code == 0xFFFFFFFFu) {
        const uint32_t *s = side + size_t(lox) * 4;
        out[0] = s[0];
        out[1] = s[1];
        out[2] = s[2];
        out[3] = s[3];
        return;
    }
    const uint32_t hrep = uint32_t(H) * 0x01010101u;
    const uint32_t rot = (code >> 4) | (code << 28);
    const uint32_t hi0 = (code & 0x87878787u) + hrep;
    const uint32_t hi1 = (rot & 0x87878787u) + hrep;
    const uint32_t m = 0xFF00FF00u, nm = ~m;
    out[0] = (hi0 & m) | (lox & nm);
    uint32_t t = (lox & m) | (hi0 & nm);
    out[1] = (t >> 8) | (t << 24);
    out[2] = (hi1 & m) | (loy & nm);
    t = (loy & m) | (hi1 & nm);
    out[3] = (t >> 8) | (t << 24);
}

// Choose H (0..127) for one row, exactly minimising record escapes.  A record
// with exponent range [emin, emax] fits every H in
// [ceil((emax-15)/2), floor(emin/2)]; the only other escape is the all-ones
// code word, which happens at q=7 / sign=1 for all 8 values.
static int adaln_choose_H(const uint16_t *row, int R, int *out_esc) {
    int diff[129] = {0};
    int sentinel[128] = {0};
    for (int r = 0; r < R; ++r) {
        const uint16_t *v = row + size_t(r) * 8;
        int emin = 255, emax = 0;
        bool all_sign = true, same_half = true;
        int half0 = 0;
        for (int j = 0; j < 8; ++j) {
            const int E = int((v[j] >> 7) & 0xFFu);
            emin = std::min(emin, E);
            emax = std::max(emax, E);
            if (!((v[j] >> 15) & 1u)) all_sign = false;
            const int half = E >> 1;
            if (j == 0) half0 = half;
            else if (half != half0) same_half = false;
        }
        const int lo = emax <= 15 ? 0 : (emax - 15 + 1) / 2;
        int hi = emin / 2;
        if (hi > 127) hi = 127;
        if (lo <= hi) {
            diff[lo]++;
            diff[hi + 1]--;
        }
        if (all_sign && same_half) {
            const int H = half0 - 7;
            if (H >= 0 && H < 128) sentinel[H]++;
        }
    }
    int cur = 0, bestH = 0, bestFit = -1;
    for (int H = 0; H < 128; ++H) {
        cur += diff[H];
        const int fit = cur - sentinel[H];
        if (fit > bestFit) {
            bestFit = fit;
            bestH = H;
        }
    }
    *out_esc = R - bestFit;
    return bestH;
}

bool adaln_gpu_decode_enabled() {
    const char *e = getenv("RT_ADALN_GPU_DECODE");
    return !e || !*e || atoi(e) != 0;
}

void real_adaln_select_h(const RealAdaLN &pre, int nthreads, std::vector<uint8_t> &hrow,
        std::vector<uint32_t> &row_esc, uint64_t &nesc) {
    const int D = pre.d, R = D / 8;
    const size_t nrows = size_t(pre.layers) * size_t(pre.slots) * 18;
    if (pre.tab.size() != nrows * size_t(D)) die("AdaLN select_h: bf16 table has the wrong size");
    hrow.resize(nrows);
    row_esc.resize(nrows);
    const int nt = std::max(1, nthreads);
    std::atomic<int> next{0};
    auto pick = [&]() {
        for (;;) {
            const int row = next.fetch_add(1);
            if (row >= int(nrows)) break;
            int esc = 0;
            hrow[row] = uint8_t(adaln_choose_H(pre.tab.data() + size_t(row) * D, R, &esc));
            row_esc[row] = uint32_t(esc);
        }
    };
    std::vector<std::thread> th;
    for (int i = 0; i < nt; ++i) th.emplace_back(pick);
    for (auto &x : th) x.join();
    nesc = 0;
    for (size_t row = 0; row < nrows; ++row) nesc += row_esc[row];
}

void real_adaln_compress(RealAdaLN &pre, int nthreads) {
    const double t0 = now_sec();
    const int D = pre.d, R = D / 8;
    const size_t nrows = size_t(pre.layers) * size_t(pre.slots) * 18;
    std::vector<uint8_t> hrow;
    std::vector<uint32_t> row_esc;
    uint64_t nesc = 0;
    real_adaln_select_h(pre, nthreads, hrow, row_esc, nesc);
    const double t_pick = now_sec();
    const int nt = std::max(1, nthreads);
    std::vector<std::thread> th;

    std::vector<uint64_t> off(nrows + 1);
    uint64_t cur = 0;
    for (size_t row = 0; row < nrows; ++row) {
        off[row] = cur;
        cur += row_esc[row];
    }
    off[nrows] = cur;
    std::vector<uint32_t> rec(nrows * size_t(R) * 3);
    std::vector<uint32_t> side(nesc * 4);
    std::atomic<int> next2{0};
    std::atomic<uint64_t> actual{0};
    auto encode = [&]() {
        for (;;) {
            const int row = next2.fetch_add(1);
            if (row >= int(nrows)) break;
            const uint16_t *src = pre.tab.data() + size_t(row) * D;
            uint32_t *rp = rec.data() + size_t(row) * R * 3;
            uint32_t *sp = side.empty() ? nullptr : side.data() + off[row] * 4;
            uint32_t local = 0;
            for (int r = 0; r < R; ++r) {
                uint32_t rr[3], ss[4];
                if (adaln_encode8(src + size_t(r) * 8, int(hrow[row]), rr, ss)) {
                    if (!sp) die("AdaLN compress: sidecar underflow");
                    std::memcpy(sp + size_t(local) * 4, ss, sizeof ss);
                    rr[0] = uint32_t(off[row] + local);
                    ++local;
                }
                std::memcpy(rp + size_t(r) * 3, rr, sizeof rr);
            }
            if (local != row_esc[row]) die("AdaLN compress: escape count mismatch at row %d", row);
            actual += local;
        }
    };
    th.clear();
    for (int i = 0; i < nt; ++i) th.emplace_back(encode);
    for (auto &x : th) x.join();
    if (actual.load() != nesc) die("AdaLN compress: escape total mismatch");
    const double t_enc = now_sec();
    pre.rec.swap(rec);
    pre.side.swap(side);
    pre.hrow.swap(hrow);
    pre.cinfba = true;
    pre.tab.clear();
    pre.tab.shrink_to_fit();
    int hmin = 255, hmax = 0;
    for (uint8_t H : pre.hrow) {
        hmin = std::min(hmin, int(H));
        hmax = std::max(hmax, int(H));
    }
    logf("real: AdaLN cinfba-12: %zu records, %llu escapes (%.4f%%), %zu H rows (H %d..%d), "
         "%.2f -> %.2f GiB (%zu B); bf16 capacity %zu; H-select %.2f s, encode %.2f s, total %.2f s",
            nrows * size_t(R), (unsigned long long)nesc, 100.0 * double(nesc) / double(nrows * R),
            nrows, hmin, hmax, double(nrows * D * 2) / 1073741824.0, pre.bytes() / 1073741824.0,
            pre.bytes(), pre.tab.capacity(), t_pick - t0, t_enc - t_pick, t_enc - t0);
}

// TODO_13: gather only the timesteps of this step into a compact cinfba package
// for the GPU decode-to-table kernel.  The cache is [layer][slot][p*3+m][R][3];
// the package is [layer][p][t*3+m][R][3].  The sidecar array is left global, so
// the records' escape indices stay valid.
void real_adaln_pack_gpu(const RealAdaLN &pre, int layers, int T, const float *unique_ts,
        std::vector<uint32_t> &rec, std::vector<uint8_t> &h, int nthreads) {
    if (!pre.cinfba) die("AdaLN pack_gpu: cache is not cinfba");
    if (T <= 0 || T > kAdalnMaxT) die("AdaLN pack_gpu: T=%d outside 1..%d", T, kAdalnMaxT);
    const int D = pre.d, R = D / 8, TR = T * 3;
    if (layers > pre.layers) die("AdaLN pack_gpu: %d layers > cache %d", layers, pre.layers);
    std::vector<int> slot(static_cast<size_t>(T));
    for (int t = 0; t < T; ++t) {
        const int s = pre.find(unique_ts[t]);
        if (s < 0) die("AdaLN pack_gpu: timestep %g not in cache", unique_ts[t]);
        slot[size_t(t)] = s;
    }
    const size_t nrows = size_t(layers) * 6 * TR;
    rec.resize(nrows * size_t(R) * 3);
    h.resize(nrows);
    const int nt = std::max(1, nthreads);
    std::atomic<int> next{0};
    auto worker = [&]() {
        for (;;) {
            const int dr = next.fetch_add(1);
            if (dr >= int(nrows)) break;
            const int l = dr / (6 * TR);
            const int rem = dr % (6 * TR);
            const int p = rem / TR;
            const int lr = rem % TR;
            const int t = lr / 3, m = lr % 3;
            const size_t srcrow =
                    (size_t(l) * size_t(pre.slots) + size_t(slot[size_t(t)])) * 18 +
                    size_t(p * 3 + m);
            std::memcpy(rec.data() + size_t(dr) * R * 3,
                    pre.rec.data() + srcrow * size_t(R) * 3, size_t(R) * 3 * 4);
            h[size_t(dr)] = pre.hrow[srcrow];
        }
    };
    std::vector<std::thread> th;
    for (int i = 0; i < nt; ++i) th.emplace_back(worker);
    for (auto &x : th) x.join();
}

void real_adaln_fold(const RealDims &d, int layer, int slots, const float *C, const float *bias,
        RealAdaLN &out, int nthreads) {
    // Same arithmetic as real_adaln_tables(): + bias and one bf16 rounding.  The
    // norm weight fold for p = 1 (a_msa) and p = 4 (a_mlp) is deliberately NOT
    // applied here: storing the pre-fold bf16 lets real_adaln_assemble() do the
    // fold in f32 and reproduce the old f32 cache bit for bit.
    const int D = d.d, n18 = 18 * D;
    uint16_t *base = out.tab.data() + size_t(layer) * size_t(slots) * n18;
    std::atomic<int> next{0};
    const int nt = std::max(1, std::min(nthreads, slots));
    auto worker = [&]() {
        for (;;) {
            const int s = next.fetch_add(1);
            if (s >= slots) break;
            // C is [adaln_n][slots] (the GEMM's M is the 18*d output rows, its N the
            // timesteps), so the n-th projection value of this slot is C[n*slots + s]
            const float *src = C + size_t(s);
            uint16_t *dst = base + size_t(s) * n18;
            for (int p = 0; p < 6; ++p)
                for (int m = 0; m < 3; ++m) {
                    const int off = m * 6 * D + p * D;
                    uint16_t *dp = dst + size_t(p * 3 + m) * D;
                    for (int j = 0; j < D; ++j)
                        dp[j] = f32_to_bf16_rn(src[size_t(off + j) * size_t(slots)] + bias[off + j]);
                }
        }
    };
    std::vector<std::thread> th;
    for (int i = 0; i < nt; ++i) th.emplace_back(worker);
    for (auto &x : th) x.join();
}

void real_adaln_assemble(const RealAdaLN &pre, int layers, int T, const float *unique_ts,
        const float *normw, float *tab, const float *block_delta) {
    const int D = pre.d, n18 = 18 * D, stride = 6 * kAdalnMaxSlots * D, R = D / 8;
    for (int l = 0; l < layers; ++l) {
        float *tabl = tab + size_t(l) * stride;
        std::fill(tabl, tabl + stride, 0.0f);
        const float *n1w = normw + (size_t(l) * 2) * D;
        const float *n2w = n1w + D;
        for (int t = 0; t < T; ++t) {
            const int s = pre.find(unique_ts[t]);
            const float *bd = block_delta ? block_delta + (size_t(l) * T + t) * n18 : nullptr;
            if (s < 0 && !bd) continue;
            if (pre.cinfba) {
                for (int p = 0; p < 6; ++p)
                    for (int m = 0; m < 3; ++m) {
                        const int row = p * 3 + m;
                        const float *dq = bd ? bd + size_t(row) * D : nullptr;
                        float *dp = tabl + size_t(p * kAdalnMaxSlots + t * 3 + m) * D;
                        const float *nw = p == 1 ? n1w : p == 4 ? n2w : nullptr;
                        if (s >= 0) {
                            const size_t rowidx =
                                    (size_t(l) * size_t(pre.slots) + size_t(s)) * 18 + size_t(row);
                            const uint8_t H = pre.hrow[rowidx];
                            const uint32_t *rp = pre.rec.data() + rowidx * size_t(R) * 3;
                            for (int r = 0; r < R; ++r) {
                                uint32_t o[4];
                                adaln_decode8(rp + size_t(r) * 3, pre.side.data(), H, o);
                                uint16_t vv[8];
                                std::memcpy(vv, o, sizeof vv);
                                for (int j = 0; j < 8; ++j) {
                                    float v = bf16_to_f32_word(vv[j]);
                                    if (dq) v += dq[size_t(r) * 8 + j];
                                    if (nw) v = nw[size_t(r) * 8 + j] * (1.0f + v);
                                    dp[size_t(r) * 8 + j] = v;
                                }
                            }
                        } else {
                            for (int j = 0; j < D; ++j) {
                                float v = dq ? dq[j] : 0.0f;
                                dp[j] = nw ? nw[j] * (1.0f + v) : v;
                            }
                        }
                    }
                continue;
            }
            const uint16_t *src = s >= 0 ? pre.tab.data() +
                    (size_t(l) * size_t(pre.slots) + size_t(s)) * n18 : nullptr;
            for (int p = 0; p < 6; ++p)
                for (int m = 0; m < 3; ++m) {
                    const int row = p * 3 + m;
                    const uint16_t *sp = src ? src + size_t(row) * D : nullptr;
                    const float *dq = bd ? bd + size_t(row) * D : nullptr;
                    float *dp = tabl + size_t(p * kAdalnMaxSlots + t * 3 + m) * D;
                    const float *nw = (p == 1 || p == 4) ? (p == 1 ? n1w : n2w) : nullptr;
                    for (int j = 0; j < D; ++j) {
                        float v = sp ? bf16_to_f32_word(sp[j]) : 0.0f;
                        if (dq) v += dq[j];
                        dp[j] = nw ? nw[j] * (1.0f + v) : v;
                    }
                }
        }
    }
}

void real_schedule_step(const RealCase &c, int k, const float *v, const float *a, std::vector<float> &x_out_v,
        std::vector<float> &x_out_a) {
    const float sigma = c.sig_v[size_t(k)], sigma_next = c.sig_v[size_t(k) + 1];
    const float asigma = c.sig_a[size_t(k)], asigma_next = c.sig_a[size_t(k) + 1];
    const float t = c.ts_v[size_t(k)];
    const float t_a = c.ts_a[size_t(k)];
    const float sft = 1.0f - t;         // sigma recovered from the timestep
    const float ratio = sigma_next / sigma;
    const float aratio = asigma_next / asigma;
    const float asft = 1.0f - t_a;

    x_out_v.resize(size_t(c.n_video) * c.dims.patch);
    // anchors are pinned: video rows [0, n_cond) ride through unchanged
    std::memcpy(x_out_v.data(), c.x_video.data(), size_t(c.n_cond) * c.dims.patch * 4);
    for (int r = c.n_cond; r < c.n_video; ++r) {
        const float *xr = c.x_video.data() + size_t(r) * c.dims.patch;
        const float *vr = v + size_t(r) * c.dims.patch;
        float *o = x_out_v.data() + size_t(r) * c.dims.patch;
        for (int j = 0; j < c.dims.patch; ++j) {
            const float denoised = xr[j] + sft * vr[j];
            o[j] = ratio * xr[j] + (1.0f - ratio) * denoised;
        }
    }
    x_out_a.resize(size_t(c.n_audio) * c.dims.audio_ch);
    // Reference soundtracks are pinned exactly like the visual anchors.
    std::memcpy(x_out_a.data(), c.a_audio.data(),
                size_t(c.n_audio_cond) * c.dims.audio_ch * 4);
    for (int r = c.n_audio_cond; r < c.n_audio; ++r) {
        for (int j = 0; j < c.dims.audio_ch; ++j) {
            const size_t i = size_t(r) * c.dims.audio_ch + j;
            const float xr = c.a_audio[i];
            const float denoised = xr + asft * a[i];
            x_out_a[i] = aratio * xr + (1.0f - aratio) * denoised;
        }
    }
}

// ---------------------------------------------------------------------------
// host reservoir
// ---------------------------------------------------------------------------
void real_reservoir(Ze &z, const Shapes &s, Reservoir &r, const RealWeights &w, int nthreads) {
    r.resident = s.w_layer ? int(s.w_total / s.w_layer) : 0;
    r.layer_bytes = s.w_layer;
    const size_t total = s.w_layer * size_t(r.resident);
    // pageable + THP: 27-48 GiB of weights do not fit the 8 GiB memlock budget
    void *q = nullptr;
    if (posix_memalign(&q, 2u << 20, total)) die("real_reservoir: posix_memalign");
    madvise(q, total, MADV_HUGEPAGE);
    r.host.adopt_pageable(q, total);
    r.pinned = false;
    logf("%s: reservoir %d layers, %.2f GiB pageable+THP", TAG, r.resident, total / 1073741824.0);

    std::atomic<int> next{0};
    std::atomic<uint64_t> snapped{0}, huge{0};
    double t0 = now_sec();
    std::vector<std::thread> th;
    for (int t = 0; t < nthreads; ++t)
        th.emplace_back([&]() {
            EncodeStats st;
            for (;;) {
                int l = next.fetch_add(1);
                if (l >= r.resident) break;
                real_encode_block(r.host.as<uint8_t>() + size_t(l) * r.layer_bytes, s, r.layout, l, w, 1, st);
            }
            snapped += st.snapped;
            huge += st.huge;
        });
    for (auto &x : th) x.join();
    // host self-check: decode a sample of records back and compare with the
    // checkpoint (the same check gen_schemeB_real.py does).  A layout slip in the
    // tile-major scatter shows up here, not as a wrong number 49 steps later.
    {
        const uint8_t *base = r.host.as<uint8_t>();
        const int K = s.d, N = s.qkv_n;
        const char *nm[3] = {"attn.to_q.weight", "attn.to_k.weight", "attn.to_v.weight"};
        uint64_t bad = 0, checked = 0;
        for (int ti = 0; ti < 3; ++ti) {
            const StTensor *t = w.get("transformer_blocks.0." + std::string(nm[ti]));
            if (!t) continue;
            const uint16_t *W = (const uint16_t *)t->data;
            for (int tile = 0; tile < (s.di / 16); tile += 97) {
                for (int p = 0; p < K / 2; p += 331) {
                    const int n0 = ti * s.di + tile * 16, k0 = 2 * p;
                    uint32_t lox, loy, code;
                    std::memcpy(&lox, base + cinfbaB::recordFieldOffset(n0, k0, K, 0), 4);
                    std::memcpy(&loy, base + cinfbaB::recordFieldOffset(n0, k0, K, 1), 4);
                    std::memcpy(&code, base + cinfbaB::recordFieldOffset(n0, k0, K, 2), 4);
                    uint8_t rec[12];
                    std::memcpy(rec, &lox, 4);
                    std::memcpy(rec + 4, &loy, 4);
                    std::memcpy(rec + 8, &code, 4);
                    int Hv[4] = {w.hrep[0], w.hrep[0], w.hrep[0], w.hrep[0]};
                    uint32_t out[4];
                    cinfbaB::decodeRecord(rec, Hv, out);
                    const uint16_t *vv = (const uint16_t *)out;
                    for (int rr = 0; rr < 4; ++rr)
                        for (int j = 0; j < 2; ++j) {
                            const uint16_t wv = W[size_t(n0 - ti * s.di + rr) * K + k0 + j];
                            const int E = int((wv >> 7) & 0xFF);
                            const int q = (E >> 1) - w.hrep[0];
                            ++checked;
                            if (q >= 0 && q <= 7 && vv[2 * rr + j] != wv) {
                                if (bad < 6)
                                    logf("  sb-diff ti=%d tile=%d p=%d rr=%d j=%d got %04x want %04x (q=%d)",
                                            ti, tile, p, rr, j, vv[2 * rr + j], wv, q);
                                ++bad;
                            }
                        }
                }
            }
        }
        // pure round trip first: encodes a synthetic matrix and decodes it back
        {
            const int Kt = 64, Nt = 32;
            std::vector<uint16_t> Wt(size_t(Nt) * Kt);
            Rng rng(77);
            for (size_t i = 0; i < Wt.size(); ++i) {
                const int q = int(rng.next() % 8);
                const int E = 2 * (w.hrep[0] + q) + int(rng.next() & 1);
                Wt[i] = uint16_t(((rng.next() & 1) << 15) | (uint32_t(E) << 7) |
                                 uint32_t(rng.next() & 0x7F));
            }
            std::vector<uint8_t> st(size_t(Kt) * Nt * 3 / 2);
            EncodeStats s2;
            encode_rows(st.data(), Wt.data(), 0, Nt, Nt, Kt, w.hrep[0], 1, s2);
            uint64_t badt = 0;
            for (int n0 = 0; n0 < Nt; n0 += 4)
                for (int k0 = 0; k0 < Kt; k0 += 2) {
                    uint32_t lox, loy, code;
                    std::memcpy(&lox, st.data() + cinfbaB::recordFieldOffset(n0, k0, Kt, 0), 4);
                    std::memcpy(&loy, st.data() + cinfbaB::recordFieldOffset(n0, k0, Kt, 1), 4);
                    std::memcpy(&code, st.data() + cinfbaB::recordFieldOffset(n0, k0, Kt, 2), 4);
                    uint8_t rec[12];
                    std::memcpy(rec, &lox, 4);
                    std::memcpy(rec + 4, &loy, 4);
                    std::memcpy(rec + 8, &code, 4);
                    int Hv[4] = {w.hrep[0], w.hrep[0], w.hrep[0], w.hrep[0]};
                    uint32_t out[4];
                    cinfbaB::decodeRecord(rec, Hv, out);
                    // decodeRecord returns the 8 words in (row, k) order
                    const uint16_t *vv = (const uint16_t *)out;
                    for (int r = 0; r < 4; ++r)
                        for (int j = 0; j < 2; ++j) {
                            const uint16_t wv = Wt[size_t(n0 + r) * Kt + k0 + j];
                            if (vv[2 * r + j] != wv) {
                                if (badt < 6)
                                    logf("  rt-diff n0=%d k0=%d r=%d j=%d got %04x want %04x", n0, k0,
                                            r, j, vv[2 * r + j], wv);
                                ++badt;
                            }
                        }
                }
            logf("%s: round-trip self-test: %llu of %d values differ", TAG,
                    (unsigned long long)badt, Nt * Kt);
        }
        logf("%s: scheme-B self-check: %llu/%llu decoded values differ", TAG,
                (unsigned long long)bad, (unsigned long long)checked);
        if (bad) die("scheme-B encoding is broken");
    }
    const double dt = now_sec() - t0;
    logf("%s: encoded %d layers in %.1f s (%.2f GB/s); snapped-exponent values %llu, "
         "clamped-down (|w| >= 2) %llu", TAG, r.resident, dt, total / dt / 1e9,
         (unsigned long long)snapped.load(), (unsigned long long)huge.load());
}
