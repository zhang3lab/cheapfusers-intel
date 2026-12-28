// qwen3vl_common.cpp -- Qwen3-VL checkpoint geometry / host helpers.
#include "qwen3vl_common.h"

#include "qwen3vl_pkg.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <sys/stat.h>

#include "cinfba/cinfba_schemeB.hpp"
#include "rt.h"

namespace qwen3vl {

uint16_t bf16_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) return uint16_t(u >> 16);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

float bf16_round_f32(float f) {
    return bits_f32(uint32_t(bf16_rne(f)) << 16);
}

bool Ckpt::open(const std::string &repo, std::string &err) {
    dir = repo;
    return index.load(repo + "/model.safetensors.index.json", err);
}

const StTensor *Ckpt::find(const std::string &name) {
    const std::string shard = index.shard_for(name);
    if (shard.empty()) return nullptr;
    auto it = shards.find(shard);
    if (it == shards.end()) {
        auto st = std::make_unique<SafeTensors>();
        std::string e;
        if (!st->open(dir + "/" + shard, e)) {
            std::fprintf(stderr, "qwen3vl: cannot open shard %s: %s\n", shard.c_str(), e.c_str());
            return nullptr;
        }
        it = shards.emplace(shard, std::move(st)).first;
    }
    return it->second->find(name);
}

bool get_bf16(Ckpt &ck, const std::string &name, std::vector<uint16_t> &out, std::string &err) {
    const StTensor *t = ck.find(name);
    if (!t) {
        err = "missing checkpoint tensor: " + name;
        return false;
    }
    if (t->dtype != "BF16") {
        err = "tensor " + name + " is " + t->dtype + ", expected BF16";
        return false;
    }
    out.resize(t->nbytes / 2);
    if (t->nbytes) std::memcpy(out.data(), t->data, t->nbytes);
    return true;
}

bool get_bf16_into(Ckpt &ck, const std::string &name, uint16_t *dst, size_t dst_elems,
                   size_t off, std::string &err) {
    const StTensor *t = ck.find(name);
    if (!t) {
        err = "missing checkpoint tensor: " + name;
        return false;
    }
    if (t->dtype != "BF16") {
        err = "tensor " + name + " is " + t->dtype + ", expected BF16";
        return false;
    }
    const size_t n = t->nbytes / 2;
    if (off + n > dst_elems) {
        err = "destination too small for " + name;
        return false;
    }
    if (t->nbytes) std::memcpy(dst + off, t->data, t->nbytes);
    return true;
}

// ---- vision geometry -----------------------------------------------------
namespace {

// merge-block order within one temporal patch plane: the processor emits
// (block_row, block_col, in_row, in_col) for the 2x2 spatial merge.
inline void merge_row_col(int within, int h, int w, int &row, int &col) {
    const int bw = w / kVisionMerge;
    const int in_col = within % kVisionMerge;
    const int in_row = (within / kVisionMerge) % kVisionMerge;
    const int block_col = (within / (kVisionMerge * kVisionMerge)) % bw;
    const int block_row = within / (kVisionMerge * kVisionMerge * bw);
    (void)h;
    row = block_row * kVisionMerge + in_row;
    col = block_col * kVisionMerge + in_col;
}

inline void bilinear_taps(float src, int side, int &t0, int &t1, float &w0, float &w1) {
    const float fl = std::floor(src);
    const float frac = src - fl;
    t0 = int(fl);
    t1 = int(fl) + 1;
    t0 = std::max(0, std::min(side - 1, t0));
    t1 = std::max(0, std::min(side - 1, t1));
    w0 = 1.0f - frac;
    w1 = frac;
}

} // namespace

std::vector<VisionTask> vision_tasks(const std::vector<std::array<int, 3>> &grids,
                                     size_t &total_tokens) {
    std::vector<VisionTask> out;
    size_t pixel_row = 0, token_row = 0;
    for (size_t r = 0; r < grids.size(); ++r) {
        const int t = grids[r][0], h = grids[r][1], w = grids[r][2];
        const size_t patches = size_t(h) * size_t(w);
        for (int ti = 0; ti < t; ++ti) {
            VisionTask task;
            task.ref = int(r);
            task.t = ti;
            task.h = h;
            task.w = w;
            task.pixel_row = pixel_row + size_t(ti) * patches;
            task.token_row = token_row + size_t(ti) * (patches / 4);
            out.push_back(task);
        }
        pixel_row += size_t(t) * patches;
        token_row += size_t(t) * (patches / 4);
    }
    total_tokens = token_row;
    return out;
}

std::vector<uint16_t> vision_pos_embed(const uint16_t *table, int h, int w) {
    const int N = h * w;
    const int d = kVisionHidden;
    const int side = kVisionPosSide;
    std::vector<uint16_t> out(size_t(N) * d);
    for (int within = 0; within < N; ++within) {
        int row, col;
        merge_row_col(within, h, w, row, col);
        const float src_h = float(row) * float(side - 1) / float(std::max(h - 1, 1));
        const float src_w = float(col) * float(side - 1) / float(std::max(w - 1, 1));
        int h0, h1, w0, w1;
        float wh0, wh1, ww0, ww1;
        bilinear_taps(src_h, side, h0, h1, wh0, wh1);
        bilinear_taps(src_w, side, w0, w1, ww0, ww1);
        const size_t i00 = (size_t(h0) * side + w0) * d;
        const size_t i01 = (size_t(h0) * side + w1) * d;
        const size_t i10 = (size_t(h1) * side + w0) * d;
        const size_t i11 = (size_t(h1) * side + w1) * d;
        uint16_t *dst = out.data() + size_t(within) * d;
        for (int j = 0; j < d; ++j) {
            // HF sums the separable outer product in tap order (00, 01, 10, 11).
            float acc = (wh0 * ww0) * bf16_to_f32(table[i00 + j]);
            acc += (wh0 * ww1) * bf16_to_f32(table[i01 + j]);
            acc += (wh1 * ww0) * bf16_to_f32(table[i10 + j]);
            acc += (wh1 * ww1) * bf16_to_f32(table[i11 + j]);
            dst[j] = bf16_rne(acc);
        }
    }
    return out;
}

void vision_rope(int h, int w, std::vector<float> &cos, std::vector<float> &sin) {
    const int N = h * w;
    float inv[18];
    for (int i = 0; i < 18; ++i) {
        inv[i] = 1.0f / std::pow(10000.0f, 2.0f * float(i) / 36.0f);
    }
    cos.resize(size_t(N) * 72);
    sin.resize(size_t(N) * 72);
    for (int within = 0; within < N; ++within) {
        int row, col;
        merge_row_col(within, h, w, row, col);
        float *c = cos.data() + size_t(within) * 72;
        float *s = sin.data() + size_t(within) * 72;
        for (int i = 0; i < 18; ++i) {
            const float fh = float(row) * inv[i];
            const float fw = float(col) * inv[i];
            const float ch = std::cos(fh), sh = std::sin(fh);
            const float cw = std::cos(fw), sw = std::sin(fw);
            c[i] = ch;       s[i] = sh;
            c[18 + i] = cw;  s[18 + i] = sw;
            c[36 + i] = ch;  s[36 + i] = sh;
            c[54 + i] = cw;  s[54 + i] = sw;
        }
    }
}

// ---- text mRoPE ----------------------------------------------------------
int text_pad_rows(int n_tokens, int P) {
    const int block = P * 64;
    return ((n_tokens + block - 1) / block) * block;
}

void text_rope(const int64_t *positions, int S, int pad_rows,
               std::vector<float> &cos, std::vector<float> &sin) {
    float inv[64];
    for (int i = 0; i < 64; ++i) {
        inv[i] = 1.0f / std::pow(5000000.0f, 2.0f * float(i) / 128.0f);
    }
    cos.resize(size_t(pad_rows) * 128);
    sin.resize(size_t(pad_rows) * 128);
    for (int r = 0; r < pad_rows; ++r) {
        float *c = cos.data() + size_t(r) * 128;
        float *s = sin.data() + size_t(r) * 128;
        if (r >= S) {
            for (int j = 0; j < 128; ++j) { c[j] = 1.0f; s[j] = 0.0f; }
            continue;
        }
        for (int j = 0; j < 64; ++j) {
            int axis = 0;
            if (j < 60) {
                if (j % 3 == 1) axis = 1;
                else if (j % 3 == 2) axis = 2;
            }
            const float pos = float(positions[size_t(axis) * S + r]);
            const float f = pos * inv[j];
            const float cc = bf16_round_f32(std::cos(f));
            const float ss = bf16_round_f32(std::sin(f));
            c[j] = cc;       c[64 + j] = cc;
            s[j] = ss;       s[64 + j] = ss;
        }
    }
}

// ---- token embedding gather ---------------------------------------------
bool build_text_embeds(const QwenPkg &pkg, const int32_t *token_ids, int n_tokens,
                       const int32_t *visual_pos, const uint16_t *vision_pooler,
                       int pad_rows, std::vector<uint16_t> &out, std::string &err) {
    const size_t row_bytes = size_t(kTextHidden) * 2;
    out.assign(size_t(pad_rows) * kTextHidden, 0);
    for (int r = 0; r < n_tokens; ++r) {
        uint16_t *dst = out.data() + size_t(r) * kTextHidden;
        const int32_t vp = visual_pos ? visual_pos[r] : -1;
        if (vp >= 0) {
            if (!vision_pooler) {
                err = "visual position without pooler features";
                return false;
            }
            std::memcpy(dst, vision_pooler + size_t(vp) * kTextHidden, row_bytes);
        } else {
            if (token_ids[r] < 0 || token_ids[r] >= kTextVocab) {
                err = "token id out of range";
                return false;
            }
            if (!pkg.embedding_row(token_ids[r], dst, err)) return false;
        }
    }
    return true;
}


// ---- cinfba scheme-B weight encoding ------------------------------------

bool qwen_cinfba_scan(const uint16_t *w, size_t n, int &mn, int &mx) {
    int lo = 1 << 30, hi = -1;
    for (size_t i = 0; i < n; ++i) {
        const int E = int((w[i] >> 7) & 0xFF);
        if (E == 0) continue;
        const int p = E >> 1;
        if (p < lo) lo = p;
        if (p > hi) hi = p;
    }
    if (hi < 0) { mn = mx = 0; return false; }
    mn = lo;
    mx = hi;
    return true;
}

int qwen_cinfba_choose_h(int mn, int mx) {
    if (mx < 0) return 0;
    return std::max(mn, mx - 7);
}

bool qwen_cinfba_encode(uint8_t *stream, const uint16_t *w, int n_off, int n_rows,
        int n_total, int K, int H, int nthreads, QwenCinfbaStats &st, std::string &err) {
    if (n_off < 0 || n_rows <= 0 || K <= 0 || n_off + n_rows > n_total ||
        (n_off & 15) || (n_rows & 15) || (K & 15)) {
        err = "cinfba encode: rows/offset/K must be multiples of 16 and fit the matrix";
        return false;
    }
    if (H < 0 || H > 63) {
        err = "cinfba encode: H outside 0..63";
        return false;
    }
    const int tiles = n_rows / cinfbaB::kRowsPerTile;
    const int nrec = tiles * 4 * (K / 2);
    int nt = nthreads > 0 ? nthreads : int(std::thread::hardware_concurrency());
    nt = std::max(1, std::min(nt, tiles));
    std::atomic<int> next{0};
    std::atomic<uint64_t> low{0}, high{0};
    std::atomic<bool> failed{false};
    auto worker = [&]() {
        uint64_t ls = 0, lh = 0;
        for (;;) {
            const int t = next.fetch_add(1);
            if (t >= tiles) break;
            const int n0 = n_off + t * cinfbaB::kRowsPerTile;
            for (int g = 0; g < 4; ++g) {
                const int nn = n0 + 4 * g;
                for (int p = 0; p < K / 2; ++p) {
                    uint16_t ww[4][2];
                    int8_t q[4][2];
                    bool esc = false;
                    for (int r = 0; r < 4; ++r) {
                        const uint16_t *row = w + size_t(nn - n_off + r) * K;
                        for (int j = 0; j < 2; ++j) {
                            const uint16_t v = row[2 * p + j];
                            ww[r][j] = v;
                            const int E = int((v >> 7) & 0xFF);
                            int qq = (E >> 1) - H;
                            if (qq < 0) { qq = 0; esc = true; ++ls; }
                            else if (qq > 7) { qq = 7; esc = true; ++lh; }
                            q[r][j] = int8_t(qq);
                        }
                    }
                    uint8_t rec[cinfbaB::kRecordBytes];
                    int Hv[4] = {H, H, H, H};
                    if (esc) {
                        uint16_t ws[4][2];
                        for (int r = 0; r < 4; ++r)
                            for (int j = 0; j < 2; ++j) {
                                const uint16_t v = ww[r][j];
                                const int E = int((v >> 7) & 0xFF);
                                const uint16_t E2 = uint16_t((2 * (H + q[r][j])) | (E & 1));
                                ws[r][j] = uint16_t((v & 0x807F) | (E2 << 7));
                            }
                        if (!cinfbaB::packRecord(ws, Hv, rec)) failed.store(true);
                    } else {
                        if (!cinfbaB::packRecord(ww, Hv, rec)) failed.store(true);
                    }
                    cinfbaB::storeRecordSoA(stream, nn, 2 * p, K, rec);
                }
            }
        }
        low.fetch_add(ls);
        high.fetch_add(lh);
    };
    std::vector<std::thread> th;
    th.reserve(size_t(nt));
    for (int i = 0; i < nt; ++i) th.emplace_back(worker);
    for (auto &x : th) x.join();
    if (failed.load()) {
        err = "cinfba encode: packRecord rejected a value";
        return false;
    }
    st.values += uint64_t(nrec) * 8;
    st.clamped_low += low.load();
    st.clamped_high += high.load();
    return true;
}

namespace {

struct EscapeRecordCtx {
    const uint16_t *w;
    int K;
    int H;
};

// Fill `rec` with the normal scheme-B record; return true when the record
// needs escape (any q outside [0,7], or a normal record whose code bytes would
// collide with the 0xFFFFFFFF sentinel).
static inline bool classify_escape_record(const EscapeRecordCtx &c, int local_t, int g, int p,
                                          uint8_t rec[cinfbaB::kRecordBytes]) {
    uint16_t ww[4][2];
    bool esc = false;
    for (int r = 0; r < 4; ++r) {
        const uint16_t *row = c.w + size_t(local_t * 16 + 4 * g + r) * c.K;
        for (int j = 0; j < 2; ++j) {
            const uint16_t v = row[2 * p + j];
            ww[r][j] = v;
            const int E = int((v >> 7) & 0xFF);
            const int q = (E >> 1) - c.H;
            if (q < 0 || q > 7) esc = true;
        }
    }
    if (esc) return true;
    int Hv[4] = {c.H, c.H, c.H, c.H};
    if (!cinfbaB::packRecord(ww, Hv, rec)) return true;
    uint32_t code;
    std::memcpy(&code, rec + 8, 4);
    return code == 0xFFFFFFFFu;
}

} // namespace

bool qwen_cinfba_encode_escape(uint8_t *stream, std::vector<uint8_t> &escval,
        uint32_t &esc_count, const uint16_t *w, int n_off, int n_rows, int n_total,
        int K, int H, int nthreads, QwenCinfbaStats &st, std::string &err) {
    if (n_off < 0 || n_rows <= 0 || K <= 0 || n_off + n_rows > n_total ||
        (n_off & 15) || (n_rows & 15) || (K & 15)) {
        err = "cinfba escape: rows/offset/K must be multiples of 16 and fit the matrix";
        return false;
    }
    if (H < 0 || H > 63) {
        err = "cinfba escape: H outside 0..63";
        return false;
    }
    if (escval.size() != size_t(esc_count) * 16) {
        err = "cinfba escape: escval/esc_count mismatch";
        return false;
    }
    const int tiles = n_rows / 16;
    int nt = nthreads > 0 ? nthreads : int(std::thread::hardware_concurrency());
    nt = std::max(1, std::min(nt, tiles));
    EscapeRecordCtx ctx{w, K, H};
    std::vector<uint32_t> tile_counts(size_t(tiles), 0);
    std::atomic<int> next{0};

    // Pass 1: count escapes per tile and write every normal record.
    auto pass1 = [&]() {
        for (;;) {
            const int t = next.fetch_add(1);
            if (t < 0 || t >= tiles) break;
            uint32_t cnt = 0;
            const int abs_n0 = n_off + t * 16;
            for (int g = 0; g < 4; ++g) {
                for (int p = 0; p < K / 2; ++p) {
                    uint8_t rec[cinfbaB::kRecordBytes];
                    if (classify_escape_record(ctx, t, g, p, rec)) ++cnt;
                    else cinfbaB::storeRecordSoA(stream, abs_n0 + 4 * g, 2 * p, K, rec);
                }
            }
            tile_counts[size_t(t)] = cnt;
        }
    };
    {
        std::vector<std::thread> th;
        th.reserve(size_t(nt));
        for (int i = 0; i < nt; ++i) th.emplace_back(pass1);
        for (auto &x : th) x.join();
    }

    std::vector<uint32_t> tile_base(size_t(tiles) + 1, 0);
    for (int t = 0; t < tiles; ++t)
        tile_base[size_t(t) + 1] = tile_base[size_t(t)] + tile_counts[size_t(t)];
    const uint32_t total = tile_base[size_t(tiles)];
    const uint32_t old = esc_count;
    if (total > 0xFFFFFFFFu - old) {
        err = "cinfba escape: sidecar index overflow";
        return false;
    }
    escval.resize((size_t(old) + total) * 16);

    // Pass 2: write the sentinel records and their 16 B sidecar values.
    next.store(0);
    std::atomic<bool> bad{false};
    auto pass2 = [&]() {
        for (;;) {
            const int t = next.fetch_add(1);
            if (t < 0 || t >= tiles) break;
            uint32_t local = 0;
            const int abs_n0 = n_off + t * 16;
            for (int g = 0; g < 4; ++g) {
                const uint16_t *rows[4];
                for (int r = 0; r < 4; ++r)
                    rows[r] = w + size_t(t * 16 + 4 * g + r) * K;
                for (int p = 0; p < K / 2; ++p) {
                    uint8_t rec[cinfbaB::kRecordBytes];
                    if (!classify_escape_record(ctx, t, g, p, rec)) continue;
                    const uint32_t gidx = old + tile_base[size_t(t)] + local;
                    std::memset(rec, 0, 12);
                    std::memcpy(rec, &gidx, 4);
                    rec[8] = rec[9] = rec[10] = rec[11] = 0xFF;
                    cinfbaB::storeRecordSoA(stream, abs_n0 + 4 * g, 2 * p, K, rec);
                    uint8_t *sv = escval.data() + size_t(gidx) * 16;
                    for (int r = 0; r < 4; ++r)
                        for (int j = 0; j < 2; ++j) {
                            const uint16_t v = rows[r][2 * p + j];
                            std::memcpy(sv + size_t(2 * r + j) * 2, &v, 2);
                        }
                    ++local;
                }
            }
            if (local != tile_counts[size_t(t)]) bad.store(true);
        }
    };
    {
        std::vector<std::thread> th;
        th.reserve(size_t(nt));
        for (int i = 0; i < nt; ++i) th.emplace_back(pass2);
        for (auto &x : th) x.join();
    }
    if (bad.load()) {
        err = "cinfba escape: tile escape-count mismatch";
        return false;
    }
    st.values += uint64_t(n_rows) * uint64_t(K);
    st.escaped_records += total;
    esc_count = old + total;
    return true;
}

uint64_t qwen_model_signature(Ckpt &ck) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](const void *p, size_t n) {
        const uint8_t *b = reinterpret_cast<const uint8_t *>(p);
        for (size_t i = 0; i < n; ++i) {
            h ^= b[i];
            h *= 1099511628211ull;
        }
    };
    auto mix_u64 = [&](uint64_t v) {
        uint8_t b[8];
        for (int i = 0; i < 8; ++i) b[i] = uint8_t(v >> (8 * i));
        mix(b, 8);
    };
    // The index map is sorted by tensor name; it names every tensor and its
    // shard, so it pins the checkpoint's geometry and split.
    for (const auto &e : ck.index.map) {
        mix(e.first.data(), e.first.size());
        mix(e.second.data(), e.second.size());
    }
    std::set<std::string> shards;
    for (const auto &e : ck.index.map) shards.insert(e.second);
    for (const auto &s : shards) {
        mix(s.data(), s.size());
        struct stat st;
        const std::string path = ck.dir + "/" + s;
        if (stat(path.c_str(), &st) == 0) mix_u64(uint64_t(st.st_size));
        else mix_u64(0);
    }
    const std::string cfg = ck.dir + "/config.json";
    std::ifstream f(cfg, std::ios::binary);
    if (f) {
        std::string b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        mix(b.data(), b.size());
    } else {
        mix_u64(0xC0FFEE);
    }
    return h;
}

} // namespace qwen3vl
