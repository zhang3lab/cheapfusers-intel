// real_card.cpp -- device side of the real-input (fl2va ladder) path.
//
// One denoise step is: pack the packed sequence (text embeds / keyframe anchors /
// audio rows / generated video rows) into x_, run the blocks over the card's
// rows with the Ulysses A2A, then norm_out + the two output heads.  Everything
// per row of the packed sequence (AdaLN rows, rotary grid, timestep rows) comes
// from the real fixtures.  The residual stream stays in x_ (no swap): the real
// path owns the whole step.
#include <algorithm>
#include <sys/stat.h>

#include <cmath>
#include <cstring>
#include <thread>

#include "card.h"
#include "real.h"

namespace {

// Must match QKV_HIST_NH / QKV_HIST_STRIDE in kernels/pack.cl.
constexpr int kQkvHistNH = 6;
constexpr int kQkvHistStride = 256 + kQkvHistNH;

// TODO_13: optional 8-wide f32-table kernels.  Default off; the microbenchmark
// measured ~13% on the norm pair and ~35% on the gate pair with no bit change.
static bool adaln_vec_enabled() {
    static int m = -1;
    if (m < 0) {
        const char *e = std::getenv("RT_ADALN_VEC");
        m = e ? std::atoi(e) : 0;
    }
    return m != 0;
}

// host-side bf16 round-to-nearest-even (same as the reference's .to(bfloat16))
static inline uint16_t rn_bf16_host(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) return uint16_t(u >> 16);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

inline uint16_t rn_bf16(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) return uint16_t(u >> 16);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

// Research hook for the INT8-QK experiments.  QK8_DUMP_DIR is the base
// directory; QK8_DUMP_LAYERS / QK8_DUMP_LAYER and QK8_DUMP_STEPS /
// QK8_DUMP_STEP select the slices.  A comma-separated list wins over the
// singular spelling, and an unset step selector means every step.
static bool csv_has_int(const char *s, int v) {
    if (!s) return false;
    while (*s) {
        while (*s == ',' || *s == ' ' || *s == '\t') ++s;
        if (!*s) break;
        char *end = nullptr;
        const long x = std::strtol(s, &end, 10);
        if (end != s) {
            if (x == v) return true;
            s = end;
        } else {
            ++s;
        }
    }
    return false;
}

static bool qk8_wants_layer(int layer) {
    const char *layers = std::getenv("QK8_DUMP_LAYERS");
    if (layers) return csv_has_int(layers, layer);
    const char *one = std::getenv("QK8_DUMP_LAYER");
    return one && std::atoi(one) == layer;
}

static bool qk8_wants_step(int step) {
    const char *steps = std::getenv("QK8_DUMP_STEPS");
    if (steps) return csv_has_int(steps, step);
    const char *one = std::getenv("QK8_DUMP_STEP");
    return !one || std::atoi(one) == step;
}

static void mkdir_p(const std::string &path) {
    std::string cur;
    cur.reserve(path.size());
    for (char ch : path) {
        cur.push_back(ch);
        if (ch == '/' && cur.size() > 1) ::mkdir(cur.c_str(), 0755);
    }
    if (!cur.empty()) ::mkdir(cur.c_str(), 0755);
}

static std::string qk8_case_name(const std::string &path) {
    const size_t slash = path.find_last_of('/');
    std::string name = slash == std::string::npos ? path : path.substr(slash + 1);
    if (name.rfind("case-", 0) == 0) name = name.substr(5);
    return name;
}

}  // namespace

// ---------------------------------------------------------------------------
// debug dumps (RT_DUMP_REAL=<dir>)
// ---------------------------------------------------------------------------
void CardRun::real_dump_rows(const char *name, const void *dev, int row0, int nrows, int cols) {
    const char *dir = getenv("RT_DUMP_REAL");
    if (!dir) return;
    ::mkdir(dir, 0755);   // best effort; the other dumps need it too
    if (row0 < 0 || row0 >= s().tpc[c]) return;       // rows of another card
    if (getenv("RT_DUMP_NROWS")) nrows = std::atoi(getenv("RT_DUMP_NROWS"));
    if (row0 + nrows > s().tpc[c]) nrows = s().tpc[c] - row0;
    const size_t bytes = size_t(nrows) * cols * 2;
    // a pinned staging buffer.  A fresh zeMemAllocHost per dump is not
    // guaranteed to be host-writable by the time the copy lands (the copies read
    // back as zeros); a persistent buffer that is allocated once does work.
    static Buf h;
    if (h.bytes < bytes) h.host_alloc(*sh->z, bytes, "dump_rows");
    copy_d2h(*card, h.p, (const uint8_t *)dev + size_t(row0) * cols * 2, bytes);
    submit_wait(*card);
    std::string path = fmt("%s/%s_c%d.bin", dir, name, c);
    FILE *f = std::fopen(path.c_str(), "wb");
    if (!f) die("cannot write %s", path.c_str());
    std::fwrite(h.p, 1, bytes, f);
    std::fclose(f);
    logf("[c%d] dumped %s (%d rows x %d)", c, path.c_str(), nrows, cols);
}

static int real_dump_row() {
    static int r = -1;
    if (r < 0) r = getenv("RT_DUMP_ROW") ? std::atoi(getenv("RT_DUMP_ROW")) : 3583;
    return r;
}

// INT8-QK research dump: the packed attention planes the production kernel
// reads, written after h2d_qkv(layer) and before attention().  Files are
// bf16 in the packed layout; meta.json records the exact (step, layer, card)
// and the per-card head mapping.  The staging buffer is owned by this CardRun
// so the three card threads never share a dump buffer.
void CardRun::real_qk8_dump_file(const std::string &path, const void *dev, size_t bytes) {
    if (qk8_h.bytes < bytes) {
        qk8_h.host_alloc(*sh->z, bytes, "qk8_dump");
        logf("[c%d] QK8 pinned staging %.1f MB", c, bytes / 1e6);
    }
    copy_d2h(*card, qk8_h.p, dev, bytes);
    submit_wait(*card);
    FILE *f = std::fopen(path.c_str(), "wb");
    if (!f) die("cannot write %s", path.c_str());
    const size_t n = std::fwrite(qk8_h.p, 1, bytes, f);
    if (n != bytes) {
        std::fclose(f);
        die("short write %s (%zu/%zu)", path.c_str(), n, bytes);
    }
    if (std::fclose(f) != 0) die("close %s failed", path.c_str());
    logf("[c%d] QK8 dumped %s (%.1f MB)", c, path.c_str(), bytes / 1e6);
}

void CardRun::real_qk8_write_meta(int layer, bool with_o) {
    const Shapes &S = s();
    const std::string path = qk8_dump_dir_ + "/meta.json";
    FILE *f = std::fopen(path.c_str(), "w");
    if (!f) die("cannot write %s", path.c_str());
    std::fprintf(f, "{\n");
    std::fprintf(f, "  \"source\": \"real ladder\",\n");
    std::fprintf(f, "  \"case\": \"%s\",\n", qk8_case_name(cfg().real_case).c_str());
    std::fprintf(f, "  \"step\": %d,\n", real_step_);
    std::fprintf(f, "  \"layer\": %d,\n", layer);
    std::fprintf(f, "  \"card\": %d,\n", c);
    std::fprintf(f, "  \"P\": %d,\n", S.P);
    std::fprintf(f, "  \"H\": %d,\n", S.H);
    std::fprintf(f, "  \"D\": %d,\n", S.dh);
    std::fprintf(f, "  \"S\": %d,\n", S.S);
    std::fprintf(f, "  \"S_real\": %d,\n", rd->S_real);
    std::fprintf(f, "  \"pad_keys\": %d,\n", S.S - rd->S_real);
    std::fprintf(f, "  \"attn_segments\": %d,\n", cfg().attn_segments);
    std::fprintf(f, "  \"tiles\": %d,\n", S.max_tiles);
    std::fprintf(f, "  \"blocks\": %d,\n", S.max_blocks);
    std::fprintf(f, "  \"heads_c\": %d,\n", S.heads_c[c]);
    std::fprintf(f, "  \"head_of\": [");
    for (int hl = 0; hl < S.heads_c[c]; ++hl)
        std::fprintf(f, "%s%d", hl ? ", " : "", S.head_of[c][hl]);
    std::fprintf(f, "],\n");
    std::fprintf(f, "  \"token_ranges\": {\"text\": [0, %d]},\n", rd->n_text);
    std::fprintf(f, "  \"video_runs\": [");
    for (size_t i = 0; i < sh->rc->video_runs.size(); ++i)
        std::fprintf(f, "%s[%d, %d, %d]", i ? ", " : "", sh->rc->video_runs[i].lo,
                     sh->rc->video_runs[i].hi, sh->rc->video_runs[i].row);
    std::fprintf(f, "],\n  \"audio_runs\": [");
    for (size_t i = 0; i < sh->rc->audio_runs.size(); ++i)
        std::fprintf(f, "%s[%d, %d, %d]", i ? ", " : "", sh->rc->audio_runs[i].lo,
                     sh->rc->audio_runs[i].hi, sh->rc->audio_runs[i].row);
    std::fprintf(f, "],\n");
    std::fprintf(f, "  \"q_plane_bytes\": %zu,\n", S.q_plane);
    std::fprintf(f, "  \"kv_plane_bytes\": %zu,\n", S.kv_plane);
    std::fprintf(f, "  \"stage\": \"post_h2d_qkv_pre_attention\",\n");
    std::fprintf(f, "  \"post_qk_norm_rope\": true,\n");
    std::fprintf(f, "  \"post_a2a_decode\": true,\n");
    std::fprintf(f, "  \"files\": {\"q\": \"q_planes.bin\", \"k\": \"k_planes.bin\", "
                    "\"v\": \"v_planes.bin\"%s}\n",
            with_o ? ", \"o\": \"o_planes.bin\"" : "");
    std::fprintf(f, "}\n");
    std::fclose(f);
}

void CardRun::real_qk8_dump_qkv(int layer) {
    const char *base = std::getenv("QK8_DUMP_DIR");
    if (!base || !*base) return;
    if (!qk8_wants_layer(layer) || !qk8_wants_step(real_step_)) return;
    const Shapes &S = s();
    qk8_dump_dir_ = fmt("%s/step%03d_layer%03d_card%d", base, real_step_, layer, c);
    mkdir_p(base);
    mkdir_p(qk8_dump_dir_);
    logf("[c%d] QK8 dump step %d layer %d -> %s", c, real_step_, layer, qk8_dump_dir_.c_str());
    real_qk8_dump_file(qk8_dump_dir_ + "/q_planes.bin", q_planes_.p,
            size_t(S.heads_c[c]) * S.q_plane);
    real_qk8_dump_file(qk8_dump_dir_ + "/k_planes.bin", k_planes_.p,
            size_t(S.heads_c[c]) * S.kv_plane);
    real_qk8_dump_file(qk8_dump_dir_ + "/v_planes.bin", v_planes_.p,
            size_t(S.heads_c[c]) * S.kv_plane);
    real_qk8_write_meta(layer, false);
    qk8_dump_layer_ = layer;
}

void CardRun::real_qk8_dump_o() {
    if (qk8_dump_layer_ < 0) return;
    const Shapes &S = s();
    const int layer = qk8_dump_layer_;
    real_qk8_dump_file(qk8_dump_dir_ + "/o_planes.bin", o_planes_.p,
            size_t(S.heads_c[c]) * S.o_plane);
    real_qk8_write_meta(layer, true);
    qk8_dump_layer_ = -1;
}

// ---------------------------------------------------------------------------
// setup
// ---------------------------------------------------------------------------
void CardRun::real_init(const RealWeights &w, const RealCase &rc, int nblocks) {
    const Shapes &S = s();
    rdims_ = w.dims;
    real_ = true;
    rd = new RealDev();
    rd->TR = kAdalnMaxSlots;
    rd->TT = 8;
    rd->blocks = nblocks;
    rd->S_real = rc.S_real;
    rd->n_text = rc.n_text;
    rd->n_cond = rc.n_cond;
    rd->n_audio = rc.n_audio;
    rd->n_video = rc.n_video;
    rd->audio_start = rc.audio_start;
    rd->video_start = rc.video_start;

    const int tpc = S.max_tpc;
    Ze &z = *sh->z;
    rd->ada_tab.dev_alloc(z, card->dev, size_t(6) * rd->TR * S.d * 4, "ada_tab");
    // TODO_13: optional per-step compressed package for the GPU decode-to-table
    // path.  Max TR is the same 9 as ada_tab; side is sized for the 97/98-slot
    // H3 caches (1.67 MB actual) with headroom.
    const bool gpu_decode = adaln_gpu_decode_enabled();
    sh->gpu_decode_buffers = gpu_decode;
    if (gpu_decode) {
        const int R = S.d / 8;
        rd->ada_pkg.dev_alloc(z, card->dev,
                size_t(nblocks) * 6 * rd->TR * R * 3 * 4, "ada_pkg");
        rd->ada_pkg_h.dev_alloc(z, card->dev, size_t(nblocks) * 6 * rd->TR, "ada_pkg_h");
        rd->ada_normw.dev_alloc(z, card->dev, size_t(nblocks) * 2 * S.d * 4, "ada_normw");
        rd->ada_side.dev_alloc(z, card->dev, size_t(4) << 20, "ada_side");
        logf("card %d: GPU AdaLN decode buffers %.2f MiB (pkg %.2f + side 4 MiB)", c,
                (rd->ada_pkg.bytes + rd->ada_pkg_h.bytes + rd->ada_normw.bytes +
                 rd->ada_side.bytes) / 1048576.0,
                (rd->ada_pkg.bytes + rd->ada_pkg_h.bytes) / 1048576.0);
    }
    rd->ada_idx.dev_alloc(z, card->dev, size_t(tpc) * 2, "ada_idx");
    rd->ts_idx.dev_alloc(z, card->dev, size_t(tpc) * 2, "ts_idx");
    // [2][9][d]: row stride 9 (the host builder's), not TT
    rd->norm_tab.dev_alloc(z, card->dev, size_t(2) * 9 * S.d * 4, "norm_tab");
    rd->qkw_lay.dev_alloc(z, card->dev, size_t(rdims_.layers) * 2 * S.dh * 4, "qkw_lay");
    rd->temb.dev_alloc(z, card->dev, size_t(rd->TT) * S.temb_dim * 2, "temb");
    rd->adaln_out.dev_alloc(z, card->dev, size_t(rd->TT) * S.adaln_n * 4, "adaln_out");
    rd->proj_in_w.dev_alloc(z, card->dev, size_t(S.d) * 96 * 4, "proj_in_w");
    rd->proj_in_b.dev_alloc(z, card->dev, size_t(S.d) * 4, "proj_in_b");
    rd->aproj_in_w.dev_alloc(z, card->dev, size_t(S.d) * 32 * 4, "aproj_in_w");
    rd->aproj_in_b.dev_alloc(z, card->dev, size_t(S.d) * 4, "aproj_in_b");
    rd->proj_out_w.dev_alloc(z, card->dev, size_t(96) * S.d * 4, "proj_out_w");
    rd->aproj_out_w.dev_alloc(z, card->dev, size_t(32) * S.d * 4, "aproj_out_w");
    rd->proj_c.dev_alloc(z, card->dev, size_t(cfg().chunk) * S.d * 4, "proj_c");
    rd->head_c.dev_alloc(z, card->dev, size_t(cfg().chunk) * 96 * 4, "head_c");
    rd->x_vid.dev_alloc(z, card->dev, size_t(rc.n_video) * 96 * 4, "x_vid");
    rd->a_aud.dev_alloc(z, card->dev, size_t(rc.n_audio) * 32 * 4, "a_aud");
    rd->hadaln.host_alloc(z, size_t(rd->TT) * S.adaln_n * 4, "h_adaln");
    rd->sample_h.host_alloc(z, size_t(S.max_tpc / 64 + 1) * S.d * 2, "sample_h");
    rd->htab.host_alloc(z, size_t(6 * kAdalnMaxSlots) * S.d * 4, "h_tab");
    if (c == 0) {
        rd->text_emb.dev_alloc(z, card->dev, size_t(rc.n_text) * S.d * 2, "text_emb");
        rd->cemb_w.dev_alloc(z, card->dev, size_t(S.d) * rdims_.text_dim * 2, "cemb_w");
        rd->prompt.dev_alloc(z, card->dev, size_t(rc.n_text) * rdims_.text_dim * 2, "prompt");
        rd->idrope_c.dev_alloc(z, card->dev, size_t(2048) * 96 * 4, "idrope_c");
        rd->idrope_s.dev_alloc(z, card->dev, size_t(2048) * 96 * 4, "idrope_s");
        rd->ref_idx.dev_alloc(z, card->dev, size_t(tpc) * 2, "ref_idx");
        rd->ref_qkw.dev_alloc(z, card->dev, size_t(2) * S.dh * 4, "ref_qkw");
    }
    // Optional community LoRA: per-card factor upload + side-branch scratch.
    lora_slot_ = -1;
    lora_refiner_ = false;
    lora_chunk_ = std::max(1, std::min(cfg().chunk, 512));
    if (sh->lora && sh->lora->strength != 0.0f) {
        const H3LoraAdapter &la = *sh->lora;
        const H3LoraRuntimeDims ld = h3_lora_runtime_dims(la);
        if (ld.max_slot_bytes) {
            lora_factors_.dev_alloc(z, card->dev, ld.max_slot_bytes, "lora_factors");
            lora_pin_.host_alloc(z, ld.max_slot_bytes, "lora_pin");
        }
        if (ld.max_out_rows)
            lora_delta_.dev_alloc(z, card->dev,
                    size_t(lora_chunk_) * size_t(ld.max_out_rows) * 4, "lora_delta");
        if (ld.max_rank)
            lora_hidden_.dev_alloc(z, card->dev,
                    size_t(lora_chunk_) * size_t(ld.max_rank) * 4, "lora_hidden");
        if (la.compute == H3LoraCompute::F32 && ld.max_in)
            lora_x_f32_.dev_alloc(z, card->dev,
                    size_t(lora_chunk_) * size_t(ld.max_in) * 4, "lora_x_f32");
        logf("card %d: LoRA chunk=%d slot=%.1f MiB scratch=%.1f MiB", c, lora_chunk_,
                ld.max_slot_bytes / 1048576.0,
                (lora_delta_.bytes + lora_hidden_.bytes + lora_x_f32_.bytes) / 1048576.0);
    }

    rd->v_host.assign(size_t(rc.n_video) * 96, 0.0f);
    rd->a_host.assign(size_t(rc.n_audio) * 32, 0.0f);

    auto up = [&](Buf &dst, const void *src, size_t bytes) { copy_h2d(*card, dst.p, src, bytes); };
    up(rope_c_, rc.rope_c.data(), rc.rope_c.size() * 4);
    up(rope_s_, rc.rope_s.data(), rc.rope_s.size() * 4);
    up(rd->qkw_lay, w.qkw.data(), w.qkw.size() * 4);
    up(rd->proj_in_w, w.proj_in_w.data(), w.proj_in_w.size() * 4);
    up(rd->proj_in_b, w.proj_in_b.data(), w.proj_in_b.size() * 4);
    up(rd->aproj_in_w, w.aproj_in_w.data(), w.aproj_in_w.size() * 4);
    up(rd->aproj_in_b, w.aproj_in_b.data(), w.aproj_in_b.size() * 4);
    up(rd->proj_out_w, w.proj_out_w.data(), w.proj_out_w.size() * 4);
    up(rd->aproj_out_w, w.aproj_out_w.data(), w.aproj_out_w.size() * 4);
    // Staging vectors for the asynchronous H2D copies must outlive submit_wait:
    // copy_h2d is a DMA from host memory, so destroying these at the end of the
    // `if` block would let the device read recycled heap memory.  Keeping them
    // at function scope is what also fixed the intermittent idrope/ref_idx
    // corruption seen as nondeterministic 15 s step-0 velocities.
    std::vector<float> idc, ids;
    std::vector<int16_t> zeros;
    if (c == 0) {
        up(rd->cemb_w, w.cemb_w.data(), w.cemb_w.size() * 2);
        idc.assign(size_t(2048) * 96, 1.0f);
        ids.assign(size_t(2048) * 96, 0.0f);
        up(rd->idrope_c, idc.data(), idc.size() * 4);
        up(rd->idrope_s, ids.data(), ids.size() * 4);
        zeros.assign(S.max_tpc, 0);
        up(rd->ref_idx, zeros.data(), zeros.size() * 2);
    }
    submit_wait(*card);
    if (getenv("RT_QKV_HIST")) {
        hist_enabled_ = true;
        khist_ = Kernel{pack_mod_.kernel("qkv_hist")};
        const size_t slots = size_t(cfg().nsteps) * size_t(nblocks) * 3 * kQkvHistStride;
        rd->qkv_hist.dev_alloc(*sh->z, card->dev, slots * 4, "qkv_hist");
        fill_zero(*card, rd->qkv_hist.p, slots * 4);
        submit_wait(*card);
        logf("card %d: QKV histogram buffer %.1f MB (%d steps x %d layers)", c,
                slots * 4 / 1e6, cfg().nsteps, nblocks);
    }
    logf("card %d: real tables: rope %.1f MB, qkw %.0f KB, norm_out linear %.1f MB", c,
            rc.rope_c.size() * 4 / 1e6, w.qkw.size() * 4 / 1e3, w.normout_lin_w.size() * 2 / 1e6);
}

// per-step device tables: row -> AdaLN row map and silu(temb) (the reference
// feeds `silu(temb).to(bf16)` to adaln_proj and norm_out.linear alike)
void CardRun::real_begin_step(const RealCase &rc, int step) {
    real_step_ = step;
    hist_step_ = hist_enabled_ ? step - cfg().step0 : 0;
    const Shapes &S = s();
    const int tpc = S.tpc[c], t0 = S.t0[c];
    std::vector<int16_t> ai(size_t(tpc), 0), ti(size_t(tpc), 0);
    for (int r = 0; r < tpc; ++r) {
        const int g = t0 + r;
        if (g < rc.S_real) {
            ai[size_t(r)] = rc.adaln_idx[size_t(g)];
            ti[size_t(r)] = int16_t(rc.ts_idx[size_t(g)]);
        }
    }
    copy_h2d(*card, rd->ada_idx.p, ai.data(), ai.size() * 2);
    copy_h2d(*card, rd->ts_idx.p, ti.data(), ti.size() * 2);
    std::vector<uint16_t> sb(size_t(rc.T) * S.temb_dim);
    for (size_t i = 0; i < sb.size(); ++i) {
        const float t = rc.temb[i];
        sb[i] = rn_bf16(t / (1.0f + std::exp(-t)));
    }
    // RT_ADALN_ONES: fill the AdaLN input with 1.0 (checks the weight stream and
    // the GEMM alone: the output is then the column sums of the encoded weights)
    if (getenv("RT_ADALN_ONEHOT")) {
        const int k0 = std::atoi(getenv("RT_ADALN_ONEHOT"));
        std::vector<uint16_t> oh(size_t(rd->TT) * S.temb_dim, 0);
        for (int r = 0; r < rd->TT; ++r) oh[size_t(r) * S.temb_dim + ((k0 + r) % S.temb_dim)] = 0x3F80;
        copy_h2d(*card, rd->temb.p, oh.data(), oh.size() * 2);
    } else if (getenv("RT_ADALN_ONES")) {
        std::vector<uint16_t> ones(size_t(rd->TT) * S.temb_dim, 0x3F80);
        copy_h2d(*card, rd->temb.p, ones.data(), ones.size() * 2);
    } else {
        // zero the rows the GEMM does not use (a partial M must not read garbage)
        std::vector<uint16_t> zb(size_t(rd->TT) * S.temb_dim, 0);
        std::memcpy(zb.data(), sb.data(), sb.size() * 2);
        copy_h2d(*card, rd->temb.p, zb.data(), zb.size() * 2);
    }
    if (getenv("RT_DUMP_REAL")) {
        std::string p = fmt("%s/temb_c%d.bin", getenv("RT_DUMP_REAL"), c);
        FILE *f = std::fopen(p.c_str(), "wb");
        if (f) {
            std::fwrite(sb.data(), 2, sb.size(), f);
            std::fclose(f);
        }
    }
    if (sh->real_gpu_decode) {
        const int TR = sh->real_tr, R = S.d / 8;
        if (!sh->real_pkg_rec || !sh->real_pkg_h || !sh->real_normw || TR <= 0 || TR > rd->TR ||
            TR != rc.T * 3 || !rd->ada_pkg.p) {
            die("real_begin_step: GPU decode package mismatch (T=%d TR=%d)", rc.T, TR);
        }
        const size_t rec_bytes = size_t(rd->blocks) * 6 * TR * R * 3 * 4;
        const size_t h_bytes = size_t(rd->blocks) * 6 * TR;
        const size_t nw_bytes = size_t(rd->blocks) * 2 * S.d * 4;
        if (rec_bytes > rd->ada_pkg.bytes || h_bytes > rd->ada_pkg_h.bytes ||
            nw_bytes > rd->ada_normw.bytes || sh->real_side_bytes > rd->ada_side.bytes)
            die("real_begin_step: GPU decode package exceeds device buffer");
        const double tu = now_ms();
        copy_h2d(*card, rd->ada_pkg.p, sh->real_pkg_rec, rec_bytes);
        copy_h2d(*card, rd->ada_pkg_h.p, sh->real_pkg_h, h_bytes);
        if (sh->real_side_bytes)
            copy_h2d(*card, rd->ada_side.p, sh->real_side, sh->real_side_bytes);
        copy_h2d(*card, rd->ada_normw.p, sh->real_normw, nw_bytes);
        rd->ada_tr = TR;
        submit_wait(*card);
        if (c == 0)
            logf("card 0: AdaLN decode package upload %.2f ms (rec %.2f MB + side %.2f MB + "
                 "normw %.2f MB + H %.1f KB)", now_ms() - tu, rec_bytes / 1e6,
                    sh->real_side_bytes / 1e6, nw_bytes / 1e6, h_bytes / 1e3);
    }
    copy_h2d(*card, rd->x_vid.p, rc.x_video.data(), rc.x_video.size() * 4);
    copy_h2d(*card, rd->a_aud.p, rc.a_audio.data(), rc.a_audio.size() * 4);
    submit_wait(*card);
}

void CardRun::qkv_hist_layer(int layer) {
    if (!hist_enabled_ || !rd || !rd->qkv_hist.p) return;
    const Shapes &S = s();
    const size_t qsz = size_t(S.tpc[c]) * 256;
    const uint32_t nrec = uint32_t(sh->a2a->qkv_bytes[c] / 16);
    if (!nrec) return;
    const uint32_t rpt = uint32_t(qsz / 16);
    const int blocks = std::max(1, cfg().blocks);
    const int steps = std::max(1, cfg().nsteps);
    if (hist_step_ < 0 || hist_step_ >= steps || layer < 0 || layer >= blocks) return;
    const size_t slot = (size_t(hist_step_) * blocks + layer) * 3 * kQkvHistStride;
    khist_.group_size(256);
    khist_.arg_ptr(0, send_dev_.p);
    khist_.arg_ptr(1, rd->qkv_hist.as<uint32_t>() + slot);
    khist_.arg_u32(2, nrec);
    khist_.arg_u32(3, rpt);
    launch(*card, khist_, 1024u);
}

void CardRun::write_qkv_hist(const std::string &dir) {
    if (!hist_enabled_ || !rd || !rd->qkv_hist.p) return;
    const int steps = std::max(1, cfg().nsteps);
    const int blocks = std::max(1, cfg().blocks);
    const size_t slots = size_t(steps) * blocks * 3 * kQkvHistStride;
    std::vector<uint32_t> h(slots);
    copy_d2h(*card, h.data(), rd->qkv_hist.p, slots * 4);
    submit_wait(*card);
    std::vector<uint32_t> eh(size_t(steps) * blocks * 3 * 256);
    std::vector<uint32_t> es(size_t(steps) * blocks * 3 * kQkvHistNH);
    for (int st = 0; st < steps; ++st)
        for (int l = 0; l < blocks; ++l)
            for (int t = 0; t < 3; ++t) {
                const uint32_t *src = h.data() + (((size_t(st) * blocks + l) * 3 + t) * kQkvHistStride);
                uint32_t *de = eh.data() + (((size_t(st) * blocks + l) * 3 + t) * 256);
                uint32_t *ds = es.data() + (((size_t(st) * blocks + l) * 3 + t) * kQkvHistNH);
                std::memcpy(de, src, 256 * 4);
                std::memcpy(ds, src + 256, kQkvHistNH * 4);
            }
    std::string err;
    const std::string p1 = fmt("%s/qkv_hist_c%d.npy", dir.c_str(), c);
    const std::string p2 = fmt("%s/qkv_esc_c%d.npy", dir.c_str(), c);
    if (!npy_write_u32(p1, eh.data(), {steps, blocks, 3, 256}, err))
        logf("card %d: write %s: %s", c, p1.c_str(), err.c_str());
    if (!npy_write_u32(p2, es.data(), {steps, blocks, 3, kQkvHistNH}, err))
        logf("card %d: write %s: %s", c, p2.c_str(), err.c_str());
    if (c == 0) {
        const std::string pm = dir + "/qkv_hist_meta.txt";
        FILE *f = std::fopen(pm.c_str(), "w");
        if (f) {
            std::fprintf(f, "nsteps %d\nblocks %d\ntensors Q K V\nbins 256\n"
                            "escape_H 55 56 57 58 59 60\n", steps, blocks);
            std::fclose(f);
        }
    }
    logf("card %d: wrote QKV histograms (%d steps x %d layers)", c, steps, blocks);
}

void CardRun::real_normout_tab(const RealCase &rc, const RealWeights &w) {
    const Shapes &S = s();
    const size_t bytes = size_t(2) * 9 * S.d * 4;
    copy_h2d(*card, rd->norm_tab.p, sh->real_ntab, bytes);
    submit_wait(*card);
    if (c == 0 && getenv("RT_DUMP_REAL")) {
        std::string p = fmt("%s/norm_tab_c%d.bin", getenv("RT_DUMP_REAL"), c);
        FILE *f = std::fopen(p.c_str(), "wb");
        if (f) {
            std::fwrite(sh->real_ntab, 4, size_t(2) * 9 * S.d, f);
            std::fclose(f);
        }
    }
    (void)rc;
    (void)w;
}

// ---------------------------------------------------------------------------
// one block of the stack
// ---------------------------------------------------------------------------
// Upload layer l's AdaLN tables (computed on the host once per step). The GEMM
// that used to produce them had M = the number of distinct timesteps (1..3) and
// that small-M cinfba call did not write its first output row; the projection is
// memory bound anyway, so it lives on the CPU now (REAL_INPUT.md).
void CardRun::real_adaln(int l) {
    const Shapes &S = s();
    rd->cur_layer = l;
    const double t0 = now_ms();
    if (sh->real_gpu_decode) {
        const int TR = rd->ada_tr, R = S.d / 8;
        if (TR <= 0 || TR > rd->TR || !rd->ada_pkg.p || !rd->ada_pkg_h.p || !rd->ada_normw.p)
            die("real_adaln: GPU decode package not ready (TR=%d)", TR);
        const size_t rec_off = size_t(l) * 6 * TR * R * 3 * 4;
        const size_t h_off = size_t(l) * 6 * TR;
        const size_t nw_off = size_t(l) * 2 * S.d * 4;
        if (rec_off + size_t(6) * TR * R * 3 * 4 > rd->ada_pkg.bytes ||
            h_off + size_t(6) * TR > rd->ada_pkg_h.bytes ||
            nw_off + size_t(2) * S.d * 4 > rd->ada_normw.bytes)
            die("real_adaln: GPU decode slice out of range (layer %d)", l);
        ka_decode_.group_size(256);
        ka_decode_.arg_ptr(0, (void *)(rd->ada_pkg.as<uint8_t>() + rec_off));
        ka_decode_.arg_ptr(1, rd->ada_side.p);
        ka_decode_.arg_ptr(2, (void *)(rd->ada_pkg_h.as<uint8_t>() + h_off));
        ka_decode_.arg_ptr(3, (void *)(rd->ada_normw.as<float>() + size_t(l) * 2 * S.d));
        ka_decode_.arg_ptr(4, rd->ada_tab.p);
        ka_decode_.arg_u32(5, uint32_t(TR));
        ka_decode_.arg_u32(6, uint32_t(R));
        ka_decode_.arg_i32(7, S.d);
        ka_decode_.arg_u32(8, uint32_t(rd->TR));
        launch(*card, ka_decode_, uint32_t((size_t(6) * TR * R + 255) / 256));
        submit_wait(*card);
        cnt.ada_ms += now_ms() - t0;
        return;
    }
    const size_t bytes = size_t(6) * rd->TR * S.d * 4;
    copy_h2d(*card, rd->ada_tab.p, sh->real_tab + size_t(l) * 6 * kAdalnMaxSlots * S.d, bytes);
    submit_wait(*card);
    cnt.ada_ms += now_ms() - t0;
    if (l == 0 && getenv("RT_DUMP_REAL") && c == 0) {
        std::string p = fmt("%s/ada_l0_c%d.bin", getenv("RT_DUMP_REAL"), c);
        FILE *f = std::fopen(p.c_str(), "wb");
        if (f) {
            std::fwrite(sh->real_tab, 4, size_t(6) * 9 * S.d, f);
            std::fclose(f);
        }
    }
}

void CardRun::real_norm_ada(Buf &dst, Buf &src, int which) {
    const Shapes &S = s();
    const int tpc = S.tpc[c];
    const float *tab = rd->ada_tab.as<float>();
    const int pa = which == 0 ? 1 : 4, pb = which == 0 ? 0 : 3;
    Kernel &krms = (adaln_vec_enabled() || sh->real_gpu_decode) ? krms_v_ : krms_r_;
    krms.group_size(256);
    krms.arg_ptr(0, src.p);
    krms.arg_ptr(1, (void *)(tab + size_t(pa) * rd->TR * S.d));
    krms.arg_ptr(2, (void *)(tab + size_t(pb) * rd->TR * S.d));
    krms.arg_ptr(3, rd->ada_idx.p);
    krms.arg_ptr(4, dst.p);
    krms.arg_i32(5, S.d);
    krms.arg_f32(6, 1e-5f);
    const double t0 = now_ms();
    launch(*card, krms, (uint32_t)tpc);
    submit_wait(*card);
    cnt.norm_ms += now_ms() - t0;
}

void CardRun::real_res_gate(Buf &res, Buf &delta, int which) {
    const Shapes &S = s();
    const int tpc = S.tpc[c];
    const float *tab = rd->ada_tab.as<float>();
    const int pg = which == 0 ? 2 : 5;
    Kernel &kres = (adaln_vec_enabled() || sh->real_gpu_decode) ? kres_v_ : kres_r_;
    kres.group_size(256);
    kres.arg_ptr(0, res.p);
    kres.arg_ptr(1, delta.p);
    kres.arg_ptr(2, (void *)(tab + size_t(pg) * rd->TR * S.d));
    kres.arg_ptr(3, rd->ada_idx.p);
    kres.arg_i32(4, S.d);
    const double t0 = now_ms();
    launch(*card, kres, (uint32_t)((size_t(tpc) * S.d / 8 + 255) / 256));
    submit_wait(*card);
    cnt.res_ms += now_ms() - t0;
}

void CardRun::real_qk_rope(int layer, Buf *rc_, Buf *rs_, const float *qkw, int t0) {
    const Shapes &S = s();
    const int tpc = S.tpc[c];
    kqkr_rn_.group_size(32);
    kqkr_rn_.arg_ptr(0, qkv_.p);
    kqkr_rn_.arg_ptr(1, (void *)qkw);
    kqkr_rn_.arg_ptr(2, rc_->p);
    kqkr_rn_.arg_ptr(3, rs_->p);
    kqkr_rn_.arg_i32(4, S.qkv_n);
    kqkr_rn_.arg_i32(5, S.di);
    kqkr_rn_.arg_i32(6, S.dh);
    kqkr_rn_.arg_i32(7, rdims_.rope_dim);
    kqkr_rn_.arg_i32(8, t0);
    kqkr_rn_.arg_i32(9, S.H);
    kqkr_rn_.arg_f32(10, 1e-5f);
    launch(*card, kqkr_rn_, (uint32_t)tpc, (uint32_t)(2 * S.H));
    submit_wait(*card);
    (void)layer;
}

void CardRun::real_zero_pad() {
    const Shapes &S = s();
    const int tpc = S.tpc[c];
    const int first = rd->S_real - S.t0[c];
    if (first >= tpc) return;
    const int fr = std::max(0, first);
    const size_t n = size_t(tpc - fr) * S.qkv_n;
    kzero_.group_size(256);
    kzero_.arg_ptr(0, (void *)(qkv_.as<uint8_t>() + size_t(fr) * S.qkv_n * 2));
    kzero_.arg_u32(1, (uint32_t)n);
    launch(*card, kzero_, (uint32_t)((n + 8 * 255) / (8 * 256)));
    submit_wait(*card);
}

void CardRun::real_layer(int layer) {
    const Shapes &S = s();
    const double t_layer = now_ms();
    lora_slot_ = layer;
    lora_refiner_ = false;
    real_adaln(layer);
    real_norm_ada(o_tok_, x_, 0);
    if (layer == 0) real_dump_rows("n1_rows", o_tok_.p, real_dump_row() - S.t0[c], 64, S.d);
    gemm_qkv(o_tok_.p);
    if (layer == 0) real_dump_rows("qkv_rows", qkv_.p, real_dump_row() - S.t0[c], 64, S.qkv_n);
    real_zero_pad();
    pack_a2a();
    if (hist_enabled_) qkv_hist_layer(layer);
    d2h_qkv(layer);
    double tw = now_ms();
    sh->bar_qkv->wait(S.P);
    cnt.wait_ms += now_ms() - tw;
    h2d_qkv(layer);
    real_qk8_dump_qkv(layer);
    if (stage_.enabled()) stage_.request(layer + 1);
    // The packed sequence is padded to the next 128 rows (S = 61,056 for 61,039 real
    // rows), so S/32 K/V tiles and S/64 Q panels already *are* the real rows: the
    // attention is dispatched on all of them and `attn_combine` subtracts the 17 pad
    // rows that sit inside the last tile (K = V = 0, zeroed by real_zero_pad).
    // 4 segments x 477 tiles, 954 Q panels, pad_keys 17 - see
    // TODO_07_attn_tile_dispatch.md for the measurements (attention 590.8 -> 514.9
    // ms/layer versus the old 65,536-row dispatch).
    attention((int)(S.S - rd->S_real));
    real_qk8_dump_o();
    a2a_o();
    if (layer == 0) real_dump_rows("o_rows", o_tok_.p, real_dump_row() - S.t0[c], 64, S.di);
    out_proj();
    if (layer == 0) real_dump_rows("y_rows", y_.p, real_dump_row() - S.t0[c], 64, S.d);
    real_res_gate(x_, y_, 0);
    real_norm_ada(o_tok_, x_, 1);
    if (layer == 0) real_dump_rows("n2_rows", o_tok_.p, real_dump_row() - S.t0[c], 64, S.d);
    ffn(o_tok_.p, o_tok_.p);
    if (layer == 0) real_dump_rows("ffn_rows", o_tok_.p, real_dump_row() - S.t0[c], 64, S.d);
    real_res_gate(x_, o_tok_, 1);
    if (layer == 0) real_dump_rows("x1_rows", x_.p, real_dump_row() - S.t0[c], 64, S.d);
    cnt.layers++;
    cnt.total_ms += now_ms() - t_layer;
}

// The reference recorder logs a per-block checksum of every 64th row
// (`h[0, ::64]`), which is a cheap way to compare block by block.  Rows are
// split across cards, so each card contributes its own sample rows.
void CardRun::real_sample_stats(double *st) {
    const Shapes &S = s();
    const int tpc = S.tpc[c], t0 = S.t0[c], d = S.d;
    int n = 0;
    while (t0 + n * 64 < rd->S_real && n * 64 < tpc) ++n;
    const size_t nb = size_t(n) * d * 2;
    if (rd->sample_h.bytes < nb) die("real_sample_stats: staging buffer too small");
    uint8_t *dst = rd->sample_h.as<uint8_t>();
    for (int i = 0; i < n; ++i)
        copy_d2h(*card, dst + size_t(i) * d * 2, x_.as<uint8_t>() + size_t(i * 64) * d * 2,
                size_t(d) * 2);
    submit_wait(*card);
    const uint16_t *buf = rd->sample_h.as<uint16_t>();
    if (getenv("RT_TRACE"))
        logf("[c%d] sample n=%d first words %04x %04x %04x %04x (row0 %04x %04x)", c, n, buf[0],
                buf[1], buf[2], buf[3], x_.as<uint16_t>()[0], x_.as<uint16_t>()[1]);
    double sum = 0, sumsq = 0, mx = 0;
    for (size_t i = 0; i < size_t(n) * d; ++i) {
        const float v = st_bf16_to_f32(buf[i]);
        sum += v;
        sumsq += double(v) * v;
        mx = std::max(mx, double(std::fabs(v)));
    }
    st[0] += sum;
    st[1] += sumsq;
    st[2] = std::max(st[2], mx);
    st[3] += double(size_t(n) * d);
}

void CardRun::real_run(int nblocks, double *stats) {
    for (int l = 0; l < nblocks; ++l) {
        fetch_weights(l);
        lora_fetch_slot(l);
        real_layer(l);
        if (stats) {
            real_sample_stats(stats + size_t(l) * 4);
            logf("[BLK] c%d l%d sum %.6f sumsq %.6f absmax %.6g n %.0f", c, l, stats[size_t(l) * 4],
                    stats[size_t(l) * 4 + 1], stats[size_t(l) * 4 + 2], stats[size_t(l) * 4 + 3]);
        }
    }
}

// Build the per-shape oneDNN/gemmstone primitives that the first real step
// would otherwise create on the critical path.  This is host-side setup only
// (no GEMM is launched), so it can overlap the prelude and card 0's text pass.
// The M set matches the actual chunk loops exactly: layers use the card's token
// count, while the input/head projections use each video run's chunk sequence.
void CardRun::warm_step_gemms() {
    if (!real_ || !rd) return;
    const Shapes &S = s();
    const RealCase &rc = *sh->rc;
    const RealWeights &w = *sh->real_w;
    const int tpc = S.tpc[c], t0 = S.t0[c], chunk = cfg().chunk;
    std::vector<int> ms;
    auto add_m = [&](int m) {
        if (m > 0 && std::find(ms.begin(), ms.end(), m) == ms.end()) ms.push_back(m);
    };
    for (int row = 0; row < tpc; row += chunk) add_m(std::min(chunk, tpc - row));
    for (int m : ms) {
        gemm_.prepare(m, S.d, S.qkv_n, -1, w.hrep[0]);
        gemm_.prepare(m, S.d, S.ff_n, -1, w.hrep[2]);
        gemm_.prepare(m, S.F, S.d, -1, w.hrep[3]);
    }
    // out_proj is one GEMM over the whole card's rows.
    gemm_.prepare(tpc, S.di, S.d, -1, w.hrep[1]);
    for (const auto &run : rc.video_runs) {
        const int lo = std::max(run.lo, t0);
        const int hi = std::min(run.hi, t0 + tpc);
        if (lo >= hi) continue;
        for (int row = 0; row < hi - lo; row += chunk) {
            const int m = std::min(chunk, hi - lo - row);
            // real_pack_inputs: x_vid [m,96] x proj_in_w -> [m,d]
            gemm_.prepare_plain(m, 96, S.d, 0, 0, 0);
            // real_heads: proj_c [m,d] x proj_out_w -> [m,96]
            gemm_.prepare_plain(m, S.d, 96, 0, 0, 0);
        }
    }
    for (const auto &run : rc.audio_runs) {
        const int lo = std::max(run.lo, t0);
        const int hi = std::min(run.hi, t0 + tpc);
        if (lo >= hi) continue;
        gemm_.prepare_plain(hi - lo, 32, S.d, 0, 0, 0);
        if (getenv("RT_AUDIO_HEAD_GPU"))
            gemm_.prepare_plain(hi - lo, S.d, 32, 0, 0, 0);
    }
    if (sh->lora && sh->lora->strength != 0.0f) {
        // LoRA side branches use the same base chunks plus the out_proj/full
        // and refiner rows; subchunk M values are shared by all targets.
        std::vector<int> lm;
        auto add_lm = [&](int m) {
            for (int r = 0; r < m; r += lora_chunk_) {
                const int s = std::min(lora_chunk_, m - r);
                if (s > 0 && std::find(lm.begin(), lm.end(), s) == lm.end()) lm.push_back(s);
            }
        };
        for (int m : ms) add_lm(m);
        add_lm(tpc);
        add_lm(rc.n_text);
        const bool f32 = sh->lora->compute == H3LoraCompute::F32;
        const int adt = f32 ? 0 : 1;
        const int cdt = f32 ? 0 : 1;
        for (const auto &mod : sh->lora->modules) {
            if (mod.slot < 0) continue;
            for (int m : lm) {
                gemm_.prepare_plain(m, mod.in, mod.rank, adt, adt, cdt, 1);
                gemm_.prepare_plain(m, mod.rank, mod.out_rows, adt, adt, 0, 1);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// the packed input of one step
// ---------------------------------------------------------------------------
void CardRun::real_pack_inputs(const RealCase &rc) {
    const Shapes &S = s();
    const int tpc = S.tpc[c], t0 = S.t0[c];
    const int chunk = cfg().chunk;
    double ta = now_ms();

    if (c == 0 && t0 < rc.n_text) {
        const int n = std::min(rc.n_text - t0, tpc);
        copy_d2d(*card, x_.p, rd->text_emb.p, size_t(n) * S.d * 2);
    }
    for (const auto &run : rc.video_runs) {
        const int lo = std::max(run.lo, t0);
        const int hi = std::min(run.hi, t0 + tpc);
        if (lo >= hi) continue;
        const int vbase = run.row + (lo - run.lo);
        for (int row = 0; row < hi - lo; row += chunk) {
            const int m = std::min(chunk, hi - lo - row);
            gemm_.run_plain(rd->x_vid.as<uint8_t>() + size_t(vbase + row) * 96 * 4, rd->proj_in_w.p,
                    rd->proj_c.p, m, 96, S.d, 0, 0, 0);
            const size_t n = size_t(m) * S.d;
            kbias_.group_size(256);
            kbias_.arg_ptr(0, rd->proj_c.p);
            kbias_.arg_ptr(1, rd->proj_in_b.p);
            kbias_.arg_ptr(2, (void *)(x_.as<uint8_t>() + size_t(lo + row - t0) * S.d * 2));
            kbias_.arg_u32(3, (uint32_t)n);
            kbias_.arg_i32(4, S.d);
            launch(*card, kbias_, (uint32_t)((n / 8 + 255) / 256));
            submit_wait(*card);
        }
    }
    for (const auto &run : rc.audio_runs) {
        const int lo = std::max(run.lo, t0);
        const int hi = std::min(run.hi, t0 + tpc);
        if (lo >= hi) continue;
        const int abase = run.row + (lo - run.lo);
        const int m = hi - lo;
        gemm_.run_plain(rd->a_aud.as<uint8_t>() + size_t(abase) * 32 * 4,
                rd->aproj_in_w.p, rd->proj_c.p, m, 32, S.d, 0, 0, 0);
        const size_t n = size_t(m) * S.d;
        kbias_.group_size(256);
        kbias_.arg_ptr(0, rd->proj_c.p);
        kbias_.arg_ptr(1, rd->aproj_in_b.p);
        kbias_.arg_ptr(2, (void *)(x_.as<uint8_t>() + size_t(lo - t0) * S.d * 2));
        kbias_.arg_u32(3, (uint32_t)n);
        kbias_.arg_i32(4, S.d);
        launch(*card, kbias_, (uint32_t)((n / 8 + 255) / 256));
        submit_wait(*card);
    }
    {
        const int first = rd->S_real - t0;
        if (first < tpc) {
            const int fr = std::max(0, first);
            const size_t n = size_t(tpc - fr) * S.d;
            kzero_.group_size(256);
            kzero_.arg_ptr(0, (void *)(x_.as<uint8_t>() + size_t(fr) * S.d * 2));
            kzero_.arg_u32(1, (uint32_t)n);
            launch(*card, kzero_, (uint32_t)((n + 8 * 255) / (8 * 256)));
            submit_wait(*card);
        }
    }
    if (getenv("RT_TRACE")) logf("[c%d] pack_inputs %.2f ms", c, now_ms() - ta);
    dbgbf("h_in", x_.p, 4096);
    real_dump_rows("h_rows", x_.p, real_dump_row() - t0, 64, S.d);
}

// ---------------------------------------------------------------------------
// output heads
// ---------------------------------------------------------------------------
// The output-head norm (`rms_ada_rows`) and the f32 cast that reads it are two
// dispatches on one command list, and this driver does not order them (see
// README "Two Level Zero details").  RT_HEAD_NORM_BARRIER=0 drops the barrier
// for A/B measurement only: it restores the P=1 tail-chunk defect.

static bool head_norm_barrier() {
    static int m = -1;
    if (m < 0) {
        const char *e = std::getenv("RT_HEAD_NORM_BARRIER");
        m = e ? std::atoi(e) : 1;
    }
    return m != 0;
}

void CardRun::real_heads() {
    const Shapes &S = s();
    const int tpc = S.tpc[c], t0 = S.t0[c], chunk = cfg().chunk, d = S.d;
    double t0ms = now_ms();
    std::fill(rd->v_host.begin(), rd->v_host.end(), 0.0f);
    std::fill(rd->a_host.begin(), rd->a_host.end(), 0.0f);
    const RealCase &rc = *sh->rc;
    Kernel &krms = (adaln_vec_enabled() || sh->real_gpu_decode) ? krms_v_ : krms_r_;

    auto norm_out = [&](int lo, int rows) {
        krms.group_size(256);
        krms.arg_ptr(0, (void *)(x_.as<uint8_t>() + size_t(lo - t0) * d * 2));
        krms.arg_ptr(1, (void *)(rd->norm_tab.as<float>() + size_t(9) * d));
        krms.arg_ptr(2, rd->norm_tab.p);
        krms.arg_ptr(3, (void *)(rd->ts_idx.as<int16_t>() + (lo - t0)));
        krms.arg_ptr(4, o_tok_.p);
        krms.arg_i32(5, d);
        krms.arg_f32(6, 1e-5f);
        launch(*card, krms, (uint32_t)rows);
        // The f32 cast reads what rms_ada_rows just wrote.  Two dispatches on one
        // Level Zero command list are NOT ordered against each other on Xe-HPG
        // (see README "Two Level Zero details"): without this barrier the cast
        // workgroups start while the norm workgroups are still writing, and
        // `rows` small enough to fit one wave makes them start together, so the
        // cast converts the PREVIOUS chunk's o_tok_ rows.  That is the P=1
        // tail-chunk defect (112 rows == the previous chunk) and the 1-in-20
        // audio-head flake; see REAL_INPUT.md.
        if (head_norm_barrier()) dev_barrier(*card);
        const size_t n = size_t(rows) * d;
        kb2f_.group_size(256);
        kb2f_.arg_ptr(0, o_tok_.p);
        kb2f_.arg_ptr(1, rd->proj_c.p);
        kb2f_.arg_u32(2, (uint32_t)n);
        launch(*card, kb2f_, (uint32_t)((n + 255) / 256));
        submit_wait(*card);
    };

    for (const auto &run : rc.video_runs) {
        const int lo = std::max(run.lo, t0);
        const int hi = std::min(run.hi, t0 + tpc);
        if (lo >= hi) continue;
        const int vbase = run.row + (lo - run.lo);
        for (int row = 0; row < hi - lo; row += chunk) {
            const int m = std::min(chunk, hi - lo - row);
            norm_out(lo + row, m);
            if (row == 0 && c == 0 && getenv("RT_DUMP_REAL")) {
                Buf hb;
                hb.host_alloc(*sh->z, size_t(m) * d * 2, "hdr_dump");
                copy_d2h(*card, hb.p, o_tok_.p, size_t(m) * d * 2);
                submit_wait(*card);
                std::string pth = fmt("%s/head_norm_c%d.bin", getenv("RT_DUMP_REAL"), c);
                FILE *f = std::fopen(pth.c_str(), "wb");
                if (f) { std::fwrite(hb.p, 1, size_t(m) * d * 2, f); std::fclose(f); }
                Buf fb;
                fb.host_alloc(*sh->z, size_t(m) * d * 4, "hdr_dump32");
                copy_d2h(*card, fb.p, rd->proj_c.p, size_t(m) * d * 4);
                submit_wait(*card);
                pth = fmt("%s/head_cast_c%d.bin", getenv("RT_DUMP_REAL"), c);
                f = std::fopen(pth.c_str(), "wb");
                if (f) { std::fwrite(fb.p, 1, size_t(m) * d * 4, f); std::fclose(f); }
                logf("[c%d] head dumps written (m=%d), norm[0..3] %g %g %g %g", c, m,
                        hb.as<uint16_t>()[0], hb.as<uint16_t>()[1], hb.as<uint16_t>()[2],
                        hb.as<uint16_t>()[3]);
            }
            gemm_.run_plain(rd->proj_c.p, rd->proj_out_w.p, rd->head_c.p, m, d, 96, 0, 0, 0);
            if (row == 0 && c == 0 && getenv("RT_DUMP_REAL")) {
                Buf hb;
                hb.host_alloc(*sh->z, size_t(m) * 96 * 4, "hdr_dump3");
                copy_d2h(*card, hb.p, rd->head_c.p, size_t(m) * 96 * 4);
                submit_wait(*card);
                std::string pth = fmt("%s/head_out_c%d.bin", getenv("RT_DUMP_REAL"), c);
                FILE *f = std::fopen(pth.c_str(), "wb");
                if (f) { std::fwrite(hb.p, 1, size_t(m) * 96 * 4, f); std::fclose(f); }
                logf("[c%d] head gemm out[0][0..3] %g %g %g %g", c, hb.as<float>()[0],
                        hb.as<float>()[1], hb.as<float>()[2], hb.as<float>()[3]);
            }
            copy_d2h(*card, rd->v_host.data() + size_t(vbase + row) * 96, rd->head_c.p,
                    size_t(m) * 96 * 4);
            submit_wait(*card);
        }
    }
    // RT_AUDIO_HEAD_GPU=1 computes the audio head on the card.  It used to show
    // an intermittent wrong row; that was the 640-row norm/cast pair above
    // (REAL_INPUT.md, "Interlude: the last head chunk"), not the matmul, and both
    // arms are bit-reproducible and bitwise equal to P=3 now.
    if (getenv("RT_AUDIO_HEAD_GPU")) {
        for (const auto &run : sh->rc->audio_runs) {
            const int lo = std::max(run.lo, t0);
            const int hi = std::min(run.hi, t0 + tpc);
            if (lo >= hi) continue;
            const int m = hi - lo;
            const int abase = run.row + (lo - run.lo);
            norm_out(lo, m);
            gemm_.run_plain(rd->proj_c.p, rd->aproj_out_w.p, rd->head_c.p, m, d, 32, 0, 0, 0);
            copy_d2h(*card, rd->a_host.data() + size_t(abase) * 32, rd->head_c.p,
                    size_t(m) * 32 * 4);
            submit_wait(*card);
        }
        if (getenv("RT_TRACE")) logf("[c%d] audio head (gpu) %.1f ms", c, now_ms() - t0ms);
    } else
    // The audio head runs on the host: 640 x 5376 x 32 is 113 MMAC (tens of ms),
    // and the reference's audio_proj_out is float32, so an f32 accumulate here
    // matches the reference dtype exactly.  The GPU arm agrees to 2e-4 and, with
    // the norm barrier above, is bitwise identical to P=3 as well.
    {
        const RealCase &rc2 = *sh->rc;
        for (const auto &run : rc2.audio_runs) {
            const int lo = std::max(run.lo, t0);
            const int hi = std::min(run.hi, t0 + tpc);
            if (lo >= hi) continue;
            const int m = hi - lo;
            const int abase = run.row + (lo - run.lo);
            Buf hb;
            hb.host_alloc(*sh->z, size_t(m) * d * 2, "audio_x");
            copy_d2h(*card, hb.p, (const uint8_t *)x_.p + size_t(lo - t0) * d * 2,
                    size_t(m) * d * 2);
            submit_wait(*card);
            const uint16_t *xb = hb.as<uint16_t>();
            const float *nt = sh->real_ntab;
            const RealWeights &w = *sh->real_w;
            const float *W = w.aproj_out_w.data();     // f32 [d][32]
            std::vector<float> nrm(static_cast<size_t>(d));
            double ss = 0;
            for (int r = 0; r < m; ++r) {
                const int ix = rc2.ts_idx[size_t(lo + r)];
                const float *A = nt + size_t(9) * d + size_t(ix) * d;
                const float *B = nt + size_t(ix) * d;
                ss = 0;
                for (int j = 0; j < d; ++j) {
                    const float v = st_bf16_to_f32(xb[size_t(r) * d + j]);
                    nrm[size_t(j)] = v;
                    ss += double(v) * v;
                }
                const double inv = 1.0 / std::sqrt(ss / d + 1e-5);
                for (int j = 0; j < d; ++j) {
                    const float t = float(double(nrm[size_t(j)]) * inv * A[j] + B[j]);
                    // the reference casts the modulated norm to bf16 before the head
                    nrm[size_t(j)] = st_bf16_to_f32(rn_bf16_host(t));
                }
                for (int n = 0; n < 32; ++n) {
                    double acc = 0;
                    for (int j = 0; j < d; ++j) acc += double(nrm[size_t(j)]) * double(W[size_t(j) * 32 + n]);
                    rd->a_host[size_t(abase + r) * 32 + n] = float(acc);
                }
            }
            if (getenv("RT_TRACE")) logf("[c%d] audio head (host) %.1f ms", c, now_ms() - t0ms);
        }
    }
    if (getenv("RT_TRACE")) logf("[c%d] heads %.2f ms", c, now_ms() - t0ms);
}

void CardRun::real_read(std::vector<float> &v, std::vector<float> &a) {
    v = rd->v_host;
    a = rd->a_host;
}

// ---------------------------------------------------------------------------
// the token refiner (text stream, card 0 only)
// ---------------------------------------------------------------------------
void CardRun::real_pack_heads(const std::vector<int> &heads) {
    const Shapes &S = s();
    const int tpc = S.tpc[c];
    const size_t q_words = size_t(tpc / 64) * 4096;
    const size_t k_words = size_t(tpc / 32) * 2048;
    for (size_t hl = 0; hl < heads.size(); ++hl) {
        const int h = heads[hl];
        uint8_t *qb = q_planes_.as<uint8_t>() + hl * S.q_plane;
        uint8_t *kb = k_planes_.as<uint8_t>() + hl * S.kv_plane;
        uint8_t *vb = v_planes_.as<uint8_t>() + hl * S.kv_plane;
        kq_.group_size(256);
        kq_.arg_ptr(0, qkv_.p);
        kq_.arg_i32(1, S.qkv_n);
        kq_.arg_i32(2, h * S.dh);
        kq_.arg_ptr(3, qb);
        kq_.arg_i32(4, 0);
        kq_.arg_u32(5, (uint32_t)q_words);
        launch(*card, kq_, (uint32_t)((q_words + 255) / 256));
        kk_.group_size(256);
        kk_.arg_ptr(0, qkv_.p);
        kk_.arg_i32(1, S.qkv_n);
        kk_.arg_i32(2, S.di + h * S.dh);
        kk_.arg_ptr(3, kb);
        kk_.arg_i32(4, 0);
        kk_.arg_u32(5, (uint32_t)k_words);
        launch(*card, kk_, (uint32_t)((k_words + 255) / 256));
        kv_.group_size(256);
        kv_.arg_ptr(0, qkv_.p);
        kv_.arg_i32(1, S.qkv_n);
        kv_.arg_i32(2, 2 * S.di + h * S.dh);
        kv_.arg_ptr(3, vb);
        kv_.arg_i32(4, 0);
        kv_.arg_u32(5, (uint32_t)k_words);
        launch(*card, kv_, (uint32_t)((k_words + 255) / 256));
    }
    submit_wait(*card);
}

void CardRun::real_refiner_attn(int blocks, int tiles, int pad_keys) {
    const Shapes &S = s();
    const int segs = cfg().attn_segments;
    const int seg_tiles = tiles / segs;
    const int nchunk = S.heads_c[c];
    for (int h0 = 0; h0 < S.H; h0 += nchunk) {
        const int nh = std::min(nchunk, S.H - h0);
        std::vector<int> heads;
        for (int i = 0; i < nh; ++i) heads.push_back(h0 + i);
        real_pack_heads(heads);
        for (int hl = 0; hl < nh; ++hl) {
            AttnHead h;
            h.q = q_planes_.as<uint8_t>() + size_t(hl) * S.q_plane;
            h.k = k_planes_.as<uint8_t>() + size_t(hl) * S.kv_plane;
            h.v = v_planes_.as<uint8_t>() + size_t(hl) * S.kv_plane;
            h.o = o_planes_.as<uint8_t>() + size_t(hl) * S.o_plane;
            h.state = attn_state_.as<uint8_t>() + size_t(hl & 1) * segs * S.attn_state;
            h.ml = attn_ml_.as<uint8_t>() + size_t(hl & 1) * segs * S.attn_ml;
            h.den = attn_den_.as<uint8_t>() + size_t(hl & 1) * segs * S.attn_den;
            for (int seg = 0; seg < segs; ++seg)
                attn_.split_partial(*card, h, blocks, seg_tiles, seg * seg_tiles, seg);
            dev_barrier(*card);
            attn_.split_combine(*card, h, blocks, segs, (uint32_t)pad_keys);
            dev_barrier(*card);
            const int g = heads[size_t(hl)];
            copy_d2d(*card, o_recv_.as<uint8_t>() + size_t(g) * S.tpc[c] * S.dh * 2, h.o,
                    size_t(S.tpc[c]) * 256);
        }
        submit_wait(*card);
    }
    kunshard_.group_size(128);
    kunshard_.arg_ptr(0, o_recv_.p);
    kunshard_.arg_ptr(1, o_tok_.p);
    kunshard_.arg_i32(2, S.tpc[c]);
    kunshard_.arg_i32(3, S.H);
    kunshard_.arg_i32(4, S.dh);
    launch(*card, kunshard_, (uint32_t)((S.di / 8 + 127) / 128), (uint32_t)2048);
    submit_wait(*card);
}

// One refiner block: plain pre-norm attention + SwiGLU, no AdaLN and no RoPE,
// over the 1935-row text document (padded to 2048 rows for the kernel).
void CardRun::real_refiner_block(const RealWeights &w, int which) {
    const Shapes &S = s();
    const int d = S.d;
    lora_slot_ = rdims_.layers + which;
    lora_refiner_ = true;
    lora_fetch_slot(lora_slot_);
    int nrows = sh->rc->n_text;
    if (getenv("RT_TEXT_ROWS")) nrows = std::min(nrows, std::atoi(getenv("RT_TEXT_ROWS")));
    const int blocks = 2048 / 64, tiles = 2048 / 32;
    const int pad = 2048 - nrows;
    const std::string p = "token_refiner.refiner_blocks." + std::to_string(which) + ".";
    std::string err;

    // The block's four streams are the same shapes as a transformer block, but
    // the encoder produces host memory and w_scratch_ is a device buffer: stage
    // the block through a pageable host copy, then H2D it.
    std::vector<uint8_t> host(size_t(S.w_layer));
    EncodeStats st;
    real_encode_refiner(host.data(), S, *sh->wlayout, which, w, 8, st);
    {
        uint8_t *dst = w_active().as<uint8_t>();
        const size_t off[4] = {sh->wlayout->off_qkv, sh->wlayout->off_out, sh->wlayout->off_ff,
                sh->wlayout->off_down};
        const size_t len[4] = {S.w_qkv, S.w_out, S.w_ff, S.w_down};
        for (int i = 0; i < 4; ++i)
            copy_h2d(*card, dst + off[i], host.data() + off[i], len[i]);
        submit_wait(*card);
    }
    host.clear();
    host.shrink_to_fit();

    // modulation tables collapsed to identity: a = norm weight, b = 0, gate = 1
    std::vector<float> n1, n2, qkf, kkf;
    {
        const StTensor *a = w.get(p + "norm1.weight");
        const StTensor *b = w.get(p + "norm2.weight");
        const StTensor *c1 = w.get(p + "attn.norm_q.weight");
        const StTensor *c2 = w.get(p + "attn.norm_k.weight");
        if (!a || !b || !c1 || !c2) die("refiner %d: missing norms", which);
        if (!st_to_f32(*a, n1, err) || !st_to_f32(*b, n2, err) || !st_to_f32(*c1, qkf, err) ||
            !st_to_f32(*c2, kkf, err))
            die("refiner: %s", err.c_str());
    }
    float *tab = rd->htab.as<float>();
    std::vector<float> zero(size_t(d), 0.0f), one(size_t(d), 1.0f);
    std::memcpy(tab + 0 * d, zero.data(), size_t(d) * 4);   // b_msa
    std::memcpy(tab + 1 * d, n1.data(), size_t(d) * 4);     // a_msa
    std::memcpy(tab + 2 * d, one.data(), size_t(d) * 4);    // gate_msa
    std::memcpy(tab + 3 * d, zero.data(), size_t(d) * 4);   // b_mlp
    std::memcpy(tab + 4 * d, n2.data(), size_t(d) * 4);     // a_mlp
    std::memcpy(tab + 5 * d, one.data(), size_t(d) * 4);    // gate_mlp
    float *tab6 = rd->ada_tab.as<float>();
    for (int k = 0; k < 6; ++k)
        copy_h2d(*card, (void *)(tab6 + size_t(k) * rd->TR * d), tab + size_t(k) * d, size_t(d) * 4);
    std::vector<float> qkw2(size_t(2) * S.dh);
    std::memcpy(qkw2.data(), qkf.data(), size_t(S.dh) * 4);
    std::memcpy(qkw2.data() + S.dh, kkf.data(), size_t(S.dh) * 4);
    copy_h2d(*card, rd->ref_qkw.p, qkw2.data(), qkw2.size() * 4);
    submit_wait(*card);

    // h = h + attn(norm1(h))
    real_dump_rows(fmt("text_b%d_idx", which).c_str(), rd->ada_idx.p, 0, 128, 1);
    real_norm_ada(o_tok_, x_, 0);
    dbgbf("ref_x_in", x_.p, 4096);
    dbgbf("ref_n1", o_tok_.p, 4096);
    gemm_.run(o_tok_.p, w_active().as<uint8_t>() + sh->wlayout->off_qkv, qkv_.p, nrows, d, S.qkv_n,
            0, w.hrep[0]);
    lora_apply(H3LoraTargetKind::RefinerQKV, o_tok_.p, nrows, qkv_.p, S.qkv_n, true);
    real_dump_rows(fmt("text_b%d_n1", which).c_str(), o_tok_.p, 0, nrows, d);
    real_qk_rope(which, &rd->idrope_c, &rd->idrope_s, rd->ref_qkw.as<float>(), 0);
    real_dump_rows(fmt("text_b%d_qkv", which).c_str(), qkv_.p, 0, nrows, S.qkv_n);
    {
        const size_t n = size_t(2048 - nrows) * S.qkv_n;
        kzero_.group_size(256);
        kzero_.arg_ptr(0, (void *)(qkv_.as<uint8_t>() + size_t(nrows) * S.qkv_n * 2));
        kzero_.arg_u32(1, (uint32_t)n);
        launch(*card, kzero_, (uint32_t)((n + 8 * 255) / (8 * 256)));
        submit_wait(*card);
    }
    real_refiner_attn(blocks, tiles, pad);
    real_dump_rows(fmt("text_b%d_attn", which).c_str(), o_tok_.p, 0, nrows, S.di);
    gemm_.run(o_tok_.p, w_active().as<uint8_t>() + sh->wlayout->off_out, y_.p, nrows, S.di, d, 0,
            w.hrep[1]);
    lora_apply(H3LoraTargetKind::RefinerAttnOut, o_tok_.p, nrows, y_.p, S.d, true);
    real_dump_rows(fmt("text_b%d_out", which).c_str(), y_.p, 0, nrows, d);
    real_res_gate(x_, y_, 0);
    real_dump_rows(fmt("text_b%d_res1", which).c_str(), x_.p, 0, nrows, d);
    // h = h + ff(norm2(h))
    real_norm_ada(o_tok_, x_, 1);
    ffn(o_tok_.p, o_tok_.p, nrows);   // writes into o_tok_ (bf16)
    real_dump_rows(fmt("text_b%d_ffn", which).c_str(), o_tok_.p, 0, nrows, d);
    real_res_gate(x_, o_tok_, 1);
}

// ---------------------------------------------------------------------------
// the AdaLN projection, once for the whole schedule
// ---------------------------------------------------------------------------
// `real_build_tables()` used to run this on the CPU once per step: T <= kAdalnMaxT
// timesteps x 50 layers x 96768 x 2688 MACs = 78 GFLOP and 26 GiB of checkpoint
// reads per step (2.2 s).  The weights are static and a 49-step schedule only has
// 98 distinct timesteps, so one batched GEMM per layer does the whole schedule:
//
//   C[adaln_n][slots] = W_l[adaln_n][temb_dim] * silu(temb)[slots][temb_dim]^T
//
// which is the orientation the checkpoint already stores W in (no 520 MB host
// transpose) and, unlike the cinfba kernel at small M, the plain oneDNN matmul
// writes every output row (test/adaln_gemm.cpp checks both numbers).
// Device buffers are reused (w_scratch_ is unused until the first fetch, and
// proj_c/ada_tab are per-step scratch), so this adds no device memory.
void CardRun::real_precompute_adaln(const RealWeights &w, RealAdaLN &pre) {
    const Shapes &S = s();
    const int d = S.d, K = S.temb_dim, n = S.adaln_n;
    const int slots = pre.slots;
    const size_t wbytes = size_t(n) * size_t(K) * 2;
    const int nthreads = std::max(1, (int)std::thread::hardware_concurrency() / 4);
    double t0 = now_ms();

    // silu(temb)^T [K][slots] (bf16): 527 KB, the GEMM's B operand
    std::vector<uint16_t> sbf;
    real_adaln_sbf(rdims_, slots, pre.ts, w, sbf);
    std::vector<uint16_t> xt(size_t(K) * slots);
    for (int t = 0; t < slots; ++t)
        for (int k = 0; k < K; ++k) xt[size_t(k) * slots + t] = sbf[size_t(t) * K + k];

    uint8_t *wdev = w_active().as<uint8_t>();          // >= adaln_n * temb_dim * 2
    float *cdev = rd->proj_c.as<float>();              // >= adaln_n * slots * 4
    uint16_t *xtdev = rd->ada_tab.as<uint16_t>();       // >= temb_dim * slots * 2
    if (wbytes > w_scratch_.bytes) die("adaln precompute: W staging too small");
    if (size_t(n) * size_t(slots) * 4 > rd->proj_c.bytes) die("adaln precompute: C staging too small");
    if (xt.size() * 2 > rd->ada_tab.bytes) die("adaln precompute: X staging too small");
    copy_h2d(*card, xtdev, xt.data(), xt.size() * 2);
    submit_wait(*card);

    Buf hc;
    hc.host_alloc(*sh->z, size_t(n) * size_t(slots) * 4, "adaln_out");
    // Two pinned staging buffers: the read of layer l+1 runs on a worker thread
    // while layer l streams to the card and computes.  The read is the floor here
    // (26 GB of cold checkpoint at ~2.2 GB/s), so overlapping the 53 ms H2D and the
    // GEMM behind it is what keeps the pass at the disk's rate.
    Buf hw[2];
    for (auto &b : hw) b.host_alloc(*sh->z, wbytes, "adaln_w");
    auto weight_name = [](int l) {
        return "transformer_blocks." + std::to_string(l) + ".adaln_proj.linear.weight";
    };
    auto read_layer = [&](int l, void *dst) {
        if (!w.read_tensor(weight_name(l), dst)) die("adaln precompute: cannot read layer %d", l);
    };
    // readahead hint for the next few layers (measured: no gain under the memory
    // pressure of a full run, kept because it is free and helps a cold box)
    const int ahead = 4;
    for (int l = 0; l < std::min(ahead, pre.layers); ++l) w.prefetch_tensor(weight_name(l));
    double t_copy = 0, t_gemm = 0, t_fold = 0, t_read = 0, t_up = 0, t_down = 0;
    read_layer(0, hw[0].p);
    for (int l = 0; l < pre.layers; ++l) {
        std::thread reader;
        if (l + 1 < pre.layers) {
            const double ts = now_ms();
            reader = std::thread([&, l] {
                read_layer(l + 1, hw[(l + 1) & 1].p);
                t_read += now_ms() - ts;   // contended, so a lower bound on its share
            });
        }
        const double tc = now_ms();
        copy_h2d(*card, wdev, hw[l & 1].p, wbytes);
        submit_wait(*card);
        const double tu = now_ms();
        t_up += tu - tc;
        gemm_.run_plain(wdev, xtdev, cdev, n, K, slots, 1, 1, 0);   // bf16 x bf16 -> f32
        copy_d2h(*card, hc.p, cdev, size_t(n) * size_t(slots) * 4);
        submit_wait(*card);
        t_down += now_ms() - tu;
        if (reader.joinable()) reader.join();
        if (l + ahead < pre.layers) w.prefetch_tensor(weight_name(l + ahead));
        const double tf = now_ms();
        real_adaln_fold(rdims_, l, slots, hc.as<float>(), w.adaln_bias.data() + size_t(l) * n, pre,
                nthreads);
        t_fold += now_ms() - tf;
        t_copy += now_ms() - tc;
        if (getenv("RT_TRACE") && (l % 10 == 9 || l + 1 == pre.layers))
            logf("card %d: AdaLN precompute %d/%d layers, %.1f s (%.2f GiB of tables)", c, l + 1,
                    pre.layers, (now_ms() - t0) / 1e3, pre.bytes() / 1073741824.0);
    }
    if (getenv("RT_TRACE"))
        logf("[c%d] AdaLN precompute split: read (worker) %.2f s, h2d %.2f s, gemm %.2f s, "
             "d2h %.2f s, fold %.2f s", c, t_read / 1e3, t_up / 1e3, t_gemm / 1e3, t_down / 1e3,
                t_fold / 1e3);
    logf("card %d: AdaLN precompute %.1f s for %d layers x %d timesteps, %.2f GiB of tables", c,
            (now_ms() - t0) / 1e3, pre.layers, slots, pre.bytes() / 1073741824.0);
    (void)t_copy;
    (void)d;
}

// TODO_13: encode the precomputed bf16 cache to cinfba on this card.  H is
// selected on the host (0.08 s for 97 slots); the per-record bit packing and
// sidecar allocation run on the GPU.  The layer bf16 blocks are uploaded one at
// a time, so the device only needs one layer's bf16 + compressed records.
void CardRun::real_adaln_encode_gpu(RealAdaLN &pre, int nthreads) {
    const int D = pre.d, R = D / 8;
    const size_t nrows_layer = size_t(pre.slots) * 18;
    const size_t layer_values = nrows_layer * size_t(D);
    const size_t layer_rec_words = nrows_layer * size_t(R) * 3;
    if (pre.tab.size() != size_t(pre.layers) * layer_values)
        die("AdaLN GPU encode: bf16 table has the wrong size");
    const double t0 = now_sec();
    std::vector<uint8_t> hrow;
    std::vector<uint32_t> row_esc;
    uint64_t nesc = 0;
    real_adaln_select_h(pre, nthreads, hrow, row_esc, nesc);
    const double t_pick = now_sec();
    pre.hrow.swap(hrow);
    if (nesc > 0xFFFFFFFFu) die("AdaLN GPU encode: too many escapes");
    const double t_setup0 = now_sec();
    Ze &z = *sh->z;
    Buf tab_d, h_d, rec_d, side_d, cnt_d;
    tab_d.dev_alloc(z, card->dev, layer_values * 2, "ada_enc_tab");
    h_d.dev_alloc(z, card->dev, pre.hrow.size(), "ada_enc_h");
    rec_d.dev_alloc(z, card->dev, layer_rec_words * 4, "ada_enc_rec");
    side_d.dev_alloc(z, card->dev, std::max<size_t>(1, nesc) * 16, "ada_enc_side");
    cnt_d.dev_alloc(z, card->dev, 4, "ada_enc_cnt");
    Buf tab_h, rec_h, side_h;
    tab_h.host_alloc(z, layer_values * 2, "ada_enc_tab_h");
    rec_h.host_alloc(z, layer_rec_words * 4, "ada_enc_rec_h");
    side_h.host_alloc(z, std::max<size_t>(1, nesc) * 16, "ada_enc_side_h");
    copy_h2d(*card, h_d.p, pre.hrow.data(), pre.hrow.size());
    const uint32_t zero = 0;
    copy_h2d(*card, cnt_d.p, &zero, 4);
    submit_wait(*card);
    const double t_setup = now_sec();

    pre.rec.resize(size_t(pre.layers) * layer_rec_words);
    pre.side.resize(size_t(nesc) * 4);
    const double t_resize = now_sec();
    double t_up = 0, t_kern = 0, t_down = 0;
    for (int l = 0; l < pre.layers; ++l) {
        const uint16_t *src = pre.tab.data() + size_t(l) * layer_values;
        const double a = now_ms();
        std::memcpy(tab_h.p, src, layer_values * 2);
        copy_h2d(*card, tab_d.p, tab_h.p, layer_values * 2);
        submit_wait(*card);
        const double b = now_ms();
        t_up += b - a;
        ka_encode_.group_size(256);
        ka_encode_.arg_ptr(0, tab_d.p);
        ka_encode_.arg_ptr(1, h_d.p);
        ka_encode_.arg_ptr(2, rec_d.p);
        ka_encode_.arg_ptr(3, side_d.p);
        ka_encode_.arg_ptr(4, cnt_d.p);
        ka_encode_.arg_u32(5, uint32_t(nrows_layer));
        ka_encode_.arg_u32(6, uint32_t(R));
        ka_encode_.arg_i32(7, D);
        ka_encode_.arg_u32(8, uint32_t(size_t(l) * nrows_layer));
        ka_encode_.arg_u32(9, uint32_t(nesc));
        launch(*card, ka_encode_, uint32_t((nrows_layer * size_t(R) + 255) / 256));
        submit_wait(*card);
        const double c = now_ms();
        t_kern += c - b;
        copy_d2h(*card, rec_h.p, rec_d.p, layer_rec_words * 4);
        submit_wait(*card);
        std::memcpy(pre.rec.data() + size_t(l) * layer_rec_words, rec_h.p, layer_rec_words * 4);
        const double d = now_ms();
        t_down += d - c;
    }
    uint32_t nesc_gpu = 0;
    copy_d2h(*card, &nesc_gpu, cnt_d.p, 4);
    submit_wait(*card);
    if (nesc_gpu != nesc)
        die("AdaLN GPU encode: escapes %u != host selection %llu", nesc_gpu,
                (unsigned long long)nesc);
    if (nesc) {
        copy_d2h(*card, side_h.p, side_d.p, size_t(nesc) * 16);
        submit_wait(*card);
        std::memcpy(pre.side.data(), side_h.p, size_t(nesc) * 16);
    }
    const double t_free0 = now_sec();
    pre.cinfba = true;
    pre.tab.clear();
    pre.tab.shrink_to_fit();
    const double t_free = now_sec();
    int hmin = 255, hmax = 0;
    for (uint8_t H : pre.hrow) {
        hmin = std::min(hmin, int(H));
        hmax = std::max(hmax, int(H));
    }
    const double total = now_sec() - t0;
    const size_t nrec = size_t(pre.layers) * nrows_layer * size_t(R);
    logf("real: AdaLN GPU encode: %zu records, %llu escapes (%.4f%%), %zu H rows (H %d..%d), "
         "%zu B; H-select %.2f s, setup %.2f s, resize %.2f s, upload %.2f s, kernel %.2f s, "
         "download %.2f s, free %.2f s, total %.2f s",
            nrec, (unsigned long long)nesc, 100.0 * double(nesc) / double(nrec), pre.hrow.size(),
            hmin, hmax, pre.bytes(), t_pick - t0, t_setup - t_setup0, t_resize - t_setup,
            t_up / 1e3, t_kern / 1e3, t_down / 1e3, t_free - t_free0, total);
}

void CardRun::real_text_emb(const RealWeights &w, const std::vector<float> &prompt, int n_text) {
    if (c != 0) return;
    const Shapes &S = s();
    const int d = S.d, td = rdims_.text_dim;
    // RT_TEXT_ROWS truncates the refiner document: the attention is the only
    // stage that couples rows, so a 128-row document is enough to check the whole
    // refiner against numpy (tools/real_ref_text.py)
    if (getenv("RT_TEXT_ROWS")) n_text = std::min(n_text, std::atoi(getenv("RT_TEXT_ROWS")));
    double t0 = now_ms();
    // prompt embeds as bf16 (the checkpoint dtype of context_embedder)
    std::vector<uint16_t> pb(prompt.size());
    for (size_t i = 0; i < pb.size(); ++i) pb[i] = rn_bf16(prompt[i]);
    copy_h2d(*card, rd->prompt.p, pb.data(), pb.size() * 2);
    // NOTE: the staging vector must outlive the submit_wait - a copy_h2d is an
    // asynchronous DMA from host memory, and freeing the source before the
    // command list runs makes the device read recycled heap memory.
    std::vector<int16_t> zeros_idx(size_t(S.tpc[c]), 0);
    copy_h2d(*card, rd->ada_idx.p, zeros_idx.data(), zeros_idx.size() * 2);
    submit_wait(*card);
    logf("[c%d] text: prompt uploaded (%.1f MB)", c, pb.size() * 2 / 1e6);
    // context_embedder as a cinfba stream: the plain oneDNN bf16 matmul is not
    // reproducible run to run (its kernel choice depends on buffer alignment, and
    // a 1-ulp flip then changes bf16 roundings), while the cinfba kernel is.
    // Encoded here, once, into a device buffer (55 MB bf16 -> 41 MB stream).
    if (rd->cemb_stream.bytes == 0) {
        const StTensor *t = w.get("context_embedder.weight");
        if (!t) die("context_embedder.weight");
        const int Kh = int(t->cols()), Nh = int(t->rows());
        EncodeStats st;
        std::vector<uint8_t> stream(size_t(Kh) * Nh * 3 / 2);
        encode_rows_public(stream.data(), (const uint16_t *)t->data, 0, Nh, Nh, Kh, 57, 8, st);
        rd->cemb_stream.dev_alloc(*sh->z, card->dev, stream.size(), "cemb_stream");
        copy_h2d(*card, rd->cemb_stream.p, stream.data(), stream.size());
        submit_wait(*card);
    }
    gemm_.run(rd->prompt.p, rd->cemb_stream.p, rd->proj_c.p, n_text, td, d, 1, 57);
    std::vector<float> cb(w.cemb_b.size());
    for (size_t i = 0; i < cb.size(); ++i) cb[i] = st_bf16_to_f32(w.cemb_b[i]);
    Buf cbf;
    cbf.host_alloc(*sh->z, cb.size() * 4, "cemb_b_f");
    std::memcpy(cbf.p, cb.data(), cb.size() * 4);
    Buf cbd;
    cbd.dev_alloc(*sh->z, card->dev, cb.size() * 4, "cemb_b_d");
    copy_h2d(*card, cbd.p, cbf.p, cbf.bytes);
    submit_wait(*card);
    {
        const size_t n = size_t(n_text) * d;
        kbias_.group_size(256);
        kbias_.arg_ptr(0, rd->proj_c.p);
        kbias_.arg_ptr(1, cbd.p);
        kbias_.arg_ptr(2, x_.p);
        kbias_.arg_u32(3, (uint32_t)n);
        kbias_.arg_i32(4, d);
        launch(*card, kbias_, (uint32_t)((n / 8 + 255) / 256));
        submit_wait(*card);
    }
    real_dump_rows("text_ce", x_.p, 0, n_text, d);
    // two refiner blocks
    real_refiner_block(w, 0);
    logf("[c%d] text: refiner block 0 done", c);
    real_refiner_block(w, 1);
    logf("[c%d] text: refiner block 1 done", c);
    // final_norm: rmsnorm * weight (no modulation)
    std::vector<float> fw(w.refiner_fnw.size());
    for (size_t i = 0; i < fw.size(); ++i) fw[i] = st_bf16_to_f32(w.refiner_fnw[i]);
    float *tab = rd->htab.as<float>();
    std::vector<float> zerof(size_t(d), 0.0f);
    std::memcpy(tab + 0 * d, zerof.data(), size_t(d) * 4);
    std::memcpy(tab + 1 * d, fw.data(), size_t(d) * 4);
    float *tab6 = rd->ada_tab.as<float>();
    for (int k = 0; k < 2; ++k)
        copy_h2d(*card, (void *)(tab6 + size_t(k) * rd->TR * d), tab + size_t(k) * d, size_t(d) * 4);
    submit_wait(*card);
    real_norm_ada(rd->text_emb, x_, 0);
    real_dump_rows("text_emb", rd->text_emb.p, 0, n_text, d);
    // the refiner's tables are done with; the step's own tables are uploaded by
    // real_begin_step() before the first block runs
    if (getenv("RT_TRACE")) logf("[c%d] text embeddings %.1f ms", c, now_ms() - t0);
}
