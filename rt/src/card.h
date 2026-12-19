// card.h -- per-card buffers, host-staged A2A layout, and the layer pipeline.
#pragma once

#include <atomic>
#include <mutex>
#include <string>
#include <vector>

#include "attn.h"
#include "gemm.h"
#include "l0.h"
#include "real.h"
#include "weights.h"

// Host-staged A2A: where each (source, destination, head) slice lives in the
// source's pinned buffer.  The sender packs the destination's Q/K/V plane
// slices on its own GPU, D2H's them, the receiver H2D's them into its planes.
struct A2A {
    size_t qkv_off[8][8][64] = {{0}};   // (src, dst, dst-local head) base
    size_t qkv_dbytes[8][8] = {{0}};    // bytes for one (src, dst) pair
    size_t qkv_bytes[8] = {0};
    size_t o_off[8][8][64] = {{0}};     // (src, dst, src-local head)
    size_t o_dbytes[8][8] = {{0}};
    size_t o_bytes[8] = {0};
    size_t max_bytes = 0;
};
A2A make_a2a(const Shapes &s);
size_t fixed_device_bytes(const Shapes &s, bool dst_bf16 = false, bool h3 = false);

// record of one op interval, per card
struct OpRec {
    const char *name;
    double start_ms;
    double end_ms;
};

struct Trace {
    std::vector<OpRec> ops;
    std::mutex mu;
    void add(const char *name, double t0, double t1) {
        std::lock_guard<std::mutex> l(mu);
        ops.push_back({name, t0, t1});
    }
};

// Reusable barrier for the two A2A rendezvous points.
struct Barrier {
    std::atomic<int> count{0};
    std::atomic<int> gen{0};
    void wait(int P) {
        if (P <= 1) return;
        int g = gen.load(std::memory_order_acquire);
        if (count.fetch_add(1) == P - 1) {
            count.store(0, std::memory_order_relaxed);
            gen.fetch_add(1, std::memory_order_release);
        } else {
            while (gen.load(std::memory_order_acquire) < g + 1) {
#if defined(__x86_64__)
                __builtin_ia32_pause();
#endif
            }
        }
    }
};

struct RealCase;
struct RealWeights;

struct Shared {
    Ze *z = nullptr;
    const float *real_tab = nullptr;   // [layers][6][9][d] host tables of this step
    const float *real_ntab = nullptr;  // [2][9][d] norm_out modulation
    // TODO_13 GPU decode-to-table: active-row cinfba package of this step.
    const uint32_t *real_pkg_rec = nullptr;  // [layers][6][TR][R][3]
    const uint8_t *real_pkg_h = nullptr;     // [layers][6][TR]
    const uint32_t *real_side = nullptr;     // global sidecar array
    const float *real_normw = nullptr;       // [layers][2][d] f32 norm weights
    size_t real_side_bytes = 0;
    int real_tr = 0;
    bool real_gpu_decode = false;
    bool gpu_decode_buffers = false;   // device package buffers were allocated
    const Config *cfg = nullptr;
    const Shapes *s = nullptr;
    Reservoir *w = nullptr;
    const RealCase *rc = nullptr;         // real mode only
    const RealWeights *real_w = nullptr;  // real mode only
    const A2A *a2a = nullptr;
    std::vector<Buf *> host_send;   // per card pinned staging
    const WLayout *wlayout = nullptr;
    Barrier *bar_qkv = nullptr;     // per A2A phase, per layer
    Barrier *bar_o = nullptr;
    Trace trace;
    std::atomic<int> failed{0};

    // QKV-only cinfba prototype: per-(layer, source, destination) sidecar count
    // published by the sender before the QKV rendezvous and read by the receiver
    // after it.  UINT32_MAX means that stream fell back to raw (uncompressed).
    // One slot per layer makes the handoff safe across steps; the barrier at the
    // start of the next layer serialises reuse.
    static constexpr int kQkvMetaLayers = 64;
    uint32_t qkv_meta[kQkvMetaLayers][8][8] = {};
};

// cumulative counters of one card
struct Counters {
    double fetch_ms = 0, stage_ms = 0, qkv_ms = 0, pack_ms = 0, d2h_ms = 0, wait_ms = 0;
    double ada_ms = 0, norm_ms = 0, res_ms = 0, qk_ms = 0;
    double h2d_ms = 0, attn_ms = 0, d2ho_ms = 0, waito_ms = 0, h2do_ms = 0;
    double out_ms = 0, ffn_ms = 0, total_ms = 0;
    double qkv_enc_ms = 0, qkv_dec_ms = 0;   // codec envelopes (inside d2h/h2d)
    size_t w_bytes = 0;      // host -> device weight bytes
    size_t a2a_tx = 0;       // device -> host (actual bytes)
    size_t a2a_rx = 0;       // host -> device (actual bytes)
    size_t qkv_tx_raw = 0, qkv_tx_payload = 0, qkv_tx_side = 0;
    size_t qkv_rx_raw = 0, qkv_rx_payload = 0, qkv_rx_side = 0;
    size_t qkv_esc = 0;          // escaped records (sender count)
    size_t qkv_raw_fallback = 0; // destination streams that fell back to raw
    int layers = 0;
};

class CardRun {
public:
    int c = 0;
    Card *card = nullptr;
    Shared *sh = nullptr;
    Counters cnt;

    void init(Shared &sh, int c);
    void warm_cache();
    void shutdown();
    void run(int steps, int layers, int warmup);
    // `rd` holds ~200 MB of device + pinned buffers per card; it used to be
    // leaked, i.e. still allocated when Ze::shutdown() destroyed the context
    // (~1 P=1 run in 10 then died in teardown).
    ~CardRun() { delete rd; }

    // diagnostics
    void upload_input();
    void download_output(std::vector<uint16_t> &out);
    void dump_planes(const std::string &dir, const char *tag);
    void dump_o(const std::string &dir);
    void dump_bf16(const std::string &path, const void *dev, size_t bytes);

    // ---- real-input (fl2va ladder) path ----
    struct RealDev {
        Buf ada_tab;      // [6][TR][d] f32 per-row modulation tables
        Buf ada_pkg;      // [layers][6][TR][R][3] compressed active rows
        Buf ada_pkg_h;    // [layers][6][TR] H per compressed row
        Buf ada_side;     // global cinfba sidecar array
        Buf ada_normw;    // [layers][2][d] f32 norm weights
        int ada_tr = 0;   // active rows per p in this step (T*3)
        Buf ada_idx;      // int16 [tpc] row -> table row (ts*3+tag)
        Buf ts_idx;       // int16 [tpc] row -> timestep row
        Buf norm_tab;     // [2][TT][d] f32 norm_out modulation
        Buf qkw_lay;      // f32 [L][2][dh]
        Buf temb;         // bf16 [TT][temb_dim]  (silu(temb))
        Buf adaln_out;    // f32 [TT][adaln_n]
        Buf normout_lin;  // bf16 [2d][temb_dim]
        Buf proj_in_w, proj_in_b, aproj_in_w, aproj_in_b;
        Buf proj_out_w, aproj_out_w;
        Buf proj_c;       // f32 [chunk][d] staging for the projections
        Buf head_c;       // f32 [chunk][96] output-head staging
        Buf x_vid;        // f32 [n_video][96]   the step's video rows
        Buf a_aud;        // f32 [n_audio][32]
        Buf hadaln, htab; // host staging
        Buf text_emb;     // bf16 [n_text][d]    (card 0)
        Buf cemb_w;       // bf16 [d][text_dim]  (card 0)
        Buf prompt;       // bf16 [n_text][text_dim] (card 0)
        Buf idrope_c, idrope_s;  // f32 [2048][96] identity rotary (refiner)
        Buf ref_idx;      // int16, all zeros (refiner)
        Buf ref_qkw;      // f32 [2][dh] the refiner block's qk-norm weights
        Buf cemb_stream;  // context_embedder as a 12-bit stream (deterministic GEMM)
        Buf sample_h;     // pinned host staging for the per-block checksum
        Buf qkv_hist;     // optional research: [step][layer][3][256+NH] u32
        std::vector<float> v_host, a_host;
        int TR = 0, TT = 0, blocks = 50, cur_layer = 0;
        int n_text = 0, n_cond = 0, n_audio = 0, n_video = 0;
        int audio_start = 0, video_start = 0, S_real = 0;
    };
    RealDev *rd = nullptr;
    bool real_ = false;
    RealDims rdims_;

    void real_init(const RealWeights &w, const RealCase &rc, int blocks);
    void real_begin_step(const RealCase &rc, int step);
    void real_normout_tab(const RealCase &rc, const RealWeights &w);
    void real_text_emb(const RealWeights &w, const std::vector<float> &prompt, int n_text);
    // One GPU pass over all layers' AdaLN projections, batched over the schedule's
    // distinct timesteps: C[adaln_n][slots] = W_l[adaln_n][temb_dim] * silu(temb)^T.
    // Fills `pre.tab` on the host (PERF_adaln_and_fetch.md, item 1).
    void real_precompute_adaln(const RealWeights &w, RealAdaLN &pre);
    // TODO_13: encode the bf16 cache to cinfba on this card (card 0).  H is
    // selected on the host; the per-record packing and sidecars run on the GPU.
    void real_adaln_encode_gpu(RealAdaLN &pre, int nthreads);
    void real_pack_inputs(const RealCase &rc);     // text/anchors/audio/video -> x_
    void real_run(int nblocks, double *stats = nullptr);   // stats: 4 doubles (sum, sumsq, absmax, n)
    // Build every oneDNN primitive a real step uses before step0: the first
    // GEMM of each shape pays a multi-second JIT/setup that would otherwise land
    // on step0 (pack 3.0 s + heads 0.7 s + first layer 0.3 s in TODO_16).
    void warm_step_gemms();
    void real_heads();
    void real_read(std::vector<float> &v, std::vector<float> &a);
    void real_sample_stats(double *st);   // per-block checksum of every 64th row
    // debug: dump `nrows` bf16 rows of a device buffer to $RT_DUMP_REAL/<name>_c<k>.bin
    void real_dump_rows(const char *name, const void *dev, int row0, int nrows, int cols);
    // optional research: write the QKV exponent/escape histograms collected by
    // RT_QKV_HIST into <dir>/qkv_hist_c<k>.npy and qkv_esc_c<k>.npy
    void write_qkv_hist(const std::string &dir);

    // op-level pieces, also used by main's --dump-planes diagnostics
    void pack_a2a();
    // `pad_keys` are the zeroed tail rows (real mode only): attn_combine
    // subtracts their exact softmax-denominator contribution.
    void attention(int pad_keys = 0, int blocks = 0, int tiles = 0);
    void fetch_weights(int l);
    void gemm_qkv(void *in = nullptr);
    void norm_ada(Buf &dst, Buf &src, int which);
    void res_gate(Buf &dst_res, Buf &delta, int which);
    void qk_norm_rope();
    void d2h_qkv(int layer = 0);
    void h2d_qkv(int layer = 0);

private:
    void real_qk_rope(int layer, Buf *rope_c, Buf *rope_s, const float *qkw, int t0);
    void real_zero_pad();
    // Research dump for INT8 QK experiments: packed bf16 attention planes after
    // h2d_qkv(layer) (and optionally the O planes after attention).
    void real_qk8_dump_qkv(int layer);
    void real_qk8_dump_o();
    void real_qk8_dump_file(const std::string &path, const void *dev, size_t bytes);
    void real_qk8_write_meta(int layer, bool with_o);
    void real_adaln(int l);
    void real_norm_ada(Buf &dst, Buf &src, int which);
    void real_res_gate(Buf &res, Buf &delta, int which);
    void real_layer(int l);
    void qkv_hist_layer(int l);
    uint32_t qkv_h(int layer, int tensor) const;
    void qkv_comp_send_dest(int layer, int d);
    void real_pack_heads(const std::vector<int> &heads);   // refiner: arbitrary head list
    void real_refiner_attn(int blocks, int tiles, int pad_keys);
    void real_refiner_block(const RealWeights &w, int which);

private:
    const Shapes &s() const { return *sh->s; }
    const Config &cfg() const { return *sh->cfg; }

    void alloc_bufs();
    void load_kernels();
    void layer(int l);
    void a2a_o();
    void o_d2h_head(int hl);
    bool o_overlap() const;
    void out_proj();
    void ffn(void *in = nullptr, void *out = nullptr, int nrows = 0);
    void cast(void *dst_bf16, const void *src_f32, size_t nvalues);
    void copy_from_cache(size_t off, void *dst, size_t bytes);
    void prefetch_into(int layer, int buf);
    void wait_prefetch();
    Buf &w_active() { return w_buf_ ? w_scratch2_ : w_scratch_; }
    void copy_to_cache(size_t off, const void *src, size_t bytes);
    void dbgbf(const char *what, const void *dev, size_t nvals);
    void dbgf32(const char *what, const void *dev, size_t nvals);
    void sync_after(const char *name, double t0);

    // buffers
    Buf x_, y_;            // [tpc][d] bf16 (ping-pong)
    Buf qkv_;              // [tpc][qkv_n] bf16
    Buf qkv_c_, ff_c_, down_c_, out_c_, silu_;
    Buf o_recv_, o_tok_;
    Buf q_planes_, k_planes_, v_planes_, o_planes_;
    Buf attn_state_, attn_ml_, attn_den_;
    Buf send_dev_;
    Buf ada_;          // [6][d] f32: a_msa, b_msa, gate_msa, a_mlp, b_mlp, gate_mlp
    Buf qkw_;          // [2][dh] f32: norm_q / norm_k weights
    Buf rope_c_, rope_s_;   // [S][2*3*rope_freq_dim] f32: 3-axis RoPE cos/sin
    bool h3_ = false;
    int h3_rope_dim_ = 0;
    bool hist_enabled_ = false;
    int hist_step_ = 0;
    int real_step_ = 0;
    int qk8_dump_layer_ = -1;
    std::string qk8_dump_dir_;
    Buf qk8_h;                    // persistent pinned staging for QK8 dumps
    bool qkv_comp_ = true;        // default on; RT_QKV_CINFBA=0 / --no-qkv-cinfba disables
    int qkv_fixed_h_ = 0;         // RT_QKV_H: force one H (0 = use the 50x3 table)
    PinnedStage stage_;            // pinned staging ring for the weight fetch
    Buf w_scratch_, w_scratch2_;   // double buffered when --overlap-fetch
    int w_buf_ = 0;
    bool prefetch_pending_ = false;
    std::vector<Buf> cache_;   // split into <=2 GiB pieces (driver per-alloc limit)
    bool x_is_input_ = true;

    // kernels
    Module pack_mod_;
    Kernel kcast_, ksilu_, ksilu_b_, kunshard_, kq_, kk_, kv_, krms_, kres_, kqkr_;
    Kernel kqkr_rn_, krms_r_, kres_r_, krms_v_, kres_v_, ka_decode_, ka_encode_, kzero_, kbias_, kb2f_;
    Kernel khist_;
    Kernel kqkv_enc_, kqkv_dec_;
    Buf qkv_cnt_, qkv_cnt_h_;
    Attn attn_;
    Gemm gemm_;
};
