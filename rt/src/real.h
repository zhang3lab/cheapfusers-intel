// real.h -- real MiniMax-H3 (fl2va) input for rt: checkpoint, fixtures, tables.
//
// Everything here is host side: the checkpoint reader, the case fixtures (a
// denoise step's packed-sequence inputs, the rotary grid and the schedule), the
// per-step AdaLN / norm_out tables and the Euler update.  The device side lives
// in card.cpp (`CardRun::real_*`) and the orchestration in main.cpp.
//
// The one deliberate difference to the reference sequence is the length: the
// production attention kernel takes a power-of-two tile count, so the packed
// 61,039 rows run padded to 65,536 rows.  The padding rows get K = 0 and V = 0,
// which leaves the numerator exact and shifts the softmax denominator by
// `pad * 2^-max`; `attn_combine` subtracts exactly that (see REAL_INPUT.md).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "h3_layout.h"
#include "l0.h"
#include "real_io.h"
#include "rt.h"
#include "weights.h"

// AdaLN tables hold a per-pass slot per (distinct timestep, modality tag), so
// 4 distinct timesteps (target video, target audio, visual condition, audio
// condition) need 12 slots.  The old 3-timestep assumption capped this at 9.
constexpr int kAdalnMaxT = 4;
constexpr int kAdalnMaxSlots = kAdalnMaxT * 3;

// Model constants of the MiniMax-H3 transformer (fl2va partition), checked
// against the checkpoint's config.json when the weights are loaded.
struct RealDims {
    int d = 5376;
    int F = 14336;
    int H = 56;
    int dh = 128;
    int di = 7168;             // H * dh
    int layers = 50;
    int refiner = 2;
    int text_dim = 5120;
    int freq_dim = 256;
    int temb_hidden = 5376;
    int temb_dim = 2688;
    int patch = 96;            // 24 ch * 1 * 2 * 2
    int audio_ch = 32;
    int adaln_n = 96768;       // 6 * d * 3 (shift/scale/gate x2, 3 modalities)
    int rope_freq = 16;
    int rope_dim = 96;         // 2 * 3 * rope_freq
    float norm_eps = 1e-5f, qk_eps = 1e-5f, final_eps = 1e-5f;
    float rope_theta = 1e4f;
    float anchor_t = 0.999f;   // keyframe noise level (pinned for all steps)
};

// ---------------------------------------------------------------------------
// checkpoint
// ---------------------------------------------------------------------------
struct RealWeights {
    RealDims dims;
    StIndex idx;
    std::vector<std::unique_ptr<SafeTensors>> shards;

    // Task partition the checkpoint belongs to ("fl2va" or "ref2va").  The two
    // H3 checkpoints have identical configs/keys/shapes, so this cannot be
    // inferred from the weight metadata signature; it is resolved from the model
    // directory/pipeline metadata (or --model-variant) and mixed into the v2
    // signature and every v2 package identity.
    std::string variant;
    std::string variant_source;
    std::string model_dir;

    // small per-layer tensors kept on the host (f32):
    std::vector<float> normw;      // [layers][2][d]  norm1/norm2 weight
    std::vector<float> qkw;        // [layers][2][dh] norm_q/norm_k weight
    std::vector<float> adaln_bias; // [layers][adaln_n]
    // prelude / heads (host, the dtype the checkpoint stores them in)
    std::vector<float> proj_in_w, proj_in_b;      // [d][patch], [d]     f32
    std::vector<float> aproj_in_w, aproj_in_b;    // [d][audio_ch], [d]  f32
    std::vector<uint16_t> cemb_w, cemb_b;         // [d][text_dim], [d]  bf16
    std::vector<float> temb1_w, temb1_b;          // [temb_hidden][freq], [temb_hidden] f32
    std::vector<float> temb2_w, temb2_b;          // [temb_dim][temb_hidden], [temb_dim] f32
    std::vector<uint16_t> normout_lin_w, normout_lin_b;  // [2d][temb_dim], [2d] bf16
    std::vector<float> normout_lin_b_f;           // [2d] f32 (host table build)
    std::vector<float> normout_w_f;               // [d] f32
    std::vector<uint16_t> normout_w;              // [d] bf16
    std::vector<float> proj_out_w, proj_out_b;    // [patch][d], [patch] f32
    std::vector<float> aproj_out_w, aproj_out_b;  // [audio_ch][d], [audio_ch] f32
    std::vector<uint16_t> refiner_fnw;            // [refiner][d] bf16 (final_norm)

    // cinfba scheme-B exponent base per tensor type [qkv, out, ff-up, ff-down, adaln].
    // Computed by scanning the checkpoint (the 12-bit code covers 8 exponent
    // pairs, real bf16 weights span 16, so H is chosen to protect the *large*
    // values: only weights below 2^(H-127) are clamped, which is < 1e-4).
    int hrep[5] = {64, 64, 64, 64, 64};
    int hrep_min[5] = {0, 0, 0, 0, 0}, hrep_max[5] = {0, 0, 0, 0, 0};
    uint64_t hrep_clamped[5] = {0, 0, 0, 0, 0};

    // `variant_request` is "auto" (infer from the model directory's metadata)
    // or an explicit "fl2va"/"ref2va".  An explicit variant is checked against
    // any authoritative metadata that is present.
    bool load(const std::string &model_dir, const std::string &variant_request, std::string &err);
    // Drop the checkpoint's page cache once the last reader is done with it
    // (posix_fadvise(DONTNEED) on every shard): the 66 GB checkpoint and the
    // 26.9 GiB reservoir do not both fit in RAM, and holding the checkpoint hot is
    // what pushes the box into swap (PERF_adaln_and_fetch.md).
    void drop_page_cache() const;
    // Unmap the checkpoint shards entirely (66 GB of mapping = ~134 MB of page
    // tables whose freeing at exit is deferred to RCU).  Legal once the AdaLN
    // precompute - the last reader of the mmap - is done.
    void release_shards();
    // bulk-read one tensor straight into host memory (pread, see read_into)
    bool read_tensor(const std::string &name, void *dst) const;
    void prefetch_tensor(const std::string &name) const;
    // layer l's AdaLN projection weight as bf16 [adaln_n][temb_dim] (checkpoint mmap)
    const uint16_t *adaln_w_bf16(int l) const;
    // Scan every block's five GEMM tensors for their exponent range (parallel).
    // `cache` non-empty: read/write the result there so a rerun skips the scan.
    void scan_hrep(int nthreads, const std::string &cache, bool skip_adaln = false);
    // Cheap metadata fingerprint (shard names/sizes + tensor names/shapes/dtypes
    // + variant) used to tie a precomputed package to the checkpoint it was built
    // from.  Package format v2 only.
    uint64_t model_signature() const;
    const StTensor *get(const std::string &name) const;
    std::vector<std::string> block_names(int l) const;      // the 12 tensors of block l
    std::vector<std::string> refiner_names(int l) const;    // the refiner block's tensors
};

// ---------------------------------------------------------------------------
// Package generation identity (package format v2, TODO_19)
// ---------------------------------------------------------------------------
// A package is a derived artifact.  `variant` + `composition` + `model_sig` +
// `transform_digest` identify the weight state it was encoded from; the two
// tags are canonical SHA-256 recipe hashes:
//
//   model_tag      = H("h3pkg/model.v1", schema, variant, composition,
//                      model_sig, transform_digest)
//   generation_tag = H("h3pkg/generation.v1", schema, kind, generator_version,
//                      model_tag, package format/layout/schedule ...)
//
// Weight and AdaLN packages from the same weight state share `model_tag`; the
// runtime checks that when both are supplied.  `generation_tag` also pins the
// package kind, format and (for AdaLN) the timestep schedule.  The full recipe
// and provenance live in the sidecar `<pkg>.manifest.json`.
enum class PkgComposition : uint32_t {
    Base = 0,          // one checkpoint, no transform
    LoraMerged = 1,    // one or more LoRA adapters merged before encoding
    WeightMixed = 2,   // multiple checkpoints / weight sets mixed
    Other = 3,
};

struct PkgIdentity {
    uint32_t schema = 1;
    uint32_t variant_id = 0;
    uint32_t composition_id = 0;
    uint32_t generator_version = 1;
    char variant_name[16] = {};
    char composition_name[16] = {};
    uint64_t model_sig = 0;
    uint8_t transform_digest[16] = {};
    uint8_t model_tag[16] = {};
    uint8_t generation_tag[16] = {};
    uint8_t payload_sha256[32] = {};   // zero = not recorded
};
static_assert(sizeof(PkgIdentity) == 136, "PkgIdentity must stay 136 bytes");

// Encode one transformer block's four GEMM tensors (+ the AdaLN projection) into
// the runtime's 12-bit scheme-B streams.  H is the checker's exponent base (56),
// `snap` clamps the rare out-of-range exponents instead of escaping.
struct EncodeStats {
    uint64_t values = 0, snapped = 0, huge = 0;
};
void real_encode_block(uint8_t *dst, const Shapes &s, const WLayout &L, int layer,
        const RealWeights &w, int nthreads, EncodeStats &st);
// one [N][K] bf16 tensor -> 12-bit stream (context_embedder, the prelude weights)
void encode_rows_public(uint8_t *stream, const uint16_t *W, int n_off, int n_rows, int N_total,
        int K, int H, int nthreads, EncodeStats &st);
// The token-refiner block has the same four GEMM shapes and no AdaLN stream.
void real_encode_refiner(uint8_t *dst, const Shapes &s, const WLayout &L, int layer,
        const RealWeights &w, int nthreads, EncodeStats &st);

// ---------------------------------------------------------------------------
// the case: packed layout, fixtures, per-step tables
// ---------------------------------------------------------------------------
struct RealCase {
    RealDims dims;
    int S = 0;                 // padded packed length (multiple of 128, pow2 tiles)
    int S_real = 0;            // real packed rows
    int n_text = 0, n_cond = 0, n_audio = 0, n_video = 0;
    int n_audio_cond = 0;      // leading audio rows that are reference soundtracks
    int audio_start = 0, video_start = 0;   // legacy fixture layout only
    int rows_per_frame = 0;    // target packed rows per latent frame
    // P1 input pack (explicit ref2va layout: multi-reference + reference audio)
    bool input_pack = false;
    int target_latent_t = 0, target_latent_h = 0, target_latent_w = 0;
    int target_audio_t = 0;
    int target_video_start = 0, target_audio_start = 0;   // full packed rows
    float cond_video_aug = 0.999f, cond_audio_aug = 1.0f;   // condition timesteps
    std::vector<h3::LayoutRun> video_runs, audio_runs;

    std::vector<int64_t> tags;            // [S_real]
    std::vector<int32_t> video_of, audio_of;   // [S] row -> modality row, -1
    std::vector<float> rope_c, rope_s;    // [S][rope_dim]
    std::vector<float> sig_v, sig_a;      // [51] sigmas (50 used)
    std::vector<float> ts_v, ts_a;        // [49] timesteps

    // per step
    int k = 0;
    float t_video = 0, t_audio = 0, t_cond = 0, t_audio_cond = 0;
    int T = 0;
    float unique_ts[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    std::vector<int32_t> ts_idx;          // [S_real]
    std::vector<int16_t> adaln_idx;       // [S] table row (0 for padding rows)
    std::vector<float> temb;              // [T][temb_dim]
    std::vector<float> prompt;            // [n_text][text_dim]   the text stream input
    std::vector<float> x_video;           // [n_video][patch]     x_in_k
    std::vector<float> a_audio;           // [n_audio][audio_ch]  a_x_in_k
    std::vector<float> v_video;           // [n_video][patch]     record_v_k
    std::vector<float> v_audio;           // [n_audio][audio_ch]

    bool load(const Config &cfg, const RealWeights &w, std::string &err);
    // With cfg real_rollout, only step 0 reads x_in_0; later steps keep the
    // x_video/a_audio that the previous step wrote through real_schedule_step.
    bool begin_step(const Config &cfg, int k, const RealWeights &w, std::string &err);
    // scratch sizes needed by the device side
    int adaln_rows() const { return T * 3; }

    // anchor rows of the packed sequence (video rows [0, n_cond))
    int anchor_rows() const { return n_cond; }
};

// time_proj + time_embedder on the host (exact fp32, the checkpoint's dtype).
void real_time_embedding(const RealDims &d, const float *ts, int T, const RealWeights &w,
        float *temb /* [T][temb_dim] */);

// Build the six per-row modulation tables of one block:
//   tab[p][t*3+m][j], p = 0..5 = b_msa, a_msa, g_msa, b_mlp, a_mlp, g_mlp
// from the AdaLN projection output `out[T][adaln_n]` (f32, already biased),
// the layer's norm1/norm2 weights and the checkpoint's bias.
void real_adaln_tables(const RealDims &d, int T, int stride, const float *out, const float *bias,
        const float *norm1w, const float *norm2w, float *tab /* [6][stride][d] */);

// norm_out tables: shift/scale per timestep  ->  tab[2][T][d] (a = normw*(1+scale), b = shift)
void real_normout_tables(const RealDims &d, int T, int stride, const float *lin_out /* [T][2d] */,
        const float *bias, const float *normw, float *tab /* [2][stride][d] */);

// Everything the block stack needs for one step, computed on the host:
//   tab[layer][6][12][d]     the per-row modulation tables of all layers
//   ntab[2][9][d]            the norm_out modulation (row = timestep index)
//   sbf[T][temb_dim]         silu(temb) as bf16 (kept for checks)
// This replaces two GEMMs whose M is the number of distinct timesteps (1..3): a
// small-M GEMM is a bad fit for the kernel and the projection is memory bound
// anyway, so it runs on the CPU (fp32 accumulate, the reference's precision).
struct RealTables {
    std::vector<float> tab;    // [layers][6][12][d]
    std::vector<float> ntab;   // [2][9][d]
    std::vector<uint16_t> sbf; // [T][temb_dim]
};
void real_build_tables(const RealDims &d, int layers, int T, const float *temb, const RealWeights &w,
        RealTables &out, int nthreads, const float *block_delta = nullptr,
        const float *lin_delta = nullptr);

// ---------------------------------------------------------------------------
// precomputed AdaLN tables (PERF_adaln_and_fetch.md, item 1)
// ---------------------------------------------------------------------------
// The 50 AdaLN projections are static: out[n] = W_l[n]·silu(temb(t)) + bias[n]
// depends only on the *timestep*, and a schedule of 49 steps uses 98 distinct
// timesteps (49 video + 49 audio, overlapping at 0, + t_cond).  So batch them
// into one GPU GEMM per layer, once, and keep the modulation tables:
//
//   tab[(l*slots + s)*18*d + (p*3+m)*d + j]
//
// = the p-th modulation vector of modality m for layer l at timestep ts[s]
// (18*d = 96768 = the projection's N, laid out as the checkpoint does: [m][p][j]).
// A step then only assembles its 2..4 timesteps into the [layers][6][12][d] table
// the card uploads.  Replaces 2.2 s/step of host GEMM and 26 GiB/step of
// checkpoint reads with one ~10 s pass for the whole schedule.
struct RealAdaLN {
    std::vector<float> ts;      // the distinct timesteps, ascending
    // [layers][slots][18][d] bf16 *pre-fold*: every component is the projection
    // output + bias after one bf16 RNE, exactly the `v` of real_adaln_tables().
    // The p=1/4 norm weights are folded per step in real_adaln_assemble so the
    // assembled f32 table is bit-identical to the f32 cache it replaces.
    std::vector<uint16_t> tab;
    // Optional cinfba-12 linear-record encoding of `tab` (TODO_12 item 2):
    // rec = 3 u32 per 8 values (12 B), side = 4 u32 per escaped record (16 B),
    // hrow = one H per (layer, slot, component row).  When `cinfba` is set,
    // tab is empty and these are the cache.  The codec is bit-exact.
    std::vector<uint32_t> rec, side;
    std::vector<uint8_t> hrow;
    bool cinfba = false;
    int slots = 0, layers = 0, d = 0;
    // slot index, or -1 when this window does not hold t
    int find(float t) const {
        const auto it = std::lower_bound(ts.begin(), ts.end(), t);
        if (it == ts.end() || *it != t) return -1;
        return int(it - ts.begin());
    }
    size_t bytes() const {
        return cinfba ? rec.size() * sizeof(uint32_t) + side.size() * sizeof(uint32_t) + hrow.size()
                      : tab.size() * sizeof(uint16_t);
    }
    void clear() {
        tab.clear(); tab.shrink_to_fit();
        rec.clear(); rec.shrink_to_fit();
        side.clear(); side.shrink_to_fit();
        hrow.clear(); hrow.shrink_to_fit();
        cinfba = false;
    }
};

// TODO_14/TODO_19: optional precomputed cinfba packages.  A weight package is
// the encoded scheme-B reservoir (mapped read-only); an AdaLN package is the
// cinfba-12 modulation cache.  Both are tied to the checkpoint via variant +
// model signature and carry a generation tag; the AdaLN package also stores its
// timestep schedule.  The loaders validate geometry/signature/schedule/identity
// and die on a mismatch.  v2 is the only package format; v1 packages must be
// regenerated.  Empty paths mean "compute on the fly".
//
// `id_out` returns the package identity so callers can verify that a
// weight/AdaLN package pair came from the same weight state.
void real_weight_pkg_dump(const Reservoir &r, const RealWeights &w, const Shapes &s,
        const std::string &path, double weight_scale);
void real_weight_pkg_load(Reservoir &r, RealWeights &w, const Shapes &s, const std::string &path,
        int expected_resident, double weight_scale, PkgIdentity *id_out = nullptr);
// Prefault a mapped weight package's file pages and this process's PTEs so step0
// sees the same host state as steady-state steps (no-op for non-package reservoirs).
void real_weight_pkg_warm(const Reservoir &r, int nthreads);
void real_adaln_pkg_dump(const RealAdaLN &pre, const RealWeights &w, const std::string &path);
void real_adaln_pkg_load(RealAdaLN &pre, const RealWeights &w, const Shapes &s,
        const std::vector<float> &need_ts, const std::string &path, int layers_required,
        PkgIdentity *id_out = nullptr);
// Print a package header/manifest summary without loading a checkpoint.
void real_pkg_info(const std::string &path);

// The union of the distinct timesteps of steps [k0, k0+n) - exactly what
// RealCase::begin_step() will classify rows into.
void real_adaln_timesteps(const RealCase &rc, int k0, int n, std::vector<float> &ts);
// silu(temb) as bf16, one row per timestep (the AdaLN input)
void real_adaln_sbf(const RealDims &d, int nt, const std::vector<float> &ts, const RealWeights &w,
        std::vector<uint16_t> &sbf);
// Round one layer's projection output C[adaln_n][slots] (f32, from the GPU)
// into the bf16 cache in `out`: + bias, one bf16 RNE, no norm fold yet.
// nthreads parallelises over slots.
void real_adaln_fold(const RealDims &d, int layer, int slots, const float *C, const float *bias,
        RealAdaLN &out, int nthreads);
// Compress the bf16 cache in `pre` to cinfba-12 linear records (bit-exact) and
// drop the bf16 copy.  H is chosen per (layer, slot, component) row.
// TODO_13: the default AdaLN path is host cinfba encode + GPU decode-to-table.
// RT_ADALN_GPU_DECODE=0 disables it (and, unless RT_ADALN_CINFBA=1, the cinfba
// compression too); an explicitly set value wins over the default.
bool adaln_gpu_decode_enabled();
void real_adaln_select_h(const RealAdaLN &pre, int nthreads, std::vector<uint8_t> &hrow,
        std::vector<uint32_t> &row_esc, uint64_t &nesc);
void real_adaln_compress(RealAdaLN &pre, int nthreads);
// TODO_13: gather the active rows of a cinfba cache into the per-step GPU
// decode package [layers][6 p][TR][R][3] + [layers][6 p][TR] H bytes.  The
// sidecar array stays global (pre.side), so record side indices are unchanged.
void real_adaln_pack_gpu(const RealAdaLN &pre, int layers, int T, const float *unique_ts,
        std::vector<uint32_t> &rec, std::vector<uint8_t> &h, int nthreads);
// Per-step assembly: [layers][6][12][d] for this step's T timesteps (rows >= 3*T
// stay zero, like real_build_tables()).  `unique_ts` is RealCase::unique_ts.
// `normw` is RealWeights::normw ([layers][2][d]); p=1/4 are folded here.
void real_adaln_assemble(const RealAdaLN &pre, int layers, int T, const float *unique_ts,
        const float *normw, float *tab, const float *block_delta = nullptr);
// The norm_out half of the tables, which stays per step (2*d x temb_dim only).
void real_ntab_tables(const RealDims &d, int T, const float *temb, const RealWeights &w,
        std::vector<float> &ntab, const float *lin_delta = nullptr);

// One Euler step of MiniMaxH3Scheduler (euler_update_form="blend"), float32,
// anchors pinned (`n_cond` leading video rows are copied, not stepped).
void real_schedule_step(const RealCase &c, int k, const float *v, const float *a,
        std::vector<float> &x_out_v, std::vector<float> &x_out_a);

// Host-side reservoir of the 50 encoded blocks (host DRAM, pageable+THP).
void real_reservoir(Ze &z, const Shapes &s, Reservoir &r, const RealWeights &w,
        int nthreads);
