// real_main.cpp -- orchestration of the real-input (fl2va ladder) mode.
//
// One process, one denoise step (or a range of them).  The step's inputs are the
// ladder fixtures (x_in_k / a_x_in_k of the reference implementation), so a step
// is independent of the ones before it: a failure cannot corrupt the ladder, and
// every step can be checked against the reference's v_k / x_out_k on its own.
#include <sys/mman.h>
#include <sys/stat.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <thread>

#include "card.h"
#include "real.h"
#include "vae_decode.h"

static long proc_status_kb(const char *key) {
    FILE *f = std::fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256];
    long v = -1;
    while (std::fgets(line, sizeof line, f))
        if (!std::strncmp(line, key, std::strlen(key))) {
            v = std::atol(line + std::strlen(key));
            break;
        }
    std::fclose(f);
    return v;
}

// device bytes the real path adds on top of fixed_device_bytes()
static size_t real_dev_bytes(const Shapes &s, const RealCase &rc,
        const H3LoraAdapter *lora = nullptr, int lora_chunk = 512) {
    const int tpc = s.max_tpc;
    size_t b = 0;
    b += size_t(6) * 9 * s.d * 4;                  // ada_tab
    b += size_t(tpc) * 2 * 2;                      // ada_idx + ts_idx
    b += size_t(2) * 8 * s.d * 4;                  // norm_tab
    b += size_t(rc.dims.layers) * 2 * s.dh * 4;    // qkw_lay
    b += size_t(8) * s.temb_dim * 2;               // temb
    b += size_t(8) * s.adaln_n * 4;                // adaln_out
    b += size_t(2 * s.d) * s.temb_dim * 2;         // norm_out linear
    b += size_t(s.d) * 96 * 4 + size_t(s.d) * 4;   // proj_in
    b += size_t(s.d) * 32 * 4 + size_t(s.d) * 4;   // audio_proj_in
    b += size_t(96) * s.d * 4 + size_t(32) * s.d * 4;
    b += size_t(2048) * s.d * 4;                   // proj_c
    b += size_t(2048) * 96 * 4;                    // head_c
    b += size_t(rc.n_video) * 96 * 4 + size_t(rc.n_audio) * 32 * 4;   // x_vid/a_aud
    b += size_t(rc.n_text) * s.d * 2;              // text_emb
    b += size_t(rc.n_text) * rc.dims.text_dim * 2; // prompt
    b += size_t(s.d) * rc.dims.text_dim * 2;       // context_embedder
    b += size_t(2048) * 96 * 4 * 2;                // identity rope
    if (adaln_gpu_decode_enabled()) {
        const size_t layers = size_t(rc.dims.layers);
        const size_t R = size_t(s.d / 8);
        b += layers * 6 * kAdalnMaxSlots * R * 3 * 4;  // ada_pkg (max TR=12)
        b += layers * 6 * kAdalnMaxSlots;             // ada_pkg_h
        b += layers * 2 * size_t(s.d) * 4;         // ada_normw
        b += size_t(4) << 20;                      // ada_side
    }
    if (lora && lora->strength != 0.0f) {
        const H3LoraRuntimeDims ld = h3_lora_runtime_dims(*lora);
        b += ld.max_slot_bytes;                    // per-card factor upload
        b += size_t(lora_chunk) * size_t(ld.max_out_rows) * 4;   // delta f32
        b += size_t(lora_chunk) * size_t(ld.max_rank) * 4;       // hidden
        if (lora->compute == H3LoraCompute::F32)
            b += size_t(lora_chunk) * size_t(ld.max_in) * 4;     // x cast
    }
    return b;
}

static void write_npy2(const std::string &path, const std::vector<float> &a, int r, int c) {
    std::string err;
    if (!npy_write_f32(path, a.data(), {r, c}, err)) die("write %s: %s", path.c_str(), err.c_str());
}

// M5 reporting: the output shapes are the M4 acceptance artifacts.  Keep these
// optional so the pipeline still runs without a reference directory.
static double psnr_f32(const float *a, const float *b, size_t n) {
    double se = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = double(a[i]) - double(b[i]);
        se += d * d;
    }
    const double mse = se / double(n);
    return mse == 0 ? 999.0 : 10.0 * std::log10(1.0 / mse);
}

static void report_video_ref(const std::string &out_dir, const std::string &ref_dir) {
    NpyArray ref_u8, ref_f32, mine_u8, mine_f32;
    std::string err;
    if (!npy_read(ref_dir + "/pixels_fp32.npy", ref_u8, err) ||
        !npy_read(ref_dir + "/pixels_fp32_fp32.npy", ref_f32, err)) {
        logf("M5: video reference not readable under %s: %s", ref_dir.c_str(), err.c_str());
        return;
    }
    if (!npy_read(out_dir + "/pixels_rt.npy", mine_u8, err) ||
        !npy_read(out_dir + "/pixels_rt_fp32.npy", mine_f32, err)) {
        logf("M5: video output not readable under %s: %s", out_dir.c_str(), err.c_str());
        return;
    }
    if (ref_u8.dtype != NpDtype::U8 || mine_u8.dtype != NpDtype::U8 ||
        ref_f32.dtype != NpDtype::F32 || mine_f32.dtype != NpDtype::F32 ||
        ref_u8.bytes() != mine_u8.bytes() || ref_f32.count() != mine_f32.count()) {
        logf("M5: video reference shape/dtype mismatch");
        return;
    }
    const double f = psnr_f32(mine_f32.f32(), ref_f32.f32(), ref_f32.count());
    const uint8_t *a = ref_u8.data.data(), *b = mine_u8.data.data();
    const size_t n = ref_u8.bytes();
    size_t same = 0, gt1 = 0, gt2 = 0, mx = 0;
    double sum = 0, se = 0;
    for (size_t i = 0; i < n; ++i) {
        const size_t d = a[i] > b[i] ? a[i] - b[i] : b[i] - a[i];
        sum += double(d);
        same += d == 0;
        gt1 += d > 1;
        gt2 += d > 2;
        if (d > mx) mx = d;
        const double dd = double(d) / 255.0;
        se += dd * dd;
    }
    const double u8psnr = 10.0 * std::log10(1.0 / (se / double(n)));
    logf("M5: video vs fp32 reference: float %.2f dB (4 sample frames) | uint8 %.2f dB, "
         "mean|LSB| %.4f, max %zu, identical %.4f, >1 LSB %zu px, >2 LSB %zu px",
         f, u8psnr, sum / double(n), mx, double(same) / double(n), gt1, gt2);
}

static void report_audio_ref(const std::string &out_audio, const std::string &ref_dir) {
    NpyArray ra, ma;
    std::string err;
    if (!npy_read(ref_dir + "/audio.npy", ra, err)) {
        logf("M5: audio reference not readable under %s: %s", ref_dir.c_str(), err.c_str());
        return;
    }
    if (!npy_read(out_audio, ma, err)) {
        logf("M5: audio output not readable: %s", err.c_str());
        return;
    }
    if (ra.dtype != NpDtype::F32 || ma.dtype != NpDtype::F32 || ra.count() != ma.count()) {
        logf("M5: audio reference shape/dtype mismatch");
        return;
    }
    double se = 0, sd = 0;
    for (size_t i = 0; i < ra.count(); ++i) {
        const double d = double(ma.f32()[i]) - double(ra.f32()[i]);
        se += d * d;
        sd += double(ra.f32()[i]) * double(ra.f32()[i]);
    }
    const double snr = se == 0 ? 999.0 : 10.0 * std::log10(sd / se);
    logf("M5: audio vs fp32 reference: %.2f dB", snr);
}

int run_real(Config &cfg) {
    if (cfg.attn_bins.empty()) cfg.attn_bins = "build/den";
    if (!cfg.real_out.empty()) { /* explicit */ }
    else cfg.real_out = cfg.real_case + "/rt_real";
    ::mkdir(cfg.real_out.c_str(), 0755);
    const bool gpu_decode_req = adaln_gpu_decode_enabled();
    const bool gpu_encode_req = getenv("RT_ADALN_GPU_ENCODE") &&
                                atoi(getenv("RT_ADALN_GPU_ENCODE")) != 0;

    // H = 56 for the real bf16 weights (see REAL_INPUT.md); must be set before
    // oneDNN builds its kernels
    setenv("ONEDNN_CINFBA_HREP", "0x38383838", 1);
    cfg.weight_scale = 1.0;

    if (!cfg.weight_pkg.empty() && !cfg.dump_weight_pkg.empty())
        die("refusing to dump a weight package while loading one; "
            "dump from the checkpoint so the provenance tag stays truthful");
    if (!cfg.adaln_pkg.empty() && !cfg.dump_adaln_pkg.empty())
        die("refusing to dump an AdaLN package while loading one; "
            "dump from the base weights so the provenance tag stays truthful");

    double t_load = now_sec();
    RealWeights w;
    std::string err;
    if (!w.load(cfg.real_model, cfg.model_variant, err)) die("checkpoint: %s", err.c_str());

    H3LoraAdapter lora;
    if (!cfg.lora_path.empty()) {
        H3LoraOptions lo;
        lo.strength = cfg.lora_strength;
        lo.strict = cfg.lora_strict != 0;
        lo.allow_partial = cfg.lora_allow_partial != 0;
        lo.qkv_layout = static_cast<H3LoraQkvLayout>(cfg.lora_qkv_layout);
        lo.compute = static_cast<H3LoraCompute>(cfg.lora_compute);
        lo.delta = static_cast<H3LoraDeltaDtype>(cfg.lora_delta);
        if (!h3_lora_load(cfg.lora_path, w.dims, lo, lora, err))
            die("LoRA %s: %s", cfg.lora_path.c_str(), err.c_str());
        logf("[LoRA] %s", cfg.lora_path.c_str());
        logf("[LoRA] %s", h3_lora_report_text(lora).c_str());
        for (auto &x : lora.report.warnings) logf("[LoRA] warning: %s", x.c_str());
        if (!cfg.dump_weight_pkg.empty() || !cfg.dump_adaln_pkg.empty())
            logf("[LoRA] package output is base-only: adapters are runtime-attached, not baked");
    }
    if (cfg.lora_inspect) {
        if (cfg.lora_path.empty()) die("--lora-inspect needs --lora");
        return 0;
    }
    for (const auto &m : lora.modules)
        if (m.slot < 0 && m.kind != H3LoraTargetKind::BlockAdaLN &&
                m.kind != H3LoraTargetKind::FinalAdaLN)
            die("LoRA target %s is parsed but not applied in this build",
                    h3_lora_kind_name(m.kind));
    const H3LoraAdapter *lora_ptr = cfg.lora_path.empty() ? nullptr : &lora;
    const int lora_chunk = std::max(1, std::min(cfg.chunk, 512));

    if (cfg.weight_pkg.empty())
        w.scan_hrep(16, cfg.real_out + "/hrep.txt", !cfg.adaln_pkg.empty());
    RealCase rc;
    if (!rc.load(cfg, w, err)) die("case: %s", err.c_str());
    if (!rc.input_pack && cfg.noise_policy != "auto")
        logf("real: --noise-policy only applies to input packs; the fixture ladder supplies x_in_0");
    if (rc.input_pack && !cfg.real_rollout) {
        cfg.real_rollout = 1;
        logf("real: input pack has no per-step ladder; enabling rollout");
    }
    if (rc.input_pack && !cfg.nsteps_explicit) cfg.nsteps = int(rc.ts_v.size());
    if (rc.input_pack && !cfg.step0_explicit) cfg.step0 = 0;
    cfg.S = rc.S;
    cfg.S_real = rc.S_real;
    if (cfg.blocks <= 0 || cfg.blocks > w.dims.layers) cfg.blocks = w.dims.layers;
    if (cfg.resident <= 0 || cfg.resident > w.dims.layers) cfg.resident = w.dims.layers;
    logf("real: %d blocks, %d steps from step %d, S_real=%d padded to %d", cfg.blocks, cfg.nsteps,
            cfg.step0, rc.S_real, rc.S);
    Shapes s = make_shapes(cfg);

    Ze z;
    z.init(cfg.P);
    if ((int)z.cards.size() < cfg.P) die("need %d cards, found %zu", cfg.P, z.cards.size());

    size_t fixed = fixed_device_bytes(s, gemm_dst_bf16()) +
                   real_dev_bytes(s, rc, lora_ptr, lora_chunk);
    size_t budget = size_t(cfg.vram_gib * 1073741824.0);
    size_t margin = 220u << 20;
    size_t cache_budget = budget > fixed + margin ? budget - fixed - margin : 0;
    if (cfg.cache_gib >= 0) cache_budget = size_t(cfg.cache_gib * 1073741824.0);
    logf("device fixed buffers %.2f GiB, cache budget %.2f GiB", fixed / 1073741824.0,
            cache_budget / 1073741824.0);

    Reservoir res;
    res.layout = make_wlayout(s, cfg.resident, cache_budget);
    res.resident = cfg.resident;
    res.layer_bytes = s.w_layer;
    const size_t res_total = s.w_layer * size_t(cfg.resident);
    PkgIdentity weight_pkg_id{};
    if (!cfg.weight_pkg.empty()) {
        real_weight_pkg_load(res, w, s, cfg.weight_pkg, cfg.resident, cfg.weight_scale,
                &weight_pkg_id);
    } else {
        // The reservoir is anonymous memory (26.9 GiB here) that the kernel cannot
        // reclaim, and this box also wants the 66 GB checkpoint in the page cache.
        // Over-committing gets the process OOM-killed mid-run, and an OOM event this
        // close to the GPU drivers is how 2026-12-10's `xe`/RCU wedge started (the
        // oom-killer killed an rt with 24 GiB anon RSS and 191 MB of page tables, and
        // the NVRM driver then hit NV_ERR_NO_MEMORY).  Refuse instead of being killed.
        const size_t margin = 4ull << 30;
        size_t avail = 0;
        FILE *f = std::fopen("/proc/meminfo", "r");
        if (f) {
            char line[256];
            while (std::fgets(line, sizeof line, f))
                if (!std::strncmp(line, "MemAvailable:", 13)) { avail = size_t(std::atol(line + 13)) << 10; break; }
            std::fclose(f);
        }
        const size_t lora_host = lora_ptr ? lora_ptr->host_bytes() : 0;
        if (avail && res_total + lora_host + margin > avail)
            die("reservoir + LoRA needs %.1f GiB but MemAvailable is %.1f GiB (want %.1f GiB of "
                "headroom): lower --resident instead of getting OOM-killed mid-run",
                    (res_total + lora_host) / 1073741824.0, avail / 1073741824.0,
                    margin / 1073741824.0);
        logf("reservoir %.1f GiB vs MemAvailable %.1f GiB", res_total / 1073741824.0,
                avail / 1073741824.0);
        const double t_reservoir = now_sec();
        real_reservoir(z, s, res, w, std::max(1, (int)std::thread::hardware_concurrency() / 6));
        logf("real: reservoir built in %.1f s (%.2f GiB)", now_sec() - t_reservoir,
                double(res.layer_bytes) * double(res.resident) / 1073741824.0);
    }
    logf("reservoir: %d layers %.2f GiB %s, cache hit %.1f%%", res.resident,
            double(res.layer_bytes) * double(res.resident) / 1073741824.0,
            cfg.weight_pkg.empty() ? "pageable+THP" : "mapped from package",
            res.layout.hit * 100.0);
    if (!cfg.dump_weight_pkg.empty())
        real_weight_pkg_dump(res, w, s, cfg.dump_weight_pkg, cfg.weight_scale);

    // TODO_16: step0 used to fetch every miss window from cold package pages
    // (76 s vs 19 s steady).  Warm the package's file pages and our PTEs in the
    // background while the cards initialise and the VRAM cache is filled; step0
    // then starts from the same host cache state as the later steps.
    std::thread pkg_warm_th;
    const double pkg_warm_t0 = now_sec();
    if (!cfg.weight_pkg.empty() && !getenv("RT_NO_PKG_WARM")) {
        const int nt = std::max(1, (int)std::thread::hardware_concurrency() / 16);
        pkg_warm_th = std::thread([&]() {
            try {
                real_weight_pkg_warm(res, nt);
            } catch (const std::exception &e) {
                logf("weight package warm failed: %s", e.what());
            }
        });
    }

    A2A a2a = make_a2a(s);
    std::vector<Buf> host_send(cfg.P);
    for (int c = 0; c < cfg.P; ++c) host_send[c].host_alloc(z, a2a.max_bytes, "a2a_pinned");

    Barrier bar_qkv, bar_o;
    Shared sh;
    sh.z = &z;
    sh.cfg = &cfg;
    sh.s = &s;
    sh.w = &res;
    sh.a2a = &a2a;
    sh.wlayout = &res.layout;
    sh.rc = &rc;
    sh.real_w = &w;
    sh.lora = lora_ptr;
    sh.bar_qkv = &bar_qkv;
    sh.bar_o = &bar_o;
    for (auto &b : host_send) sh.host_send.push_back(&b);

    std::vector<std::unique_ptr<CardRun>> runs;
    for (int c = 0; c < cfg.P; ++c) {
        runs.emplace_back(new CardRun);
        runs[c]->init(sh, c);
        runs[c]->real_init(w, rc, cfg.blocks);
    }
    logf("device allocations: %.2f GiB total", g_dev_bytes / 1073741824.0);
    // Finish the host package warm before the VRAM cache warm reads the same
    // mapped slices.  Letting both walk a cold file concurrently (8 streams, two
    // access orders) collapsed the disk to ~0.25 GB/s; warming the file first
    // makes the pinned cache-warm stage read page cache.
    if (pkg_warm_th.joinable()) {
        pkg_warm_th.join();
        logf("real: weight package warm joined after %.1f s (before cache warm)",
                now_sec() - pkg_warm_t0);
    }
    // Warm the per-card VRAM weight caches.  The cache is per device, but the
    // cards are independent, so warm them in parallel.  Card 0's text prelude
    // only needs card 0: start it as soon as card 0 is warm and let the other
    // cards finish warming underneath it.  Cards 1+ build their step GEMM
    // primitives (oneDNN JIT) while card 0 runs the text pass; card 0 does the
    // same after its text pass, so step0 no longer pays the first-shape setup.
    std::vector<std::thread> warm_th;
    std::atomic<int> warm_failed{0};
    for (int c = 0; c < cfg.P; ++c)
        warm_th.emplace_back([&, c]() {
            try {
                runs[c]->warm_cache();
                if (c != 0) {
                    const double tg = now_sec();
                    runs[c]->warm_step_gemms();
                    logf("card %d: step GEMM prewarm %.2f s", c, now_sec() - tg);
                }
            } catch (const std::exception &e) {
                logf("card %d cache warm failed: %s", c, e.what());
                warm_failed = 1;
            }
        });
    warm_th[0].join();
    if (!warm_failed) {
        runs[0]->real_text_emb(w, rc.prompt, rc.n_text);
        const double tg = now_sec();
        runs[0]->warm_step_gemms();
        logf("card 0: step GEMM prewarm %.2f s", now_sec() - tg);
    }
    for (int c = 1; c < cfg.P; ++c) warm_th[c].join();
    if (warm_failed) die("cache warm failed");
    logf("real: prelude done in %.1f s", now_sec() - t_load);

    // ---- AdaLN tables: one GPU pass for the whole schedule --------------------
    // The 50 projections are static and only depend on the timesteps of the steps
    // being run, so they are batched into one GEMM per layer up front instead of
    // 2.2 s and 26 GiB of checkpoint reads *per step* (PERF_adaln_and_fetch.md).
    // The tables are shared by the cards; each card uploads its own 1.16 MB slice
    // per layer, as before.  A range too large for one window (C must fit in
    // proj_c: <= 113 timesteps) falls back to the CPU path, which is also the A/B
    // reference (RT_ADALN_PRECOMP=0).
    RealAdaLN pre;
    H3LoraAdaLnDelta lora_adaln;
    bool gpu_decode_base = false;
    {
        std::vector<float> ts;
        real_adaln_timesteps(rc, cfg.step0, cfg.nsteps, ts);
        // C[adaln_n][slots] must fit `rd->proj_c` (chunk * d floats); the host
        // tables are layers*slots*18*d floats
        const size_t max_slots = (size_t(cfg.chunk) * size_t(s.d) * 4) / (size_t(s.adaln_n) * 4);
        const char *env = getenv("RT_ADALN_PRECOMP");
        // Uniform by default (not step-count dependent) so a one-step probe and a
        // 49-step ladder produce the same numbers; the pass costs the same either
        // way and it is the only path once a schedule has more than a few steps.
        bool want = ts.size() <= max_slots;
        if (env) want = atoi(env) != 0 && ts.size() <= max_slots;
        if (!cfg.adaln_pkg.empty()) {
            PkgIdentity adaln_pkg_id{};
            real_adaln_pkg_load(pre, w, s, ts, cfg.adaln_pkg, cfg.blocks, &adaln_pkg_id);
            if (!cfg.weight_pkg.empty() &&
                std::memcmp(weight_pkg_id.model_tag, adaln_pkg_id.model_tag,
                        sizeof weight_pkg_id.model_tag))
                die("weight package and AdaLN package have different model tags "
                    "(different base/composition); refusing a mixed package pair");
            gpu_decode_base = gpu_decode_req && pre.cinfba;
            if (!cfg.dump_adaln_pkg.empty())
                real_adaln_pkg_dump(pre, w, cfg.dump_adaln_pkg);
            if (getenv("RT_ADALN_DUMP_ONLY")) {
                logf("real: RT_ADALN_DUMP_ONLY set; exiting after the AdaLN package load");
                std::_Exit(0);
            }
            logf("real: AdaLN package %s: %d timesteps x %d layers, %.2f GiB host",
                    cfg.adaln_pkg.c_str(), pre.slots, pre.layers,
                    pre.bytes() / 1073741824.0);
        } else if (want) {
            pre.ts = ts;
            pre.slots = int(ts.size());
            pre.layers = cfg.blocks;
            pre.d = s.d;
            pre.tab.assign(size_t(pre.layers) * size_t(pre.slots) * 18 * size_t(s.d), uint16_t(0));
            const double tp = now_sec();
            runs[0]->real_precompute_adaln(w, pre);
            logf("real: AdaLN precompute memory: cache %.2f GiB, VmRSS %.2f GiB",
                    pre.bytes() / 1073741824.0, proc_status_kb("VmRSS:") / 1048576.0);
            // Optional dump for the offline cinfba probe (TODO_12 §2): raw bf16 cache
            // plus the geometry needed to read it.  Diagnostic only.
            if (const char *dump = getenv("RT_DUMP_ADALN_CACHE")) {
                const std::string path = dump;
                FILE *f = std::fopen(path.c_str(), "wb");
                if (!f) die("AdaLN dump: cannot open %s", path.c_str());
                if (std::fwrite(pre.tab.data(), sizeof(uint16_t), pre.tab.size(), f) != pre.tab.size() ||
                    std::fclose(f))
                    die("AdaLN dump: write failed for %s", path.c_str());
                const std::string meta = path + ".json";
                FILE *m = std::fopen(meta.c_str(), "w");
                if (!m) die("AdaLN dump: cannot open %s", meta.c_str());
                std::fprintf(m, "{\"dtype\":\"bf16_prefold\",\"layers\":%d,\"slots\":%d,\"d\":%d,"
                                "\"adaln_n\":%d,\"values\":%zu,\"layout\":"
                                "\"[layer][slot][p*3+m][j]\",\"ts\":[",
                        pre.layers, pre.slots, pre.d, s.adaln_n, pre.tab.size());
                for (size_t i = 0; i < pre.ts.size(); ++i)
                    std::fprintf(m, "%s%.9g", i ? "," : "", pre.ts[i]);
                std::fprintf(m, "]}\n");
                std::fclose(m);
                logf("real: AdaLN bf16 cache dumped: %s (%.2f GiB) + %s", path.c_str(),
                        pre.bytes() / 1073741824.0, meta.c_str());
            }
            const char *cenv = getenv("RT_ADALN_CINFBA");
            const bool cinfba_on = (cenv && atoi(cenv) != 0) || gpu_decode_req || gpu_encode_req;
            if (gpu_encode_req) {
                const double t0 = now_sec();
                const size_t before = pre.bytes();
                runs[0]->real_adaln_encode_gpu(pre,
                        std::max(1, (int)std::thread::hardware_concurrency() / 4));
                logf("real: AdaLN GPU encode done in %.1f s: %.2f -> %.2f GiB host",
                        now_sec() - t0, before / 1073741824.0, pre.bytes() / 1073741824.0);
            } else if (cinfba_on) {
                const double t0 = now_sec();
                const size_t before = pre.bytes();
                real_adaln_compress(pre, std::max(1, (int)std::thread::hardware_concurrency() / 4));
                logf("real: AdaLN cinfba-12 compressed in %.1f s: %.2f -> %.2f GiB host, "
                     "VmRSS %.2f GiB",
                        now_sec() - t0, before / 1073741824.0, pre.bytes() / 1073741824.0,
                        proc_status_kb("VmRSS:") / 1048576.0);
            }
            if (!cfg.dump_adaln_pkg.empty())
                real_adaln_pkg_dump(pre, w, cfg.dump_adaln_pkg);
            if (getenv("RT_ADALN_DUMP_ONLY")) {
                logf("real: RT_ADALN_DUMP_ONLY set; exiting after the AdaLN precompute/compression");
                std::_Exit(0);
            }
            logf("real: AdaLN %s for %d timesteps x %d layers in %.1f s (%.2f GiB host), "
                 "replacing %.0f GFLOP/step of CPU GEMM", cinfba_on ? "precomputed+compressed" : "precomputed",
                    pre.slots, pre.layers, now_sec() - tp, pre.bytes() / 1073741824.0,
                    2.0 * pre.layers * std::min<size_t>(kAdalnMaxT, ts.size()) * s.adaln_n * s.temb_dim / 1e9);
            gpu_decode_base = gpu_decode_req && pre.cinfba;
            if (gpu_decode_req && !pre.cinfba)
                logf("real: RT_ADALN_GPU_DECODE requested but the cache is not cinfba; "
                     "falling back to the host f32 table");
        } else {
            logf("real: AdaLN stays on the CPU (%zu timesteps in this range, one window holds %zu; "
                 "RT_ADALN_PRECOMP=1 forces it)", ts.size(), max_slots);
        }
        if (lora.has_host_targets() && lora.strength != 0.0f) {
            std::string lerr;
            if (!h3_lora_adaln_compute(lora, w.dims, w, cfg.blocks, ts, lora_adaln, lerr))
                die("LoRA AdaLN: %s", lerr.c_str());
            logf("[LoRA] AdaLN host delta: %d timesteps x %d layers (block=%d final=%d)",
                    lora_adaln.slots, lora_adaln.layers, int(lora_adaln.has_block),
                    int(lora_adaln.has_final));
            if (lora_adaln.has_block) gpu_decode_base = false;
        }
    }
    if (gpu_decode_base) {
        sh.real_side = pre.side.data();
        sh.real_side_bytes = pre.side.size() * sizeof(uint32_t);
        sh.real_normw = w.normw.data();
        logf("real: AdaLN GPU decode-to-table enabled: side %.2f MB, %d layers x 2 x %d normw",
                sh.real_side_bytes / 1e6, pre.layers, s.d);
    }

    // The checkpoint is not read again after this point (the encoder, the prelude
    // and the AdaLN pass were its last users), and holding it hot is what makes the
    // first step swap the reservoir out (PERF_adaln_and_fetch.md).  With the
    // precomputed tables the mmap itself can go: 66 GB of mapping is ~134 MB of page
    // tables, and freeing those at process exit is a huge amount of deferred page
    // work (2026-12-10: the teardown hang that wedged the box - RCU stalls).
    if (!getenv("RT_KEEP_CKPT_CACHE")) {
        if (pre.slots) w.release_shards();
        else w.drop_page_cache();   // the CPU path re-reads the mmap every step
    }
    if (pre.slots) {
        logf("real: AdaLN cache %.2f GiB; VmRSS after checkpoint release %.2f GiB",
                pre.bytes() / 1073741824.0, proc_status_kb("VmRSS:") / 1048576.0);
        if (getenv("RT_ADALN_CACHE_ONLY")) {
            logf("real: RT_ADALN_CACHE_ONLY set; exiting with the AdaLN cache resident");
            std::_Exit(0);
        }
    }

    std::vector<float> v_all(size_t(rc.n_video) * 96), a_all(size_t(rc.n_audio) * 32);
    std::vector<float> x_out_v, x_out_a;
    int last_k = -1;
    for (int k = cfg.step0; k < cfg.step0 + cfg.nsteps; ++k) {
        if (k < 0 || size_t(k) >= rc.ts_v.size()) break;
        const double tk = now_sec();
        if (!rc.begin_step(cfg, k, w, err)) die("step %d: %s", k, err.c_str());
        const double t_case = now_sec();
        std::vector<float> lora_block_delta, lora_final_delta;
        if (lora_adaln.has_block)
            lora_adaln.gather_block(cfg.blocks, rc.T, rc.unique_ts, lora_block_delta);
        if (lora_adaln.has_final)
            lora_adaln.gather_final(rc.T, rc.unique_ts, lora_final_delta);
        // the step's AdaLN / norm_out tables, on the host (one pass over the 50
        // AdaLN projections, memory bound; see real_build_tables)
        const double tt = now_sec();
        RealTables tabs;
        std::vector<uint32_t> pkg_rec;
        std::vector<uint8_t> pkg_h;
        double t_asm = 0.0, t_norm = 0.0;
        const bool gpu_step = pre.slots && gpu_decode_base && rc.T > 0 && rc.T <= kAdalnMaxT && pre.cinfba;
        sh.real_gpu_decode = gpu_step;
        if (pre.slots) {
            if (gpu_step) {
                const double ta = now_sec();
                real_adaln_pack_gpu(pre, cfg.blocks, rc.T, rc.unique_ts, pkg_rec, pkg_h,
                        std::max(1, (int)std::thread::hardware_concurrency() / 4));
                t_asm = now_sec() - ta;
                sh.real_tr = rc.T * 3;
                sh.real_pkg_rec = pkg_rec.data();
                sh.real_pkg_h = pkg_h.data();
                sh.real_tab = nullptr;
                const double tn = now_sec();
                real_ntab_tables(w.dims, rc.T, rc.temb.data(), w, tabs.ntab,
                        lora_final_delta.empty() ? nullptr : lora_final_delta.data());
                t_norm = now_sec() - tn;
            } else {
                tabs.tab.assign(size_t(cfg.blocks) * 6 * kAdalnMaxSlots * s.d, 0.0f);
                const double ta = now_sec();
                real_adaln_assemble(pre, cfg.blocks, rc.T, rc.unique_ts, w.normw.data(), tabs.tab.data(),
                        lora_block_delta.empty() ? nullptr : lora_block_delta.data());
                t_asm = now_sec() - ta;
                const double tn = now_sec();
                real_ntab_tables(w.dims, rc.T, rc.temb.data(), w, tabs.ntab,
                        lora_final_delta.empty() ? nullptr : lora_final_delta.data());
                t_norm = now_sec() - tn;
                sh.real_tab = tabs.tab.data();
            }
        } else {
            real_build_tables(w.dims, cfg.blocks, rc.T, rc.temb.data(), w, tabs,
                    std::max(1, (int)std::thread::hardware_concurrency() / 2),
                    lora_block_delta.empty() ? nullptr : lora_block_delta.data(),
                    lora_final_delta.empty() ? nullptr : lora_final_delta.data());
            sh.real_tab = tabs.tab.data();
        }
        sh.real_ntab = tabs.ntab.data();
        logf("step %d: AdaLN+norm_out tables for %d layers in %.2f s%s", k, cfg.blocks,
                now_sec() - tt, gpu_step ? " (gpu-decode package)" : pre.slots ? " (precomputed)" : "");
        if (pre.slots)
            logf("step %d: AdaLN split: %s %.3f s, norm_out %.2f s", k,
                    gpu_step ? "package" : "assemble", t_asm, t_norm);
        const double t_tables = now_sec();
        for (int c = 0; c < cfg.P; ++c) runs[c]->real_begin_step(rc, k);
        const double t_begin = now_sec();
        for (int c = 0; c < cfg.P; ++c) runs[c]->real_pack_inputs(rc);
        const double t_pack = now_sec();
        for (int c = 0; c < cfg.P; ++c) runs[c]->real_normout_tab(rc, w);
        const double t_normout = now_sec();

        const bool block_stats = getenv("RT_BLOCK_STATS") != nullptr;
        std::vector<std::array<double, 4 * 64>> blk;
        if (block_stats) blk.resize(cfg.P);
        std::vector<std::thread> th;
        std::atomic<int> failed{0};
        for (int c = 0; c < cfg.P; ++c)
            th.emplace_back([&, c]() {
                try {
                    runs[c]->real_run(cfg.blocks, block_stats ? &blk[c][0] : nullptr);
                } catch (const std::exception &e) {
                    logf("card %d failed: %s", c, e.what());
                    failed = 1;
                }
            });
        for (auto &t : th) t.join();
        if (failed) die("step %d: a card failed", k);
        const double t_layers = now_sec();
        // output heads: norm_out + proj_out / audio_proj_out on the block output
        for (int c = 0; c < cfg.P; ++c) runs[c]->real_heads();
        const double t_heads = now_sec();
        if (block_stats) {
            FILE *f = std::fopen((cfg.real_out + "/per_block_" + std::to_string(k) + ".txt").c_str(), "w");
            for (int l = 0; l < cfg.blocks; ++l) {
                double sum = 0, sumsq = 0, mx = 0, n = 0;
                for (int c = 0; c < cfg.P; ++c) {
                    sum += blk[c][size_t(l) * 4 + 0];
                    sumsq += blk[c][size_t(l) * 4 + 1];
                    mx = std::max(mx, blk[c][size_t(l) * 4 + 2]);
                    n += blk[c][size_t(l) * 4 + 3];
                }
                const double mean = sum / n;
                const double var = (sumsq - sum * sum / n) / std::max(1.0, n - 1);
                logf("[BLK] step %d block %d mean %.4f std %.4f absmax %.4f", k, l, mean,
                        std::sqrt(std::max(0.0, var)), mx);
                if (f) std::fprintf(f, "%d %d %.6f %.6f %.6f\n", k, l, mean, std::sqrt(std::max(0.0, var)), mx);
            }
            if (f) std::fclose(f);
        }

        std::fill(v_all.begin(), v_all.end(), 0.0f);
        std::fill(a_all.begin(), a_all.end(), 0.0f);
        for (int c = 0; c < cfg.P; ++c) {
            std::vector<float> v, a;
            runs[c]->real_read(v, a);
            for (size_t i = 0; i < v.size(); ++i) v_all[i] += v[i];
            for (size_t i = 0; i < a.size(); ++i) a_all[i] += a[i];
        }
        // the heads' bias, once, on the assembled rows
        for (int r = 0; r < rc.n_video; ++r)
            for (int j = 0; j < 96; ++j) v_all[size_t(r) * 96 + j] += w.proj_out_b[j];
        for (int r = 0; r < rc.n_audio; ++r)
            for (int j = 0; j < 32; ++j) a_all[size_t(r) * 32 + j] += w.aproj_out_b[j];
        rc.v_video = v_all;
        rc.v_audio = a_all;

        real_schedule_step(rc, k, v_all.data(), a_all.data(), x_out_v, x_out_a);

        const std::string pre = cfg.real_out + "/";
        write_npy2(pre + "v_" + std::to_string(k) + ".npy", v_all, rc.n_video, 96);
        write_npy2(pre + "a_v_" + std::to_string(k) + ".npy", a_all, rc.n_audio, 32);
        write_npy2(pre + "x_out_" + std::to_string(k) + ".npy", x_out_v, rc.n_video, 96);
        write_npy2(pre + "a_x_out_" + std::to_string(k) + ".npy", x_out_a, rc.n_audio, 32);
        last_k = k;
        // anchor pinning: reference visual and soundtrack rows must ride through
        double amax = 0;
        for (int r = 0; r < rc.n_cond; ++r)
            for (int j = 0; j < 96; ++j)
                amax = std::max(amax, double(std::fabs(x_out_v[size_t(r) * 96 + j] -
                                                       rc.x_video[size_t(r) * 96 + j])));
        for (int r = 0; r < rc.n_audio_cond; ++r)
            for (int j = 0; j < 32; ++j)
                amax = std::max(amax, double(std::fabs(x_out_a[size_t(r) * 32 + j] -
                                                       rc.a_audio[size_t(r) * 32 + j])));
        const double t_tail = now_sec();
        logf("step %d: %.1f s, |v| %.4f |a_v| %.4f, anchors moved by %.3g", k, now_sec() - tk,
                [&] {
                    double m = 0;
                    for (float x : v_all) m += std::fabs(x);
                    return m / v_all.size();
                }(),
                [&] {
                    double m = 0;
                    for (float x : a_all) m += std::fabs(x);
                    return m / a_all.size();
                }(),
                amax);
        if (amax != 0.0)
            logf("WARNING step %d: anchor rows are not pinned (max |dx| %.3g)", k, amax);
        logf("step %d: host split: case +%.3f tables +%.3f begin +%.3f pack +%.3f normout_tab "
             "+%.3f layers %.2f heads %.2f tail %.2f",
                k, t_case - tk, t_tables - t_case, t_begin - t_tables, t_pack - t_begin,
                t_normout - t_pack, t_layers - t_normout, t_heads - t_layers, t_tail - t_heads);
        if (cfg.real_rollout) {
            // The next step's noisy latent is this step's scheduler output.
            rc.x_video = x_out_v;
            rc.a_audio = x_out_a;
            if (k + 1 < cfg.step0 + cfg.nsteps && k + 1 < int(rc.ts_v.size()))
                logf("rollout: step %d x_out becomes step %d x_in", k, k + 1);
        }
        // per-phase split of the step (the real path had no breakdown at all, so
        // "the ring is 60 % of the step" was an inference): card 0's counters, the
        // three cards run in lockstep and only differ in the padded tail.
        {
            const Counters &k0 = runs[0]->cnt;
            const int nl = std::max(1, k0.layers);
            logf("step %d: card0 %.1f ms/layer = fetch %.1f (stage-wait %.1f) + ada %.2f + "
                 "norm %.2f + qkv %.1f + qk %.1f + pack %.1f + d2h %.1f + wait %.1f + h2d %.1f + "
                 "attn %.1f + o(d2h %.1f wait %.1f h2d %.1f) + out %.1f + ffn %.1f + res %.2f",
                    k, k0.total_ms / nl, k0.fetch_ms / nl, k0.stage_ms / nl, k0.ada_ms / nl,
                    k0.norm_ms / nl, k0.qkv_ms / nl, k0.qk_ms / nl, k0.pack_ms / nl, k0.d2h_ms / nl,
                    k0.wait_ms / nl, k0.h2d_ms / nl, k0.attn_ms / nl, k0.d2ho_ms / nl,
                    k0.waito_ms / nl, k0.h2do_ms / nl, k0.out_ms / nl, k0.ffn_ms / nl,
                    k0.res_ms / nl);
            logf("step %d: card0 host traffic/layer: W %.1f MB, A2A tx %.1f MB rx %.1f MB "
                 "(fetch %.2f GB/s)", k,
                    double(k0.w_bytes) / nl / 1e6, double(k0.a2a_tx) / nl / 1e6,
                    double(k0.a2a_rx) / nl / 1e6,
                    double(k0.w_bytes) / nl / (k0.fetch_ms / nl) / 1e6);
            if (k0.qkv_tx_raw || k0.qkv_rx_raw) {
                const double nrec = double(k0.qkv_tx_payload / 12);
                logf("step %d: card0 QKV cinfba/layer: tx raw %.1f -> payload %.1f + side "
                     "%.1f MB (%zu escapes total, %.3f%%, %zu raw-fallback total); rx raw %.1f -> payload "
                     "%.1f + side %.1f MB; codec enc %.2f dec %.2f ms",
                        k, double(k0.qkv_tx_raw) / nl / 1e6,
                        double(k0.qkv_tx_payload) / nl / 1e6,
                        double(k0.qkv_tx_side) / nl / 1e6, k0.qkv_esc,
                        nrec > 0 ? 100.0 * double(k0.qkv_esc) / nrec : 0.0,
                        k0.qkv_raw_fallback, double(k0.qkv_rx_raw) / nl / 1e6,
                        double(k0.qkv_rx_payload) / nl / 1e6,
                        double(k0.qkv_rx_side) / nl / 1e6,
                        k0.qkv_enc_ms / nl, k0.qkv_dec_ms / nl);
            }
        }
        // Optional per-card phase split for diagnosing A2A barrier skew (see
        // RESEARCH_a2a_wait.md): one card that arrives late makes every other
        // card's wait_ms large.  The card0 summary above can hide that.
        if (getenv("RT_CARD_STATS")) {
            for (int cc = 0; cc < cfg.P; ++cc) {
                const Counters &kc = runs[cc]->cnt;
                const int nlc = std::max(1, kc.layers);
                logf("step %d: card%d %.1f ms/layer = fetch %.1f + stage %.1f + ada %.2f + "
                     "norm %.2f + qkv %.1f + pack %.1f + d2h %.1f + wait %.1f + h2d %.1f + "
                     "attn %.1f + o(d2h %.1f wait %.1f h2d %.1f) + out %.1f + ffn %.1f + "
                     "res %.2f (qkv_enc %.2f dec %.2f)",
                        k, cc, kc.total_ms / nlc, kc.fetch_ms / nlc, kc.stage_ms / nlc,
                        kc.ada_ms / nlc, kc.norm_ms / nlc, kc.qkv_ms / nlc, kc.pack_ms / nlc,
                        kc.d2h_ms / nlc, kc.wait_ms / nlc, kc.h2d_ms / nlc, kc.attn_ms / nlc,
                        kc.d2ho_ms / nlc, kc.waito_ms / nlc, kc.h2do_ms / nlc, kc.out_ms / nlc,
                        kc.ffn_ms / nlc, kc.res_ms / nlc, kc.qkv_enc_ms / nlc,
                        kc.qkv_dec_ms / nlc);
            }
        }
    }

    if (getenv("RT_QKV_HIST"))
        for (auto &r : runs) r->write_qkv_hist(cfg.real_out);

    // ---- M5: decode the last denoise step with the VAEs -----------------------
    if (cfg.vae_decode) {
        if (last_k < 0) {
            logf("M5: --vae-decode requested, but no denoise step ran; skipping decode");
        } else {
            if (last_k != int(rc.ts_v.size()) - 1)
                logf("M5: WARNING last step is %d (the schedule ends at %d); decoding it anyway",
                     last_k, int(rc.ts_v.size()) - 1);
            const std::string decdir = cfg.real_out + "/decode_" + std::to_string(last_k);
            ::mkdir(decdir.c_str(), 0755);
            logf("M5: decoding step %d -> %s", last_k, decdir.c_str());

            // The real path holds ~6.8 GiB/card (20.5 GiB total) until teardown; the
            // VAE needs ~5.3 GiB/card.  Free the denoise state first (the same
            // per-object release that is normally skipped by the fast exit).
            const double tr = now_sec();
            for (auto &r : runs) r->shutdown();
            runs.clear();
            host_send.clear();
            sh.host_send.clear();
            res.host.free();
            pre.clear();
            bool shards_mapped = false;
            for (auto &sh : w.shards)
                if (sh->map_bytes) { shards_mapped = true; break; }
            if (shards_mapped) w.release_shards();
            logf("M5: released denoise device/host state in %.1f s", now_sec() - tr);

            err.clear();
            double t_decode = now_sec();
            vae::DecodeStats dst;
            // The target video rows follow every reference visual row in the
            // video-modality order.  The decoder takes the generated rows
            // directly (skip_first=0) and builds the spatial tile plan from the
            // target latent geometry.
            const int gen_latents = rc.target_latent_t;
            logf("M5: video latent geometry: %dx%d, %d generated frames, %d conditioning modality rows",
                 rc.target_latent_w, rc.target_latent_h, gen_latents, rc.n_cond);
            if (!vae::decode_video(z, cfg.vae_model,
                                   x_out_v.data() + size_t(rc.n_cond) * 96, cfg.P,
                                   decdir + "/pixels_rt.npy", decdir + "/pixels_rt_fp32.npy", dst,
                                   err, gen_latents, 0, cfg.vae_image, rc.target_latent_h,
                                   rc.target_latent_w))
                die("M5 video decode: %s", err.c_str());
            t_decode = now_sec() - t_decode;
            logf("M5: video decode %.1f s total = unpat %.1f + build %.1f + runners %.1f + "
                 "decode %.1f (stitch %.1f) + write %.1f",
                 t_decode, dst.unpat_s, dst.build_s, dst.init_s, dst.decode_s, dst.stitch_s,
                 dst.write_s);
            if (!cfg.vae_ref.empty()) report_video_ref(decdir, cfg.vae_ref);

            double asec = 0;
            err.clear();
            if (!vae::decode_audio(z, cfg.audio_vae_model,
                                   x_out_a.data() + size_t(rc.n_audio_cond) * 32,
                                   decdir + "/audio_rt.npy", &asec, err, rc.target_audio_t))
                die("M5 audio decode: %s", err.c_str());
            logf("M5: audio decode %.1f s", asec);
            if (!cfg.audio_ref.empty())
                report_audio_ref(decdir + "/audio_rt.npy", cfg.audio_ref);
        }
    }

    // ---- exit -----------------------------------------------------------------
    // The explicit teardown (~2-12 GiB of USM freed one zeMemFree at a time, then a
    // zeContextDestroy) is the only place this runtime has ever hung, and a hang
    // there leaves the card unusable for every later process and has wedged the
    // whole box (RCU stalls, 2026-12-10: power cycle only).  Nothing in it is
    // needed: the outputs are on disk and closed, and the kernel reclaims the
    // process's memory on exit through the path every killed process takes.  So the
    // default is to leave; RT_SLOW_EXIT=1 runs the teardown (instrumented) for
    // debugging.
    const double t_exit = now_sec();
    // how much address space are we about to hand to do_exit()?  (this is the number
    // the early checkpoint release exists to shrink: a 61.7 GiB mapping is ~16.7M
    // PTEs, whose freeing is what a teardown-time RCU stall was made of)
    auto vmstat = [](const char *key) -> long {
        FILE *f = std::fopen("/proc/self/status", "r");
        if (!f) return -1;
        char line[256];
        long v = -1;
        while (std::fgets(line, sizeof line, f))
            if (!std::strncmp(line, key, std::strlen(key))) { v = std::atol(line + std::strlen(key)); break; }
        std::fclose(f);
        return v;
    };
    if (cfg.vae_decode && last_k >= 0)
        logf("M5: wrote %s/decode_%d/{pixels_rt.npy,pixels_rt_fp32.npy,audio_rt.npy}",
             cfg.real_out.c_str(), last_k);
    if (!getenv("RT_SLOW_EXIT")) {
        logf("real: wrote %s/v_*.npy, x_out_*.npy", cfg.real_out.c_str());
        logf("real: fast exit after %.1f s of prelude+steps+decode; leaving VmRSS %.1f GB, VmPTE %.1f MB "
             "for do_exit (RT_SLOW_EXIT=1 runs the explicit teardown)", now_sec() - t_load,
                vmstat("VmRSS:") / 1048576.0, vmstat("VmPTE:") / 1024.0);
        logf("real: process peaks: device %.2f GiB, pinned host %.2f GiB, VmHWM %.2f GiB",
                g_dev_peak_bytes / 1073741824.0, g_host_pinned_peak_bytes / 1073741824.0,
                vmstat("VmHWM:") / 1048576.0);
        std::fflush(nullptr);
        std::_Exit(0);
    }
    logf("[teardown] releasing %zu cards (%.2f GiB of device buffers)",
            runs.size(), g_dev_bytes / 1073741824.0);
    for (auto &r : runs) r->shutdown();
    runs.clear();
    logf("[teardown] cards released, %.2f GiB USM freed", g_dev_bytes / 1073741824.0);
    host_send.clear();
    logf("[teardown] A2A staging released, %.2f GiB pinned left", g_host_pinned_bytes / 1073741824.0);
    res.host.free();
    logf("[teardown] reservoir released");
    z.shutdown();
    logf("[teardown] device context destroyed");
    logf("real: wrote %s/v_*.npy, x_out_*.npy", cfg.real_out.c_str());
    logf("real: teardown took %.1f s", now_sec() - t_exit);
    return 0;
}
