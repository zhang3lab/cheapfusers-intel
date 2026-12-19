// main.cpp -- run the v1 host-staged async Ulysses pipeline on P cards.
#include <sys/stat.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <thread>

#include "card.h"
#include "l0.h"
#include "weights.h"

int run_real(Config &cfg);   // real_main.cpp

static Config parse(int argc, char **argv) {
    Config c;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { return std::string(argv[++i]); };
        if (a == "--cards") c.P = std::stoi(nx());
        else if (a == "--seq") c.S = std::stoi(nx());
        else if (a == "--layers") c.layers = std::stoi(nx());
        else if (a == "--steps") c.steps = std::stoi(nx());
        else if (a == "--resident") c.resident = std::stoi(nx());
        else if (a == "--cache-gib") c.cache_gib = std::stod(nx());
        else if (a == "--vram") c.vram_gib = std::stod(nx());
        else if (a == "--chunk") c.chunk = std::stoi(nx());
        else if (a == "--warmup") c.warmup = std::stoi(nx());
        else if (a == "--seed") c.seed = (unsigned)std::stoul(nx());
        else if (a == "--out") c.out = nx();
        else if (a == "--bins") c.kernels = nx();
        else if (a == "--attn-bins") c.attn_bins = nx();
        else if (a == "--attn-segments") c.attn_segments = std::stoi(nx());
        else if (a == "--overlap-fetch") c.overlap_fetch = 1;
        else if (a == "--qkv-cinfba") c.qkv_cinfba = 1;
        else if (a == "--no-qkv-cinfba") c.qkv_cinfba = 0;
        else if (a == "--no-h3-block") c.h3_block = 0;
        else if (a == "--dump-x") c.dump_input = 1;
        else if (a == "--input-scale") c.input_scale = std::stod(nx());
        else if (a == "--weight-scale") c.weight_scale = std::stod(nx());
        else if (a == "--dump-planes") c.dump_planes = 1;
        else if (a == "--dump-inter") c.dump_inter = 1;
        else if (a == "--real") c.real = 1;
        else if (a == "--rollout") c.real_rollout = 1;
        else if (a == "--model") c.real_model = nx();
        else if (a == "--case") c.real_case = nx();
        else if (a == "--steps-dir") c.real_steps_dir = nx();
        else if (a == "--real-out") c.real_out = nx();
        else if (a == "--step") c.step0 = std::stoi(nx());
        else if (a == "--nsteps") c.nsteps = std::stoi(nx());
        else if (a == "--blocks") c.blocks = std::stoi(nx());
        else if (a == "--vae-decode") c.vae_decode = 1;
        else if (a == "--vae") c.vae_model = nx();
        else if (a == "--vae-image") c.vae_image = nx();
        else if (a == "--audio-vae") c.audio_vae_model = nx();
        else if (a == "--vae-ref") c.vae_ref = nx();
        else if (a == "--audio-ref") c.audio_ref = nx();
        else if (a == "--dump-tables") c.dump_tables = 1;
        else if (a == "--weight-pkg") c.weight_pkg = nx();
        else if (a == "--adaln-pkg") c.adaln_pkg = nx();
        else if (a == "--dump-weight-pkg") c.dump_weight_pkg = nx();
        else if (a == "--dump-adaln-pkg") c.dump_adaln_pkg = nx();
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); std::exit(2); }
    }
    return c;
}

int main(int argc, char **argv) {
    Config cfg = parse(argc, argv);
    if (cfg.real) return run_real(cfg);
    if (cfg.attn_bins.empty())
        // build/den = gen_prod with the per-token `den` export (split ABI);
        // prod/out is the pre-den build and only works with `whole`/`chain`.
        cfg.attn_bins = "build/den";
    Shapes s = make_shapes(cfg);

    logf("async Ulysses v1: P=%d S=%d layers=%d steps=%d resident=%d chunk=%d h3block=%d", cfg.P,
            cfg.S, cfg.layers, cfg.steps, cfg.resident, cfg.chunk, cfg.h3_block);
    logf("shapes: d=%d di=%d F=%d heads=%d dh=%d  tokens/card max=%d heads/card max=%d",
            s.d, s.di, s.F, s.H, s.dh, s.max_tpc, s.max_heads);
    logf("per-layer streams: qkv %.1f MB, out %.1f MB, ff %.1f MB, down %.1f MB = %.1f MB",
            s.w_qkv / 1e6, s.w_out / 1e6, s.w_ff / 1e6, s.w_down / 1e6, s.w_layer / 1e6);

    Ze z;
    z.init(cfg.P);
    if ((int)z.cards.size() < cfg.P) die("need %d cards, found %zu", cfg.P, z.cards.size());

    // cache budget: VRAM minus the fixed buffers of this implementation
    size_t fixed = fixed_device_bytes(s, gemm_dst_bf16(), cfg.h3_block != 0);
    if (cfg.overlap_fetch) fixed += s.w_scratch;   // double-buffered weight scratch
    size_t budget = size_t(cfg.vram_gib * 1073741824.0);
    size_t margin = 220u << 20;   // driver + misc
    size_t cache_budget = budget > fixed + margin ? budget - fixed - margin : 0;
    if (cfg.cache_gib >= 0) cache_budget = size_t(cfg.cache_gib * 1073741824.0);
    logf("device fixed buffers %.2f GiB, cache budget %.2f GiB", fixed / 1073741824.0,
            cache_budget / 1073741824.0);

    Reservoir res;
    // reserve room for the pinned A2A staging in the (8 GiB) memlock budget
    size_t pin_limit = getenv("RT_PIN_GIB") ? size_t(atof(getenv("RT_PIN_GIB")) * 1073741824.0) : 0;
    res.build(z, s, cfg.resident, cache_budget, cfg.seed, pin_limit);

    A2A a2a = make_a2a(s);
    std::vector<Buf> host_send(cfg.P);
    for (int c = 0; c < cfg.P; ++c) host_send[c].host_alloc(z, a2a.max_bytes, "a2a_pinned");
    logf("pinned A2A staging: %.2f GiB total", g_host_pinned_bytes / 1073741824.0);

    Barrier bar_qkv, bar_o;
    Shared sh;
    sh.z = &z; sh.cfg = &cfg; sh.s = &s; sh.w = &res; sh.a2a = &a2a;
    sh.wlayout = &res.layout;
    sh.bar_qkv = &bar_qkv; sh.bar_o = &bar_o;
    for (auto &b : host_send) sh.host_send.push_back(&b);

    std::vector<std::unique_ptr<CardRun>> runs;
    for (int c = 0; c < cfg.P; ++c) {
        runs.emplace_back(new CardRun);
        runs[c]->init(sh, c);
    }
    logf("device allocations: %.2f GiB total, %.0f MiB per card", g_dev_bytes / 1073741824.0,
            g_dev_bytes / 1048576.0 / cfg.P);
    logf("pinned host memory: %.2f GiB total (A2A staging + per-card weight ring)",
            g_host_pinned_bytes / 1073741824.0);

    for (int c = 0; c < cfg.P; ++c) runs[c]->warm_cache();
    for (int c = 0; c < cfg.P; ++c) runs[c]->upload_input();

    if (cfg.dump_planes) {
        ::mkdir(cfg.out.c_str(), 0755);
        // a real QKV pass, then the A2A, then the dumps: this is the check that
        // the host-staged QKV/O gathers reproduce the P=1 planes bit for bit.
        for (int c = 0; c < cfg.P; ++c) runs[c]->fetch_weights(0);
        for (int c = 0; c < cfg.P; ++c) runs[c]->gemm_qkv();
        for (int c = 0; c < cfg.P; ++c) runs[c]->pack_a2a();
        for (int c = 0; c < cfg.P; ++c) runs[c]->dump_planes(cfg.out, "planes");
        for (int c = 0; c < cfg.P; ++c) runs[c]->d2h_qkv();
        for (int c = 0; c < cfg.P; ++c) runs[c]->h2d_qkv();
        for (int c = 0; c < cfg.P; ++c) runs[c]->dump_planes(cfg.out, "planes_recv");
        for (int c = 0; c < cfg.P; ++c) runs[c]->attention();
        for (int c = 0; c < cfg.P; ++c) runs[c]->dump_o(cfg.out);
        for (auto &r : runs) r->shutdown();
        // Release the per-card buffers while the Level Zero context is still alive
        // (the normal run path exits without teardown unless RT_SLOW_EXIT is set).
        runs.clear();
        z.shutdown();
        return 0;
    }

    double t0 = now_sec();
    std::vector<std::thread> th;
    for (int c = 0; c < cfg.P; ++c)
        th.emplace_back([&, c]() {
            try {
                runs[c]->run(cfg.steps, cfg.layers, cfg.warmup);
            } catch (const std::exception &e) {
                logf("card %d failed: %s", c, e.what());
                sh.failed = 1;
            }
        });
    for (auto &x : th) x.join();
    double wall = now_sec() - t0;
    if (sh.failed) die("run failed");

    // ---- report ----
    double max_total = 0, sum_total = 0;
    Counters agg;
    for (int c = 0; c < cfg.P; ++c) {
        Counters &k = runs[c]->cnt;
        double per_layer = k.total_ms / std::max(1, k.layers);
        max_total = std::max(max_total, per_layer);
        sum_total += per_layer;
        logf("card %d: layer %.2f ms = fetch %.1f (stage-wait %.1f) + norm %.1f + qkv %.1f "
             "+ qk %.1f + pack %.1f + d2h %.1f + wait %.1f + h2d %.1f + attn %.1f "
             "+ o(d2h %.1f wait %.1f h2d %.1f) + out %.1f + ffn %.1f + res %.1f",
                c, per_layer, k.fetch_ms / k.layers, k.stage_ms / k.layers,
                k.norm_ms / k.layers, k.qkv_ms / k.layers, k.qk_ms / k.layers,
                k.pack_ms / k.layers,
                k.d2h_ms / k.layers, k.wait_ms / k.layers, k.h2d_ms / k.layers,
                k.attn_ms / k.layers, k.d2ho_ms / k.layers, k.waito_ms / k.layers,
                k.h2do_ms / k.layers, k.out_ms / k.layers, k.ffn_ms / k.layers,
                k.res_ms / k.layers);
        logf("card %d: host bytes/layer: W %.1f MB, A2A tx %.1f MB rx %.1f MB", c,
                double(k.w_bytes) / k.layers / 1e6, double(k.a2a_tx) / k.layers / 1e6,
                double(k.a2a_rx) / k.layers / 1e6);
        if (k.qkv_tx_raw || k.qkv_rx_raw) {
            const double nrec = double(k.qkv_tx_payload / 12);
            logf("card %d: QKV cinfba/layer: tx raw %.1f -> payload %.1f + side %.1f MB "
                 "(%zu escapes total, %.3f%%, %zu raw-fallback total); rx raw %.1f -> payload %.1f + side "
                 "%.1f MB; codec enc %.2f dec %.2f ms",
                    c, double(k.qkv_tx_raw) / k.layers / 1e6,
                    double(k.qkv_tx_payload) / k.layers / 1e6,
                    double(k.qkv_tx_side) / k.layers / 1e6, k.qkv_esc,
                    nrec > 0 ? 100.0 * double(k.qkv_esc) / nrec : 0.0, k.qkv_raw_fallback,
                    double(k.qkv_rx_raw) / k.layers / 1e6,
                    double(k.qkv_rx_payload) / k.layers / 1e6,
                    double(k.qkv_rx_side) / k.layers / 1e6,
                    k.qkv_enc_ms / k.layers, k.qkv_dec_ms / k.layers);
        }
        (void)agg;
    }
    double step_s = max_total / 1000.0 * 50.0;
    logf("makespan/layer (max over cards) %.2f ms  (mean %.2f)", max_total, sum_total / cfg.P);
    logf("wall %.2f s for %d steps x %d layers; projected 50-layer step %.2f s, 30 steps %.2f min",
            wall, cfg.steps, cfg.layers, step_s, step_s * 30 / 60.0);
    logf("cache hit %.1f%% (%.2f GiB of %.2f GiB resident)", res.layout.hit * 100,
            res.layout.cache_total / 1073741824.0, s.w_total / 1073741824.0);

    // ---- dump outputs for the P=1 vs P>1 comparison ----
    std::string dir = cfg.out;
    ::mkdir(dir.c_str(), 0755);
    std::vector<uint16_t> all(size_t(s.S) * s.d);
    for (int c = 0; c < cfg.P; ++c) {
        std::vector<uint16_t> y;
        runs[c]->download_output(y);
        std::memcpy(all.data() + size_t(s.t0[c]) * s.d, y.data(), y.size() * 2);
    }
    std::string path = dir + fmt("/y_p%d.bin", cfg.P);
    FILE *f = std::fopen(path.c_str(), "wb");
    if (!f) die("cannot write %s", path.c_str());
    std::fwrite(all.data(), 2, all.size(), f);
    std::fclose(f);
    logf("wrote %s (%.1f MB)", path.c_str(), all.size() * 2 / 1e6);

    // A2A self-check: the planes must hold exactly the source slices.
    if (cfg.P > 1) logf("note: P=1 vs P=%d bitwise check: run rt/build/rt --cards 1 ... and compare y_p1.bin with y_p%d.bin", cfg.P, cfg.P);

    // Same reasoning as run_real(): the explicit teardown is the only place this
    // runtime has ever hung (a hang there once wedged the whole box), the output is
    // already written, and process exit reclaims everything.  RT_SLOW_EXIT=1 runs it.
    if (!getenv("RT_SLOW_EXIT")) {
        std::fflush(nullptr);
        std::_Exit(0);
    }
    logf("[teardown] releasing %zu cards (%.2f GiB of device buffers)", runs.size(),
            g_dev_bytes / 1073741824.0);
    for (auto &r : runs) r->shutdown();
    runs.clear();
    logf("[teardown] cards released");
    host_send.clear();
    res.host.free();
    logf("[teardown] host memory released");
    z.shutdown();
    logf("[teardown] device context destroyed");
    return 0;
}
