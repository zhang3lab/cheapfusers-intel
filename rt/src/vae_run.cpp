// vae_run.cpp -- the VAE tile-clip pipeline (M3/M4).
#include "vae_run.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>

#include "real_io.h"

namespace vae {

// vae/config.json: latents_mean / latents_std (the packed x_out rows are in the
// checkpoint's normalised latent space).
const float kLatMean[kLatent] = {
    0.858090341f, -0.960659146f, 1.06616402f, -0.509032547f, -0.272758186f, -1.36754143f,
    -0.255325496f, -0.269075543f, -0.537684083f, -0.0464097299f, 0.665737033f, 0.196901277f,
    -0.546060801f, -0.403534204f, -0.236830249f, 0.259284526f, -0.301339447f, 0.211341992f,
    -1.12068486f, 0.358193338f, -0.0422514379f, 0.260482997f, 0.228640929f, 0.705603182f};
const float kLatStd[kLatent] = {
    1.22237742f, 1.27672637f, 1.68317747f, 1.75494552f, 1.56362164f, 2.19414353f, 0.965313792f,
    1.0569886f, 0.841948926f, 0.772995293f, 1.89559376f, 0.946841836f, 0.799680948f, 0.449889004f,
    0.719739974f, 0.693629324f, 2.96109509f, 2.76941991f, 3.04961848f, 2.10880542f, 3.27622628f,
    3.1627357f, 2.2816813f, 2.61278439f};

void unpatchify(const float *rows96, float *z, int lat_frames, int skip_first,
                int latent_h, int latent_w) {
    const int half_h = latent_h / 2, half_w = latent_w / 2;   // packed patches per frame
    const size_t frame_patches = size_t(half_h) * size_t(half_w);
    const size_t frame_cells = size_t(latent_h) * size_t(latent_w);
    for (int t = 0; t < lat_frames; ++t) {
        const float *fr = rows96 + size_t(t + skip_first) * frame_patches * 96;   // skip a conditioning keyframe
        for (int a = 0; a < half_h; ++a)
            for (int b = 0; b < half_w; ++b) {
                const float *v = fr + (size_t(a) * size_t(half_w) + b) * 96;
                for (int ch = 0; ch < kLatent; ++ch) {
                    float *dst = z + (size_t(ch) * size_t(lat_frames) + t) * frame_cells;
                    const float s = kLatStd[ch], m = kLatMean[ch];
                    for (int dy = 0; dy < 2; ++dy)
                        for (int dx = 0; dx < 2; ++dx)
                            dst[(a * 2 + dy) * latent_w + b * 2 + dx] = v[ch * 4 + dy * 2 + dx] * s + m;
                }
            }
    }
}

namespace {

// The FFN gate+up GEMM (M x 2048 : 2048 x 16384) is the only matmul in the decoder
// whose output is big enough (m*n > 8 MiB) that oneDNN's `jit:xe_hp:gemm` has to
// repack A and B into a scratchpad before the GEMM.  That is fine, except that the
// pack kernel and the GEMM are issued without anything ordering them, so the result
// depends on the command list really being in-order.  Ours was not: `l0.cpp` created
// the queue without ZE_COMMAND_QUEUE_FLAG_IN_ORDER, and oneDNN's
// stream_impl_t::init_flags() assumes in_order unconditionally (it cannot query it),
// so the GEMM occasionally read a packed panel that was not finished -- a 4-row x
// ~8k-column band of ff1, which then propagated through the rest of the block chain
// and made "the same decode twice" stop being bitwise.
//   The correctness fix is the queue flag in l0.cpp (that took the decoder block
//   from 11/36 jittering block-executions to 0/60, with this GEMM unpinned).
//   The gemmstone token is still a win only on the 1-clip tail pass (M=1824):
//   measured 12-13: paired M=3648 0.4445 s without token vs 0.4539 s with it,
//   tail M=1824 0.2896 s vs 0.2643 s.  A full run is 140 paired + 28 tail passes,
//   so it is now tail-only; the paired path exercises oneDNN's repack path again
//   and no longer hides a broken queue-ordering contract.
// RT_FFN1_TOKEN=0/none disables the tail token; any other non-empty value forces
// that token for every M (A/B only).
const char *tok_ff1(int rows) {
    static const char *custom = [] () -> const char * {
        const char *e = getenv("RT_FFN1_TOKEN");
        if (!e) return nullptr;
        if (!*e || std::string(e) == "0" || std::string(e) == "none") return "";
        return e;
    }();
    if (custom) return *custom ? custom : nullptr;
    static const char *tail = "gemm HHS NNN 32 32 1 0 sB16{cc} sB16#0,4{cc} aB#8,0{cc/bb} cab4 ks16 "
                              "wg 8x8 sys dw kc1 k64 grf256 sn vav di sr nch cc bo mnk fm l4 "
                              "pab bm524288 bn524288 bk16777216";
    return rows == kClipRows ? tail : nullptr;
}

void upload_chunked(DevImage &img, Ze &z, Card &c, const void *src, size_t total) {
    const size_t n = (total + img.chunk - 1) / img.chunk;
    img.bufs.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const size_t off = i * img.chunk;
        const size_t len = std::min(img.chunk, total - off);
        img.bufs[i].dev_alloc(z, c.dev, len, "vae_w");
        copy_h2d(c, img.bufs[i].p, reinterpret_cast<const char *>(src) + off, len);
    }
    submit_wait(c);
}

}  // namespace

void DevImage::upload(Ze &ze_, Card &c, const void *src, size_t total) {
    upload_chunked(*this, ze_, c, src, total);
}

bool Runner::init(Ze &z, Card &c, Gemm &g, const std::string &vae_dir, const char *bins,
                  int nthreads, std::string &err) {
    if (!vae::build(vae_dir, own, vae::kBlocks, nthreads, err)) return false;
    return init(z, c, g, own, bins, err);
}

bool Runner::init(Ze &z, Card &c, Gemm &g, const VaeWeights &weights, const char *bins,
                  std::string &err) {
    ze = &z;
    card = &c;
    gemm = &g;
    vw = &weights;
    wimg.upload(z, c, vw->w.data(), vae::kF16Bytes);
    wf32.dev_alloc(z, c.dev, vae::kF32Bytes, "vae_s");
    copy_h2d(c, wf32.p, vw->s.data(), vae::kF32Bytes);
    bff1b.dev_alloc(z, c.dev, vw->b_ff1_f16.size() * 2, "b_ff1_f16");
    copy_h2d(c, bff1b.p, vw->b_ff1_f16.data(), vw->b_ff1_f16.size() * 2);
    submit_wait(c);

    mod.load(z, c.dev, bins);
    k_norm = Kernel{mod.kernel("vae_rms_norm")};
    k_qk = Kernel{mod.kernel("vae_qk_rope")};
    k_cast = Kernel{mod.kernel("vae_cast_f16")};
    k_attn = Kernel{mod.kernel("vae_attn")};
    k_silu = Kernel{mod.kernel("vae_silu_mul")};
    k_res = Kernel{mod.kernel("vae_res_scale")};
    k_ln = Kernel{mod.kernel("vae_layer_norm")};
    k_qk_pad = Kernel{mod.kernel("vae_qk_rope_pad")};
    k_v_pad = Kernel{mod.kernel("vae_cast_v_pad")};
    k_blend = Kernel{mod.kernel("vae_tile_blend")};
    k_res_rms = Kernel{mod.kernel("vae_res_rms")};
    k_res_ln = Kernel{mod.kernel("vae_res_ln")};
    k_norm_seq = Kernel{mod.kernel("vae_rms_norm_seq")};
    k_res_rms_seq = Kernel{mod.kernel("vae_res_rms_seq")};
    k_norm_v = Kernel{mod.kernel("vae_rms_norm_v")};
    k_res_rms_v = Kernel{mod.kernel("vae_res_rms_v")};
    k_copy16 = Kernel{mod.kernel("vae_copy16")};

    const size_t f32n = size_t(rows) * kD * 4, f16n = size_t(rows) * kD * 2;
    h.dev_alloc(z, c.dev, f32n, "h");
    norm.dev_alloc(z, c.dev, f16n, "norm");
    q.dev_alloc(z, c.dev, f32n, "q");
    k.dev_alloc(z, c.dev, f32n, "k");
    v.dev_alloc(z, c.dev, f32n, "v");
    qh.dev_alloc(z, c.dev, f16n, "qh");
    kh.dev_alloc(z, c.dev, f16n, "kh");
    vh.dev_alloc(z, c.dev, f16n, "vh");
    attn.dev_alloc(z, c.dev, f16n, "attn");
    o.dev_alloc(z, c.dev, f32n, "o");
    ff1.dev_alloc(z, c.dev, size_t(rows) * kFF * 2, "ff1");
    // Diagnostic-only: VAE_JIT_CONFIRM copies the largest probed stage buffer
    // (ff1) through this, and VAE_DBG_KEEP_A1 keeps the stage-0 norm here.  Normal
    // decodes never touch it, so allocate it on demand instead of always paying
    // 114 MiB/card at the default rows = kMaxRows.
    if (getenv("VAE_JIT_CONFIRM") || getenv("VAE_DBG_KEEP_A1"))
        ncopy.dev_alloc(z, c.dev, size_t(rows) * kFF * 2, "ncopy");
    sw.dev_alloc(z, c.dev, size_t(rows) * kFFDown * 2, "swiglu");
    ff2.dev_alloc(z, c.dev, f32n, "ff2");
    proj.dev_alloc(z, c.dev, size_t(rows) * 3072 * 4, "proj");
    // padded (D128) q/k/v for the denoiser attention: [nclips * kClipRows + 32][3*32*128]
    // bf16.  The +32 tail absorbs the Q pack's 1856-row read past the last clip, and
    // the whole buffer is zeroed once: the per-clip key-pad rows (kRowsPerClip ..
    // kClipRows) are never written by the pad kernels, so they stay exactly 0.
    const int qkv_rows = kMaxRows + 32;
    qkv.dev_alloc(z, c.dev, size_t(qkv_rows) * 3 * ProdAttn::kHeads * ProdAttn::kPD * 2, "qkv");
    fill_zero(c, qkv.p, size_t(qkv_rows) * 3 * ProdAttn::kHeads * ProdAttn::kPD * 2);
    const char *attn_mode = getenv("VAE_ATTN");
    use_prod = !(attn_mode && std::string(attn_mode) == "naive");
    // Default is the D64 native kernel (prod/out_den64 -> build/den64, TODO_09
    // stage A): same planes and the same 9-argument ABI, the kernel simply stops
    // reading and accumulating the zero-padded upper half of every head.  Its
    // output is bit-identical to D128 in the full decode as well as in the unit
    // test (same sha256), and the attention partials get cheaper.
    // VAE_ATTN=d128 (alias "pad") restores the padded D128 path for A/B.
    const bool attn_d64 =
            !(attn_mode && (std::string(attn_mode) == "d128" || std::string(attn_mode) == "pad"));
    if (use_prod &&
        !prod.init(z, c, attn_d64 ? "build/den64" : "build/den", "build/kernels/pack_dg2.bin",
                   mod, kRowsPerClip, kClipsPerPass, err))
        return false;
    ha.dev_alloc(z, c.dev, size_t(kClipsPerPass) * kTokens * kLatent * 4, "a");
    cosb.dev_alloc(z, c.dev, size_t(kRowsPerClip) * kRope * 4, "cos");
    sinb.dev_alloc(z, c.dev, size_t(kRowsPerClip) * kRope * 4, "sin");
    hcos.host_alloc(z, size_t(kRowsPerClip) * kRope * 4, "hcos");
    hsin.host_alloc(z, size_t(kRowsPerClip) * kRope * 4, "hsin");
    // the pass-local frame buffer (2 clips x 17 frames) + the 5-frame raw overlap
    tile.dev_alloc(z, c.dev, size_t(kClipsPerPass * kNewFrames) * kTilePixels * 3 * 4, "tile");
    ov[0].dev_alloc(z, c.dev, size_t(kFrameOverlap) * kTilePixels * 3 * 4, "ov0");
    ov[1].dev_alloc(z, c.dev, size_t(kFrameOverlap) * kTilePixels * 3 * 4, "ov1");

    // RoPE tables: per-axis 2*(i+0.5)/size - 1, suffix at 0, 2pi*pos*inv_freq, tile(2).
    float *cs = static_cast<float *>(hcos.p), *sn = static_cast<float *>(hsin.p);
    float inv[8];
    for (int j = 0; j < 8; ++j) inv[j] = 1.0f / std::pow(100.0f, 0.125f * float(j));
    for (int m = 0; m < kRowsPerClip; ++m) {
        float pos[3] = {0, 0, 0};
        if (m < kTokens) {
            const int t = m / (kTH * kTW), hh = (m / kTW) % kTH, ww = m % kTW;
            pos[0] = 2.0f * (float(t) + 0.5f) / float(kFrames) - 1.0f;
            pos[1] = 2.0f * (float(hh) + 0.5f) / float(kTH) - 1.0f;
            pos[2] = 2.0f * (float(ww) + 0.5f) / float(kTW) - 1.0f;
        }
        float ang[24];
        for (int ax = 0; ax < 3; ++ax)
            for (int j = 0; j < 8; ++j) ang[ax * 8 + j] = 6.2831855f * pos[ax] * inv[j];
        for (int d = 0; d < kRope; ++d) {
            const float a = ang[d % 24];
            cs[size_t(m) * kRope + d] = std::cos(a);
            sn[size_t(m) * kRope + d] = std::sin(a);
        }
    }
    copy_h2d(c, cosb.p, cs, size_t(kRowsPerClip) * kRope * 4);
    copy_h2d(c, sinb.p, sn, size_t(kRowsPerClip) * kRope * 4);
    submit_wait(c);

    return true;
}

void Runner::warmup() {
    // oneDNN JITs each (M,K,N,dtype,bias) shape on first use and the w1 shape alone
    // costs ~0.9 s.  Paying that inside the first decoded clip is what RESEARCH §15.4
    // said to avoid, so the driver calls this once per card (in parallel, the JIT is
    // host CPU work) before the timed decode.  The buffers are overwritten by set_z().
    Card &c = *card;
    const int warm_rows[2] = {kMaxRows, kClipRows};
    for (int rr : warm_rows) {
        gemm->run_plain(norm.p, wimg.w16(vae::off_q(0)), h.p, rr, kD, kD, 2, 2, 0, 0,
                        wf(vae::soff_bq(0)));
        gemm->run_plain(attn.p, wimg.w16(vae::off_o(0)), o.p, rr, kD, kD, 2, 2, 0, 0,
                        wf(vae::soff_bo(0)));
        gemm->run_plain(norm.p, wimg.w16(vae::off_w1(0)), ff1.p, rr, kD, kFF, 2, 2, 2, 0,
                        reinterpret_cast<uint16_t *>(bff1b.p), tok_ff1(rr));
        gemm->run_plain(sw.p, wimg.w16(vae::off_w2(0)), ff2.p, rr, kFFDown, kD, 2, 2, 0, 0,
                        wf(vae::soff_bff2(0)));
        gemm->run_plain(norm.p, wimg.w16(vae::off_proj_out()), proj.p, rr, kD, 3072, 2, 2, 0, 0,
                        wf(vae::soff_bproj_out()));
    }
    gemm->run_plain(ha.p, wf(vae::soff_proj_in_eff()), h.p, kTokens, kLatent, kD, 0, 0, 0, 0,
                    wf(vae::soff_bproj_in()));
    submit_wait(c);
}

void Runner::set_z(const float *z, int th0, int tw0, int clip0, int nclips_, int lat_frames,
                   int latent_h, int latent_w) {
    nclips = nclips_ < 1 ? 1 : (nclips_ > kClipsPerPass ? kClipsPerPass : nclips_);
    rows = nclips * kClipRows;
    // proj_in input [(clip)(t,h,w)][24] -> [nclips * kTokens][2048] in one staging buffer
    std::vector<float> a(size_t(nclips) * kTokens * kLatent);
    for (int c = 0; c < nclips; ++c) {
        const int clip = clip0 + c;
        for (int t = 0; t < kFrames; ++t) {
            const int tf = clip * 5 + t;
            for (int hh = 0; hh < kTH; ++hh)
                for (int ww = 0; ww < kTW; ++ww) {
                    const int m = (t * kTH + hh) * kTW + ww;
                    const float *src =
                            z + size_t(tf) * (size_t(latent_h) * size_t(latent_w)) +
                            size_t(th0 + hh) * size_t(latent_w) + size_t(tw0 + ww);
                    for (int ch = 0; ch < kLatent; ++ch)
                        a[size_t(c) * kTokens * kLatent + size_t(m) * kLatent + ch] =
                                src[size_t(ch) * size_t(lat_frames) * size_t(latent_h) *
                                    size_t(latent_w)];
                }
        }
    }
    copy_h2d(*card, ha.p, a.data(), a.size() * 4);
    submit_wait(*card);
    // The GEMM writes each clip's token rows straight into `h`; the 4 register rows
    // and the zero cls row are copied within the device (no host round trip).  The
    // rows kRowsPerClip..kClipRows-1 stay zero: they are the attention key pad.
    for (int c = 0; c < nclips; ++c) {
        auto *base = static_cast<float *>(ha.p) + size_t(c) * kTokens * kLatent;
        auto *hdst = static_cast<float *>(h.p) + size_t(c) * kClipRows * kD;
        gemm->run_plain(base, wf(vae::soff_proj_in_eff()), hdst, kTokens, kLatent, kD, 0, 0, 0, 0,
                        wf(vae::soff_bproj_in()));
        copy_d2d(*card, hdst + size_t(kTokens) * kD, wf(vae::soff_register()),
                 size_t(kSuffix - 1) * kD * 4);
        fill_zero(*card, hdst + size_t(kRowsPerClip - 1) * kD, size_t(kD) * 4);
    }
    submit_wait(*card);
}

double g_prof[8] = {0};

void Runner::block(int b) {
    Card &c = *card;
    const bool prof = getenv("VAE_PROF") != nullptr;
    double t0 = prof ? now_ms() : 0;
    const double tblock = t0;
    double tprev = t0;
    static const int extra_sync = getenv("VAE_SYNC") ? atoi(getenv("VAE_SYNC")) : 0;
    // diagnostic: VAE_SLEEP_US inserts a host sleep after every kernel+wait, i.e.
    // it widens the gap between a producer kernel returning and the next consumer
    // dispatch.  If the §16.8 jitter disappears as this grows, the consumer was
    // reading the producer's buffer before its writes had landed.
    static const int sleep_us = getenv("VAE_SLEEP_US") ? atoi(getenv("VAE_SLEEP_US")) : 0;
    // diagnostic (RESEARCH §16.9.8): run the two norm kernels in a serial variant
    // with no local memory and no barriers; if the jitter disappears the defect is
    // in the parallel reduction / the in-kernel global read-after-write.
    static const bool norm_seq = getenv("VAE_NORM_SEQ") != nullptr;
    static const bool norm_vec = [] () {
        const char *e = getenv("VAE_NORM_VEC");
        return !e || (std::string(e) != "0" && std::string(e) != "none");
    }();
    Kernel &nrm = norm_seq ? k_norm_seq : (norm_vec ? k_norm_v : k_norm);
    Kernel &rrms = norm_seq ? k_res_rms_seq : (norm_vec ? k_res_rms_v : k_res_rms);
    auto run = [&](Kernel &k, uint32_t gx, uint32_t gy = 1) {
        launch(c, k, gx, gy);
        submit_wait(c);
        // diagnostic: an extra empty submit after every kernel widens the gap
        // between "fence signalled" and "the next dispatch starts"
        for (int i = 0; i < extra_sync; ++i) submit_wait(c);
        if (sleep_us) {
            struct timespec ts = {0, sleep_us * 1000L};
            nanosleep(&ts, nullptr);
        }
    };
    const bool sk = dbg_skip != 0;
    double gq = 0, gk = 0, gv = 0;
    if (sk && (dbg_skip & (1 << 0))) {
        // stage 0 skipped
    } else if (res_pending) {
        // h += ff2(prev)*scale2 ; norm = rmsnorm(h)*norm1(b)  in one pass
        rrms.group_size(norm_seq ? 1 : 256);
        rrms.arg_ptr(0, h.p);
        rrms.arg_ptr(1, ff2.p);
        rrms.arg_ptr(2, wf(vae::soff_scale2(res_b)));
        rrms.arg_ptr(3, wf(vae::soff_norm1(b)));
        rrms.arg_ptr(4, norm.p);
        k_res_rms.arg_i32(5, kD);
        k_res_rms.arg_f32(6, 1e-5f);
        rrms.arg_i32(5, kD);
        rrms.arg_f32(6, 1e-5f);
        run(rrms, rows);
        res_pending = false;
    } else {
        nrm.group_size(norm_seq ? 1 : 256);
        nrm.arg_ptr(0, h.p);
        nrm.arg_ptr(1, wf(vae::soff_norm1(b)));
        nrm.arg_ptr(2, norm.p);
        nrm.arg_i32(3, kD);
        nrm.arg_f32(4, 1e-5f);
        run(nrm, rows);
    }
    // diagnostic (RESEARCH §16.9.10): keep the stage-0 norm (norm1 content) so the
    // probe can test whether the w1 GEMM read *that* row instead of norm2
    static const bool keep_a1 = getenv("VAE_DBG_KEEP_A1") != nullptr;
    if (keep_a1) {
        copy_d2d(c, ncopy.p, norm.p, size_t(rows) * kD * 2);
        submit_wait(c);
    }
    if (prof) { g_prof[0] += now_ms() - t0; t0 = now_ms(); if (b==3||b==20||b==34) logf("[stage] b%d norm1 %.2f", b, t0-tprev); tprev=t0; }
    if (dbg_stop == 0) return;

    if (sk && (dbg_skip & (1 << 1))) {
        // stage 1 skipped
    } else {
    gemm->run_plain(norm.p, wimg.w16(vae::off_q(b)), q.p, rows, kD, kD, 2, 2, 0, 0, wf(vae::soff_bq(b)));
    gq = gemm->last_ms();
    gemm->run_plain(norm.p, wimg.w16(vae::off_k(b)), k.p, rows, kD, kD, 2, 2, 0, 0, wf(vae::soff_bk(b)));
    gk = gemm->last_ms();
    gemm->run_plain(norm.p, wimg.w16(vae::off_v(b)), v.p, rows, kD, kD, 2, 2, 0, 0, wf(vae::soff_bv(b)));
    gv = gemm->last_ms();
    }
    if (prof) { g_prof[1] += now_ms() - t0; t0 = now_ms(); if (b==3||b==20||b==34) logf("[stage] b%d qkv %.2f", b, t0-tprev); tprev=t0; }
    if (prof && b == 2) logf("    [gemm ms] q %.3f k %.3f v %.3f (setup %.3f)", gq, gk, gv, gemm->last_setup_ms());
    if (dbg_stop == 1) return;


    if (use_prod && !(sk && (dbg_skip & (1 << 3)))) {
        static const bool pad_plane = [] () {
            const char *e = getenv("VAE_PAD");
            return !e || std::string(e) != "pack";
        }();
        if (pad_plane) {
            prod.pad_planes(static_cast<const float *>(q.p), static_cast<const float *>(k.p),
                            static_cast<const float *>(v.p), static_cast<const float *>(cosb.p),
                            static_cast<const float *>(sinb.p), nclips, kRope, 1e-5f,
                            1.41421356f);   // 1/sqrt(128) -> 1/sqrt(64)
        } else {
            const int row_stride = 3 * kHeads * ProdAttn::kPD;
            k_qk_pad.group_size(64);
            k_qk_pad.arg_ptr(0, q.p);
            k_qk_pad.arg_ptr(1, k.p);
            k_qk_pad.arg_ptr(2, cosb.p);
            k_qk_pad.arg_ptr(3, sinb.p);
            k_qk_pad.arg_ptr(4, qkv.p);
            k_qk_pad.arg_i32(5, row_stride);
            k_qk_pad.arg_i32(6, 0);
            k_qk_pad.arg_i32(7, kHeads * ProdAttn::kPD);
            k_qk_pad.arg_i32(8, kHeads);
            k_qk_pad.arg_i32(9, ProdAttn::kND);
            k_qk_pad.arg_i32(10, ProdAttn::kPD);
            k_qk_pad.arg_i32(11, kRope);
            k_qk_pad.arg_f32(12, 1e-5f);
            k_qk_pad.arg_f32(13, 1.41421356f);   // 1/sqrt(128) -> 1/sqrt(64)
            for (int cl = 0; cl < nclips; ++cl) {
                k_qk_pad.arg_i32(14, cl * kClipRows);   // row0 in the multi-clip buffer
                launch(c, k_qk_pad, uint32_t(kRowsPerClip), 2);
            }
            submit_wait(c);
            k_v_pad.group_size(256);
            k_v_pad.arg_ptr(0, v.p);
            k_v_pad.arg_ptr(1, qkv.p);
            k_v_pad.arg_i32(2, row_stride);
            k_v_pad.arg_i32(3, 2 * kHeads * ProdAttn::kPD);
            k_v_pad.arg_i32(4, kHeads);
            k_v_pad.arg_i32(5, ProdAttn::kND);
            k_v_pad.arg_i32(6, ProdAttn::kPD);
            for (int cl = 0; cl < nclips; ++cl) {
                k_v_pad.arg_i32(7, cl * kClipRows);
                launch(c, k_v_pad, uint32_t((kHeads * ProdAttn::kPD / 8 + 255) / 256),
                       uint32_t(kRowsPerClip));
            }
            // no host wait here: prod.run's first dev_barrier orders the packs after the
            // pads, and its final submit_wait drains the whole pad+attention chain
        }
        if (prof) { g_prof[2] += now_ms() - t0; t0 = now_ms(); if (b==3||b==20||b==34) logf("[stage] b%d pad %.2f", b, t0-tprev); tprev=t0; }
        if (dbg_stop == 2) return;
        if (pad_plane)
            prod.run_attention(attn, nclips);
        else
            prod.run(qkv, attn, nclips);
        if (prof) { g_prof[3] += now_ms() - t0; t0 = now_ms(); if (b==3||b==20||b==34) logf("[stage] b%d attn %.2f", b, t0-tprev); tprev=t0; }
        if (dbg_stop == 3) return;
    } else {
        k_qk.group_size(64);
        k_qk.arg_ptr(0, q.p);
        k_qk.arg_ptr(1, k.p);
        k_qk.arg_ptr(2, cosb.p);
        k_qk.arg_ptr(3, sinb.p);
        k_qk.arg_ptr(4, qh.p);
        k_qk.arg_ptr(5, kh.p);
        k_qk.arg_i32(6, kHeads);
        k_qk.arg_i32(7, kDH);
        k_qk.arg_i32(8, kRope);
        k_qk.arg_f32(9, 1e-5f);
        run(k_qk, rows, 2);

        k_cast.group_size(256);
        k_cast.arg_ptr(0, v.p);
        k_cast.arg_ptr(1, vh.p);
        k_cast.arg_i32(2, rows * kD);
        run(k_cast, uint32_t((rows * kD / 8 + 255) / 256));

        k_attn.group_size(64);
        k_attn.arg_ptr(0, qh.p);
        k_attn.arg_ptr(1, kh.p);
        k_attn.arg_ptr(2, vh.p);
        k_attn.arg_ptr(3, attn.p);
        k_attn.arg_i32(4, rows);
        k_attn.arg_i32(5, kHeads);
        k_attn.arg_i32(6, kDH);
        k_attn.arg_f32(7, 1.0f / std::sqrt(float(kDH)));
        run(k_attn, rows, kHeads);
    }

    if (!(sk && (dbg_skip & (1 << 4)))) {
    gemm->run_plain(attn.p, wimg.w16(vae::off_o(b)), o.p, rows, kD, kD, 2, 2, 0, 0, wf(vae::soff_bo(b)));
    }
    if (prof) {
        g_prof[4] += now_ms() - t0;
        t0 = now_ms();
        if (b == 2) logf("    [gemm ms] o %.3f", gemm->last_ms());
        if (b==3||b==20||b==34) { logf("[stage] b%d o %.2f", b, t0-tprev); }
        tprev=t0;
        if (dbg_stop == 4) return;
    }

    if (!(sk && (dbg_skip & (1 << 5)))) {   // bit 5: skip the residual 1 add
    k_res.group_size(256);
    k_res.arg_ptr(0, h.p);
    k_res.arg_ptr(1, o.p);
    k_res.arg_ptr(2, wf(vae::soff_scale1(b)));
    k_res.arg_i32(3, rows * kD);
    k_res.arg_i32(4, kD);
    run(k_res, uint32_t((rows * kD / 8 + 255) / 256));
    }
    if (prof) { g_prof[5] += now_ms() - t0; t0 = now_ms(); if (b==3||b==20||b==34) logf("[stage] b%d res1 %.2f", b, t0-tprev); tprev=t0; }
    if (dbg_stop == 5) return;

    nrm.arg_ptr(1, wf(vae::soff_norm2(b)));
    nrm.arg_ptr(2, norm.p);   // norm2 always lands in `norm` (w1's A)
    nrm.arg_i32(3, kD);
    nrm.arg_f32(4, 1e-5f);
    run(nrm, rows);
    // diagnostic (RESEARCH §16.9.9): hash A from the host *at the moment the w1
    // GEMM is about to be issued*, after the producer's fence has returned.
    static const bool hash_a = getenv("VAE_DBG_HASH_A") != nullptr;
    if (hash_a) {
        const size_t nb_a = size_t(rows) * kD * 2;
        std::vector<uint8_t> ab(nb_a);
        copy_d2h(c, ab.data(), norm.p, nb_a);
        submit_wait(c);
        uint64_t h = 1469598103934665603ull;
        for (uint8_t v : ab) h = (h ^ v) * 1099511628211ull;
        logf("[A-hash] b%d %016llx", b, (unsigned long long)h);
    }
    if (!(sk && (dbg_skip & (1 << 6)))) {
    gemm->run_plain(norm.p, wimg.w16(vae::off_w1(b)), ff1.p, rows, kD, kFF, 2, 2, 2, 0,
                    reinterpret_cast<uint16_t *>(bff1b.p) + size_t(b) * kFF, tok_ff1(rows));
    }
    if (prof) {
        if (b == 2) logf("    [gemm ms] w1 %.3f, norm2 %.2f", gemm->last_ms(), now_ms() - t0 - gemm->last_ms());
        g_prof[6] += now_ms() - t0;
        t0 = now_ms();
        if (b==3||b==20||b==34) logf("[stage] b%d norm2+w1 %.2f", b, t0-tprev);
        tprev=t0;
        if (dbg_stop == 6) return;
    }
    if (!(sk && (dbg_skip & (1 << 7)))) {
    k_silu.group_size(256);
    k_silu.arg_ptr(0, ff1.p);
    k_silu.arg_ptr(1, sw.p);
    k_silu.arg_i32(2, kFFDown);
    run(k_silu, uint32_t((kFFDown / 4 + 255) / 256), rows);
    }
    if (dbg_stop == 7) return;
    if (!(sk && (dbg_skip & (1 << 8)))) {
    gemm->run_plain(sw.p, wimg.w16(vae::off_w2(b)), ff2.p, rows, kFFDown, kD, 2, 2, 0, 0,
                    wf(vae::soff_bff2(b)));
    }
    if (prof && b == 2) logf("    [gemm ms] w2 %.3f", gemm->last_ms());
    res_pending = true;   // applied by the next block() or by norm_out_proj()
    res_b = b;
    if (prof) { g_prof[7] += now_ms() - t0; if (b==3||b==20||b==34) logf("[stage] b%d silu+w2 %.2f | block %.2f", b, now_ms()-tprev, now_ms()-tblock); }
}

void Runner::norm_out_proj() {
    Card &c = *card;
    if (res_pending) {
        k_res_ln.group_size(256);
        k_res_ln.arg_ptr(0, h.p);
        k_res_ln.arg_ptr(1, ff2.p);
        k_res_ln.arg_ptr(2, wf(vae::soff_scale2(res_b)));
        k_res_ln.arg_ptr(3, wf(vae::soff_norm_out_w()));
        k_res_ln.arg_ptr(4, wf(vae::soff_norm_out_b()));
        k_res_ln.arg_ptr(5, norm.p);
        k_res_ln.arg_i32(6, kD);
        k_res_ln.arg_f32(7, 1e-5f);
        launch(c, k_res_ln, rows);
        submit_wait(c);
        res_pending = false;
    } else {
        k_ln.group_size(256);
        k_ln.arg_ptr(0, h.p);
        k_ln.arg_ptr(1, wf(vae::soff_norm_out_w()));
        k_ln.arg_ptr(2, wf(vae::soff_norm_out_b()));
        k_ln.arg_ptr(3, norm.p);
        k_ln.arg_i32(4, kD);
        k_ln.arg_f32(5, 1e-5f);
        launch(c, k_ln, rows);
        submit_wait(c);
    }
    gemm->run_plain(norm.p, wimg.w16(vae::off_proj_out()), proj.p, rows, kD, 3072, 2, 2, 0, 0,
                    wf(vae::soff_bproj_out()));
}

void Runner::read_proj(std::vector<float> &out) {
    out.resize(size_t(rows) * 3072);
    copy_d2h(*card, out.data(), proj.p, out.size() * 4);
    submit_wait(*card);
}

void Runner::tile_blend(int local, bool first, int proj0) {
    k_blend.group_size(256);
    k_blend.arg_ptr(0, proj.p);
    k_blend.arg_ptr(1, tile.p);
    k_blend.arg_ptr(2, ov[ov_cur].p);
    k_blend.arg_ptr(3, ov[ov_cur ^ 1].p);
    k_blend.arg_i32(4, local);
    k_blend.arg_i32(5, first ? 1 : 0);
    k_blend.arg_i32(6, kFrameOverlap);
    k_blend.arg_i32(7, proj0);
    // 22 frame slots (17 new + 5 overlap) x 65536 pixels, 256 pixels per workgroup
    launch(*card, k_blend, uint32_t(22 * kTilePixels / 256));
    submit_wait(*card);
    ov_cur ^= 1;
}

void Runner::overlap_upload(const float *src) {
    copy_h2d(*card, ov[0].p, src, size_t(kFrameOverlap) * kTilePixels * 3 * 4);
    submit_wait(*card);
    ov_cur = 0;
}

void Runner::overlap_read(float *dst) {
    copy_d2h(*card, dst, ov[ov_cur].p, size_t(kFrameOverlap) * kTilePixels * 3 * 4);
    submit_wait(*card);
}

void Runner::pass_read(float *dst, int nframes) {
    copy_d2h(*card, dst, tile.p, size_t(nframes) * kTilePixels * 3 * 4);
    submit_wait(*card);
}

}  // namespace vae
