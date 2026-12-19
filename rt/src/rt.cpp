// rt.cpp -- shapes, timing, logging.
#include "rt.h"

#include <cstdarg>
#include <ctime>

double now_sec() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}
double now_ms() { return now_sec() * 1e3; }

std::string fmt(const char *f, ...) {
    char buf[2048];
    va_list ap;
    va_start(ap, f);
    vsnprintf(buf, sizeof buf, f, ap);
    va_end(ap);
    return std::string(buf);
}

void logf(const char *f, ...) {
    char buf[2048];
    va_list ap;
    va_start(ap, f);
    vsnprintf(buf, sizeof buf, f, ap);
    va_end(ap);
    std::fprintf(stderr, "%s\n", buf);
}

void die(const char *f, ...) {
    char buf[2048];
    va_list ap;
    va_start(ap, f);
    vsnprintf(buf, sizeof buf, f, ap);
    va_end(ap);
    std::fprintf(stderr, "FATAL: %s\n", buf);
    std::exit(2);
}

bool gemm_dst_bf16() {
    const char *d = std::getenv("RT_GEMM_DST");
    return !(d && !std::strcmp(d, "f32"));
}

Shapes make_shapes(const Config &cfg) {
    Shapes s;
    s.P = cfg.P;
    s.S = cfg.S;
    s.d = cfg.d;
    s.H = cfg.heads;
    s.dh = cfg.dh;
    s.di = cfg.heads * cfg.dh;
    s.F = cfg.ffn;
    s.qkv_n = 3 * s.di;
    s.ff_n = 2 * s.F;
    s.adaln_n = cfg.real ? cfg.adaln_n : 0;
    s.temb_dim = cfg.real ? cfg.temb_dim : 0;

    if (cfg.S_real) {
        if (cfg.S_real > s.S) die("S_real=%d > S=%d (padded length)", cfg.S_real, s.S);
        if (cfg.S_real < 64) die("S_real=%d too small", cfg.S_real);
    }
    if (s.S % 64) die("S=%d must be a multiple of 64", s.S);
    if (s.S % 128) die("S=%d must be a multiple of 128 (attention segments)", s.S);
    // (S/32) % segments == 0 is the real requirement (whole 32-row K/V tiles per
    // segment); the power-of-two rule it replaced is gone (TODO_07).
    if ((s.S / 32) % cfg.attn_segments) die("S/32=%d must be a multiple of %d segments", s.S / 32,
            cfg.attn_segments);
    if (s.P < 1 || s.P > 16) die("P out of range");
    if (s.F % 8) die("F=%d must be a multiple of 8 (the 8-wide silu kernel)", s.F);

    int base = (s.S / s.P / 64) * 64;
    int rem = s.S / 64 - s.P * (base / 64);
    int t = 0;
    for (int c = 0; c < s.P; ++c) {
        s.tpc[c] = base + (c < rem ? 64 : 0);
        s.t0[c] = t;
        t += s.tpc[c];
        s.max_tpc = std::max(s.max_tpc, s.tpc[c]);
    }
    if (t != s.S) die("token split %d != S=%d", t, s.S);

    for (int c = 0; c < s.P; ++c) {
        int hc = 0;
        for (int h = c; h < s.H; h += s.P) {
            if (hc < 64) s.head_of[c][hc] = h;
            ++hc;
        }
        s.heads_c[c] = hc;
        s.max_heads = std::max(s.max_heads, hc);
    }
    s.max_tiles = s.S / 32;
    s.max_blocks = s.S / 64;

    s.q_plane = size_t(s.S / 64) * 16384;
    s.kv_plane = size_t(s.S / 32) * 8192;
    s.o_plane = s.q_plane;
    s.attn_state = size_t(s.S / 64) * 32768;
    s.attn_ml = size_t(s.S / 64) * 1024;
    s.attn_den = size_t(s.S / 64) * 64 * sizeof(float);
    // split scheme: one slot per segment, ping-ponged between two heads so a
    // head's combine can overlap the next head's partials
    // The split scheme ping-pongs two slot sets of `segments` slots each, and
    // `attention()` indexes them as (hl & 1) * segments - which is 1 for the *second*
    // head even when segments == 1.  So the split path always needs 2*segments slots;
    // `RT_ATTN_FORCE_SPLIT=1 --attn-segments 1` used to run one slot set past the end
    // of attn_state_/attn_ml_/attn_den_ (silently wrong results, and it clobbered
    // whatever follows those buffers).
    s.attn_slots = cfg.attn_segments > 1 ? 2 * cfg.attn_segments
            : (getenv("RT_ATTN_FORCE_SPLIT") ? 2 : 1);

    s.a_q_send = 0;
    s.a_o_send = 0;
    for (int c = 0; c < s.P; ++c) {
        size_t q = size_t(s.tpc[c]) * 768 * s.H;   // all heads, Q+K+V slices
        s.a_q_send = std::max(s.a_q_send, q);
        size_t o = size_t(s.heads_c[c]) * s.S * 256;
        s.a_o_send = std::max(s.a_o_send, o);
    }
    s.o_recv = size_t(s.H) * s.max_tpc * s.dh * 2;
    s.qkv_bf16 = size_t(s.max_tpc) * s.qkv_n * 2;
    s.x_bf16 = size_t(s.max_tpc) * s.d * 2;
    s.y_bf16 = s.x_bf16;
    s.o_tok = size_t(s.max_tpc) * s.di * 2;

    s.qkv_c = size_t(cfg.chunk) * s.qkv_n * 4;
    s.ff_c = size_t(cfg.chunk) * s.ff_n * 4;
    s.down_c = size_t(cfg.chunk) * s.d * 4;
    s.out_c = size_t(s.max_tpc) * s.d * 4;
    s.silu = size_t(cfg.chunk) * s.F * 2;

    auto stream = [](int K, int N) { return size_t(K) * size_t(N) * 3 / 2; };
    s.w_qkv = stream(s.d, s.qkv_n);
    s.w_out = stream(s.di, s.d);
    s.w_ff = stream(s.d, s.ff_n);
    s.w_down = stream(s.F, s.d);
    // The AdaLN projection is a matrix-vector product (one row per timestep) and
    // is computed on the host once per step (real.cpp:real_build_tables), so the
    // 12-bit stream does not carry it: it was 40 % of the per-layer bytes.
    s.w_adaln = 0;
    s.w_layer = s.w_qkv + s.w_out + s.w_ff + s.w_down + s.w_adaln;
    s.w_total = s.w_layer * size_t(cfg.resident);
    s.w_scratch = s.w_layer;
    return s;
}
