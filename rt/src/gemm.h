// gemm.h -- cinfba-12bit matmul through oneDNN's Level Zero engine.
//
// We own every buffer (Level Zero USM); oneDNN only builds and launches the
// gemmstone kernel on our immediate command list.  The weight operand is the
// cinfba scheme-B stream (1.5 B/value), addressed with the u4 descriptor
// {K,N} strides {1, 3K} used by bench_cinfba_escape_qkv_out.sh.
#pragma once

#include <level_zero/ze_api.h>

#include <memory>
#include <string>

#include "rt.h"

struct Card;

// Kernel override token (bench_cinfba_escape_qkv_out.sh, with `ci esc`).
std::string cinfba_token(int K, int N, int h = 0);

class Gemm {
public:
    Gemm();
    ~Gemm();
    Gemm(const Gemm &) = delete;
    Gemm &operator=(const Gemm &) = delete;

    void init(Card &card, ze_driver_handle_t drv, ze_context_handle_t ctx);
    void set_weight_scale(float s) { wscale_ = s; }
    void shutdown();

    // C[M,N] = A[M,K] bf16 * W(K,N) cinfba stream.  C is f32 by default;
    // RT_GEMM_DST=bf16 makes the kernel write bf16 straight into the consumer
    // buffer (no cast kernel, half the intermediate traffic).  `bias_dev`, when
    // non-null, is an [N] bias in the destination dtype added by a oneDNN
    // binary post-op (C = A*W + bias) inside the same GEMM kernel -- the same
    // epilogue as run_plain, no extra pass over C.  Returns after the GEMM has
    // completed on the device.
    void run(void *a_dev, void *w_dev, void *c_dev, int M, int K, int N, int dst_f32 = -1,
            int h = 0, void *bias_dev = nullptr);
    // Build the primitive for this shape without launching it.  The first GEMM
    // of a shape pays the oneDNN/gemmstone JIT cost (seconds for the prelude
    // projections); prewarm those shapes before step0 so the first step has the
    // same GEMM setup state as the steady-state ones.  `has_bias` mirrors
    // bias_dev != nullptr on the corresponding run() call.
    void prepare(int M, int K, int N, int dst_f32 = -1, int h = 0, bool has_bias = false);

    // Plain oneDNN matmul on the same ZE engine, no kernel override and no
    // scales: the prelude projections are not cinfba streams.  adt/wdt/cdt are
    // 0 = f32, 1 = bf16, 2 = f16.
    // `wlayout`: 0 = weights are [K,N] row-major (`ab`); 1 = weights are the raw
    // checkpoint layout [N,K] row-major, declared as `ba` on a {K,N} descriptor.
    // `bias_dev`: optional [N] bias in the *destination* dtype, added by a oneDNN
    // binary post-op (C = A*W + bias) -- no extra pass over C.
    // `token`: optional gemmstone kernel-override token (the `bench/fp16_*` recipes
    // in lossless_gemm_a750) that pins the implementation instead of letting oneDNN
    // choose.  Required for f16-destination GEMMs: the plain `jit:xe_hp:gemm`
    // selection is not bit-reproducible with an f16 dst on this driver (see
    // vae_run.cpp's kTokFF1 and rt/SUSPECT_vae_ffn_staleness.md).
    void run_plain(void *a_dev, void *w_dev, void *c_dev, int M, int K, int N, int adt, int wdt,
            int cdt, int wlayout = 0, void *bias_dev = nullptr, const char *token = nullptr);
    // Same for the plain GEMMs; `has_bias` mirrors bias_dev != nullptr and these
    // prepare calls do not need the device pointers.
    void prepare_plain(int M, int K, int N, int adt, int wdt, int cdt, int wlayout = 0,
            bool has_bias = false, const char *token = nullptr);
    bool dst_bf16() const;

    double last_ms() const;
    // host-side time of the last run_plain() before the kernel was launched
    double last_setup_ms() const;
    bool enabled() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    float wscale_ = 1.0f;   // applied through oneDNN's per-(k-group,n) scales
};
