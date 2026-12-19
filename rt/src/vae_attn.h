// vae_attn.h -- the VAE's attention on the denoiser's D128/bf16 prod kernel.
//
// The VAE's heads are 64 wide and the prod kernel is D128, so every head is
// zero-padded to 128: Q/K's upper half is zero (the dot product is unchanged) and
// V's upper half is zero (the output's upper half is dropped on unpack).  That
// costs 2x the attention FLOPs but reuses the hand-tuned kernel unchanged.
//
// One segment (`prod_first_uc`) + `attn_combine(pad_keys)`: `rows` is not a
// multiple of 32, so the last K tile is padded with K=V=0 keys whose score is
// exactly 0; `attn_combine` subtracts their `pad_keys * 2^-m` from the raw
// denominator (REAL_INPUT.md's trick), which `whole` cannot do.
#pragma once

#include <string>

#include "attn.h"
#include "l0.h"
#include "rt.h"

namespace vae {

// per-phase ms of the last run() (VAE_PROF): packs, partials, combine, unpack
extern double g_attn_prof[4];

struct ProdAttn {
    static constexpr int kHeads = 32, kND = 64, kPD = 128;

    int rows = 0, pad_rows = 0, blocks = 0, tiles = 0, pad_keys = 0, kv_tiles_pow2 = 0;
    int max_clips = 1;      // plane sets allocated (one per clip in a pass)
    Card *card = nullptr;
    Attn attn;
    Module packmod;
    Kernel k_pack_q, k_pack_k, k_pack_v, k_combine, k_zero, k_unpack;
    // all-head variants (vae.cl): 32 heads per dispatch instead of 96 launches
    Kernel k_pack_q_all, k_pack_k_all, k_pack_v_all;
    Kernel k_combine_all;   // all 32 heads in one dispatch
    // direct-to-plane pad kernels: write the swizzled Q/K/V planes straight from
    // the f32 buffers, skipping the qkv staging buffer and the three packs
    Kernel k_pad_qk_plane, k_pad_v_plane;
    Buf qp, kp, vp, op, state, ml, den;
    size_t q_plane = 0, kv_plane = 0, state_plane = 0, ml_plane = 0, den_plane = 0;

    // `vaemod` is the caller's vae.cl module (vae_unpack_o + the all-head pack kernels).
    // `max_clips` plane sets are allocated so a pass can run 2 clips back to back.
    bool init(Ze &z, Card &c, const char *prod_bins, const char *pack_bin, Module &vaemod,
              int rows_, int max_clips_, std::string &err);
    // qkv: [nclips * kVaeClipRows][3 * kHeads * kPD] bf16, already filled by the pad
    // kernels (each clip's rows start at clip * kVaeClipRows); out_f16 is the
    // [nclips * kVaeClipRows][kHeads * kND] f16 out-GEMM input.  One plane set per
    // clip, so the packs/partials/combines of all clips issue back to back.
    void run(Buf &qkv, Buf &out_f16, int nclips);
    // Direct path: q/k/v are the whole pass's f32 buffers (nclips * kClipRows rows,
    // kHeads * kND columns), cosT/sinT are the per-clip RoPE tables.  Writes the
    // planes directly and skips the qkv staging buffer + pack dispatches.
    void pad_planes(const float *q, const float *k, const float *v, const float *cosT,
                    const float *sinT, int nclips, int rope, float eps, float qscale);
    // partial -> combine -> unpack on already filled planes; ends in submit_wait.
    void run_attention(Buf &out_f16, int nclips);
};

}  // namespace vae
