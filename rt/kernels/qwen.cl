// qwen.cl -- Qwen3-VL native encoder kernels (text + vision), BF16/FP32.
//
// All activations are BF16 with round-to-nearest-even stores, matching the
// official BF16 checkpoint.  The attention cores themselves are the existing
// H3 production zebin (vision, D72 padded to D128) and the GQA zebin (text).
// This file only holds the per-token operators around them.
//
// Compiled AOT by the rt Makefile: kernels/qwen.cl -> build/kernels/qwen_dg2.bin

inline float qbf(ushort u) { return as_float((uint)u << 16); }
inline ushort qrn(float f) {
    uint u = as_uint(f);
    if ((u & 0x7F800000u) == 0x7F800000u) return (ushort)(u >> 16);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (ushort)(u >> 16);
}

// out = rmsnorm(x) with the HF Qwen3VLTextRMSNorm rounding:
//   normalized value -> BF16, multiply by BF16 weight -> BF16.
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void qwen_rms_norm_bf16(__global const ushort *x, __global const ushort *w,
                        __global ushort *out, unsigned rows, unsigned d, float eps) {
    const unsigned r = get_group_id(0);
    const unsigned lid = get_local_id(0);
    if (r >= rows) return;
    __local float red[256];
    float s = 0.0f;
    for (unsigned i = lid; i < d; i += 256u) {
        const float v = qbf(x[(size_t)r * d + i]);
        s += v * v;
    }
    red[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (unsigned st = 128u; st > 0u; st >>= 1) {
        if (lid < st) red[lid] += red[lid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float inv = rsqrt(red[0] / (float)d + eps);
    for (unsigned i = lid; i < d; i += 256u) {
        const float n = qbf(qrn(qbf(x[(size_t)r * d + i]) * inv));
        out[(size_t)r * d + i] = qrn(n * qbf(w[i]));
    }
}

// LayerNorm over `d` (1152 for tower layers, 4608 for post-shuffle mergers).
// x and out may alias: each workgroup only touches its own row.
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void qwen_layer_norm_bf16(__global const ushort *x, __global const ushort *w,
                          __global const ushort *b, __global ushort *out,
                          unsigned rows, unsigned d, float eps) {
    const unsigned r = get_group_id(0);
    const unsigned lid = get_local_id(0);
    if (r >= rows) return;
    __local float red[256];
    const size_t base = (size_t)r * d;
    float s = 0.0f;
    for (unsigned i = lid; i < d; i += 256u) s += qbf(x[base + i]);
    red[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (unsigned st = 128u; st > 0u; st >>= 1) {
        if (lid < st) red[lid] += red[lid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float mean = red[0] / (float)d;
    // Every lane must have read red[0] before it is reused for the squares:
    // without this barrier a fast lane overwrites red[0] while a slow one still
    // reads the sum, and that lane's outputs get a wrong mean (the same bug as
    // the VAE layer_norm's barrier, RESEARCH_vae_decode.md §16.9.8).
    barrier(CLK_LOCAL_MEM_FENCE);
    float ss = 0.0f;
    for (unsigned i = lid; i < d; i += 256u) {
        const float v = qbf(x[base + i]) - mean;
        ss += v * v;
    }
    red[lid] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (unsigned st = 128u; st > 0u; st >>= 1) {
        if (lid < st) red[lid] += red[lid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float rstd = rsqrt(red[0] / (float)d + eps);
    for (unsigned i = lid; i < d; i += 256u) {
        const float v = (qbf(x[base + i]) - mean) * rstd;
        out[base + i] = qrn(v * qbf(w[i]) + qbf(b[i]));
    }
}

// GELU tanh (vision MLP: hidden_act = gelu_pytorch_tanh).
__kernel void qwen_gelu_tanh_bf16(__global const ushort *x, __global ushort *out, ulong n) {
    const ulong i = get_global_id(0);
    if (i >= n) return;
    const float v = qbf(x[i]);
    const float t = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    out[i] = qrn(0.5f * v * (1.0f + tanh(t)));
}

// GELU exact (patch merger uses nn.GELU()).
__kernel void qwen_gelu_exact_bf16(__global const ushort *x, __global ushort *out, ulong n) {
    const ulong i = get_global_id(0);
    if (i >= n) return;
    const float v = qbf(x[i]);
    out[i] = qrn(0.5f * v * (1.0f + erf(v * 0.7071067811865475f)));
}

// SwiGLU: in [rows][2F] with gate in [0,F), up in [F,2F); out [rows][F].
__kernel void qwen_silu_mul_bf16(__global const ushort *src, __global ushort *out,
                                 unsigned rows, unsigned F) {
    const unsigned j = get_global_id(0);
    const unsigned r = get_global_id(1);
    if (j >= F || r >= rows) return;
    const size_t base = (size_t)r * 2u * F;
    const float g = qbf(src[base + j]);
    const float u = qbf(src[base + F + j]);
    const ushort ga = qrn(g / (1.0f + exp(-g)));
    out[(size_t)r * F + j] = qrn(qbf(ga) * u);
}

// Element-wise add; out may alias either input.
__kernel void qwen_add_bf16(__global const ushort *a, __global const ushort *b,
                            __global ushort *out, ulong n) {
    const ulong i = get_global_id(0);
    if (i >= n) return;
    out[i] = qrn(qbf(a[i]) + qbf(b[i]));
}

// In-place C[M,N] += bias[N].  The text GEMMs have no bias and the vision
// GEMMs now fuse the bias into the cinfba GEMM epilogue (oneDNN binary post-op;
// see Gemm::run's bias_dev), so this kernel is retained only for unit-test
// coverage / as a reference path.  Adding it after a GEMM rounds the GEMM output
// to BF16 first, i.e. one extra BF16 rounding relative to the fused epilogue.
__kernel void qwen_add_bias_bf16(__global ushort *x, __global const ushort *bias,
                                 unsigned rows, unsigned n) {
    const unsigned j = get_global_id(0);
    const unsigned r = get_global_id(1);
    if (j >= n || r >= rows) return;
    const size_t o = (size_t)r * n + j;
    x[o] = qrn(qbf(x[o]) + qbf(bias[j]));
}

// DeepStack injection: hidden[r] += features[visual_pos[r]] for visual rows.
// `visual_pos` is -1 for text rows (and padding).
__kernel void qwen_add_rows_bf16(__global ushort *hidden, __global const ushort *features,
                                 __global const int *visual_pos, unsigned rows, unsigned d) {
    const unsigned r = get_global_id(1);
    if (r >= rows) return;
    const int idx = visual_pos[r];
    if (idx < 0) return;
    for (unsigned j = get_global_id(0); j < d; j += get_global_size(0)) {
        const size_t o = (size_t)r * d + j;
        hidden[o] = qrn(qbf(hidden[o]) + qbf(features[(size_t)(unsigned)idx * d + j]));
    }
}

// Vision 2D axial RoPE + the D72->D128 scale compensation.
//
// qkv:  [N][3*16*128], Q at 0, K at 2048, V at 4096 (real d = 72 per head).
// qk:   [N][2*16*128], Q at 0, K at 2048; upper 56 dims per head are zeroed.
// cos/sin: [N][72] FP32 (already the HF recomposed layout).
// Q is multiplied by sqrt(128/72) = 4/3 so the H3 kernel's 1/sqrt(128)
// becomes the vision 1/sqrt(72) score.
__kernel void qwen_vision_rope_bf16(__global const ushort *qkv, __global ushort *qk,
                                    __global const float *cosv, __global const float *sinv,
                                    unsigned N) {
    const ulong idx = get_global_id(0);
    const ulong total = (ulong)N * 32ul * 128ul;
    if (idx >= total) return;
    const unsigned j = (unsigned)(idx & 127ul);
    const ulong t = idx >> 7;
    const unsigned head = (unsigned)(t % 32ul);
    const unsigned row = (unsigned)(t / 32ul);
    const unsigned isk = head >= 16u;
    const unsigned h = head & 15u;
    const size_t src = (size_t)row * 6144u + (isk ? 2048u : 0u) + h * 128u;
    const size_t dst = (size_t)row * 4096u + (isk ? 2048u : 0u) + h * 128u;
    if (j >= 72u) {
        qk[dst + j] = 0;
        return;
    }
    const float xj = qbf(qkv[src + j]);
    const float xp = qbf(qkv[src + (j < 36u ? j + 36u : j - 36u)]);
    const float c = cosv[(size_t)row * 72u + j];
    const float s = sinv[(size_t)row * 72u + j];
    float v = (j < 36u) ? (xj * c - xp * s) : (xj * c + xp * s);
    if (!isk) v *= (4.0f / 3.0f);
    qk[dst + j] = qrn(v);
}

// Native D72 qkv -> expanded qk [N][4096] (Q then K, head stride 128) and
// v128 [N][2048] (V, head stride 128).  The upper 56 dims of every head are
// zeroed; Q is scaled by 4/3 so the D128 attention kernel's 1/sqrt(128)
// becomes vision's 1/sqrt(72).  This keeps the vision qkv weight in its
// original [3456][1152] layout, so escape mode does not see the zero-padded
// expanded rows.
__kernel void qwen_vision_rope72_bf16(__global const ushort *qkv, __global ushort *qk,
                                      __global ushort *v128, __global const float *cosv,
                                      __global const float *sinv, unsigned N) {
    const ulong idx = get_global_id(0);
    const ulong total = (ulong)N * 48ul * 128ul;
    if (idx >= total) return;
    const unsigned j = (unsigned)(idx & 127ul);
    const ulong t = idx >> 7;
    const unsigned head = (unsigned)(t % 48ul);
    const unsigned row = (unsigned)(t / 48ul);
    const unsigned h = head & 15u;
    if (head < 32u) {
        const unsigned isk = head >= 16u;
        const size_t src = (size_t)row * 3456u + (isk ? 1152u : 0u) + h * 72u;
        const size_t dst = (size_t)row * 4096u + (isk ? 2048u : 0u) + h * 128u;
        if (j >= 72u) {
            qk[dst + j] = 0;
            return;
        }
        const float xj = qbf(qkv[src + j]);
        const float xp = qbf(qkv[src + (j < 36u ? j + 36u : j - 36u)]);
        const float c = cosv[(size_t)row * 72u + j];
        const float s = sinv[(size_t)row * 72u + j];
        float v = (j < 36u) ? (xj * c - xp * s) : (xj * c + xp * s);
        if (!isk) v *= (4.0f / 3.0f);
        qk[dst + j] = qrn(v);
    } else {
        const size_t src = (size_t)row * 3456u + 2304u + h * 72u;
        const size_t dst = (size_t)row * 2048u + h * 128u;
        if (j >= 72u) {
            v128[dst + j] = 0;
            return;
        }
        v128[dst + j] = qkv[src + j];
    }
}

// Text QK-RMSNorm (128) + interleaved mRoPE, applied in place to the token-major
// QKV GEMM output.  Q: 64 heads at column 0, K: 8 heads at column 8192; V is
// untouched.  The kernel stages one head in local memory so partner reads are
// safe, and reproduces the HF BF16 rounding of RMSNorm + rotary multiplies.
__kernel __attribute__((reqd_work_group_size(32, 1, 1)))
void qwen_text_qk_norm_rope_bf16(__global ushort *qkv, __global const ushort *wq,
                                 __global const ushort *wk,
                                 __global const float *cosv, __global const float *sinv,
                                 unsigned rows, float eps) {
    const unsigned r = get_group_id(0);
    const unsigned y = get_group_id(1);   // 0..63 Q, 64..71 K
    const unsigned lid = get_local_id(0);
    if (r >= rows) return;
    const unsigned isk = y >> 6;
    const unsigned h = y & 63u;
    if (isk && h >= 8u) return;
    const unsigned off = isk ? 8192u + h * 128u : h * 128u;
    __global ushort *base = qkv + (size_t)r * 10240u + off;
    __local float x[128];
    __local float red[32];
    float s = 0.0f;
    for (unsigned k = 0; k < 4u; ++k) {
        const unsigned j = lid * 4u + k;
        const float v = qbf(base[j]);
        x[j] = v;
        s += v * v;
    }
    red[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (unsigned st = 16u; st > 0u; st >>= 1) {
        if (lid < st) red[lid] += red[lid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float inv = rsqrt(red[0] / 128.0f + eps);
    const __global ushort *w = isk ? wk : wq;
    // HF: normalized value is rounded to BF16, then multiplied by the BF16
    // weight (rounded again).  Stage that BF16 result for the rotary partner.
    for (unsigned k = 0; k < 4u; ++k) {
        const unsigned j = lid * 4u + k;
        const float nb = qbf(qrn(x[j] * inv));
        x[j] = qbf(qrn(nb * qbf(w[j])));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const size_t cbase = (size_t)r * 128u;
    for (unsigned k = 0; k < 4u; ++k) {
        const unsigned j = lid * 4u + k;
        const unsigned p = j < 64u ? j + 64u : j - 64u;
        const float c = cosv[cbase + j];
        const float sn = sinv[cbase + j];
        const float a = qbf(qrn(x[j] * c));
        const float b = qbf(qrn(x[p] * sn));
        const float v = (j < 64u) ? (a - b) : (a + b);
        base[j] = qrn(v);
    }
}

// Head-major [H][M][128] -> token-major [M][H*128] (text-A O A2A).
__kernel void qwen_transpose_heads_bf16(__global const ushort *in, __global ushort *out,
                                        unsigned H, unsigned M) {
    const ulong idx = get_global_id(0);
    const ulong total = (ulong)H * M * 16ul;   // 16 uint4 per 128-BF16 row
    if (idx >= total) return;
    const unsigned d8 = (unsigned)(idx & 15ul);
    const ulong t = idx >> 4;
    const unsigned m = (unsigned)(t % M);
    const unsigned h = (unsigned)(t / M);
    const __global uint4 *sp =
        (const __global uint4 *)(in + ((size_t)h * M + m) * 128u) + d8;
    ((__global uint4 *)out)[((size_t)m * H + h) * 16u + d8] = *sp;
}

// Token-major [rows][row_stride] -> head-major [n_heads][rows][128].
// Used to build the text-A per-destination Q/K/V send buffers on the device.
__kernel void qwen_pack_heads_bf16(__global const ushort *src, unsigned row_stride,
                                   unsigned base_col, unsigned h0, unsigned n_heads,
                                   unsigned rows, __global ushort *dst) {
    const ulong idx = get_global_id(0);
    const ulong total = (ulong)n_heads * rows * 16ul;
    if (idx >= total) return;
    const unsigned d8 = (unsigned)(idx & 15ul);
    const ulong t = idx >> 4;
    const unsigned r = (unsigned)(t % rows);
    const unsigned h = (unsigned)(t / rows);
    const __global uint4 *sp = (const __global uint4 *)(src +
        (size_t)r * row_stride + base_col + (size_t)(h0 + h) * 128u) + d8;
    ((__global uint4 *)dst)[idx] = *sp;
}

// Head-major [src_rows][128] slices -> per-destination [n_heads][rows][128].
__kernel void qwen_slice_head_rows_bf16(__global const ushort *src, unsigned src_rows,
                                        unsigned h0, unsigned n_heads, unsigned row0,
                                        unsigned rows, __global ushort *dst) {
    const ulong idx = get_global_id(0);
    const ulong total = (ulong)n_heads * rows * 16ul;
    if (idx >= total) return;
    const unsigned d8 = (unsigned)(idx & 15ul);
    const ulong t = idx >> 4;
    const unsigned r = (unsigned)(t % rows);
    const unsigned h = (unsigned)(t / rows);
    const __global uint4 *sp = (const __global uint4 *)(src +
        ((size_t)(h0 + h) * src_rows + row0 + r) * 128u) + d8;
    ((__global uint4 *)dst)[idx] = *sp;
}

// Vision attention O planes [head][pad_rows][128] -> [rows][16*72] BF16.
__kernel void qwen_vision_unpack_o_bf16(__global const ushort *o, __global ushort *out,
                                        unsigned head_stride_rows, unsigned heads,
                                        unsigned rows) {
    const unsigned per = 9u;                  // 72 / 8
    const ulong idx = get_global_id(0);
    if (idx >= (ulong)rows * heads * per) return;
    const unsigned d8 = (unsigned)(idx % per) * 8u;
    const ulong t = idx / per;
    const unsigned h = (unsigned)(t % heads);
    const unsigned r = (unsigned)(t / heads);
    const __global ushort *sp =
        o + ((size_t)h * head_stride_rows + r) * 128u + d8;
    __global ushort *dp = out + (size_t)r * heads * 72u + h * 72u + d8;
    for (unsigned k = 0; k < 8u; ++k) dp[k] = sp[k];
}
