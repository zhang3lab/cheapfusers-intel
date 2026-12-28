// pack.cl -- elementwise and Ulysses layout kernels for the v1 runtime.
//
// All kernels are pure data movement / elementwise; they are AOT-compiled with
// ocloc to native DG2 zebin and loaded through Level Zero.
//
// Layout contracts (see DESIGN_ulysses_timing_v4_async.md and
// cheapattention-intel-xe_hpg/prod/packer.py):
//   qkv   : [token][3*di] bf16, Q at 0, K at di, V at 2*di
//   q     : per head, 64-query panels, 4096 dwords (16 KiB) per panel
//   k, v  : per head, 32-key tiles, 2048 dwords (8 KiB) per tile
// The packers reproduce packer.py's k_tiles/v_tiles/q_panels byte for byte.

__kernel void f32_to_bf16(__global const float *src, __global ushort *dst,
                          unsigned n) {
    // 8 elements per work item: the scalar version moved 4 B per item and ran at
    // ~280 GB/s, this one issues 32 B loads / 16 B stores (same truncation).
    unsigned i = get_global_id(0) * 8u;
    if (i + 7u < n) {
        float8 f = *(__global const float8 *)(src + i);
        ushort8 h;
        h.s0 = (ushort)(as_uint(f.s0) >> 16);
        h.s1 = (ushort)(as_uint(f.s1) >> 16);
        h.s2 = (ushort)(as_uint(f.s2) >> 16);
        h.s3 = (ushort)(as_uint(f.s3) >> 16);
        h.s4 = (ushort)(as_uint(f.s4) >> 16);
        h.s5 = (ushort)(as_uint(f.s5) >> 16);
        h.s6 = (ushort)(as_uint(f.s6) >> 16);
        h.s7 = (ushort)(as_uint(f.s7) >> 16);
        *(__global ushort8 *)(dst + i) = h;
    } else {
        for (; i < n; ++i) dst[i] = (ushort)(as_uint(src[i]) >> 16);
    }
}

__kernel void bf16_to_f32(__global const ushort *src, __global float *dst,
                          unsigned n) {
    unsigned i = get_global_id(0);
    if (i < n) dst[i] = as_float((uint)src[i] << 16);
}

// out[m][j] = up * silu(gate), up = in[m][j], gate = in[m][F + j]
__kernel void silu_mul(__global const float *src, __global ushort *dst,
                       int F) {
    int j = get_global_id(0) * 8;
    int m = get_global_id(1);
    if (j >= F) return;
    const __global float8 *u = (const __global float8 *)(src + (size_t)m * 2 * F + j);
    const __global float8 *g = (const __global float8 *)(src + (size_t)m * 2 * F + F + j);
    float8 up = *u, gg = *g;
    float8 v;
    v.s0 = up.s0 * (gg.s0 / (1.0f + exp(-gg.s0)));
    v.s1 = up.s1 * (gg.s1 / (1.0f + exp(-gg.s1)));
    v.s2 = up.s2 * (gg.s2 / (1.0f + exp(-gg.s2)));
    v.s3 = up.s3 * (gg.s3 / (1.0f + exp(-gg.s3)));
    v.s4 = up.s4 * (gg.s4 / (1.0f + exp(-gg.s4)));
    v.s5 = up.s5 * (gg.s5 / (1.0f + exp(-gg.s5)));
    v.s6 = up.s6 * (gg.s6 / (1.0f + exp(-gg.s6)));
    v.s7 = up.s7 * (gg.s7 / (1.0f + exp(-gg.s7)));
    ushort8 o;
    o.s0 = (ushort)(as_uint(v.s0) >> 16);
    o.s1 = (ushort)(as_uint(v.s1) >> 16);
    o.s2 = (ushort)(as_uint(v.s2) >> 16);
    o.s3 = (ushort)(as_uint(v.s3) >> 16);
    o.s4 = (ushort)(as_uint(v.s4) >> 16);
    o.s5 = (ushort)(as_uint(v.s5) >> 16);
    o.s6 = (ushort)(as_uint(v.s6) >> 16);
    o.s7 = (ushort)(as_uint(v.s7) >> 16);
    *(__global ushort8 *)(dst + (size_t)m * F + j) = o;
}

// [H][M][dh] bf16 -> [M][H*dh] bf16 (the out-projection's A operand)
__kernel void unshard_o(__global const ushort *in, __global ushort *out,
                        int M, int H, int dh) {
    int m = get_global_id(1);
    int k8 = get_global_id(0);
    int per = dh >> 3;
    int h = k8 / per, d8 = k8 % per;
    const __global ushort *s = in + ((size_t)h * M + m) * dh + d8 * 8;
    __global ushort *d = out + (size_t)m * (H * dh) + (h * dh + d8 * 8);
    *(__global ushort8 *)d = *(__global const ushort8 *)s;
}

// K tile: [tile][partition 2][k16 8][2][2][32 dwords] (packer.py k_tiles)
__kernel void pack_k(__global const ushort *qkv, int row_stride, int kbase,
                     __global uint *dst, int tile_base, unsigned ndwords) {
    unsigned i = get_global_id(0);
    if (i >= ndwords) return;
    unsigned lt = i >> 11;
    unsigned idx = i & 2047u;
    unsigned T1 = idx >> 10;
    unsigned T2 = (idx >> 7) & 7u;
    unsigned T4 = (idx >> 6) & 1u;
    unsigned T3 = (idx >> 5) & 1u;
    unsigned mg = idx & 31u;
    unsigned T5 = mg >> 3;
    unsigned T6 = mg & 7u;
    unsigned key = T1 * 16u + T3 * 8u + T4 * 4u + T5;
    unsigned d = T2 * 16u + T6 * 2u;
    const __global ushort *p =
        qkv + (size_t)(lt * 32u + key) * (size_t)row_stride + kbase + d;
    dst[(size_t)(tile_base + (int)lt) * 2048 + idx] = p[0] | ((uint)p[1] << 16);
}

// V tile: [tile][partition 4][k16 2][4][2][4][16] (packer.py v_tiles)
__kernel void pack_v(__global const ushort *qkv, int row_stride, int vbase,
                     __global uint *dst, int tile_base, unsigned ndwords) {
    unsigned i = get_global_id(0);
    if (i >= ndwords) return;
    unsigned lt = i >> 11;
    unsigned idx = i & 2047u;
    unsigned d32 = idx >> 9;
    unsigned k16 = (idx >> 8) & 1u;
    unsigned n3 = (idx >> 7) & 1u;
    unsigned n5 = (idx >> 6) & 1u;
    unsigned n4 = (idx >> 5) & 1u;
    unsigned n6 = idx & 31u;
    unsigned d = d32 * 32u + n3 * 16u + n4 * 8u + n5 * 4u + (n6 >> 3);
    unsigned key = k16 * 16u + (n6 & 7u) * 2u;
    const __global ushort *p =
        qkv + (size_t)(lt * 32u + key) * (size_t)row_stride + vbase + d;
    // V pairs adjacent keys of the same d (packed_rows runs over key%16)
    dst[(size_t)(tile_base + (int)lt) * 2048 + idx] = p[0] | ((uint)p[row_stride] << 16);
}

// Q panel: [k16 8][query-block 8][64 dwords], 16 KiB per 64 queries
// (packer.py q_panels, including the PHASE_OWNER rotation)
__kernel void pack_q(__global const ushort *qkv, int row_stride, int qbase,
                     __global uint *dst, int block_base, unsigned ndwords) {
    unsigned i = get_global_id(0);
    if (i >= ndwords) return;
    unsigned lb = i >> 12;
    unsigned r = i & 4095u;
    unsigned kbq = r >> 6;
    unsigned kb = kbq >> 3;
    unsigned qb = kbq & 7u;
    unsigned jj = (r >> 4) & 3u;
    unsigned a = (r >> 1) & 7u;
    unsigned b = r & 1u;
    unsigned phase = (0xE4u >> (2u * (qb & 3u))) & 3u;
    unsigned j = jj ^ phase;
    unsigned dp = 2u * j + b;
    unsigned d = kb * 16u + 2u * dp;
    unsigned qi = qb * 8u + a;
    const __global ushort *p =
        qkv + (size_t)(lb * 64u + qi) * (size_t)row_stride + qbase + d;
    dst[(size_t)(block_base + (int)lb) * 4096 + r] = p[0] | ((uint)p[1] << 16);
}

// ---------------------------------------------------------------------------
// Attention: reduce `nseg` independent per-segment partials into the bf16 O plane
// ---------------------------------------------------------------------------
// The production attention kernel is chained: `middle`/`last` load the fp32 O
// accumulator and the m/l checkpoint that the previous segment stored, so the
// segments must be serialised with a pipeline barrier.  Dispatching `first`
// nseg times instead - every segment into its own checkpoint slot - makes them
// independent, and this kernel does the (same) reduction afterwards:
//
//   M   = max_j m_j                        (both SGs of a token share m_j)
//   a_j = exp2(m_j - M)
//   l   = sum_j a_j * (l_j[s0] + l_j[s1])
//   O   = sum_j a_j * state_j / l
//
// Layouts (see cheapattention-intel-xe_hpg/prod/gen_prod.cpp, `checkpoint()`):
//   state_j: [wg][sg][8 blk][8 lane][8 dword] fp32, 32 KiB per wg
//   ml_j:    [wg][sg][8 lane][m, l]          fp32,  1 KiB per wg
//            token of (sg, lane) = ((sg>>1)&3)*16 + ((sg&1)*8) + lane
//   o:       [wg*64 + token][128] bf16
// The accumulators of reader SG c, block ib = 2b+e belong to token half e and
// d-block b; that token's m/l come from SGs 2*(c&3)+e and 2*(c&3)+e+8.
//
// One work-item per (reader SG, lane): 4 segments x 8 blocks x 8 dwords, every
// state access 32-byte aligned (one dwordx8 message per lane) and every O write
// one 16-byte message.  The j loops are unrolled so the m/l scaling factors stay
// in registers (a dynamically indexed private array spills to memory).
#define ATTN_MAX_SEG 8

// f32 -> bf16, round-to-nearest-even.  The denoiser and the VAE share this
// rounding (TODO_10): the O plane is written once, so truncating it toward zero
// biased every following GEMM low by ~0.3%; RNE has no such bias.
inline ushort f2bf_o(float x) {
    const uint u = as_uint(x);
    return (ushort)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void attn_combine(__global const float *state, __global const float *ml,
                  __global const float *den, __global ushort *o,
                  unsigned blocks, unsigned nseg, unsigned pad_keys) {
    __local float sm[ATTN_MAX_SEG * 256];   // [seg][sg*8+lane][m,l]
    const unsigned wg = get_group_id(0);
    const unsigned lid = get_local_id(0);
    for (unsigned i = lid; i < nseg * 128u; i += 128u) {
        const unsigned seg = i >> 7, r = i & 127u;
        const __global float2 *s =
            (const __global float2 *)(ml + ((size_t)seg * blocks + wg) * 256u) + r;
        *(float2 *)(sm + i * 2u) = *s;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const unsigned c = lid >> 3, lane = lid & 7u;
    // score owners of this reader's two tokens: (sg, sg+8) for e = 0 and 1
    const unsigned r0 = (2u * (c & 3u) + 0u) * 8u + lane;
    const unsigned r1 = r0 + 8u;                 // e = 1 owns sg 2*(c&3)+1
    // per-token raw denominators exported by the partials (gen_prod's denominator())
    const unsigned t0 = (size_t)wg * 64u + (c & 3u) * 16u + lane;
    const unsigned t1 = t0 + 8u;
    float inv0, inv1;
    float a0[ATTN_MAX_SEG], a1[ATTN_MAX_SEG];
    {
        float M0 = -1e30f, M1 = -1e30f;
        for (unsigned j = 0; j < nseg; ++j) {
            const __local float *b = sm + j * 256u;
            M0 = fmax(M0, fmax(b[r0 * 2u], b[(r0 + 64u) * 2u]));
            M1 = fmax(M1, fmax(b[r1 * 2u], b[(r1 + 64u) * 2u]));
        }
        float l0 = 0.0f, l1 = 0.0f;
#pragma unroll
        for (unsigned j = 0; j < ATTN_MAX_SEG; ++j) {
            if (j >= nseg) break;
            const __local float *b = sm + j * 256u;
            a0[j] = exp2(b[r0 * 2u] - M0);
            a1[j] = exp2(b[r1 * 2u] - M1);
            l0 += a0[j] * den[(size_t)j * blocks * 64u + t0];
            l1 += a1[j] * den[(size_t)j * blocks * 64u + t1];
        }
        // Padded keys (K = V = 0, score exactly 0) entered every segment's raw
        // denominator with 2^-m_j; since a_j = 2^(m_j - M), their total
        // contribution is pad * 2^-M in every row, so the exact unpadded
        // denominator is one subtraction away (REAL_INPUT.md).
        if (pad_keys) {
            l0 -= (float)pad_keys * exp2(-M0);
            l1 -= (float)pad_keys * exp2(-M1);
        }
        inv0 = 1.0f / fmax(l0, 1.0f);
        inv1 = 1.0f / fmax(l1, 1.0f);
    }

    const __global float *s0 = state + (size_t)wg * 8192u + c * 512u + lane * 8u;
    __global ushort *base_o = o + (size_t)wg * 64u * 128u + (c >> 2) * 32u;
    const unsigned tok0 = (c & 3u) * 16u + lane;
#pragma unroll
    for (unsigned e = 0; e < 2u; ++e) {
        const float inv = e ? inv1 : inv0;
#pragma unroll
        for (unsigned b = 0; b < 4u; ++b) {
            const unsigned ib = 2u * b + e;
            float8 acc = (float8)(0.0f);
#pragma unroll
            for (unsigned j = 0; j < ATTN_MAX_SEG; ++j) {
                if (j >= nseg) break;
                const __global float *p = s0 + (size_t)j * blocks * 8192u + ib * 64u;
                acc += (e ? a1[j] : a0[j]) * *(const __global float8 *)p;
            }
            __global ushort *dst = base_o + (size_t)(tok0 + e * 8u) * 128u + b * 8u;
            ushort8 v;
            v.s0 = f2bf_o(acc.s0 * inv);
            v.s1 = f2bf_o(acc.s1 * inv);
            v.s2 = f2bf_o(acc.s2 * inv);
            v.s3 = f2bf_o(acc.s3 * inv);
            v.s4 = f2bf_o(acc.s4 * inv);
            v.s5 = f2bf_o(acc.s5 * inv);
            v.s6 = f2bf_o(acc.s6 * inv);
            v.s7 = f2bf_o(acc.s7 * inv);
            *(__global ushort8 *)dst = v;
        }
    }
}

/* TX/RX probe: a shader copy for pinned host <-> device USM.  The blitter
 * serialises all host transfers on this card (test/txrx_test.cpp), so this is
 * the only way to get a second engine onto the PCIe path. */
__kernel void usm_copy(__global const uint4 *src, __global uint4 *dst, uint n4) {
    const uint n = get_global_size(0);
    for (uint i = get_global_id(0); i < n4; i += n) dst[i] = src[i];
}

/* silu(gate) * up when the gate/up GEMM wrote bf16 straight out (RT_GEMM_DST=bf16):
 * same layout as silu_mul -- up in [0,F), gate in [F,2F) of each row. */
__kernel void silu_mul_b(__global const ushort *src, __global ushort *dst, int F) {
    int j = get_global_id(0);
    int m = get_global_id(1);
    if (j >= F) return;
    float up = as_float((uint)src[(size_t)m * 2 * F + j] << 16);
    float g = as_float((uint)src[(size_t)m * 2 * F + F + j] << 16);
    float v = up * (g / (1.0f + exp(-g)));
    dst[(size_t)m * F + j] = (ushort)(as_uint(v) >> 16);
}

/* LoRA side-branch epilogue: base[row, col0:col0+cols] += scale * delta.
 * The base tile may be bf16 (default) or f32 (RT_GEMM_DST=f32). */
__kernel void lora_add_bf16(__global ushort *base, __global const float *delta,
                            float scale, unsigned rows, unsigned cols,
                            unsigned stride, unsigned col0, unsigned delta_stride) {
    unsigned n = rows * cols;
    unsigned i = get_global_id(0) * 8u;
    if (i >= n) return;
    unsigned r = i / cols;
    unsigned c = i - r * cols;
    if (c + 8u <= cols && i + 8u <= n) {
        size_t bi = (size_t)r * stride + col0 + c;
        const __global ushort8 *bp = (const __global ushort8 *)(base + bi);
        const __global float8 *dp = (const __global float8 *)(delta + (size_t)r * delta_stride + c);
        ushort8 o;
        o.s0 = f2bf_o(as_float((uint)bp->s0 << 16) + scale * dp->s0);
        o.s1 = f2bf_o(as_float((uint)bp->s1 << 16) + scale * dp->s1);
        o.s2 = f2bf_o(as_float((uint)bp->s2 << 16) + scale * dp->s2);
        o.s3 = f2bf_o(as_float((uint)bp->s3 << 16) + scale * dp->s3);
        o.s4 = f2bf_o(as_float((uint)bp->s4 << 16) + scale * dp->s4);
        o.s5 = f2bf_o(as_float((uint)bp->s5 << 16) + scale * dp->s5);
        o.s6 = f2bf_o(as_float((uint)bp->s6 << 16) + scale * dp->s6);
        o.s7 = f2bf_o(as_float((uint)bp->s7 << 16) + scale * dp->s7);
        *(__global ushort8 *)(base + bi) = o;
        return;
    }
    for (unsigned j = 0; j < 8u && i + j < n; ++j) {
        unsigned idx = i + j;
        unsigned rr = idx / cols;
        unsigned cc = idx - rr * cols;
        size_t bi = (size_t)rr * stride + col0 + cc;
        float b = as_float((uint)base[bi] << 16);
        base[bi] = f2bf_o(b + scale * delta[(size_t)rr * delta_stride + cc]);
    }
}

__kernel void lora_add_f32(__global float *base, __global const float *delta,
                           float scale, unsigned rows, unsigned cols,
                           unsigned stride, unsigned col0, unsigned delta_stride) {
    unsigned n = rows * cols;
    unsigned i = get_global_id(0) * 8u;
    if (i >= n) return;
    unsigned r = i / cols;
    unsigned c = i - r * cols;
    if (c + 8u <= cols && i + 8u <= n) {
        size_t bi = (size_t)r * stride + col0 + c;
        const __global float8 *bp = (const __global float8 *)(base + bi);
        const __global float8 *dp = (const __global float8 *)(delta + (size_t)r * delta_stride + c);
        float8 o = *bp;
        o.s0 += scale * dp->s0;
        o.s1 += scale * dp->s1;
        o.s2 += scale * dp->s2;
        o.s3 += scale * dp->s3;
        o.s4 += scale * dp->s4;
        o.s5 += scale * dp->s5;
        o.s6 += scale * dp->s6;
        o.s7 += scale * dp->s7;
        *(__global float8 *)(base + bi) = o;
        return;
    }
    for (unsigned j = 0; j < 8u && i + j < n; ++j) {
        unsigned idx = i + j;
        unsigned rr = idx / cols;
        unsigned cc = idx - rr * cols;
        size_t bi = (size_t)rr * stride + col0 + cc;
        base[bi] += scale * delta[(size_t)rr * delta_stride + cc];
    }
}

/* ---------------------------------------------------------------------------
 * MiniMax-H3 block pieces
 * ------------------------------------------------------------------------- */

/* norm1/norm2 + adaLN modulate: out = rmsnorm(x) * a + b, per row.
 * `a` folds the RMSNorm weight and the (1 + scale) term, `b` is the shift.
 * One workgroup per row; d is a multiple of 8 (checked on the host). */
__kernel void rms_ada(__global const ushort *x, __global const float *a,
                      __global const float *b, __global ushort *out,
                      int d, float eps) {
    const int r = get_group_id(0);   // one workgroup per row
    const int lid = get_local_id(0), nt = get_local_size(0);
    __local float sm[256];
    const __global ushort *xr = x + (size_t)r * d;
    __global ushort *orow = out + (size_t)r * d;
    float acc = 0.0f;
    for (int j = lid; j < d; j += nt) {
        float v = as_float((uint)xr[j] << 16);
        acc += v * v;
    }
    sm[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = nt / 2; st > 0; st >>= 1) {
        if (lid < st) sm[lid] += sm[lid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float inv = rsqrt(sm[0] / (float)d + eps);
    for (int j = lid; j < d; j += nt) {
        float v = as_float((uint)xr[j] << 16) * inv * a[j] + b[j];
        orow[j] = (ushort)(as_uint(v) >> 16);
    }
}

/* gated residual: out = res + gate * delta, 8 channels per work item. */
__kernel void res_gate(__global const ushort *res, __global const ushort *delta,
                       __global const float *gate, __global ushort *out, int d) {
    const size_t i = (size_t)get_global_id(0) * 8u;
    const int j = (int)(i % (size_t)d);
    const __global ushort *rp = res + i;
    const __global ushort *dp = delta + i;
    const __global float *gp = gate + j;
    __global ushort *op = out + i;
    for (int k = 0; k < 8; ++k) {
        float v = as_float((uint)rp[k] << 16) + gp[k] * as_float((uint)dp[k] << 16);
        op[k] = (ushort)(as_uint(v) >> 16);
    }
}

/* QK-RMSNorm (per head, over dh) + 3-axis RoPE on the first `rope` dims, applied
 * to the raw QKV GEMM output before the A2A packs the planes — the plane layout
 * is swizzled, this one is [token][3*di] with the dims in natural order.
 *   grid.x = local rows, grid.y = 2 * heads  (0..heads-1 = Q, heads.. = K)
 *   32 lanes, 4 dims each; the row is staged in SLM so the rope partner
 *   (j +- rope/2) is free. */
__kernel void qk_norm_rope(__global ushort *qkv, __global const float *w,
                           __global const float *cosT, __global const float *sinT,
                           int qkv_n, int di, int dh, int rope, int t0, int heads, float eps) {
    const int r = get_group_id(0);
    const int y = get_group_id(1);
    const int h = y % heads;
    const int isk = y / heads;
    const int lid = get_local_id(0);
    const int d4 = lid * 4;
    __local float x[128];
    __local float red[32];
    __global ushort *base = qkv + (size_t)r * qkv_n + (isk ? di : 0) + h * dh;
    for (int k = 0; k < 4; ++k) x[d4 + k] = as_float((uint)base[d4 + k] << 16);
    float s = 0.0f;
    for (int k = 0; k < 4; ++k) s += x[d4 + k] * x[d4 + k];
    red[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = 16; st > 0; st >>= 1) {
        if (lid < st) red[lid] += red[lid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float inv = rsqrt(red[0] / (float)dh + eps);
    const size_t g = (size_t)(t0 + r);
    const __global float *ct = cosT + g * (size_t)rope;
    const __global float *st_ = sinT + g * (size_t)rope;
    const int hf = rope / 2;
    const __global float *wp = w + (isk ? dh : 0);   // [2][dh]: Q then K
    for (int k = 0; k < 4; ++k) {
        const int j = d4 + k;
        float v = x[j] * inv * wp[j];
        if (j < rope) {
            const int p = j < hf ? j + hf : j - hf;
            const float pv = x[p] * inv * wp[p];
            v = j < hf ? v * ct[j] - pv * st_[j] : v * ct[j] + pv * st_[j];
        }
        base[j] = (ushort)(as_uint(v) >> 16);
    }
}

/* ---------------------------------------------------------------------------
 * real-input (fl2va ladder) pieces.  The synthetic path above truncates f32 ->
 * bf16 (`as_uint(v) >> 16`); the real path rounds to nearest even like
 * `torch.to(bfloat16)` does, because a truncation bias compounds over 50 blocks.
 * ------------------------------------------------------------------------- */
inline ushort rn_bf16(float v) {
    uint u = as_uint(v);
    if ((u & 0x7F800000u) == 0x7F800000u) return (ushort)(u >> 16);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (ushort)(u >> 16);
}

/* zero n bf16 values (the padded tail of the packed sequence) */
__kernel void zero_bf16(__global ushort *p, unsigned n) {
    unsigned i = get_global_id(0) * 8u;
    if (i + 7u < n) {
        *(__global ushort4 *)(p + i) = (ushort4)(0);
        *(__global ushort4 *)(p + i + 4) = (ushort4)(0);
    } else {
        for (; i < n; ++i) p[i] = 0;
    }
}

/* per-row adaLN: out[r] = rmsnorm(x[r]) * a[idx[r]] + b[idx[r]]  (idx in int16) */
__kernel void rms_ada_rows(__global const ushort *x, __global const float *a,
                           __global const float *b, __global const short *idx,
                           __global ushort *out, int d, float eps) {
    const int r = get_group_id(0);
    const int lid = get_local_id(0), nt = get_local_size(0);
    __local float sm[256];
    const int ix = (int)idx[r];
    const __global ushort *xr = x + (size_t)r * d;
    __global ushort *orow = out + (size_t)r * d;
    const __global float *ar = a + (size_t)ix * d;
    const __global float *br = b + (size_t)ix * d;
    float acc = 0.0f;
    for (int j = lid; j < d; j += nt) {
        float v = as_float((uint)xr[j] << 16);
        acc += v * v;
    }
    sm[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = nt / 2; st > 0; st >>= 1) {
        if (lid < st) sm[lid] += sm[lid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float inv = rsqrt(sm[0] / (float)d + eps);
    for (int j = lid; j < d; j += nt) {
        float v = as_float((uint)xr[j] << 16) * inv * ar[j] + br[j];
        orow[j] = rn_bf16(v);
    }
}

/* per-row gated residual: res[r] = res[r] + g[idx[r]] * delta[r] */
__kernel void res_gate_rows(__global ushort *res, __global const ushort *delta,
                            __global const float *g, __global const short *idx, int d) {
    const size_t i = (size_t)get_global_id(0) * 8u;
    const int r = (int)(i / (size_t)d);
    const int j = (int)(i % (size_t)d);
    const __global float *gp = g + (size_t)(int)idx[r] * d + j;
    __global ushort *rp = res + i;
    const __global ushort *dp = delta + i;
    for (int k = 0; k < 8; ++k) {
        float v = as_float((uint)rp[k] << 16) + gp[k] * as_float((uint)dp[k] << 16);
        rp[k] = rn_bf16(v);
    }
}

// ---------------------------------------------------------------------------
// TODO_13: decode the linear cinfba-12 AdaLN cache on the GPU
// ---------------------------------------------------------------------------
// The record codec is the same as qkv_comp_decode (12 B payload per 8 values,
// 16 B sidecar on escape).  The AdaLN cache stores pre-fold bf16, so the norm
// scale component needs normw[j] * (1 + v) on the fly.
inline uint4 cinfba_decode8(__global const uint *rec, __global const uint4 *side, uint H) {
    const uint lox = rec[0], loy = rec[1], code = rec[2];
    if (code == 0xFFFFFFFFu) return side[lox];
    const uint hrep = H * 0x01010101u;
    const uint rot = (code >> 4) | (code << 28);
    const uint hi0 = (code & 0x87878787u) + hrep;
    const uint hi1 = (rot & 0x87878787u) + hrep;
    const uint m = 0xFF00FF00u, nm = ~m;
    uint4 o;
    o.x = (hi0 & m) | (lox & nm);
    uint q = (lox & m) | (hi0 & nm);
    o.y = (q >> 8) | (q << 24);
    o.z = (hi1 & m) | (loy & nm);
    q = (loy & m) | (hi1 & nm);
    o.w = (q >> 8) | (q << 24);
    return o;
}

// out[r] = rmsnorm(x[r]) * (normw * (1 + a[idx[r]])) + b[idx[r]]
// The sum pass is deliberately the same `j = lid; j < d; j += nt` order as
// rms_ada_rows so the f32 inverse RMS (and therefore every output) can stay
// bit-exact.  Only the output pass is re-ordered to consume one 8-value record
// per work item.
__kernel void rms_ada_cinfba_rows(
        __global const ushort *x,
        __global const uint *rec_a, __global const uint *rec_b,
        __global const uint4 *side_a, __global const uint4 *side_b,
        __global const uchar *h_a, __global const uchar *h_b,
        __global const float *normw,
        __global const short *idx,
        __global ushort *out, int d, float eps, uint R) {
    const int r = get_group_id(0);
    const int lid = get_local_id(0), nt = get_local_size(0);
    __local float sm[256];
    const int ix = (int)idx[r];
    const __global ushort *xr = x + (size_t)r * d;
    __global ushort *orow = out + (size_t)r * d;
    const __global uint *ra = rec_a + (size_t)ix * R * 3;
    const __global uint *rb = rec_b + (size_t)ix * R * 3;
    const uint Ha = (uint)h_a[ix], Hb = (uint)h_b[ix];
    float acc = 0.0f;
    for (int j = lid; j < d; j += nt) {
        const float v = as_float((uint)xr[j] << 16);
        acc += v * v;
    }
    sm[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = nt / 2; st > 0; st >>= 1) {
        if (lid < st) sm[lid] += sm[lid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float inv = rsqrt(sm[0] / (float)d + eps);
    for (int rec = lid; rec < (int)R; rec += nt) {
        const int j = rec * 8;
        const uint4 oa = cinfba_decode8(ra + (size_t)rec * 3, side_a, Ha);
        const uint4 ob = cinfba_decode8(rb + (size_t)rec * 3, side_b, Hb);
        const uint wa[4] = {oa.x, oa.y, oa.z, oa.w};
        const uint wb[4] = {ob.x, ob.y, ob.z, ob.w};
        ushort ov[8];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int k = q * 2 + t;
                const float va = as_float(((wa[q] >> (t * 16)) & 0xFFFFu) << 16);
                const float vb = as_float(((wb[q] >> (t * 16)) & 0xFFFFu) << 16);
                const float xv = as_float((uint)xr[j + k] << 16);
                const float a = normw[j + k] * (1.0f + va);
                ov[k] = rn_bf16(xv * inv * a + vb);
            }
        }
        *(__global ushort4 *)(orow + j) = (ushort4)(ov[0], ov[1], ov[2], ov[3]);
        *(__global ushort4 *)(orow + j + 4) = (ushort4)(ov[4], ov[5], ov[6], ov[7]);
    }
}

// Decode one layer's active cinfba table rows into the existing f32 AdaLN
// table.  Layout: rec[6][TR][R][3], h[6][TR], tab[6][stride][d]; components
// p=1 and p=4 get normw[0]/normw[1] folded in.  This is the low-cost
// decode-to-table alternative to putting the decode inside each token kernel.
__kernel void adaln_decode_layer(
        __global const uint *rec, __global const uint4 *side,
        __global const uchar *h, __global const float *normw,
        __global float *tab, uint TR, uint R, int d, uint tab_stride) {
    const size_t gid = (size_t)get_global_id(0);
    if (gid >= (size_t)6 * TR * R) return;
    const uint rec_i = (uint)(gid % R);
    const uint rowc = (uint)(gid / R);
    const uint row = rowc % TR;
    const uint p = rowc / TR;
    const uint H = (uint)h[rowc];
    const uint4 o = cinfba_decode8(rec + gid * 3, side, H);
    const uint w[4] = {o.x, o.y, o.z, o.w};
    __global float *dst = tab + ((size_t)p * tab_stride + row) * (size_t)d +
                          (size_t)rec_i * 8u;
    const __global float *nw = p == 1u ? normw : (p == 4u ? normw + d : 0);
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int k = q * 2 + t;
            float v = as_float(((w[q] >> (t * 16)) & 0xFFFFu) << 16);
            if (nw) v = nw[(size_t)rec_i * 8u + k] * (1.0f + v);
            dst[k] = v;
        }
    }
}

// Encode one layer's bf16 AdaLN table to linear cinfba-12 records.  H per row
// is selected on the host (cheap: 0.08 s for the full 97-slot cache); the GPU
// does the 0.80 s per-record bit packing.  Escapes use a global sidecar counter;
// the host knows the exact escape count from the H-selection pass and sizes
// `side` to it.  rec layout is [nrows][R][3] for this layer.
__kernel void adaln_encode_layer(
        __global const ushort *tab, __global const uchar *h,
        __global uint *rec, __global uint4 *side, __global uint *counter,
        uint nrows, uint R, int d, uint row_base, uint side_cap) {
    const size_t gid = (size_t)get_global_id(0);
    if (gid >= (size_t)nrows * R) return;
    const uint row = (uint)(gid / R);
    const uint rr = (uint)(gid % R);
    const uint H = (uint)h[row_base + row];
    const __global ushort *v = tab + (size_t)row * d + (size_t)rr * 8;
    uint q[8], s[8];
    int bad = 0;
    for (int i = 0; i < 8; ++i) {
        const uint w = v[i];
        s[i] = (w >> 15) & 1u;
        const int E = (int)((w >> 7) & 0xFFu);
        const int qq = (E >> 1) - (int)H;
        if (qq < 0 || qq > 7) {
            bad = 1;
            q[i] = 0;
        } else {
            q[i] = (uint)qq;
        }
    }
    const uint lox = (v[0] & 0xFFu) | ((v[2] & 0xFFu) << 8) |
                     ((v[1] & 0xFFu) << 16) | ((v[3] & 0xFFu) << 24);
    const uint loy = (v[4] & 0xFFu) | ((v[6] & 0xFFu) << 8) |
                     ((v[5] & 0xFFu) << 16) | ((v[7] & 0xFFu) << 24);
    const int hi0_idx[4] = {3, 0, 2, 1};
    const int hi1_idx[4] = {7, 4, 6, 5};
    const int hi1w_idx[4] = {5, 7, 4, 6};
    uint code = 0;
    for (int j = 0; j < 4; ++j) {
        const uint b = (s[hi0_idx[j]] << 7) | q[hi0_idx[j]] |
                       ((q[hi1_idx[j]] & 7u) << 4) | (s[hi1w_idx[j]] << 3);
        code |= b << (8 * j);
    }
    if (bad || code == 0xFFFFFFFFu) {
        const uint idx = atomic_add(counter, 1u);
        uint4 raw;
        raw.x = (uint)v[0] | ((uint)v[1] << 16);
        raw.y = (uint)v[2] | ((uint)v[3] << 16);
        raw.z = (uint)v[4] | ((uint)v[5] << 16);
        raw.w = (uint)v[6] | ((uint)v[7] << 16);
        if (idx < side_cap) side[idx] = raw;
        rec[3 * gid + 0] = idx;
        rec[3 * gid + 1] = 0;
        rec[3 * gid + 2] = 0xFFFFFFFFu;
    } else {
        rec[3 * gid + 0] = lox;
        rec[3 * gid + 1] = loy;
        rec[3 * gid + 2] = code;
    }
}

// Same as rms_ada_rows but with an 8-wide f32 table output pass: the fair
// no-compression baseline for rms_ada_cinfba_rows.
__kernel void rms_ada_vec_rows(
        __global const ushort *x,
        __global const float *a, __global const float *b,
        __global const short *idx,
        __global ushort *out, int d, float eps) {
    const int r = get_group_id(0);
    const int lid = get_local_id(0), nt = get_local_size(0);
    __local float sm[256];
    const int ix = (int)idx[r];
    const __global ushort *xr = x + (size_t)r * d;
    __global ushort *orow = out + (size_t)r * d;
    const __global float *ar = a + (size_t)ix * d;
    const __global float *br = b + (size_t)ix * d;
    float acc = 0.0f;
    for (int j = lid; j < d; j += nt) {
        const float v = as_float((uint)xr[j] << 16);
        acc += v * v;
    }
    sm[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = nt / 2; st > 0; st >>= 1) {
        if (lid < st) sm[lid] += sm[lid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float inv = rsqrt(sm[0] / (float)d + eps);
    const int R = d / 8;
    for (int rec = lid; rec < R; rec += nt) {
        const int j = rec * 8;
        const float8 av = *(__global const float8 *)(ar + j);
        const float8 bv = *(__global const float8 *)(br + j);
        const ushort8 xv = *(__global const ushort8 *)(xr + j);
        ushort8 ov;
        ov.s0 = rn_bf16(as_float((uint)xv.s0 << 16) * inv * av.s0 + bv.s0);
        ov.s1 = rn_bf16(as_float((uint)xv.s1 << 16) * inv * av.s1 + bv.s1);
        ov.s2 = rn_bf16(as_float((uint)xv.s2 << 16) * inv * av.s2 + bv.s2);
        ov.s3 = rn_bf16(as_float((uint)xv.s3 << 16) * inv * av.s3 + bv.s3);
        ov.s4 = rn_bf16(as_float((uint)xv.s4 << 16) * inv * av.s4 + bv.s4);
        ov.s5 = rn_bf16(as_float((uint)xv.s5 << 16) * inv * av.s5 + bv.s5);
        ov.s6 = rn_bf16(as_float((uint)xv.s6 << 16) * inv * av.s6 + bv.s6);
        ov.s7 = rn_bf16(as_float((uint)xv.s7 << 16) * inv * av.s7 + bv.s7);
        *(__global ushort8 *)(orow + j) = ov;
    }
}

// Same as res_gate_rows with float8 table loads / vector stores.
__kernel void res_gate_vec_rows(
        __global ushort *res, __global const ushort *delta,
        __global const float *g, __global const short *idx, int d) {
    const size_t i = (size_t)get_global_id(0) * 8u;
    const int r = (int)(i / (size_t)d);
    const int j = (int)(i % (size_t)d);
    const __global float *gp = g + (size_t)(int)idx[r] * d + j;
    const float8 gv = *(__global const float8 *)gp;
    const ushort8 rv = *(__global const ushort8 *)(res + i);
    const ushort8 dv = *(__global const ushort8 *)(delta + i);
    ushort8 ov;
    ov.s0 = rn_bf16(as_float((uint)rv.s0 << 16) + gv.s0 * as_float((uint)dv.s0 << 16));
    ov.s1 = rn_bf16(as_float((uint)rv.s1 << 16) + gv.s1 * as_float((uint)dv.s1 << 16));
    ov.s2 = rn_bf16(as_float((uint)rv.s2 << 16) + gv.s2 * as_float((uint)dv.s2 << 16));
    ov.s3 = rn_bf16(as_float((uint)rv.s3 << 16) + gv.s3 * as_float((uint)dv.s3 << 16));
    ov.s4 = rn_bf16(as_float((uint)rv.s4 << 16) + gv.s4 * as_float((uint)dv.s4 << 16));
    ov.s5 = rn_bf16(as_float((uint)rv.s5 << 16) + gv.s5 * as_float((uint)dv.s5 << 16));
    ov.s6 = rn_bf16(as_float((uint)rv.s6 << 16) + gv.s6 * as_float((uint)dv.s6 << 16));
    ov.s7 = rn_bf16(as_float((uint)rv.s7 << 16) + gv.s7 * as_float((uint)dv.s7 << 16));
    *(__global ushort8 *)(res + i) = ov;
}

// res[r] = res[r] + gate[idx[r]] * delta[r], gate decoded on the fly.
__kernel void res_gate_cinfba_rows(
        __global ushort *res, __global const ushort *delta,
        __global const uint *rec, __global const uint4 *side,
        __global const uchar *h, __global const short *idx, int d, uint R) {
    const size_t i = (size_t)get_global_id(0) * 8u;
    const int r = (int)(i / (size_t)d);
    const int j = (int)(i % (size_t)d);
    const int ix = (int)idx[r];
    const uint H = (uint)h[ix];
    const __global uint *rp = rec + ((size_t)ix * R + (size_t)(j / 8)) * 3;
    const uint4 o = cinfba_decode8(rp, side, H);
    const uint w[4] = {o.x, o.y, o.z, o.w};
    __global ushort *res_r = res + i;
    const __global ushort *dp = delta + i;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int k = q * 2 + t;
            const float vg = as_float(((w[q] >> (t * 16)) & 0xFFFFu) << 16);
            const float v = as_float((uint)res_r[k] << 16) + vg * as_float((uint)dp[k] << 16);
            res_r[k] = rn_bf16(v);
        }
    }
}

/* dst[n][cols] = bf16(src[n][cols] + bias[cols])  (the patch projections' epilogue) */
__kernel void bias_cast_bf16(__global const float *src, __global const float *bias,
                             __global ushort *dst, unsigned n, int cols) {
    unsigned i = get_global_id(0) * 8u;
    if (i + 7u < n) {
        int j = (int)(i % (unsigned)cols);
        float8 f = *(__global const float8 *)(src + i);
        float8 b = *(__global const float8 *)(bias + j);
        ushort8 o;
        o.s0 = rn_bf16(f.s0 + b.s0);
        o.s1 = rn_bf16(f.s1 + b.s1);
        o.s2 = rn_bf16(f.s2 + b.s2);
        o.s3 = rn_bf16(f.s3 + b.s3);
        o.s4 = rn_bf16(f.s4 + b.s4);
        o.s5 = rn_bf16(f.s5 + b.s5);
        o.s6 = rn_bf16(f.s6 + b.s6);
        o.s7 = rn_bf16(f.s7 + b.s7);
        *(__global ushort8 *)(dst + i) = o;
    } else {
        for (; i < n; ++i) dst[i] = rn_bf16(src[i] + bias[i % (unsigned)cols]);
    }
}

/* QK-RMSNorm + 3-axis RoPE, round-to-nearest variant (same contract as qk_norm_rope) */
__kernel void qk_norm_rope_rn(__global ushort *qkv, __global const float *w,
                              __global const float *cosT, __global const float *sinT,
                              int qkv_n, int di, int dh, int rope, int t0, int heads, float eps) {
    const int r = get_group_id(0);
    const int y = get_group_id(1);
    const int h = y % heads;
    const int isk = y / heads;
    const int lid = get_local_id(0);
    const int d4 = lid * 4;
    __local float x[128];
    __local float red[32];
    __global ushort *base = qkv + (size_t)r * qkv_n + (isk ? di : 0) + h * dh;
    for (int k = 0; k < 4; ++k) x[d4 + k] = as_float((uint)base[d4 + k] << 16);
    float s = 0.0f;
    for (int k = 0; k < 4; ++k) s += x[d4 + k] * x[d4 + k];
    red[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = 16; st > 0; st >>= 1) {
        if (lid < st) red[lid] += red[lid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float inv = rsqrt(red[0] / (float)dh + eps);
    const size_t g = (size_t)(t0 + r);
    const __global float *ct = cosT + g * (size_t)rope;
    const __global float *st_ = sinT + g * (size_t)rope;
    const int hf = rope / 2;
    const __global float *wp = w + (isk ? dh : 0);
    for (int k = 0; k < 4; ++k) {
        const int j = d4 + k;
        float v = x[j] * inv * wp[j];
        if (j < rope) {
            const int p = j < hf ? j + hf : j - hf;
            const float pv = x[p] * inv * wp[p];
            v = j < hf ? v * ct[j] - pv * st_[j] : v * ct[j] + pv * st_[j];
        }
        base[j] = rn_bf16(v);
    }
}

// Diagnostic: exponent histogram of the remote QKV A2A stream (research only;
// RT_QKV_HIST).  The stream is head-major Q|K|V slices of `rpt` records each;
// one record is 8 bf16 values (16 B).  out layout per stream slice:
// [3 tensors][256 exponent bins + NH per-record escape counters].
// Escape is the A750 scheme-B rule (any value outside [2H,2H+15], or the
// whole record has sign=1 and q=7, i.e. code would be 0xFFFFFFFF).
#define QKV_HIST_NH 6
#define QKV_HIST_STRIDE (256 + QKV_HIST_NH)
__kernel void qkv_hist(__global const uint4 *raw, __global uint *out,
                       uint nrec, uint rpt) {
    __local uint h[3 * QKV_HIST_STRIDE];
    const uint lid = get_local_id(0);
    for (uint i = lid; i < 3 * QKV_HIST_STRIDE; i += get_local_size(0)) h[i] = 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint gid = get_global_id(0), gsz = get_global_size(0);
    for (uint i = gid; i < nrec; i += gsz) {
        const uint t = (i / rpt) % 3u;
        const uint4 r = raw[i];
        ushort v[8];
        v[0] = (ushort)(r.x & 0xFFFFu); v[1] = (ushort)(r.x >> 16);
        v[2] = (ushort)(r.y & 0xFFFFu); v[3] = (ushort)(r.y >> 16);
        v[4] = (ushort)(r.z & 0xFFFFu); v[5] = (ushort)(r.z >> 16);
        v[6] = (ushort)(r.w & 0xFFFFu); v[7] = (ushort)(r.w >> 16);
        uint mn = 255u, mx = 0u, alls = 1u;
        for (int j = 0; j < 8; ++j) {
            const uint w = v[j];
            const uint E = (w >> 7) & 0xFFu;
            mn = min(mn, E); mx = max(mx, E);
            alls &= (w >> 15) & 1u;
            atomic_add(&h[t * QKV_HIST_STRIDE + E], 1u);
        }
        for (uint k = 0; k < QKV_HIST_NH; ++k) {
            const uint H = 55u + k;
            const uint lo = 2u * H, hi = lo + 15u;
            const uint outside = (mn < lo) || (mx > hi);
            const uint conflict = alls && (mn >= hi - 1u) && (mx <= hi);
            if (outside || conflict) atomic_add(&h[t * QKV_HIST_STRIDE + 256u + k], 1u);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint i = lid; i < 3 * QKV_HIST_STRIDE; i += get_local_size(0))
        if (h[i]) atomic_add(&out[i], h[i]);
}

// ---------------------------------------------------------------------------
// QKV A2A cinfba-12 codec (prototype; `--qkv-cinfba`).
//
// The remote QKV stream is a destination's contiguous head-major Q|K|V slices,
// each slice `rpt` records of 8 bf16 values (16 B raw).  One record is stored as
// 3 dwords (12 B); anything that does not fit the exponent window is kept
// bit-exactly in a 16 B sidecar, and the record's first dword is the 32-bit
// sidecar index.  H is selected per (layer, tensor) on the host and passed as
// Hq/Hk/Hv; the receiver uses the same static table.  Record order is linear
// (unlike the 16x16 tiled weight stream), so every head/tensor slice keeps its
// own 8-value grouping.
// ---------------------------------------------------------------------------
inline uint a2a_qidx(uint w, uint H, uint *q) {
    const uint E = (w >> 7) & 0xFFu;
    const int qq = (int)(E >> 1) - (int)H;
    *q = (uint)qq;
    return (qq < 0 || qq > 7);
}

__kernel void qkv_comp_encode(__global const uint4 *raw, __global uint *rec,
                              __global uint4 *side, __global uint *counter,
                              uint nrec, uint rpt, uint Hq, uint Hk, uint Hv,
                              uint side_cap) {
    const uint gid = get_global_id(0);
    if (gid >= nrec) return;
    const uint t = (gid / rpt) % 3u;
    const uint H = t == 0u ? Hq : (t == 1u ? Hk : Hv);
    const uint4 r = raw[gid];
    ushort v[8];
    v[0] = (ushort)(r.x & 0xFFFFu); v[1] = (ushort)(r.x >> 16);
    v[2] = (ushort)(r.y & 0xFFFFu); v[3] = (ushort)(r.y >> 16);
    v[4] = (ushort)(r.z & 0xFFFFu); v[5] = (ushort)(r.z >> 16);
    v[6] = (ushort)(r.w & 0xFFFFu); v[7] = (ushort)(r.w >> 16);
    uint q[8], s[8];
    int bad = 0;
    for (int i = 0; i < 8; ++i) {
        const uint w = v[i];
        s[i] = (w >> 15) & 1u;
        bad |= (int)a2a_qidx(w, H, &q[i]);
    }
    uint lox = (v[0] & 0xFFu) | ((v[2] & 0xFFu) << 8) |
               ((v[1] & 0xFFu) << 16) | ((v[3] & 0xFFu) << 24);
    uint loy = (v[4] & 0xFFu) | ((v[6] & 0xFFu) << 8) |
               ((v[5] & 0xFFu) << 16) | ((v[7] & 0xFFu) << 24);
    const int hi0_idx[4] = {3, 0, 2, 1};
    const int hi1_idx[4] = {7, 4, 6, 5};
    const int hi1w_idx[4] = {5, 7, 4, 6};
    uint code = 0;
    for (int j = 0; j < 4; ++j) {
        uint b = (s[hi0_idx[j]] << 7) | (q[hi0_idx[j]] & 7u) |
                 ((q[hi1_idx[j]] & 7u) << 4) | (s[hi1w_idx[j]] << 3);
        code |= b << (8 * j);
    }
    if (bad || code == 0xFFFFFFFFu) {
        const uint idx = atomic_add(counter, 1u);
        rec[3 * gid + 0] = idx;
        rec[3 * gid + 1] = 0;
        rec[3 * gid + 2] = 0xFFFFFFFFu;
        if (idx < side_cap) side[idx] = r;
    } else {
        rec[3 * gid + 0] = lox;
        rec[3 * gid + 1] = loy;
        rec[3 * gid + 2] = code;
    }
}

// 2D grid: x = record in a head/tensor slice, y = head*3 + {Q,K,V}.  The output
// record goes straight into the receiver's attention plane (no bf16 bounce
// buffer); the plane/token offsets are the same ones h2d_qkv used for raw A2A.
__kernel void qkv_comp_decode(__global const uint *rec, __global const uint4 *side,
                              __global ushort *q_planes, __global ushort *k_planes,
                              __global ushort *v_planes,
                              uint rpt, uint t0, uint q_plane, uint kv_plane,
                              uint Hq, uint Hk, uint Hv) {
    const uint j = get_global_id(0);
    const uint y = get_global_id(1);
    if (j >= rpt) return;
    const uint t = y % 3u;
    const uint hl = y / 3u;
    const uint H = t == 0u ? Hq : (t == 1u ? Hk : Hv);
    const uint idx = y * rpt + j;
    const uint lox = rec[3 * idx + 0];
    const uint loy = rec[3 * idx + 1];
    const uint code = rec[3 * idx + 2];
    uint4 o;
    if (code == 0xFFFFFFFFu) {
        o = side[lox];
    } else {
        const uint hrep = H * 0x01010101u;
        const uint rot = (code >> 4) | (code << 28);
        const uint hi0 = (code & 0x87878787u) + hrep;
        const uint hi1 = (rot & 0x87878787u) + hrep;
        const uint m = 0xFF00FF00u, nm = ~m;
        o.x = (hi0 & m) | (lox & nm);
        uint q = (lox & m) | (hi0 & nm);
        o.y = (q >> 8) | (q << 24);
        o.z = (hi1 & m) | (loy & nm);
        q = (loy & m) | (hi1 & nm);
        o.w = (q >> 8) | (q << 24);
    }
    __global ushort *dst;
    if (t == 0u)
        dst = q_planes + (size_t)hl * (q_plane / 2u) +
              (size_t)(t0 / 64u) * 8192u + (size_t)j * 8u;
    else if (t == 1u)
        dst = k_planes + (size_t)hl * (kv_plane / 2u) +
              (size_t)(t0 / 32u) * 4096u + (size_t)j * 8u;
    else
        dst = v_planes + (size_t)hl * (kv_plane / 2u) +
              (size_t)(t0 / 32u) * 4096u + (size_t)j * 8u;
    *(__global uint4 *)dst = o;
}
