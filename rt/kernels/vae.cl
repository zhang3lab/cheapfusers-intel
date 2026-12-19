// vae.cl -- MiniMax-H3 visual-VAE decoder block kernels.
//
// The VAE block has no AdaLN and no packing: 36 identical blocks of
//   h += attn(rmsnorm(h)) * scale1 ;  h += ffn(rmsnorm(h)) * scale2
// with f16 GEMMs, f32 norms/residuals, and per-head QK-RMSNorm + 3-axis RoPE.
// AOT-compiled to DG2 zebin by ocloc (see the Makefile).
//
// Layouts:
//   x / h      f32 [rows][d]            (residual stream, f32)
//   norm16     f16 [rows][d]            (GEMM input)
//   q, k, v    f32 [rows][heads*64]     (GEMM output; q/k before QK-norm)
//   qh, kh, vh f16 [rows][heads*64]     (attention input)
//   cos/sin    f32 [rows][48]           (per token, broadcast over heads)
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// out = rmsnorm(x) * w   (x is the f32 residual stream; out is f16 for the GEMM)
__kernel void vae_rms_norm(__global const float *x, __global const float *w,
                           __global half *out, int d, float eps) {
    const int r = get_group_id(0);
    const int lid = get_local_id(0), nt = get_local_size(0);
    __local float sm[256];
    __global const float *xr = x + (size_t)r * d;
    __global half *orow = out + (size_t)r * d;
    float acc = 0.0f;
    for (int j = lid; j < d; j += nt) {
        const float v = xr[j];
        acc += v * v;
    }
    sm[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = nt >> 1; st > 0; st >>= 1) {
        if (lid < st) sm[lid] += sm[lid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float inv = rsqrt(sm[0] / (float)d + eps);
    for (int j = lid; j < d; j += nt) orow[j] = (half)(xr[j] * inv * w[j]);
}

// QK-RMSNorm (over dh, per head) + rotate-half RoPE on the first `rope` dims.
// One workgroup of `dh` lanes per (row, which: 0=q 1=k), loops over heads.
__kernel void vae_qk_rope(__global const float *q, __global const float *k,
                          __global const float *cosT, __global const float *sinT,
                          __global half *qo, __global half *ko,
                          int heads, int dh, int rope, float eps) {
    const int r = get_group_id(0);
    const int which = get_group_id(1);
    const int lid = get_local_id(0);
    __local float sm[128];
    const __global float *src = (which ? k : q) + (size_t)r * heads * dh;
    __global half *dst = (which ? ko : qo) + (size_t)r * heads * dh;
    const __global float *cs = cosT + (size_t)r * rope;
    const __global float *sn = sinT + (size_t)r * rope;
    for (int h = 0; h < heads; ++h) {
        const __global float *s = src + (size_t)h * dh;
        __global half *dv = dst + (size_t)h * dh;
        const float v = s[lid];
        sm[lid] = v * v;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int st = dh >> 1; st > 0; st >>= 1) {
            if (lid < st) sm[lid] += sm[lid + st];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        const float inv = rsqrt(sm[0] / (float)dh + eps);
        const float xn = v * inv;
        if (lid < rope / 2) {
            const int p = lid + rope / 2;
            const float xn2 = s[p] * inv;
            dv[lid] = (half)(xn * cs[lid] - xn2 * sn[lid]);
            dv[p] = (half)(xn2 * cs[p] + xn * sn[p]);
        }
        if (lid >= rope) dv[lid] = (half)xn;
        barrier(CLK_LOCAL_MEM_FENCE);   // sm is reused by the next head
    }
}

// dst = (half)src
__kernel void vae_cast_f16(__global const float *src, __global half *dst, int n) {
    size_t i = (size_t)get_global_id(0) * 8u;
    if (i + 7u >= (size_t)n) {
        for (; i < (size_t)n; ++i) dst[i] = (half)src[i];
        return;
    }
    const float8 f = *(__global const float8 *)(src + i);
    half8 h;
    h.s0 = (half)f.s0;
    h.s1 = (half)f.s1;
    h.s2 = (half)f.s2;
    h.s3 = (half)f.s3;
    h.s4 = (half)f.s4;
    h.s5 = (half)f.s5;
    h.s6 = (half)f.s6;
    h.s7 = (half)f.s7;
    *(__global half8 *)(dst + i) = h;
}

// Full (non-causal) attention, one (row, head) per workgroup.
//   s[n] = (q . k[n]) * scale ; softmax over n ; out[d] = sum_n p[n] * v[n][d]
// Simple on purpose: correctness first, no K/V tiling (the traffic is M*N*d*2 B
// per head, fine for one block, to be replaced before M4).
__kernel void vae_attn(__global const half *q, __global const half *k,
                       __global const half *v, __global half *o,
                       int rows, int heads, int dh, float scale) {
    const int m = get_group_id(0);
    const int h = get_group_id(1);
    const int lid = get_local_id(0);
    __local float s[2048];
    const __global half *qm = q + ((size_t)m * heads + h) * dh;
    const float qv = (float)qm[lid];
    for (int n = 0; n < rows; ++n) {
        const __global half *kn = k + ((size_t)n * heads + h) * dh;
        const float p = qv * (float)kn[lid];
        const float sc = work_group_reduce_add(p) * scale;
        if (lid == 0) s[n] = sc;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float mx = -1e30f;
    for (int n = 0; n < rows; ++n) mx = s[n] > mx ? s[n] : mx;
    float sum = 0.0f;
    for (int n = 0; n < rows; ++n) {
        const float e = exp(s[n] - mx);
        s[n] = e;
        sum += e;
    }
    const float inv = 1.0f / sum;
    float acc = 0.0f;
    for (int n = 0; n < rows; ++n)
        acc += s[n] * inv * (float)v[((size_t)n * heads + h) * dh + lid];
    o[((size_t)m * heads + h) * dh + lid] = (half)acc;
}

// out[m][j] = up * silu(gate), up = x[m][j], gate = x[m][F+j]  (bias already in x)
__kernel void vae_silu_mul(__global const half *x, __global half *out, int F) {
    const int j = get_global_id(0) * 4;
    const int m = get_global_id(1);
    if (j >= F) return;
    const __global half *up = x + (size_t)m * 2 * F + j;
    const __global half *gate = up + F;
    __global half *o = out + (size_t)m * F + j;
    for (int k = 0; k < 4 && j + k < F; ++k) {
        const float u = (float)up[k];
        const float g = (float)gate[k];
        o[k] = (half)(u * (g / (1.0f + exp(-g))));
    }
}

// h += delta * scale   (all f32; `scale` is per-column; the GEMM already added the bias)
__kernel void vae_res_scale(__global float *h, __global const float *delta,
                            __global const float *scale, int n, int d) {
    size_t i = (size_t)get_global_id(0) * 8u;
    if (i + 7u >= (size_t)n) {
        for (; i < (size_t)n; ++i) {
            const size_t j = i % (size_t)d;
            h[i] += delta[i] * scale[j];
        }
        return;
    }
    const int j = (int)(i % (size_t)d);
    float8 hv = *(__global float8 *)(h + i);
    const float8 dv = *(__global const float8 *)(delta + i);
    const float8 sv = *(__global const float8 *)(scale + j);
    hv.s0 += dv.s0 * sv.s0;
    hv.s1 += dv.s1 * sv.s1;
    hv.s2 += dv.s2 * sv.s2;
    hv.s3 += dv.s3 * sv.s3;
    hv.s4 += dv.s4 * sv.s4;
    hv.s5 += dv.s5 * sv.s5;
    hv.s6 += dv.s6 * sv.s6;
    hv.s7 += dv.s7 * sv.s7;
    *(__global float8 *)(h + i) = hv;
}

// ---- diagnostic: coalesced-store variants of the two norm kernels (VAE_NORM_VEC)
// Same arithmetic and the same summation order as vae_rms_norm / vae_res_rms; the
// only change is the *store pattern*: each lane writes 8 consecutive f16 (16 B,
// half8) instead of one f16 every `nt` elements (2 B at 512 B stride, i.e. a
// partial-line write per 2 bytes).  If this is what makes the reader see stale
// data, this variant is clean.
__kernel void vae_rms_norm_v(__global const float *x, __global const float *w,
                             __global half *out, int d, float eps) {
    const int r = get_group_id(0);
    const int lid = get_local_id(0), nt = get_local_size(0);
    __local float sm[256];
    __global const float *xr = x + (size_t)r * d;
    __global half *orow = out + (size_t)r * d;
    float acc = 0.0f;
    for (int j = lid; j < d; j += nt) acc += xr[j] * xr[j];
    sm[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = nt >> 1; st > 0; st >>= 1) {
        if (lid < st) sm[lid] += sm[lid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float inv = rsqrt(sm[0] / (float)d + eps);
    // the coalesced store loop reads h elements that *other* lanes of this
    // workgroup updated in the loop above -- that needs a workgroup-wide global
    // fence (the scalar original only reads back its own writes)
    barrier(CLK_GLOBAL_MEM_FENCE);
    for (int j0 = lid * 8; j0 + 7 < d; j0 += nt * 8) {
        half8 o;
        o.s0 = (half)(xr[j0 + 0] * inv * w[j0 + 0]);
        o.s1 = (half)(xr[j0 + 1] * inv * w[j0 + 1]);
        o.s2 = (half)(xr[j0 + 2] * inv * w[j0 + 2]);
        o.s3 = (half)(xr[j0 + 3] * inv * w[j0 + 3]);
        o.s4 = (half)(xr[j0 + 4] * inv * w[j0 + 4]);
        o.s5 = (half)(xr[j0 + 5] * inv * w[j0 + 5]);
        o.s6 = (half)(xr[j0 + 6] * inv * w[j0 + 6]);
        o.s7 = (half)(xr[j0 + 7] * inv * w[j0 + 7]);
        *(__global half8 *)(orow + j0) = o;
    }
}

__kernel void vae_res_rms_v(__global float *h, __global const float *delta,
                            __global const float *scale, __global const float *w,
                            __global half *out, int d, float eps) {
    const int r = get_group_id(0);
    const int lid = get_local_id(0), nt = get_local_size(0);
    __local float sm[256];
    __global float *xr = h + (size_t)r * d;
    __global const float *dr = delta + (size_t)r * d;
    __global half *orow = out + (size_t)r * d;
    float acc = 0.0f;
    for (int j = lid; j < d; j += nt) {
        const float v = xr[j] + dr[j] * scale[j];
        xr[j] = v;
        acc += v * v;
    }
    sm[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = nt >> 1; st > 0; st >>= 1) {
        if (lid < st) sm[lid] += sm[lid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float inv = rsqrt(sm[0] / (float)d + eps);
    barrier(CLK_GLOBAL_MEM_FENCE);   // same cross-lane read-after-write as above
    for (int j0 = lid * 8; j0 + 7 < d; j0 += nt * 8) {
        const float8 hv = *(__global float8 *)(xr + j0);
        half8 o;
        o.s0 = (half)(hv.s0 * inv * w[j0 + 0]);
        o.s1 = (half)(hv.s1 * inv * w[j0 + 1]);
        o.s2 = (half)(hv.s2 * inv * w[j0 + 2]);
        o.s3 = (half)(hv.s3 * inv * w[j0 + 3]);
        o.s4 = (half)(hv.s4 * inv * w[j0 + 4]);
        o.s5 = (half)(hv.s5 * inv * w[j0 + 5]);
        o.s6 = (half)(hv.s6 * inv * w[j0 + 6]);
        o.s7 = (half)(hv.s7 * inv * w[j0 + 7]);
        *(__global half8 *)(orow + j0) = o;
        // put h back coalesced as well (it was written 4 B at 1 KB stride above)
    }
}

// ---- diagnostic: serial variants of the two norm kernels (VAE_NORM_SEQ) ------
// One thread per row, no local memory, no barriers, and the f16 store is computed
// from a register instead of re-reading h.  Same arithmetic (modulo summation
// order).  If the §16.9/§16.9.7 jitter disappears with these, the defect is in the
// parallel reduction / the in-kernel global read-after-write.
__kernel void vae_rms_norm_seq(__global const float *x, __global const float *w,
                               __global half *out, int d, float eps) {
    const int r = get_global_id(0);
    __global const float *xr = x + (size_t)r * d;
    __global half *orow = out + (size_t)r * d;
    float acc = 0.0f;
    for (int j = 0; j < d; ++j) acc += xr[j] * xr[j];
    const float inv = rsqrt(acc / (float)d + eps);
    for (int j = 0; j < d; ++j) orow[j] = (half)(xr[j] * inv * w[j]);
}

__kernel void vae_res_rms_seq(__global float *h, __global const float *delta,
                              __global const float *scale, __global const float *w,
                              __global half *out, int d, float eps) {
    const int r = get_global_id(0);
    __global float *xr = h + (size_t)r * d;
    __global half *orow = out + (size_t)r * d;
    float acc = 0.0f, last = 0.0f;
    for (int j = 0; j < d; ++j) {
        const float v = xr[j] + delta[(size_t)r * d + j] * scale[j];
        xr[j] = v;
        acc += v * v;
        last = v;
    }
    (void)last;
    const float inv = rsqrt(acc / (float)d + eps);
    // read h back: deliberately the same shape as vae_res_rms (the RMW), so the
    // only difference to the real kernel is SLM + barriers
    for (int j = 0; j < d; ++j) orow[j] = (half)(xr[j] * inv * w[j]);
}

// ---- padded (D128) attention path ------------------------------------------
// The denoiser's prod kernel is D128/bf16; the VAE's heads are 64 wide, so each
// head is zero-padded to 128 and the whole q/k/v triple lives in one bf16 buffer
//   qkv[row][3 * heads * pd]   q at 0, k at heads*pd, v at 2*heads*pd
// with head h's real dims at h*pd .. h*pd+nd (nd = 64) and zeros above.

inline ushort f2bf(float f) {
    const uint u = as_uint(f);
    return (ushort)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__kernel void vae_qk_rope_pad(__global const float *q, __global const float *k,
                              __global const float *cosT, __global const float *sinT,
                              __global ushort *qkv, int row_stride, int qbase, int kbase,
                              int heads, int nd, int pd, int rope, float eps, float qscale,
                              int row0) {
    const int r = get_group_id(0);
    const int which = get_group_id(1);
    const int lid = get_local_id(0);
    __local float sm[128];
    // r is the row *within a clip* (the RoPE table repeats per clip); row0 places
    // the clip in the multi-clip activation buffer.  One workgroup per (row, q|k)
    // loops over the 32 heads: a per-(row,head) grid was 60 % slower (too little
    // work and one cache line per workgroup, RESEARCH §17.10).
    const __global float *src = (which ? k : q) + (size_t)(row0 + r) * heads * nd;
    __global ushort *dst = qkv + (size_t)(row0 + r) * row_stride + (which ? kbase : qbase);
    const __global float *cs = cosT + (size_t)r * rope;
    const __global float *sn = sinT + (size_t)r * rope;
    for (int h = 0; h < heads; ++h) {
        const __global float *s = src + (size_t)h * nd;
        __global ushort *dv = dst + (size_t)h * pd;
        const float v = s[lid];
        sm[lid] = v * v;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int st = nd >> 1; st > 0; st >>= 1) {
            if (lid < st) sm[lid] += sm[lid + st];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        const float inv = rsqrt(sm[0] / (float)nd + eps);
        // The prod kernel hardcodes 1/sqrt(128) (its D128 head); folding sqrt(2)
        // into Q turns that into the VAE's 1/sqrt(64).
        const float sc = which ? 1.0f : qscale;
        const float xn = v * inv;
        if (lid < rope / 2) {
            const int p = lid + rope / 2;
            const float xn2 = s[p] * inv;
            dv[lid] = f2bf((xn * cs[lid] - xn2 * sn[lid]) * sc);
            dv[p] = f2bf((xn2 * cs[p] + xn * sn[p]) * sc);
        }
        if (lid >= rope) dv[lid] = f2bf(xn * sc);
        // the D128 zero-padding half (dims nd..pd-1) is never written: the qkv buffer
        // is zeroed once at init and these dims are not touched again (§17.8)
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// v (f32, bias already added) -> padded bf16 V slot
__kernel void vae_cast_v_pad(__global const float *v, __global ushort *qkv, int row_stride,
                             int vbase, int heads, int nd, int pd, int row0) {
    const int r = row0 + get_global_id(1);
    const int g = get_global_id(0);
    const int per = pd / 8;
    const int h = g / per, d8 = (g % per) * 8;
    __global ushort *dst = qkv + (size_t)r * row_stride + vbase + (size_t)h * pd + d8;
    if (d8 >= nd) return;   // padded half: zeroed once at init, never written again
    const float8 f = *(__global const float8 *)(v + ((size_t)r * heads + h) * nd + d8);
    ushort8 o;
    o.s0 = f2bf(f.s0); o.s1 = f2bf(f.s1); o.s2 = f2bf(f.s2); o.s3 = f2bf(f.s3);
    o.s4 = f2bf(f.s4); o.s5 = f2bf(f.s5); o.s6 = f2bf(f.s6); o.s7 = f2bf(f.s7);
    *(__global ushort8 *)dst = o;
}

// ---- direct-to-plane pad variants (TODO 11 §4) -----------------------------
// The pack kernels above invert the f32 q/k/v into the prod kernel's swizzled
// planes.  These helpers are the inverse mapping, so the pad kernels can write
// the plane directly and skip the qkv staging buffer + three pack dispatches.
// Checked against vae_pack_*_all for every (row < 1797, dim < 64).
inline size_t vae_q_plane_ushort(uint row, uint d) {
    const uint lb = row >> 6, qi = row & 63u;
    const uint de = d & ~1u;
    const uint kb = de >> 4, j = (de & 15u) >> 2, b = (de >> 1) & 1u;
    const uint qb = qi >> 3, a = qi & 7u;
    const uint phase = (0xE4u >> (2u * (qb & 3u))) & 3u;
    const uint jj = j ^ phase;
    const uint rbits = (kb << 9) | (qb << 6) | (jj << 4) | (a << 1) | b;
    return ((size_t)lb * 4096u + rbits) * 2u + (d & 1u);
}

inline size_t vae_k_plane_ushort(uint row, uint d) {
    const uint tile = row >> 5, key = row & 31u, de = d & ~1u;
    const uint T1 = key >> 4, T3 = (key >> 3) & 1u, T4 = (key >> 2) & 1u, T5 = key & 3u;
    const uint T2 = de >> 4, T6 = (de & 15u) >> 1;
    const uint idx = (T1 << 10) | (T2 << 7) | (T4 << 6) | (T3 << 5) | (T5 << 3) | T6;
    return ((size_t)tile * 2048u + idx) * 2u + (d & 1u);
}

inline size_t vae_v_plane_ushort(uint row, uint d) {
    const uint tile = row >> 5, key = row & 31u;
    const uint kb = key & ~1u, khalf = key & 1u;
    const uint k16 = kb >> 4, koff = (kb & 15u) >> 1;
    const uint d32 = (d >> 5) & 1u, n3 = (d >> 4) & 1u, n4 = (d >> 3) & 1u,
               n5 = (d >> 2) & 1u;
    const uint n6 = ((d & 3u) << 3) | koff;
    const uint idx = (d32 << 9) | (k16 << 8) | (n3 << 7) | (n5 << 6) | (n4 << 5) | n6;
    return ((size_t)tile * 2048u + idx) * 2u + khalf;
}

__kernel void vae_qk_rope_pad_plane(__global const float *q, __global const float *k,
                                    __global const float *cosT, __global const float *sinT,
                                    __global ushort *qp, __global ushort *kp,
                                    int q_head_us, int k_head_us, int heads, int nd, int rope,
                                    float eps, float qscale) {
    const int r = get_group_id(0);
    const int which = get_group_id(1);
    const int lid = get_local_id(0);
    __local float sm[128];
    const __global float *src = (which ? k : q) + (size_t)r * heads * nd;
    const __global float *cs = cosT + (size_t)r * rope;
    const __global float *sn = sinT + (size_t)r * rope;
    const size_t i0 = which ? vae_k_plane_ushort((uint)r, (uint)lid)
                            : vae_q_plane_ushort((uint)r, (uint)lid);
    for (int h = 0; h < heads; ++h) {
        const __global float *s = src + (size_t)h * nd;
        const float v = s[lid];
        sm[lid] = v * v;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int st = nd >> 1; st > 0; st >>= 1) {
            if (lid < st) sm[lid] += sm[lid + st];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        const float inv = rsqrt(sm[0] / (float)nd + eps);
        const float sc = which ? 1.0f : qscale;
        const float xn = v * inv;
        __global ushort *dp = (which ? kp : qp) + (size_t)h * (which ? k_head_us : q_head_us);
        if (lid < rope / 2) {
            const int p = lid + rope / 2;
            const float xn2 = s[p] * inv;
            const size_t i1 = which ? vae_k_plane_ushort((uint)r, (uint)p)
                                    : vae_q_plane_ushort((uint)r, (uint)p);
            dp[i0] = f2bf((xn * cs[lid] - xn2 * sn[lid]) * sc);
            dp[i1] = f2bf((xn2 * cs[p] + xn * sn[p]) * sc);
        }
        if (lid >= rope) dp[i0] = f2bf(xn * sc);
        // the D128 zero-padding half (dims nd..pd-1) stays zero from ProdAttn::init
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

__kernel void vae_cast_v_plane(__global const float *v, __global ushort *vp, int v_head_us,
                               int heads, int nd) {
    const int row = get_global_id(1);
    const int g = get_global_id(0);
    const int chunks = nd / 8;
    if (g >= heads * chunks) return;
    const int h = g / chunks, d8 = (g % chunks) * 8;
    const __global float *src = v + ((size_t)row * heads + h) * nd + d8;
    __global ushort *dst = vp + (size_t)h * v_head_us;
    for (int k = 0; k < 8; ++k)
        dst[vae_v_plane_ushort((uint)row, (uint)(d8 + k))] = f2bf(src[k]);
}

// o planes [head][padded_rows][pd] bf16 -> [row][heads*nd] f16 (real dims only)
__kernel void vae_unpack_o(__global const ushort *o, __global half *out, int pad_rows,
                           int heads, int nd, int pd, float scale) {
    const int r = get_global_id(1);
    const int g = get_global_id(0);
    const int per = nd / 8;
    const int h = g / per, d8 = (g % per) * 8;
    const __global ushort *s = o + ((size_t)h * pad_rows + r) * pd + d8;
    const ushort8 b = *(__global const ushort8 *)s;
    // attn_combine writes O by TRUNCATING f32->bf16 (always toward zero), so the
    // whole plane is systematically ~0.3 % small; `scale` undoes that bias (1.0
    // disables it).  Measured optimum over random q/k/v: 1.00287.
    half8 v;
    v.s0 = (half)(as_float((uint)b.s0 << 16) * scale);
    v.s1 = (half)(as_float((uint)b.s1 << 16) * scale);
    v.s2 = (half)(as_float((uint)b.s2 << 16) * scale);
    v.s3 = (half)(as_float((uint)b.s3 << 16) * scale);
    v.s4 = (half)(as_float((uint)b.s4 << 16) * scale);
    v.s5 = (half)(as_float((uint)b.s5 << 16) * scale);
    v.s6 = (half)(as_float((uint)b.s6 << 16) * scale);
    v.s7 = (half)(as_float((uint)b.s7 << 16) * scale);
    *(__global half8 *)(out + ((size_t)r * heads + h) * nd + d8) = v;
}

// out = (layernorm(x) * w + b) as f16   (x f32 [rows][d]; used by norm_out)
__kernel void vae_layer_norm(__global const float *x, __global const float *w,
                             __global const float *b, __global half *out,
                             int d, float eps) {
    const int r = get_group_id(0);
    const int lid = get_local_id(0), nt = get_local_size(0);
    __local float sm[256];
    __global const float *xr = x + (size_t)r * d;
    __global half *orow = out + (size_t)r * d;
    float sum = 0.0f, sq = 0.0f;
    for (int j = lid; j < d; j += nt) {
        const float v = xr[j];
        sum += v;
        sq += v * v;
    }
    sm[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = nt >> 1; st > 0; st >>= 1) {
        if (lid < st) sm[lid] += sm[lid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float mean = sm[0] / (float)d;
    // Every lane must have read sm[0] before sm is reused for the squares: without
    // this barrier a fast lane overwrites sm[0] while a slow one still reads the
    // sum, and that row's mean comes out wrong (a 5% norm_out error on ~1 row in 8).
    barrier(CLK_LOCAL_MEM_FENCE);
    sm[lid] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = nt >> 1; st > 0; st >>= 1) {
        if (lid < st) sm[lid] += sm[lid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float var = sm[0] / (float)d - mean * mean;
    const float inv = rsqrt(var + eps);
    for (int j = lid; j < d; j += nt) orow[j] = (half)((xr[j] - mean) * inv * w[j] + b[j]);
}

// ---- per-tile temporal assembly --------------------------------------------
// One clip's proj_out [rows][3072] (28 pixel frames) -> the tile's frame buffer,
// with the reference's `_decode` chunk geometry: a 7-latent clip decodes to 28
// frames, of which frames 3..19 are the 17 new frames and frames 23..27 are the
// 5-frame overlap carried into the next clip.  The first `blend` (5) frames of a
// non-first clip are cross-faded against the raw frames of the previous clip
// (`(1 - p/5) * prev + (p/5) * cur`), exactly like `_blend(overlap, chunk, 5)`.
//
// 22 frame slots are written per call: slots 0..16 -> tile frames clip*17 + slot
// (final), slots 17..21 -> ov_next[slot - 17] (raw, for the next clip).
//
// The tile is 256x256 px = 16x16 latents, one latent cell = 4x16x16 px, and
// proj[m][(c*4 + pt)*256 + ph*16 + pw] is the (c, pt, ph, pw) patch of token
// m = (t*16 + hh)*16 + ww.
__kernel void vae_tile_blend(__global const float *proj, __global float *tile,
                             __global const float *ov_prev, __global float *ov_next,
                             int clip, int first, int blend, int proj0) {
    const int gid = get_global_id(0);          // [0, 22*65536)
    const int slot = gid >> 16;                // / (256*256)
    const int pix = gid & 65535;
    const int y = pix >> 8, x = pix & 255;
    // slot 0..16 -> clip frame 3..19 ; slot 17..21 -> clip frame 23..27 (raw)
    const int f = slot < 17 ? slot + 3 : slot + 6;
    const int t = f >> 2, pt = f & 3;
    const int hh = y >> 4, ph = y & 15, ww = x >> 4, pw = x & 15;
    const int m = (t * 16 + hh) * 16 + ww;
    const __global float *base = proj + (size_t)(proj0 + m) * 3072 + pt * 256 + ph * 16 + pw;
    float v0 = base[0], v1 = base[1024], v2 = base[2048];
    if (slot < 17) {
        __global float *dst = tile + ((size_t)(clip * 17 + slot) * 65536 + pix) * 3;
        if (slot < blend && !first) {
            const __global float *p = ov_prev + ((size_t)slot * 65536 + pix) * 3;
            const float w = (float)slot / (float)blend, u = 1.0f - w;
            v0 = u * p[0] + w * v0;
            v1 = u * p[1] + w * v1;
            v2 = u * p[2] + w * v2;
        }
        dst[0] = v0;
        dst[1] = v1;
        dst[2] = v2;
    } else {
        __global float *dst = ov_next + ((size_t)(slot - 17) * 65536 + pix) * 3;
        dst[0] = v0;
        dst[1] = v1;
        dst[2] = v2;
    }
}

// ---- all-head packing for the denoiser attention ----------------------------
// `prod` wants the Q/K/V planes in its tiled layout (see pack.cl).  The VAE has
// 32 heads of 64 dims, so the per-head dispatches of pack.cl would cost 96 launches
// per block; these variants add a head dimension to the grid and do all 32 heads in
// one dispatch (identical index math, `head_words` dwords per head).
__kernel void vae_pack_q_all(__global const ushort *qkv, int row_stride, int qbase,
                             __global uint *dst, int head_words, unsigned ndwords, int nd) {
    unsigned i = get_global_id(0), h = get_global_id(1);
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
    if (d >= (unsigned)nd) return;   // padded half: pre-zeroed, not copied
    unsigned qi = qb * 8u + a;
    const __global ushort *p =
            qkv + (size_t)(lb * 64u + qi) * (size_t)row_stride + qbase + h * 128u + d;
    dst[(size_t)h * head_words + (size_t)lb * 4096u + r] = p[0] | ((uint)p[1] << 16);
}

__kernel void vae_pack_k_all(__global const ushort *qkv, int row_stride, int kbase,
                             __global uint *dst, int head_words, unsigned ndwords, int nd) {
    unsigned i = get_global_id(0), h = get_global_id(1);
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
    if (d >= (unsigned)nd) return;   // padded half: pre-zeroed, not copied
    const __global ushort *p =
            qkv + (size_t)(lt * 32u + key) * (size_t)row_stride + kbase + h * 128u + d;
    dst[(size_t)h * head_words + (size_t)lt * 2048u + idx] = p[0] | ((uint)p[1] << 16);
}

__kernel void vae_pack_v_all(__global const ushort *qkv, int row_stride, int vbase,
                             __global uint *dst, int head_words, unsigned ndwords, int nd) {
    unsigned i = get_global_id(0), h = get_global_id(1);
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
    if (d >= (unsigned)nd) return;   // padded half: pre-zeroed, not copied
    const __global ushort *p =
            qkv + (size_t)(lt * 32u + key) * (size_t)row_stride + vbase + h * 128u + d;
    dst[(size_t)h * head_words + (size_t)lt * 2048u + idx] = p[0] | ((uint)p[row_stride] << 16);
}



// ---- all-head combine --------------------------------------------------------
#define VAE_ATTN_MAX_SEG 8
inline ushort vae_f2bf(float x) {
    const uint u = as_uint(x);
    return (ushort)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void vae_combine_all(__global const float *state, __global const float *ml,
                     __global const float *den, __global ushort *o,
                     unsigned blocks, unsigned nseg, unsigned pad_keys,
                     int state_stride, int ml_stride, int den_stride, int o_stride) {
    // Verbatim copy of pack.cl's `attn_combine` with a head dimension: the VAE has
    // 32 heads, and 32 dispatches of 29 workgroups underfill the GPU (RESEARCH §17.8).
    const unsigned hh = get_group_id(1);
    state += (size_t)hh * (size_t)state_stride;
    ml += (size_t)hh * (size_t)ml_stride;
    den += (size_t)hh * (size_t)den_stride;
    o += (size_t)hh * (size_t)o_stride;
    __local float sm[VAE_ATTN_MAX_SEG * 256];   // [seg][sg*8+lane][m,l]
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
    float a0[VAE_ATTN_MAX_SEG], a1[VAE_ATTN_MAX_SEG];
    {
        float M0 = -1e30f, M1 = -1e30f;
        for (unsigned j = 0; j < nseg; ++j) {
            const __local float *b = sm + j * 256u;
            M0 = fmax(M0, fmax(b[r0 * 2u], b[(r0 + 64u) * 2u]));
            M1 = fmax(M1, fmax(b[r1 * 2u], b[(r1 + 64u) * 2u]));
        }
        float l0 = 0.0f, l1 = 0.0f;
#pragma unroll
        for (unsigned j = 0; j < VAE_ATTN_MAX_SEG; ++j) {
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
            for (unsigned j = 0; j < VAE_ATTN_MAX_SEG; ++j) {
                if (j >= nseg) break;
                const __global float *p = s0 + (size_t)j * blocks * 8192u + ib * 64u;
                acc += (e ? a1[j] : a0[j]) * *(const __global float8 *)p;
            }
            __global ushort *dst = base_o + (size_t)(tok0 + e * 8u) * 128u + b * 8u;
            ushort8 v;
            v.s0 = vae_f2bf(acc.s0 * inv);
            v.s1 = vae_f2bf(acc.s1 * inv);
            v.s2 = vae_f2bf(acc.s2 * inv);
            v.s3 = vae_f2bf(acc.s3 * inv);
            v.s4 = vae_f2bf(acc.s4 * inv);
            v.s5 = vae_f2bf(acc.s5 * inv);
            v.s6 = vae_f2bf(acc.s6 * inv);
            v.s7 = vae_f2bf(acc.s7 * inv);
            *(__global ushort8 *)dst = v;
        }
    }
}

// ---- fused residual + norm ---------------------------------------------------
// The block is  h += o*scale1 ; h = rmsnorm(h)*w  and  h += ff2*scale2 (pending,
// applied at the start of the next block).  Doing the residual add and the norm in
// one kernel removes one launch + one host wait per stage and re-reads `h` once
// instead of twice (RESEARCH §17.12).
__kernel void vae_res_rms(__global float *h, __global const float *delta,
                          __global const float *scale, __global const float *w,
                          __global half *out, int d, float eps) {
    const int r = get_group_id(0);
    const int lid = get_local_id(0), nt = get_local_size(0);
    __local float sm[256];
    __global float *xr = h + (size_t)r * d;
    __global half *orow = out + (size_t)r * d;
    float acc = 0.0f;
    for (int j = lid; j < d; j += nt) {
        const float v = xr[j] + delta[(size_t)r * d + j] * scale[j];
        xr[j] = v;
        acc += v * v;
    }
    sm[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = nt >> 1; st > 0; st >>= 1) {
        if (lid < st) sm[lid] += sm[lid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float inv = rsqrt(sm[0] / (float)d + eps);
    for (int j = lid; j < d; j += nt) orow[j] = (half)(xr[j] * inv * w[j]);
}

// h += delta*scale then LayerNorm(h)*w + b  (norm_out)
__kernel void vae_res_ln(__global float *h, __global const float *delta,
                         __global const float *scale, __global const float *w,
                         __global const float *b, __global half *out, int d, float eps) {
    const int r = get_group_id(0);
    const int lid = get_local_id(0), nt = get_local_size(0);
    __local float sm[256];
    __global float *xr = h + (size_t)r * d;
    __global half *orow = out + (size_t)r * d;
    float sum = 0.0f, sq = 0.0f;
    for (int j = lid; j < d; j += nt) {
        const float v = xr[j] + delta[(size_t)r * d + j] * scale[j];
        xr[j] = v;
        sum += v;
        sq += v * v;
    }
    sm[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = nt >> 1; st > 0; st >>= 1) {
        if (lid < st) sm[lid] += sm[lid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float mean = sm[0] / (float)d;
    barrier(CLK_LOCAL_MEM_FENCE);   // every lane must have read sm[0] before the reuse
    sm[lid] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = nt >> 1; st > 0; st >>= 1) {
        if (lid < st) sm[lid] += sm[lid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float var = sm[0] / (float)d - mean * mean;
    const float inv = rsqrt(var + eps);
    for (int j = lid; j < d; j += nt) orow[j] = (half)((xr[j] - mean) * inv * w[j] + b[j]);
}

// debug: f16 -> f16 copy, used to detect a "GEMM wrote / kernel read" visibility race
// (the copy runs right after the w1 GEMM; if it differs from ff1 the kernel read
// stale data — RESEARCH §16.7)
__kernel void vae_copy16(__global const ushort *src, __global ushort *dst, ulong n) {
    ulong i = (ulong)get_global_id(0) * 8u;
    if (i + 7u >= n) {
        for (; i < n; ++i) dst[i] = src[i];
        return;
    }
    *(__global ushort8 *)(dst + i) = *(__global const ushort8 *)(src + i);
}

// debug: f32 -> f32 copy (a compute-side restore, to compare against an H2D copy)
__kernel void vae_copy32(__global const float *src, __global float *dst, ulong n) {
    ulong i = (ulong)get_global_id(0) * 4u;
    if (i + 3u >= n) {
        for (; i < n; ++i) dst[i] = src[i];
        return;
    }
    *(__global float4 *)(dst + i) = *(__global const float4 *)(src + i);
}
