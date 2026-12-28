// audio.cl -- MiniMax-H3 audio VAE decoder kernels (M4-C).
//
// The decode path is `dec_in_proj` (k=1 conv 32->2048) -> BigVGAN: conv_pre,
// 7 x (ConvTranspose1d upsampler + 3 AMPBlocks) -> alias-free SnakeBeta ->
// conv_post -> clamp.  Everything is f32 (RESEARCH §5.2: fp16 is 46 dB, and the
// Xe fp16 depthwise conv is broken on long sequences).
//
// All full convolutions go through im2col + oneDNN f32 GEMM:
//   A[t][ci*k + j] = x[ci][t + j*dil - pad]     (zero pad, M = nb*rows_pb)
//   C[t][co]       = A[t] * W[ci*k + j][co] + bias
//   out[co][joff + jstep*t] = C[t][co]
// A ConvTranspose1d is `stride` such convolutions (one per output phase), with
// the taps reversed; the only other kernels are the depthwise alias-free
// resamplers and SnakeBeta.
//
// Layouts: x/out are channel-major [nb][channels][length]; A is [M][K] row-major.

// A[local][ci*k + j] = x[(b*ci + ci_i)*L + t + j*dil - pad],  m = m0 + local = b*rows_pb + t
// (A holds one M-chunk of the im2col matrix, so its row index is the local one)
__kernel void aud_im2col(__global float *A, __global const float *x, int m0, int rows_pb, int L,
                         int ci, int k, int dil, int pad) {
    const int K = ci * k;
    const int q = get_global_id(0) * 4;
    const int lrow = get_global_id(1);
    if (q >= K) return;
    const int m = m0 + lrow;
    const int b = m / rows_pb, t = m - b * rows_pb;
    __global float *dst = A + (size_t)lrow * K + q;
    for (int i = 0; i < 4; ++i) {
        const int qq = q + i;
        if (qq >= K) break;
        const int ci_i = qq / k, j = qq - ci_i * k;
        const int src = t + j * dil - pad;
        dst[i] = (src >= 0 && src < L) ? x[((size_t)b * ci + ci_i) * L + src] : 0.0f;
    }
}

// out[(b*co + n)*out_len + joff + jstep*t] = add ? += C[m][n]*scale : = C[m][n]*scale
__kernel void aud_store(__global float *y, __global const float *C, int m0, int rows_pb, int co,
                        int out_len, int jstep, int joff, int add, float scale, int clamp) {
    const int n = get_global_id(0) * 8;
    const int lrow = get_global_id(1);
    if (n >= co) return;
    const int m = m0 + lrow;
    const int b = m / rows_pb, t = m - b * rows_pb;
    const int j = joff + jstep * t;
    if (j < 0 || j >= out_len) return;
    __global const float *src = C + (size_t)lrow * co + n;
    for (int i = 0; i < 8; ++i) {
        const int nn = n + i;
        if (nn >= co) break;
        float v = src[i] * scale;
        if (clamp) v = fmin(fmax(v, -1.0f), 1.0f);
        __global float *dst = y + ((size_t)b * co + nn) * out_len + j;
        dst[0] = add ? dst[0] + v : v;
    }
}

// x += (exp(beta)+1e-9)^-1 * sin(exp(alpha)*x)^2   (alpha/beta pre-exp()ed on the host)
__kernel void aud_snake(__global float *x, __global const float *alpha, __global const float *beta,
                        int C, int L) {
    const int i = get_global_id(0) * 4;
    const int bc = get_global_id(1);
    if (i >= L) return;
    const int c = bc % C;
    const float a = alpha[c], inv = 1.0f / (beta[c] + 1e-9f);
    __global float *p = x + (size_t)bc * L + i;
    for (int k = 0; k < 4; ++k) {
        if (i + k >= L) break;
        const float s = sin(a * p[k]);
        p[k] = p[k] + inv * s * s;
    }
}

// alias-free upsample: replicate-pad `pad` both sides, depthwise ConvTranspose1d
// (stride=ratio, filter of `ksize` taps), scale by ratio, then cut [pad_left, -pad_right].
__kernel void aud_upsample(__global float *y, __global const float *x, __global const float *filt,
                           int C, int L, int ratio, int ksize, int pad, int pad_left) {
    const int p = get_global_id(0);
    const int bc = get_global_id(1);
    const int Lout = L * ratio;
    if (p >= Lout) return;
    const int P = p + pad_left;          // index into the un-cut transposed output
    float acc = 0.0f;
    for (int kk = P % ratio; kk < ksize; kk += ratio) {
        const int idx = (P - kk) / ratio;   // index into the padded input
        if (idx < 0 || idx >= L + 2 * pad) continue;
        const int src = idx - pad;
        acc += filt[kk] * x[(size_t)bc * L + (src < 0 ? 0 : (src >= L ? L - 1 : src))];
    }
    y[(size_t)bc * Lout + p] = acc * (float)ratio;
}

// alias-free downsample: replicate-pad (pad_left, ksize-1-pad_left), depthwise
// conv with `stride`.
__kernel void aud_lowpass(__global float *y, __global const float *x, __global const float *filt,
                          int L_in, int L_out, int stride, int ksize, int pad_left) {
    const int t = get_global_id(0);
    const int bc = get_global_id(1);
    if (t >= L_out) return;
    float acc = 0.0f;
    const int base = stride * t;
    for (int j = 0; j < ksize; ++j) {
        int src = base + j - pad_left;
        src = src < 0 ? 0 : (src >= L_in ? L_in - 1 : src);
        acc += filt[j] * x[(size_t)bc * L_in + src];
    }
    y[(size_t)bc * L_out + t] = acc;
}

// a = add ? a + b*scale : b*scale   (elementwise, f32)
__kernel void aud_add(__global float *a, __global const float *b, ulong n, float scale) {
    size_t i = (size_t)get_global_id(0) * 4u;
    if (i + 3u >= n) {
        for (; i < n; ++i) a[i] = a[i] + b[i] * scale;
        return;
    }
    const float4 bv = *(__global const float4 *)(b + i);
    float4 av = *(__global float4 *)(a + i);
    av.s0 = av.s0 + bv.s0 * scale;
    av.s1 = av.s1 + bv.s1 * scale;
    av.s2 = av.s2 + bv.s2 * scale;
    av.s3 = av.s3 + bv.s3 * scale;
    *(__global float4 *)(a + i) = av;
}

// a *= scale
__kernel void aud_scale(__global float *a, ulong n, float scale) {
    size_t i = (size_t)get_global_id(0) * 4u;
    if (i + 3u >= n) {
        for (; i < n; ++i) a[i] *= scale;
        return;
    }
    float4 av = *(__global float4 *)(a + i);
    av.s0 = av.s0 * scale;
    av.s1 = av.s1 * scale;
    av.s2 = av.s2 * scale;
    av.s3 = av.s3 * scale;
    *(__global float4 *)(a + i) = av;
}

// a = b
__kernel void aud_copy(__global float *a, __global const float *b, ulong n) {
    size_t i = (size_t)get_global_id(0) * 4u;
    if (i + 3u >= n) {
        for (; i < n; ++i) a[i] = b[i];
        return;
    }
    *(__global float4 *)(a + i) = *(__global const float4 *)(b + i);
}

// ---- encoder-only kernels --------------------------------------------------
// Strided Conv1d im2col.  `aud_im2col` is the stride-1 decoder variant; the
// encoder's downsample convolutions need x[t*stride + j*dil - pad].
__kernel void aud_im2col_s(__global float *A, __global const float *x, int m0, int rows_pb,
                           int L, int ci, int k, int dil, int pad, int stride) {
    const int K = ci * k;
    const int q = get_global_id(0) * 4;
    const int lrow = get_global_id(1);
    if (q >= K) return;
    const int m = m0 + lrow;
    const int b = m / rows_pb, t = m - b * rows_pb;
    __global float *dst = A + (size_t)lrow * K + q;
    for (int i = 0; i < 4; ++i) {
        const int qq = q + i;
        if (qq >= K) break;
        const int ci_i = qq / k, j = qq - ci_i * k;
        const int src = t * stride + j * dil - pad;
        dst[i] = (src >= 0 && src < L) ? x[((size_t)b * ci + ci_i) * L + src] : 0.0f;
    }
}

// Snake1d (the DAC encoder activation): x + 1/(alpha+1e-9) * sin(alpha*x)^2.
// The released encoder stores alpha directly (unlike SnakeBeta's log-space
// alpha/beta parameters).  Out-of-place because the residual also needs x.
__kernel void aud_snake1(__global float *out, __global const float *x,
                         __global const float *alpha, int C, int L) {
    const int i = get_global_id(0) * 4;
    const int bc = get_global_id(1);
    if (i >= L) return;
    const int c = bc % C;
    const float a = alpha[c];
    const float inv = 1.0f / (a + 1e-9f);
    __global const float *p = x + (size_t)bc * L + i;
    __global float *o = out + (size_t)bc * L + i;
    for (int k = 0; k < 4; ++k) {
        if (i + k >= L) break;
        const float s = sin(a * p[k]);
        o[k] = p[k] + inv * s * s;
    }
}
