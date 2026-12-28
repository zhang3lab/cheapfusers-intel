// vae_enc.cl -- MiniMax-H3 video VAE encoder support kernels.
//
// The convolution itself is oneDNN FP32 convolution.  These kernels cover the
// pieces oneDNN does not express directly for this model:
//   * reflected spatial padding (temporal zero padding stays in oneDNN),
//   * per-frame GroupNorm + SiLU,
//   * residual add.
// Layout is always NCDHW with N=1 and f32 activations; the encoder is fixed to
// the released MiniMax-H3 video VAE configuration.

// Reflect-pad the two spatial axes.  Temporal padding is causal and is done by
// the convolution primitive itself (padding_l = kernel_t - 1).
// dst[C][D][H+pt+pb][W+pl+pr] from src[C][D][H][W].
__kernel void vae_reflect_pad3d(__global const float *src, __global float *dst,
                                int C, int D, int H, int W,
                                int pt, int pb, int pl, int pr) {
    const int hout = H + pt + pb;
    const int wout = W + pl + pr;
    const size_t total = (size_t)C * D * hout * wout;
    const size_t stride = (size_t)get_global_size(0);
    for (size_t e = get_global_id(0); e < total; e += stride) {
        size_t q = e;
        const int xo = (int)(q % wout); q /= wout;
        const int yo = (int)(q % hout); q /= hout;
        const int t = (int)(q % D); q /= D;
        const int c = (int)q;
        int y = yo - pt, x = xo - pl;
        // The encoder only uses pad 0/1.  These formulas are the reflect-index
        // rules used by PyTorch's F.pad(mode="reflect") for larger pads too.
        if (y < 0) y = -y;
        else if (y >= H) y = 2 * H - 2 - y;
        if (x < 0) x = -x;
        else if (x >= W) x = 2 * W - 2 - x;
        const size_t si = ((((size_t)c * D + t) * H + y) * W + x);
        dst[e] = src[si];
    }
}

// GroupNorm over the whole (C/groups, H, W) group for one temporal frame,
// followed by SiLU.  One workgroup handles one (frame, group); N=1.
__kernel void vae_group_norm_silu(__global const float *x,
                                  __global const float *gamma,
                                  __global const float *beta,
                                  __global float *out,
                                  int C, int D, int H, int W,
                                  int groups, float eps) {
    const int g = get_group_id(0);
    const int t = get_group_id(1);
    const int lid = get_local_id(0), nt = get_local_size(0);
    const int cg = C / groups;
    const int spatial = H * W;
    const int count = cg * spatial;
    // NCDHW: the frame of a channel group is strided by D*H*W per channel.
    const size_t c0 = (size_t)g * cg;

    float sum = 0.0f, sumsq = 0.0f;
    for (int i = lid; i < count; i += nt) {
        const int s = i % spatial;
        const int ch = (int)(i / spatial);
        const float v = x[(((c0 + ch) * D + t) * H * W) + s];
        sum += v;
        sumsq += v * v;
    }
    __local float red[256];
    __local float red2[256];
    red[lid] = sum;
    red2[lid] = sumsq;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = nt >> 1; st > 0; st >>= 1) {
        if (lid < st) {
            red[lid] += red[lid + st];
            red2[lid] += red2[lid + st];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float inv_n = 1.0f / (float)count;
    const float mean = red[0] * inv_n;
    float var = red2[0] * inv_n - mean * mean;
    if (var < 0.0f) var = 0.0f;
    const float inv = rsqrt(var + eps);
    for (int i = lid; i < count; i += nt) {
        const int ch = (int)(i / spatial);
        const size_t off = (((c0 + ch) * D + t) * H * W) + (i % spatial);
        const float y = (x[off] - mean) * inv * gamma[g * cg + ch] + beta[g * cg + ch];
        // SiLU / swish(1.0)
        out[off] = y / (1.0f + exp(-y));
    }
}

// out = a + b (out may alias a or b).
__kernel void vae_add3d(__global float *out, __global const float *a,
                        __global const float *b, int n) {
    const size_t stride = (size_t)get_global_size(0);
    for (size_t i = get_global_id(0); i < (size_t)n; i += stride)
        out[i] = a[i] + b[i];
}
