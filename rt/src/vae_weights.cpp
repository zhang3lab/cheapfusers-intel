// vae_weights.cpp -- build the f16 / f32 weight images for the VAE decoder.
#include "vae_weights.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include "real_io.h"
#include "rt.h"

namespace vae {
namespace {

bool is_f32_2d(const StTensor &t, int N, int K) {
    return t.dtype == "F32" && t.shape.size() == 2 && t.shape[0] == N && t.shape[1] == K;
}
bool is_f32_1d(const StTensor &t, int N) {
    return t.dtype == "F32" && t.shape.size() == 1 && t.shape[0] == N;
}

}  // namespace

uint16_t f32_to_f16_rne(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint16_t sign = uint16_t((x >> 16) & 0x8000u);
    const int32_t e = int32_t((x >> 23) & 0xffu) - 127;
    const uint32_t m = x & 0x7fffffu;
    if (e == -127) return sign;                       // zero / f32 subnormal
    if (e > 15) return uint16_t(sign | 0x7c00u);      // overflow -> inf
    if (e < -14) {                                    // f16 subnormal
        if (e < -25) return sign;
        const uint32_t shift = uint32_t(-e - 14);
        const uint32_t full = 0x800000u | m;
        uint32_t mant = full >> (shift + 13);
        const uint32_t rem = full & ((1u << (shift + 13)) - 1u);
        const uint32_t half = 1u << (shift + 12);
        if (rem > half || (rem == half && (mant & 1u))) ++mant;
        return uint16_t(sign | mant);
    }
    const uint32_t rounded = m + 0x0fffu + ((m >> 13) & 1u);
    uint32_t exp = uint32_t(e + 15) << 10;
    uint32_t mant;
    if (rounded & 0x800000u) {
        exp += 0x400u;
        mant = 0;
    } else {
        mant = rounded >> 13;
    }
    return uint16_t(sign | exp | mant);
}

namespace {

template <class Fn>
void parallel_for(int64_t n, int nthreads, Fn fn) {
    if (nthreads < 1) nthreads = 1;
    if (n <= 0) return;
    std::atomic<int64_t> next{0};
    auto worker = [&]() {
        for (;;) {
            const int64_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= n) break;
            fn(i);
        }
    };
    std::vector<std::thread> th;
    for (int t = 1; t < nthreads; ++t) th.emplace_back(worker);
    worker();
    for (auto &x : th) x.join();
}

// dst[k*N + n] = f16(src[n*K + k]); 32x32 tiles so both sides stay contiguous
// in 64-128 B runs.
void transpose_cast(const float *src, uint16_t *dst, int N, int K, int nthreads) {
    constexpr int T = 32;
    const int tn = (N + T - 1) / T, tk = (K + T - 1) / T;
    parallel_for(int64_t(tn) * tk, nthreads, [&](int64_t idx) {
        const int n0 = int(idx % tn) * T, k0 = int(idx / tn) * T;
        for (int k = k0; k < k0 + T && k < K; ++k) {
            uint16_t *row = dst + size_t(k) * N + n0;
            const float *col = src + size_t(n0) * K + k;
            for (int n = 0; n < T && n0 + n < N; ++n) row[n] = f32_to_f16_rne(col[size_t(n) * K]);
        }
    });
}

}  // namespace

void VaeWeights::alloc(int nblocks) {
    blocks = nblocks;
    w.reset(kF16Bytes / 2);   // uninitialised; every byte is written below
    s.assign(kF32Bytes / 4, 0.0f);
    b_ff1_f16.assign(size_t(nblocks) * kFF, 0);
}

namespace {

constexpr char kImageMagic[8] = {'V', 'A', 'E', 'I', 'M', 'G', '0', '1'};
constexpr uint32_t kImageVersion = 1;
constexpr size_t kIoChunk = 64ull << 20;

struct ImageHeader {
    char magic[8];
    uint32_t version;
    uint32_t blocks;
    uint64_t w_bytes;
    uint64_t s_bytes;
    uint64_t bff1_bytes;
    uint64_t payload_hash;
    uint64_t reserved[2];
};
static_assert(sizeof(ImageHeader) == 64, "VAE image header must stay 64 bytes");

// A fast non-cryptographic fingerprint over the whole image payload.  It is
// stored at save time and checked on load when RT_VAE_CHECKSUM=1.
uint64_t payload_hash(const VaeWeights &vw) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](const void *p, size_t n) {
        const uint8_t *q = static_cast<const uint8_t *>(p);
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            uint64_t x;
            std::memcpy(&x, q + i, 8);
            h ^= x;
            h *= 1099511628211ull;
            h ^= h >> 32;
        }
        for (; i < n; ++i) {
            h ^= q[i];
            h *= 1099511628211ull;
        }
    };
    mix(vw.w.data(), vw.w.size() * sizeof(uint16_t));
    mix(vw.s.data(), vw.s.size() * sizeof(float));
    mix(vw.b_ff1_f16.data(), vw.b_ff1_f16.size() * sizeof(uint16_t));
    return h;
}

bool pwrite_all(int fd, const void *buf, size_t n, off_t off, std::string &err) {
    const uint8_t *p = static_cast<const uint8_t *>(buf);
    while (n) {
        const size_t take = std::min(n, kIoChunk);
        const ssize_t r = ::pwrite(fd, p, take, off);
        if (r < 0) {
            if (errno == EINTR) continue;
            err = std::string("pwrite: ") + std::strerror(errno);
            return false;
        }
        if (r == 0) {
            err = "pwrite made no progress";
            return false;
        }
        p += r;
        n -= size_t(r);
        off += r;
    }
    return true;
}

bool pread_all(int fd, void *buf, size_t n, off_t off, std::string &err) {
    uint8_t *p = static_cast<uint8_t *>(buf);
    while (n) {
        const size_t take = std::min(n, kIoChunk);
        const ssize_t r = ::pread(fd, p, take, off);
        if (r < 0) {
            if (errno == EINTR) continue;
            err = std::string("pread: ") + std::strerror(errno);
            return false;
        }
        if (r == 0) {
            err = "unexpected end of VAE image";
            return false;
        }
        p += r;
        n -= size_t(r);
        off += r;
    }
    return true;
}

}  // namespace

bool load_image(const std::string &path, VaeWeights &vw, std::string &err) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = std::string("open: ") + std::strerror(errno);
        return false;
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        err = std::string("fstat: ") + std::strerror(errno);
        ::close(fd);
        return false;
    }
    ImageHeader h {};
    if (!pread_all(fd, &h, sizeof h, 0, err) ||
        std::memcmp(h.magic, kImageMagic, sizeof h.magic) != 0 || h.version != kImageVersion ||
        h.blocks != uint32_t(kBlocks) || h.w_bytes != kF16Bytes || h.s_bytes != kF32Bytes ||
        h.bff1_bytes != uint64_t(kBlocks) * kFF * sizeof(uint16_t)) {
        if (err.empty()) err = "bad VAE image header";
        ::close(fd);
        return false;
    }
    const uint64_t total = uint64_t(sizeof h) + h.w_bytes + h.s_bytes + h.bff1_bytes;
    if (st.st_size < 0 || uint64_t(st.st_size) != total) {
        err = "VAE image size does not match header";
        ::close(fd);
        return false;
    }

    posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
    vw.alloc(kBlocks);
    const off_t o_w = off_t(sizeof h);
    const off_t o_s = o_w + off_t(h.w_bytes);
    const off_t o_b = o_s + off_t(h.s_bytes);
    const bool ok = pread_all(fd, vw.w.data(), size_t(h.w_bytes), o_w, err) &&
                    pread_all(fd, vw.s.data(), size_t(h.s_bytes), o_s, err) &&
                    pread_all(fd, vw.b_ff1_f16.data(), size_t(h.bff1_bytes), o_b, err);
    ::close(fd);
    if (!ok) return false;

    if (getenv("RT_VAE_CHECKSUM")) {
        const uint64_t got = payload_hash(vw);
        if (got != h.payload_hash) {
            err = "VAE image payload hash mismatch";
            return false;
        }
    }
    vw.folded_pqc = true;
    return true;
}

bool save_image(const std::string &path, const VaeWeights &vw, std::string &err) {
    if (vw.blocks != kBlocks || vw.w.size() * sizeof(uint16_t) != kF16Bytes ||
        vw.s.size() * sizeof(float) != kF32Bytes ||
        vw.b_ff1_f16.size() * sizeof(uint16_t) != size_t(kBlocks) * kFF * sizeof(uint16_t)) {
        err = "not a full 36-block VAE image";
        return false;
    }
    ImageHeader h {};
    std::memcpy(h.magic, kImageMagic, sizeof h.magic);
    h.version = kImageVersion;
    h.blocks = kBlocks;
    h.w_bytes = vw.w.size() * sizeof(uint16_t);
    h.s_bytes = vw.s.size() * sizeof(float);
    h.bff1_bytes = vw.b_ff1_f16.size() * sizeof(uint16_t);
    h.payload_hash = payload_hash(vw);

    const std::string tmp = path + ".tmp." + std::to_string(::getpid());
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        err = std::string("open: ") + std::strerror(errno);
        return false;
    }
    bool ok = pwrite_all(fd, &h, sizeof h, 0, err);
    if (ok) ok = pwrite_all(fd, vw.w.data(), size_t(h.w_bytes), off_t(sizeof h), err);
    if (ok) ok = pwrite_all(fd, vw.s.data(), size_t(h.s_bytes), off_t(sizeof h) + off_t(h.w_bytes), err);
    if (ok)
        ok = pwrite_all(fd, vw.b_ff1_f16.data(), size_t(h.bff1_bytes),
                        off_t(sizeof h) + off_t(h.w_bytes) + off_t(h.s_bytes), err);
    if (::close(fd) != 0 && ok) {
        err = std::string("close: ") + std::strerror(errno);
        ok = false;
    }
    if (!ok) {
        ::unlink(tmp.c_str());
        return false;
    }
    if (::rename(tmp.c_str(), path.c_str()) != 0) {
        err = std::string("rename: ") + std::strerror(errno);
        ::unlink(tmp.c_str());
        return false;
    }
    return true;
}

bool build(const std::string &vae_dir, VaeWeights &vw, int max_blocks, int nthreads,
           std::string &err, const std::string &image_path) {
    if (max_blocks <= 0 || max_blocks > kBlocks) max_blocks = kBlocks;

    if (max_blocks == kBlocks && !image_path.empty()) {
        struct stat st {};
        if (::stat(image_path.c_str(), &st) == 0) {
            const double t0 = now_ms();
            std::string ierr;
            if (load_image(image_path, vw, ierr)) {
                logf("VAE weights: loaded image %s in %.2f s (f16 %.3f GiB, f32 %.2f MiB)",
                     image_path.c_str(), (now_ms() - t0) / 1000.0,
                     double(kF16Bytes) / double(1ull << 30), double(kF32Bytes) / double(1 << 20));
                return true;
            }
            logf("VAE weights: image %s unusable (%s); rebuilding from checkpoint", image_path.c_str(),
                 ierr.c_str());
            err.clear();
        }
    }

    vw.alloc(max_blocks);

    StIndex idx;
    if (!idx.load(vae_dir + "/diffusion_pytorch_model.safetensors.index.json", err)) return false;
    std::vector<std::unique_ptr<SafeTensors>> shards;
    std::vector<std::string> shard_names;
    for (auto &kv : idx.map) {
        if (std::find(shard_names.begin(), shard_names.end(), kv.second) == shard_names.end())
            shard_names.push_back(kv.second);
    }
    for (auto &name : shard_names) {
        auto st = std::make_unique<SafeTensors>();
        if (!st->open(vae_dir + "/" + name, err)) return false;
        shards.push_back(std::move(st));
    }
    auto get = [&](const char *name) -> const StTensor * {
        for (auto &s : shards) {
            if (const StTensor *t = s->find(name)) return t;
        }
        return nullptr;
    };
    std::vector<uint8_t> scratch;
    // StTensor::data points into its own shard's mmap; find the owner and pread
    // through it (the mmap walk costs a minor fault per 64 KB, pread gets 2.2 GB/s).
    auto read_into_owner = [&](const StTensor &t, void *dst) -> bool {
        for (auto &s : shards) {
            const uint8_t *base = static_cast<const uint8_t *>(s->map);
            if (t.data >= base && t.data < base + s->map_bytes) return s->read_into(t, dst);
        }
        return false;
    };
    auto read_f32 = [&](const char *name, float *dst, size_t n) -> bool {
        const StTensor *t = get(name);
        if (!t) {
            err = std::string("missing tensor ") + name;
            return false;
        }
        if (t->dtype != "F32" || t->nbytes != n * 4) {
            err = std::string("bad dtype/size for ") + name;
            return false;
        }
        if (!read_into_owner(*t, dst)) {
            err = std::string("read failed ") + name;
            return false;
        }
        return true;
    };
    auto load_weight = [&](const char *name, int N, int K, size_t off) -> bool {
        const StTensor *t = get(name);
        if (!t) {
            err = std::string("missing tensor ") + name;
            return false;
        }
        if (!is_f32_2d(*t, N, K)) {
            err = std::string("shape/dtype mismatch for ") + name;
            return false;
        }
        scratch.resize(t->nbytes);
        if (!read_into_owner(*t, scratch.data())) {
            err = std::string("read failed ") + name;
            return false;
        }
        transpose_cast(reinterpret_cast<const float *>(scratch.data()),
                       vw.w16(off), N, K, nthreads);
        return true;
    };
    auto load_vec = [&](const char *name, size_t off, int n) -> bool {
        return read_f32(name, vw.f32(off), size_t(n));
    };

    for (int i = 0; i < max_blocks; ++i) {
        const std::string p = "decoder.transformer_blocks." + std::to_string(i) + ".";
        if (!load_weight((p + "attn.to_q.weight").c_str(), kD, kD, off_q(i))) return false;
        if (!load_weight((p + "attn.to_k.weight").c_str(), kD, kD, off_k(i))) return false;
        if (!load_weight((p + "attn.to_v.weight").c_str(), kD, kD, off_v(i))) return false;
        if (!load_weight((p + "attn.to_out.0.weight").c_str(), kD, kD, off_o(i))) return false;
        if (!load_weight((p + "ff.net.0.proj.weight").c_str(), kFF, kD, off_w1(i))) return false;
        if (!load_weight((p + "ff.net.2.weight").c_str(), kD, kFFDown, off_w2(i))) return false;
        if (!load_vec((p + "attn.to_q.bias").c_str(), soff_bq(i), kD)) return false;
        if (!load_vec((p + "attn.to_k.bias").c_str(), soff_bk(i), kD)) return false;
        if (!load_vec((p + "attn.to_v.bias").c_str(), soff_bv(i), kD)) return false;
        if (!load_vec((p + "attn.to_out.0.bias").c_str(), soff_bo(i), kD)) return false;
        if (!load_vec((p + "ff.net.0.proj.bias").c_str(), soff_bff1(i), kFF)) return false;
        // f16 copy for the w1 GEMM's bias post-op (dst is f16 there)
        for (int j = 0; j < kFF; ++j)
            vw.b_ff1_f16[size_t(i) * kFF + j] = f32_to_f16_rne(vw.f32(soff_bff1(i))[j]);
        if (!load_vec((p + "ff.net.2.bias").c_str(), soff_bff2(i), kD)) return false;
        if (!load_vec((p + "norm1.weight").c_str(), soff_norm1(i), kD)) return false;
        if (!load_vec((p + "norm2.weight").c_str(), soff_norm2(i), kD)) return false;
        if (!load_vec((p + "scale1").c_str(), soff_scale1(i), kD)) return false;
        if (!load_vec((p + "scale2").c_str(), soff_scale2(i), kD)) return false;
    }
    // proj_out [3072, 2048] -> [2048, 3072]
    if (!load_weight("decoder.proj_out.weight", kOutPatch, kD, off_proj_out())) return false;
    if (!load_vec("decoder.proj_out.bias", soff_bproj_out(), kOutPatch)) return false;
    if (!load_vec("decoder.norm_out.weight", soff_norm_out_w(), kD)) return false;
    if (!load_vec("decoder.norm_out.bias", soff_norm_out_b(), kD)) return false;
    if (!load_vec("decoder.register_tokens", soff_register(), 4 * kD)) return false;

    // post_quant_conv (24->24) folded into proj_in (24->2048):
    //   h = W_pi (W_pqc z + b_pqc) + b_pi  =>  W_eff = W_pi W_pqc ; b_eff = b_pi + W_pi b_pqc
    {
        const StTensor *pi = get("decoder.proj_in.weight");
        const StTensor *pib = get("decoder.proj_in.bias");
        const StTensor *pq = get("post_quant_conv.weight");
        const StTensor *pqb = get("post_quant_conv.bias");
        if (!pi || !pib || !pq || !pqb) {
            err = "missing proj_in / post_quant_conv tensor";
            return false;
        }
        if (!is_f32_2d(*pi, kD, kLatent) || !is_f32_1d(*pib, kD) || !is_f32_1d(*pqb, kLatent) ||
            pq->dtype != "F32" || pq->nbytes != size_t(kLatent) * kLatent * 4) {
            err = "proj_in / post_quant_conv shape";
            return false;
        }
        std::vector<float> w_pi(size_t(kD) * kLatent), b_pi(kD), w_pq(size_t(kLatent) * kLatent),
                b_pq(kLatent);
        if (!read_into_owner(*pi, w_pi.data()) || !read_into_owner(*pib, b_pi.data()) ||
            !read_into_owner(*pq, w_pq.data()) || !read_into_owner(*pqb, b_pq.data())) {
            err = "read proj_in / post_quant_conv";
            return false;
        }
        float *we = vw.f32(soff_proj_in_eff());   // [24][2048]
        float *be = vw.f32(soff_bproj_in());
        for (int k = 0; k < kLatent; ++k) {
            for (int n = 0; n < kD; ++n) {
                float acc = 0.0f;
                for (int j = 0; j < kLatent; ++j) acc += w_pi[size_t(n) * kLatent + j] * w_pq[size_t(j) * kLatent + k];
                we[size_t(k) * kD + n] = acc;
            }
        }
        for (int n = 0; n < kD; ++n) {
            float acc = b_pi[n];
            for (int j = 0; j < kLatent; ++j) acc += w_pi[size_t(n) * kLatent + j] * b_pq[j];
            be[n] = acc;
        }
    }
    vw.folded_pqc = true;
    if (max_blocks == kBlocks && !image_path.empty()) {
        const double t0 = now_ms();
        std::string ierr;
        if (save_image(image_path, vw, ierr))
            logf("VAE weights: wrote image %s in %.2f s", image_path.c_str(),
                 (now_ms() - t0) / 1000.0);
        else
            logf("VAE weights: could not write image %s (%s); continuing", image_path.c_str(),
                 ierr.c_str());
    }
    return true;
}

}  // namespace vae
