// real_pkg.cpp -- TODO_14 optional precomputed cinfba weight / AdaLN packages.
#include "real.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

namespace {

constexpr uint32_t kPkgVersion = 1;
constexpr uint32_t kPkgHeader = 4096;

#pragma pack(push, 1)
struct WeightPkgHeader {
    char magic[8];
    uint32_t version;
    uint32_t header_bytes;
    uint32_t d;
    uint32_t layers;
    uint32_t resident;
    int32_t hrep[5];
    double weight_scale;
    uint64_t w_qkv, w_out, w_ff, w_down, w_adaln, w_layer, w_total;
    uint64_t data_bytes;
    uint64_t model_sig;
    uint64_t reserved[8];
};

struct AdalnPkgHeader {
    char magic[8];
    uint32_t version;
    uint32_t header_bytes;
    uint32_t d;
    uint32_t layers;
    uint32_t slots;
    uint32_t nesc;
    uint32_t ts_count;
    uint64_t rec_words, side_words, hrow_bytes;
    uint64_t rec_off, side_off, hrow_off, ts_off;
    uint64_t model_sig;
    uint64_t reserved[8];
};
#pragma pack(pop)

void write_pkg_header(FILE *f, const void *h, size_t hsize, const char *what) {
    std::vector<uint8_t> hdr(kPkgHeader, 0);
    std::memcpy(hdr.data(), h, std::min<size_t>(hsize, kPkgHeader));
    if (std::fwrite(hdr.data(), 1, hdr.size(), f) != hdr.size())
        die("%s: header write failed", what);
}

void read_header_file(const std::string &path, std::vector<uint8_t> &hdr) {
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f) die("package: cannot open %s", path.c_str());
    hdr.assign(kPkgHeader, 0);
    if (std::fread(hdr.data(), 1, hdr.size(), f) != hdr.size()) {
        std::fclose(f);
        die("package: short header in %s", path.c_str());
    }
    std::fclose(f);
}

void check_magic(const char *magic, const char *expected, const char *what) {
    if (std::memcmp(magic, expected, 8)) die("package: bad magic for %s", what);
}

} // namespace

uint64_t RealWeights::model_signature() const {
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&](const void *p, size_t n) {
        const uint8_t *b = static_cast<const uint8_t *>(p);
        for (size_t i = 0; i < n; ++i) {
            h ^= b[i];
            h *= 1099511628211ULL;
        }
    };
    auto mix64 = [&](uint64_t v) { mix(&v, sizeof v); };
    auto mix32 = [&](uint32_t v) { mix(&v, sizeof v); };
    mix32(uint32_t(dims.d));
    mix32(uint32_t(dims.F));
    mix32(uint32_t(dims.H));
    mix32(uint32_t(dims.dh));
    mix32(uint32_t(dims.di));
    mix32(uint32_t(dims.layers));
    mix32(uint32_t(dims.refiner));
    mix32(uint32_t(dims.text_dim));
    mix32(uint32_t(dims.freq_dim));
    mix32(uint32_t(dims.temb_hidden));
    mix32(uint32_t(dims.temb_dim));
    mix32(uint32_t(dims.patch));
    mix32(uint32_t(dims.audio_ch));
    mix32(uint32_t(dims.adaln_n));
    mix32(uint32_t(dims.rope_freq));
    mix32(uint32_t(dims.rope_dim));
    for (const auto &s : shards) {
        std::string base = s->path;
        const size_t slash = base.find_last_of('/');
        if (slash != std::string::npos) base = base.substr(slash + 1);
        mix(base.data(), base.size());
        mix64(s->map_bytes);
        for (size_t i = 0; i < s->tensors.size(); ++i) {
            const std::string &nm = s->names[i];
            mix(nm.data(), nm.size());
            const StTensor &t = s->tensors[i];
            mix(t.dtype.data(), t.dtype.size());
            for (int64_t v : t.shape) mix64(uint64_t(v));
            mix64(t.nbytes);
        }
    }
    return h;
}

void real_weight_pkg_dump(const Reservoir &r, const RealWeights &w, const Shapes &s,
        const std::string &path, double weight_scale) {
    const uint64_t data_bytes = uint64_t(r.resident) * uint64_t(r.layer_bytes);
    if (data_bytes != r.host.bytes) die("weight package: reservoir size mismatch");
    WeightPkgHeader H{};
    std::memcpy(H.magic, "CINFBAW1", 8);
    H.version = kPkgVersion;
    H.header_bytes = kPkgHeader;
    H.d = uint32_t(w.dims.d);
    H.layers = uint32_t(w.dims.layers);
    H.resident = uint32_t(r.resident);
    for (int i = 0; i < 5; ++i) H.hrep[i] = int32_t(w.hrep[i]);
    H.weight_scale = weight_scale;
    H.w_qkv = s.w_qkv;
    H.w_out = s.w_out;
    H.w_ff = s.w_ff;
    H.w_down = s.w_down;
    H.w_adaln = s.w_adaln;
    H.w_layer = s.w_layer;
    H.w_total = s.w_total;
    H.data_bytes = data_bytes;
    H.model_sig = w.model_signature();

    const double t0 = now_sec();
    FILE *f = std::fopen(path.c_str(), "wb");
    if (!f) die("weight package: cannot open %s", path.c_str());
    write_pkg_header(f, &H, sizeof H, "weight package");
    if (std::fwrite(r.host.p, 1, data_bytes, f) != data_bytes) {
        std::fclose(f);
        die("weight package: data write failed (%llu bytes)", (unsigned long long)data_bytes);
    }
    if (std::fclose(f)) die("weight package: close failed");
    logf("real: wrote cinfba weight package %s (%.2f GiB, resident %d, sig %016llx) in %.1f s",
            path.c_str(), data_bytes / 1073741824.0, r.resident,
            (unsigned long long)H.model_sig, now_sec() - t0);
}

void real_weight_pkg_load(Reservoir &r, RealWeights &w, const Shapes &s, const std::string &path,
        int expected_resident, double weight_scale) {
    std::vector<uint8_t> hdr;
    read_header_file(path, hdr);
    WeightPkgHeader H{};
    std::memcpy(&H, hdr.data(), sizeof H);
    check_magic(H.magic, "CINFBAW1", "weight package");
    if (H.version != kPkgVersion || H.header_bytes != kPkgHeader)
        die("weight package: unsupported header/version in %s", path.c_str());
    if (H.d != uint32_t(w.dims.d) || H.layers != uint32_t(w.dims.layers) ||
        H.w_layer != s.w_layer || H.w_total != s.w_total || H.w_qkv != s.w_qkv ||
        H.w_out != s.w_out || H.w_ff != s.w_ff || H.w_down != s.w_down ||
        H.w_adaln != s.w_adaln || H.resident != uint32_t(expected_resident))
        die("weight package: geometry mismatch for %s (d %u/%d layers %u/%d resident %u/%d)",
                path.c_str(), H.d, w.dims.d, H.layers, w.dims.layers, H.resident, expected_resident);
    if (std::fabs(H.weight_scale - weight_scale) > 1e-12)
        die("weight package: weight_scale %g != %g", H.weight_scale, weight_scale);
    if (H.data_bytes != uint64_t(H.resident) * H.w_layer)
        die("weight package: data size mismatch in %s", path.c_str());
    if (H.model_sig != w.model_signature())
        die("weight package: model signature mismatch for %s (package %016llx, checkpoint %016llx)",
                path.c_str(), (unsigned long long)H.model_sig,
                (unsigned long long)w.model_signature());

    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) die("weight package: cannot open %s", path.c_str());
    struct stat st{};
    if (::fstat(fd, &st) || uint64_t(st.st_size) != uint64_t(kPkgHeader) + H.data_bytes) {
        ::close(fd);
        die("weight package: file size mismatch for %s", path.c_str());
    }
    void *q = ::mmap(nullptr, H.data_bytes, PROT_READ, MAP_SHARED, fd, kPkgHeader);
    ::close(fd);
    if (q == MAP_FAILED) die("weight package: mmap failed for %s", path.c_str());
    r.host.adopt_map(q, H.data_bytes);
    r.layer_bytes = H.w_layer;
    r.resident = int(H.resident);
    r.pinned = false;
    r.pkg_path = path;
    for (int i = 0; i < 5; ++i) w.hrep[i] = H.hrep[i];
    logf("real: loaded cinfba weight package %s (%.2f GiB, resident %d, sig %016llx)",
            path.c_str(), H.data_bytes / 1073741824.0, r.resident,
            (unsigned long long)H.model_sig);
}

// The package is a read-only mmap: after a cold scan (or a previous run's
// cache pressure) step0's per-layer host memcpy faults every miss window from
// the file, while step1+ read page cache.  Prefault the file pages and this
// process's PTEs before step0, in the prelude, so the first step sees the same
// host state as the steady-state ones.  `pread` (not mmap walks) gets the disk's
// ~2.4 GB/s with a few streams; MADV_POPULATE_READ then populates the PTEs (fast
// once the pages are resident).  Pages already in page cache are not re-read.
void real_weight_pkg_warm(const Reservoir &r, int nthreads) {
    if (!r.host.p || !r.host.bytes || r.pkg_path.empty()) return;
    const double t0 = now_sec();
    const uint8_t *base = r.host.as<uint8_t>();
    const size_t bytes = r.host.bytes;
    const size_t pg = size_t(::sysconf(_SC_PAGESIZE));
    const size_t npages = (bytes + pg - 1) / pg;
    std::vector<unsigned char> vec(npages, 0);
    if (::mincore(const_cast<uint8_t *>(base), bytes, vec.data())) {
        logf("real: weight package warm: mincore failed (%s), skipping", std::strerror(errno));
        return;
    }
    size_t resident_before = 0;
    for (size_t i = 0; i < npages; ++i)
        if (vec[i] & 1) resident_before += std::min(pg, bytes - i * pg);

    const size_t CH = 16ull << 20;
    std::vector<std::pair<size_t, size_t>> missing;
    size_t missing_bytes = 0;
    for (size_t off = 0; off < bytes; off += CH) {
        const size_t n = std::min(CH, bytes - off);
        const size_t p0 = off / pg, p1 = (off + n + pg - 1) / pg;
        bool any = false;
        for (size_t i = p0; i < p1 && i < npages; ++i)
            if (!(vec[i] & 1)) { any = true; break; }
        if (any) {
            missing.emplace_back(off, n);
            missing_bytes += n;
        }
    }
    if (const char *e = getenv("RT_PKG_WARM_THREADS")) nthreads = atoi(e);
    if (!missing.empty()) {
        const int fd = ::open(r.pkg_path.c_str(), O_RDONLY);
        if (fd < 0) {
            logf("real: weight package warm: cannot open %s (%s)", r.pkg_path.c_str(),
                    std::strerror(errno));
            return;
        }
        const int nt = std::max(1, std::min(nthreads, int(missing.size())));
        std::atomic<size_t> next{0};
        auto worker = [&]() {
            std::vector<uint8_t> buf(4u << 20);
            for (;;) {
                const size_t i = next.fetch_add(1);
                if (i >= missing.size()) break;
                const size_t off = missing[i].first, n = missing[i].second;
                // Let the kernel start the readahead for this chunk before the
                // synchronous preads settle it.
                ::posix_fadvise(fd, off_t(kPkgHeader + off), off_t(n), POSIX_FADV_WILLNEED);
                for (size_t p = 0; p < n;) {
                    const size_t k = std::min(n - p, buf.size());
                    const ssize_t got = ::pread(fd, buf.data(), k, off_t(kPkgHeader + off + p));
                    if (got <= 0) {
                        logf("real: weight package warm: pread failed at %zu: %s", off + p,
                                got < 0 ? std::strerror(errno) : "short read");
                        break;
                    }
                    p += size_t(got);
                }
            }
        };
        std::vector<std::thread> th;
        for (int i = 0; i < nt; ++i) th.emplace_back(worker);
        for (auto &t : th) t.join();
        ::close(fd);
    }

    // Map the already-resident pages into this process.  A cold MADV_POPULATE_READ
    // would serialise the file faults; after the pread pass it is ~33 GB/s.
    const double t_pop0 = now_sec();
    const size_t POP = 256ull << 20;
    for (size_t off = 0; off < bytes; off += POP) {
        const size_t n = std::min(POP, bytes - off);
        if (::madvise(const_cast<uint8_t *>(base) + off, n, MADV_POPULATE_READ) == 0) continue;
        for (size_t p = off; p < off + n; p += pg) {
            volatile uint8_t x = base[p];
            (void)x;
        }
    }
    const double t_pop = now_sec() - t_pop0;
    size_t resident_after = 0;
    if (!::mincore(const_cast<uint8_t *>(base), bytes, vec.data())) {
        for (size_t i = 0; i < npages; ++i)
            if (vec[i] & 1) resident_after += std::min(pg, bytes - i * pg);
    }
    logf("real: weight package warm: read %.2f GiB (%zu of %zu 16 MiB chunks missing), "
         "page cache %.2f -> %.2f GiB, PTE pass %.2f s, total %.1f s",
            missing_bytes / 1073741824.0, missing.size(), (bytes + CH - 1) / CH,
            resident_before / 1073741824.0, resident_after / 1073741824.0, t_pop, now_sec() - t0);
}

void real_adaln_pkg_dump(const RealAdaLN &pre, const RealWeights &w, const std::string &path) {
    if (!pre.cinfba) die("AdaLN package: cache is not cinfba (use the default GPU decode path)");
    const int R = pre.d / 8;
    const uint64_t rec_words = uint64_t(pre.layers) * pre.slots * 18 * size_t(R) * 3;
    const uint64_t hrow_bytes = uint64_t(pre.layers) * pre.slots * 18;
    if (pre.rec.size() != rec_words || pre.hrow.size() != hrow_bytes ||
        pre.ts.size() != size_t(pre.slots) || pre.side.size() % 4)
        die("AdaLN package: cache geometry mismatch");
    AdalnPkgHeader H{};
    std::memcpy(H.magic, "CINFBAA1", 8);
    H.version = kPkgVersion;
    H.header_bytes = kPkgHeader;
    H.d = uint32_t(pre.d);
    H.layers = uint32_t(pre.layers);
    H.slots = uint32_t(pre.slots);
    H.nesc = uint32_t(pre.side.size() / 4);
    H.ts_count = uint32_t(pre.ts.size());
    H.rec_words = rec_words;
    H.side_words = pre.side.size();
    H.hrow_bytes = hrow_bytes;
    H.rec_off = 0;
    H.side_off = rec_words * 4;
    H.hrow_off = H.side_off + H.side_words * 4;
    H.ts_off = H.hrow_off + hrow_bytes;
    H.model_sig = w.model_signature();

    const double t0 = now_sec();
    FILE *f = std::fopen(path.c_str(), "wb");
    if (!f) die("AdaLN package: cannot open %s", path.c_str());
    write_pkg_header(f, &H, sizeof H, "AdaLN package");
    const bool ok = std::fwrite(pre.rec.data(), 4, pre.rec.size(), f) == pre.rec.size() &&
                    std::fwrite(pre.side.data(), 4, pre.side.size(), f) == pre.side.size() &&
                    std::fwrite(pre.hrow.data(), 1, pre.hrow.size(), f) == pre.hrow.size() &&
                    std::fwrite(pre.ts.data(), 4, pre.ts.size(), f) == pre.ts.size();
    if (!ok || std::fclose(f))
        die("AdaLN package: write failed for %s", path.c_str());
    logf("real: wrote cinfba AdaLN package %s (%d slots x %d layers, %.2f GiB, %u escapes, sig %016llx) in %.1f s",
            path.c_str(), pre.slots, pre.layers, (pre.bytes()) / 1073741824.0, H.nesc,
            (unsigned long long)H.model_sig, now_sec() - t0);
}

void real_adaln_pkg_load(RealAdaLN &pre, const RealWeights &w, const Shapes &s,
        const std::vector<float> &need_ts, const std::string &path, int layers_required) {
    std::vector<uint8_t> hdr;
    read_header_file(path, hdr);
    AdalnPkgHeader H{};
    std::memcpy(&H, hdr.data(), sizeof H);
    check_magic(H.magic, "CINFBAA1", "AdaLN package");
    if (H.version != kPkgVersion || H.header_bytes != kPkgHeader)
        die("AdaLN package: unsupported header/version in %s", path.c_str());
    if (H.d != uint32_t(s.d) || H.slots != H.ts_count || H.slots == 0 ||
        H.nesc * 4 != H.side_words || int(H.layers) < layers_required)
        die("AdaLN package: geometry mismatch for %s (d %u/%d slots %u ts %u layers %u/%d)",
                path.c_str(), H.d, s.d, H.slots, H.ts_count, H.layers, layers_required);
    const uint64_t R = uint64_t(s.d / 8);
    const uint64_t rec_words = uint64_t(H.layers) * H.slots * 18 * R * 3;
    const uint64_t hrow_bytes = uint64_t(H.layers) * H.slots * 18;
    if (H.rec_words != rec_words || H.hrow_bytes != hrow_bytes)
        die("AdaLN package: cache sizes mismatch for %s", path.c_str());
    if (H.model_sig != w.model_signature())
        die("AdaLN package: model signature mismatch for %s (package %016llx, checkpoint %016llx)",
                path.c_str(), (unsigned long long)H.model_sig,
                (unsigned long long)w.model_signature());
    if (H.rec_off != 0 || H.side_off != H.rec_words * 4 ||
        H.hrow_off != H.side_off + H.side_words * 4 ||
        H.ts_off != H.hrow_off + H.hrow_bytes)
        die("AdaLN package: bad data offsets in %s", path.c_str());

    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f) die("AdaLN package: cannot open %s", path.c_str());
    std::fseek(f, 0, SEEK_END);
    const uint64_t fsize = uint64_t(std::ftell(f));
    if (fsize != uint64_t(kPkgHeader) + H.ts_off + uint64_t(H.ts_count) * 4) {
        std::fclose(f);
        die("AdaLN package: file size mismatch for %s", path.c_str());
    }
    pre.clear();
    pre.d = int(H.d);
    pre.layers = int(H.layers);
    pre.slots = int(H.slots);
    pre.cinfba = true;
    pre.ts.resize(H.slots);
    pre.rec.resize(H.rec_words);
    pre.side.resize(H.side_words);
    pre.hrow.resize(H.hrow_bytes);
    auto rd = [&](uint64_t off, void *dst, size_t bytes, const char *what) {
        if (!bytes) return;
        if (std::fseek(f, long(kPkgHeader + off), SEEK_SET) ||
            std::fread(dst, 1, bytes, f) != bytes)
            die("AdaLN package: read %s failed in %s", what, path.c_str());
    };
    rd(H.rec_off, pre.rec.data(), pre.rec.size() * 4, "rec");
    rd(H.side_off, pre.side.data(), pre.side.size() * 4, "side");
    rd(H.hrow_off, pre.hrow.data(), pre.hrow.size(), "hrow");
    rd(H.ts_off, pre.ts.data(), pre.ts.size() * 4, "ts");
    std::fclose(f);
    if (!std::is_sorted(pre.ts.begin(), pre.ts.end()) ||
        std::adjacent_find(pre.ts.begin(), pre.ts.end()) != pre.ts.end())
        die("AdaLN package: ts not sorted/unique in %s", path.c_str());
    for (float t : need_ts)
        if (pre.find(t) < 0)
            die("AdaLN package: schedule mismatch: timestep %.9g not in %s", t, path.c_str());
    logf("real: loaded cinfba AdaLN package %s (%d slots x %d layers, %.2f GiB, %u escapes, sig %016llx)",
            path.c_str(), pre.slots, pre.layers, pre.bytes() / 1073741824.0, H.nesc,
            (unsigned long long)H.model_sig);
}
