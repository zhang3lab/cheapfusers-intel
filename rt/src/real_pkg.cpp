// real_pkg.cpp -- TODO_14 optional precomputed cinfba packages; TODO_19 package
// generation identity.
#include "real.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/utsname.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <string>
#include <thread>
#include <vector>

#include "sha256.h"

namespace {

constexpr uint32_t kPkgVersion = 2;
constexpr uint32_t kPkgIdentitySchema = 1;
constexpr uint32_t kPkgGeneratorVersion = 1;
constexpr uint32_t kPkgHeader = 4096;
constexpr uint32_t kPkgKindWeight = 1;
constexpr uint32_t kPkgKindAdaln = 2;
constexpr uint32_t kVariantFl2va = 1;
constexpr uint32_t kVariantRef2va = 2;

#pragma pack(push, 1)
struct WeightPkgHeaderV2 {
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
    PkgIdentity id;
    uint64_t reserved[8];
};

struct AdalnPkgHeaderV2 {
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
    PkgIdentity id;
    uint64_t reserved[8];
};
#pragma pack(pop)

static_assert(sizeof(WeightPkgHeaderV2) <= kPkgHeader, "v2 weight header too large");
static_assert(sizeof(AdalnPkgHeaderV2) <= kPkgHeader, "v2 AdaLN header too large");

const char *variant_name(uint32_t id) {
    switch (id) {
        case kVariantFl2va: return "fl2va";
        case kVariantRef2va: return "ref2va";
        default: return nullptr;
    }
}

uint32_t variant_id(const char *name) {
    if (!name) return 0;
    if (!std::strcmp(name, "fl2va")) return kVariantFl2va;
    if (!std::strcmp(name, "ref2va")) return kVariantRef2va;
    return 0;
}

const char *composition_name(uint32_t id) {
    switch (id) {
        case uint32_t(PkgComposition::Base): return "base";
        case uint32_t(PkgComposition::LoraMerged): return "lora_merged";
        case uint32_t(PkgComposition::WeightMixed): return "weight_mixed";
        case uint32_t(PkgComposition::Other): return "other";
        default: return nullptr;
    }
}

void copy_name(char dst[16], const char *src) {
    std::memset(dst, 0, 16);
    if (!src) return;
    const size_t n = std::min<size_t>(std::strlen(src), 15);
    std::memcpy(dst, src, n);
}

bool name_is(const char name[16], const char *want) {
    if (!want) return false;
    char expected[16];
    copy_name(expected, want);
    return std::memcmp(name, expected, 16) == 0;
}

std::string name_string(const char name[16]) {
    size_t n = 0;
    while (n < 16 && name[n]) ++n;
    return std::string(name, n);
}

bool all_zero(const uint8_t *p, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (p[i]) return false;
    return true;
}

std::string hex_bytes(const uint8_t *p, size_t n) {
    static const char *digits = "0123456789abcdef";
    std::string s;
    s.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) {
        s.push_back(digits[p[i] >> 4]);
        s.push_back(digits[p[i] & 15]);
    }
    return s;
}

std::string sig_hex(uint64_t v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "0x%016llx", (unsigned long long)v);
    return buf;
}

void hash_u32(Sha256 &h, uint32_t v) {
    uint8_t b[4] = {uint8_t(v), uint8_t(v >> 8), uint8_t(v >> 16), uint8_t(v >> 24)};
    h.update(b, sizeof b);
}

void hash_i32(Sha256 &h, int32_t v) { hash_u32(h, uint32_t(v)); }

void hash_u64(Sha256 &h, uint64_t v) {
    uint8_t b[8] = {uint8_t(v), uint8_t(v >> 8), uint8_t(v >> 16), uint8_t(v >> 24),
                    uint8_t(v >> 32), uint8_t(v >> 40), uint8_t(v >> 48), uint8_t(v >> 56)};
    h.update(b, sizeof b);
}

void hash_f32(Sha256 &h, float v) {
    uint32_t u;
    std::memcpy(&u, &v, sizeof u);
    hash_u32(h, u);
}

void hash_f64(Sha256 &h, double v) {
    uint64_t u;
    std::memcpy(&u, &v, sizeof u);
    hash_u64(h, u);
}

void compute_model_tag(PkgIdentity &id) {
    Sha256 h;
    const char domain[] = "h3pkg/model.v1";
    h.update(domain, sizeof domain - 1);
    hash_u32(h, kPkgIdentitySchema);
    h.update(id.variant_name, sizeof id.variant_name);
    h.update(id.composition_name, sizeof id.composition_name);
    hash_u64(h, id.model_sig);
    h.update(id.transform_digest, sizeof id.transform_digest);
    uint8_t out[32];
    h.final(out);
    std::memcpy(id.model_tag, out, sizeof id.model_tag);
    std::memset(id.generation_tag, 0, sizeof id.generation_tag);
}

void compute_weight_generation_tag(PkgIdentity &id, const WeightPkgHeaderV2 &H) {
    Sha256 h;
    const char domain[] = "h3pkg/generation.v1";
    h.update(domain, sizeof domain - 1);
    hash_u32(h, kPkgIdentitySchema);
    hash_u32(h, kPkgKindWeight);
    hash_u32(h, id.generator_version);
    h.update(id.model_tag, sizeof id.model_tag);
    h.update(H.magic, sizeof H.magic);
    hash_u32(h, H.version);
    hash_u32(h, H.d);
    hash_u32(h, H.layers);
    hash_u32(h, H.resident);
    for (int i = 0; i < 5; ++i) hash_i32(h, H.hrep[i]);
    hash_f64(h, H.weight_scale);
    hash_u64(h, H.w_qkv);
    hash_u64(h, H.w_out);
    hash_u64(h, H.w_ff);
    hash_u64(h, H.w_down);
    hash_u64(h, H.w_adaln);
    hash_u64(h, H.w_layer);
    hash_u64(h, H.w_total);
    hash_u64(h, H.data_bytes);
    uint8_t out[32];
    h.final(out);
    std::memcpy(id.generation_tag, out, sizeof id.generation_tag);
}

void compute_adaln_generation_tag(PkgIdentity &id, const AdalnPkgHeaderV2 &H,
        const std::vector<float> &ts) {
    Sha256 h;
    const char domain[] = "h3pkg/generation.v1";
    h.update(domain, sizeof domain - 1);
    hash_u32(h, kPkgIdentitySchema);
    hash_u32(h, kPkgKindAdaln);
    hash_u32(h, id.generator_version);
    h.update(id.model_tag, sizeof id.model_tag);
    h.update(H.magic, sizeof H.magic);
    hash_u32(h, H.version);
    hash_u32(h, H.d);
    hash_u32(h, H.layers);
    hash_u32(h, H.slots);
    hash_u32(h, H.ts_count);
    hash_u64(h, H.rec_words);
    hash_u64(h, H.side_words);
    hash_u64(h, H.hrow_bytes);
    for (float t : ts) hash_f32(h, t);
    uint8_t out[32];
    h.final(out);
    std::memcpy(id.generation_tag, out, sizeof id.generation_tag);
}

void write_pkg_header(FILE *f, const void *h, size_t hsize, const char *what) {
    std::vector<uint8_t> hdr(kPkgHeader, 0);
    std::memcpy(hdr.data(), h, std::min<size_t>(hsize, kPkgHeader));
    if (std::fwrite(hdr.data(), 1, hdr.size(), f) != hdr.size())
        die("%s: header write failed", what);
}

void rewrite_pkg_header(FILE *f, const void *h, size_t hsize, const char *what) {
    if (std::fflush(f) || std::fseek(f, 0, SEEK_SET) != 0)
        die("%s: header rewrite seek failed", what);
    write_pkg_header(f, h, hsize, what);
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

bool digest_enabled(const char *env) {
    const char *v = std::getenv(env);
    return v && *v && std::atoi(v) != 0;
}

bool readable_file(const std::string &path) {
    return ::access(path.c_str(), R_OK) == 0;
}

std::string json_escape(const std::string &s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\b': o += "\\b"; break;
            case '\f': o += "\\f"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", unsigned(c));
                    o += buf;
                } else {
                    o.push_back(char(c));
                }
                break;
        }
    }
    return o;
}

std::string jq(const std::string &s) { return "\"" + json_escape(s) + "\""; }

std::string utc_now() {
    const std::time_t t = std::time(nullptr);
    std::tm tm{};
    gmtime_r(&t, &tm);
    char buf[32];
    std::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%SZ", &tm);
    return buf;
}

std::vector<std::string> current_argv() {
    std::vector<std::string> out;
    FILE *f = std::fopen("/proc/self/cmdline", "rb");
    if (!f) return out;
    std::string all;
    char buf[4096];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) != 0) all.append(buf, n);
    std::fclose(f);
    size_t pos = 0;
    while (pos < all.size()) {
        const size_t end = all.find('\0', pos);
        if (end == std::string::npos) {
            if (pos < all.size()) out.push_back(all.substr(pos));
            break;
        }
        if (end > pos) out.push_back(all.substr(pos, end - pos));
        pos = end + 1;
    }
    return out;
}

void manifest_identity_check(const std::string &pkg_path, const char *kind, const PkgIdentity &id) {
    const std::string man = pkg_path + ".manifest.json";
    if (!readable_file(man)) {
        logf("real: package manifest not found: %s (header identity is still authoritative)",
                man.c_str());
        return;
    }
    auto get = [&](const char *dotted) -> std::string {
        std::string val;
        bool found = false;
        std::string err;
        if (!json_file_get_string(man, dotted, val, found, err))
            die("package manifest: %s", err.c_str());
        if (!found) die("package manifest %s: missing %s", man.c_str(), dotted);
        return val;
    };
    const std::string kind_val = get("kind");
    if (kind_val != kind)
        die("package manifest %s: kind mismatch (%s vs %s)", man.c_str(), kind_val.c_str(), kind);
    const std::string variant = variant_name(id.variant_id) ? variant_name(id.variant_id) : "";
    const std::string composition =
            composition_name(id.composition_id) ? composition_name(id.composition_id) : "";
    if (get("identity.variant") != variant)
        die("package manifest %s: variant mismatch", man.c_str());
    if (get("identity.composition") != composition)
        die("package manifest %s: composition mismatch", man.c_str());
    if (get("identity.model_tag") != hex_bytes(id.model_tag, sizeof id.model_tag))
        die("package manifest %s: model_tag mismatch", man.c_str());
    if (get("identity.generation_tag") != hex_bytes(id.generation_tag, sizeof id.generation_tag))
        die("package manifest %s: generation_tag mismatch", man.c_str());
}

std::string pkg_manifest_path(const std::string &path) { return path + ".manifest.json"; }

std::string manifest_json(const std::string &path, const char *kind, const PkgIdentity &id,
        const RealWeights &w, uint64_t payload_bytes, const std::string &layout_json) {
    const uint64_t file_bytes = uint64_t(kPkgHeader) + payload_bytes;
    const std::string variant = variant_name(id.variant_id) ? variant_name(id.variant_id) : "?";
    const std::string composition =
            composition_name(id.composition_id) ? composition_name(id.composition_id) : "?";
    std::string o;
    o += "{\n";
    o += "  \"schema\": \"h3.pkg.manifest.v1\",\n";
    o += "  \"kind\": " + jq(kind) + ",\n";
    o += "  \"path\": " + jq(path) + ",\n";
    o += "  \"bytes\": " + std::to_string(file_bytes) + ",\n";
    o += "  \"header_bytes\": " + std::to_string(kPkgHeader) + ",\n";
    o += "  \"payload_bytes\": " + std::to_string(payload_bytes) + ",\n";
    o += "  \"package_format\": " + std::to_string(kPkgVersion) + ",\n";
    o += "  \"generator\": {\"name\": \"rt\", \"generator_version\": " +
         std::to_string(id.generator_version) + ", \"identity_schema\": " +
         std::to_string(id.schema) + "},\n";
    o += "  \"identity\": {\n";
    o += "    \"variant\": " + jq(variant) + ",\n";
    o += "    \"composition\": " + jq(composition) + ",\n";
    o += "    \"model_metadata_signature\": " + jq(sig_hex(id.model_sig)) + ",\n";
    o += "    \"transform_recipe_digest\": " +
         std::string(all_zero(id.transform_digest, sizeof id.transform_digest)
                 ? "null"
                 : "\"" + hex_bytes(id.transform_digest, sizeof id.transform_digest) + "\"") +
         ",\n";
    o += "    \"model_tag\": \"" + hex_bytes(id.model_tag, sizeof id.model_tag) + "\",\n";
    o += "    \"generation_tag\": \"" + hex_bytes(id.generation_tag, sizeof id.generation_tag) +
         "\",\n";
    o += "    \"payload_sha256\": " +
         std::string(all_zero(id.payload_sha256, sizeof id.payload_sha256)
                 ? "null"
                 : "\"" + hex_bytes(id.payload_sha256, sizeof id.payload_sha256) + "\"") +
         "\n";
    o += "  },\n";
    o += "  \"model\": {\n";
    o += "    \"dir\": " + jq(w.model_dir) + ",\n";
    o += "    \"variant\": " + jq(w.variant) + ",\n";
    o += "    \"variant_source\": " + jq(w.variant_source) + ",\n";
    o += "    \"metadata_signature\": " + jq(sig_hex(id.model_sig)) + "\n";
    o += "  },\n";
    o += "  \"recipe\": {\"kind\": " + jq(composition) +
         ", \"adapters\": [], \"note\": \"base weights only; runtime --lora attachments are not baked\"},\n";
    o += "  \"layout\": " + layout_json + ",\n";
    o += "  \"created_utc\": " + jq(utc_now()) + ",\n";
    char host[256] = {0};
    if (::gethostname(host, sizeof host - 1) != 0) host[0] = 0;
    struct utsname u {};
    if (::uname(&u) == 0) {
        o += "  \"host\": {\"hostname\": " + jq(host) + ", \"kernel\": " + jq(u.release) +
             ", \"machine\": " + jq(u.machine) + "},\n";
    } else {
        o += "  \"host\": {\"hostname\": " + jq(host) + "},\n";
    }
    o += "  \"argv\": [";
    const std::vector<std::string> args = current_argv();
    for (size_t i = 0; i < args.size(); ++i)
        o += (i ? ", " : "") + jq(args[i]);
    o += "]\n";
    o += "}\n";
    return o;
}

void write_pkg_manifest(const std::string &path, const std::string &json) {
    const std::string man = pkg_manifest_path(path);
    FILE *f = std::fopen(man.c_str(), "wb");
    if (!f) die("package manifest: cannot open %s", man.c_str());
    if (std::fwrite(json.data(), 1, json.size(), f) != json.size() || std::fclose(f))
        die("package manifest: write failed for %s", man.c_str());
    logf("real: wrote package manifest %s", man.c_str());
}

void maybe_verify_digest(const uint8_t *stored, const char *what, const uint8_t *payload,
        size_t bytes) {
    if (!digest_enabled("RT_VERIFY_PKG_DIGEST")) return;
    if (all_zero(stored, 32)) {
        logf("real: %s: no payload digest recorded; verification skipped", what);
        return;
    }
    Sha256 h;
    h.update(payload, bytes);
    uint8_t got[32];
    h.final(got);
    if (std::memcmp(got, stored, 32))
        die("%s: payload SHA-256 mismatch (file corrupt or mismatched)", what);
    logf("real: %s: payload SHA-256 verified", what);
}

void maybe_verify_digest_parts(const uint8_t *stored, const char *what,
        const std::vector<std::pair<const uint8_t *, size_t>> &parts) {
    if (!digest_enabled("RT_VERIFY_PKG_DIGEST")) return;
    if (all_zero(stored, 32)) {
        logf("real: %s: no payload digest recorded; verification skipped", what);
        return;
    }
    Sha256 h;
    for (auto &p : parts) h.update(p.first, p.second);
    uint8_t got[32];
    h.final(got);
    if (std::memcmp(got, stored, 32))
        die("%s: payload SHA-256 mismatch (file corrupt or mismatched)", what);
    logf("real: %s: payload SHA-256 verified", what);
}

uint64_t compute_model_signature(const RealWeights &w) {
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
    mix32(uint32_t(w.dims.d));
    mix32(uint32_t(w.dims.F));
    mix32(uint32_t(w.dims.H));
    mix32(uint32_t(w.dims.dh));
    mix32(uint32_t(w.dims.di));
    mix32(uint32_t(w.dims.layers));
    mix32(uint32_t(w.dims.refiner));
    mix32(uint32_t(w.dims.text_dim));
    mix32(uint32_t(w.dims.freq_dim));
    mix32(uint32_t(w.dims.temb_hidden));
    mix32(uint32_t(w.dims.temb_dim));
    mix32(uint32_t(w.dims.patch));
    mix32(uint32_t(w.dims.audio_ch));
    mix32(uint32_t(w.dims.adaln_n));
    mix32(uint32_t(w.dims.rope_freq));
    mix32(uint32_t(w.dims.rope_dim));
    mix32(uint32_t(w.variant.size()));
    mix(w.variant.data(), w.variant.size());
    for (const auto &s : w.shards) {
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

PkgIdentity base_identity(const RealWeights &w, PkgComposition comp) {
    PkgIdentity id{};
    id.schema = kPkgIdentitySchema;
    id.variant_id = variant_id(w.variant.c_str());
    if (!id.variant_id) die("package: unsupported model variant \"%s\"", w.variant.c_str());
    copy_name(id.variant_name, w.variant.c_str());
    id.composition_id = uint32_t(comp);
    const char *cn = composition_name(id.composition_id);
    if (!cn) die("package: unsupported composition");
    copy_name(id.composition_name, cn);
    id.generator_version = kPkgGeneratorVersion;
    id.model_sig = w.model_signature();
    compute_model_tag(id);
    return id;
}

void set_identity_output(const PkgIdentity &id, PkgIdentity *id_out) {
    if (id_out) *id_out = id;
}

std::string identity_log(const PkgIdentity &id) {
    const std::string variant = variant_name(id.variant_id) ? variant_name(id.variant_id) : "?";
    const std::string composition =
            composition_name(id.composition_id) ? composition_name(id.composition_id) : "?";
    return variant + "/" + composition + " model_tag=" + hex_bytes(id.model_tag, 16) +
           " generation_tag=" + hex_bytes(id.generation_tag, 16);
}

}  // namespace

uint64_t RealWeights::model_signature() const { return compute_model_signature(*this); }

void real_weight_pkg_dump(const Reservoir &r, const RealWeights &w, const Shapes &s,
        const std::string &path, double weight_scale) {
    if (w.variant.empty()) die("weight package: model variant is unset");
    if (r.host.bytes != uint64_t(r.resident) * uint64_t(r.layer_bytes))
        die("weight package: reservoir size mismatch");
    WeightPkgHeaderV2 H{};
    std::memcpy(H.magic, "CINFBAW2", 8);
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
    H.data_bytes = uint64_t(r.resident) * uint64_t(r.layer_bytes);
    H.id = base_identity(w, PkgComposition::Base);
    compute_weight_generation_tag(H.id, H);

    const double t0 = now_sec();
    FILE *f = std::fopen(path.c_str(), "wb");
    if (!f) die("weight package: cannot open %s", path.c_str());
    write_pkg_header(f, &H, sizeof H, "weight package");
    const bool do_digest = digest_enabled("RT_PKG_DIGEST");
    Sha256 payload_hash;
    const uint8_t *payload = r.host.as<uint8_t>();
    const uint64_t data_bytes = H.data_bytes;
    const size_t CH = 8ull << 20;
    for (uint64_t off = 0; off < data_bytes; off += CH) {
        const size_t n = size_t(std::min<uint64_t>(CH, data_bytes - off));
        if (do_digest) payload_hash.update(payload + off, n);
        if (std::fwrite(payload + off, 1, n, f) != n) {
            std::fclose(f);
            die("weight package: data write failed at %llu", (unsigned long long)off);
        }
    }
    if (do_digest) {
        uint8_t out[32];
        payload_hash.final(out);
        std::memcpy(H.id.payload_sha256, out, 32);
        rewrite_pkg_header(f, &H, sizeof H, "weight package");
    }
    if (std::fclose(f)) die("weight package: close failed");
    logf("real: wrote cinfba weight package %s (%.2f GiB, resident %d, %s%s) in %.1f s",
            path.c_str(), data_bytes / 1073741824.0, r.resident, identity_log(H.id).c_str(),
            do_digest ? ", payload_sha256 recorded" : "", now_sec() - t0);

    char scale[64];
    std::snprintf(scale, sizeof scale, "%.17g", H.weight_scale);
    std::string layout = "{\"d\":" + std::to_string(H.d) +
            ",\"layers\":" + std::to_string(H.layers) +
            ",\"resident\":" + std::to_string(H.resident) +
            ",\"hrep\":[" + std::to_string(H.hrep[0]) + "," + std::to_string(H.hrep[1]) + "," +
            std::to_string(H.hrep[2]) + "," + std::to_string(H.hrep[3]) + "," +
            std::to_string(H.hrep[4]) + "]" +
            ",\"weight_scale\":" + scale +
            ",\"stream_bytes\":{\"qkv\":" + std::to_string(H.w_qkv) +
            ",\"out\":" + std::to_string(H.w_out) + ",\"ff\":" + std::to_string(H.w_ff) +
            ",\"down\":" + std::to_string(H.w_down) + ",\"adaln\":" + std::to_string(H.w_adaln) +
            ",\"layer\":" + std::to_string(H.w_layer) + ",\"total\":" + std::to_string(H.w_total) +
            "},\"data_bytes\":" + std::to_string(H.data_bytes) + "}";
    const std::string man = manifest_json(path, "weight", H.id, w, H.data_bytes, layout);
    write_pkg_manifest(path, man);
}

void real_weight_pkg_load(Reservoir &r, RealWeights &w, const Shapes &s, const std::string &path,
        int expected_resident, double weight_scale, PkgIdentity *id_out) {
    std::vector<uint8_t> hdr;
    read_header_file(path, hdr);

    if (!std::memcmp(hdr.data(), "CINFBAW1", 8))
        die("weight package: legacy v1 format is no longer supported (%s); regenerate it as v2",
                path.c_str());
    if (std::memcmp(hdr.data(), "CINFBAW2", 8))
        die("package: bad magic for weight package %s", path.c_str());
    WeightPkgHeaderV2 H{};
    std::memcpy(&H, hdr.data(), sizeof H);
    if (H.version != kPkgVersion || H.header_bytes != kPkgHeader)
        die("weight package: unsupported header/version in %s", path.c_str());
    if (H.id.schema != kPkgIdentitySchema)
        die("weight package: unsupported identity schema %u in %s", H.id.schema, path.c_str());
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
    if (H.id.variant_id != variant_id(w.variant.c_str()) ||
        !name_is(H.id.variant_name, w.variant.c_str()))
        die("weight package: variant mismatch for %s (package %s, checkpoint %s)",
                path.c_str(), name_string(H.id.variant_name).c_str(), w.variant.c_str());
    const char *expected_comp = composition_name(H.id.composition_id);
    if (!expected_comp || !name_is(H.id.composition_name, expected_comp))
        die("weight package: inconsistent composition name in %s", path.c_str());
    if (H.id.composition_id != uint32_t(PkgComposition::Base))
        die("weight package: composition %s is not supported by this runtime (expected base); "
            "a non-base package needs a matching runtime/policy",
                name_string(H.id.composition_name).c_str());
    if (!all_zero(H.id.transform_digest, sizeof H.id.transform_digest))
        die("weight package: base composition has a non-empty transform digest in %s", path.c_str());
    if (H.id.model_sig != w.model_signature())
        die("weight package: model signature mismatch for %s (package %016llx, checkpoint %016llx)",
                path.c_str(), (unsigned long long)H.id.model_sig,
                (unsigned long long)w.model_signature());
    PkgIdentity calc = H.id;
    compute_model_tag(calc);
    if (std::memcmp(calc.model_tag, H.id.model_tag, sizeof calc.model_tag))
        die("weight package: model tag mismatch in %s (header corrupted?)", path.c_str());
    PkgIdentity calc_gen = H.id;
    compute_weight_generation_tag(calc_gen, H);
    if (std::memcmp(calc_gen.generation_tag, H.id.generation_tag, sizeof calc_gen.generation_tag))
        die("weight package: generation tag mismatch in %s (header corrupted?)", path.c_str());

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
    maybe_verify_digest(H.id.payload_sha256, "weight package", r.host.as<uint8_t>(), H.data_bytes);
    manifest_identity_check(path, "weight", H.id);
    set_identity_output(H.id, id_out);
    logf("real: loaded cinfba weight package %s (%.2f GiB, resident %d, %s)",
            path.c_str(), H.data_bytes / 1073741824.0, r.resident, identity_log(H.id).c_str());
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
    if (w.variant.empty()) die("AdaLN package: model variant is unset");
    if (!pre.cinfba) die("AdaLN package: cache is not cinfba (use the default GPU decode path)");
    const int R = pre.d / 8;
    const uint64_t rec_words = uint64_t(pre.layers) * pre.slots * 18 * size_t(R) * 3;
    const uint64_t hrow_bytes = uint64_t(pre.layers) * pre.slots * 18;
    if (pre.rec.size() != rec_words || pre.hrow.size() != hrow_bytes ||
        pre.ts.size() != size_t(pre.slots) || pre.side.size() % 4)
        die("AdaLN package: cache geometry mismatch");
    AdalnPkgHeaderV2 H{};
    std::memcpy(H.magic, "CINFBAA2", 8);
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
    H.id = base_identity(w, PkgComposition::Base);
    compute_adaln_generation_tag(H.id, H, pre.ts);

    const double t0 = now_sec();
    FILE *f = std::fopen(path.c_str(), "wb");
    if (!f) die("AdaLN package: cannot open %s", path.c_str());
    write_pkg_header(f, &H, sizeof H, "AdaLN package");
    const bool do_digest = digest_enabled("RT_PKG_DIGEST");
    Sha256 payload_hash;
    auto put = [&](const void *p, size_t bytes, const char *what) {
        if (!bytes) return;
        if (do_digest) payload_hash.update(p, bytes);
        if (std::fwrite(p, 1, bytes, f) != bytes) {
            std::fclose(f);
            die("AdaLN package: %s write failed for %s", what, path.c_str());
        }
    };
    put(pre.rec.data(), pre.rec.size() * 4, "rec");
    put(pre.side.data(), pre.side.size() * 4, "side");
    put(pre.hrow.data(), pre.hrow.size(), "hrow");
    put(pre.ts.data(), pre.ts.size() * 4, "ts");
    if (do_digest) {
        uint8_t out[32];
        payload_hash.final(out);
        std::memcpy(H.id.payload_sha256, out, 32);
        rewrite_pkg_header(f, &H, sizeof H, "AdaLN package");
    }
    if (std::fclose(f)) die("AdaLN package: write failed for %s", path.c_str());
    logf("real: wrote cinfba AdaLN package %s (%d slots x %d layers, %.2f GiB, %u escapes, %s%s) "
         "in %.1f s",
            path.c_str(), pre.slots, pre.layers, pre.bytes() / 1073741824.0, H.nesc,
            identity_log(H.id).c_str(), do_digest ? ", payload_sha256 recorded" : "",
            now_sec() - t0);

    std::string ts;
    for (size_t i = 0; i < pre.ts.size(); ++i) {
        char buf[64];
        std::snprintf(buf, sizeof buf, "%s%.9g", i ? "," : "", pre.ts[i]);
        ts += buf;
    }
    std::string layout = "{\"d\":" + std::to_string(H.d) +
            ",\"layers\":" + std::to_string(H.layers) +
            ",\"slots\":" + std::to_string(H.slots) +
            ",\"nesc\":" + std::to_string(H.nesc) +
            ",\"rec_words\":" + std::to_string(H.rec_words) +
            ",\"side_words\":" + std::to_string(H.side_words) +
            ",\"hrow_bytes\":" + std::to_string(H.hrow_bytes) +
            ",\"schedule_ts\":[" + ts + "]}";
    const uint64_t payload_bytes = H.rec_words * 4 + H.side_words * 4 + H.hrow_bytes +
                                   uint64_t(H.ts_count) * 4;
    const std::string man = manifest_json(path, "adaln", H.id, w, payload_bytes, layout);
    write_pkg_manifest(path, man);
}

void real_adaln_pkg_load(RealAdaLN &pre, const RealWeights &w, const Shapes &s,
        const std::vector<float> &need_ts, const std::string &path, int layers_required,
        PkgIdentity *id_out) {
    std::vector<uint8_t> hdr;
    read_header_file(path, hdr);
    if (!std::memcmp(hdr.data(), "CINFBAA1", 8))
        die("AdaLN package: legacy v1 format is no longer supported (%s); regenerate it as v2",
                path.c_str());
    if (std::memcmp(hdr.data(), "CINFBAA2", 8))
        die("package: bad magic for AdaLN package %s", path.c_str());

    AdalnPkgHeaderV2 H{};
    std::memcpy(&H, hdr.data(), sizeof H);
    if (H.version != kPkgVersion || H.header_bytes != kPkgHeader)
        die("AdaLN package: unsupported header/version in %s", path.c_str());
    if (H.id.schema != kPkgIdentitySchema)
        die("AdaLN package: unsupported identity schema %u in %s", H.id.schema, path.c_str());
    if (H.d != uint32_t(s.d) || H.slots != H.ts_count || H.slots == 0 ||
        uint64_t(H.nesc) * 4 != H.side_words || int(H.layers) < layers_required)
        die("AdaLN package: geometry mismatch for %s (d %u/%d slots %u ts %u layers %u/%d)",
                path.c_str(), H.d, s.d, H.slots, H.ts_count, H.layers, layers_required);
    const uint64_t R = uint64_t(s.d / 8);
    const uint64_t rec_words = uint64_t(H.layers) * H.slots * 18 * R * 3;
    const uint64_t hrow_bytes = uint64_t(H.layers) * H.slots * 18;
    if (H.rec_words != rec_words || H.hrow_bytes != hrow_bytes)
        die("AdaLN package: cache sizes mismatch for %s", path.c_str());
    if (H.id.variant_id != variant_id(w.variant.c_str()) ||
        !name_is(H.id.variant_name, w.variant.c_str()))
        die("AdaLN package: variant mismatch for %s (package %s, checkpoint %s)",
                path.c_str(), name_string(H.id.variant_name).c_str(), w.variant.c_str());
    const char *expected_comp = composition_name(H.id.composition_id);
    if (!expected_comp || !name_is(H.id.composition_name, expected_comp))
        die("AdaLN package: inconsistent composition name in %s", path.c_str());
    if (H.id.composition_id != uint32_t(PkgComposition::Base))
        die("AdaLN package: composition %s is not supported by this runtime (expected base)",
                name_string(H.id.composition_name).c_str());
    if (!all_zero(H.id.transform_digest, sizeof H.id.transform_digest))
        die("AdaLN package: base composition has a non-empty transform digest in %s", path.c_str());
    if (H.id.model_sig != w.model_signature())
        die("AdaLN package: model signature mismatch for %s (package %016llx, checkpoint %016llx)",
                path.c_str(), (unsigned long long)H.id.model_sig,
                (unsigned long long)w.model_signature());
    PkgIdentity calc = H.id;
    compute_model_tag(calc);
    if (std::memcmp(calc.model_tag, H.id.model_tag, sizeof calc.model_tag))
        die("AdaLN package: model tag mismatch in %s (header corrupted?)", path.c_str());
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

    PkgIdentity calc_gen = H.id;
    compute_adaln_generation_tag(calc_gen, H, pre.ts);
    if (std::memcmp(calc_gen.generation_tag, H.id.generation_tag,
                sizeof calc_gen.generation_tag))
        die("AdaLN package: generation tag mismatch in %s (header corrupted?)", path.c_str());
    const std::vector<std::pair<const uint8_t *, size_t>> parts = {
        {reinterpret_cast<const uint8_t *>(pre.rec.data()), size_t(H.rec_words * 4)},
        {reinterpret_cast<const uint8_t *>(pre.side.data()), size_t(H.side_words * 4)},
        {reinterpret_cast<const uint8_t *>(pre.hrow.data()), size_t(H.hrow_bytes)},
        {reinterpret_cast<const uint8_t *>(pre.ts.data()), size_t(H.ts_count * 4)},
    };
    maybe_verify_digest_parts(H.id.payload_sha256, "AdaLN package", parts);
    manifest_identity_check(path, "adaln", H.id);
    set_identity_output(H.id, id_out);
    logf("real: loaded cinfba AdaLN package %s (%d slots x %d layers, %.2f GiB, %u escapes, %s)",
            path.c_str(), pre.slots, pre.layers, pre.bytes() / 1073741824.0, H.nesc,
            identity_log(H.id).c_str());
}

void real_pkg_info(const std::string &path) {
    std::vector<uint8_t> hdr;
    read_header_file(path, hdr);
    if (!std::memcmp(hdr.data(), "CINFBAW1", 8) || !std::memcmp(hdr.data(), "CINFBAA1", 8))
        die("package info: legacy v1 format is no longer supported (%s); regenerate it as v2",
                path.c_str());
    if (!std::memcmp(hdr.data(), "CINFBAW2", 8)) {
        WeightPkgHeaderV2 H{};
        std::memcpy(&H, hdr.data(), sizeof H);
        std::printf("package: %s\nkind: weight\n", path.c_str());
        std::printf("format: %u\n", H.version);
        std::printf("variant: %s\ncomposition: %s\n",
                name_string(H.id.variant_name).c_str(),
                name_string(H.id.composition_name).c_str());
        std::printf("model_sig: 0x%016llx\n", (unsigned long long)H.id.model_sig);
        std::printf("model_tag: %s\n", hex_bytes(H.id.model_tag, sizeof H.id.model_tag).c_str());
        std::printf("generation_tag: %s\n",
                hex_bytes(H.id.generation_tag, sizeof H.id.generation_tag).c_str());
        std::printf("payload_sha256: %s\n",
                all_zero(H.id.payload_sha256, sizeof H.id.payload_sha256)
                        ? "(not recorded)"
                        : hex_bytes(H.id.payload_sha256, sizeof H.id.payload_sha256).c_str());
        std::printf("geometry: d=%u layers=%u resident=%u\n", H.d, H.layers, H.resident);
        std::printf("hrep: %d %d %d %d %d\n", H.hrep[0], H.hrep[1], H.hrep[2], H.hrep[3],
                H.hrep[4]);
        std::printf("weight_scale: %.17g\ndata_bytes: %llu\n", H.weight_scale,
                (unsigned long long)H.data_bytes);
    } else if (!std::memcmp(hdr.data(), "CINFBAA2", 8)) {
        AdalnPkgHeaderV2 H{};
        std::memcpy(&H, hdr.data(), sizeof H);
        std::printf("package: %s\nkind: adaln\n", path.c_str());
        std::printf("format: %u\n", H.version);
        std::printf("variant: %s\ncomposition: %s\n",
                name_string(H.id.variant_name).c_str(),
                name_string(H.id.composition_name).c_str());
        std::printf("model_sig: 0x%016llx\n", (unsigned long long)H.id.model_sig);
        std::printf("model_tag: %s\n", hex_bytes(H.id.model_tag, sizeof H.id.model_tag).c_str());
        std::printf("generation_tag: %s\n",
                hex_bytes(H.id.generation_tag, sizeof H.id.generation_tag).c_str());
        std::printf("payload_sha256: %s\n",
                all_zero(H.id.payload_sha256, sizeof H.id.payload_sha256)
                        ? "(not recorded)"
                        : hex_bytes(H.id.payload_sha256, sizeof H.id.payload_sha256).c_str());
        std::printf("geometry: d=%u layers=%u slots=%u nesc=%u ts_count=%u\n", H.d, H.layers,
                H.slots, H.nesc, H.ts_count);
    } else {
        die("package info: unknown package magic in %s", path.c_str());
    }
    const std::string man = pkg_manifest_path(path);
    std::printf("manifest: %s (%s)\n", man.c_str(), readable_file(man) ? "present" : "missing");
}
