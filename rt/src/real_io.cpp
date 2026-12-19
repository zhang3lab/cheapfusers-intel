// real_io.cpp -- .npy / .npz / safetensors readers (and an f32 .npy writer).
#include "real_io.h"

#include <zlib.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static void die_io(const char *what, const std::string &err) {
    std::fprintf(stderr, "real_io: %s: %s\n", what, err.c_str());
    std::abort();
}

// ===========================================================================
// minimal JSON (safetensors headers are flat; the index is list-of-strings)
// ===========================================================================
namespace json {

struct Val;
using Obj = std::vector<std::pair<std::string, Val>>;
using Arr = std::vector<Val>;

struct Val {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } t = NUL;
    bool b = false;
    double num = 0;
    std::string str;
    std::vector<Val> arr;
    std::vector<std::pair<std::string, Val>> obj;

    const Val *get(const char *k) const {
        if (t != OBJ) return nullptr;
        for (auto &kv : obj)
            if (kv.first == k) return &kv.second;
        return nullptr;
    }
};

struct Parser {
    const char *p = nullptr;
    const char *e = nullptr;
    std::string err;

    void ws() {
        while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p;
    }
    bool fail(const char *m) {
        if (err.empty()) err = m;
        return false;
    }
    bool str(std::string &out) {
        if (p >= e || *p != '"') return fail("expected string");
        ++p;
        out.clear();
        while (p < e) {
            char c = *p++;
            if (c == '"') return true;
            if (c != '\\') { out.push_back(c); continue; }
            if (p >= e) return fail("truncated escape");
            char x = *p++;
            switch (x) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (e - p < 4) return fail("truncated \\u");
                    unsigned v = 0;
                    for (int i = 0; i < 4; ++i) {
                        char h = p[i];
                        v <<= 4;
                        if (h >= '0' && h <= '9') v |= unsigned(h - '0');
                        else if (h >= 'a' && h <= 'f') v |= unsigned(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') v |= unsigned(h - 'A' + 10);
                        else return fail("bad \\u");
                    }
                    p += 4;
                    // only ASCII matters here
                    out.push_back(v < 0x80 ? char(v) : '?');
                    break;
                }
                default: return fail("bad escape");
            }
        }
        return fail("unterminated string");
    }
    bool value(Val &v, int depth = 0) {
        if (depth > 64) return fail("json too deep");
        ws();
        if (p >= e) return fail("eof");
        char c = *p;
        if (c == '{') {
            ++p;
            v.t = Val::OBJ;
            ws();
            if (p < e && *p == '}') { ++p; return true; }
            for (;;) {
                ws();
                std::string k;
                if (!str(k)) return false;
                ws();
                if (p >= e || *p != ':') return fail("expected :");
                ++p;
                v.obj.emplace_back(std::move(k), Val{});
                if (!value(v.obj.back().second, depth + 1)) return false;
                ws();
                if (p < e && *p == ',') { ++p; continue; }
                if (p < e && *p == '}') { ++p; return true; }
                return fail("expected , or }");
            }
        }
        if (c == '[') {
            ++p;
            v.t = Val::ARR;
            ws();
            if (p < e && *p == ']') { ++p; return true; }
            for (;;) {
                v.arr.emplace_back();
                if (!value(v.arr.back(), depth + 1)) return false;
                ws();
                if (p < e && *p == ',') { ++p; continue; }
                if (p < e && *p == ']') { ++p; return true; }
                return fail("expected , or ]");
            }
        }
        if (c == '"') { v.t = Val::STR; return str(v.str); }
        if (e - p >= 4 && !std::strncmp(p, "true", 4)) { p += 4; v.t = Val::BOOL; v.b = true; return true; }
        if (e - p >= 5 && !std::strncmp(p, "false", 5)) { p += 5; v.t = Val::BOOL; v.b = false; return true; }
        if (e - p >= 4 && !std::strncmp(p, "null", 4)) { p += 4; v.t = Val::NUL; return true; }
        {
            char *endp = nullptr;
            double d = std::strtod(p, &endp);
            if (endp == p) return fail("bad value");
            p = endp;
            v.t = Val::NUM;
            v.num = d;
            return true;
        }
    }
};

static bool parse(const char *s, size_t n, Val &out, std::string &err) {
    Parser P;
    P.p = s;
    P.e = s + n;
    if (!P.value(out)) {
        err = P.err.empty() ? "json error" : P.err;
        return false;
    }
    return true;
}

}  // namespace json

// ===========================================================================
// npy
// ===========================================================================
const char *np_dtype_name(NpDtype d) {
    switch (d) {
        case NpDtype::F32: return "f32";
        case NpDtype::F64: return "f64";
        case NpDtype::F16: return "f16";
        case NpDtype::BF16: return "bf16";
        case NpDtype::I64: return "i64";
        case NpDtype::U32: return "u32";
        case NpDtype::I32: return "i32";
        case NpDtype::I16: return "i16";
        case NpDtype::U16: return "u16";
        case NpDtype::U8: return "u8";
        case NpDtype::I8: return "i8";
        case NpDtype::BOOL: return "bool";
        default: return "?";
    }
}

size_t np_dtype_size(NpDtype d) {
    switch (d) {
        case NpDtype::F64: case NpDtype::I64: return 8;
        case NpDtype::F32: case NpDtype::U32: case NpDtype::I32: return 4;
        case NpDtype::F16: case NpDtype::BF16: case NpDtype::I16: case NpDtype::U16: return 2;
        case NpDtype::U8: case NpDtype::I8: case NpDtype::BOOL: return 1;
        default: return 0;
    }
}

size_t NpyArray::count() const {
    size_t n = 1;
    for (int64_t d : shape) n *= size_t(d);
    return n;
}

static void need(const NpyArray &a, NpDtype d, const char *who) {
    if (a.dtype != d)
        die_io(who, std::string("expected ") + np_dtype_name(d) + ", got " + np_dtype_name(a.dtype));
}
const float *NpyArray::f32() const { need(*this, NpDtype::F32, "f32()"); return (const float *)data.data(); }
const double *NpyArray::f64() const { need(*this, NpDtype::F64, "f64()"); return (const double *)data.data(); }
const int64_t *NpyArray::i64() const { need(*this, NpDtype::I64, "i64()"); return (const int64_t *)data.data(); }
const int32_t *NpyArray::i32() const { need(*this, NpDtype::I32, "i32()"); return (const int32_t *)data.data(); }
const uint16_t *NpyArray::u16() const { need(*this, NpDtype::U16, "u16()"); return (const uint16_t *)data.data(); }

// descr -> dtype.  Host is little endian; '>' descriptors are byte-swapped by
// the caller, which no fixture needs (all are '<').
static NpDtype dtype_from_descr(const std::string &d) {
    if (d == "<f4" || d == "=f4" || d == "f4") return NpDtype::F32;
    if (d == "<f8" || d == "=f8" || d == "f8") return NpDtype::F64;
    if (d == "<f2" || d == "=f2" || d == "f2") return NpDtype::F16;
    if (d == "<i8" || d == "=i8" || d == "i8") return NpDtype::I64;
    if (d == "<u4" || d == "=u4" || d == "u4") return NpDtype::U32;
    if (d == "<i4" || d == "=i4" || d == "i4") return NpDtype::I32;
    if (d == "<i2" || d == "=i2" || d == "i2") return NpDtype::I16;
    if (d == "<u2" || d == "=u2" || d == "u2") return NpDtype::U16;
    if (d == "<u1" || d == "|u1" || d == "u1") return NpDtype::U8;
    if (d == "<i1" || d == "|i1" || d == "i1") return NpDtype::I8;
    if (d == "|b1" || d == "b1" || d == "|i1") return NpDtype::BOOL;
    // bfloat16 arrays are not produced by numpy, but accept the spellings that
    // some writers use.
    if (d == "<V2" || d == "|V2") return NpDtype::BF16;
    return NpDtype::UNKNOWN;
}

bool npy_parse(const uint8_t *p, size_t n, NpyArray &out, std::string &err) {
    if (n < 10 || std::memcmp(p, "\x93NUMPY", 6)) {
        err = "bad npy magic";
        return false;
    }
    int major = p[6], minor = p[7];
    size_t hlen;
    size_t hoff;
    if (major == 1) {
        hlen = size_t(p[8]) | (size_t(p[9]) << 8);
        hoff = 10;
    } else if (major == 2 || major == 3) {
        if (n < 12) { err = "truncated npy"; return false; }
        hlen = size_t(p[8]) | (size_t(p[9]) << 8) | (size_t(p[10]) << 16) | (size_t(p[11]) << 24);
        hoff = 12;
    } else {
        err = "unsupported npy version " + std::to_string(major) + "." + std::to_string(minor);
        return false;
    }
    if (hoff + hlen > n) { err = "truncated npy header"; return false; }
    std::string hdr((const char *)p + hoff, hlen);

    // "{'descr': '<f4', 'fortran_order': False, 'shape': (58464, 96), }"
    auto find_field = [&](const char *key) -> size_t {
        std::string pat = std::string("'") + key + "'";
        size_t at = hdr.find(pat);
        if (at == std::string::npos) at = hdr.find(std::string("\"") + key + "\"");
        return at;
    };
    size_t at = find_field("descr");
    if (at == std::string::npos) { err = "npy: no descr"; return false; }
    size_t q = hdr.find('\'', at + 7);
    size_t q2 = hdr.find('\'', q + 1);
    if (q == std::string::npos || q2 == std::string::npos) { err = "npy: bad descr"; return false; }
    std::string descr = hdr.substr(q + 1, q2 - q - 1);
    NpDtype dt = dtype_from_descr(descr);
    if (dt == NpDtype::UNKNOWN) { err = "npy: unsupported descr " + descr; return false; }

    at = find_field("fortran_order");
    if (at == std::string::npos) { err = "npy: no fortran_order"; return false; }
    if (hdr.find("True", at) != std::string::npos && hdr.find("True", at) < at + 30) {
        err = "npy: fortran_order=True is not supported";
        return false;
    }

    at = find_field("shape");
    if (at == std::string::npos) { err = "npy: no shape"; return false; }
    size_t lp = hdr.find('(', at);
    size_t rp = hdr.find(')', lp);
    if (lp == std::string::npos || rp == std::string::npos) { err = "npy: bad shape"; return false; }
    std::vector<int64_t> shape;
    {
        const char *s = hdr.c_str() + lp + 1;
        const char *e = hdr.c_str() + rp;
        while (s < e) {
            while (s < e && (*s == ' ' || *s == ',')) ++s;
            if (s >= e) break;
            char *ep = nullptr;
            long long v = std::strtoll(s, &ep, 10);
            if (ep == s) { err = "npy: bad shape element"; return false; }
            shape.push_back((int64_t)v);
            s = ep;
        }
    }
    size_t cnt = 1;
    for (int64_t d : shape) {
        if (d < 0) { err = "npy: negative dim"; return false; }
        cnt *= size_t(d);
    }
    size_t bytes = cnt * np_dtype_size(dt);
    size_t off = hoff + hlen;
    if (off + bytes > n) {
        err = "npy: truncated data (" + std::to_string(off + bytes) + " > " + std::to_string(n) + ")";
        return false;
    }
    out.dtype = dt;
    out.shape = std::move(shape);
    out.data.assign(p + off, p + off + bytes);
    return true;
}

bool npy_read(const std::string &path, NpyArray &out, std::string &err) {
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path + ": " + std::strerror(errno); return false; }
    std::fseek(f, 0, SEEK_END);
    long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (n < 0) { std::fclose(f); err = "ftell failed"; return false; }
    std::vector<uint8_t> buf(static_cast<size_t>(n));
    bool ok = std::fread(buf.data(), 1, buf.size(), f) == buf.size();
    std::fclose(f);
    if (!ok) { err = "short read " + path; return false; }
    return npy_parse(buf.data(), buf.size(), out, err);
}

namespace {

bool npy_write_raw(const std::string &path, const void *data, const std::vector<int64_t> &shape,
        const char *descr, size_t esize, std::string &err) {
    std::string dict = std::string("{'descr': '") + descr + "', 'fortran_order': False, 'shape': (";
    for (size_t i = 0; i < shape.size(); ++i) {
        dict += std::to_string(shape[i]);
        if (i + 1 < shape.size()) dict += ", ";
    }
    if (shape.size() == 1) dict += ",";
    dict += "), }";
    // pad the header so the data starts on a 64-byte boundary
    size_t prefix = 10;   // magic(6) + version(2) + len(2)
    size_t unpadded = prefix + dict.size() + 1;
    size_t pad = (64 - (unpadded % 64)) % 64;
    std::string hdr = dict;
    hdr.append(1 + pad, ' ');
    hdr.back() = '\n';
    if (hdr.size() >= 65536) { err = "npy header too long"; return false; }
    FILE *f = std::fopen(path.c_str(), "wb");
    if (!f) { err = "cannot write " + path + ": " + std::strerror(errno); return false; }
    uint8_t pre[10] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0, 0, 0};
    size_t hl = hdr.size();
    pre[8] = uint8_t(hl & 0xff);
    pre[9] = uint8_t((hl >> 8) & 0xff);
    size_t cnt = 1;
    for (int64_t d : shape) cnt *= size_t(d);
    bool ok = std::fwrite(pre, 1, 10, f) == 10 && std::fwrite(hdr.data(), 1, hl, f) == hl &&
              std::fwrite(data, esize, cnt, f) == cnt;
    std::fclose(f);
    if (!ok) { err = "short write " + path; return false; }
    return true;
}

}  // namespace

bool npy_write_f32(const std::string &path, const float *data,
        const std::vector<int64_t> &shape, std::string &err) {
    return npy_write_raw(path, data, shape, "<f4", 4, err);
}

bool npy_write_u8(const std::string &path, const uint8_t *data,
        const std::vector<int64_t> &shape, std::string &err) {
    return npy_write_raw(path, data, shape, "|u1", 1, err);
}

bool npy_write_u32(const std::string &path, const uint32_t *data,
        const std::vector<int64_t> &shape, std::string &err) {
    return npy_write_raw(path, data, shape, "<u4", 4, err);
}

// ===========================================================================
// npz (zip with .npy members)
// ===========================================================================
namespace {

struct ZipEntry {
    std::string name;
    uint16_t method = 0;
    uint32_t csize = 0, usize = 0;
    size_t local = 0;
};

uint32_t rd32(const uint8_t *p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
uint16_t rd16(const uint8_t *p) { return uint16_t(uint16_t(p[0]) | (uint16_t(p[1]) << 8)); }

bool read_whole(const std::string &path, std::vector<uint8_t> &buf, std::string &err) {
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path; return false; }
    std::fseek(f, 0, SEEK_END);
    long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    buf.resize(n < 0 ? 0u : static_cast<size_t>(n));
    bool ok = std::fread(buf.data(), 1, buf.size(), f) == buf.size();
    std::fclose(f);
    if (!ok) { err = "short read " + path; return false; }
    return true;
}

bool zip_entries(const std::vector<uint8_t> &z, std::vector<ZipEntry> &out, std::string &err) {
    // end of central directory: scan backward over the (possibly empty) comment
    size_t eocd = std::string::npos;
    if (z.size() < 22) { err = "zip too short"; return false; }
    for (size_t i = z.size() - 22 + 1; i-- > 0;) {
        if (rd32(&z[i]) == 0x06054b50u) { eocd = i; break; }
        if (z.size() - i > 22 + 65535) break;
    }
    if (eocd == std::string::npos) { err = "zip: no EOCD"; return false; }
    uint16_t count = rd16(&z[eocd + 10]);
    uint32_t cdir = rd32(&z[eocd + 16]);
    size_t at = cdir;
    for (uint16_t i = 0; i < count; ++i) {
        if (at + 46 > z.size() || rd32(&z[at]) != 0x02014b50u) { err = "zip: bad central header"; return false; }
        ZipEntry e;
        e.method = rd16(&z[at + 10]);
        e.csize = rd32(&z[at + 20]);
        e.usize = rd32(&z[at + 24]);
        uint16_t nlen = rd16(&z[at + 28]), elen = rd16(&z[at + 30]), clen = rd16(&z[at + 32]);
        e.local = rd32(&z[at + 42]);
        e.name.assign((const char *)&z[at + 46], nlen);
        at += 46 + nlen + elen + clen;
        out.push_back(std::move(e));
    }
    return true;
}

}  // namespace

bool npz_list(const std::string &path, std::vector<std::string> &names, std::string &err) {
    std::vector<uint8_t> z;
    if (!read_whole(path, z, err)) return false;
    std::vector<ZipEntry> es;
    if (!zip_entries(z, es, err)) return false;
    names.clear();
    for (auto &e : es) names.push_back(e.name);
    return true;
}

bool npz_read(const std::string &path, const std::string &member, NpyArray &out, std::string &err) {
    std::vector<uint8_t> z;
    if (!read_whole(path, z, err)) return false;
    std::vector<ZipEntry> es;
    if (!zip_entries(z, es, err)) return false;
    const ZipEntry *hit = nullptr;
    for (auto &e : es)
        if (e.name == member) { hit = &e; break; }
    if (!hit) { err = "npz member not found: " + member; return false; }
    size_t at = hit->local;
    if (at + 30 > z.size() || rd32(&z[at]) != 0x04034b50u) { err = "zip: bad local header"; return false; }
    uint16_t nlen = rd16(&z[at + 26]), elen = rd16(&z[at + 28]);
    const uint8_t *src = &z[at + 30 + nlen + elen];
    if (size_t(src - z.data()) + hit->csize > z.size()) { err = "zip: truncated member"; return false; }
    if (hit->method == 0) {
        return npy_parse(src, hit->csize, out, err);
    }
    if (hit->method == 8) {
        std::vector<uint8_t> raw(hit->usize);
        z_stream s;
        std::memset(&s, 0, sizeof s);
        if (inflateInit2(&s, -MAX_WBITS) != Z_OK) { err = "zlib: init failed"; return false; }
        s.next_in = (Bytef *)src;
        s.avail_in = hit->csize;
        s.next_out = raw.data();
        s.avail_out = uint32_t(raw.size());
        int rc = inflate(&s, Z_FINISH);
        inflateEnd(&s);
        if (rc != Z_STREAM_END) { err = "zlib: inflate failed"; return false; }
        return npy_parse(raw.data(), raw.size(), out, err);
    }
    err = "npz: unsupported compression method " + std::to_string(hit->method);
    return false;
}

// ===========================================================================
// safetensors
// ===========================================================================
int64_t StTensor::cols() const {
    int64_t c = 1;
    for (size_t i = 1; i < shape.size(); ++i) c *= shape[i];
    return c;
}

bool SafeTensors::open(const std::string &path_, std::string &err) {
    close();
    const std::string &path = path_;
    this->path = path;
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { err = "cannot open " + path + ": " + std::strerror(errno); return false; }
    struct stat st;
    if (fstat(fd, &st)) { ::close(fd); err = "fstat failed"; return false; }
    map_bytes = size_t(st.st_size);
    map = mmap(nullptr, map_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (map == MAP_FAILED) { map = nullptr; err = "mmap failed " + path; return false; }
    const uint8_t *base = (const uint8_t *)map;
    if (map_bytes < 8) { err = "safetensors too short"; return false; }
    uint64_t hlen = 0;
    std::memcpy(&hlen, base, 8);
    if (hlen > map_bytes - 8) { err = "safetensors header too long"; return false; }
    json::Val root;
    if (!json::parse((const char *)base + 8, size_t(hlen), root, err)) return false;
    if (root.t != json::Val::OBJ) { err = "safetensors header is not an object"; return false; }
    const uint8_t *data = base + 8 + hlen;
    size_t data_bytes = map_bytes - 8 - size_t(hlen);
    for (auto &kv : root.obj) {
        if (kv.first == "__metadata__") continue;
        const json::Val &v = kv.second;
        const json::Val *dt = v.get("dtype");
        const json::Val *sh = v.get("shape");
        const json::Val *of = v.get("data_offsets");
        if (!dt || !sh || !of || of->arr.size() != 2) { err = "safetensors: bad entry " + kv.first; return false; }
        StTensor t;
        t.dtype = dt->str;
        for (auto &d : sh->arr) t.shape.push_back(int64_t(d.num));
        size_t b = size_t(of->arr[0].num), e = size_t(of->arr[1].num);
        if (e < b || e > data_bytes) { err = "safetensors: bad offsets for " + kv.first; return false; }
        t.data = data + b;
        t.nbytes = e - b;
        names.push_back(kv.first);
        tensors.push_back(std::move(t));
    }
    return true;
}

void SafeTensors::close() {
    if (map) munmap(map, map_bytes);
    map = nullptr;
    map_bytes = 0;
    names.clear();
    tensors.clear();
    path.clear();
}

// The mmap keeps the shard's pages in the page cache even after we stop reading
// them.  The real-input path reads the whole checkpoint once (encoder + prelude +
// the one-off AdaLN pass) and then never touches it again, while the run needs
// ~31 GiB for the reservoir and the rings - so drop it explicitly.
bool SafeTensors::read_into(const StTensor &t, void *dst) const {
    if (path.empty() || !map || !t.data) return false;
    const size_t off = size_t(t.data - (const uint8_t *)map);
    const size_t bytes = t.nbytes;
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    size_t done = 0;
    while (done < bytes) {
        const ssize_t n = ::pread(fd, (uint8_t *)dst + done, bytes - done, off_t(off + done));
        if (n <= 0) { ::close(fd); return false; }
        done += size_t(n);
    }
    ::close(fd);
    return true;
}

void SafeTensors::prefetch(const StTensor &t) const {
    if (path.empty() || !map || !t.data) return;
    const size_t off = size_t(t.data - (const uint8_t *)map);
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return;
    posix_fadvise(fd, off_t(off), off_t(t.nbytes), POSIX_FADV_WILLNEED);
    ::close(fd);
}

void SafeTensors::drop_page_cache() const {
    if (path.empty()) return;
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return;
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);
}

const StTensor *SafeTensors::find(const std::string &name) const {
    for (size_t i = 0; i < names.size(); ++i)
        if (names[i] == name) return &tensors[i];
    return nullptr;
}

bool StIndex::load(const std::string &path, std::string &err) {
    std::vector<uint8_t> buf;
    if (!read_whole(path, buf, err)) return false;
    json::Val root;
    if (!json::parse((const char *)buf.data(), buf.size(), root, err)) return false;
    const json::Val *wm = root.get("weight_map");
    if (!wm || wm->t != json::Val::OBJ) { err = "index.json: no weight_map"; return false; }
    map.clear();
    for (auto &kv : wm->obj) map.emplace_back(kv.first, kv.second.str);
    std::sort(map.begin(), map.end(), [](auto &a, auto &b) { return a.first < b.first; });
    return true;
}

std::string StIndex::shard_for(const std::string &name) const {
    for (auto &kv : map)
        if (kv.first == name) return kv.second;
    return {};
}

std::vector<std::string> StIndex::with_prefix(const std::string &prefix) const {
    std::vector<std::string> out;
    for (auto &kv : map)
        if (kv.first.compare(0, prefix.size(), prefix) == 0) out.push_back(kv.first);
    return out;
}

bool st_to_f32(const StTensor &t, std::vector<float> &out, std::string &err) {
    size_t n = size_t(t.rows()) * size_t(t.cols());
    out.resize(n);
    if (t.dtype == "F32") {
        std::memcpy(out.data(), t.data, n * 4);
        return true;
    }
    if (t.dtype == "BF16") {
        const uint16_t *p = (const uint16_t *)t.data;
        for (size_t i = 0; i < n; ++i) out[i] = st_bf16_to_f32(p[i]);
        return true;
    }
    if (t.dtype == "F16") {
        const uint16_t *p = (const uint16_t *)t.data;
        for (size_t i = 0; i < n; ++i) {
            uint32_t h = p[i];
            uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
            uint32_t b;
            if (e == 0) {
                // subnormal
                float f = float(m) * std::ldexp(1.0f, -24);
                out[i] = s ? -f : f;
                continue;
            }
            if (e == 31) {
                b = (s << 31) | 0x7F800000u | (m << 13);
            } else {
                b = (s << 31) | ((e - 15 + 127) << 23) | (m << 13);
            }
            float f;
            __builtin_memcpy(&f, &b, 4);
            out[i] = f;
        }
        return true;
    }
    err = "unsupported safetensors dtype " + t.dtype;
    return false;
}

bool st_to_bf16(const StTensor &t, std::vector<uint16_t> &out, std::string &err) {
    size_t n = size_t(t.rows()) * size_t(t.cols());
    out.resize(n);
    if (t.dtype == "BF16") {
        std::memcpy(out.data(), t.data, n * 2);
        return true;
    }
    if (t.dtype == "F32") {
        const float *p = (const float *)t.data;
        for (size_t i = 0; i < n; ++i) {
            uint32_t u;
            std::memcpy(&u, p + i, 4);
            out[i] = uint16_t(u >> 16);
        }
        return true;
    }
    std::vector<float> f;
    if (!st_to_f32(t, f, err)) return false;
    for (size_t i = 0; i < n; ++i) {
        uint32_t u;
        std::memcpy(&u, &f[i], 4);
        out[i] = uint16_t(u >> 16);
    }
    return true;
}
