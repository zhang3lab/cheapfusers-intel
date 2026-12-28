// qwen3vl_pkg.cpp -- Qwen3-VL cinfba escape-weight package (format v4).
#include "qwen3vl_pkg.h"

#include "cinfba/cinfba_schemeB.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace qwen3vl {

static constexpr char kQwenPkgMagic[8] = {'Q','W','E','N','3','V','L','P'};

QwenPkgLayout qwen_pkg_layout() {
    QwenPkgLayout L;
    L.patch_bytes = size_t(kVisionHidden) * kVisionPatchIn * 3 / 2;
    L.block_qkv_bytes = size_t(kVisionQkvOrig) * kVisionHidden * 3 / 2;
    L.block_proj_bytes = size_t(kVisionHidden) * kVisionHidden * 3 / 2;
    L.block_fc1_bytes = size_t(kVisionIntermediate) * kVisionHidden * 3 / 2;
    L.block_fc2_bytes = size_t(kVisionHidden) * kVisionIntermediate * 3 / 2;
    L.block_bytes = L.block_qkv_bytes + L.block_proj_bytes + L.block_fc1_bytes + L.block_fc2_bytes;
    L.merger_fc1_bytes = size_t(4 * kVisionHidden) * (4 * kVisionHidden) * 3 / 2;
    L.merger_fc2_bytes = size_t(kVisionOut) * (4 * kVisionHidden) * 3 / 2;
    L.merger_bytes = L.merger_fc1_bytes + L.merger_fc2_bytes;

    const size_t qkv_n = size_t(kTextHeads * kTextHeadDim + 2 * kTextKvHeads * kTextHeadDim);
    L.text_qkv_bytes = qkv_n * kTextHidden * 3 / 2;
    L.text_o_bytes = size_t(kTextHidden) * (kTextHeads * kTextHeadDim) * 3 / 2;
    L.text_gu_bytes = size_t(2 * kTextIntermediate) * kTextHidden * 3 / 2;
    L.text_down_bytes = size_t(kTextHidden) * kTextIntermediate * 3 / 2;
    L.text_layer_bytes = L.text_qkv_bytes + L.text_o_bytes + L.text_gu_bytes + L.text_down_bytes;
    L.embedding_bytes = size_t(kTextVocab) * kTextHidden * 3 / 2;
    return L;
}

size_t QwenPkgLayout::vision_block_stream_bytes(int role) const {
    switch (role) {
        case 0: return block_qkv_bytes;
        case 1: return block_proj_bytes;
        case 2: return block_fc1_bytes;
        case 3: return block_fc2_bytes;
        default: return 0;
    }
}

size_t QwenPkgLayout::vision_merger_stream_bytes(int role) const {
    switch (role) {
        case 0: return merger_fc1_bytes;
        case 1: return merger_fc2_bytes;
        default: return 0;
    }
}

size_t QwenPkgLayout::text_layer_stream_bytes(int role) const {
    switch (role) {
        case 0: return text_qkv_bytes;
        case 1: return text_o_bytes;
        case 2: return text_gu_bytes;
        case 3: return text_down_bytes;
        default: return 0;
    }
}

size_t QwenPkgLayout::stream_bytes_for_index(int index) const {
    if (index == 0) return patch_bytes;
    const int b0 = 1;
    const int b1 = b0 + kVisionLayers * 4;
    if (index >= b0 && index < b1) return vision_block_stream_bytes((index - b0) % 4);
    const int m0 = b1;
    const int m1 = m0 + (kVisionDeepstackCount + 1) * 2;
    if (index >= m0 && index < m1) return vision_merger_stream_bytes((index - m0) % 2);
    const int t0 = m1;
    const int t1 = t0 + kTextLayers * 4;
    if (index >= t0 && index < t1) return text_layer_stream_bytes((index - t0) % 4);
    if (index == embedding_index()) return embedding_bytes;
    return 0;
}

QwenPkg::QwenPkg() = default;

QwenPkg::~QwenPkg() { close(); }

void QwenPkg::close() {
    if (map_) ::munmap(map_, size_);
    map_ = nullptr;
    size_ = 0;
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
    path_.clear();
    std::memset(&h_, 0, sizeof h_);
    L_ = QwenPkgLayout{};
    table_ = nullptr;
}

bool QwenPkg::open(const std::string &path, std::string &err) {
    close();
    L_ = qwen_pkg_layout();
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "cannot open Qwen cinfba package: " + path;
        return false;
    }
    struct stat st;
    if (::fstat(fd, &st) != 0 || st.st_size < 0) {
        err = "cannot stat Qwen cinfba package: " + path;
        ::close(fd);
        return false;
    }
    const size_t size = size_t(st.st_size);
    if (size < sizeof(QwenPkgHeader)) {
        err = "Qwen package is too small: " + path;
        ::close(fd);
        return false;
    }
    void *map = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) {
        err = "cannot mmap Qwen cinfba package: " + path;
        ::close(fd);
        return false;
    }
    QwenPkgHeader h{};
    std::memcpy(&h, map, sizeof h);
    auto fail = [&](const std::string &m) {
        ::munmap(map, size);
        ::close(fd);
        err = m;
        return false;
    };
    if (std::memcmp(h.magic, kQwenPkgMagic, 8) != 0)
        return fail("Qwen package: bad magic in " + path);
    if (h.version != kQwenPkgVersion || h.header_bytes != kQwenPkgHeaderBytes)
        return fail("Qwen package: unsupported version/header size in " + path);
    if (h.text_layers != kTextLayers || h.vision_layers != kVisionLayers ||
        h.vision_mergers != kVisionDeepstackCount + 1)
        return fail("Qwen package: model geometry mismatch in " + path);
    if (h.patch_bytes != L_.patch_bytes || h.block_bytes != L_.block_bytes ||
        h.merger_bytes != L_.merger_bytes || h.text_layer_bytes != L_.text_layer_bytes ||
        h.embedding_bytes != L_.embedding_bytes)
        return fail("Qwen package: fixed stream sizes do not match this runtime in " + path);
    for (int i = 0; i < 6; ++i)
        if (h.h_vision[i] < 0 || h.h_vision[i] > 63)
            return fail("Qwen package: invalid vision H in " + path);
    for (int i = 0; i < 4; ++i)
        if (h.h_text[i] < 0 || h.h_text[i] > 63)
            return fail("Qwen package: invalid text H in " + path);
    if (h.h_embedding < 0 || h.h_embedding > 63)
        return fail("Qwen package: invalid embedding H in " + path);
    for (int l = 0; l < kTextLayers; ++l)
        for (int i = 0; i < 4; ++i)
            if (h.h_text_layer[l][i] > 63)
                return fail("Qwen package: invalid per-layer text H in " + path);
    if (h.table_entry_size != sizeof(QwenPkgTensor) ||
        h.table_entries != L_.tensor_count() ||
        h.table_bytes != uint64_t(h.table_entries) * sizeof(QwenPkgTensor))
        return fail("Qwen package: tensor table header mismatch in " + path);
    if (h.table_offset % 16 != 0)
        return fail("Qwen package: unaligned tensor table in " + path);
    if (size != h.table_offset + h.table_bytes)
        return fail("Qwen package: file size does not match header in " + path);
    if (h.table_offset < h.header_bytes + h.payload_bytes ||
        h.table_offset - (h.header_bytes + h.payload_bytes) >= 16)
        return fail("Qwen package: payload/table layout mismatch in " + path);

    const QwenPkgTensor *tab =
        reinterpret_cast<const QwenPkgTensor *>(static_cast<const uint8_t *>(map) + h.table_offset);
    size_t end = h.header_bytes;
    uint64_t vision = 0, text = 0;
    const size_t text_start = size_t(L_.text_layer_index(0, 0));
    for (uint32_t i = 0; i < h.table_entries; ++i) {
        const QwenPkgTensor &t = tab[i];
        const size_t expect = L_.stream_bytes_for_index(int(i));
        if (!expect || t.stream_bytes != expect)
            return fail("Qwen package: tensor " + std::to_string(i) +
                        " has an unexpected stream size in " + path);
        if (t.offset != end)
            return fail("Qwen package: tensor " + std::to_string(i) +
                        " is not contiguous in " + path);
        if (t.escval_bytes % 16 != 0)
            return fail("Qwen package: tensor " + std::to_string(i) +
                        " has an unaligned escape sidecar in " + path);
        const uint64_t total = uint64_t(t.stream_bytes) + t.escval_bytes;
        if (t.offset + total > h.table_offset)
            return fail("Qwen package: tensor " + std::to_string(i) +
                        " exceeds the payload in " + path);
        end = size_t(t.offset + total);
        if (i < text_start) vision += total;
        else text += total;
    }
    if (h.payload_bytes != uint64_t(end - h.header_bytes) ||
        h.vision_bytes != vision || h.text_bytes != text)
        return fail("Qwen package: payload totals do not match the tensor table in " + path);

    fd_ = fd;
    map_ = map;
    size_ = size;
    h_ = h;
    L_ = qwen_pkg_layout();
    table_ = tab;
    path_ = path;
    return true;
}

const QwenPkgTensor &QwenPkg::tensor(int index) const {
    static const QwenPkgTensor zero{};
    if (!table_ || index < 0 || uint32_t(index) >= h_.table_entries) return zero;
    return table_[index];
}

const uint8_t *QwenPkg::tensor_stream(int index) const {
    if (!map_ || !table_ || index < 0 || uint32_t(index) >= h_.table_entries) return nullptr;
    return reinterpret_cast<const uint8_t *>(map_) + table_[index].offset;
}

size_t QwenPkg::tensor_bytes(int index) const {
    if (!table_ || index < 0 || uint32_t(index) >= h_.table_entries) return 0;
    return size_t(table_[index].stream_bytes) + table_[index].escval_bytes;
}

const uint8_t *QwenPkg::vision_patch() const { return tensor_stream(0); }
size_t QwenPkg::vision_patch_bytes() const { return tensor_bytes(0); }

const uint8_t *QwenPkg::vision_block(int layer, int role) const {
    if (layer < 0 || layer >= kVisionLayers || role < 0 || role > 3) return nullptr;
    return tensor_stream(L_.vision_block_index(layer, role));
}
size_t QwenPkg::vision_block_bytes(int layer, int role) const {
    if (layer < 0 || layer >= kVisionLayers || role < 0 || role > 3) return 0;
    return tensor_bytes(L_.vision_block_index(layer, role));
}

const uint8_t *QwenPkg::vision_merger(int which, int role) const {
    if (which < 0 || which > kVisionDeepstackCount || role < 0 || role > 1) return nullptr;
    return tensor_stream(L_.vision_merger_index(which, role));
}
size_t QwenPkg::vision_merger_bytes(int which, int role) const {
    if (which < 0 || which > kVisionDeepstackCount || role < 0 || role > 1) return 0;
    return tensor_bytes(L_.vision_merger_index(which, role));
}

const uint8_t *QwenPkg::text_layer(int layer, int role) const {
    if (layer < 0 || layer >= kTextLayers || role < 0 || role > 3) return nullptr;
    return tensor_stream(L_.text_layer_index(layer, role));
}
size_t QwenPkg::text_layer_bytes(int layer, int role) const {
    if (layer < 0 || layer >= kTextLayers || role < 0 || role > 3) return 0;
    return tensor_bytes(L_.text_layer_index(layer, role));
}

const uint8_t *QwenPkg::embedding_stream() const {
    return tensor_stream(L_.embedding_index());
}

size_t QwenPkg::embedding_stream_bytes() const {
    const QwenPkgTensor &t = tensor(L_.embedding_index());
    return size_t(t.stream_bytes);
}

const uint8_t *QwenPkg::embedding_escval() const {
    const QwenPkgTensor &t = tensor(L_.embedding_index());
    const uint8_t *stream = embedding_stream();
    if (!stream || t.escval_bytes == 0) return nullptr;
    return stream + t.stream_bytes;
}

size_t QwenPkg::embedding_escval_bytes() const {
    return size_t(tensor(L_.embedding_index()).escval_bytes);
}

int QwenPkg::h_embedding() const { return h_.h_embedding; }

bool QwenPkg::embedding_row(int row, uint16_t *out, std::string &err) const {
    if (!map_ || !table_) {
        err = "embedding_row: package is not open";
        return false;
    }
    if (row < 0 || row >= kTextVocab) {
        err = "embedding_row: token id out of range";
        return false;
    }
    const int K = kTextHidden;
    const QwenPkgTensor &t = tensor(L_.embedding_index());
    const uint8_t *stream = embedding_stream();
    const uint8_t *esc = embedding_escval();
    if (!stream || t.stream_bytes != L_.embedding_bytes) {
        err = "embedding_row: package has no embedding stream";
        return false;
    }
    const int n0 = row & ~3;
    const int rr = row - n0;
    const int Hv[4] = {h_.h_embedding, h_.h_embedding, h_.h_embedding, h_.h_embedding};
    for (int p = 0; p < K / 2; ++p) {
        const size_t off = cinfbaB::recordFieldOffset(n0, 2 * p, K, 0);
        if (off + 2 * cinfbaB::kFieldBytes + 4 > t.stream_bytes) {
            err = "embedding_row: record offset out of range";
            return false;
        }
        uint32_t lox, loy, code;
        std::memcpy(&lox, stream + off, 4);
        std::memcpy(&loy, stream + off + cinfbaB::kFieldBytes, 4);
        std::memcpy(&code, stream + off + 2 * cinfbaB::kFieldBytes, 4);
        if (code == 0xFFFFFFFFu) {
            const uint64_t gidx = lox;
            if (!esc || gidx * 16 + 16 > t.escval_bytes) {
                err = "embedding_row: escape sidecar index out of range";
                return false;
            }
            std::memcpy(out + 2 * p, esc + gidx * 16 + rr * 4, 4);
        } else {
            uint8_t rec[cinfbaB::kRecordBytes];
            std::memcpy(rec, &lox, 4);
            std::memcpy(rec + 4, &loy, 4);
            std::memcpy(rec + 8, &code, 4);
            uint32_t dec[4];
            cinfbaB::decodeRecord(rec, Hv, dec);
            std::memcpy(out + 2 * p, &dec[rr], 4);
        }
    }
    return true;
}

int QwenPkg::h_vision(int role) const {
    return role >= 0 && role < 6 ? h_.h_vision[role] : 0;
}

int QwenPkg::h_text(int role) const {
    return role >= 0 && role < 4 ? h_.h_text[role] : 0;
}

int QwenPkg::h_text_layer(int layer, int role) const {
    return layer >= 0 && layer < kTextLayers && role >= 0 && role < 4
               ? int(h_.h_text_layer[layer][role])
               : 0;
}

bool QwenPkg::verify(Ckpt &ck, std::string &err) const {
    const uint64_t sig = qwen_model_signature(ck);
    if (sig != h_.model_sig) {
        char a[32], b[32];
        std::snprintf(a, sizeof a, "0x%016llx", (unsigned long long)h_.model_sig);
        std::snprintf(b, sizeof b, "0x%016llx", (unsigned long long)sig);
        err = std::string("Qwen package/checkpoint mismatch: package ") + a +
              ", checkpoint " + b;
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// builder
// ---------------------------------------------------------------------------
namespace {

struct ScanRange {
    int mn = 1 << 30;
    int mx = -1;
    void add(int a, int b) {
        if (b < 0) return;
        mn = std::min(mn, a);
        mx = std::max(mx, b);
    }
    void merge(const ScanRange &o) {
        if (o.mx >= 0) {
            mn = std::min(mn, o.mn);
            mx = std::max(mx, o.mx);
        }
    }
    int h() const { return mx < 0 ? 0 : qwen_cinfba_choose_h(mn, mx); }
};

static std::string json_quote(const std::string &s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default: o += c; break;
        }
    }
    o += "\"";
    return o;
}

static bool scan_one(Ckpt &ck, const std::string &name, ScanRange &r,
                     std::vector<uint16_t> &buf, std::string &err) {
    if (!get_bf16(ck, name, buf, err)) return false;
    int a = 0, b = 0;
    qwen_cinfba_scan(buf.data(), buf.size(), a, b);
    r.add(a, b);
    return true;
}

static bool check_elems(const std::vector<uint16_t> &w, size_t n, const std::string &name,
                        std::string &err) {
    if (w.size() != n) {
        err = name + ": got " + std::to_string(w.size()) + " elements, expected " +
              std::to_string(n);
        return false;
    }
    return true;
}

} // namespace

bool qwen_pkg_build(const std::string &ckpt_dir, const std::string &out_path,
                    int jobs, bool quiet, std::string &err) {
    Ckpt ck;
    if (!ck.open(ckpt_dir, err)) return false;
    const uint64_t sig = qwen_model_signature(ck);
    const QwenPkgLayout L = qwen_pkg_layout();
    auto say = [&](const char *fmt, auto &&...args) {
        if (!quiet) {
            std::printf(fmt, args...);
            std::fflush(stdout);
        }
    };

    // 1. exponent scan (H selection)
    say("qwen-pkg: scanning %s (50 text layers + 27 vision blocks + embedding)\n",
        ckpt_dir.c_str());
    ScanRange vr[6], tr[4], er;
    ScanRange tr_layer[kTextLayers][4];
    std::vector<uint16_t> scan_buf;
    for (int l = 0; l < kTextLayers; ++l) {
        const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
        const char *qkv[3] = {"self_attn.q_proj.weight", "self_attn.k_proj.weight",
                              "self_attn.v_proj.weight"};
        for (int i = 0; i < 3; ++i)
            if (!scan_one(ck, p + qkv[i], tr_layer[l][0], scan_buf, err)) return false;
        if (!scan_one(ck, p + "self_attn.o_proj.weight", tr_layer[l][1], scan_buf, err))
            return false;
        if (!scan_one(ck, p + "mlp.gate_proj.weight", tr_layer[l][2], scan_buf, err))
            return false;
        if (!scan_one(ck, p + "mlp.up_proj.weight", tr_layer[l][2], scan_buf, err)) return false;
        if (!scan_one(ck, p + "mlp.down_proj.weight", tr_layer[l][3], scan_buf, err)) return false;
        for (int r = 0; r < 4; ++r) tr[r].merge(tr_layer[l][r]);
        if (!quiet && (l % 5 == 4)) say("qwen-pkg: scan text %d/50\n", l + 1);
    }
    if (!scan_one(ck, "model.visual.patch_embed.proj.weight", vr[0], scan_buf, err)) return false;
    for (int l = 0; l < kVisionLayers; ++l) {
        const std::string p = "model.visual.blocks." + std::to_string(l) + ".";
        if (!scan_one(ck, p + "attn.qkv.weight", vr[1], scan_buf, err)) return false;
        if (!scan_one(ck, p + "attn.proj.weight", vr[2], scan_buf, err)) return false;
        if (!scan_one(ck, p + "mlp.linear_fc1.weight", vr[3], scan_buf, err)) return false;
        if (!scan_one(ck, p + "mlp.linear_fc2.weight", vr[4], scan_buf, err)) return false;
    }
    const char *mpre[4] = {"model.visual.merger.", "model.visual.deepstack_merger_list.0.",
                           "model.visual.deepstack_merger_list.1.",
                           "model.visual.deepstack_merger_list.2."};
    for (int i = 0; i < 4; ++i) {
        if (!scan_one(ck, std::string(mpre[i]) + "linear_fc1.weight", vr[5], scan_buf, err))
            return false;
        if (!scan_one(ck, std::string(mpre[i]) + "linear_fc2.weight", vr[5], scan_buf, err))
            return false;
    }
    int32_t h_vision[6], h_text_global[4];
    int h_text_layer[kTextLayers][4];
    for (int i = 0; i < 6; ++i) h_vision[i] = vr[i].h();
    if (!scan_one(ck, "model.language_model.embed_tokens.weight", er, scan_buf, err))
        return false;
    for (int i = 0; i < 4; ++i) h_text_global[i] = tr[i].h();
    for (int l = 0; l < kTextLayers; ++l)
        for (int i = 0; i < 4; ++i) h_text_layer[l][i] = tr_layer[l][i].h();
    const int h_embedding = er.h();
    int hlo[4], hhi[4];
    for (int i = 0; i < 4; ++i) {
        hlo[i] = 99;
        hhi[i] = -1;
        for (int l = 0; l < kTextLayers; ++l) {
            hlo[i] = std::min(hlo[i], h_text_layer[l][i]);
            hhi[i] = std::max(hhi[i], h_text_layer[l][i]);
        }
    }
    say("qwen-pkg: H vision [patch %d, qkv %d, proj %d, fc1 %d, fc2 %d, merger %d]\n",
        h_vision[0], h_vision[1], h_vision[2], h_vision[3], h_vision[4], h_vision[5]);
    say("qwen-pkg: H text global [qkv %d, o %d, gate_up %d, down %d]\n",
        h_text_global[0], h_text_global[1], h_text_global[2], h_text_global[3]);
    say("qwen-pkg: H text per-layer qkv %d..%d, o %d..%d, gate_up %d..%d, down %d..%d\n",
        hlo[0], hhi[0], hlo[1], hhi[1], hlo[2], hhi[2], hlo[3], hhi[3]);
    say("qwen-pkg: H embedding %d\n", h_embedding);

    // 2. open the output and write a placeholder header
    const std::filesystem::path outp(out_path);
    if (!outp.parent_path().empty()) {
        std::error_code ec;
        std::filesystem::create_directories(outp.parent_path(), ec);
        if (ec) {
            err = "cannot create package directory " + outp.parent_path().string() + ": " +
                  ec.message();
            return false;
        }
    }
    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        err = "cannot open output package: " + out_path;
        return false;
    }
    std::vector<char> zero(kQwenPkgHeaderBytes, 0);
    ofs.write(zero.data(), zero.size());
    if (!ofs) {
        err = "cannot write package header placeholder: " + out_path;
        return false;
    }

    std::vector<QwenPkgTensor> table;
    table.reserve(L.tensor_count());
    uint64_t file_pos = kQwenPkgHeaderBytes;
    uint64_t vision_stream_bytes = 0, text_stream_bytes = 0;
    uint64_t vision_esc_bytes = 0, text_esc_bytes = 0;
    uint64_t total_values = 0, total_escaped = 0;
    uint64_t embedding_esc_bytes = 0;

    auto write_blob = [&](const char *what, const std::vector<uint8_t> &stream,
                          const std::vector<uint8_t> &esc, bool is_vision) -> bool {
        if (stream.size() > uint32_t(-1) || esc.size() > uint32_t(-1)) {
            err = std::string(what) + ": blob too large for the package table";
            return false;
        }
        const uint64_t off = file_pos;
        ofs.write(reinterpret_cast<const char *>(stream.data()), std::streamsize(stream.size()));
        if (!esc.empty())
            ofs.write(reinterpret_cast<const char *>(esc.data()), std::streamsize(esc.size()));
        if (!ofs) {
            err = std::string("cannot write blob ") + what;
            return false;
        }
        table.push_back(QwenPkgTensor{off, uint32_t(stream.size()), uint32_t(esc.size())});
        file_pos += stream.size() + esc.size();
        if (is_vision) {
            vision_stream_bytes += stream.size();
            vision_esc_bytes += esc.size();
        } else {
            text_stream_bytes += stream.size();
            text_esc_bytes += esc.size();
        }
        return true;
    };

    auto encode_escape = [&](std::vector<uint8_t> &stream, std::vector<uint8_t> &esc,
                             uint32_t &esc_count, const std::vector<uint16_t> &w,
                             int n_off, int n_rows, int n_total, int K, int H,
                             const char *what) -> bool {
        QwenCinfbaStats st;
        std::string e;
        if (!qwen_cinfba_encode_escape(stream.data(), esc, esc_count, w.data(), n_off,
                                       n_rows, n_total, K, H, jobs, st, e)) {
            err = std::string(what) + ": " + e;
            return false;
        }
        if (st.clamped_low || st.clamped_high) {
            err = std::string(what) + ": escape encoder clamped a value";
            return false;
        }
        total_values += st.values;
        total_escaped += st.escaped_records;
        return true;
    };

    // 3. vision: patch, original-layout blocks, mergers
    {
        std::vector<uint16_t> w;
        if (!get_bf16(ck, "model.visual.patch_embed.proj.weight", w, err)) return false;
        if (!check_elems(w, size_t(kVisionHidden) * kVisionPatchIn,
                         "vision patch_embed.weight", err)) return false;
        std::vector<uint8_t> stream(L.patch_bytes), esc;
        uint32_t esc_count = 0;
        if (!encode_escape(stream, esc, esc_count, w, 0, kVisionHidden, kVisionHidden,
                           kVisionPatchIn, h_vision[0], "vision patch_embed.weight"))
            return false;
        if (!write_blob("vision patch_embed.weight", stream, esc, true)) return false;
        say("qwen-pkg: encoded vision patch (%.1f MB stream, %.1f MB sidecar)\n",
            double(stream.size()) / 1e6, double(esc.size()) / 1e6);
    }
    for (int l = 0; l < kVisionLayers; ++l) {
        const std::string p = "model.visual.blocks." + std::to_string(l) + ".";
        std::vector<uint16_t> w;
        {
            if (!get_bf16(ck, p + "attn.qkv.weight", w, err)) return false;
            if (!check_elems(w, size_t(kVisionQkvOrig) * kVisionHidden,
                             p + "attn.qkv.weight", err)) return false;
            std::vector<uint8_t> stream(L.block_qkv_bytes), esc;
            uint32_t esc_count = 0;
            if (!encode_escape(stream, esc, esc_count, w, 0, kVisionQkvOrig, kVisionQkvOrig,
                               kVisionHidden, h_vision[1], "vision block qkv")) return false;
            if (!write_blob("vision block qkv", stream, esc, true)) return false;
        }
        const char *names[3] = {"attn.proj.weight", "mlp.linear_fc1.weight",
                                "mlp.linear_fc2.weight"};
        for (int role = 1; role <= 3; ++role) {
            const int N = role == 1 ? kVisionHidden
                                    : (role == 2 ? kVisionIntermediate : kVisionHidden);
            const int K = role == 1 ? kVisionHidden
                                    : (role == 2 ? kVisionHidden : kVisionIntermediate);
            const size_t bytes = L.vision_block_stream_bytes(role);
            if (!get_bf16(ck, p + names[role - 1], w, err)) return false;
            if (!check_elems(w, size_t(N) * K, p + names[role - 1], err)) return false;
            std::vector<uint8_t> stream(bytes), esc;
            uint32_t esc_count = 0;
            if (!encode_escape(stream, esc, esc_count, w, 0, N, N, K, h_vision[2 + role - 1],
                               names[role - 1])) return false;
            if (!write_blob(names[role - 1], stream, esc, true)) return false;
        }
        if (!quiet && (l % 5 == 4)) say("qwen-pkg: encode vision block %d/27\n", l + 1);
    }
    for (int which = 0; which < 4; ++which) {
        const std::string p = mpre[which];
        std::vector<uint16_t> w;
        if (!get_bf16(ck, p + "linear_fc1.weight", w, err)) return false;
        if (!check_elems(w, size_t(4 * kVisionHidden) * (4 * kVisionHidden),
                         p + "linear_fc1.weight", err)) return false;
        {
            std::vector<uint8_t> stream(L.merger_fc1_bytes), esc;
            uint32_t esc_count = 0;
            if (!encode_escape(stream, esc, esc_count, w, 0, 4 * kVisionHidden,
                               4 * kVisionHidden, 4 * kVisionHidden, h_vision[5],
                               "vision merger fc1")) return false;
            if (!write_blob("vision merger fc1", stream, esc, true)) return false;
        }
        if (!get_bf16(ck, p + "linear_fc2.weight", w, err)) return false;
        if (!check_elems(w, size_t(kVisionOut) * (4 * kVisionHidden),
                         p + "linear_fc2.weight", err)) return false;
        {
            std::vector<uint8_t> stream(L.merger_fc2_bytes), esc;
            uint32_t esc_count = 0;
            if (!encode_escape(stream, esc, esc_count, w, 0, kVisionOut, kVisionOut,
                               4 * kVisionHidden, h_vision[5], "vision merger fc2"))
                return false;
            if (!write_blob("vision merger fc2", stream, esc, true)) return false;
        }
    }
    say("qwen-pkg: encoded vision (%.1f MB stream, %.1f MB sidecar)\n",
        double(vision_stream_bytes) / 1e6, double(vision_esc_bytes) / 1e6);

    // 4. text layers
    for (int l = 0; l < kTextLayers; ++l) {
        const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
        {
            const int Nq = kTextHeads * kTextHeadDim;
            const int Nk = kTextKvHeads * kTextHeadDim;
            const int Ntot = Nq + 2 * Nk;
            std::vector<uint8_t> stream(L.text_qkv_bytes), esc;
            uint32_t esc_count = 0;
            std::vector<uint16_t> w;
            const char *names[3] = {"self_attn.q_proj.weight", "self_attn.k_proj.weight",
                                    "self_attn.v_proj.weight"};
            const int offs[3] = {0, Nq, Nq + Nk};
            const int rows[3] = {Nq, Nk, Nk};
            for (int i = 0; i < 3; ++i) {
                if (!get_bf16(ck, p + names[i], w, err)) return false;
                if (!check_elems(w, size_t(rows[i]) * kTextHidden, p + names[i], err))
                    return false;
                if (!encode_escape(stream, esc, esc_count, w, offs[i], rows[i], Ntot,
                                   kTextHidden, h_text_layer[l][0], "text qkv"))
                    return false;
            }
            if (!write_blob("text qkv", stream, esc, false)) return false;
        }
        {
            std::vector<uint16_t> w;
            if (!get_bf16(ck, p + "self_attn.o_proj.weight", w, err)) return false;
            if (!check_elems(w, size_t(kTextHidden) * (kTextHeads * kTextHeadDim),
                             p + "self_attn.o_proj.weight", err)) return false;
            std::vector<uint8_t> stream(L.text_o_bytes), esc;
            uint32_t esc_count = 0;
            if (!encode_escape(stream, esc, esc_count, w, 0, kTextHidden, kTextHidden,
                               kTextHeads * kTextHeadDim, h_text_layer[l][1], "text o"))
                return false;
            if (!write_blob("text o", stream, esc, false)) return false;
        }
        {
            const int Ntot = 2 * kTextIntermediate;
            std::vector<uint8_t> stream(L.text_gu_bytes), esc;
            uint32_t esc_count = 0;
            std::vector<uint16_t> w;
            const char *names[2] = {"mlp.gate_proj.weight", "mlp.up_proj.weight"};
            for (int i = 0; i < 2; ++i) {
                if (!get_bf16(ck, p + names[i], w, err)) return false;
                if (!check_elems(w, size_t(kTextIntermediate) * kTextHidden, p + names[i], err))
                    return false;
                if (!encode_escape(stream, esc, esc_count, w, i * kTextIntermediate,
                                   kTextIntermediate, Ntot, kTextHidden, h_text_layer[l][2],
                                   "text gate_up")) return false;
            }
            if (!write_blob("text gate_up", stream, esc, false)) return false;
        }
        {
            std::vector<uint16_t> w;
            if (!get_bf16(ck, p + "mlp.down_proj.weight", w, err)) return false;
            if (!check_elems(w, size_t(kTextHidden) * kTextIntermediate,
                             p + "mlp.down_proj.weight", err)) return false;
            std::vector<uint8_t> stream(L.text_down_bytes), esc;
            uint32_t esc_count = 0;
            if (!encode_escape(stream, esc, esc_count, w, 0, kTextHidden, kTextHidden,
                               kTextIntermediate, h_text_layer[l][3], "text down"))
                return false;
            if (!write_blob("text down", stream, esc, false)) return false;
        }
        if (!quiet && (l % 5 == 4)) say("qwen-pkg: encode text %d/50\n", l + 1);
    }
    say("qwen-pkg: encoded text (%.1f MB stream, %.1f MB sidecar)\n",
        double(text_stream_bytes) / 1e6, double(text_esc_bytes) / 1e6);
    {
        std::vector<uint16_t> w;
        if (!get_bf16(ck, "model.language_model.embed_tokens.weight", w, err)) return false;
        if (!check_elems(w, size_t(kTextVocab) * kTextHidden,
                         "model.language_model.embed_tokens.weight", err))
            return false;
        std::vector<uint8_t> stream(L.embedding_bytes), esc;
        uint32_t esc_count = 0;
        if (!encode_escape(stream, esc, esc_count, w, 0, kTextVocab, kTextVocab,
                           kTextHidden, h_embedding, "text embedding"))
            return false;
        embedding_esc_bytes = esc.size();
        if (!write_blob("text embedding", stream, esc, false)) return false;
        say("qwen-pkg: encoded embedding (%.1f MB stream, %.1f MB sidecar)\n",
            double(stream.size()) / 1e6, double(esc.size()) / 1e6);
    }

    if (table.size() != L.tensor_count()) {
        err = "package table has " + std::to_string(table.size()) + " entries, expected " +
              std::to_string(L.tensor_count());
        return false;
    }
    if (total_escaped != (vision_esc_bytes + text_esc_bytes) / 16) {
        err = "escape sidecar/stat mismatch";
        return false;
    }
    const uint64_t payload_bytes = file_pos - kQwenPkgHeaderBytes;
    while (file_pos % 16) {
        const char z = 0;
        ofs.write(&z, 1);
        ++file_pos;
    }
    const uint64_t table_offset = file_pos;
    const uint64_t table_bytes = uint64_t(table.size()) * sizeof(QwenPkgTensor);
    ofs.write(reinterpret_cast<const char *>(table.data()), std::streamsize(table_bytes));
    if (!ofs) {
        err = "cannot write tensor table to " + out_path;
        return false;
    }
    file_pos += table_bytes;

    QwenPkgHeader h{};
    std::memcpy(h.magic, kQwenPkgMagic, 8);
    h.version = kQwenPkgVersion;
    h.header_bytes = kQwenPkgHeaderBytes;
    h.text_layers = kTextLayers;
    h.vision_layers = kVisionLayers;
    h.vision_mergers = kVisionDeepstackCount + 1;
    for (int i = 0; i < 6; ++i) h.h_vision[i] = h_vision[i];
    for (int i = 0; i < 4; ++i) h.h_text[i] = h_text_global[i];
    for (int l = 0; l < kTextLayers; ++l)
        for (int i = 0; i < 4; ++i) h.h_text_layer[l][i] = uint8_t(h_text_layer[l][i]);
    h.embedding_bytes = L.embedding_bytes;
    h.h_embedding = h_embedding;
    h.model_sig = sig;
    h.payload_bytes = payload_bytes;
    h.vision_bytes = vision_stream_bytes + vision_esc_bytes;
    h.text_bytes = text_stream_bytes + text_esc_bytes;
    h.patch_bytes = L.patch_bytes;
    h.block_bytes = L.block_bytes;
    h.merger_bytes = L.merger_bytes;
    h.text_layer_bytes = L.text_layer_bytes;
    h.table_offset = table_offset;
    h.table_bytes = table_bytes;
    h.table_entries = uint32_t(table.size());
    h.table_entry_size = uint32_t(sizeof(QwenPkgTensor));
    std::memset(zero.data(), 0, zero.size());
    std::memcpy(zero.data(), &h, sizeof h);
    ofs.seekp(0);
    ofs.write(zero.data(), zero.size());
    if (!ofs) {
        err = "cannot rewrite package header: " + out_path;
        return false;
    }
    ofs.close();
    if (!ofs) {
        err = "cannot close package: " + out_path;
        return false;
    }

    std::time_t now = std::time(nullptr);
    struct tm tmv;
    gmtime_r(&now, &tmv);
    char when[64];
    std::strftime(when, sizeof when, "%Y-%m-%dT%H:%M:%SZ", &tmv);
    const std::string man = out_path + ".manifest.json";
    std::ofstream mf(man, std::ios::binary | std::ios::trunc);
    if (mf) {
        mf << "{\n";
        mf << "  \"schema\": \"qwen3vl.pkg.manifest.v1\",\n";
        mf << "  \"kind\": \"weight\",\n";
        mf << "  \"path\": " << json_quote(out_path) << ",\n";
        mf << "  \"bytes\": " << file_pos << ",\n";
        mf << "  \"header_bytes\": " << kQwenPkgHeaderBytes << ",\n";
        mf << "  \"payload_bytes\": " << payload_bytes << ",\n";
        mf << "  \"text_layers\": " << kTextLayers << ",\n";
        mf << "  \"vision_layers\": " << kVisionLayers << ",\n";
        mf << "  \"vision_mergers\": " << (kVisionDeepstackCount + 1) << ",\n";
        mf << "  \"model\": {\"dir\": " << json_quote(ckpt_dir)
           << ", \"signature\": \"0x" << std::hex << sig << std::dec << "\"},\n";
        mf << "  \"h_vision\": {\"patch\": " << h_vision[0] << ", \"qkv\": " << h_vision[1]
           << ", \"proj\": " << h_vision[2] << ", \"fc1\": " << h_vision[3]
           << ", \"fc2\": " << h_vision[4] << ", \"merger\": " << h_vision[5] << "},\n";
        mf << "  \"h_text\": {\"qkv\": " << h_text_global[0] << ", \"o\": " << h_text_global[1]
           << ", \"gate_up\": " << h_text_global[2] << ", \"down\": " << h_text_global[3]
           << "},\n";
        mf << "  \"h_embedding\": " << h_embedding << ",\n";
        mf << "  \"h_text_layers\": [";
        for (int l = 0; l < kTextLayers; ++l) {
            if (l) mf << ", ";
            mf << "[" << h_text_layer[l][0] << ", " << h_text_layer[l][1] << ", "
               << h_text_layer[l][2] << ", " << h_text_layer[l][3] << "]";
        }
        mf << "],\n";
        mf << "  \"escape\": {\"escaped_records\": " << (total_escaped) << ", \"sidecar_bytes\": "
           << (vision_esc_bytes + text_esc_bytes) << ", \"bpw\": "
           << (8.0 * double(payload_bytes) / double(total_values)) << "},\n";
        mf << "  \"sizes\": {\"patch\": " << L.patch_bytes << ", \"block\": " << L.block_bytes
           << ", \"merger\": " << L.merger_bytes << ", \"text_layer\": " << L.text_layer_bytes
           << ", \"vision_stream\": " << vision_stream_bytes
           << ", \"vision_escval\": " << vision_esc_bytes
           << ", \"text_stream\": " << text_stream_bytes
           << ", \"text_escval\": " << text_esc_bytes
           << ", \"vision\": " << (vision_stream_bytes + vision_esc_bytes)
           << ", \"text\": " << (text_stream_bytes + text_esc_bytes)
           << ", \"embedding\": " << (uint64_t(L.embedding_bytes) + embedding_esc_bytes)
           << ", \"embedding_stream\": " << L.embedding_bytes
           << ", \"embedding_escval\": " << embedding_esc_bytes
           << ", \"table\": " << table_bytes << "},\n";
        mf << "  \"created_utc\": \"" << when << "\",\n";
        mf << "  \"note\": \"cinfba 12-bit escape (lossless); biases/norms/pos stay BF16\"\n";
        mf << "}\n";
    }
    say("qwen-pkg: wrote %s (%.2f GiB), manifest %s\n", out_path.c_str(),
        double(file_pos) / 1073741824.0, man.c_str());
    say("qwen-pkg: escape %llu records, sidecar %.1f MB, values %llu, total %.4f bpw\n",
        (unsigned long long)total_escaped,
        double(vision_esc_bytes + text_esc_bytes) / 1e6,
        (unsigned long long)total_values,
        8.0 * double(payload_bytes) / double(total_values));
    return true;
}

} // namespace qwen3vl
