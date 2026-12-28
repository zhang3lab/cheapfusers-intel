// h3_tokenizer.cpp -- native Qwen2 BPE tokenizer (see h3_tokenizer.h).
#include "h3_tokenizer.h"

#include <unicode/uchar.h>
#include <unicode/unorm2.h>
#include <unicode/ustring.h>

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "json_value.h"

namespace h3 {
namespace {

bool read_file(const std::string &path, std::string &out, std::string &err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    f.seekg(0, std::ios::end);
    const std::streamoff n = f.tellg();
    if (n < 0) {
        err = "cannot size " + path;
        return false;
    }
    f.seekg(0, std::ios::beg);
    out.resize(size_t(n));
    if (n && !f.read(out.data(), n)) {
        err = "short read " + path;
        return false;
    }
    return true;
}

bool read_json(const std::string &path, json::Val &out, std::string &err) {
    std::string text;
    if (!read_file(path, text, err)) return false;
    if (!json::parse(text.data(), text.size(), out, err)) {
        err = path + ": " + err;
        return false;
    }
    return true;
}

// GPT-2 bytes_to_unicode(): printable byte range plus U+0100.. for the rest.
void init_byte_map(std::string (&map)[256]) {
    bool in_bs[256] = {};
    for (int b = 0; b < 256; ++b)
        in_bs[b] = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        unsigned cp = in_bs[b] ? unsigned(b) : unsigned(256 + n++);
        if (cp < 0x80) {
            map[b].assign(1, char(cp));
        } else if (cp < 0x800) {
            char s[2] = {char(0xC0 | (cp >> 6)), char(0x80 | (cp & 0x3F))};
            map[b].assign(s, 2);
        } else {
            char s[3] = {char(0xE0 | (cp >> 12)), char(0x80 | ((cp >> 6) & 0x3F)),
                         char(0x80 | (cp & 0x3F))};
            map[b].assign(s, 3);
        }
    }
}

// Unicode NFC.  ASCII input is already normalized; everything else goes
// through ICU's UNormalizer2 (the same NFC form the Qwen2 fast tokenizer uses).
bool nfc_normalize(const std::string &in, std::string &out, std::string &err) {
    bool ascii = true;
    for (unsigned char c : in) {
        if (c >= 0x80) {
            ascii = false;
            break;
        }
    }
    if (ascii) {
        out = in;
        return true;
    }
    UErrorCode status = U_ZERO_ERROR;
    int32_t u16_len = 0;
    u_strFromUTF8(nullptr, 0, &u16_len, in.data(), int32_t(in.size()), &status);
    if (status != U_BUFFER_OVERFLOW_ERROR && U_FAILURE(status)) {
        err = std::string("UTF-8 decode: ") + u_errorName(status);
        return false;
    }
    status = U_ZERO_ERROR;
    std::vector<UChar> u16(size_t(u16_len) + 1);
    u_strFromUTF8(u16.data(), int32_t(u16.size()), &u16_len, in.data(), int32_t(in.size()),
                  &status);
    if (U_FAILURE(status)) {
        err = std::string("UTF-8 decode: ") + u_errorName(status);
        return false;
    }
    const UNormalizer2 *nfc = unorm2_getNFCInstance(&status);
    if (U_FAILURE(status)) {
        err = std::string("NFC normalizer: ") + u_errorName(status);
        return false;
    }
    status = U_ZERO_ERROR;
    int32_t norm_len = unorm2_normalize(nfc, u16.data(), u16_len, nullptr, 0, &status);
    if (status != U_BUFFER_OVERFLOW_ERROR && U_FAILURE(status)) {
        err = std::string("NFC normalize: ") + u_errorName(status);
        return false;
    }
    status = U_ZERO_ERROR;
    std::vector<UChar> norm(size_t(norm_len) + 1);
    unorm2_normalize(nfc, u16.data(), u16_len, norm.data(), int32_t(norm.size()), &status);
    if (U_FAILURE(status)) {
        err = std::string("NFC normalize: ") + u_errorName(status);
        return false;
    }
    status = U_ZERO_ERROR;
    int32_t utf8_len = 0;
    u_strToUTF8(nullptr, 0, &utf8_len, norm.data(), norm_len, &status);
    if (status != U_BUFFER_OVERFLOW_ERROR && U_FAILURE(status)) {
        err = std::string("UTF-8 encode: ") + u_errorName(status);
        return false;
    }
    status = U_ZERO_ERROR;
    out.resize(size_t(utf8_len));
    u_strToUTF8(out.data(), int32_t(out.size()), &utf8_len, norm.data(), norm_len, &status);
    if (U_FAILURE(status)) {
        err = std::string("UTF-8 encode: ") + u_errorName(status);
        return false;
    }
    return true;
}

// Decode strict UTF-8 into code points and byte offsets (offsets.size()==cps+1).
bool decode_utf8(const std::string &s, std::vector<uint32_t> &cps,
                 std::vector<size_t> &offs, std::string &err) {
    cps.clear();
    offs.clear();
    size_t i = 0;
    auto cont = [&](size_t k) {
        return k < s.size() && (static_cast<unsigned char>(s[k]) & 0xC0) == 0x80;
    };
    while (i < s.size()) {
        const unsigned char b = static_cast<unsigned char>(s[i]);
        uint32_t cp = 0;
        size_t len = 0;
        if (b < 0x80) {
            cp = b;
            len = 1;
        } else if (b >= 0xC2 && b <= 0xDF) {
            if (!cont(i + 1)) break;
            cp = (uint32_t(b & 0x1F) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3F);
            len = 2;
        } else if (b >= 0xE0 && b <= 0xEF) {
            if (!cont(i + 1) || !cont(i + 2)) break;
            cp = (uint32_t(b & 0x0F) << 12) |
                 (uint32_t(static_cast<unsigned char>(s[i + 1]) & 0x3F) << 6) |
                 (static_cast<unsigned char>(s[i + 2]) & 0x3F);
            if (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF)) break;
            len = 3;
        } else if (b >= 0xF0 && b <= 0xF4) {
            if (!cont(i + 1) || !cont(i + 2) || !cont(i + 3)) break;
            cp = (uint32_t(b & 0x07) << 18) |
                 (uint32_t(static_cast<unsigned char>(s[i + 1]) & 0x3F) << 12) |
                 (uint32_t(static_cast<unsigned char>(s[i + 2]) & 0x3F) << 6) |
                 (static_cast<unsigned char>(s[i + 3]) & 0x3F);
            if (cp < 0x10000 || cp > 0x10FFFF) break;
            len = 4;
        } else {
            break;
        }
        cps.push_back(cp);
        offs.push_back(i);
        i += len;
    }
    if (i != s.size()) {
        err = "invalid UTF-8 in tokenizer input";
        return false;
    }
    offs.push_back(s.size());
    return true;
}

bool is_letter(uint32_t c) {
    switch (u_charType(UChar32(c))) {
        case U_UPPERCASE_LETTER:
        case U_LOWERCASE_LETTER:
        case U_TITLECASE_LETTER:
        case U_MODIFIER_LETTER:
        case U_OTHER_LETTER:
            return true;
        default:
            return false;
    }
}

bool is_number(uint32_t c) {
    switch (u_charType(UChar32(c))) {
        case U_DECIMAL_DIGIT_NUMBER:
        case U_LETTER_NUMBER:
        case U_OTHER_NUMBER:
            return true;
        default:
            return false;
    }
}

// Python str.isspace() / regex \s (Unicode White_Space plus 0x1c..0x1f and
// U+0085, which Python also treats as whitespace).
bool is_space(uint32_t c) {
    switch (c) {
        case 0x09: case 0x0A: case 0x0B: case 0x0C: case 0x0D:
        case 0x1C: case 0x1D: case 0x1E: case 0x1F: case 0x20:
        case 0x85: case 0xA0: case 0x1680:
        case 0x2000: case 0x2001: case 0x2002: case 0x2003: case 0x2004:
        case 0x2005: case 0x2006: case 0x2007: case 0x2008: case 0x2009:
        case 0x200A: case 0x2028: case 0x2029: case 0x202F: case 0x205F:
        case 0x3000:
            return true;
        default:
            return false;
    }
}

uint32_t lower_ascii(uint32_t c) { return (c >= 'A' && c <= 'Z') ? c + ('a' - 'A') : c; }

// One alternative of the Qwen2 pre-tokenizer regex.  Returns the end index of
// the match at `i`, or `i` when no alternative matches.
size_t match_pretoken(const std::vector<uint32_t> &c, size_t i) {
    const size_t n = c.size();
    const uint32_t x = c[i];
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if (x == '\'' && i + 1 < n) {
        const uint32_t a = lower_ascii(c[i + 1]);
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return i + 2;
        if (i + 2 < n) {
            const uint32_t b = lower_ascii(c[i + 2]);
            if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l'))
                return i + 3;
        }
    }
    // [^\r\n\p{L}\p{N}]?\p{L}+
    if (is_letter(x)) {
        size_t j = i + 1;
        while (j < n && is_letter(c[j])) ++j;
        return j;
    }
    if (x != '\r' && x != '\n' && !is_number(x) && i + 1 < n && is_letter(c[i + 1])) {
        size_t j = i + 2;
        while (j < n && is_letter(c[j])) ++j;
        return j;
    }
    // \p{N}
    if (is_number(x)) return i + 1;
    //  ?[^\s\p{L}\p{N}]+[\r\n]*
    auto is_punct = [](uint32_t v) { return !is_space(v) && !is_letter(v) && !is_number(v); };
    {
        size_t j = i;
        bool started = false;
        if (is_punct(c[j])) {
            ++j;
            started = true;
        } else if (x == ' ' && i + 1 < n && is_punct(c[i + 1])) {
            j = i + 2;
            started = true;
        }
        if (started) {
            while (j < n && is_punct(c[j])) ++j;
            while (j < n && (c[j] == '\r' || c[j] == '\n')) ++j;
            return j;
        }
    }
    // \s*[\r\n]+, then \s+(?!\S), then \s+
    if (is_space(x)) {
        size_t j = i;
        while (j < n && is_space(c[j])) ++j;
        if (c[j - 1] == '\r' || c[j - 1] == '\n') return j;
        if (j == n) return j;
        if (j - i > 1) return j - 1;
        return j;
    }
    return i;
}

}  // namespace

bool Qwen2Tokenizer::load(const std::string &tokenizer_dir, std::string &err) {
    std::string text;
    json::Val root;
    stats_ = {};

    if (!read_json(tokenizer_dir + "/vocab.json", root, err)) return false;
    if (root.t != json::Val::OBJ) {
        err = "vocab.json: expected an object";
        return false;
    }
    vocab_.clear();
    vocab_.reserve(root.obj.size() * 2);
    for (auto &kv : root.obj) {
        if (kv.second.t != json::Val::NUM) {
            err = "vocab.json: non-numeric id for \"" + kv.first + "\"";
            return false;
        }
        const double d = kv.second.num;
        if (d < 0 || d > double(INT32_MAX) || d != double(int64_t(d))) {
            err = "vocab.json: bad id for \"" + kv.first + "\"";
            return false;
        }
        vocab_.emplace(kv.first, int32_t(d));
    }
    stats_.vocab = vocab_.size();

    std::string merges_text;
    if (!read_file(tokenizer_dir + "/merges.txt", merges_text, err)) return false;
    merges_.clear();
    merges_.reserve(200000);
    size_t pos = 0;
    int rank = 0;
    while (pos < merges_text.size()) {
        size_t nl = merges_text.find('\n', pos);
        if (nl == std::string::npos) nl = merges_text.size();
        std::string line = merges_text.substr(pos, nl - pos);
        pos = nl + 1;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        const size_t sp = line.find(' ');
        if (sp == std::string::npos || sp + 1 >= line.size()) {
            err = "merges.txt: bad line at rank " + std::to_string(rank);
            return false;
        }
        const std::string left = line.substr(0, sp);
        const std::string right = line.substr(sp + 1);
        const auto il = vocab_.find(left);
        const auto ir = vocab_.find(right);
        const auto im = vocab_.find(left + right);
        if (il == vocab_.end() || ir == vocab_.end() || im == vocab_.end()) {
            err = "merges.txt: unknown token at rank " + std::to_string(rank);
            return false;
        }
        const uint64_t key = (uint64_t(uint32_t(il->second)) << 32) |
                             uint64_t(uint32_t(ir->second));
        merges_[key] = {rank, im->second};
        ++rank;
    }
    stats_.merges = merges_.size();

    // Added tokens (special + non-special) from the tokenizer config.  They are
    // matched greedily against the raw text before normalization.
    if (!read_json(tokenizer_dir + "/tokenizer_config.json", root, err)) return false;
    const json::Val *dec = root.get("added_tokens_decoder");
    added_.clear();
    added_by_name_.clear();
    if (dec && dec->t == json::Val::OBJ) {
        for (auto &kv : dec->obj) {
            const json::Val *content = kv.second.get("content");
            if (!content || content->t != json::Val::STR) {
                err = "tokenizer_config.json: added token without content";
                return false;
            }
            int id = 0;
            try {
                id = std::stoi(kv.first);
            } catch (...) {
                err = "tokenizer_config.json: non-integer added token id";
                return false;
            }
            added_.emplace_back(content->str, id);
            added_by_name_[content->str] = id;
        }
    }
    std::sort(added_.begin(), added_.end(),
              [](const auto &a, const auto &b) { return a.first.size() > b.first.size(); });
    stats_.added = added_.size();

    init_byte_map(byte_map_);
    for (int b = 0; b < 256; ++b) {
        const auto it = vocab_.find(byte_map_[b]);
        if (it == vocab_.end()) {
            err = "vocab.json: missing byte token " + std::to_string(b);
            return false;
        }
        byte_id_[b] = it->second;
    }
    loaded_ = true;
    return true;
}

int32_t Qwen2Tokenizer::token_id(const std::string &token) const {
    const auto a = added_by_name_.find(token);
    if (a != added_by_name_.end()) return a->second;
    const auto v = vocab_.find(token);
    return v == vocab_.end() ? -1 : v->second;
}

bool Qwen2Tokenizer::bpe_ids(const std::string &segment, std::vector<int32_t> &ids,
                             std::string &err) const {
    if (!loaded_) {
        err = "tokenizer not loaded";
        return false;
    }
    std::vector<int32_t> toks;
    toks.reserve(segment.size());
    for (unsigned char b : segment) toks.push_back(byte_id_[b]);
    while (toks.size() > 1) {
        int best_rank = INT_MAX;
        uint64_t best_key = 0;
        int32_t best_merged = -1;
        for (size_t i = 0; i + 1 < toks.size(); ++i) {
            const uint64_t key = (uint64_t(uint32_t(toks[i])) << 32) |
                                 uint64_t(uint32_t(toks[i + 1]));
            const auto it = merges_.find(key);
            if (it != merges_.end() && it->second.rank < best_rank) {
                best_rank = it->second.rank;
                best_key = key;
                best_merged = it->second.merged_id;
            }
        }
        if (best_rank == INT_MAX) break;
        const int32_t left = int32_t(best_key >> 32);
        const int32_t right = int32_t(best_key & 0xFFFFFFFFu);
        std::vector<int32_t> merged;
        merged.reserve(toks.size());
        for (size_t i = 0; i < toks.size();) {
            if (i + 1 < toks.size() && toks[i] == left && toks[i + 1] == right) {
                merged.push_back(best_merged);
                i += 2;
            } else {
                merged.push_back(toks[i]);
                ++i;
            }
        }
        toks.swap(merged);
    }
    ids.insert(ids.end(), toks.begin(), toks.end());
    return true;
}

bool Qwen2Tokenizer::encode_normal(const std::string &text, std::vector<int32_t> &ids,
                                   std::string &err) const {
    std::string norm;
    if (!nfc_normalize(text, norm, err)) return false;
    std::vector<uint32_t> cps;
    std::vector<size_t> offs;
    if (!decode_utf8(norm, cps, offs, err)) return false;
    size_t i = 0;
    const size_t n = cps.size();
    while (i < n) {
        const size_t end = match_pretoken(cps, i);
        if (end <= i) {
            err = "tokenizer pre-tokenizer made no progress";
            return false;
        }
        const std::string seg = norm.substr(offs[i], offs[end] - offs[i]);
        if (!bpe_ids(seg, ids, err)) return false;
        i = end;
    }
    return true;
}

bool Qwen2Tokenizer::encode(const std::string &text, std::vector<int32_t> &ids,
                            std::string &err) const {
    if (!loaded_) {
        err = "tokenizer not loaded";
        return false;
    }
    ids.clear();
    size_t pos = 0;
    while (pos < text.size()) {
        size_t best_pos = std::string::npos;
        size_t best_len = 0;
        int32_t best_id = -1;
        for (const auto &tok : added_) {
            const size_t at = text.find(tok.first, pos);
            if (at == std::string::npos) continue;
            if (at < best_pos || (at == best_pos && tok.first.size() > best_len)) {
                best_pos = at;
                best_len = tok.first.size();
                best_id = tok.second;
            }
        }
        if (best_pos == std::string::npos) {
            if (!encode_normal(text.substr(pos), ids, err)) return false;
            break;
        }
        if (best_pos > pos) {
            if (!encode_normal(text.substr(pos, best_pos - pos), ids, err)) return false;
        }
        ids.push_back(best_id);
        pos = best_pos + best_len;
    }
    return true;
}

}  // namespace h3
