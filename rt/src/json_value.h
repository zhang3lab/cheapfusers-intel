// json_value.h -- small JSON value/parser shared by metadata and front-end
// readers (safetensors headers, model metadata, tokenizer files).
//
// Only what the runtime needs: objects/arrays/strings/numbers/bools/null.
// Not a general-purpose library (no streaming, no duplicate-key rules beyond
// last-wins lookups, \u escapes limited to ASCII).
#pragma once

#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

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
                    // A following \u escape may be the low surrogate.
                    if (v >= 0xD800 && v <= 0xDBFF && e - p >= 6 && p[0] == '\\' &&
                        p[1] == 'u') {
                        unsigned lo = 0;
                        bool ok = true;
                        for (int i = 0; i < 4; ++i) {
                            char h = p[2 + i];
                            lo <<= 4;
                            if (h >= '0' && h <= '9') lo |= unsigned(h - '0');
                            else if (h >= 'a' && h <= 'f') lo |= unsigned(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') lo |= unsigned(h - 'A' + 10);
                            else { ok = false; break; }
                        }
                        if (ok && lo >= 0xDC00 && lo <= 0xDFFF) {
                            v = 0x10000 + ((v - 0xD800) << 10) + (lo - 0xDC00);
                            p += 6;
                        }
                    }
                    if (v < 0x80) {
                        out.push_back(char(v));
                    } else if (v < 0x800) {
                        out.push_back(char(0xC0 | (v >> 6)));
                        out.push_back(char(0x80 | (v & 0x3F)));
                    } else if (v < 0x10000) {
                        out.push_back(char(0xE0 | (v >> 12)));
                        out.push_back(char(0x80 | ((v >> 6) & 0x3F)));
                        out.push_back(char(0x80 | (v & 0x3F)));
                    } else {
                        out.push_back(char(0xF0 | (v >> 18)));
                        out.push_back(char(0x80 | ((v >> 12) & 0x3F)));
                        out.push_back(char(0x80 | ((v >> 6) & 0x3F)));
                        out.push_back(char(0x80 | (v & 0x3F)));
                    }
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

inline bool parse(const char *s, size_t n, Val &out, std::string &err) {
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
