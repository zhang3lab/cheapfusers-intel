// pkg_test.cpp -- package v2 identity, manifest and v1-rejection checks.
// No GPU, no checkpoint: tiny synthetic RealWeights / RealAdaLN / Reservoir.
#include "real.h"

#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void fail(const char *msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
}

static void check(bool ok, const char *msg) {
    if (!ok) fail(msg);
}

static std::string hex_bytes(const uint8_t *p, size_t n) {
    static const char *d = "0123456789abcdef";
    std::string s;
    for (size_t i = 0; i < n; ++i) {
        s.push_back(d[p[i] >> 4]);
        s.push_back(d[p[i] & 15]);
    }
    return s;
}

static RealWeights tiny_weights(const char *variant) {
    RealWeights w;
    w.variant = variant;
    w.variant_source = "unit-test";
    w.model_dir = "/tmp/rt-pkg-test-model";
    w.dims.d = 8;
    w.dims.layers = 2;
    w.dims.refiner = 0;
    w.dims.adaln_n = 8;
    w.hrep[0] = 56;
    w.hrep[1] = 56;
    w.hrep[2] = 56;
    w.hrep[3] = 56;
    w.hrep[4] = 56;
    return w;
}

static int child_load_adaln(const char *path, const char *variant) {
    const pid_t pid = ::fork();
    if (pid < 0) fail("fork");
    if (pid == 0) {
        const int devnull = ::open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            ::dup2(devnull, STDERR_FILENO);
            ::close(devnull);
        }
        RealWeights w = tiny_weights(variant);
        RealAdaLN out;
        Shapes s;
        s.d = 8;
        real_adaln_pkg_load(out, w, s, {0.5f, 1.0f}, path, 1);
        ::_exit(0);   // must not reach here
    }
    int st = 0;
    if (::waitpid(pid, &st, 0) < 0) fail("waitpid");
    if (!WIFEXITED(st)) fail("child did not exit normally");
    return WEXITSTATUS(st);
}

static int child_load_weight(const char *path) {
    const pid_t pid = ::fork();
    if (pid < 0) fail("fork");
    if (pid == 0) {
        const int devnull = ::open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            ::dup2(devnull, STDERR_FILENO);
            ::close(devnull);
        }
        RealWeights w = tiny_weights("fl2va");
        Shapes s;
        s.d = 8;
        Reservoir r;
        real_weight_pkg_load(r, w, s, path, 2, 1.0);
        ::_exit(0);   // must not reach here
    }
    int st = 0;
    if (::waitpid(pid, &st, 0) < 0) fail("waitpid");
    if (!WIFEXITED(st)) fail("child did not exit normally");
    return WEXITSTATUS(st);
}

static void tail_replaces(std::string &text, const std::string &old, const std::string &now) {
    const size_t at = text.find(old);
    if (at == std::string::npos) fail("manifest field not found");
    text.replace(at, old.size(), now);
}

int main() {
    RealWeights fl = tiny_weights("fl2va");
    RealWeights rf = tiny_weights("ref2va");
    check(fl.model_signature() != rf.model_signature(), "variant must change model_signature");

    const std::string base = "/tmp/rt_pkg_test_" + std::to_string(getpid());
    const std::string adaln_path = base + "_a.cinfba";
    const std::string weight_path = base + "_w.cinfba";
    std::remove(adaln_path.c_str());
    std::remove((adaln_path + ".manifest.json").c_str());
    std::remove(weight_path.c_str());
    std::remove((weight_path + ".manifest.json").c_str());

    // ---- AdaLN package ------------------------------------------------------
    RealAdaLN pre;
    pre.cinfba = true;
    pre.d = 8;
    pre.layers = 2;
    pre.slots = 2;
    pre.ts = {0.5f, 1.0f};
    const uint64_t rec_words = uint64_t(pre.layers) * pre.slots * 18 * (pre.d / 8) * 3;
    const uint64_t hrow_bytes = uint64_t(pre.layers) * pre.slots * 18;
    pre.rec.assign(rec_words, 7);
    pre.hrow.assign(hrow_bytes, 3);

    ::setenv("RT_PKG_DIGEST", "1", 1);
    ::setenv("RT_VERIFY_PKG_DIGEST", "1", 1);
    real_adaln_pkg_dump(pre, rf, adaln_path);

    // The manifest is present and exposes the same tags as the header.
    const std::string adaln_man = adaln_path + ".manifest.json";
    {
        std::string val;
        bool found = false;
        std::string err;
        check(json_file_get_string(adaln_man, "kind", val, found, err) && found && val == "adaln",
                "AdaLN manifest kind");
        check(json_file_get_string(adaln_man, "identity.variant", val, found, err) && found &&
                      val == "ref2va",
                "AdaLN manifest variant");
        check(json_file_get_string(adaln_man, "identity.composition", val, found, err) && found &&
                      val == "base",
                "AdaLN manifest composition");
    }

    // A cross-variant load must fail (exit 2 from die()).
    check(child_load_adaln(adaln_path.c_str(), "fl2va") == 2,
            "AdaLN package must reject a cross-variant checkpoint");

    RealAdaLN out;
    Shapes s;
    s.d = 8;
    PkgIdentity id{};
    real_adaln_pkg_load(out, rf, s, {0.5f, 1.0f}, adaln_path, 1, &id);
    check(std::strcmp(id.variant_name, "ref2va") == 0, "AdaLN identity variant");
    check(std::strcmp(id.composition_name, "base") == 0, "AdaLN identity composition");
    check(std::memcmp(id.model_tag, id.generation_tag, 16) != 0, "two tags should differ");
    check(out.rec == pre.rec && out.hrow == pre.hrow, "AdaLN payload round-trip");
    bool digest_recorded = false;
    for (uint8_t b : id.payload_sha256) digest_recorded |= b != 0;
    check(digest_recorded, "payload digest should be recorded");
    check(out.find(0.5f) == 0 && out.find(1.0f) == 1, "AdaLN schedule lookup");

    // Tampering with the sidecar manifest must fail on load.
    {
        FILE *f = std::fopen(adaln_man.c_str(), "rb");
        if (!f) fail("open manifest");
        std::string text;
        char buf[4096];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, f)) != 0) text.append(buf, n);
        std::fclose(f);
        const std::string tag = hex_bytes(id.generation_tag, sizeof id.generation_tag);
        tail_replaces(text, "\"generation_tag\": \"" + tag + "\"",
                "\"generation_tag\": \"" + std::string(32, '0') + "\"");
        f = std::fopen(adaln_man.c_str(), "wb");
        if (!f) fail("rewrite manifest");
        if (std::fwrite(text.data(), 1, text.size(), f) != text.size()) fail("write manifest");
        std::fclose(f);
    }
    check(child_load_adaln(adaln_path.c_str(), "ref2va") == 2,
            "manifest/header mismatch must fail");

    // ---- weight package -----------------------------------------------------
    Shapes ws;
    ws.d = 8;
    ws.w_qkv = 8;
    ws.w_out = 8;
    ws.w_ff = 8;
    ws.w_down = 8;
    ws.w_adaln = 8;
    ws.w_layer = 40;
    ws.w_total = 80;
    Reservoir r;
    r.resident = 2;
    r.layer_bytes = ws.w_layer;
    r.host.page_alloc(ws.w_total, "pkg_test");
    for (size_t i = 0; i < r.host.bytes; ++i)
        r.host.as<uint8_t>()[i] = uint8_t(i * 3 + 1);

    real_weight_pkg_dump(r, rf, ws, weight_path, 1.0);
    Reservoir wr;
    PkgIdentity wid{};
    real_weight_pkg_load(wr, rf, ws, weight_path, 2, 1.0, &wid);
    check(std::strcmp(wid.variant_name, "ref2va") == 0, "weight identity variant");
    check(wr.host.bytes == r.host.bytes, "weight payload size");
    check(!std::memcmp(wr.host.p, r.host.p, r.host.bytes), "weight payload round-trip");

    // v1 compatibility is gone: an old magic must be rejected.
    const std::string v1_path = base + "_v1.cinfba";
    {
        FILE *f = std::fopen(v1_path.c_str(), "wb");
        if (!f) fail("open v1 stub");
        std::vector<uint8_t> hdr(4096, 0);
        std::memcpy(hdr.data(), "CINFBAW1", 8);
        if (std::fwrite(hdr.data(), 1, hdr.size(), f) != hdr.size()) fail("write v1 stub");
        std::fclose(f);
    }
    check(child_load_weight(v1_path.c_str()) == 2, "v1 package must be rejected");
    std::remove(v1_path.c_str());

    std::remove(adaln_path.c_str());
    std::remove((adaln_path + ".manifest.json").c_str());
    std::remove(weight_path.c_str());
    std::remove((weight_path + ".manifest.json").c_str());
    std::printf("pkg_test: ok\n");
    return 0;
}
