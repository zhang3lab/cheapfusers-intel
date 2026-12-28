// qwen3vl_pkg.cpp -- build the Qwen3-VL cinfba-12bit GEMM weight package.
//
// Usage:
//   ./build/qwen3vl_pkg --model /mnt/dache/models/MiniMax-H3/text_encoder
//       --out ../out/qwen3vl_w.cinfba [--jobs N] [--quiet]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

#include "qwen3vl_pkg.h"

int main(int argc, char **argv) {
    std::string model = "/mnt/dache/models/MiniMax-H3/text_encoder";
    std::string out;
    int jobs = 0;
    bool quiet = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char *what) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "qwen3vl_pkg: missing value for %s\n", what);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model") model = next("--model");
        else if (a == "--out") out = next("--out");
        else if (a == "--jobs") jobs = std::atoi(next("--jobs").c_str());
        else if (a == "--quiet") quiet = true;
        else if (a == "--help" || a == "-h") {
            std::printf("usage: %s --model DIR --out FILE [--jobs N] [--quiet]\n", argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "qwen3vl_pkg: unknown option %s\n", argv[i]);
            return 2;
        }
    }
    if (out.empty()) {
        std::fprintf(stderr, "qwen3vl_pkg: --out is required\n");
        return 2;
    }
    if (jobs <= 0) {
        const unsigned n = std::thread::hardware_concurrency();
        jobs = n ? int(n) : 1;
    }
    std::string err;
    if (!qwen3vl::qwen_pkg_build(model, out, jobs, quiet, err)) {
        std::fprintf(stderr, "qwen3vl_pkg: %s\n", err.c_str());
        return 1;
    }
    return 0;
}
