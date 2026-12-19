// pin_copy_test.cpp -- how fast can the CPU fill a pinned (zeMemAllocHost)
// buffer?  The pinned staging ring is filled by memcpy on the host, so this is
// the producer's ceiling (TODO_03_txrx_overlap.md §4).
#include <cstdio>
#include <cstring>
#include <vector>

#include "l0.h"

static double mb_per_s(size_t bytes, double ms) { return bytes / (ms * 1e6); }

int main(int argc, char **argv) {
    size_t mb = argc > 1 ? (size_t)std::atol(argv[1]) : 511;
    int iters = argc > 2 ? std::atoi(argv[2]) : 3;
    const size_t n = mb << 20;
    Ze z;
    z.init(1);
    Buf pin, page;
    pin.host_alloc(z, n, "pin");
    page.page_alloc(n, "page");
    std::memset(page.p, 0x11, n);
    std::memset(pin.p, 0x22, n);

    for (int i = 0; i < iters; ++i) {
        double t0 = now_ms();
        std::memcpy(pin.p, page.p, n);
        double dt = now_ms() - t0;
        logf("pageable -> pinned : %8.1f ms  %6.2f GB/s", dt, mb_per_s(n, dt));
    }
    for (int i = 0; i < iters; ++i) {
        double t0 = now_ms();
        std::memcpy(page.p, pin.p, n);
        double dt = now_ms() - t0;
        logf("pinned -> pageable : %8.1f ms  %6.2f GB/s", dt, mb_per_s(n, dt));
    }
    for (int i = 0; i < iters; ++i) {
        double t0 = now_ms();
        std::memset(pin.p, 0x33, n);
        double dt = now_ms() - t0;
        logf("memset pinned      : %8.1f ms  %6.2f GB/s", dt, mb_per_s(n, dt));
    }
    for (int i = 0; i < iters; ++i) {
        double t0 = now_ms();
        std::memcpy(page.p, page.p, n);
        double dt = now_ms() - t0;
        logf("pageable -> pageable: %7.1f ms  %6.2f GB/s", dt, mb_per_s(n, dt));
    }
    return 0;
}
