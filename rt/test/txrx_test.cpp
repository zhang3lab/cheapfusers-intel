// txrx_test.cpp -- can D2H and H2D run concurrently on this card?
//
// TODO item 1 (TX/RX overlap): the runtime serialises the A2A copy in both
// directions (d2h_qkv -> barrier -> h2d_qkv).  Before touching the pipeline,
// measure whether two queues moving data in opposite directions get any
// overlap, and at what chunk size.  Modes:
//
//   d2h_main / h2d_main      one direction, main (compute) queue
//   d2h_copy / h2d_copy      one direction, copy-only queue (group 1)
//   serial_1list             d2h then h2d on one list = what the runtime does
//   par_main_copy            d2h on main queue + h2d on copy queue
//   par_copy_main            d2h on copy queue + h2d on main queue
//   par_d2h_d2h              two queues, both d2h -> host (engine concurrency)
//   par_h2d_h2d              two queues, both h2d
//   d2d_main                 device-local copy, same size (link vs engine)
//   par_d2d_h2d              device-local copy + h2d (engine concurrency)
//
// Every mode moves `--mb` out and (except the one-way modes) `--mb` in, in
// `--chunk-mb` pieces.  A mode is repeated `--iters` times; the table reports
// the best time and the resulting GB/s (both directions counted).
#include <level_zero/ze_api.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "l0.h"

struct Que {
    ze_command_queue_handle_t q = nullptr;
    ze_command_list_handle_t l = nullptr;
    ze_fence_handle_t f = nullptr;
    const char *name = "";
};

static void submit(Que &q) {
    ZECK(zeCommandListClose(q.l));
    ZECK(zeCommandQueueExecuteCommandLists(q.q, 1, &q.l, q.f));
}
static void waitq(Que &q) {
    ZECK(zeFenceHostSynchronize(q.f, UINT64_MAX));
    ZECK(zeFenceReset(q.f));
    ZECK(zeCommandListReset(q.l));
}

static void print_groups(Card &c) {
    uint32_t ng = 0;
    if (zeDeviceGetCommandQueueGroupProperties(c.dev, &ng, nullptr) != ZE_RESULT_SUCCESS || !ng) {
        logf("card %d: cannot query queue groups", c.index);
        return;
    }
    std::vector<ze_command_queue_group_properties_t> g(ng);
    for (auto &p : g) {
        std::memset(&p, 0, sizeof p);
        p.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
    }
    ZECK(zeDeviceGetCommandQueueGroupProperties(c.dev, &ng, g.data()));
    for (uint32_t k = 0; k < ng; ++k) {
        const bool comp = g[k].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE;
        const bool copy = g[k].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY;
        logf("  group %u: queues=%u compute=%d copy=%d", k, g[k].numQueues, comp, copy);
    }
}

int main(int argc, char **argv) {
    size_t mb = 152, chunk_mb = 8;
    int iters = 7, card = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { return std::string(argv[++i]); };
        if (a == "--mb") mb = (size_t)std::atol(nx().c_str());
        else if (a == "--chunk-mb") chunk_mb = (size_t)std::atol(nx().c_str());
        else if (a == "--iters") iters = std::atoi(nx().c_str());
        else if (a == "--card") card = std::atoi(nx().c_str());
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    const size_t total = mb << 20;
    const size_t chunk = chunk_mb ? (chunk_mb << 20) : total;
    if (!total) { std::fprintf(stderr, "--mb must be > 0\n"); return 2; }

    Ze z;
    z.init(card + 1);
    Card &c = z.cards[card];
    logf("card %d: %s", c.index, c.name.c_str());
    logf("queue groups:");
    print_groups(c);
    logf("move %zu MiB per direction in %zu MiB pieces, %d iters", mb, chunk >> 20, iters);

    Buf dev, dev2, hin, hout, hout2;
    dev.dev_alloc(z, c.dev, total, "dev");
    dev2.dev_alloc(z, c.dev, total, "dev2");
    hin.host_alloc(z, total, "hin");
    hout.host_alloc(z, total, "hout");
    hout2.host_alloc(z, total, "hout2");
    std::memset(hin.p, 0x5a, total);
    std::memset(hout.p, 0, total);
    std::memset(hout2.p, 0, total);

    Que main{c.queue, c.batch, c.fence, "g0/q0"};
    Que copy{c.queue2, c.batch2, c.fence2, "g1/q0(copy)"};

    // optional second queue in group 0
    Que main2;
    {
        ze_command_queue_desc_t qd = {ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC};
        qd.ordinal = 0;
        qd.index = 1;
        qd.flags = 0;
        qd.mode = ZE_COMMAND_QUEUE_MODE_DEFAULT;
        qd.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
        if (zeCommandQueueCreate(c.ctx, c.dev, &qd, &main2.q) == ZE_RESULT_SUCCESS) {
            ze_command_list_desc_t ld = {ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC};
            ld.commandQueueGroupOrdinal = 0;
            if (zeCommandListCreate(c.ctx, c.dev, &ld, &main2.l) != ZE_RESULT_SUCCESS) {
                zeCommandQueueDestroy(main2.q);
                main2.q = nullptr;
            } else if (zeFenceCreate(main2.q, nullptr, &main2.f) != ZE_RESULT_SUCCESS) {
                zeCommandListDestroy(main2.l);
                zeCommandQueueDestroy(main2.q);
                main2.q = nullptr; main2.l = nullptr;
            } else {
                main2.name = "g0/q1";
            }
        }
    }
    logf("queues: main %s, copy %s, main2 %s", main.name,
            c.has_copy_queue ? copy.name : "(none)", main2.q ? main2.name : "(none)");

    // the shader copy: same host<->device traffic, but on the compute engine
    Module kmod;
    kmod.load(z, c.dev, "build/kernels/pack_dg2.bin");
    Kernel kcopy = Kernel{kmod.kernel("usm_copy")};
    kcopy.group_size(256);
    const uint32_t n4 = (uint32_t)(total / 16);
    const uint32_t kgrid = (n4 + 7) / 8;

    auto append = [&](Que &q, int what) {   // 0 = d2h, 1 = h2d, 2 = d2d, 3 = d2h->hout2, 4/5 = kernel
        if (what >= 4) {
            kcopy.arg_ptr(0, what == 4 ? dev.p : hin.p);
            kcopy.arg_ptr(1, what == 4 ? hout.p : dev.p);
            kcopy.arg_u32(2, n4);
            ze_group_count_t gc = {kgrid, 1, 1};
            ZECK(zeCommandListAppendLaunchKernel(q.l, kcopy.k, &gc, nullptr, 0, nullptr));
            return;
        }
        for (size_t off = 0; off < total; off += chunk) {
            size_t n = std::min(chunk, total - off);
            void *d = (uint8_t *)dev.p + off;
            void *h = (uint8_t *)(what == 3 ? hout2.p : hout.p) + off;
            void *dst = what == 0 ? h : what == 1 ? d : what == 2 ? (uint8_t *)dev2.p + off : h;
            void *src = what == 1 ? (uint8_t *)hin.p + off : d;
            ZECK(zeCommandListAppendMemoryCopy(q.l, dst, src, n, nullptr, 0, nullptr));
        }
    };

    struct Row { std::string name; double best, med; size_t bytes; };
    std::vector<Row> rows;

    auto measure = [&](const char *name, const std::function<void()> &fn, size_t bytes_moved) {
        std::vector<double> t;
        for (int i = 0; i < iters; ++i) {
            double t0 = now_ms();
            fn();
            t.push_back(now_ms() - t0);
        }
        std::sort(t.begin(), t.end());
        rows.push_back({name, t.front(), t[t.size() / 2], bytes_moved});
        logf("%-18s best %8.2f ms  med %8.2f ms  %6.2f GB/s", name, t.front(),
                t[t.size() / 2], bytes_moved / (t[t.size() / 2] * 1e6));
    };

    // warmup: touch every path once
    append(main, 0); submit(main); waitq(main);
    append(main, 1); submit(main); waitq(main);
    append(main, 2); submit(main); waitq(main);
    if (c.has_copy_queue) { append(copy, 0); submit(copy); waitq(copy); }

    measure("d2h_main", [&] { append(main, 0); submit(main); waitq(main); }, total);
    measure("h2d_main", [&] { append(main, 1); submit(main); waitq(main); }, total);
    measure("d2d_main", [&] { append(main, 2); submit(main); waitq(main); }, total);
    if (c.has_copy_queue) {
        measure("d2h_copy", [&] { append(copy, 0); submit(copy); waitq(copy); }, total);
        measure("h2d_copy", [&] { append(copy, 1); submit(copy); waitq(copy); }, total);
    }
    measure("serial_1list", [&] {
        append(main, 0);
        append(main, 1);
        submit(main);
        waitq(main);
    }, 2 * total);
    if (c.has_copy_queue) {
        measure("par_main_copy", [&] {
            append(main, 0);
            append(copy, 1);
            submit(main);
            submit(copy);
            waitq(main);
            waitq(copy);
        }, 2 * total);
        measure("par_copy_main", [&] {
            append(copy, 0);
            append(main, 1);
            submit(copy);
            submit(main);
            waitq(copy);
            waitq(main);
        }, 2 * total);
        measure("par_d2h_d2h", [&] {
            append(main, 0);
            append(copy, 3);
            submit(main);
            submit(copy);
            waitq(main);
            waitq(copy);
        }, 2 * total);
        measure("par_h2d_h2d", [&] {
            append(main, 1);
            append(copy, 1);
            submit(main);
            submit(copy);
            waitq(main);
            waitq(copy);
        }, 2 * total);
        measure("par_d2d_h2d", [&] {
            append(main, 2);
            append(copy, 1);
            submit(main);
            submit(copy);
            waitq(main);
            waitq(copy);
        }, 2 * total);
    }
    if (main2.q) {
        measure("par_main_main2", [&] {
            append(main, 0);
            append(main2, 1);
            submit(main);
            submit(main2);
            waitq(main);
            waitq(main2);
        }, 2 * total);
    }

    measure("k_d2h_main", [&] { append(main, 4); submit(main); waitq(main); }, total);
    measure("k_h2d_main", [&] { append(main, 5); submit(main); waitq(main); }, total);
    if (c.has_copy_queue) {
        measure("par_kd2h_blith2d", [&] {
            append(main, 4);
            append(copy, 1);
            submit(main);
            submit(copy);
            waitq(main);
            waitq(copy);
        }, 2 * total);
        measure("par_blitd2h_kh2d", [&] {
            append(copy, 0);
            append(main, 5);
            submit(copy);
            submit(main);
            waitq(copy);
            waitq(main);
        }, 2 * total);
    }

    // correctness: every byte that went out must come back
    size_t bad = 0;
    const uint8_t *p = (const uint8_t *)hout.p;
    for (size_t i = 0; i < total; ++i) bad += (p[i] != 0x5a);
    size_t bad2 = 0;
    const uint8_t *p2 = (const uint8_t *)hout2.p;
    for (size_t i = 0; i < total; ++i) bad2 += (p2[i] != 0x5a);
    logf("data check: hout %zu/%zu wrong, hout2 %zu/%zu wrong", bad, total, bad2, total);

    logf("");
    logf("%-18s %8s %8s %8s", "mode", "best_ms", "med_ms", "GB/s");
    for (auto &r : rows)
        logf("%-18s %8.2f %8.2f %8.2f", r.name.c_str(), r.best, r.med, r.bytes / (r.med * 1e6));

    if (main2.q) { zeFenceDestroy(main2.f); zeCommandListDestroy(main2.l); zeCommandQueueDestroy(main2.q); }
    z.shutdown();
    return 0;
}
