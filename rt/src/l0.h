// l0.h -- thin Level Zero wrappers used by the runtime.
#pragma once

#include <level_zero/ze_api.h>

#include <cstdint>
#include <string>
#include <vector>

#include "rt.h"

#define ZECK(x)                                                                \
    do {                                                                       \
        ze_result_t r_ = (x);                                                   \
        if (r_ != ZE_RESULT_SUCCESS) {                                          \
            std::fprintf(stderr, "%s:%d %s -> 0x%x\n", __FILE__, __LINE__, #x,  \
                    (unsigned)r_);                                              \
            std::abort();                                                       \
        }                                                                      \
    } while (0)

struct Card {
    int index = -1;
    ze_device_handle_t dev = nullptr;
    ze_context_handle_t ctx = nullptr;
    ze_command_queue_handle_t queue = nullptr;  // regular queue for our batch list
    ze_command_list_handle_t batch = nullptr;   // our kernels/copies are batched here
    ze_command_list_handle_t imm = nullptr;     // immediate list used by oneDNN
    ze_event_pool_handle_t pool = nullptr;
    ze_event_handle_t ev = nullptr;
    ze_fence_handle_t fence = nullptr;
    // copy-only queue (queue group 1 on DG2) for the async weight prefetch
    ze_command_queue_handle_t queue2 = nullptr;
    ze_command_list_handle_t batch2 = nullptr;
    ze_fence_handle_t fence2 = nullptr;
    bool has_copy_queue = false;
    std::string name;
    size_t mem_bytes = 0;
    uint32_t eu = 0;
};

struct Ze {
    ze_driver_handle_t driver = nullptr;
    ze_context_handle_t ctx = nullptr;
    std::vector<Card> cards;

    void init(int ncards);
    void shutdown();
};

// USM buffer owned by the runtime (device, pinned host, or plain pageable host)
struct Buf {
    void *p = nullptr;
    size_t bytes = 0;
    enum Kind { NONE, DEV, HOST, PAGE, MAP } kind = NONE;
    ze_device_handle_t dev = nullptr;
    ze_context_handle_t ctx = nullptr;

    Buf() = default;
    Buf(const Buf &) = delete;
    Buf &operator=(const Buf &) = delete;
    Buf(Buf &&o) noexcept { *this = std::move(o); }
    Buf &operator=(Buf &&o) noexcept;
    ~Buf() { free(); }

    void free();
    void dev_alloc(Ze &z, ze_device_handle_t d, size_t n, const char *tag);
    void host_alloc(Ze &z, size_t n, const char *tag);
    bool try_host_alloc(Ze &z, size_t n, const char *tag);   // false instead of dying
    void page_alloc(size_t n, const char *tag);
    void adopt_pageable(void *q, size_t n) { free(); p = q; bytes = n; kind = PAGE; }
    void adopt_map(void *q, size_t n) { free(); p = q; bytes = n; kind = MAP; }
    void *end() const { return (char *)p + bytes; }
    template <typename T> T *as() const { return (T *)p; }
};

// counts for the report
extern size_t g_dev_bytes;
extern size_t g_host_pinned_bytes;
// High-water marks across the whole process (P0-4 phase/peak reporting).
extern size_t g_dev_peak_bytes;
extern size_t g_host_pinned_peak_bytes;

struct Module {
    ze_module_handle_t mod = nullptr;
    // Level Zero requires the kernels to be destroyed before their module; the
    // handles used to outlive it and were only torn down implicitly, which is a
    // suspect for the intermittent exit-time segfault (REAL_INPUT.md).
    std::vector<ze_kernel_handle_t> kernels;

    void load(Ze &z, ze_device_handle_t dev, const std::string &path);
    void destroy();
    ze_kernel_handle_t kernel(const char *name);   // recorded for destroy()
};

struct Kernel {
    ze_kernel_handle_t k = nullptr;

    void group_size(uint32_t x, uint32_t y = 1, uint32_t z = 1) const;
    void arg_ptr(int i, void *p) const;
    void arg_u32(int i, uint32_t v) const;
    void arg_i32(int i, int32_t v) const;
    void arg_u64(int i, uint64_t v) const;
    void arg_f32(int i, float v) const;
};

// Every op is: reset + append everything to the batch list, close, execute with
// the card event, host-wait, reset.  This is the "no compute/copy overlap" rule.
//
// Kernel-vs-kernel ordering: on this driver two launches appended to ONE list are
// not ordered against each other (the next dispatch's work-groups start while the
// previous one is still draining; README "Two Level Zero details").  `submit_wait`
// between them is a real host-side wait and is always safe; two dependent kernels
// in the same list need an explicit `dev_barrier`.  Without one the damage depends
// on the grid size: it is certain while the producer grid fits in one wave (the
// consumer's first work-groups start together with it) and becomes rare above it,
// so the safe rule is: one dependency = one command list.  The output-head norm
// pair in real_card.cpp got this wrong and silently read the previous chunk
// (REAL_INPUT.md, test/head_norm_race.cpp).
void batch_reset(Card &c);
void submit_wait(Card &c);

void copy_h2d(Card &c, void *dst_dev, const void *src_host, size_t bytes);
void copy_d2h(Card &c, void *dst_host, const void *src_dev, size_t bytes);
// no engine barriers around the copy: the caller must have emitted a
// dev_barrier after whatever produced the source, and must drain before use
void copy_d2h_nb(Card &c, void *dst_host, const void *src_dev, size_t bytes);
void copy_d2d(Card &c, void *dst_dev, const void *src_dev, size_t bytes);
void fill_zero(Card &c, void *dst_dev, size_t bytes);
void dev_barrier(Card &c);

// copy-list (queue group 1) variants used by the asynchronous weight prefetch
void copy2_reset(Card &c);
void copy2_h2d(Card &c, void *dst_dev, const void *src_host, size_t bytes);
void copy2_d2d(Card &c, void *dst_dev, const void *src_dev, size_t bytes);
void submit_async2(Card &c);   // close + execute, no wait
void wait2(Card &c);           // host wait for the copy list
void launch(Card &c, Kernel &k, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1);
