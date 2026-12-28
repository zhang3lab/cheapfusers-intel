// l0.cpp -- Level Zero setup, buffers, kernel/module loading, op submission.
#include "l0.h"

#include <sys/mman.h>
#include <sys/stat.h>

#include <fstream>
#include <iterator>
#include <mutex>

size_t g_dev_bytes = 0;
size_t g_host_pinned_bytes = 0;
size_t g_dev_peak_bytes = 0;
size_t g_host_pinned_peak_bytes = 0;

void Ze::init(int ncards) {
    ZECK(zeInit(ZE_INIT_FLAG_GPU_ONLY));
    uint32_t nd = 0;
    ZECK(zeDriverGet(&nd, nullptr));
    if (nd == 0) die("no Level Zero driver");
    std::vector<ze_driver_handle_t> drv(nd);
    ZECK(zeDriverGet(&nd, drv.data()));
    driver = drv[0];

    ze_context_desc_t cd = {ZE_STRUCTURE_TYPE_CONTEXT_DESC};
    ZECK(zeContextCreate(driver, &cd, &ctx));

    for (uint32_t i = 0; i < nd; ++i) {
        uint32_t nc = 0;
        if (zeDeviceGet(drv[i], &nc, nullptr) != ZE_RESULT_SUCCESS) continue;
        std::vector<ze_device_handle_t> ds(nc);
        zeDeviceGet(drv[i], &nc, ds.data());
        for (uint32_t j = 0; j < nc && (int)cards.size() < ncards; ++j) {
            ze_device_properties_t p = {ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES};
            zeDeviceGetProperties(ds[j], &p);
            if (p.type != ZE_DEVICE_TYPE_GPU) continue;
            uint32_t nm = 0;
            zeDeviceGetMemoryProperties(ds[j], &nm, nullptr);
            std::vector<ze_device_memory_properties_t> mp(nm);
            for (uint32_t m = 0; m < nm; ++m) {
                mp[m] = {ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES, nullptr, 0, {0}, 0};
            }
            zeDeviceGetMemoryProperties(ds[j], &nm, mp.data());
            Card c;
            c.index = (int)cards.size();
            c.dev = ds[j];
            c.ctx = ctx;
            c.name = p.name;
            c.eu = p.numEUsPerSubslice * p.numSubslicesPerSlice * p.numSlices;
            c.mem_bytes = nm ? mp[0].totalSize : 0;

            ze_command_queue_desc_t qd = {ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC};
            qd.ordinal = 0;
            qd.index = 0;
            // oneDNN 的 stream_impl_t::init_flags() 对"应用传进来的 command list"
            // 无条件标记为 in_order（它自己的注释写着 ze API 查不出来），于是
            // src/gpu/intel/gemm/jit_xe_hp_systolic.cpp 的 pack kernel 与紧随其后的
            // GEMM 之间不插任何事件。只有队列真的保证了 in-order 才成立 —— 不带这个
            // flag 时两者会重叠：pack 出来的面板还没写完，GEMM 就读了，输出错一片
            // （实测 40/40 次，最大 1.2% 的元素错，且数值确实算错）。
            // 带上之后同一份代码 0/40。详见 docs/ISSUE_onednn_gemm_pack_race.md。
            qd.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
            qd.mode = ZE_COMMAND_QUEUE_MODE_DEFAULT;
            qd.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
            ZECK(zeCommandQueueCreate(ctx, c.dev, &qd, &c.queue));
            ZECK(zeCommandListCreateImmediate(ctx, c.dev, &qd, &c.imm));
            ze_command_list_desc_t ld = {ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC};
            // Regular command lists are not ordered by default.  The card's
            // custom OpenCL kernels are appended without per-command events,
            // so enforce in-order execution explicitly.  Without this the
            // vision tower can run the LayerNorm before its input add/GEMM and
            // the image pooler varies across processes (5.15-5.93%).  The
            // immediate oneDNN list has the equivalent queue flag above.
            ld.flags = ZE_COMMAND_LIST_FLAG_IN_ORDER;
            ld.commandQueueGroupOrdinal = 0;
            ZECK(zeCommandListCreate(ctx, c.dev, &ld, &c.batch));

            ze_event_pool_desc_t epd = {ZE_STRUCTURE_TYPE_EVENT_POOL_DESC};
            epd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
            epd.count = 1;
            ZECK(zeEventPoolCreate(ctx, &epd, 1, &c.dev, &c.pool));
            ze_event_desc_t ed = {ZE_STRUCTURE_TYPE_EVENT_DESC};
            ed.index = 0;
            ed.signal = ZE_EVENT_SCOPE_FLAG_HOST;
            ed.wait = ZE_EVENT_SCOPE_FLAG_HOST;
            ZECK(zeEventCreate(c.pool, &ed, &c.ev));
            ze_fence_desc_t fd = {ZE_STRUCTURE_TYPE_FENCE_DESC};
            fd.flags = 0;
            ZECK(zeFenceCreate(c.queue, &fd, &c.fence));
            // second queue on the copy-only group, if the device has one
            uint32_t ng = 0;
            if (zeDeviceGetCommandQueueGroupProperties(c.dev, &ng, nullptr) == ZE_RESULT_SUCCESS
                    && ng > 1) {
                std::vector<ze_command_queue_group_properties_t> g(ng);
                std::memset(g.data(), 0, ng * sizeof(g[0]));
                for (uint32_t k = 0; k < ng; ++k)
                    g[k].stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
                zeDeviceGetCommandQueueGroupProperties(c.dev, &ng, g.data());
                for (uint32_t k = 0; k < ng; ++k) {
                    const bool copy_only = (g[k].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY)
                            && !(g[k].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE);
                    if (!copy_only || g[k].numQueues == 0) continue;
                    ze_command_queue_desc_t qd2 = qd;
                    qd2.ordinal = k;
                    if (zeCommandQueueCreate(ctx, c.dev, &qd2, &c.queue2) != ZE_RESULT_SUCCESS)
                        break;
                    ze_command_list_desc_t ld2 = {ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC};
                    ld2.flags = ZE_COMMAND_LIST_FLAG_IN_ORDER;
                    ld2.commandQueueGroupOrdinal = k;
                    if (zeCommandListCreate(ctx, c.dev, &ld2, &c.batch2) != ZE_RESULT_SUCCESS)
                        break;
                    if (zeFenceCreate(c.queue2, &fd, &c.fence2) != ZE_RESULT_SUCCESS) break;
                    c.has_copy_queue = true;
                    break;
                }
            }
            cards.push_back(c);
        }
    }
    if (cards.empty()) die("no GPU device found");
}

void Ze::shutdown() {
    for (auto &c : cards) {
        if (c.fence2) zeFenceDestroy(c.fence2);
        if (c.batch2) zeCommandListDestroy(c.batch2);
        if (c.queue2) zeCommandQueueDestroy(c.queue2);
        if (c.fence) zeFenceDestroy(c.fence);
        if (c.ev) zeEventDestroy(c.ev);
        if (c.pool) zeEventPoolDestroy(c.pool);
        if (c.batch) zeCommandListDestroy(c.batch);
        if (c.imm) zeCommandListDestroy(c.imm);
        if (c.queue) zeCommandQueueDestroy(c.queue);
    }
    cards.clear();
    if (ctx) zeContextDestroy(ctx);
    ctx = nullptr;
}

Buf &Buf::operator=(Buf &&o) noexcept {
    if (this != &o) {
        free();
        p = o.p; bytes = o.bytes; kind = o.kind; dev = o.dev; ctx = o.ctx;
        o.p = nullptr; o.bytes = 0; o.kind = NONE; o.dev = nullptr; o.ctx = nullptr;
    }
    return *this;
}

void Buf::free() {
    if (!p) return;
    if (kind == PAGE) {
        ::free(p);
    } else if (kind == MAP) {
        ::munmap(p, bytes);
    } else {
        if (ctx) zeMemFree(ctx, p);
        if (kind == DEV) g_dev_bytes -= bytes;
        else g_host_pinned_bytes -= bytes;
    }
    p = nullptr;
    bytes = 0;
    kind = NONE;
    ctx = nullptr;
}

void Buf::dev_alloc(Ze &z, ze_device_handle_t d, size_t n, const char *tag) {
    free();
    n = (n + 4095) & ~size_t(4095);
    if (n == 0) n = 4096;
    ze_device_mem_alloc_desc_t dd = {ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC};
    dd.flags = 0;
    dd.ordinal = 0;
    ZECK(zeMemAllocDevice(z.ctx, &dd, n, 4096, d, &p));
    bytes = n;
    kind = DEV;
    dev = d;
    ctx = z.ctx;
    g_dev_bytes += n;
    if (g_dev_bytes > g_dev_peak_bytes) g_dev_peak_bytes = g_dev_bytes;
    if (getenv("RT_VERBOSE_ALLOC"))
        logf("[alloc] dev %-10s %8.1f MiB", tag ? tag : "?", n / 1048576.0);
}

bool Buf::try_host_alloc(Ze &z, size_t n, const char *tag) {
    free();
    n = (n + 4095) & ~size_t(4095);
    if (n == 0) n = 4096;
    ze_host_mem_alloc_desc_t hd = {ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC};
    hd.flags = 0;
    ze_result_t r = zeMemAllocHost(z.ctx, &hd, n, 4096, &p);
    if (r != ZE_RESULT_SUCCESS) {
        p = nullptr;
        logf("[alloc] host %-10s %8.1f MiB FAILED (0x%x)", tag ? tag : "?", n / 1048576.0,
                (unsigned)r);
        return false;
    }
    bytes = n;
    kind = HOST;
    ctx = z.ctx;
    g_host_pinned_bytes += n;
    if (g_host_pinned_bytes > g_host_pinned_peak_bytes)
        g_host_pinned_peak_bytes = g_host_pinned_bytes;
    if (getenv("RT_VERBOSE_ALLOC"))
        logf("[alloc] host %-10s %8.1f MiB", tag ? tag : "?", n / 1048576.0);
    return true;
}

void Buf::host_alloc(Ze &z, size_t n, const char *tag) {
    if (!try_host_alloc(z, n, tag)) die("zeMemAllocHost %zu bytes (%s) failed", n, tag);
}

void Buf::page_alloc(size_t n, const char *tag) {
    free();
    void *q = nullptr;
    if (posix_memalign(&q, 4096, n)) die("posix_memalign %zu failed", n);
    p = q;
    bytes = n;
    kind = PAGE;
    if (getenv("RT_VERBOSE_ALLOC")) logf("[alloc] page %-10s %8.1f MiB", tag ? tag : "?", n / 1048576.0);
}

void Module::load(Ze &z, ze_device_handle_t dev, const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) die("cannot open kernel binary %s", path.c_str());
    std::vector<uint8_t> bin((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (bin.empty()) die("empty kernel binary %s", path.c_str());
    ze_module_desc_t md = {ZE_STRUCTURE_TYPE_MODULE_DESC};
    md.format = ZE_MODULE_FORMAT_NATIVE;
    md.inputSize = bin.size();
    md.pInputModule = bin.data();
    md.pBuildFlags = nullptr;
    md.pConstants = nullptr;
    ZECK(zeModuleCreate(z.ctx, dev, &md, &mod, nullptr));
}

void Module::destroy() {
    for (auto k : kernels)
        if (k) zeKernelDestroy(k);
    kernels.clear();
    if (mod) zeModuleDestroy(mod);
    mod = nullptr;
}

ze_kernel_handle_t Module::kernel(const char *name) {
    ze_kernel_desc_t kd = {ZE_STRUCTURE_TYPE_KERNEL_DESC};
    kd.flags = 0;
    kd.pKernelName = name;
    ze_kernel_handle_t k = nullptr;
    ZECK(zeKernelCreate(mod, &kd, &k));
    kernels.push_back(k);
    return k;
}

void Kernel::group_size(uint32_t x, uint32_t y, uint32_t z) const {
    ZECK(zeKernelSetGroupSize(k, x, y, z));
}
void Kernel::arg_ptr(int i, void *p) const {
    ZECK(zeKernelSetArgumentValue(k, i, sizeof(void *), &p));
}
void Kernel::arg_u32(int i, uint32_t v) const {
    ZECK(zeKernelSetArgumentValue(k, i, sizeof(uint32_t), &v));
}
void Kernel::arg_i32(int i, int32_t v) const {
    ZECK(zeKernelSetArgumentValue(k, i, sizeof(int32_t), &v));
}
void Kernel::arg_f32(int i, float v) const {
    ZECK(zeKernelSetArgumentValue(k, i, sizeof(float), &v));
}
void Kernel::arg_u64(int i, uint64_t v) const {
    ZECK(zeKernelSetArgumentValue(k, i, sizeof(uint64_t), &v));
}

void batch_reset(Card &c) { ZECK(zeCommandListReset(c.batch)); }

void submit_wait(Card &c) {
    ZECK(zeCommandListClose(c.batch));
    ZECK(zeCommandQueueExecuteCommandLists(c.queue, 1, &c.batch, c.fence));
    ZECK(zeFenceHostSynchronize(c.fence, UINT64_MAX));
    ZECK(zeFenceReset(c.fence));
    ZECK(zeCommandListReset(c.batch));
}

// The driver may run a copy on the blitter and the surrounding kernels on the
// compute engine; command-list order alone does not create the engine-to-engine
// wait.  An explicit append barrier before/after every copy does.
static void engine_barrier(Card &c) {
    ZECK(zeCommandListAppendBarrier(c.batch, nullptr, 0, nullptr));
}

static void copy_ck(Card &c, void *dst, const void *src, size_t bytes, const char *what) {
    if (!bytes) return;
    engine_barrier(c);
    ze_result_t r = zeCommandListAppendMemoryCopy(c.batch, dst, src, bytes, nullptr, 0, nullptr);
    if (r) {
        ze_memory_allocation_properties_t dap = {ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES};
        ze_memory_allocation_properties_t sap = {ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES};
        ze_result_t rd = zeMemGetAllocProperties(c.ctx, dst, &dap, nullptr);
        ze_result_t rs = zeMemGetAllocProperties(c.ctx, src, &sap, nullptr);
        die("%s copy %zu B off=%zu (dst %p type=%d rd=0x%x src %p type=%d rs=0x%x) -> 0x%x",
                what, bytes, (size_t)0, dst, (int)dap.type, (unsigned)rd, src, (int)sap.type,
                (unsigned)rs, (unsigned)r);
    }
    engine_barrier(c);
}
void copy_h2d(Card &c, void *dst, const void *src, size_t bytes) { copy_ck(c, dst, src, bytes, "H2D"); }
void copy_d2h_nb(Card &c, void *dst, const void *src, size_t bytes) {
    if (!bytes) return;
    ZECK(zeCommandListAppendMemoryCopy(c.batch, dst, src, bytes, nullptr, 0, nullptr));
}
void copy_d2h(Card &c, void *dst, const void *src, size_t bytes) { copy_ck(c, dst, src, bytes, "D2H"); }
void copy_d2d(Card &c, void *dst, const void *src, size_t bytes) { copy_ck(c, dst, src, bytes, "D2D"); }

void dev_barrier(Card &c) { ZECK(zeCommandListAppendBarrier(c.batch, nullptr, 0, nullptr)); }

// ---- asynchronous copy list ------------------------------------------------
void copy2_reset(Card &c) {
    if (!c.has_copy_queue) return;
    ZECK(zeCommandListReset(c.batch2));
}
void copy2_h2d(Card &c, void *dst, const void *src, size_t bytes) {
    if (!bytes) return;
    if (!c.has_copy_queue) { copy_h2d(c, dst, src, bytes); return; }
    ZECK(zeCommandListAppendMemoryCopy(c.batch2, dst, src, bytes, nullptr, 0, nullptr));
}
void copy2_d2d(Card &c, void *dst, const void *src, size_t bytes) {
    if (!bytes) return;
    if (!c.has_copy_queue) { copy_d2d(c, dst, src, bytes); return; }
    ZECK(zeCommandListAppendMemoryCopy(c.batch2, dst, src, bytes, nullptr, 0, nullptr));
}

void submit_async2(Card &c) {
    if (!c.has_copy_queue) return;
    ZECK(zeCommandListClose(c.batch2));
    ZECK(zeCommandQueueExecuteCommandLists(c.queue2, 1, &c.batch2, c.fence2));
}
void wait2(Card &c) {
    if (!c.has_copy_queue) return;
    ZECK(zeFenceHostSynchronize(c.fence2, UINT64_MAX));
    ZECK(zeFenceReset(c.fence2));
}

void fill_zero(Card &c, void *dst, size_t bytes) {
    if (!bytes) return;
    uint8_t pattern = 0;
    ZECK(zeCommandListAppendMemoryFill(c.batch, dst, &pattern, 1, bytes, nullptr, 0, nullptr));
}

void launch(Card &c, Kernel &k, uint32_t gx, uint32_t gy, uint32_t gz) {
    ze_group_count_t gc = {gx, gy, gz};
    ZECK(zeCommandListAppendLaunchKernel(c.batch, k.k, &gc, nullptr, 0, nullptr));
}
