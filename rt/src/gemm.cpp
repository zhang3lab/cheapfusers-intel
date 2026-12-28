// gemm.cpp -- cinfba scheme-B matmul on oneDNN's Level Zero engine.
#include "gemm.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <map>

#include "l0.h"
#include "oneapi/dnnl/dnnl.hpp"
#include "oneapi/dnnl/dnnl_ze.hpp"

using namespace dnnl;

extern "C" dnnl_status_t dnnl_impl_gpu_intel_set_kernel_override(
        dnnl_primitive_attr_t attr, const char *kernel);

std::string cinfba_token(int K, int N, int h) {
    // bench_cinfba_escape_qkv_out.sh: QKV (K=5376, N=21504) uses k64,
    // out (K=7168, N=5376) uses k128; FF gate/up shares QKV's K, FF down
    // shares out's K.
    const int ksplit = (K == 7168 || K == 14336) ? 128 : 64;
    (void)N;
    std::string t = fmt("gemm [fB]BS T@4N@4N 32 32 1 0 sS64#8,0{cc} sB16#0,4{cc} "
                        "sB#8,0{cc/bb} cab4x2 ks16 wg 8x8 sys ci esc dw kc1 xaf fx k%d "
                        "grf256 sn vav di dm sr cc bo fm pab bm262144 bn786432 bk16777216",
            ksplit);
    // cinfba's exponent window centre, per tensor (the `ch` strategy token)
    if (h) t += fmt(" ch%d", h);
    return t;
}

struct Gemm::Impl {
    struct Prim {
        std::unique_ptr<matmul::primitive_desc> pd;
        std::unique_ptr<matmul> prim;
        std::unique_ptr<memory> scales;
        memory::dim kg = 0;
        bool has_bias = false;
        memory::desc md_bias;
    };
    std::unique_ptr<engine> eng;
    std::unique_ptr<stream> strm;
    ze_driver_handle_t drv = nullptr;
    ze_context_handle_t ctx = nullptr;
    ze_device_handle_t dev = nullptr;
    ze_command_list_handle_t imm = nullptr;
    bool ok = false;
    bool dst_bf16 = false;
    double last_ms = 0;
    double last_setup_ms = 0;
    std::map<std::string, std::unique_ptr<Prim>> prims;
    Prim &ensure_cinfba(int M, int K, int N, bool f32out, int h, float wscale, bool has_bias);
    Prim &ensure_plain(int M, int K, int N, int adt, int wdt, int cdt, int wlayout,
            bool has_bias, const char *token);
};

// Primitive setup is the expensive part of the first GEMM of a shape (oneDNN
// JIT + gemmstone kernel selection: ~3 s for the prelude projection alone).
// ensure_* is shared by run/run_plain and the explicit prepare_* prewarm path.
Gemm::Impl::Prim &Gemm::Impl::ensure_cinfba(int M, int K, int N, bool f32out, int h, float wscale,
        bool has_bias) {
    engine &eng = *this->eng;
    uint64_t key = (uint64_t(has_bias) << 63) | (uint64_t(f32out) << 62) | (uint64_t(h) << 56) |
                   (uint64_t(M) << 40) | (uint64_t(K) << 20) | uint64_t(N);
    const std::string pkey = fmt("%016llx|", (unsigned long long)key);
    auto it = prims.find(pkey);
    if (it != prims.end()) return *it->second;
    auto md_src = memory::desc({M, K}, memory::data_type::bf16, memory::format_tag::ab);
    auto md_wei = memory::desc(memory::dims{K, N}, memory::data_type::u4,
                               memory::dims{1, memory::dim(3) * K});
    auto md_dst = memory::desc({M, N}, f32out ? memory::data_type::f32 : memory::data_type::bf16,
            memory::format_tag::ab);
    primitive_attr attr;
    attr.set_scales(DNNL_ARG_WEIGHTS, /*mask=*/2, /*groups=*/{64, 1},
            memory::data_type::bf16, /*is_on_host=*/false,
            quantization_mode::static_sazp);
    attr.set_fpmath_mode(fpmath_mode::bf16, /*apply_to_int=*/true);
    std::string tok = cinfba_token(K, N, h);
    dnnl_impl_gpu_intel_set_kernel_override(attr.get(), tok.c_str());
    if (has_bias) {
        // C = A*W + bias: a binary post-op on a {1,N} descriptor (broadcast over
        // M), applied by the gemmstone epilogue before the destination rounding.
        // The bias is in the destination dtype, exactly as run_plain().
        const memory::desc md_bias({1, N}, f32out ? memory::data_type::f32
                                                  : memory::data_type::bf16,
                memory::format_tag::ab);
        post_ops po;
        po.append_binary(algorithm::binary_add, md_bias);
        attr.set_post_ops(po);
    }
    auto p = std::unique_ptr<Prim>(new Prim);
    p->pd.reset(new matmul::primitive_desc(eng, md_src, md_wei, md_dst, attr));
    p->prim.reset(new matmul(*p->pd));
    if (std::getenv("RT_GEMM_PRINT_IMPL"))
        std::fprintf(stderr, "GEMM cinfba M=%d K=%d N=%d h=%d bias=%d impl=%s\n", M, K, N, h,
                     int(has_bias), p->pd->impl_info_str());
    p->kg = (K + 63) / 64;
    p->has_bias = has_bias;
    if (has_bias)
        p->md_bias = memory::desc({1, N}, f32out ? memory::data_type::f32
                                                 : memory::data_type::bf16,
                memory::format_tag::ab);
    auto sc_md = memory::desc({p->kg, N}, memory::data_type::bf16, memory::format_tag::ab);
    std::vector<uint16_t> ones(size_t(p->kg) * N, f32_to_bf16(wscale));
    p->scales.reset(new memory(sc_md, eng));
    void *sp = p->scales->map_data();
    std::memcpy(sp, ones.data(), ones.size() * 2);
    p->scales->unmap_data(sp);
    return *prims.emplace(pkey, std::move(p)).first->second;
}

Gemm::Impl::Prim &Gemm::Impl::ensure_plain(int M, int K, int N, int adt, int wdt, int cdt,
        int wlayout, bool has_bias, const char *token) {
    engine &eng = *this->eng;
    auto dt = [](int t) {
        // 0 = f32, 1 = bf16, 2 = f16 (the VAE decoder's target dtype)
        return t == 2 ? memory::data_type::f16 : (t ? memory::data_type::bf16 : memory::data_type::f32);
    };
    uint64_t key = (1ull << 63) | (uint64_t(adt) << 61) | (uint64_t(wdt) << 59) |
                   (uint64_t(cdt) << 57) | (uint64_t(wlayout) << 56) |
                   (uint64_t(has_bias) << 55) | (uint64_t(M) << 40) |
                   (uint64_t(K) << 20) | uint64_t(N);
    // the token is part of the key: a pinned shape must not reuse (or be reused by)
    // the auto-selected primitive
    const std::string pkey = fmt("%016llx|%s", (unsigned long long)key, token ? token : "");
    auto it = prims.find(pkey);
    if (it != prims.end()) return *it->second;
    auto md_src = memory::desc({M, K}, dt(adt), memory::format_tag::ab);
    auto md_wei = memory::desc({K, N}, dt(wdt),
            wlayout ? memory::format_tag::ba : memory::format_tag::ab);
    auto md_dst = memory::desc({M, N}, dt(cdt), memory::format_tag::ab);
    primitive_attr attr;
    // oneDNN's Xe matmul may split K and reduce with atomics, which is not
    // reproducible run to run (a 1-ulp flip on ~1 % of the values, which then
    // flips bf16 roundings downstream).  The text stream is built by these
    // plain GEMMs, so they must be deterministic like the cinfba ones.
    attr.set_deterministic(true);
    // A gemmstone strategy token pins the implementation.  Two independent
    // reasons to offer it per call:
    //  * performance -- the bench/fp16_*_2026-12-11 tokens beat the auto choice
    //    by 1.5-1.7x on some shapes;
    //  * the auto choice may be an implementation that repacks its operands with
    //    a copy kernel and then relies on the command list being in-order.  That
    //    was a real bug here: l0.cpp created the queue without
    //    ZE_COMMAND_QUEUE_FLAG_IN_ORDER while stream_impl_t::init_flags() assumes
    //    in_order unconditionally, so on the gate+up shape the GEMM read a packed
    //    panel that was not finished (a 4-row x ~8k-column band of wrong output,
    //    4/400 calls, up to 40/40 on a neighbouring shape).  Fixed by the queue
    //    flag; the pinned kernel does not repack, so it cannot be hit again.
    //    See docs/ISSUE_onednn_immediate_list_race.md.
    if (token) dnnl_impl_gpu_intel_set_kernel_override(attr.get(), token);
    if (has_bias) {
        // C = A*W + bias: a binary post-op on a {1,N} descriptor (broadcast
        // over M).  The bias must be in the destination dtype; oneDNN applies
        // it inside the GEMM kernel, so there is no extra pass over C.
        const memory::desc md_bias({1, N}, dt(cdt), memory::format_tag::ab);
        post_ops po;
        po.append_binary(algorithm::binary_add, md_bias);
        attr.set_post_ops(po);
    }
    auto p = std::unique_ptr<Prim>(new Prim);
    p->pd.reset(new matmul::primitive_desc(eng, md_src, md_wei, md_dst, attr));
    p->prim.reset(new matmul(*p->pd));
    if (std::getenv("RT_GEMM_PRINT_IMPL"))
        std::fprintf(stderr, "GEMM plain M=%d K=%d N=%d token=%s impl=%s\n", M, K, N,
                     token ? token : "auto", p->pd->impl_info_str());
    p->kg = 0;
    p->has_bias = has_bias;
    if (p->has_bias) p->md_bias = memory::desc({1, N}, dt(cdt), memory::format_tag::ab);
    return *prims.emplace(pkey, std::move(p)).first->second;
}

Gemm::Gemm() : impl_(new Impl) {}
Gemm::~Gemm() { shutdown(); }

bool Gemm::enabled() const { return impl_->ok; }
bool Gemm::dst_bf16() const { return impl_->dst_bf16; }
double Gemm::last_ms() const { return impl_->last_ms; }
double Gemm::last_setup_ms() const { return impl_->last_setup_ms; }

void Gemm::init(Card &card, ze_driver_handle_t drv, ze_context_handle_t ctx) {
    Impl &I = *impl_;
    I.drv = drv;
    I.ctx = ctx;
    I.dev = card.dev;
    I.imm = card.imm;
    setenv("ONEDNN_GEMM_WALK_SKIP_AUTO", "1", 0);
    setenv("ONEDNN_CINFBA_HREP", "0x40404040", 0);  // H = 64 stream ABI
    I.dst_bf16 = gemm_dst_bf16();
    logf("GEMM: dst = %s%s", I.dst_bf16 ? "bf16 (no cast kernel)" : "f32 + cast",
            I.dst_bf16 ? "" : "  [RT_GEMM_DST=f32]");
    try {
        I.eng.reset(new engine(ze_interop::make_engine(drv, I.dev, ctx)));
        I.strm.reset(new stream(ze_interop::make_stream(*I.eng, I.imm)));
        I.ok = true;
    } catch (const std::exception &e) {
        logf("GEMM: oneDNN ZE engine unavailable: %s", e.what());
        I.ok = false;
    }
}

void Gemm::shutdown() {
    if (!impl_) return;
    impl_->prims.clear();
    impl_->strm.reset();
    impl_->eng.reset();
}

void Gemm::prepare(int M, int K, int N, int dst_f32, int h, bool has_bias) {
    Impl &I = *impl_;
    if (!I.ok) die("GEMM not initialised");
    const bool f32out = dst_f32 < 0 ? !I.dst_bf16 : (dst_f32 != 0);
    I.ensure_cinfba(M, K, N, f32out, h, wscale_, has_bias);
}

void Gemm::prepare_plain(int M, int K, int N, int adt, int wdt, int cdt, int wlayout,
        bool has_bias, const char *token) {
    Impl &I = *impl_;
    if (!I.ok) die("GEMM not initialised");
    I.ensure_plain(M, K, N, adt, wdt, cdt, wlayout, has_bias, token);
}

void Gemm::run(void *a_dev, void *w_dev, void *c_dev, int M, int K, int N, int dst_f32, int h,
        void *bias_dev) {
    Impl &I = *impl_;
    if (!I.ok) die("GEMM not initialised");
    engine &eng = *I.eng;
    stream &st = *I.strm;
    const bool f32out = dst_f32 < 0 ? !I.dst_bf16 : (dst_f32 != 0);
    Impl::Prim &P = I.ensure_cinfba(M, K, N, f32out, h, wscale_, bias_dev != nullptr);
    auto a = ze_interop::make_memory(P.pd->src_desc(), eng, a_dev);
    auto w = ze_interop::make_memory(P.pd->weights_desc(), eng, w_dev);
    auto c = ze_interop::make_memory(P.pd->dst_desc(), eng, c_dev);
    std::unordered_map<int, memory> args = {{DNNL_ARG_SRC, a}, {DNNL_ARG_WEIGHTS, w},
            {DNNL_ARG_DST, c}, {DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, *P.scales}};
    if (P.has_bias) {
        auto b = ze_interop::make_memory(P.md_bias, eng, bias_dev);
        args.insert({DNNL_ARG_ATTR_MULTIPLE_POST_OP(0) | DNNL_ARG_SRC_1, b});
    }
    double t0 = now_ms();
    P.prim->execute(st, args);
    st.wait();
    I.last_ms = now_ms() - t0;
}

void Gemm::run_plain(void *a_dev, void *w_dev, void *c_dev, int M, int K, int N, int adt, int wdt,
        int cdt, int wlayout, void *bias_dev, const char *token) {
    Impl &I = *impl_;
    const double tsetup = now_ms();
    if (!I.ok) die("GEMM not initialised");
    engine &eng = *I.eng;
    stream &st = *I.strm;
    Impl::Prim &P = I.ensure_plain(M, K, N, adt, wdt, cdt, wlayout, bias_dev != nullptr, token);
    auto a = ze_interop::make_memory(P.pd->src_desc(), eng, a_dev);
    auto w = ze_interop::make_memory(P.pd->weights_desc(), eng, w_dev);
    auto c = ze_interop::make_memory(P.pd->dst_desc(), eng, c_dev);
    std::unordered_map<int, memory> args = {{DNNL_ARG_SRC, a}, {DNNL_ARG_WEIGHTS, w},
            {DNNL_ARG_DST, c}};
    if (P.has_bias) {
        auto b = ze_interop::make_memory(P.md_bias, eng, bias_dev);
        args.insert({DNNL_ARG_ATTR_MULTIPLE_POST_OP(0) | DNNL_ARG_SRC_1, b});
    }
    I.last_setup_ms = now_ms() - tsetup;
    // diagnostic (RESEARCH §16.8): a memory-ranges barrier over A and C, appended
    // to the immediate list right before the GEMM.  It invalidates the caches for
    // exactly those ranges; if the jitter is a stale-cache read of A this kills
    // it, and if it is arithmetic it changes nothing.
    static const int range_barrier = getenv("RT_GEMM_RANGE_BARRIER")
            ? atoi(getenv("RT_GEMM_RANGE_BARRIER")) : 0;
    if (range_barrier) {
        const size_t es = adt == 0 ? 4 : 2;
        size_t sizes[2] = {size_t(M) * K * es, size_t(M) * N * es};
        const void *ranges[2] = {a_dev, c_dev};
        // 1 = A only, 2 = A and C
        zeCommandListAppendMemoryRangesBarrier(I.imm, range_barrier > 1 ? 2 : 1, sizes, ranges,
                nullptr, 0, nullptr);
    }
    double t0 = now_ms();
    P.prim->execute(st, args);
    st.wait();
    I.last_ms = now_ms() - t0;
}
