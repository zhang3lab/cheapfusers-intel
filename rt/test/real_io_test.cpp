// real_io_test.cpp -- unit test for the .npy/.npz/safetensors readers.
//
// Every check is against a value numpy/python produced, not against another C++
// code path: the readers are the only new IO surface of the real-input path.
#include <zlib.h>

#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "real_io.h"

static int g_fail = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

static const char *CASE = "/mnt/dache/cheapfusers/fixtures/h3/case-I2VA";
static const char *LADDER = "/mnt/dache/cheapfusers/fixtures/h3/case-I2VA/denoise_steps_57_b50_cuda_ladder";
static const char *MODEL = "/mnt/dache/models/MiniMax-H3/transformer";

// crc32 (zlib) of the raw payload: the expected values come from python's
// zlib.crc32 over the same bytes, so this proves the loader returns the file's
// bytes and not something plausible-looking.
static uint32_t crc(const void *p, size_t n) { return uint32_t(::crc32(0, (const Bytef *)p, uInt(n))); }

static void test_npy() {
    std::string err;
    NpyArray a;
    CHECK(npy_read(std::string(LADDER) + "/x_in_0.npy", a, err));
    if (a.dtype != NpDtype::F32 || a.shape.size() != 2) {
        std::printf("x_in_0: dtype %s shape %zu\n", np_dtype_name(a.dtype), a.shape.size());
        ++g_fail;
        return;
    }
    CHECK(a.shape[0] == 58464 && a.shape[1] == 96);
    std::printf("x_in_0.npy      : shape %" PRId64 "x%" PRId64 "  first %.9g %.9g  crc %08x\n",
            a.shape[0], a.shape[1], a.f32()[0], a.f32()[1], crc(a.data.data(), a.data.size()));
    CHECK(a.f32()[0] == 1.7637368440628052f);
    CHECK(a.f32()[1] == 1.7653064727783203f);
    CHECK(crc(a.data.data(), a.data.size()) == 0xdccf496bu);

    NpyArray tags;
    CHECK(npy_read(std::string(LADDER) + "/token_tags.npy", tags, err));
    CHECK(tags.dtype == NpDtype::I64);
    CHECK(tags.shape.size() == 1 && tags.shape[0] == 61039);
    CHECK(tags.i64()[0] == 1 && tags.i64()[5] == 1 && tags.i64()[6] == 0 && tags.i64()[1935] == 0 &&
          tags.i64()[2943] == 2 && tags.i64()[3583] == 0 && tags.i64()[61038] == 0);
    std::printf("token_tags.npy  : %" PRId64 " rows, segments ok\n", tags.shape[0]);

    NpyArray pos;
    CHECK(npy_read(std::string(LADDER) + "/position_ids.npy", pos, err));
    CHECK(pos.dtype == NpDtype::F64);
    CHECK(pos.shape.size() == 2 && pos.shape[0] == 61039 && pos.shape[1] == 3);
    std::printf("position_ids.npy: %" PRId64 "x3, first (%.1f %.1f %.1f) last (%.1f %.1f %.1f)\n",
            pos.shape[0], pos.f64()[0], pos.f64()[1], pos.f64()[2], pos.f64()[61038 * 3],
            pos.f64()[61038 * 3 + 1], pos.f64()[61038 * 3 + 2]);

    NpyArray av;
    CHECK(npy_read(std::string(LADDER) + "/a_x_in_0.npy", av, err));
    CHECK(av.shape.size() == 2 && av.shape[0] == 640 && av.shape[1] == 32);
    CHECK(av.f32()[0] == 0.921488881111145f);
    CHECK(crc(av.data.data(), av.data.size()) == 0xd4d38e69u);
    std::printf("a_x_in_0.npy    : %" PRId64 "x%" PRId64 "\n", av.shape[0], av.shape[1]);
}

static void test_npz() {
    std::string err;
    std::vector<std::string> names;
    CHECK(npz_list(std::string(CASE) + "/prompt_embeds_vision_bfloat16.npz", names, err));
    std::printf("prompt npz members:");
    for (auto &n : names) std::printf(" %s", n.c_str());
    std::printf("\n");

    NpyArray pe;
    CHECK(npz_read(std::string(CASE) + "/prompt_embeds_vision_bfloat16.npz", "prompt_embeds.npy", pe, err));
    CHECK(pe.dtype == NpDtype::F32);
    CHECK(pe.shape.size() == 2 && pe.shape[0] == 1935 && pe.shape[1] == 5120);
    std::printf("prompt_embeds   : %" PRId64 "x%" PRId64 "  crc %08x  (%.9g)\n", pe.shape[0],
            pe.shape[1], crc(pe.data.data(), pe.data.size()), pe.f32()[0]);
    CHECK(pe.f32()[0] == 2.171875f);
    CHECK(crc(pe.data.data(), pe.data.size()) == 0x60d86c66u);

    NpyArray kf;
    CHECK(npz_read(std::string(CASE) + "/keyframe_latent.npz", "condition_latent.npy", kf, err));
    CHECK(kf.dtype == NpDtype::F32);
    CHECK(kf.shape.size() == 4 && kf.shape[0] == 24 && kf.shape[1] == 1 && kf.shape[2] == 48 &&
          kf.shape[3] == 84);
    std::printf("keyframe_latent : 24x1x48x84  crc %08x  (%.9g)\n", crc(kf.data.data(), kf.data.size()),
            kf.f32()[0]);
    CHECK(kf.f32()[0] == 1.7666292190551758f);
    CHECK(crc(kf.data.data(), kf.data.size()) == 0xaa826cd5u);

    NpyArray sig;
    CHECK(npz_read(std::string(CASE) + "/schedule.npz", "sigmas_video.npy", sig, err));
    CHECK(sig.dtype == NpDtype::F32 && sig.shape.size() == 1 && sig.shape[0] == 50);
    CHECK(sig.f32()[0] == 1.0f && sig.f32()[1] == 0.998266875743866f && sig.f32()[49] == 0.0f);
    NpyArray ts;
    CHECK(npz_read(std::string(CASE) + "/schedule.npz", "timesteps_video.npy", ts, err));
    CHECK(ts.dtype == NpDtype::F32 && ts.shape.size() == 1 && ts.shape[0] == 49);
    CHECK(ts.f32()[0] == 0.0f && ts.f32()[1] == 0.0017331242561340332f);
    std::printf("schedule npz    : 50 sigmas / 49 timesteps, sigma[1] %.9g t[1] %.9g\n", sig.f32()[1],
            ts.f32()[1]);
}

static void test_st() {
    std::string err;
    StIndex idx;
    CHECK(idx.load(std::string(MODEL) + "/diffusion_pytorch_model.safetensors.index.json", err));
    std::printf("index.json      : %zu tensors\n", idx.map.size());
    CHECK(idx.map.size() == 638);
    CHECK(idx.shard_for("proj_in.weight") == "diffusion_pytorch_model-00001-of-00014.safetensors");
    CHECK(idx.shard_for("transformer_blocks.0.adaln_proj.linear.weight") ==
          "diffusion_pytorch_model-00001-of-00014.safetensors");
    auto blocks = idx.with_prefix("transformer_blocks.0.");
    CHECK(blocks.size() == 12);
    std::printf("block 0 keys:\n");
    for (auto &n : blocks) std::printf("   %s -> %s\n", n.c_str(), idx.shard_for(n).c_str());

    SafeTensors st;
    CHECK(st.open(std::string(MODEL) + "/diffusion_pytorch_model-00001-of-00014.safetensors", err));
    std::printf("shard 1         : %zu tensors\n", st.names.size());
    const StTensor *w = st.find("proj_in.weight");
    CHECK(w != nullptr);
    if (w) {
        CHECK(w->dtype == "F32");
        CHECK(w->shape.size() == 2 && w->shape[0] == 5376 && w->shape[1] == 96);
        std::printf("proj_in.weight  : %s %" PRId64 "x%" PRId64 "  crc %08x  (%.9g)\n", w->dtype.c_str(),
                w->rows(), w->cols(), crc(w->data, w->nbytes), ((const float *)w->data)[0]);
        CHECK(((const float *)w->data)[0] == 0.01540178433060646f);
        CHECK(crc(w->data, w->nbytes) == 0xc901c7abu);
        std::vector<float> f;
        CHECK(st_to_f32(*w, f, err));
        CHECK(f.size() == 5376 * 96 && f[0] == ((const float *)w->data)[0]);
    }
    const StTensor *a = st.find("transformer_blocks.0.adaln_proj.linear.weight");
    CHECK(a != nullptr);
    if (a) {
        CHECK(a->dtype == "BF16");
        CHECK(a->shape.size() == 2 && a->shape[0] == 96768 && a->shape[1] == 2688);
        std::printf("adaln block 0   : %s %" PRId64 "x%" PRId64 "  crc %08x\n", a->dtype.c_str(),
                a->rows(), a->cols(), crc(a->data, a->nbytes));
        CHECK(crc(a->data, a->nbytes) == 0x3d76ed49u);
        std::vector<uint16_t> b;
        CHECK(st_to_bf16(*a, b, err));
        CHECK(b.size() == 96768ull * 2688ull);
        CHECK(b[0] == ((const uint16_t *)a->data)[0]);
    }
    const StTensor *q = st.find("transformer_blocks.0.attn.norm_q.weight");
    CHECK(q != nullptr);
    if (q) std::printf("norm_q block 0  : %s %" PRId64 "\n", q->dtype.c_str(), q->rows());
}

static void test_write() {
    std::string err;
    std::vector<float> x(3 * 5);
    for (int i = 0; i < 15; ++i) x[i] = float(i) * 0.5f - 2.0f;
    std::string path = "/tmp/rt_real_io_test.npy";
    CHECK(npy_write_f32(path, x.data(), {3, 5}, err));
    NpyArray r;
    CHECK(npy_read(path, r, err));
    CHECK(r.dtype == NpDtype::F32 && r.shape.size() == 2 && r.shape[0] == 3 && r.shape[1] == 5);
    CHECK(std::memcmp(r.data.data(), x.data(), x.size() * 4) == 0);
    std::printf("npy write/read  : 3x5 round trip ok\n");
}

int main() {
    test_npy();
    test_npz();
    test_st();
    test_write();
    if (g_fail) {
        std::printf("FAILED: %d checks\n", g_fail);
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
