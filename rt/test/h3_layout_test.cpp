// h3_layout_test.cpp -- native ref2va layout/schedule/noise vs the Ref2VA fixture.
//
//   ./build/h3_layout_test [--case ../out/case-Ref2VA-lineart]
//
// Builds the layout from the fixture's clean reference latent and sampling
// parameters, then checks:
//   * token tags and fp64 rotary positions against denoise_steps_0_b50;
//   * the 20-step video/audio sigma and timestep schedules
//     (MiniMaxH3Scheduler with the fixture's 21 sigma grid points);
//   * condition-row noise (same clean reference latent, seed 42, 0.999),
//     target video noise and target audio noise against x_in_0/a_x_in_0.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "../src/h3_layout.h"
#include "../src/json_value.h"
#include "../src/real_io.h"
#include "../src/torch_rng.h"

static int failures = 0;

static void check(bool ok, const char *what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what);
    }
}

static std::vector<float> load_f32(const std::string &path, std::vector<int64_t> *shape = nullptr) {
    NpyArray a;
    std::string err;
    if (!npy_read(path, a, err)) {
        std::printf("FAIL read %s: %s\n", path.c_str(), err.c_str());
        ++failures;
        return {};
    }
    if (a.dtype != NpDtype::F32) {
        std::printf("FAIL %s is not f32\n", path.c_str());
        ++failures;
        return {};
    }
    if (shape) *shape = a.shape;
    return std::vector<float>(a.f32(), a.f32() + a.count());
}

static std::vector<int64_t> load_i64(const std::string &path) {
    NpyArray a;
    std::string err;
    if (!npy_read(path, a, err)) {
        std::printf("FAIL read %s: %s\n", path.c_str(), err.c_str());
        ++failures;
        return {};
    }
    if (a.dtype != NpDtype::I64) {
        std::printf("FAIL %s is not i64\n", path.c_str());
        ++failures;
        return {};
    }
    return std::vector<int64_t>(a.i64(), a.i64() + a.count());
}

static std::vector<double> load_f64(const std::string &path) {
    NpyArray a;
    std::string err;
    if (!npy_read(path, a, err)) {
        std::printf("FAIL read %s: %s\n", path.c_str(), err.c_str());
        ++failures;
        return {};
    }
    if (a.dtype != NpDtype::F64) {
        std::printf("FAIL %s is not f64\n", path.c_str());
        ++failures;
        return {};
    }
    return std::vector<double>(a.f64(), a.f64() + a.count());
}

static bool read_json_file(const std::string &path, json::Val &out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::printf("FAIL cannot open %s\n", path.c_str());
        ++failures;
        return false;
    }
    std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::string err;
    if (!json::parse(text.data(), text.size(), out, err)) {
        std::printf("FAIL parse %s: %s\n", path.c_str(), err.c_str());
        ++failures;
        return false;
    }
    return true;
}

static void check_layout_cases(const std::string &path) {
    json::Val root;
    if (!read_json_file(path, root)) return;
    const json::Val *cases = root.get("cases");
    if (!cases || cases->t != json::Val::ARR) {
        check(false, "layout cases array");
        return;
    }
    for (const auto &c : cases->arr) {
        const json::Val *name = c.get("name");
        const json::Val *text_tags = c.get("text_tags");
        const json::Val *blocks = c.get("blocks");
        if (!name || name->t != json::Val::STR || !text_tags ||
            text_tags->t != json::Val::ARR || !blocks || blocks->t != json::Val::ARR) {
            check(false, "layout case fields");
            continue;
        }
        std::vector<int32_t> tags(text_tags->arr.size());
        for (size_t i = 0; i < tags.size(); ++i)
            tags[i] = int32_t(text_tags->arr[i].num);
        h3::LayoutInput in;
        in.text_len = int(tags.size());
        in.text_token_tags = tags.data();
        in.target_latent_t = int(c.get("target_latent_t")->num);
        in.target_latent_h = int(c.get("target_latent_h")->num);
        in.target_latent_w = int(c.get("target_latent_w")->num);
        in.target_audio_t = int(c.get("target_audio_t")->num);
        auto parse_block = [&](const json::Val &b, bool keyframe) {
            h3::LayoutBlock lb;
            if (!b.get("kind") || b.get("kind")->t != json::Val::STR) {
                check(false, "layout block kind");
                return;
            }
            const std::string kind = b.get("kind")->str;
            if (kind == "image") lb.kind = h3::LayoutBlock::Kind::Image;
            else if (kind == "video") lb.kind = h3::LayoutBlock::Kind::Video;
            else if (kind == "audio") lb.kind = h3::LayoutBlock::Kind::Audio;
            else if (kind == "keyframe") lb.kind = h3::LayoutBlock::Kind::Keyframe;
            else {
                check(false, "layout block kind");
                return;
            }
            const json::Val *lt = b.get("latent_t");
            const json::Val *lh = b.get("latent_h");
            const json::Val *lw = b.get("latent_w");
            const json::Val *at = b.get("audio_t");
            const json::Val *fi = b.get("frame_index");
            if (lt) lb.latent_t = int(lt->num);
            if (lh) lb.latent_h = int(lh->num);
            if (lw) lb.latent_w = int(lw->num);
            if (at) lb.audio_t = int(at->num);
            if (fi) lb.frame_index = int(fi->num);
            if (keyframe) in.keyframes.push_back(lb);
            else in.blocks.push_back(lb);
        };
        for (const auto &b : blocks->arr) parse_block(b, false);
        if (const json::Val *kfs = c.get("keyframes")) {
            if (kfs->t != json::Val::ARR) {
                check(false, "layout keyframes array");
            } else {
                for (const auto &b : kfs->arr) parse_block(b, true);
            }
        }
        h3::Layout got;
        std::string err;
        if (!h3::build_layout(in, got, err)) {
            std::printf("FAIL layout case %s: %s\n", name->str.c_str(), err.c_str());
            ++failures;
            continue;
        }
        const std::string ctx = "layout " + name->str;
        const json::Val *ref_tags = c.get("tags");
        bool tag_ok = ref_tags && ref_tags->arr.size() == got.tags.size();
        for (size_t i = 0; tag_ok && i < got.tags.size(); ++i)
            tag_ok = got.tags[i] == int32_t(ref_tags->arr[i].num);
        check(tag_ok, (ctx + " tags").c_str());
        const json::Val *pos = c.get("positions");
        bool pos_ok = pos && pos->arr.size() == size_t(got.S_real);
        for (size_t r = 0; pos_ok && r < pos->arr.size(); ++r)
            for (int k = 0; k < 3; ++k)
                if (got.positions[r * 3 + k] != pos->arr[r].arr[k].num) {
                    std::printf("  %s position row %zu col %d: got %.17g ref %.17g\n",
                                name->str.c_str(), r, k, got.positions[r * 3 + k],
                                pos->arr[r].arr[k].num);
                    pos_ok = false;
                    break;
                }
        check(pos_ok, (ctx + " positions").c_str());
        const json::Val *vi = c.get("video_indices");
        bool vi_ok = vi && vi->arr.size() == got.video_indices.size();
        for (size_t i = 0; vi_ok && i < got.video_indices.size(); ++i)
            vi_ok = got.video_indices[i] == int32_t(vi->arr[i].num);
        check(vi_ok, (ctx + " video indices").c_str());
        const json::Val *ai = c.get("audio_indices");
        bool ai_ok = ai && ai->arr.size() == got.audio_indices.size();
        for (size_t i = 0; ai_ok && i < got.audio_indices.size(); ++i)
            ai_ok = got.audio_indices[i] == int32_t(ai->arr[i].num);
        check(ai_ok, (ctx + " audio indices").c_str());
        check(got.n_cond_video == int(c.get("n_cond_video")->num), (ctx + " n_cond_video").c_str());
        check(got.n_cond_audio == int(c.get("n_cond_audio")->num), (ctx + " n_cond_audio").c_str());
    }
    std::printf("layout cases: checked %zu\n", cases->arr.size());
}

int main(int argc, char **argv) {
    std::string case_dir = "../out/case-Ref2VA-lineart";
    std::string ref_dir = "test/ref/h3_frontend";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--case" && i + 1 < argc) case_dir = argv[++i];
        else if (a == "--ref" && i + 1 < argc) ref_dir = argv[++i];
        else {
            std::printf("unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    const std::string ladder = case_dir + "/denoise_steps_0_b50";
    const int text_len = 4113;
    auto text_tags64 = load_i64(case_dir + "/text_token_tags.npy");
    if (int(text_tags64.size()) != text_len) {
        std::printf("FAIL text_token_tags length %zu\n", text_tags64.size());
        return 1;
    }
    std::vector<int32_t> text_tags(text_tags64.begin(), text_tags64.end());

    h3::LayoutInput in;
    in.text_len = text_len;
    in.text_token_tags = text_tags.data();
    in.target_latent_t = 27;
    in.target_latent_h = 48;
    in.target_latent_w = 84;
    in.target_audio_t = 150;
    h3::LayoutBlock video;
    video.kind = h3::LayoutBlock::Kind::Video;
    video.latent_t = 27;
    video.latent_h = 48;
    video.latent_w = 84;
    video.audio_t = 0;
    in.blocks = {video};

    h3::Layout layout;
    std::string err;
    if (!h3::build_layout(in, layout, err)) {
        std::printf("FAIL layout: %s\n", err.c_str());
        return 1;
    }
    const auto ref_tags = load_i64(ladder + "/token_tags.npy");
    const auto ref_pos = load_f64(ladder + "/position_ids.npy");
    check(layout.tags.size() == ref_tags.size(), "layout tag count");
    for (size_t i = 0; i < layout.tags.size() && i < ref_tags.size(); ++i)
        if (layout.tags[i] != ref_tags[i]) {
            check(false, "layout tag value");
            break;
        }
    check(layout.positions.size() == ref_pos.size(), "layout position count");
    bool pos_ok = true;
    for (size_t i = 0; i < layout.positions.size() && i < ref_pos.size(); ++i)
        if (layout.positions[i] != ref_pos[i]) {
            if (pos_ok) {
                std::printf("  position diff at %zu: got %.17g ref %.17g\n", i,
                            layout.positions[i], ref_pos[i]);
            }
            pos_ok = false;
        }
    check(pos_ok, "layout fp64 positions");
    check(layout.n_cond_video == 27216, "layout condition video rows");
    check(layout.n_cond_audio == 0, "layout condition audio rows");
    check(layout.target_audio_start == 31329, "layout target audio start");
    check(layout.target_video_start == 31629, "layout target video start");
    check(layout.target_video_rows == 27216, "layout target video rows");
    check(layout.target_audio_rows == 300, "layout target audio rows");
    check(layout.video_runs.size() == 2 && layout.video_runs[0].lo == 4113 &&
              layout.video_runs[1].lo == 31629,
          "layout video runs");
    check(layout.audio_runs.size() == 1 && layout.audio_runs[0].lo == 31329,
          "layout audio run");

    // schedules (20 model evaluations -> 21 sigmas)
    {
        std::vector<float> sv, tv, sa, ta;
        h3::generate_schedule(20, 12.0, sv, tv);
        h3::generate_schedule(20, 3.0, sa, ta);
        // The fixture stores the schedules as npy arrays in schedule.npz.
        NpyArray z;
        for (const auto &name : {"sigmas_video", "timesteps_video", "sigmas_audio",
                                 "timesteps_audio"}) {
            std::string member = std::string(name) + ".npy";
            if (!npz_read(case_dir + "/schedule.npz", member, z, err)) {
                std::printf("FAIL schedule read %s: %s\n", member.c_str(), err.c_str());
                ++failures;
                continue;
            }
            std::vector<float> ref(z.f32(), z.f32() + z.count());
            const std::vector<float> &got = std::string(name) == "sigmas_video"   ? sv
                                            : std::string(name) == "timesteps_video" ? tv
                                            : std::string(name) == "sigmas_audio"   ? sa
                                                                                     : ta;
            bool same = got.size() == ref.size();
            for (size_t i = 0; same && i < got.size(); ++i) same = got[i] == ref[i];
            check(same, (std::string("schedule ") + name).c_str());
        }
    }

    // A second grid (51 sigma points / 50 evaluations) checks the PyTorch
    // half-split FMA linspace beyond the 20-step Ref2VA fixture.
    {
        std::vector<float> sv, tv, sa, ta;
        h3::generate_schedule(50, 12.0, sv, tv);
        h3::generate_schedule(50, 3.0, sa, ta);
        for (const auto &name : {"sigmas_video", "timesteps_video", "sigmas_audio",
                                 "timesteps_audio"}) {
            const std::string member = std::string(name) + ".npy";
            NpyArray z;
            if (!npz_read(ref_dir + "/schedule_51.npz", member, z, err)) {
                std::printf("FAIL schedule_51 read %s: %s\n", member.c_str(), err.c_str());
                ++failures;
                continue;
            }
            std::vector<float> ref(z.f32(), z.f32() + z.count());
            const std::vector<float> &got = std::string(name) == "sigmas_video"     ? sv
                                            : std::string(name) == "timesteps_video" ? tv
                                            : std::string(name) == "sigmas_audio"    ? sa
                                                                                     : ta;
            bool same = got.size() == ref.size();
            for (size_t i = 0; same && i < got.size(); ++i) same = got[i] == ref[i];
            check(same, (std::string("schedule_51 ") + name).c_str());
        }
    }

    // noise: condition video (seed 42, 0.999), then target video, then target audio.
    {
        std::vector<int64_t> shape;
        auto clean = load_f32(case_dir + "/reference_latents.npy", &shape);
        if (clean.size() != size_t(24 * 27 * 48 * 84)) {
            std::printf("FAIL reference_latents shape\n");
            return 1;
        }
        const auto x_ref = load_f32(ladder + "/x_in_0.npy");
        const auto a_ref = load_f32(ladder + "/a_x_in_0.npy");
        TorchRng rng(42);
        std::vector<float> cond_noise(clean.size());
        rng.normal_fill(cond_noise);
        h3::NoiseMix mix(0.999);
        for (size_t i = 0; i < clean.size(); ++i)
            cond_noise[i] = mix.apply(clean[i], cond_noise[i]);
        std::vector<float> cond_rows;
        if (!h3::patchify_video_latent(cond_noise.data(), 24, 27, 48, 84, 1, 2, 2,
                                       cond_rows, err)) {
            std::printf("FAIL patchify condition: %s\n", err.c_str());
            return 1;
        }
        bool cond_ok = cond_rows.size() == size_t(27216) * 96;
        for (size_t i = 0; cond_ok && i < cond_rows.size(); ++i)
            if (cond_rows[i] != x_ref[i]) {
                std::printf("  condition row diff at %zu: got %.9g (%08x) ref %.9g (%08x)\n",
                            i, cond_rows[i], *(unsigned *)&cond_rows[i], x_ref[i],
                            *(unsigned *)&x_ref[i]);
                cond_ok = false;
            }
        check(cond_ok, "condition visual rows vs x_in_0");

        std::vector<float> target_latent(clean.size());
        rng.normal_fill(target_latent);
        std::vector<float> target_rows;
        h3::patchify_video_latent(target_latent.data(), 24, 27, 48, 84, 1, 2, 2,
                                  target_rows, err);
        bool target_ok = target_rows.size() == size_t(27216) * 96;
        for (size_t i = 0; target_ok && i < target_rows.size(); ++i)
            target_ok = target_rows[i] == x_ref[size_t(27216) * 96 + i];
        check(target_ok, "target video rows vs x_in_0");

        std::vector<float> audio_noise(size_t(300) * 32);
        rng.normal_fill(audio_noise);
        bool audio_ok = audio_noise.size() == a_ref.size();
        for (size_t i = 0; audio_ok && i < audio_noise.size(); ++i)
            audio_ok = audio_noise[i] == a_ref[i];
        check(audio_ok, "target audio rows vs a_x_in_0");
    }

    check_layout_cases(ref_dir + "/layout_cases.json");

    if (failures) {
        std::printf("h3_layout_test: %d FAILURE(S)\n", failures);
        return 1;
    }
    std::printf("h3_layout_test: OK\n");
    return 0;
}
