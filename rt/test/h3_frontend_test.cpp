// h3_frontend_test.cpp -- native H3 tokenizer/presentation vs HF references.
//
//   ./build/h3_frontend_test [--tokenizer DIR] [--ref DIR]
//
// Checks:
//   * Qwen2TokenizerFast(add_special_tokens=False) ids for labels, timestamps,
//     unicode/NFC and whitespace cases;
//   * H3 presentation ids/tags/Qwen mm types/get_rope_index positions for
//     synthetic image/video/audio requests;
//   * the existing T2VA/I2VA/Ref2VA conditioner fixtures (ids, positions,
//     visual positions and mm types);
//   * the diffusers 2 fps video sampling/timestamps for the Ref2VA reference.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "../src/h3_presentation.h"
#include "../src/h3_processor.h"
#include "../src/h3_tokenizer.h"
#include "../src/json_value.h"
#include "../src/real_io.h"

using namespace h3;

static int failures = 0;

static void check(bool ok, const std::string &what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what.c_str());
    }
}

static std::string read_text(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::printf("FAIL cannot open %s\n", path.c_str());
        ++failures;
        return {};
    }
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

static std::vector<uint8_t> read_bytes(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::printf("FAIL cannot open %s\n", path.c_str());
        ++failures;
        return {};
    }
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f),
                                std::istreambuf_iterator<char>());
}

static std::vector<uint16_t> load_u16(const std::string &path) {
    NpyArray a;
    std::string err;
    if (!npy_read(path, a, err)) {
        std::printf("FAIL read %s: %s\n", path.c_str(), err.c_str());
        ++failures;
        return {};
    }
    if (a.dtype != NpDtype::U16) {
        std::printf("FAIL %s: not u16\n", path.c_str());
        ++failures;
        return {};
    }
    return std::vector<uint16_t>(a.u16(), a.u16() + a.count());
}

static bool read_json_file(const std::string &path, json::Val &out) {
    const std::string text = read_text(path);
    std::string err;
    if (!json::parse(text.data(), text.size(), out, err)) {
        std::printf("FAIL parse %s: %s\n", path.c_str(), err.c_str());
        ++failures;
        return false;
    }
    return true;
}

static std::vector<int32_t> to_i32(const json::Val &v, const std::string &what) {
    std::vector<int32_t> out;
    if (v.t != json::Val::ARR) {
        check(false, what + ": expected array");
        return out;
    }
    for (const auto &x : v.arr) {
        if (x.t != json::Val::NUM) {
            check(false, what + ": expected number");
            return out;
        }
        out.push_back(int32_t(x.num));
    }
    return out;
}

static std::string join_ids(const std::vector<int32_t> &a, size_t n = 12) {
    std::string s;
    for (size_t i = 0; i < a.size() && i < n; ++i) {
        if (i) s += ",";
        s += std::to_string(a[i]);
    }
    return s;
}

static void check_i32(const std::string &name, const std::vector<int32_t> &got,
                      const std::vector<int32_t> &ref) {
    if (got == ref) return;
    ++failures;
    size_t at = 0;
    while (at < got.size() && at < ref.size() && got[at] == ref[at]) ++at;
    std::printf("FAIL %s: got %zu tokens, ref %zu, first diff at %zu (got %d ref %d)\n",
                name.c_str(), got.size(), ref.size(), at,
                at < got.size() ? got[at] : -1, at < ref.size() ? ref[at] : -1);
    std::printf("     got [%s] ... ref [%s] ...\n", join_ids(got).c_str(), join_ids(ref).c_str());
}

static void check_i64(const std::string &name, const std::vector<int64_t> &got,
                      const std::vector<int64_t> &ref) {
    if (got == ref) return;
    ++failures;
    size_t at = 0;
    while (at < got.size() && at < ref.size() && got[at] == ref[at]) ++at;
    std::printf("FAIL %s: got %zu values, ref %zu, first diff at %zu (got %lld ref %lld)\n",
                name.c_str(), got.size(), ref.size(), at,
                at < got.size() ? (long long)got[at] : -1LL,
                at < ref.size() ? (long long)ref[at] : -1LL);
}

static std::vector<int32_t> load_i32(const std::string &path) {
    NpyArray a;
    std::string err;
    if (!npy_read(path, a, err)) {
        std::printf("FAIL read %s: %s\n", path.c_str(), err.c_str());
        ++failures;
        return {};
    }
    if (a.dtype != NpDtype::I32) {
        std::printf("FAIL %s: not i32\n", path.c_str());
        ++failures;
        return {};
    }
    return std::vector<int32_t>(a.i32(), a.i32() + a.count());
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
        std::printf("FAIL %s: not i64\n", path.c_str());
        ++failures;
        return {};
    }
    return std::vector<int64_t>(a.i64(), a.i64() + a.count());
}

static H3Condition parse_condition(const json::Val &v, const std::string &ctx) {
    H3Condition c;
    const json::Val *type = v.get("type");
    const json::Val *ordinal = v.get("ordinal");
    if (!type || type->t != json::Val::STR || !ordinal || ordinal->t != json::Val::NUM) {
        check(false, ctx + ": condition needs type/ordinal");
        return c;
    }
    if (type->str == "image") c.type = H3ConditionType::Image;
    else if (type->str == "video") c.type = H3ConditionType::Video;
    else if (type->str == "audio") c.type = H3ConditionType::Audio;
    else check(false, ctx + ": unknown condition type " + type->str);
    c.ordinal = int(ordinal->num);
    if (const json::Val *grid = v.get("grid")) {
        if (grid->t != json::Val::ARR || grid->arr.size() != 3) {
            check(false, ctx + ": grid must have 3 entries");
        } else {
            c.grid = {int(grid->arr[0].num), int(grid->arr[1].num), int(grid->arr[2].num)};
        }
    }
    if (const json::Val *ts = v.get("timestamps")) {
        if (ts->t != json::Val::ARR) check(false, ctx + ": timestamps must be an array");
        else
            for (const auto &x : ts->arr) c.video_block_timestamps.push_back(x.num);
    }
    return c;
}

static H3Grid load_grid(const std::string &path) {
    const auto g = load_i64(path);
    if (g.size() != 3) {
        check(false, path + ": grid must have 3 values");
        return {};
    }
    return {int(g[0]), int(g[1]), int(g[2])};
}

int main(int argc, char **argv) {
    std::string tokenizer_dir = "/mnt/dache/models/MiniMax-H3/tokenizer";
    std::string refdir = "test/ref/h3_frontend";
    std::string qwen_ref = "test/ref/qwen3vl";
    std::string ref2va_ref = "test/ref/qwen3vl_ref2va";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--tokenizer" && i + 1 < argc) tokenizer_dir = argv[++i];
        else if (a == "--ref" && i + 1 < argc) refdir = argv[++i];
        else if (a == "--qwen-ref" && i + 1 < argc) qwen_ref = argv[++i];
        else if (a == "--ref2va-ref" && i + 1 < argc) ref2va_ref = argv[++i];
        else {
            std::printf("unknown argument %s\n", a.c_str());
            return 2;
        }
    }

    Qwen2Tokenizer tok;
    std::string err;
    if (!tok.load(tokenizer_dir, err)) {
        std::printf("FAIL tokenizer load: %s\n", err.c_str());
        return 1;
    }
    check(tok.stats().vocab == 151643, "vocab size");
    check(tok.stats().merges == 151387, "merge count");
    check(tok.stats().added == 26, "added token count");

    // ---- frozen tokenizer cases -------------------------------------------
    json::Val tok_root;
    if (read_json_file(refdir + "/tokenizer_cases.json", tok_root)) {
        const json::Val *cases = tok_root.get("cases");
        if (!cases || cases->t != json::Val::ARR) {
            check(false, "tokenizer_cases.json: no cases array");
        } else {
            size_t n = 0;
            for (const auto &c : cases->arr) {
                const json::Val *text = c.get("text");
                const json::Val *ids = c.get("ids");
                if (!text || text->t != json::Val::STR || !ids) {
                    check(false, "tokenizer case: bad fields");
                    continue;
                }
                std::vector<int32_t> got;
                if (!tok.encode(text->str, got, err)) {
                    check(false, "tokenizer encode: " + err);
                    continue;
                }
                check_i32("tokenizer case " + std::to_string(n) + " [" + text->str + "]",
                          got, to_i32(*ids, "tokenizer ids"));
                ++n;
            }
            std::printf("tokenizer: checked %zu frozen cases\n", n);
        }
    }

    // ---- frozen presentation cases ---------------------------------------
    json::Val pres_root;
    if (read_json_file(refdir + "/presentation_cases.json", pres_root)) {
        const json::Val *cases = pres_root.get("cases");
        if (!cases || cases->t != json::Val::ARR) {
            check(false, "presentation_cases.json: no cases array");
        } else {
            for (const auto &c : cases->arr) {
                const json::Val *name = c.get("name");
                const json::Val *prompt = c.get("prompt");
                const json::Val *conds = c.get("conditions");
                if (!name || name->t != json::Val::STR || !prompt ||
                    prompt->t != json::Val::STR || !conds || conds->t != json::Val::ARR) {
                    check(false, "presentation case: bad fields");
                    continue;
                }
                std::vector<H3Condition> conditions;
                for (const auto &cv : conds->arr)
                    conditions.push_back(parse_condition(cv, name->str));
                H3Presentation got;
                if (!h3_build_presentation(tok, prompt->str, conditions, got, err)) {
                    check(false, "presentation " + name->str + ": " + err);
                    continue;
                }
                check_i32("presentation " + name->str + " ids", got.ids,
                          to_i32(*c.get("ids"), "ids"));
                check_i32("presentation " + name->str + " tags", got.token_tags,
                          to_i32(*c.get("tags"), "tags"));
                check_i32("presentation " + name->str + " mm", got.mm_token_type_ids,
                          to_i32(*c.get("mm"), "mm"));
                std::vector<int64_t> refpos;
                for (const auto &row : c.get("positions")->arr)
                    for (const auto &x : row.arr) refpos.push_back(int64_t(x.num));
                check_i64("presentation " + name->str + " positions", got.positions, refpos);
            }
            std::printf("presentation: checked %zu frozen cases\n", cases->arr.size());
        }
    }

    // ---- existing T2VA / I2VA / Ref2VA fixtures ---------------------------
    {
        const std::string prompt = read_text(refdir + "/prompt_t2va.txt");
        H3Presentation p;
        if (!h3_build_presentation(tok, prompt, {}, p, err)) {
            check(false, "T2VA presentation: " + err);
        } else {
            const auto ids = load_i32(qwen_ref + "/text_t2va_ids.npy");
            const auto pos = load_i64(qwen_ref + "/text_t2va_positions.npy");
            check_i32("T2VA ids", p.ids, ids);
            check_i64("T2VA positions", p.positions, pos);
            check(p.text_tokens == int(p.ids.size()) && p.vision_tokens == 0,
                  "T2VA tags");
        }
    }
    {
        const std::string prompt = read_text(refdir + "/prompt_i2va.txt");
        H3Condition c;
        c.type = H3ConditionType::Image;
        c.ordinal = 1;
        c.grid = load_grid(qwen_ref + "/vision_image_grid.npy");
        H3Presentation p;
        if (!h3_build_presentation(tok, prompt, {c}, p, err)) {
            check(false, "I2VA presentation: " + err);
        } else {
            check_i32("I2VA ids", p.ids, load_i32(qwen_ref + "/text_image_ids.npy"));
            check_i64("I2VA positions", p.positions,
                      load_i64(qwen_ref + "/text_image_positions.npy"));
            check_i32("I2VA mm", p.mm_token_type_ids,
                      load_i32(qwen_ref + "/text_image_mm_token_type_ids.npy"));
            check_i32("I2VA visual_pos", p.visual_pos,
                      load_i32(qwen_ref + "/text_image_visual_pos.npy"));
        }
    }
    {
        const std::string prompt = read_text(refdir + "/prompt_ref2va.txt");
        const H3Grid grid = load_grid(ref2va_ref + "/vision_image_grid.npy");
        std::vector<int> block_counts;
        std::vector<double> timestamps;
        if (!h3_sample_video_blocks(90, 24.0, 2.0, 2, grid, block_counts, timestamps, err)) {
            check(false, "Ref2VA video sampling: " + err);
        } else {
            const std::vector<int> want_counts(4, 1008);
            const std::vector<double> want_ts = {0.25, 1.25, 2.25, 3.25};
            check(block_counts == want_counts, "Ref2VA block token counts");
            check(timestamps == want_ts, "Ref2VA block timestamps");
        }
        H3Condition c;
        c.type = H3ConditionType::Video;
        c.ordinal = 1;
        c.grid = grid;
        c.video_block_timestamps = timestamps;
        H3Presentation p;
        if (!h3_build_presentation(tok, prompt, {c}, p, err)) {
            check(false, "Ref2VA presentation: " + err);
        } else {
            check_i32("Ref2VA ids", p.ids,
                      load_i32(ref2va_ref + "/text_image_ids.npy"));
            check_i64("Ref2VA positions", p.positions,
                      load_i64(ref2va_ref + "/text_image_positions.npy"));
            check_i32("Ref2VA mm", p.mm_token_type_ids,
                      load_i32(ref2va_ref + "/text_image_mm_token_type_ids.npy"));
            check_i32("Ref2VA visual_pos", p.visual_pos,
                      load_i32(ref2va_ref + "/text_image_visual_pos.npy"));
            check(p.text_tokens == 73 && p.vision_tokens == 4040,
                  "Ref2VA token tag counts 73/4040");
        }
    }

    // ---- Qwen3VL processor (normalize/patchify/sampling) ------------------
    {
        json::Val meta;
        if (read_json_file(refdir + "/processor_meta.json", meta)) {
            const json::Val *im = meta.get("image");
            const json::Val *vid = meta.get("video");
            if (!im || !vid) {
                check(false, "processor_meta.json: missing image/video");
            } else {
                const int ih = int(im->get("height")->num);
                const int iw = int(im->get("width")->num);
                const auto rgb = read_bytes(refdir + "/processor_image_rgb.u8");
                check(rgb.size() == size_t(ih) * iw * 3, "image rgb size");
                H3Pixels got;
                if (!h3_process_image_rgb(rgb.data(), ih, iw, got, err)) {
                    check(false, "image processor: " + err);
                } else {
                    const auto ref = load_u16(refdir + "/processor_image_pixels.npy");
                    const auto grid = load_i64(refdir + "/processor_image_grid.npy");
                    check(got.grid.t == int(grid[0]) && got.grid.h == int(grid[1]) &&
                              got.grid.w == int(grid[2]),
                          "image processor grid");
                    check_i64("image processor values", [&] {
                        std::vector<int64_t> v(got.data.begin(), got.data.end());
                        return v;
                    }(), [&] {
                        std::vector<int64_t> v(ref.begin(), ref.end());
                        return v;
                    }());
                    check(got.data.size() == ref.size(), "image processor value count");
                }

                const int vh = int(vid->get("height")->num);
                const int vw = int(vid->get("width")->num);
                const int nf = int(vid->get("num_frames")->num);
                const double fps = vid->get("fps")->num;
                const double sample_fps = vid->get("sample_fps")->num;
                const auto vrgb = read_bytes(refdir + "/processor_video_rgb.u8");
                check(vrgb.size() == size_t(nf) * vh * vw * 3, "video rgb size");
                H3Pixels vgot;
                if (!h3_process_video_rgb(vrgb.data(), nf, vh, vw, fps, sample_fps, vgot, err)) {
                    check(false, "video processor: " + err);
                } else {
                    const auto ref = load_u16(refdir + "/processor_video_pixels.npy");
                    const auto grid = load_i64(refdir + "/processor_video_grid.npy");
                    check(vgot.grid.t == int(grid[0]) && vgot.grid.h == int(grid[1]) &&
                              vgot.grid.w == int(grid[2]),
                          "video processor grid");
                    const auto ref_idx = to_i32(*vid->get("sampled_indices"), "sampled_indices");
                    check_i32("video processor sampled indices", vgot.sampled_indices, ref_idx);
                    check_i64("video processor values", [&] {
                        std::vector<int64_t> v(vgot.data.begin(), vgot.data.end());
                        return v;
                    }(), [&] {
                        std::vector<int64_t> v(ref.begin(), ref.end());
                        return v;
                    }());
                    check(vgot.data.size() == ref.size(), "video processor value count");
                }

                // The resize-required path must fail explicitly, not silently
                // change the grid.
                std::vector<uint8_t> tiny(size_t(64) * 96 * 3, 0);
                H3Pixels unused;
                check(!h3_process_image_rgb(tiny.data(), 64, 96, unused, err),
                      "image processor rejects a resize-needed input");
                std::printf("processor: checked frozen image/video cases\n");
            }
        }
    }

    // ---- actual Ref2VA frames -> reference pixels -------------------------
    {
        const std::string raw = "../.tmp/ref2va/ref_frames.rgb";
        std::ifstream probe(raw, std::ios::binary);
        if (probe.good()) {
            probe.close();
            const auto rgb = read_bytes(raw);
            const int h = 768, w = 1344, nf = 90;
            check(rgb.size() == size_t(nf) * h * w * 3, "Ref2VA raw frame size");
            H3Pixels got;
            if (!h3_process_video_rgb(rgb.data(), nf, h, w, 24.0, 2.0, got, err)) {
                check(false, "Ref2VA processor: " + err);
            } else {
                const auto ref = load_u16(ref2va_ref + "/vision_image_pixels.npy");
                const auto grid = load_i64(ref2va_ref + "/vision_image_grid.npy");
                check(got.grid.t == int(grid[0]) && got.grid.h == int(grid[1]) &&
                          got.grid.w == int(grid[2]),
                      "Ref2VA processor grid");
                check(got.data == ref, "Ref2VA processor BF16 pixels");
                std::printf("processor: Ref2VA 90x768x1344 -> grid [%d,%d,%d], BF16 pixels %s\n",
                            got.grid.t, got.grid.h, got.grid.w,
                            got.data == ref ? "bit-identical" : "DIFFER");
            }
        } else {
            std::printf("note: %s not present, skipped the real-frame processor check\n",
                        raw.c_str());
        }
    }

    if (failures) {
        std::printf("h3_frontend_test: %d FAILURE(S)\n", failures);
        return 1;
    }
    std::printf("h3_frontend_test: OK\n");
    return 0;
}
