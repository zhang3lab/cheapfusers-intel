// h3_input_pack.cpp -- clean conditioning pack reader/writer (see header).
#include "h3_input_pack.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "json_value.h"
#include "real_io.h"
#include "torch_rng.h"

namespace h3 {
namespace {

bool read_npy_f32(const std::string &path, std::vector<float> &out,
                  std::vector<int64_t> *shape, std::string &err) {
    NpyArray a;
    if (!npy_read(path, a, err)) return false;
    if (a.dtype != NpDtype::F32) {
        err = path + ": expected f32";
        return false;
    }
    if (shape) *shape = a.shape;
    out.assign(a.f32(), a.f32() + a.count());
    return true;
}

bool read_tags(const std::string &path, std::vector<int32_t> &out, std::string &err) {
    NpyArray a;
    if (!npy_read(path, a, err)) return false;
    if (a.dtype == NpDtype::I32) {
        out.assign(a.i32(), a.i32() + a.count());
    } else if (a.dtype == NpDtype::I64) {
        out.resize(size_t(a.count()));
        for (size_t i = 0; i < out.size(); ++i) out[i] = int32_t(a.i64()[i]);
    } else {
        err = path + ": token tags must be i32 or i64";
        return false;
    }
    return true;
}

std::string path_join(const std::string &dir, const std::string &rel) {
    std::filesystem::path p(rel);
    if (p.is_absolute()) return p.string();
    return (std::filesystem::path(dir) / p).string();
}

bool get_string(const json::Val &obj, const char *key, std::string &out, std::string &err,
                const std::string &ctx) {
    const json::Val *v = obj.get(key);
    if (!v || v->t != json::Val::STR) {
        err = ctx + "." + key + " must be a string";
        return false;
    }
    out = v->str;
    return true;
}

bool get_number(const json::Val &obj, const char *key, double &out, std::string &err,
                const std::string &ctx) {
    const json::Val *v = obj.get(key);
    if (!v || v->t != json::Val::NUM) {
        err = ctx + "." + key + " must be a number";
        return false;
    }
    out = v->num;
    return true;
}

bool get_int(const json::Val &obj, const char *key, int &out, std::string &err,
             const std::string &ctx) {
    double d = 0;
    if (!get_number(obj, key, d, err, ctx)) return false;
    if (d != double(int64_t(d))) {
        err = ctx + "." + key + " must be an integer";
        return false;
    }
    out = int(d);
    return true;
}

std::string json_escape(const std::string &s) {
    std::string out;
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out.push_back(c); break;
        }
    }
    return out;
}

int video_latent_t(int frames) {
    if (frames <= 5) return 2;
    return ((frames - 5) / 17) * 5 + 2;
}

}  // namespace

bool load_input_pack(const std::string &dir, InputPack &pack, std::string &err) {
    pack = InputPack{};
    std::string text;
    {
        std::ifstream f((std::filesystem::path(dir) / "pack.json").string(),
                        std::ios::binary);
        if (!f) {
            err = "cannot open " + dir + "/pack.json";
            return false;
        }
        text.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    json::Val root;
    if (!json::parse(text.data(), text.size(), root, err)) {
        err = dir + "/pack.json: " + err;
        return false;
    }
    if (root.t != json::Val::OBJ) {
        err = dir + "/pack.json: expected an object";
        return false;
    }
    std::string schema;
    if (!get_string(root, "schema", schema, err, "pack.json")) return false;
    if (schema != "minimax_h3.input_pack/v1") {
        err = "unsupported input pack schema " + schema;
        return false;
    }
    if (!get_string(root, "task", pack.task, err, "pack.json")) return false;

    const json::Val *text_obj = root.get("text");
    if (!text_obj || text_obj->t != json::Val::OBJ) {
        err = "pack.json.text must be an object";
        return false;
    }
    if (!get_int(*text_obj, "tokens", pack.text_tokens, err, "text")) return false;
    std::string tags_file, prompt_file;
    if (!get_string(*text_obj, "tags_file", tags_file, err, "text")) return false;
    if (!get_string(*text_obj, "prompt_embeds_file", prompt_file, err, "text")) return false;
    if (!read_tags(path_join(dir, tags_file), pack.text_token_tags, err)) return false;
    if (int(pack.text_token_tags.size()) != pack.text_tokens) {
        err = "input pack: text token tag count mismatch";
        return false;
    }
    std::vector<int64_t> prompt_shape;
    if (!read_npy_f32(path_join(dir, prompt_file), pack.prompt_embeds, &prompt_shape, err))
        return false;
    if (prompt_shape.size() != 2 || int(prompt_shape[0]) != pack.text_tokens) {
        err = "input pack: prompt_embeds shape mismatch";
        return false;
    }

    const json::Val *target = root.get("target");
    if (!target || target->t != json::Val::OBJ) {
        err = "pack.json.target must be an object";
        return false;
    }
    if (!get_int(*target, "frames", pack.target_frames, err, "target") ||
        !get_int(*target, "fps", pack.target_fps, err, "target") ||
        !get_int(*target, "height", pack.target_height, err, "target") ||
        !get_int(*target, "width", pack.target_width, err, "target") ||
        !get_number(*target, "duration_seconds", pack.target_duration, err, "target") ||
        !get_int(*target, "latent_t", pack.target_latent_t, err, "target") ||
        !get_int(*target, "latent_h", pack.target_latent_h, err, "target") ||
        !get_int(*target, "latent_w", pack.target_latent_w, err, "target") ||
        !get_int(*target, "audio_latent_t", pack.target_audio_t, err, "target"))
        return false;
    if (pack.target_frames <= 0 || pack.target_fps <= 0 ||
        pack.target_height <= 0 || pack.target_width <= 0 ||
        pack.target_height % 16 || pack.target_width % 16) {
        err = "input pack: bad target pixel geometry";
        return false;
    }
    if (pack.target_latent_t != video_latent_t(pack.target_frames) ||
        pack.target_latent_h != pack.target_height / 16 ||
        pack.target_latent_w != pack.target_width / 16) {
        err = "input pack: target latent geometry does not match pixel geometry";
        return false;
    }
    const int want_audio_t =
        int(std::llround(double(pack.target_frames) / double(pack.target_fps) * 40.0));
    if (pack.target_audio_t != want_audio_t) {
        err = "input pack: target audio latent count mismatch";
        return false;
    }

    const json::Val *sampling = root.get("sampling");
    if (sampling) {
        if (sampling->t != json::Val::OBJ) {
            err = "pack.json.sampling must be an object";
            return false;
        }
        if (const json::Val *v = sampling->get("seed"))
            if (v->t == json::Val::NUM) pack.seed = int(v->num);
        if (const json::Val *v = sampling->get("num_inference_steps"))
            if (v->t == json::Val::NUM) pack.num_inference_steps = int(v->num);
        if (const json::Val *v = sampling->get("flow_shift"))
            if (v->t == json::Val::NUM) pack.flow_shift = v->num;
        if (const json::Val *v = sampling->get("audio_flow_shift"))
            if (v->t == json::Val::NUM) pack.audio_flow_shift = v->num;
        if (const json::Val *v =
                sampling->get("imgvid_cond_noise_aug_for_inference"))
            if (v->t == json::Val::NUM) pack.imgvid_cond_noise_aug = v->num;
        if (const json::Val *v = sampling->get("audio_cond_noise_aug_for_inference"))
            if (v->t == json::Val::NUM) pack.audio_cond_noise_aug = v->num;
    }
    if (pack.num_inference_steps <= 0 || !(pack.flow_shift > 0.0) ||
        !(pack.audio_flow_shift > 0.0) || pack.imgvid_cond_noise_aug < 0.0 ||
        pack.imgvid_cond_noise_aug > 1.0 || pack.audio_cond_noise_aug < 0.0 ||
        pack.audio_cond_noise_aug > 1.0) {
        err = "input pack: bad sampling parameters";
        return false;
    }

    const json::Val *refs = root.get("references");
    if (!refs || refs->t != json::Val::ARR) {
        err = "pack.json.references must be an array";
        return false;
    }
    auto parse_ref = [&](const json::Val &v, const std::string &ctx,
                         InputPackRef &r) -> bool {
        if (v.t != json::Val::OBJ) {
            err = ctx + " must be an object";
            return false;
        }
        std::string kind;
        if (!get_string(v, "kind", kind, err, ctx)) return false;
        if (kind == "image") r.kind = InputPackRef::Kind::Image;
        else if (kind == "video") r.kind = InputPackRef::Kind::Video;
        else if (kind == "audio") r.kind = InputPackRef::Kind::Audio;
        else {
            err = ctx + ".kind is unsupported: " + kind;
            return false;
        }
        if (r.kind == InputPackRef::Kind::Image || r.kind == InputPackRef::Kind::Video) {
            if (!get_int(v, "latent_t", r.latent_t, err, ctx) ||
                !get_int(v, "latent_h", r.latent_h, err, ctx) ||
                !get_int(v, "latent_w", r.latent_w, err, ctx))
                return false;
            std::string file;
            if (!get_string(v, "latent_file", file, err, ctx)) return false;
            if (!read_npy_f32(path_join(dir, file), r.latent, nullptr, err)) return false;
            if (r.latent.size() != size_t(24) * r.latent_t * r.latent_h * r.latent_w) {
                err = ctx + ".latent_file size does not match its geometry";
                return false;
            }
        }
        if (r.kind == InputPackRef::Kind::Video || r.kind == InputPackRef::Kind::Audio) {
            if (!get_int(v, "audio_t", r.audio_t, err, ctx)) return false;
            if (r.audio_t < 0) {
                err = ctx + ".audio_t must be non-negative";
                return false;
            }
            if (r.audio_t > 0) {
                std::string file;
                if (!get_string(v, "audio_file", file, err, ctx)) return false;
                if (!read_npy_f32(path_join(dir, file), r.audio_rows, nullptr, err))
                    return false;
                if (r.audio_rows.size() != size_t(2) * r.audio_t * 32) {
                    err = ctx + ".audio_file size does not match audio_t";
                    return false;
                }
            }
        }
        if (r.kind == InputPackRef::Kind::Audio && r.audio_t <= 0) {
            err = ctx + ": audio reference needs audio_t > 0";
            return false;
        }
        return true;
    };
    pack.refs.reserve(refs->arr.size());
    for (size_t i = 0; i < refs->arr.size(); ++i) {
        const json::Val &v = refs->arr[i];
        const std::string ctx = "references[" + std::to_string(i) + "]";
        InputPackRef r;
        if (!parse_ref(v, ctx, r)) return false;
        pack.refs.push_back(std::move(r));
    }
    if (const json::Val *keyframes = root.get("keyframes")) {
        if (keyframes->t != json::Val::ARR) {
            err = "pack.json.keyframes must be an array";
            return false;
        }
        pack.keyframes.reserve(keyframes->arr.size());
        for (size_t i = 0; i < keyframes->arr.size(); ++i) {
            const json::Val &v = keyframes->arr[i];
            const std::string ctx = "keyframes[" + std::to_string(i) + "]";
            InputPackRef r;
            if (!parse_ref(v, ctx, r)) return false;
            if (r.kind != InputPackRef::Kind::Image) {
                err = ctx + ": keyframes must be image conditions";
                return false;
            }
            if (!get_int(v, "frame_index", r.frame_index, err, ctx)) return false;
            if (r.frame_index != 0 && r.frame_index != -1) {
                err = ctx + ".frame_index must be 0 (first) or -1 (last)";
                return false;
            }
            pack.keyframes.push_back(std::move(r));
        }
    }
    return true;
}

bool write_input_pack(const std::string &dir, const InputPack &pack, std::string &err) {
    if (pack.text_tokens <= 0 || pack.prompt_embeds.size() % size_t(pack.text_tokens) != 0) {
        err = "write_input_pack: prompt embedding geometry mismatch";
        return false;
    }
    if (pack.text_token_tags.size() != size_t(pack.text_tokens)) {
        err = "write_input_pack: tag count mismatch";
        return false;
    }
    for (const auto &r : pack.refs) {
        if (r.kind == InputPackRef::Kind::Image || r.kind == InputPackRef::Kind::Video) {
            if (r.latent.size() !=
                size_t(24) * r.latent_t * r.latent_h * r.latent_w) {
                err = "write_input_pack: reference latent size mismatch";
                return false;
            }
        }
        if ((r.kind == InputPackRef::Kind::Video || r.kind == InputPackRef::Kind::Audio) &&
            r.audio_t > 0 && r.audio_rows.size() != size_t(2) * r.audio_t * 32) {
            err = "write_input_pack: reference audio size mismatch";
            return false;
        }
    }
    for (const auto &r : pack.keyframes) {
        if (r.kind != InputPackRef::Kind::Image || r.latent_t != 1 ||
            (r.frame_index != 0 && r.frame_index != -1) ||
            r.latent.size() != size_t(24) * r.latent_t * r.latent_h * r.latent_w) {
            err = "write_input_pack: keyframe geometry or size mismatch";
            return false;
        }
    }
    const int text_dim = int(pack.prompt_embeds.size() / size_t(pack.text_tokens));
    std::error_code ec;
    std::filesystem::create_directories(dir + "/refs", ec);
    if (!npy_write_f32(dir + "/prompt_embeds.npy", pack.prompt_embeds.data(),
                       {pack.text_tokens, text_dim}, err))
        return false;
    if (!npy_write_i32(dir + "/text_token_tags.npy", pack.text_token_tags.data(),
                       {pack.text_tokens}, err))
        return false;
    std::ofstream f(dir + "/pack.json");
    if (!f) {
        err = "write_input_pack: cannot open " + dir + "/pack.json";
        return false;
    }
    f << "{\n  \"schema\": \"minimax_h3.input_pack/v1\",\n";
    f << "  \"task\": \"" << json_escape(pack.task) << "\",\n";
    f << "  \"text\": {\"tokens\": " << pack.text_tokens
      << ", \"tags_file\": \"text_token_tags.npy\", \"prompt_embeds_file\": "
         "\"prompt_embeds.npy\"},\n";
    f << "  \"target\": {\"frames\": " << pack.target_frames
      << ", \"fps\": " << pack.target_fps << ", \"height\": " << pack.target_height
      << ", \"width\": " << pack.target_width << ", \"duration_seconds\": "
      << pack.target_duration << ", \"latent_t\": " << pack.target_latent_t
      << ", \"latent_h\": " << pack.target_latent_h
      << ", \"latent_w\": " << pack.target_latent_w
      << ", \"audio_latent_t\": " << pack.target_audio_t << "},\n";
    f << "  \"sampling\": {\"seed\": " << pack.seed
      << ", \"num_inference_steps\": " << pack.num_inference_steps
      << ", \"flow_shift\": " << pack.flow_shift
      << ", \"audio_flow_shift\": " << pack.audio_flow_shift
      << ", \"imgvid_cond_noise_aug_for_inference\": " << pack.imgvid_cond_noise_aug
      << ", \"audio_cond_noise_aug_for_inference\": " << pack.audio_cond_noise_aug
      << "},\n";
    f << "  \"keyframes\": [\n";
    for (size_t i = 0; i < pack.keyframes.size(); ++i) {
        const auto &r = pack.keyframes[i];
        const std::string rel_latent = "refs/keyframe_" + std::to_string(i) + ".npy";
        if (!npy_write_f32(dir + "/" + rel_latent, r.latent.data(),
                           {24, r.latent_t, r.latent_h, r.latent_w}, err))
            return false;
        f << "    {\"kind\": \"image\", \"frame_index\": " << r.frame_index
          << ", \"latent_t\": " << r.latent_t << ", \"latent_h\": " << r.latent_h
          << ", \"latent_w\": " << r.latent_w << ", \"latent_file\": \""
          << rel_latent << "\"}"
          << (i + 1 == pack.keyframes.size() ? "\n" : ",\n");
    }
    f << "  ],\n";
    f << "  \"references\": [\n";
    for (size_t i = 0; i < pack.refs.size(); ++i) {
        const auto &r = pack.refs[i];
        const char *kind = r.kind == InputPackRef::Kind::Image
                               ? "image"
                               : (r.kind == InputPackRef::Kind::Video ? "video" : "audio");
        std::string rel_latent, rel_audio;
        if (r.kind == InputPackRef::Kind::Image || r.kind == InputPackRef::Kind::Video) {
            rel_latent = "refs/ref_" + std::to_string(i) + ".npy";
            if (!npy_write_f32(dir + "/" + rel_latent, r.latent.data(),
                               {24, r.latent_t, r.latent_h, r.latent_w}, err))
                return false;
        }
        if (r.kind == InputPackRef::Kind::Video || r.kind == InputPackRef::Kind::Audio) {
            if (r.audio_t > 0) {
                rel_audio = "refs/audio_" + std::to_string(i) + ".npy";
                if (!npy_write_f32(dir + "/" + rel_audio, r.audio_rows.data(),
                                   {int64_t(2) * r.audio_t, 32}, err))
                    return false;
            }
        }
        f << "    {\"kind\": \"" << kind << "\"";
        if (!rel_latent.empty())
            f << ", \"latent_t\": " << r.latent_t << ", \"latent_h\": " << r.latent_h
              << ", \"latent_w\": " << r.latent_w << ", \"latent_file\": \""
              << rel_latent << "\"";
        if (r.kind == InputPackRef::Kind::Video || r.kind == InputPackRef::Kind::Audio) {
            f << ", \"audio_t\": " << r.audio_t;
            if (!rel_audio.empty()) f << ", \"audio_file\": \"" << rel_audio << "\"";
        }
        f << "}" << (i + 1 == pack.refs.size() ? "\n" : ",\n");
    }
    f << "  ]\n}\n";
    if (!f) {
        err = "write_input_pack: write failed";
        return false;
    }
    return true;
}

bool build_layout_from_pack(const InputPack &pack, Layout &layout, std::string &err) {
    LayoutInput li;
    li.text_len = pack.text_tokens;
    li.text_token_tags = pack.text_token_tags.data();
    li.target_latent_t = pack.target_latent_t;
    li.target_latent_h = pack.target_latent_h;
    li.target_latent_w = pack.target_latent_w;
    li.target_audio_t = pack.target_audio_t;
    li.audio_channels = 2;
    li.patch_t = 1;
    li.patch_h = 2;
    li.patch_w = 2;
    for (const auto &r : pack.keyframes) {
        LayoutBlock b;
        b.kind = LayoutBlock::Kind::Keyframe;
        b.latent_t = r.latent_t;
        b.latent_h = r.latent_h;
        b.latent_w = r.latent_w;
        b.frame_index = r.frame_index;
        li.keyframes.push_back(b);
    }
    for (const auto &r : pack.refs) {
        LayoutBlock b;
        if (r.kind == InputPackRef::Kind::Image) {
            b.kind = LayoutBlock::Kind::Image;
            b.latent_t = r.latent_t;
            b.latent_h = r.latent_h;
            b.latent_w = r.latent_w;
        } else if (r.kind == InputPackRef::Kind::Video) {
            b.kind = LayoutBlock::Kind::Video;
            b.latent_t = r.latent_t;
            b.latent_h = r.latent_h;
            b.latent_w = r.latent_w;
            b.audio_t = r.audio_t;
        } else {
            b.kind = LayoutBlock::Kind::Audio;
            b.audio_t = r.audio_t;
        }
        li.blocks.push_back(b);
    }
    return build_layout(li, layout, err);
}

namespace {

bool task_defaults_to_sglang(const InputPack &pack) {
    return pack.task == "t2va" || pack.task == "fl2va" || pack.task == "i2va";
}

size_t visual_condition_count(const InputPack &pack) {
    size_t n = pack.keyframes.size();
    for (const auto &r : pack.refs)
        if (r.kind == InputPackRef::Kind::Image || r.kind == InputPackRef::Kind::Video) ++n;
    return n;
}

}  // namespace

bool normalize_noise_policy(const std::string &value, std::string &normalized) {
    if (value == "auto") {
        normalized = "auto";
    } else if (value == "diffusers" || value == "diffusers-style" ||
               value == "diffusers_style") {
        normalized = "diffusers";
    } else if (value == "sglang" || value == "sglang-canonical" ||
               value == "sglang_canonical" || value == "canonical") {
        normalized = "sglang";
    } else {
        return false;
    }
    return true;
}

bool build_initial_noise(const InputPack &pack, const Layout &layout, int patch_t, int patch_h,
                         int patch_w, int video_row_width, std::vector<float> &x_video,
                         std::vector<float> &a_audio, std::string &err,
                         const std::string &noise_policy) {
    std::string policy;
    if (!normalize_noise_policy(noise_policy, policy)) {
        err = "input pack: unknown noise policy '" + noise_policy + "' (use auto|diffusers|sglang)";
        return false;
    }
    const bool use_sglang = policy == "sglang" ||
                            (policy == "auto" && task_defaults_to_sglang(pack));
    x_video.clear();
    a_audio.clear();
    x_video.reserve(size_t(layout.n_video) * video_row_width);
    a_audio.reserve(size_t(layout.n_audio) * 32);

    if (use_sglang) {
        const int n_cond = int(visual_condition_count(pack));
        const int full_t = pack.target_latent_t + n_cond;
        auto add_visual_condition = [&](const InputPackRef &r) -> bool {
            std::vector<float> rows;
            if (pack.imgvid_cond_noise_aug == 1.0) {
                if (!patchify_video_latent(r.latent.data(), 24, r.latent_t, r.latent_h,
                                           r.latent_w, patch_t, patch_h, patch_w, rows, err))
                    return false;
                x_video.insert(x_video.end(), rows.begin(), rows.end());
                return true;
            }
            const size_t cells = size_t(r.latent_h) * size_t(r.latent_w);
            const size_t per_channel = size_t(r.latent_t) * cells;
            // SGLang draws the longer dependent-noise window and keeps the
            // first latent_t frames of each channel.
            TorchRng rng(pack.seed);
            std::vector<float> noise(size_t(24) * size_t(full_t) * cells);
            rng.normal_fill(noise);
            std::vector<float> clean(size_t(24) * per_channel);
            for (int c = 0; c < 24; ++c)
                std::copy_n(noise.data() + size_t(c) * size_t(full_t) * cells, per_channel,
                            clean.data() + size_t(c) * per_channel);
            NoiseMix mix(pack.imgvid_cond_noise_aug);
            for (size_t i = 0; i < clean.size(); ++i) clean[i] = mix.apply(r.latent[i], clean[i]);
            if (!patchify_video_latent(clean.data(), 24, r.latent_t, r.latent_h, r.latent_w,
                                       patch_t, patch_h, patch_w, rows, err))
                return false;
            x_video.insert(x_video.end(), rows.begin(), rows.end());
            return true;
        };
        for (const auto &r : pack.keyframes)
            if (!add_visual_condition(r)) return false;
        for (const auto &r : pack.refs) {
            if (r.kind == InputPackRef::Kind::Image || r.kind == InputPackRef::Kind::Video) {
                if (!add_visual_condition(r)) return false;
            }
        }
        for (const auto &r : pack.refs) {
            if ((r.kind == InputPackRef::Kind::Video && r.audio_t > 0) ||
                r.kind == InputPackRef::Kind::Audio)
                a_audio.insert(a_audio.end(), r.audio_rows.begin(), r.audio_rows.end());
        }
        {
            TorchRng rng(pack.seed);
            std::vector<float> noise(size_t(24) * pack.target_latent_t *
                                     pack.target_latent_h * pack.target_latent_w);
            rng.normal_fill(noise);
            std::vector<float> rows;
            if (!patchify_video_latent(noise.data(), 24, pack.target_latent_t,
                                       pack.target_latent_h, pack.target_latent_w, patch_t,
                                       patch_h, patch_w, rows, err))
                return false;
            x_video.insert(x_video.end(), rows.begin(), rows.end());
        }
        {
            TorchRng rng(pack.seed);
            std::vector<float> noise(size_t(2) * pack.target_audio_t * 32);
            rng.normal_fill(noise);
            a_audio.insert(a_audio.end(), noise.begin(), noise.end());
        }
    } else {
        TorchRng rng(pack.seed);
        auto add_visual_condition = [&](const InputPackRef &r) -> bool {
            std::vector<float> noise(r.latent.size());
            rng.normal_fill(noise);
            NoiseMix mix(pack.imgvid_cond_noise_aug);
            for (size_t i = 0; i < noise.size(); ++i)
                noise[i] = mix.apply(r.latent[i], noise[i]);
            std::vector<float> rows;
            if (!patchify_video_latent(noise.data(), 24, r.latent_t, r.latent_h, r.latent_w,
                                       patch_t, patch_h, patch_w, rows, err))
                return false;
            x_video.insert(x_video.end(), rows.begin(), rows.end());
            return true;
        };
        // The ref2va convention noise order is packed visual-condition order:
        // keyframes first, then reference blocks, then generated video and audio.
        for (const auto &r : pack.keyframes)
            if (!add_visual_condition(r)) return false;
        for (const auto &r : pack.refs) {
            if (r.kind == InputPackRef::Kind::Image || r.kind == InputPackRef::Kind::Video) {
                if (!add_visual_condition(r)) return false;
            }
            if ((r.kind == InputPackRef::Kind::Video && r.audio_t > 0) ||
                r.kind == InputPackRef::Kind::Audio) {
                a_audio.insert(a_audio.end(), r.audio_rows.begin(), r.audio_rows.end());
            }
        }
        {
            std::vector<float> noise(size_t(24) * pack.target_latent_t * pack.target_latent_h *
                                     pack.target_latent_w);
            rng.normal_fill(noise);
            std::vector<float> rows;
            if (!patchify_video_latent(noise.data(), 24, pack.target_latent_t,
                                       pack.target_latent_h, pack.target_latent_w, patch_t,
                                       patch_h, patch_w, rows, err))
                return false;
            x_video.insert(x_video.end(), rows.begin(), rows.end());
        }
        {
            std::vector<float> noise(size_t(2) * pack.target_audio_t * 32);
            rng.normal_fill(noise);
            a_audio.insert(a_audio.end(), noise.begin(), noise.end());
        }
    }
    if (x_video.size() != size_t(layout.n_video) * video_row_width ||
        a_audio.size() != size_t(layout.n_audio) * 32) {
        err = "input pack: packed row counts do not match the layout";
        return false;
    }
    return true;
}

}  // namespace h3
