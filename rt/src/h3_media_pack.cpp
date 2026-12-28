// h3_media_pack.cpp -- media pack reader (see h3_media_pack.h).
#include "h3_media_pack.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "json_value.h"
#include "sha256.h"

namespace h3 {
namespace {

std::string resolve(const std::string &dir, const std::string &rel) {
    std::filesystem::path p(rel);
    if (p.is_absolute()) return p.string();
    return (std::filesystem::path(dir) / p).string();
}

bool read_bytes(const std::string &path, std::vector<uint8_t> &out, std::string &err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    f.seekg(0, std::ios::end);
    const std::streamoff n = f.tellg();
    if (n < 0) {
        err = "cannot size " + path;
        return false;
    }
    f.seekg(0, std::ios::beg);
    out.resize(size_t(n));
    if (n && !f.read(reinterpret_cast<char *>(out.data()), n)) {
        err = "short read " + path;
        return false;
    }
    return true;
}

std::string hex_digest(const std::vector<uint8_t> &data) {
    static const char *kHex = "0123456789abcdef";
    Sha256 sha;
    sha.update(data.data(), data.size());
    uint8_t digest[32];
    sha.final(digest);
    std::string out;
    out.reserve(64);
    for (uint8_t b : digest) {
        out.push_back(kHex[b >> 4]);
        out.push_back(kHex[b & 0xF]);
    }
    return out;
}

bool check_hash(const std::string &path, const std::vector<uint8_t> &data,
                const json::Val *sha, std::string &err) {
    if (!sha) return true;
    if (sha->t != json::Val::STR) {
        err = path + ": sha256 is not a string";
        return false;
    }
    if (sha->str.empty()) return true;
    const std::string got = hex_digest(data);
    if (got != sha->str) {
        err = path + ": sha256 mismatch (manifest " + sha->str + ", file " + got + ")";
        return false;
    }
    return true;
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

bool read_grid(const json::Val &obj, H3Grid &grid, std::string &err, const std::string &ctx) {
    const json::Val *v = obj.get("grid");
    if (!v || v->t != json::Val::ARR || v->arr.size() != 3) {
        err = ctx + ".grid must be [t,h,w]";
        return false;
    }
    int dims[3] = {};
    for (int i = 0; i < 3; ++i) {
        if (v->arr[size_t(i)].t != json::Val::NUM) {
            err = ctx + ".grid entries must be numbers";
            return false;
        }
        dims[i] = int(v->arr[size_t(i)].num);
    }
    grid = {dims[0], dims[1], dims[2]};
    if (grid.t <= 0 || grid.h <= 0 || grid.w <= 0) {
        err = ctx + ".grid dimensions must be positive";
        return false;
    }
    return true;
}

}  // namespace

bool load_h3_media_pack(const std::string &dir, H3MediaPack &pack, std::string &err) {
    pack = H3MediaPack{};
    pack.dir = dir;
    std::vector<uint8_t> raw;
    const std::string manifest_path = (std::filesystem::path(dir) / "media.json").string();
    if (!read_bytes(manifest_path, raw, err)) return false;
    json::Val root;
    if (!json::parse(reinterpret_cast<const char *>(raw.data()), raw.size(), root, err)) {
        err = manifest_path + ": " + err;
        return false;
    }
    if (root.t != json::Val::OBJ) {
        err = manifest_path + ": expected an object";
        return false;
    }
    std::string schema;
    if (!get_string(root, "schema", schema, err, "media.json")) return false;
    if (schema != "minimax_h3.media/v1") {
        err = "unsupported media schema " + schema;
        return false;
    }
    if (!get_string(root, "task", pack.task, err, "media.json")) return false;
    if (!get_string(root, "prompt", pack.prompt, err, "media.json")) return false;

    const json::Val *target = root.get("target");
    if (!target || target->t != json::Val::OBJ) {
        err = "media.json.target must be an object";
        return false;
    }
    double fps = 24, duration = 0;
    if (!get_int(*target, "frames", pack.target_frames, err, "target")) return false;
    if (!get_number(*target, "fps", fps, err, "target")) return false;
    if (!get_number(*target, "duration_seconds", duration, err, "target")) return false;
    if (!get_int(*target, "width", pack.target_width, err, "target")) return false;
    if (!get_int(*target, "height", pack.target_height, err, "target")) return false;
    pack.target_fps = int(fps);
    pack.target_duration = duration;

    if (const json::Val *req = root.get("request")) {
        if (req->t != json::Val::OBJ) {
            err = "media.json.request must be an object";
            return false;
        }
        auto opt_int = [&](const char *key, int &out) {
            if (const json::Val *v = req->get(key)) {
                if (v->t != json::Val::NUM) {
                    err = std::string("request.") + key + " must be a number";
                    return false;
                }
                out = int(v->num);
            }
            return true;
        };
        auto opt_num = [&](const char *key, double &out) {
            if (const json::Val *v = req->get(key)) {
                if (v->t != json::Val::NUM) {
                    err = std::string("request.") + key + " must be a number";
                    return false;
                }
                out = v->num;
            }
            return true;
        };
        if (!opt_int("seed", pack.seed) ||
            !opt_int("num_inference_steps", pack.num_inference_steps) ||
            !opt_num("flow_shift", pack.flow_shift) ||
            !opt_num("audio_flow_shift", pack.audio_flow_shift) ||
            !opt_num("imgvid_cond_noise_aug_for_inference", pack.imgvid_cond_noise_aug) ||
            !opt_num("audio_cond_noise_aug_for_inference", pack.audio_cond_noise_aug))
            return false;
    }

    const json::Val *conditions = root.get("conditions");
    if (!conditions || conditions->t != json::Val::ARR) {
        err = "media.json.conditions must be an array";
        return false;
    }
    pack.conditions.reserve(conditions->arr.size());
    for (size_t i = 0; i < conditions->arr.size(); ++i) {
        const json::Val &v = conditions->arr[i];
        const std::string ctx = "conditions[" + std::to_string(i) + "]";
        if (v.t != json::Val::OBJ) {
            err = ctx + " must be an object";
            return false;
        }
        H3MediaCondition c;
        c.index = int(i);
        if (const json::Val *idx = v.get("index")) {
            if (idx->t != json::Val::NUM || int(idx->num) != int(i)) {
                err = ctx + ".index does not match its position";
                return false;
            }
        }
        std::string type;
        if (!get_string(v, "type", type, err, ctx)) return false;
        if (type == "image") c.kind = H3MediaKind::Image;
        else if (type == "video" || type == "video_audio") c.kind = H3MediaKind::Video;
        else if (type == "audio") c.kind = H3MediaKind::Audio;
        else {
            err = ctx + ".type is unsupported: " + type;
            return false;
        }
        if (!get_int(v, "ordinal", c.ordinal, err, ctx)) return false;
        if (c.ordinal <= 0) {
            err = ctx + ".ordinal must be positive";
            return false;
        }
        if (const json::Val *role = v.get("role")) {
            if (role->t != json::Val::STR) {
                err = ctx + ".role must be a string";
                return false;
            }
            c.role = role->str;
        }
        if (const json::Val *fi = v.get("frame_index")) {
            if (fi->t != json::Val::NUM || fi->num != double(int64_t(fi->num))) {
                err = ctx + ".frame_index must be an integer";
                return false;
            }
            c.frame_index = int(fi->num);
        }
        if (const json::Val *uri = v.get("uri")) {
            if (uri->t == json::Val::STR) c.uri = uri->str;
        }

        if (c.kind == H3MediaKind::Image || c.kind == H3MediaKind::Video) {
            if (!get_int(v, "width", c.width, err, ctx)) return false;
            if (!get_int(v, "height", c.height, err, ctx)) return false;
            if (c.width <= 0 || c.height <= 0) {
                err = ctx + ".width/height must be positive";
                return false;
            }
            std::string file;
            if (!get_string(v, "file", file, err, ctx)) return false;
            if (!read_bytes(resolve(dir, file), c.rgb, err)) return false;
            const size_t need = size_t(c.width) * size_t(c.height) * 3;
            if (c.kind == H3MediaKind::Image) {
                if (c.rgb.size() != need) {
                    err = ctx + ".file size does not match width*height*3";
                    return false;
                }
            } else {
                if (!get_int(v, "frames", c.frames, err, ctx)) return false;
                double fps_v = 24;
                if (!get_number(v, "fps", fps_v, err, ctx)) return false;
                c.fps = fps_v;
                if (c.frames <= 0 || c.rgb.size() != size_t(c.frames) * need) {
                    err = ctx + ".file size does not match frames*width*height*3";
                    return false;
                }
            }
            if (!check_hash(resolve(dir, file), c.rgb, v.get("sha256"), err)) return false;

            const json::Val *qwen = v.get("qwen");
            if (!qwen || qwen->t != json::Val::OBJ) {
                err = ctx + ".qwen must be an object";
                return false;
            }
            if (!read_grid(*qwen, c.qwen_grid, err, ctx + ".qwen")) return false;
            if (c.kind == H3MediaKind::Video) {
                std::string qfile;
                if (!get_string(*qwen, "file", qfile, err, ctx + ".qwen")) return false;
                if (!get_int(*qwen, "frames", c.qwen_frames, err, ctx + ".qwen")) return false;
                double qfps = 2;
                if (!get_number(*qwen, "fps", qfps, err, ctx + ".qwen")) return false;
                c.qwen_fps = qfps;
                if (!get_int(*qwen, "width", c.qwen_width, err, ctx + ".qwen")) return false;
                if (!get_int(*qwen, "height", c.qwen_height, err, ctx + ".qwen")) return false;
                if (!read_bytes(resolve(dir, qfile), c.qwen_rgb, err)) return false;
                if (c.qwen_rgb.size() != size_t(c.qwen_frames) * size_t(c.qwen_width) *
                                                size_t(c.qwen_height) * 3) {
                    err = ctx + ".qwen.file size does not match its geometry";
                    return false;
                }
                if (!check_hash(resolve(dir, qfile), c.qwen_rgb, qwen->get("sha256"), err))
                    return false;
                const json::Val *ts = qwen->get("block_timestamps");
                if (!ts || ts->t != json::Val::ARR) {
                    err = ctx + ".qwen.block_timestamps must be an array";
                    return false;
                }
                for (const auto &x : ts->arr) {
                    if (x.t != json::Val::NUM) {
                        err = ctx + ".qwen.block_timestamps must be numbers";
                        return false;
                    }
                    c.block_timestamps.push_back(x.num);
                }
                if (int(c.block_timestamps.size()) != c.qwen_grid.t) {
                    err = ctx + ".qwen.block_timestamps length must match grid.t";
                    return false;
                }
            }
        }

        const json::Val *audio = v.get("audio");
        if (audio) {
            if (audio->t != json::Val::OBJ) {
                err = ctx + ".audio must be an object";
                return false;
            }
            c.audio.present = true;
            if (!get_int(*audio, "channels", c.audio.channels, err, ctx + ".audio"))
                return false;
            if (!get_int(*audio, "samples", c.audio.samples, err, ctx + ".audio"))
                return false;
            if (!get_int(*audio, "sample_rate", c.audio.sample_rate, err, ctx + ".audio"))
                return false;
            if (c.audio.channels <= 0 || c.audio.samples <= 0 || c.audio.sample_rate <= 0) {
                err = ctx + ".audio geometry must be positive";
                return false;
            }
            std::string file;
            if (!get_string(*audio, "file", file, err, ctx + ".audio")) return false;
            std::vector<uint8_t> bytes;
            if (!read_bytes(resolve(dir, file), bytes, err)) return false;
            if (!check_hash(resolve(dir, file), bytes, audio->get("sha256"), err)) return false;
            const size_t need = size_t(c.audio.channels) * size_t(c.audio.samples) * 4;
            if (bytes.size() != need) {
                err = ctx + ".audio.file size does not match channels*samples*4";
                return false;
            }
            std::vector<float> interleaved(size_t(c.audio.channels) * size_t(c.audio.samples));
            std::memcpy(interleaved.data(), bytes.data(), need);
            c.audio.data.resize(interleaved.size());
            for (int s = 0; s < c.audio.samples; ++s)
                for (int ch = 0; ch < c.audio.channels; ++ch)
                    c.audio.data[size_t(ch) * c.audio.samples + s] =
                        interleaved[size_t(s) * c.audio.channels + ch];
            if (c.kind == H3MediaKind::Audio) {
                if (!get_int(v, "ordinal", c.ordinal, err, ctx)) return false;
            }
        }
        if (c.kind == H3MediaKind::Audio && !c.audio.present) {
            err = ctx + " audio reference needs an audio object";
            return false;
        }
        if (c.kind == H3MediaKind::Video && c.audio.present) {
            // The manifest records the audio label ordinal used by presentation.
            if (const json::Val *ao = v.get("audio_ordinal")) {
                if (ao->t != json::Val::NUM) {
                    err = ctx + ".audio_ordinal must be a number";
                    return false;
                }
            }
        }
        pack.conditions.push_back(std::move(c));
    }

    const json::Val *presentation = root.get("presentation");
    if (!presentation || presentation->t != json::Val::ARR) {
        err = "media.json.presentation must be an array";
        return false;
    }
    pack.presentation.reserve(presentation->arr.size());
    for (size_t i = 0; i < presentation->arr.size(); ++i) {
        const json::Val &v = presentation->arr[i];
        const std::string ctx = "presentation[" + std::to_string(i) + "]";
        if (v.t != json::Val::OBJ) {
            err = ctx + " must be an object";
            return false;
        }
        H3MediaPresentationEntry e;
        std::string kind;
        if (!get_string(v, "kind", kind, err, ctx)) return false;
        if (kind == "image") e.kind = H3MediaKind::Image;
        else if (kind == "video") e.kind = H3MediaKind::Video;
        else if (kind == "audio") e.kind = H3MediaKind::Audio;
        else {
            err = ctx + ".kind is unsupported: " + kind;
            return false;
        }
        if (!get_int(v, "ordinal", e.ordinal, err, ctx)) return false;
        if (!get_int(v, "condition", e.condition, err, ctx)) return false;
        if (e.condition < 0 || e.condition >= int(pack.conditions.size())) {
            err = ctx + ".condition is out of range";
            return false;
        }
        if (e.ordinal <= 0) {
            err = ctx + ".ordinal must be positive";
            return false;
        }
        pack.presentation.push_back(e);
    }
    return true;
}

}  // namespace h3
