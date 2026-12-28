// main.cpp -- MiniMax-H3 real-input runtime CLI (the synthetic harness was
// removed on 2026-12-28; the real DiT/VAE path is the default).
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "h3_input_pack.h"
#include "phase_encode.h"
#include "rt.h"

int run_real(Config &cfg);   // real_main.cpp
void real_pkg_info(const std::string &path);   // real_pkg.cpp

static Config parse(int argc, char **argv) {
    Config c;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { return std::string(argv[++i]); };
        if (a == "--cards") c.P = std::stoi(nx());
        else if (a == "--resident") c.resident = std::stoi(nx());
        else if (a == "--cache-gib") c.cache_gib = std::stod(nx());
        else if (a == "--vram") c.vram_gib = std::stod(nx());
        else if (a == "--chunk") c.chunk = std::stoi(nx());
        else if (a == "--bins") c.kernels = nx();
        else if (a == "--attn-bins") c.attn_bins = nx();
        else if (a == "--attn-segments") c.attn_segments = std::stoi(nx());
        else if (a == "--qkv-cinfba") c.qkv_cinfba = 1;
        else if (a == "--no-qkv-cinfba") c.qkv_cinfba = 0;
        else if (a == "--real") c.real_explicit = 1;
        else if (a == "--noise-policy") {
            std::string normalized;
            const std::string v = nx();
            if (!h3::normalize_noise_policy(v, normalized)) {
                std::fprintf(stderr, "bad --noise-policy %s (use auto|diffusers|sglang)\n", v.c_str());
                std::exit(2);
            }
            c.noise_policy = normalized;
        }
        else if (a == "--encode-phase") c.encode_phase = 1;
        else if (a == "--qwen-ref") c.qwen_ref = nx();
        else if (a == "--qwen-pkg") c.qwen_pkg = nx();
        else if (a == "--text-encoder") c.text_encoder_model = nx();
        else if (a == "--qwen-layers") c.qwen_layers = std::stoi(nx());
        else if (a == "--qwen-gqa-bins") c.qwen_gqa_bins = nx();
        else if (a == "--encode-out") c.encode_out = nx();
        else if (a == "--encode-video-pixels") c.encode_video_pixels = nx();
        else if (a == "--encode-image-pixels") c.encode_image_pixels = nx();
        else if (a == "--encode-audio-wave") c.encode_audio_wave = nx();
        else if (a == "--media-pack") c.media_pack = nx();
        else if (a == "--tokenizer") c.tokenizer = nx();
        else if (a == "--encode-skip-qwen") c.encode_skip_qwen = 1;
        else if (a == "--encode-skip-video") c.encode_skip_video = 1;
        else if (a == "--encode-skip-audio") c.encode_skip_audio = 1;
        else if (a == "--rollout") c.real_rollout = 1;
        else if (a == "--model") c.real_model = nx();
        else if (a == "--case") c.real_case = nx();
        else if (a == "--steps-dir") c.real_steps_dir = nx();
        else if (a == "--real-out") c.real_out = nx();
        else if (a == "--step") { c.step0 = std::stoi(nx()); c.step0_explicit = 1; }
        else if (a == "--nsteps") { c.nsteps = std::stoi(nx()); c.nsteps_explicit = 1; }
        else if (a == "--blocks") c.blocks = std::stoi(nx());
        else if (a == "--vae-decode") c.vae_decode = 1;
        else if (a == "--vae") c.vae_model = nx();
        else if (a == "--vae-image") c.vae_image = nx();
        else if (a == "--audio-vae") c.audio_vae_model = nx();
        else if (a == "--vae-ref") c.vae_ref = nx();
        else if (a == "--audio-ref") c.audio_ref = nx();
        else if (a == "--dump-tables") c.dump_tables = 1;
        else if (a == "--weight-pkg") c.weight_pkg = nx();
        else if (a == "--adaln-pkg") c.adaln_pkg = nx();
        else if (a == "--dump-weight-pkg") c.dump_weight_pkg = nx();
        else if (a == "--dump-adaln-pkg") c.dump_adaln_pkg = nx();
        else if (a == "--model-variant") c.model_variant = nx();
        else if (a == "--pkg-info") c.pkg_info = nx();
        else if (a == "--lora") {
            std::string v = nx();
            if (!c.lora_path.empty()) { std::fprintf(stderr, "only one --lora adapter is supported in v1\n"); std::exit(2); }
            c.lora_path = v;
            const size_t at = v.rfind(':');
            if (at != std::string::npos && at + 1 < v.size()) {
                char *end = nullptr;
                const float x = std::strtof(v.c_str() + at + 1, &end);
                if (end && *end == '\0') { c.lora_path = v.substr(0, at); c.lora_strength = x; }
            }
        }
        else if (a == "--lora-strength") c.lora_strength = std::stof(nx());
        else if (a == "--lora-qkv-layout") {
            const std::string v = nx();
            if (v == "auto") c.lora_qkv_layout = 0;
            else if (v == "contiguous") c.lora_qkv_layout = 1;
            else if (v == "per-head") c.lora_qkv_layout = 2;
            else { std::fprintf(stderr, "bad --lora-qkv-layout %s\n", v.c_str()); std::exit(2); }
        }
        else if (a == "--lora-compute") {
            const std::string v = nx();
            if (v == "auto") c.lora_compute = 0;
            else if (v == "bf16") c.lora_compute = 1;
            else if (v == "f32") c.lora_compute = 2;
            else { std::fprintf(stderr, "bad --lora-compute %s\n", v.c_str()); std::exit(2); }
        }
        else if (a == "--lora-delta-dtype") {
            const std::string v = nx();
            if (v == "f32") c.lora_delta = 0;
            else if (v == "bf16") c.lora_delta = 1;
            else { std::fprintf(stderr, "bad --lora-delta-dtype %s\n", v.c_str()); std::exit(2); }
        }
        else if (a == "--lora-strict") c.lora_strict = 1;
        else if (a == "--lora-no-partial") c.lora_allow_partial = 0;
        else if (a == "--lora-allow-partial") c.lora_allow_partial = 1;
        else if (a == "--lora-inspect") c.lora_inspect = 1;
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); std::exit(2); }
    }
    return c;
}

int main(int argc, char **argv) {
    Config cfg = parse(argc, argv);
    if (!cfg.pkg_info.empty()) {
        real_pkg_info(cfg.pkg_info);
        return 0;
    }
    if (cfg.encode_phase) {
        const int rc = run_encode_phase(cfg);
        if (rc != 0) return rc;
        // Encode phase is a standalone mode by default; only an explicit
        // --real chains into the DiT phase in the same process.
        if (!cfg.real_explicit) return 0;
        logf("phase switch: native encode phase complete; loading DiT/Ulysses phase");
    }
    if (cfg.lora_inspect) cfg.real_explicit = 1;
    return run_real(cfg);
}
