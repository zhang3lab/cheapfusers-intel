// h3_lora.h -- host-side MiniMax-H3 community LoRA parser and canonical plan.
//
// The loader is deliberately torch-free: it reads one safetensors file, detects
// the serialization envelope (native/Diffusers/Musubi, PEFT/Kohya, component),
// maps module names to the runtime's canonical targets, applies the row
// transforms (per-head QKV, gate/up fc1), and packs the factors in the runtime
// compute dtype.  The runtime then only sees H3LoraModule records and byte
// offsets into `factors`; it never needs to know which trainer wrote the file.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "real.h"   // RealDims, SafeTensors

enum class H3LoraFormat {
    H3_NATIVE,
    MUSUBI_KOHYA,
    DIFFSYNTH_PEFT,
    DIFFUSERS_PEFT,
    UNKNOWN,
};

enum class H3LoraQkvLayout {
    AUTO,          // no --lora-qkv-layout supplied: infer from the envelope
    CONTIGUOUS,    // stacked [Q;K;V]
    PER_HEAD,      // [Q0 K0 V0 | Q1 K1 V1 | ...]
};

enum class H3LoraCompute {
    AUTO,          // preserve F32 factors as F32; F16/BF16 as BF16
    BF16,
    F32,
};

enum class H3LoraDeltaDtype {
    F32,
    BF16,
};

enum class H3LoraTargetKind {
    BlockQKV,
    BlockAttnOut,
    BlockMLPFC1,
    BlockMLPFC2,
    BlockAdaLN,

    RefinerQKV,
    RefinerAttnOut,
    RefinerMLPFC1,
    RefinerMLPFC2,

    FinalAdaLN,

    VideoPatchProj,
    AudioPatchProj,
    ConditionProj,
    TimeEmbedIn,
    TimeEmbedOut,
    VideoOut,
    AudioOut,
};

// One factor pair (A, B) mapped to a canonical target.  `out_begin/out_rows`
// address the target's output rows: a fused block.qkv target uses the full
// [0,3*di), while Diffusers to_q/k/v become three modules on [0,di), [di,2di),
// [2di,3di).  `slot` is the runtime upload slot (block layer or layers+refiner
// layer); -1 means host-only (AdaLN/final/standalone, not uploaded per step).
struct H3LoraModule {
    H3LoraTargetKind kind = H3LoraTargetKind::BlockQKV;
    bool refiner = false;
    int layer = 0;
    int slot = -1;

    int in = 0;
    int rank = 0;
    int out_begin = 0;
    int out_rows = 0;
    float alpha = 0.0f;

    size_t a_off = 0;   // bytes into H3LoraAdapter::factors
    size_t b_off = 0;
};

struct H3LoraReport {
    H3LoraFormat format = H3LoraFormat::UNKNOWN;
    H3LoraQkvLayout qkv_layout = H3LoraQkvLayout::AUTO;
    std::string layout_desc;       // "contiguous" / "per-head" / "split"
    bool layout_inferred = true;
    H3LoraCompute compute = H3LoraCompute::AUTO;
    std::string compute_name;      // "bf16" / "f32"
    std::string alpha_source;      // "per-module" / "metadata" / "fallback"

    int total_tensor_keys = 0;
    int adapter_modules = 0;
    int mapped_modules = 0;
    int missing_modules = 0;
    int unsupported_modules = 0;
    int shape_mismatches = 0;
    int unknown_keys = 0;
    float coverage = 0.0f;

    std::vector<std::string> warnings;
    std::vector<std::string> skipped_keys;
};

struct H3LoraOptions {
    float strength = 1.0f;
    bool strict = false;
    bool allow_partial = true;
    H3LoraQkvLayout qkv_layout = H3LoraQkvLayout::AUTO;
    H3LoraCompute compute = H3LoraCompute::AUTO;
    H3LoraDeltaDtype delta = H3LoraDeltaDtype::F32;
    std::string component = "transformer";
};

// Host-side AdaLN LoRA delta for the timesteps of one run.  `block` is in the
// same pre-fold, pre-RMSNorm layout as RealAdaLN::tab ([layer][slot][18*d],
// including the base table's bias already present); `final_lin` is the additive
// delta to norm_out.linear's [2*d] output before its bias/bf16 step.  The
// runtime adds the per-step gathered slices at assembly time, just like the
// attachment semantics of v1; it does not write a per-adapter AdaLN pkg.
struct H3LoraAdaLnDelta {
    int layers = 0;
    int slots = 0;
    int d = 0;
    int adaln_n = 0;
    bool has_block = false;
    bool has_final = false;
    std::vector<float> ts;
    std::vector<float> block;      // [layer][slot][adaln_n] f32 pre-fold
    std::vector<float> final_lin;  // [slot][2*d] f32 pre-bias

    // Gather this step's timesteps into [layers][T][adaln_n] / [T][2*d].
    void gather_block(int used_layers, int T, const float *unique_ts,
            std::vector<float> &out) const;
    void gather_final(int T, const float *unique_ts, std::vector<float> &out) const;
};

struct H3LoraAdapter {
    std::string path;
    float strength = 1.0f;
    H3LoraFormat format = H3LoraFormat::UNKNOWN;
    H3LoraQkvLayout qkv_layout = H3LoraQkvLayout::AUTO;
    std::string layout_desc;
    H3LoraCompute compute = H3LoraCompute::AUTO;
    H3LoraDeltaDtype delta = H3LoraDeltaDtype::F32;
    H3LoraReport report;

    int layers = 0;
    int refiner_layers = 0;

    // All canonical modules, sorted so every per-step slot is contiguous and
    // host-only modules (slot -1) come after the per-step blob.
    std::vector<H3LoraModule> modules;

    // Per-step upload slices.  slot_off[l] is the byte offset of block layer l;
    // slot_off[layers+r] is token-refiner layer r.  slot_bytes is the size of
    // that contiguous slice (zero if the adapter has no target there).
    std::vector<size_t> slot_off;
    std::vector<size_t> slot_bytes;
    size_t max_slot_bytes = 0;

    // Canonical factors, layer-major for per-step slots; host-only modules are
    // packed after them.  Each A/B is row-major in the compute dtype and uses
    // the same `a_off`/`b_off` in the host and device copies.
    std::vector<uint8_t> factors;

    size_t host_bytes() const { return factors.size(); }
    bool has_host_targets() const;
};

struct H3LoraRuntimeDims {
    size_t max_slot_bytes = 0;
    int max_in = 0;
    int max_rank = 0;
    int max_out_rows = 0;
};

const char *h3_lora_format_name(H3LoraFormat f);
const char *h3_lora_kind_name(H3LoraTargetKind k);
const char *h3_lora_qkv_layout_name(H3LoraQkvLayout l);
const char *h3_lora_compute_name(H3LoraCompute c);
std::string h3_lora_report_text(const H3LoraAdapter &a);

// Parse one LoRA file.  On a semantic error (ambiguous envelope, conflicting
// --lora-qkv-layout, malformed A/B pair, shape mismatch in strict mode) returns
// false with `err` set.  Partial loads are governed by the options/report.
bool h3_lora_load(const std::string &path, const RealDims &dims,
        const H3LoraOptions &opt, H3LoraAdapter &out, std::string &err);
H3LoraRuntimeDims h3_lora_runtime_dims(const H3LoraAdapter &a);

// Compute the host AdaLN / final-AdaLN deltas for the run's unique timesteps.
// v1 attaches them in memory (no per-adapter AdaLN package).  `layers_used`
// limits the per-block table to cfg.blocks; adapter layers beyond it are
// ignored.  Returns true with has_block/has_final false if there is nothing to
// apply.
bool h3_lora_adaln_compute(const H3LoraAdapter &a, const RealDims &dims,
        const RealWeights &w, int layers_used, const std::vector<float> &ts,
        H3LoraAdaLnDelta &out, std::string &err);

// Host-side convenience: whether the adapter has a target of this kind/layer.
const H3LoraModule *h3_lora_find(const H3LoraAdapter &a, H3LoraTargetKind kind,
        bool refiner, int layer);
