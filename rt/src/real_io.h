// real_io.h -- file formats for the real-input (fl2va ladder) path.
//
// No torch, no numpy at runtime: the fixtures are .npy / .npz (plain zip,
// stored or deflate) and the checkpoint is safetensors.  This header is the
// whole IO surface of the real path.
//
//   * npy_read / npy_write_f32 -- .npy v1/v2/v3, C order, little endian.
//   * npz_read / npz_list     -- .npz read (zlib inflate for deflated members).
//   * SafeTensors             -- mmap of one shard + its JSON header.
//   * StIndex                 -- the checkpoint's `*.index.json` (name -> shard).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

// ---------------------------------------------------------------------------
// npy / npz
// ---------------------------------------------------------------------------
enum class NpDtype {
    F32, F64, F16, BF16, I64, U32, I32, I16, U16, U8, I8, BOOL, UNKNOWN
};

const char *np_dtype_name(NpDtype d);
size_t np_dtype_size(NpDtype d);

struct NpyArray {
    NpDtype dtype = NpDtype::UNKNOWN;
    std::vector<int64_t> shape;
    std::vector<uint8_t> data;   // raw, little endian, C order

    size_t count() const;        // product of shape
    size_t bytes() const { return data.size(); }
    const void *ptr() const { return data.data(); }
    // typed accessors (die on a shape/dtype mismatch)
    const float *f32() const;
    const double *f64() const;
    const int64_t *i64() const;
    const int32_t *i32() const;
    const uint16_t *u16() const;
};

// Parse an .npy image that is already in memory (used by npz_read).
bool npy_parse(const uint8_t *p, size_t n, NpyArray &out, std::string &err);
bool npy_read(const std::string &path, NpyArray &out, std::string &err);

// Write a C-order float32 .npy (the dtype the ladder fixtures use).
bool npy_write_f32(const std::string &path, const float *data,
        const std::vector<int64_t> &shape, std::string &err);
// Write a C-order uint8 .npy (the decoded video frames).
bool npy_write_u8(const std::string &path, const uint8_t *data,
        const std::vector<int64_t> &shape, std::string &err);
// Write a C-order int32 .npy (input-pack token tags).
bool npy_write_i32(const std::string &path, const int32_t *data,
        const std::vector<int64_t> &shape, std::string &err);
// Write a C-order uint32 .npy (the QKV exponent histograms).
bool npy_write_u32(const std::string &path, const uint32_t *data,
        const std::vector<int64_t> &shape, std::string &err);

bool npz_list(const std::string &path, std::vector<std::string> &names, std::string &err);
bool npz_read(const std::string &path, const std::string &member, NpyArray &out,
        std::string &err);

// Small JSON metadata files (model_index.json, variant sidecars) -- not the
// safetensors/index parsers.  `dotted` is an object path such as
// "_minimax_h3.partition".  found=false means a component was missing; a false
// return means the file could not be read/parsed or had the wrong value type.
bool json_file_get_string(const std::string &path, const std::string &dotted,
        std::string &out, bool &found, std::string &err);
bool json_file_get_kind(const std::string &path, const std::string &dotted,
        std::string &kind, bool &found, std::string &err);

// ---------------------------------------------------------------------------
// safetensors
// ---------------------------------------------------------------------------
struct StTensor {
    std::string dtype;            // "BF16", "F32", ...
    std::vector<int64_t> shape;
    const uint8_t *data = nullptr;   // points into the shard's mmap
    size_t nbytes = 0;
    int64_t rows() const { return shape.empty() ? 0 : shape[0]; }
    int64_t cols() const;         // product of shape[1:]
};

struct SafeTensors {
    void *map = nullptr;
    size_t map_bytes = 0;
    std::string path;   // for posix_fadvise(DONTNEED) once the shard is done
    std::vector<std::string> names;
    std::vector<StTensor> tensors;
    // safetensors __metadata__ (string -> string), kept for LoRA alpha / tool
    // provenance.  The tensor header itself never carries these entries.
    std::vector<std::pair<std::string, std::string>> metadata;

    SafeTensors() = default;
    SafeTensors(const SafeTensors &) = delete;
    SafeTensors &operator=(const SafeTensors &) = delete;
    bool open(const std::string &path, std::string &err);
    void close();
    void drop_page_cache() const;   // POSIX_FADV_DONTNEED on the whole shard
    // pread one tensor into `dst` (host memory).  A single-threaded walk of the
    // mmap costs a minor fault per 64 KB and runs at 0.68 GB/s on a cold shard;
    // pread gets the disk's 2.2 GB/s (measured, PERF_adaln_and_fetch.md).
    bool read_into(const StTensor &t, void *dst) const;
    // async readahead of one tensor's range (POSIX_FADV_WILLNEED): the AdaLN
    // precompute reads 26 GB from cold shards, and a single pread stream only gets
    // 1.2 GB/s of the disk's 2.2 GB/s without lookahead.
    void prefetch(const StTensor &t) const;
    const StTensor *find(const std::string &name) const;
    const std::string *meta(const char *key) const;
    ~SafeTensors() { close(); }
};

struct StIndex {
    // name -> shard file name, sorted by name
    std::vector<std::pair<std::string, std::string>> map;
    bool load(const std::string &path, std::string &err);
    std::string shard_for(const std::string &name) const;
    std::vector<std::string> with_prefix(const std::string &prefix) const;
};

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------
// bf16 -> f32 and back live in rt.h (bit tricks); these are the byte-level
// views used by the loaders.
static inline float st_bf16_to_f32(uint16_t u) {
    uint32_t b = uint32_t(u) << 16;
    float f;
    __builtin_memcpy(&f, &b, 4);
    return f;
}

// Copy a safetensors tensor into a host float buffer (BF16/F32/F16 supported).
bool st_to_f32(const StTensor &t, std::vector<float> &out, std::string &err);
// Copy into bf16 words (BF16 passthrough, F32 rounded).
bool st_to_bf16(const StTensor &t, std::vector<uint16_t> &out, std::string &err);
