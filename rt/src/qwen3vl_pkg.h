// qwen3vl_pkg.h -- Qwen3-VL cinfba-12bit weight package (escape mode).
//
// The tower GEMMs use cinfba scheme-B streams (1.5 B/value) with the escape
// sidecar enabled.  Every GEMM weight blob is [stream][escval], where escval is
// 16 bytes per escaped record; the kernel's sidecar base is
// stream_start + 1.5*K*N.  The package stores the 27 vision blocks (original
// D72 qkv, proj, fc1, fc2), the four merger pairs (pooler + three deepstack
// mergers), 50 text layers (qkv, o, gate_up, down), and the token embedding
// table.  The non-GEMM tensors (biases, norms, position table) stay in the BF16
// checkpoint.
//
// File layout (format v4):
//   [QwenPkgHeader: 4096 B]
//   [tensor blobs, each stream followed by its escval sidecar]
//   [padding to 16 B]
//   [QwenPkgTensor table: 318 * 16 B]
// The header stores the table offset/size and the blob totals; the table gives
// every blob's file offset, stream size and escval size.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "qwen3vl_common.h"

namespace qwen3vl {

constexpr uint32_t kQwenPkgVersion = 4;
constexpr uint32_t kQwenPkgHeaderBytes = 4096;
constexpr size_t kQwenPkgTensorCount = 318;  // 1 + 27*4 + 4*2 + 50*4 + embedding

struct QwenPkgLayout {
    size_t header_bytes = kQwenPkgHeaderBytes;
    size_t patch_bytes = 0;
    size_t block_qkv_bytes = 0, block_proj_bytes = 0, block_fc1_bytes = 0, block_fc2_bytes = 0;
    size_t block_bytes = 0;
    size_t merger_fc1_bytes = 0, merger_fc2_bytes = 0, merger_bytes = 0;
    size_t text_qkv_bytes = 0, text_o_bytes = 0, text_gu_bytes = 0, text_down_bytes = 0;
    size_t text_layer_bytes = 0;
    size_t embedding_bytes = 0;

    // Tensor-table order: patch; vision blocks (qkv,proj,fc1,fc2); mergers
    // (pooler,deep0..2 x fc1,fc2); text layers (qkv,o,gate_up,down).
    int vision_block_index(int layer, int role) const { return 1 + layer * 4 + role; }
    int vision_merger_index(int which, int role) const {
        return 1 + kVisionLayers * 4 + which * 2 + role;
    }
    int text_layer_index(int layer, int role) const {
        return 1 + kVisionLayers * 4 + (kVisionDeepstackCount + 1) * 2 + layer * 4 + role;
    }
    int embedding_index() const {
        return 1 + kVisionLayers * 4 + (kVisionDeepstackCount + 1) * 2 + kTextLayers * 4;
    }
    size_t tensor_count() const { return kQwenPkgTensorCount; }

    size_t vision_block_stream_bytes(int role) const;   // 0 qkv, 1 proj, 2 fc1, 3 fc2
    size_t vision_merger_stream_bytes(int role) const;  // 0 fc1, 1 fc2
    size_t text_layer_stream_bytes(int role) const;     // 0 qkv, 1 o, 2 gate_up, 3 down
    size_t stream_bytes_for_index(int index) const;
};

QwenPkgLayout qwen_pkg_layout();

#pragma pack(push, 1)
struct QwenPkgTensor {
    uint64_t offset;        // file offset of the blob (stream followed by escval)
    uint32_t stream_bytes;  // fixed 1.5*K*N
    uint32_t escval_bytes;  // 16 * escaped_records
};
#pragma pack(pop)
static_assert(sizeof(QwenPkgTensor) == 16, "QwenPkgTensor must be 16 bytes");

#pragma pack(push, 1)
struct QwenPkgHeader {
    char magic[8];
    uint32_t version;
    uint32_t header_bytes;
    uint32_t text_layers;
    uint32_t vision_layers;
    uint32_t vision_mergers;
    int32_t h_vision[6];   // patch, qkv, proj, fc1, fc2, merger
    int32_t h_text[4];     // global summary: qkv, o, gate_up, down
    uint8_t h_text_layer[kTextLayers][4];  // per-layer qkv, o, gate_up, down
    uint64_t model_sig;
    uint64_t payload_bytes;   // sum of all [stream+escval] blobs
    uint64_t vision_bytes;    // sum of vision blobs
    uint64_t text_bytes;      // sum of text blobs
    uint64_t patch_bytes;     // fixed stream sizes (for validation)
    uint64_t block_bytes;
    uint64_t merger_bytes;
    uint64_t text_layer_bytes;
    uint64_t embedding_bytes;
    int32_t h_embedding;
    uint32_t embedding_reserved;
    uint64_t table_offset;
    uint64_t table_bytes;
    uint32_t table_entries;
    uint32_t table_entry_size;
    uint64_t reserved[8];
};
#pragma pack(pop)
static_assert(sizeof(QwenPkgHeader) <= kQwenPkgHeaderBytes, "Qwen package header too large");

class QwenPkg {
public:
    QwenPkg();
    ~QwenPkg();
    QwenPkg(const QwenPkg &) = delete;
    QwenPkg &operator=(const QwenPkg &) = delete;

    bool open(const std::string &path, std::string &err);
    void close();
    bool is_open() const { return map_ != nullptr; }

    const QwenPkgHeader &header() const { return h_; }
    const QwenPkgLayout &layout() const { return L_; }
    const std::string &path() const { return path_; }

    const QwenPkgTensor &tensor(int index) const;
    const uint8_t *tensor_stream(int index) const;   // base of the cinfba stream
    size_t tensor_bytes(int index) const;            // stream + escval

    const uint8_t *vision_patch() const;
    size_t vision_patch_bytes() const;
    const uint8_t *vision_block(int layer, int role) const;
    size_t vision_block_bytes(int layer, int role) const;
    const uint8_t *vision_merger(int which, int role) const;
    size_t vision_merger_bytes(int which, int role) const;
    const uint8_t *text_layer(int layer, int role) const;
    size_t text_layer_bytes(int layer, int role) const;

    const uint8_t *embedding_stream() const;
    size_t embedding_stream_bytes() const;
    const uint8_t *embedding_escval() const;
    size_t embedding_escval_bytes() const;
    int h_embedding() const;
    // Decode one BF16 token-embedding row from the cinfba stream (lossless).
    bool embedding_row(int row, uint16_t *out, std::string &err) const;

    int h_vision(int role) const;
    int h_text(int role) const;             // global summary
    int h_text_layer(int layer, int role) const;

    // Compare the package's model identity with the checkpoint it is used with.
    bool verify(Ckpt &ck, std::string &err) const;

private:
    std::string path_;
    int fd_ = -1;
    void *map_ = nullptr;
    size_t size_ = 0;
    QwenPkgHeader h_{};
    QwenPkgLayout L_;
    const QwenPkgTensor *table_ = nullptr;
};

// Scan the checkpoint's GEMM weight exponent ranges, encode every stream in
// escape mode and write the package + sidecar manifest.  Used by
// tools/qwen3vl_pkg.cpp.
bool qwen_pkg_build(const std::string &ckpt_dir, const std::string &out_path,
                    int jobs, bool quiet, std::string &err);

} // namespace qwen3vl
