// h3_tokenizer.h -- native Qwen2 BPE tokenizer for the MiniMax-H3 conditioner.
//
// Reads the Qwen2 vocabulary/merges and the added-token table from the
// MiniMax-H3 tokenizer directory, applies the Qwen2 NFC normalizer + byte-level
// BPE, and exposes the ids needed by the H3 presentation builder.
//
// The BPE/merge machinery is implemented here; ICU is used only for Unicode
// NFC/letter/number/space classification (no tokenizer or transformer code is
// imported).  This is the native replacement for Qwen2TokenizerFast in the
// P1 raw-input path.
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace h3 {

struct TokenizerStats {
    size_t vocab = 0;
    size_t merges = 0;
    size_t added = 0;
};

class Qwen2Tokenizer {
public:
    // tokenizer_dir holds vocab.json, merges.txt and tokenizer_config.json.
    bool load(const std::string &tokenizer_dir, std::string &err);

    // HF `tokenizer(text, add_special_tokens=False)["input_ids"]`.
    bool encode(const std::string &text, std::vector<int32_t> &ids, std::string &err) const;

    // Lookup by exact token string (added tokens first, then the base vocab).
    // Returns -1 when missing.
    int32_t token_id(const std::string &token) const;

    const TokenizerStats &stats() const { return stats_; }

private:
    struct Merge {
        int32_t rank = 0;
        int32_t merged_id = -1;
    };

    bool encode_normal(const std::string &text, std::vector<int32_t> &ids,
                       std::string &err) const;
    bool bpe_ids(const std::string &segment, std::vector<int32_t> &ids,
                 std::string &err) const;

    std::unordered_map<std::string, int32_t> vocab_;
    std::unordered_map<uint64_t, Merge> merges_;
    std::vector<std::pair<std::string, int32_t>> added_;   // longest first
    std::unordered_map<std::string, int32_t> added_by_name_;
    std::string byte_map_[256];
    int32_t byte_id_[256];
    TokenizerStats stats_;
    bool loaded_ = false;
};

}  // namespace h3
