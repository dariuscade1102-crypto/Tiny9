// TINY9 - bpe_tokenizer.h
// Small dependency-free byte-level BPE tokenizer for experiments.
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace tiny9 {

class BpeTokenizer {
public:
    static constexpr int kUnk = 0;

    // Learn byte-pair merges from UTF-8 text. Bytes are used as the lossless
    // base alphabet, so UTF-8 is preserved without locale-dependent logic.
    void train(const std::string& text, int vocabulary_size, int min_frequency = 2);

    // Persist the learned vocabulary and ordered merge table.
    void save(const std::string& path) const;
    void load(const std::string& path);

    std::vector<int> encode(const std::string& text, int* unknown_count = nullptr) const;
    std::string decode(const std::vector<int>& ids) const;
    std::string decode_token(int id) const;
    int vocab_size() const { return static_cast<int>(tokens_.size()); }
    int merge_count() const { return static_cast<int>(merges_.size()); }
    const std::vector<std::string>& vocabulary() const { return tokens_; }

private:
    void rebuild_lookup();
    std::vector<std::string> tokens_;       // id 0 is <unk>, ids 1..255 are bytes when trained
    std::vector<std::pair<int, int>> merges_;
    std::unordered_map<std::string, int> token_to_id_;
};

}  // namespace tiny9
