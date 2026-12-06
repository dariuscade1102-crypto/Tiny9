// TINY9 - tokenizer.h
// Byte-level tokenizer with a corpus-derived vocabulary.
//
//   id 0            : <unk> (never seen in training; masked out when sampling)
//   id 1 .. V-1     : the distinct bytes that occur in the training corpus, sorted
//
// Working on bytes means any UTF-8 text can be handled and the vocabulary stays
// tiny (about 60-100 entries for English text). A BPE tokenizer can replace this
// class later without touching the model: it only needs encode/decode/size.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace tiny9 {

class Tokenizer {
public:
    static constexpr int kUnk = 0;

    // Build the vocabulary from raw text.
    void build(const std::string& text);

    // Restore from a saved vocabulary (entry 0 is the <unk> placeholder).
    void set_vocab(const std::vector<std::uint8_t>& id_to_byte);
    const std::vector<std::uint8_t>& vocab() const { return id_to_byte_; }

    int vocab_size() const { return static_cast<int>(id_to_byte_.size()); }

    // Unknown bytes become <unk>; if `unknown_count` is given it receives how many.
    std::vector<int> encode(const std::string& text, int* unknown_count = nullptr) const;
    std::string decode(const std::vector<int>& ids) const;
    std::string decode_token(int id) const;

private:
    void rebuild_lookup();
    std::vector<std::uint8_t> id_to_byte_;
    std::array<int, 256> byte_to_id_{};
};

}  // namespace tiny9
