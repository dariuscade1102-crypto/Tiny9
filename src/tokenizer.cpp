// TINY9 - tokenizer.cpp
#include "tiny9/tokenizer.h"

#include <stdexcept>

namespace tiny9 {

void Tokenizer::build(const std::string& text) {
    std::array<bool, 256> seen{};
    for (unsigned char ch : text) seen[ch] = true;
    id_to_byte_.clear();
    id_to_byte_.push_back(0);  // <unk>
    for (int b = 0; b < 256; ++b)
        if (seen[static_cast<std::size_t>(b)]) id_to_byte_.push_back(static_cast<std::uint8_t>(b));
    rebuild_lookup();
}

void Tokenizer::set_vocab(const std::vector<std::uint8_t>& id_to_byte) {
    if (id_to_byte.empty()) throw std::runtime_error("tokenizer: empty vocabulary");
    id_to_byte_ = id_to_byte;
    rebuild_lookup();
}

void Tokenizer::rebuild_lookup() {
    byte_to_id_.fill(kUnk);
    for (std::size_t id = 1; id < id_to_byte_.size(); ++id) byte_to_id_[id_to_byte_[id]] = static_cast<int>(id);
}

std::vector<int> Tokenizer::encode(const std::string& text, int* unknown_count) const {
    std::vector<int> ids;
    ids.reserve(text.size());
    int unknown = 0;
    for (unsigned char ch : text) {
        const int id = byte_to_id_[ch];
        if (id == kUnk) ++unknown;
        ids.push_back(id);
    }
    if (unknown_count != nullptr) *unknown_count = unknown;
    return ids;
}

std::string Tokenizer::decode_token(int id) const {
    if (id <= 0 || id >= vocab_size()) return std::string();
    return std::string(1, static_cast<char>(id_to_byte_[static_cast<std::size_t>(id)]));
}

std::string Tokenizer::decode(const std::vector<int>& ids) const {
    std::string out;
    out.reserve(ids.size());
    for (int id : ids) out += decode_token(id);
    return out;
}

}  // namespace tiny9
