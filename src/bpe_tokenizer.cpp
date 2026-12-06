// TINY9 - bpe_tokenizer.cpp
#include "tiny9/bpe_tokenizer.h"

#include <algorithm>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace tiny9 {
namespace {
constexpr char kMagic[] = "T9BPE01";
void put_u32(std::ostream& o, std::uint32_t v) { o.write(reinterpret_cast<const char*>(&v), 4); }
std::uint32_t get_u32(std::istream& i) { std::uint32_t v{}; i.read(reinterpret_cast<char*>(&v), 4); if (!i) throw std::runtime_error("bpe: truncated file"); return v; }
}

void BpeTokenizer::rebuild_lookup() {
    token_to_id_.clear();
    for (std::size_t i = 1; i < tokens_.size(); ++i) token_to_id_.emplace(tokens_[i], static_cast<int>(i));
}

void BpeTokenizer::train(const std::string& text, int vocabulary_size, int min_frequency) {
    if (vocabulary_size < 257) throw std::runtime_error("bpe: vocabulary_size must be at least 257");
    if (min_frequency < 1) throw std::runtime_error("bpe: min_frequency must be positive");
    tokens_.clear(); merges_.clear();
    tokens_.push_back("<unk>");
    for (int b = 0; b < 256; ++b) tokens_.push_back(std::string(1, static_cast<char>(b)));
    std::vector<int> ids; ids.reserve(text.size());
    for (unsigned char c : text) ids.push_back(static_cast<int>(c) + 1);

    while (static_cast<int>(tokens_.size()) < vocabulary_size && ids.size() > 1) {
        std::unordered_map<std::uint64_t, int> counts;
        for (std::size_t i = 1; i < ids.size(); ++i) {
            const std::uint64_t key = (static_cast<std::uint64_t>(ids[i - 1]) << 32) | static_cast<std::uint32_t>(ids[i]);
            ++counts[key];
        }
        int best_a = -1, best_b = -1, best_count = 0;
        for (const auto& kv : counts) {
            const int a = static_cast<int>(kv.first >> 32), b = static_cast<int>(kv.first & 0xffffffffu);
            if (kv.second > best_count || (kv.second == best_count && std::pair<int,int>(a,b) < std::pair<int,int>(best_a,best_b)))
                best_a = a, best_b = b, best_count = kv.second;
        }
        if (best_count < min_frequency) break;
        const int new_id = static_cast<int>(tokens_.size());
        tokens_.push_back(tokens_[best_a] + tokens_[best_b]);
        merges_.emplace_back(best_a, best_b);
        std::vector<int> next; next.reserve(ids.size());
        for (std::size_t i = 0; i < ids.size();) {
            if (i + 1 < ids.size() && ids[i] == best_a && ids[i + 1] == best_b) next.push_back(new_id), i += 2;
            else next.push_back(ids[i++]);
        }
        ids.swap(next);
    }
    rebuild_lookup();
}

std::vector<int> BpeTokenizer::encode(const std::string& text, int* unknown_count) const {
    std::vector<int> ids; ids.reserve(text.size());
    for (unsigned char c : text) ids.push_back(static_cast<int>(c) + 1);
    for (const auto& merge : merges_) {
        const int new_id = static_cast<int>(&merge - merges_.data()) + 257;
        std::vector<int> next; next.reserve(ids.size());
        for (std::size_t i = 0; i < ids.size();) {
            if (i + 1 < ids.size() && ids[i] == merge.first && ids[i + 1] == merge.second) next.push_back(new_id), i += 2;
            else next.push_back(ids[i++]);
        }
        ids.swap(next);
    }
    if (unknown_count) *unknown_count = 0;
    return ids;
}

std::string BpeTokenizer::decode_token(int id) const {
    if (id <= 0 || id >= vocab_size()) return {};
    return tokens_[static_cast<std::size_t>(id)];
}
std::string BpeTokenizer::decode(const std::vector<int>& ids) const {
    std::string out;
    for (int id : ids) out += decode_token(id);
    return out;
}

void BpeTokenizer::save(const std::string& path) const {
    std::ofstream o(path, std::ios::binary | std::ios::trunc);
    if (!o) throw std::runtime_error("bpe: cannot open for writing: " + path);
    o.write(kMagic, 7); put_u32(o, static_cast<std::uint32_t>(tokens_.size())); put_u32(o, static_cast<std::uint32_t>(merges_.size()));
    for (const auto& token : tokens_) { put_u32(o, static_cast<std::uint32_t>(token.size())); o.write(token.data(), static_cast<std::streamsize>(token.size())); }
    for (const auto& m : merges_) put_u32(o, static_cast<std::uint32_t>(m.first)), put_u32(o, static_cast<std::uint32_t>(m.second));
    if (!o) throw std::runtime_error("bpe: write failed");
}

void BpeTokenizer::load(const std::string& path) {
    std::ifstream i(path, std::ios::binary); if (!i) throw std::runtime_error("bpe: cannot open: " + path);
    char magic[7]; i.read(magic, 7); if (!i || std::string(magic, 7) != std::string(kMagic, 7)) throw std::runtime_error("bpe: invalid vocabulary file");
    const auto nv = get_u32(i), nm = get_u32(i);
    if (nv < 257 || nv > 1000000 || nm != nv - 257) throw std::runtime_error("bpe: invalid vocabulary/merge counts");
    tokens_.clear(); tokens_.reserve(nv);
    for (std::uint32_t n = 0; n < nv; ++n) { const auto len = get_u32(i); if (len > 10000000) throw std::runtime_error("bpe: token too large"); std::string s(len, '\0'); i.read(s.data(), len); if (!i) throw std::runtime_error("bpe: truncated token"); tokens_.push_back(std::move(s)); }
    merges_.clear(); merges_.reserve(nm);
    for (std::uint32_t n = 0; n < nm; ++n) { const auto a = get_u32(i), b = get_u32(i); if (a >= nv || b >= nv || a < 1 || b < 1) throw std::runtime_error("bpe: invalid merge"); merges_.emplace_back(static_cast<int>(a), static_cast<int>(b)); }
    rebuild_lookup();
}
}  // namespace tiny9
