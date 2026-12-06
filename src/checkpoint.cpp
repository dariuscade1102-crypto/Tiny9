// TINY9 - checkpoint.cpp
#include "tiny9/checkpoint.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

namespace tiny9 {

namespace {

constexpr char kMagic[8] = {'T', 'I', 'N', 'Y', '9', 'C', 'K', '1'};
constexpr char kEnd[4] = {'E', 'N', 'D', '9'};
constexpr std::uint32_t kVersion = 1;

template <typename T>
void put(std::ostream& os, T v) {
    os.write(reinterpret_cast<const char*>(&v), sizeof(T));
}

template <typename T>
T get(std::istream& is) {
    T v{};
    is.read(reinterpret_cast<char*>(&v), sizeof(T));
    if (!is) throw std::runtime_error("checkpoint: unexpected end of file");
    return v;
}

void put_floats(std::ostream& os, const Tensor& t) {
    os.write(reinterpret_cast<const char*>(t.data()), static_cast<std::streamsize>(t.size() * sizeof(float)));
}

void get_floats(std::istream& is, Tensor& t) {
    is.read(reinterpret_cast<char*>(t.data()), static_cast<std::streamsize>(t.size() * sizeof(float)));
    if (!is) throw std::runtime_error("checkpoint: unexpected end of file");
}

}  // namespace

void save_checkpoint(const std::string& path, const Model& model, const Tokenizer& tok, std::int64_t step,
                     bool include_optimizer_state) {
    const Config& cfg = model.config();
    if (tok.vocab_size() != cfg.vocab_size) throw std::runtime_error("save_checkpoint: tokenizer/model vocab mismatch");

    const std::string tmp = path + ".tmp";
    {
        std::ofstream os(tmp, std::ios::binary | std::ios::trunc);
        if (!os) throw std::runtime_error("cannot open for writing: " + tmp);

        os.write(kMagic, sizeof(kMagic));
        put<std::uint32_t>(os, kVersion);
        put<std::int32_t>(os, cfg.n_layer);
        put<std::int32_t>(os, cfg.n_head);
        put<std::int32_t>(os, cfg.n_embd);
        put<std::int32_t>(os, cfg.block_size);
        put<std::int32_t>(os, cfg.vocab_size);
        put<std::int64_t>(os, step);
        os.write(reinterpret_cast<const char*>(tok.vocab().data()), static_cast<std::streamsize>(tok.vocab().size()));
        put<std::uint32_t>(os, static_cast<std::uint32_t>(model.params().size()));
        put<std::uint32_t>(os, include_optimizer_state ? 1u : 0u);

        for (const Param& p : model.params()) {
            put<std::uint32_t>(os, static_cast<std::uint32_t>(p.name.size()));
            os.write(p.name.data(), static_cast<std::streamsize>(p.name.size()));
            put<std::int32_t>(os, p.rows());
            put<std::int32_t>(os, p.cols());
            put_floats(os, p.w);
            if (include_optimizer_state) {
                put_floats(os, p.m);
                put_floats(os, p.v);
            }
        }
        os.write(kEnd, sizeof(kEnd));
        os.flush();
        if (!os) throw std::runtime_error("write failed: " + tmp);
    }

    namespace fs = std::filesystem;
    std::error_code ec;
    fs::rename(tmp, path, ec);
    if (ec) {  // some platforms refuse to overwrite an existing file
        fs::remove(path, ec);
        ec.clear();
        fs::rename(tmp, path, ec);
        if (ec) throw std::runtime_error("cannot move checkpoint into place: " + ec.message());
    }
}

LoadedCheckpoint load_checkpoint(const std::string& path) {
    std::ifstream is(path, std::ios::binary);
    if (!is) throw std::runtime_error("cannot open checkpoint: " + path);

    char magic[8];
    is.read(magic, sizeof(magic));
    if (!is || std::memcmp(magic, kMagic, sizeof(kMagic)) != 0)
        throw std::runtime_error("not a TINY9 checkpoint: " + path);
    const auto version = get<std::uint32_t>(is);
    if (version != kVersion) throw std::runtime_error("unsupported checkpoint version " + std::to_string(version));

    Config cfg;
    cfg.n_layer = get<std::int32_t>(is);
    cfg.n_head = get<std::int32_t>(is);
    cfg.n_embd = get<std::int32_t>(is);
    cfg.block_size = get<std::int32_t>(is);
    cfg.vocab_size = get<std::int32_t>(is);
    cfg.validate();  // also protects against absurd allocations from a corrupt header

    LoadedCheckpoint out;
    out.step = get<std::int64_t>(is);

    std::vector<std::uint8_t> vocab(static_cast<std::size_t>(cfg.vocab_size));
    is.read(reinterpret_cast<char*>(vocab.data()), static_cast<std::streamsize>(vocab.size()));
    if (!is) throw std::runtime_error("checkpoint: unexpected end of file");
    out.tokenizer.set_vocab(vocab);

    out.model = std::make_unique<Model>(cfg);
    const auto n_tensors = get<std::uint32_t>(is);
    const bool has_opt = get<std::uint32_t>(is) != 0;
    out.has_optimizer_state = has_opt;
    if (n_tensors != out.model->params().size())
        throw std::runtime_error("checkpoint: tensor count does not match the model architecture");

    for (Param& p : out.model->params()) {
        const auto name_len = get<std::uint32_t>(is);
        if (name_len > 256) throw std::runtime_error("checkpoint: corrupt tensor name");
        std::string name(name_len, '\0');
        is.read(&name[0], static_cast<std::streamsize>(name_len));
        const auto rows = get<std::int32_t>(is);
        const auto cols = get<std::int32_t>(is);
        if (!is || name != p.name || rows != p.rows() || cols != p.cols())
            throw std::runtime_error("checkpoint: tensor '" + p.name + "' is missing or has the wrong shape");
        get_floats(is, p.w);
        if (has_opt) {
            get_floats(is, p.m);
            get_floats(is, p.v);
        }
    }

    char end[4];
    is.read(end, sizeof(end));
    if (!is || std::memcmp(end, kEnd, sizeof(kEnd)) != 0) throw std::runtime_error("checkpoint: missing end marker (truncated file?)");
    return out;
}

}  // namespace tiny9
