// TINY9 - tensor.h
// Minimal 2-D float tensor, trainable parameter, and a portable RNG.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace tiny9 {

// Row-major 2-D float tensor. Deliberately tiny: everything in TINY9 is a
// matrix of shape [rows, cols] (a sequence of T tokens is a [T, C] matrix).
class Tensor {
public:
    Tensor() = default;
    Tensor(int rows, int cols)
        : rows_(rows), cols_(cols),
          data_(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols), 0.0f) {}

    int rows() const { return rows_; }
    int cols() const { return cols_; }
    std::size_t size() const { return data_.size(); }

    float* data() { return data_.data(); }
    const float* data() const { return data_.data(); }

    float& operator()(int r, int c) { return data_[static_cast<std::size_t>(r) * cols_ + c]; }
    float operator()(int r, int c) const { return data_[static_cast<std::size_t>(r) * cols_ + c]; }

    void zero() { std::fill(data_.begin(), data_.end(), 0.0f); }

private:
    int rows_ = 0;
    int cols_ = 0;
    std::vector<float> data_;
};

// A trainable tensor: value, gradient and the two Adam moment buffers.
struct Param {
    std::string name;
    bool decay;  // apply weight decay? (true for weight matrices, false for biases/LayerNorm)
    Tensor w;    // value
    Tensor g;    // gradient
    Tensor m;    // Adam first moment
    Tensor v;    // Adam second moment

    Param(std::string n, int rows, int cols, bool use_decay)
        : name(std::move(n)), decay(use_decay), w(rows, cols), g(rows, cols), m(rows, cols), v(rows, cols) {}

    int rows() const { return w.rows(); }
    int cols() const { return w.cols(); }
    std::size_t size() const { return w.size(); }
};

// xoshiro256** seeded through splitmix64. Unlike <random> distributions the
// output is identical on every compiler/OS, so runs are reproducible.
class Rng {
public:
    explicit Rng(std::uint64_t seed = 1) { reseed(seed); }

    void reseed(std::uint64_t seed) {
        std::uint64_t z = seed;
        for (auto& s : s_) {
            z += 0x9E3779B97F4A7C15ULL;
            std::uint64_t x = z;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
            s = x ^ (x >> 31);
        }
    }

    std::uint64_t next_u64() {
        const std::uint64_t result = rotl(s_[1] * 5, 7) * 9;
        const std::uint64_t t = s_[1] << 17;
        s_[2] ^= s_[0];
        s_[3] ^= s_[1];
        s_[1] ^= s_[2];
        s_[0] ^= s_[3];
        s_[2] ^= t;
        s_[3] = rotl(s_[3], 45);
        return result;
    }

    // Uniform in [0, 1).
    float uniform() { return static_cast<float>(next_u64() >> 40) * (1.0f / 16777216.0f); }

    // Uniform integer in [0, n).
    int randint(int n) {
        if (n <= 0) throw std::invalid_argument("Rng::randint requires n > 0");
        return static_cast<int>(next_u64() % static_cast<std::uint64_t>(n));
    }

    // Standard normal (Box-Muller).
    float normal() {
        const float u1 = 1.0f - uniform();  // (0, 1]
        const float u2 = uniform();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530717958647692f * u2);
    }

private:
    static std::uint64_t rotl(std::uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    std::uint64_t s_[4];
};

}  // namespace tiny9
