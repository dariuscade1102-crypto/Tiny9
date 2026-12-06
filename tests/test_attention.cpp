// TINY9 - tests/test_attention.cpp : causal multi-head self-attention
#include <cmath>
#include <vector>

#include "test_util.h"
#include "tiny9/model.h"
#include "tiny9/ops.h"

using namespace tiny9;
using namespace t9test;

namespace {
struct AttnCase {
    int T = 5, C = 8, H = 2;
    std::vector<float> qkv, att, out;
    explicit AttnCase(std::uint64_t seed = 1, int T_ = 5, int C_ = 8, int H_ = 2) : T(T_), C(C_), H(H_) {
        Rng rng(seed);
        qkv = random_vec(rng, static_cast<std::size_t>(T) * 3 * C);
        att.assign(static_cast<std::size_t>(H) * T * T, -1.0f);
        out.assign(static_cast<std::size_t>(T) * C, 0.0f);
    }
    void run() { attention_forward(qkv.data(), att.data(), out.data(), T, C, H); }
};
}  // namespace

T9_TEST(attention_rows_are_probabilities_and_causal) {
    AttnCase a;
    a.run();
    for (int h = 0; h < a.H; ++h)
        for (int i = 0; i < a.T; ++i) {
            float sum = 0;
            for (int j = 0; j < a.T; ++j) {
                const float p = a.att[(static_cast<std::size_t>(h) * a.T + i) * a.T + j];
                if (j > i) T9_CHECK(p == 0.0f);  // no peeking at the future
                else T9_CHECK(p > 0.0f && p <= 1.0f);
                sum += p;
            }
            T9_CHECK_NEAR(sum, 1.0, 1e-5);
        }
}

T9_TEST(attention_first_token_copies_its_own_value) {
    AttnCase a;
    a.run();
    // Token 0 can only attend to itself, so out[0] == V[0] for every head.
    for (int c = 0; c < a.C; ++c) T9_CHECK_NEAR(a.out[c], a.qkv[2 * a.C + c], 1e-6);
}

T9_TEST(attention_zero_query_gives_uniform_average_of_values) {
    AttnCase a;
    for (int t = 0; t < a.T; ++t)
        for (int c = 0; c < a.C; ++c) a.qkv[static_cast<std::size_t>(t) * 3 * a.C + c] = 0.0f;  // Q = 0
    a.run();
    const int i = 3;  // token 3 averages values of tokens 0..3
    for (int c = 0; c < a.C; ++c) {
        double mean = 0;
        for (int j = 0; j <= i; ++j) mean += a.qkv[static_cast<std::size_t>(j) * 3 * a.C + 2 * a.C + c];
        mean /= (i + 1);
        T9_CHECK_NEAR(a.out[static_cast<std::size_t>(i) * a.C + c], mean, 1e-5);
    }
}

T9_TEST(attention_output_ignores_future_tokens) {
    AttnCase a(3), b(3);
    // Corrupt everything from token 3 on in b; outputs for tokens 0..2 must not change.
    for (int t = 3; t < b.T; ++t)
        for (int c = 0; c < 3 * b.C; ++c) b.qkv[static_cast<std::size_t>(t) * 3 * b.C + c] += 5.0f;
    a.run();
    b.run();
    for (int t = 0; t < 3; ++t)
        for (int c = 0; c < a.C; ++c)
            T9_CHECK(a.out[static_cast<std::size_t>(t) * a.C + c] == b.out[static_cast<std::size_t>(t) * a.C + c]);
}

T9_TEST(attention_heads_are_independent) {
    AttnCase a(5), b(5);
    // Change only head 1's Q/K/V columns in b; head 0's output columns must be identical.
    const int D = a.C / a.H;
    for (int t = 0; t < b.T; ++t)
        for (int part = 0; part < 3; ++part)
            for (int d = 0; d < D; ++d) b.qkv[static_cast<std::size_t>(t) * 3 * b.C + part * b.C + 1 * D + d] += 2.0f;
    a.run();
    b.run();
    for (int t = 0; t < a.T; ++t) {
        for (int d = 0; d < D; ++d) T9_CHECK(a.out[static_cast<std::size_t>(t) * a.C + d] == b.out[static_cast<std::size_t>(t) * a.C + d]);
    }
    bool head1_changed = false;
    for (int t = 0; t < a.T; ++t)
        for (int d = D; d < a.C; ++d)
            if (a.out[static_cast<std::size_t>(t) * a.C + d] != b.out[static_cast<std::size_t>(t) * a.C + d]) head1_changed = true;
    T9_CHECK(head1_changed);
}

T9_TEST(attention_backward_matches_numeric_gradient) {
    for (int heads : {1, 2, 4}) {
        AttnCase a(11, 6, 8, heads);
        Rng rng(99);
        auto w = random_vec(rng, static_cast<std::size_t>(a.T) * a.C);
        auto loss = [&]() {
            a.run();
            double s = 0;
            for (std::size_t i = 0; i < a.out.size(); ++i) s += static_cast<double>(a.out[i]) * w[i];
            return static_cast<float>(s);
        };
        loss();
        std::vector<float> dqkv(a.qkv.size(), 0.0f);
        attention_backward(a.qkv.data(), a.att.data(), w.data(), dqkv.data(), a.T, a.C, a.H);
        check_gradient(loss, a.qkv.data(), dqkv.data(), a.qkv.size(), "attention dqkv");
    }
}

T9_TEST(attention_model_logits_are_causal) {
    // Full model: changing a later token must not change logits at earlier positions.
    Config cfg;
    cfg.n_layer = 2; cfg.n_head = 2; cfg.n_embd = 16; cfg.block_size = 12; cfg.vocab_size = 10;
    Model m(cfg);
    Rng rng(5);
    m.init_weights(rng);
    // Make weights large enough that any leak would be visible.
    for (auto& p : m.params())
        if (p.decay) for (std::size_t i = 0; i < p.size(); ++i) p.w.data()[i] *= 10.0f;

    std::vector<int> a = {1, 4, 2, 7, 3, 9, 5, 2};
    std::vector<int> b = a;
    b[5] = 1; b[6] = 8; b[7] = 6;  // differ only from position 5 onwards
    const int T = static_cast<int>(a.size()), V = cfg.vocab_size;
    m.forward(a.data(), nullptr, T);
    std::vector<float> la(m.logits(), m.logits() + T * V);
    m.forward(b.data(), nullptr, T);
    std::vector<float> lb(m.logits(), m.logits() + T * V);
    for (int i = 0; i < 5 * V; ++i) T9_CHECK_NEAR(la[i], lb[i], 1e-5);
    bool later_differs = false;
    for (int i = 5 * V; i < T * V; ++i) if (std::fabs(la[i] - lb[i]) > 1e-4f) later_differs = true;
    T9_CHECK(later_differs);
}
