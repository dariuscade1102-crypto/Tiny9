// TINY9 - tests/test_training.cpp : backprop, Adam, training, generation, tokenizer, checkpoints
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "test_util.h"
#include "tiny9/checkpoint.h"
#include "tiny9/model.h"
#include "tiny9/optimizer.h"
#include "tiny9/tokenizer.h"

using namespace tiny9;
using namespace t9test;

namespace {

Config small_config(int vocab) {
    Config c;
    c.n_layer = 2; c.n_head = 2; c.n_embd = 8; c.block_size = 8; c.vocab_size = vocab;
    return c;
}

// Train a model on `text` for `steps` Adam steps (batch 1, random windows). Returns final training loss.
float train_on(Model& model, const Tokenizer& tok, const std::string& text, int steps, float lr, Rng& rng) {
    const std::vector<int> data = tok.encode(text);
    const int T = model.config().block_size;
    const int span = static_cast<int>(data.size()) - T - 1;
    AdamConfig adam;
    float last = 0.0f;
    for (int s = 1; s <= steps; ++s) {
        model.zero_grad();
        const int start = rng.randint(span + 1);
        last = model.forward_backward(&data[static_cast<std::size_t>(start)], &data[static_cast<std::size_t>(start) + 1], T);
        clip_grad_norm(model.params(), 1.0f);
        adam_step(model.params(), adam, s, lr);
    }
    return last;
}

std::string temp_path(const std::string& name) {
    return (std::filesystem::temp_directory_path() / name).string();
}

}  // namespace

// ---------------------------------------------------------------- tokenizer ---

T9_TEST(training_tokenizer_roundtrip_and_unknown_bytes) {
    Tokenizer tok;
    tok.build("hello world\nHello!");
    T9_CHECK(tok.vocab_size() == 1 + 11);  // <unk> + 11 distinct bytes
    const std::string s = "hello world";
    T9_CHECK(tok.decode(tok.encode(s)) == s);

    int unknown = 0;
    const auto ids = tok.encode("hexz", &unknown);  // 'x' and 'z' were never seen
    T9_CHECK(unknown == 2);
    T9_CHECK(ids[2] == Tokenizer::kUnk && ids[3] == Tokenizer::kUnk);
    T9_CHECK(tok.decode(ids) == "he");  // <unk> decodes to nothing

    Tokenizer copy;
    copy.set_vocab(tok.vocab());
    T9_CHECK(copy.encode(s) == tok.encode(s));
}

// ----------------------------------------------------------------- backprop ---

T9_TEST(training_initial_loss_is_close_to_log_vocab) {
    Config cfg; cfg.vocab_size = 51;  // default TINY9 shape: 2 layers, 2 heads, 64 dims, 128 context
    Model m(cfg);
    Rng rng(1);
    m.init_weights(rng);
    std::vector<int> toks(128), targets(128);
    for (int i = 0; i < 128; ++i) { toks[i] = 1 + rng.randint(50); targets[i] = 1 + rng.randint(50); }
    const float loss = m.forward(toks.data(), targets.data(), 128);
    T9_CHECK_NEAR(loss, std::log(51.0), 0.1);  // random weights -> near-uniform predictions
}

T9_TEST(training_default_config_matches_spec) {
    Config cfg; cfg.vocab_size = 60;
    Model m(cfg);
    T9_CHECK(cfg.n_layer == 4 && cfg.n_head == 4 && cfg.n_embd == 128 && cfg.block_size == 256);
    T9_CHECK(m.num_params() > 500000 && m.num_params() < 2000000);
    T9_CHECK(m.approx_memory_bytes() < 256u * 1024u * 1024u);  // well below an 8 GB budget
}

T9_TEST(training_full_model_gradient_matches_numeric_gradient) {
    const Config cfg = small_config(7);
    Model m(cfg);
    Rng rng(21);
    m.init_weights(rng);
    // Randomise every tensor (incl. biases and LayerNorm) with a healthy scale so every path matters.
    for (auto& p : m.params())
        for (std::size_t i = 0; i < p.size(); ++i) {
            const bool is_gamma = p.name.size() > 2 && p.name.compare(p.name.size() - 2, 2, ".g") == 0;
            p.w.data()[i] = is_gamma ? 1.0f + 0.1f * rng.normal() : 0.3f * rng.normal();
        }

    const int T = 6;
    const std::vector<int> tokens = {1, 2, 3, 4, 5, 6}, targets = {2, 3, 4, 5, 6, 0};
    m.zero_grad();
    const float loss = m.forward_backward(tokens.data(), targets.data(), T);
    T9_CHECK(std::isfinite(loss));

    auto loss_fn = [&]() { return m.forward(tokens.data(), targets.data(), T); };
    for (auto& p : m.params())
        check_gradient(loss_fn, p.w.data(), p.g.data(), p.size(), p.name.c_str(), 1e-2f, 2e-3f, 3e-2f);
}

T9_TEST(training_gradients_scale_linearly_and_accumulate) {
    const Config cfg = small_config(6);
    Model m(cfg);
    Rng rng(3);
    m.init_weights(rng);
    const std::vector<int> tokens = {1, 2, 3, 4, 5, 1, 2, 3}, targets = {2, 3, 4, 5, 1, 2, 3, 4};

    m.zero_grad();
    m.forward_backward(tokens.data(), targets.data(), 8, 1.0f);
    std::vector<std::vector<float>> once;
    for (auto& p : m.params()) once.emplace_back(p.g.data(), p.g.data() + p.size());

    m.zero_grad();
    m.forward_backward(tokens.data(), targets.data(), 8, 0.5f);
    m.forward_backward(tokens.data(), targets.data(), 8, 0.5f);  // two half-scale passes accumulate
    std::size_t k = 0;
    for (auto& p : m.params()) {
        for (std::size_t i = 0; i < p.size(); ++i) T9_CHECK_NEAR(p.g.data()[i], once[k][i], 1e-6);
        ++k;
    }
}

// ---------------------------------------------------------------- optimizer ---

T9_TEST(training_adam_minimises_a_quadratic) {
    std::deque<Param> ps;
    ps.emplace_back("w", 1, 2, false);
    ps[0].w.data()[0] = 5.0f;
    ps[0].w.data()[1] = -4.0f;
    AdamConfig cfg;
    const float target[2] = {3.0f, 1.0f};
    for (int t = 1; t <= 600; ++t) {
        for (int i = 0; i < 2; ++i) ps[0].g.data()[i] = 2.0f * (ps[0].w.data()[i] - target[i]);  // d/dw (w-target)^2
        adam_step(ps, cfg, t, 0.05f);
    }
    T9_CHECK_NEAR(ps[0].w.data()[0], 3.0, 0.02);
    T9_CHECK_NEAR(ps[0].w.data()[1], 1.0, 0.02);
}

T9_TEST(training_adam_first_step_has_magnitude_lr) {
    std::deque<Param> ps;
    ps.emplace_back("w", 1, 1, false);
    ps[0].g.data()[0] = 123.0f;  // with bias correction the first step is ~lr * sign(g)
    adam_step(ps, AdamConfig{}, 1, 0.01f);
    T9_CHECK_NEAR(ps[0].w.data()[0], -0.01, 1e-4);
}

T9_TEST(training_weight_decay_only_hits_decay_tensors) {
    std::deque<Param> ps;
    ps.emplace_back("decayed", 1, 1, true);
    ps.emplace_back("plain", 1, 1, false);
    ps[0].w.data()[0] = 1.0f;
    ps[1].w.data()[0] = 1.0f;  // zero gradients: only decay can move a weight
    AdamConfig cfg; cfg.weight_decay = 0.1f;
    adam_step(ps, cfg, 1, 0.1f);
    T9_CHECK(ps[0].w.data()[0] < 1.0f);
    T9_CHECK(ps[1].w.data()[0] == 1.0f);
}

T9_TEST(training_grad_clipping_and_lr_schedule) {
    std::deque<Param> ps;
    ps.emplace_back("w", 1, 2, false);
    ps[0].g.data()[0] = 3.0f;
    ps[0].g.data()[1] = 4.0f;  // norm 5
    T9_CHECK_NEAR(clip_grad_norm(ps, 1.0f), 5.0, 1e-5);
    T9_CHECK_NEAR(std::hypot(ps[0].g.data()[0], ps[0].g.data()[1]), 1.0, 1e-4);

    T9_CHECK_NEAR(lr_schedule(1, 100, 10, 1.0f, 0.1f), 0.1, 1e-6);    // warmup start
    T9_CHECK_NEAR(lr_schedule(10, 100, 10, 1.0f, 0.1f), 1.0, 1e-6);   // warmup end = peak
    T9_CHECK_NEAR(lr_schedule(100, 100, 10, 1.0f, 0.1f), 0.1, 1e-6);  // floor at the end
    T9_CHECK(lr_schedule(55, 100, 10, 1.0f, 0.1f) < 1.0f && lr_schedule(55, 100, 10, 1.0f, 0.1f) > 0.1f);
}

// ------------------------------------------------- end-to-end training run ---

T9_TEST(training_learns_a_pattern_from_random_init_and_generates_it) {
    const std::string text = [] { std::string s; for (int i = 0; i < 60; ++i) s += "abcd"; return s; }();
    Tokenizer tok;
    tok.build(text);

    Config cfg;
    cfg.n_layer = 2; cfg.n_head = 2; cfg.n_embd = 32; cfg.block_size = 16; cfg.vocab_size = tok.vocab_size();
    Model model(cfg);
    Rng rng(11);
    model.init_weights(rng);

    const std::vector<int> data = tok.encode(text);
    const float before = model.forward(&data[0], &data[1], 16);
    T9_CHECK_NEAR(before, std::log(static_cast<double>(cfg.vocab_size)), 0.15);  // random weights know nothing

    train_on(model, tok, text, 150, 1e-2f, rng);
    const float after = model.forward(&data[0], &data[1], 16);
    T9_CHECK(after < 0.1f);
    T9_CHECK(after < 0.1f * before);

    // Greedy autoregressive generation must continue the pattern (nothing is hard-coded: it is sampled from the net).
    Rng g1(1), g2(1);
    const std::string cont = generate(model, tok, "abc", 12, 0.0f, 0, g1);
    T9_CHECK(cont == "dabcdabcdabc");

    // Temperature sampling is reproducible for a fixed seed, and stays inside the vocabulary.
    const std::string s1 = generate(model, tok, "ab", 20, 1.0f, 3, g1 = Rng(5));
    const std::string s2 = generate(model, tok, "ab", 20, 1.0f, 3, g2 = Rng(5));
    T9_CHECK(s1 == s2 && s1.size() == 20);
    for (char ch : s1) T9_CHECK(ch >= 'a' && ch <= 'd');

    // Generation longer than the context window still works (sliding window).
    T9_CHECK(generate(model, tok, "a", 40, 0.0f, 0, g1).size() == 40);
}

// -------------------------------------------------------------- checkpoints ---

T9_TEST(training_checkpoint_roundtrip_is_exact) {
    const std::string text = "the quick brown fox jumps over the lazy dog. the quick brown fox jumps again. ";
    Tokenizer tok;
    tok.build(text + text);
    Config cfg = small_config(tok.vocab_size());
    Model model(cfg);
    Rng rng(2);
    model.init_weights(rng);
    train_on(model, tok, text + text, 5, 1e-2f, rng);  // makes Adam m/v non-zero

    const std::string path = temp_path("tiny9_test_roundtrip.ckpt");
    save_checkpoint(path, model, tok, 1234, true);
    LoadedCheckpoint ck = load_checkpoint(path);

    T9_CHECK(ck.step == 1234 && ck.has_optimizer_state);
    T9_CHECK(ck.tokenizer.vocab() == tok.vocab());
    const Config& c2 = ck.model->config();
    T9_CHECK(c2.n_layer == cfg.n_layer && c2.n_head == cfg.n_head && c2.n_embd == cfg.n_embd &&
             c2.block_size == cfg.block_size && c2.vocab_size == cfg.vocab_size);

    auto a = model.params().begin();
    auto b = ck.model->params().begin();
    for (; a != model.params().end(); ++a, ++b) {
        T9_CHECK(a->name == b->name);
        const std::size_t bytes = a->size() * sizeof(float);
        T9_CHECK(std::memcmp(a->w.data(), b->w.data(), bytes) == 0);
        T9_CHECK(std::memcmp(a->m.data(), b->m.data(), bytes) == 0);
        T9_CHECK(std::memcmp(a->v.data(), b->v.data(), bytes) == 0);
    }

    // Identical weights must give identical predictions.
    const std::vector<int> ids = tok.encode("the quic");  // 8 tokens = block_size
    const int T = static_cast<int>(ids.size());
    model.forward(ids.data(), nullptr, T);
    std::vector<float> l1(model.logits(), model.logits() + static_cast<std::size_t>(T) * cfg.vocab_size);
    ck.model->forward(ids.data(), nullptr, T);
    T9_CHECK(std::memcmp(l1.data(), ck.model->logits(), l1.size() * sizeof(float)) == 0);

    // Weights-only checkpoints load too (smaller file, Adam restarts).
    save_checkpoint(path, model, tok, 7, false);
    LoadedCheckpoint lite = load_checkpoint(path);
    T9_CHECK(!lite.has_optimizer_state && lite.step == 7);
    std::filesystem::remove(path);
}

T9_TEST(training_checkpoint_rejects_bad_files) {
    Tokenizer tok;
    tok.build("abcabc");
    Model model(small_config(tok.vocab_size()));
    Rng rng(1);
    model.init_weights(rng);
    const std::string path = temp_path("tiny9_test_bad.ckpt");
    save_checkpoint(path, model, tok, 1, true);

    // Truncated file
    std::string bytes;
    { std::ifstream in(path, std::ios::binary); bytes.assign(std::istreambuf_iterator<char>(in), {}); }
    { std::ofstream out(path, std::ios::binary | std::ios::trunc); out.write(bytes.data(), static_cast<std::streamsize>(bytes.size() / 2)); }
    bool threw = false;
    try { load_checkpoint(path); } catch (const std::runtime_error&) { threw = true; }
    T9_CHECK(threw);

    // Wrong magic
    { std::ofstream out(path, std::ios::binary | std::ios::trunc); out << "this is not a checkpoint at all"; }
    threw = false;
    try { load_checkpoint(path); } catch (const std::runtime_error&) { threw = true; }
    T9_CHECK(threw);

    // Missing file
    std::filesystem::remove(path);
    threw = false;
    try { load_checkpoint(path); } catch (const std::runtime_error&) { threw = true; }
    T9_CHECK(threw);
}

T9_TEST(training_resume_continues_from_saved_optimizer_state) {
    // Two runs that differ only in a save/load in the middle must end at identical weights.
    const std::string text = "abcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcd";
    Tokenizer tok;
    tok.build(text);
    const std::vector<int> data = tok.encode(text);
    Config cfg = small_config(tok.vocab_size());
    const int T = cfg.block_size;

    auto run_steps = [&](Model& m, int from, int to) {
        AdamConfig adam;
        for (int s = from; s <= to; ++s) {  // window start depends only on the step -> deterministic
            m.zero_grad();
            const std::size_t start = static_cast<std::size_t>(s % 20);
            m.forward_backward(&data[start], &data[start + 1], T);
            adam_step(m.params(), adam, s, 5e-3f);
        }
    };

    Model straight(cfg);
    Rng r1(8);
    straight.init_weights(r1);
    const std::string path = temp_path("tiny9_test_resume.ckpt");
    save_checkpoint(path, straight, tok, 0, true);  // snapshot of the initial weights
    run_steps(straight, 1, 20);

    LoadedCheckpoint ck = load_checkpoint(path);
    run_steps(*ck.model, 1, 10);
    save_checkpoint(path, *ck.model, ck.tokenizer, 10, true);
    LoadedCheckpoint ck2 = load_checkpoint(path);
    run_steps(*ck2.model, 11, 20);

    auto a = straight.params().begin();
    auto b = ck2.model->params().begin();
    for (; a != straight.params().end(); ++a, ++b)
        T9_CHECK(std::memcmp(a->w.data(), b->w.data(), a->size() * sizeof(float)) == 0);
    std::filesystem::remove(path);
}
