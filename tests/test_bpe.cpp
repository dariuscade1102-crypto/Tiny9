#include "test_framework.h"
#include "tiny9/bpe_tokenizer.h"
#include "tiny9/model.h"
#include "tiny9/tokenizer.h"

#include <cstdio>
#include <string>

T9_TEST(tokenizer_bpe_learns_merges_and_roundtrips_utf8) {
    tiny9::BpeTokenizer tok;
    const std::string text = "hello hello — 世界\nhello hello — 世界\n";
    tok.train(text, 300, 2);
    T9_CHECK(tok.vocab_size() >= 257);
    T9_CHECK(tok.merge_count() > 0);
    const auto ids = tok.encode(text);
    T9_CHECK(tok.decode(ids) == text);
}

T9_TEST(tokenizer_bpe_save_load_is_exact) {
    tiny9::BpeTokenizer a;
    a.train("abcabc abcabc", 270, 2);
    const std::string path = "tiny9_bpe_test_vocab.bin";
    a.save(path);
    tiny9::BpeTokenizer b;
    b.load(path);
    const std::string text = "abcabc";
    T9_CHECK(a.encode(text) == b.encode(text));
    T9_CHECK(a.decode(a.encode(text)) == text);
    std::remove(path.c_str());
}

T9_TEST(generation_top_p_and_repetition_penalty_are_supported) {
    tiny9::Tokenizer tok;
    tok.build("abcdabcdabcd");
    tiny9::Config cfg;
    cfg.n_layer = 1; cfg.n_head = 1; cfg.n_embd = 8; cfg.block_size = 16; cfg.vocab_size = tok.vocab_size();
    tiny9::Model model(cfg);
    tiny9::Rng rng(9);
    model.init_weights(rng);
    const std::string out = tiny9::generate_advanced(model, tok, "ab", 6, 0.8f, 3, 0.9f, 1.1f, rng);
    T9_CHECK(out.size() <= 6);
}
