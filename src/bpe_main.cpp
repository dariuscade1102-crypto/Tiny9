// TINY9 v0.4 - BPE vocabulary trainer
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include "tiny9/bpe_tokenizer.h"

int main(int argc, char** argv) {
    try {
        if (argc < 3 || argc > 4) {
            std::cerr << "usage: tiny9_bpe INPUT.txt OUTPUT.t9bpe [vocab_size]\n";
            return 2;
        }
        std::ifstream in(argv[1], std::ios::binary);
        if (!in) throw std::runtime_error("cannot open input: " + std::string(argv[1]));
        const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const int vocab_size = argc == 4 ? std::stoi(argv[3]) : 8000;
        tiny9::BpeTokenizer tok;
        tok.train(text, vocab_size, 2);
        tok.save(argv[2]);
        std::cout << "requested vocabulary: " << vocab_size << "\n"
                  << "input bytes: " << text.size() << "\n"
                  << "vocabulary: " << tok.vocab_size() << "\n"
                  << "merges: " << tok.merge_count() << "\n"
                  << "saved: " << argv[2] << "\n";
        if (tok.vocab_size() < vocab_size)
            std::cout << "note: corpus exhausted pair frequencies before the requested target; actual vocabulary is reported above\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
