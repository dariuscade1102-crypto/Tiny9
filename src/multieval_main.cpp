// TINY9 v0.4 - per-language evaluation utility
#include <cmath>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>
#include "tiny9/checkpoint.h"

namespace {
std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open source: " + path);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}
}

int main(int argc, char** argv) {
    try {
        if (argc != 3) {
            std::cerr << "usage: tiny9_multieval CHECKPOINT MANIFEST.tsv\n";
            return 2;
        }
        tiny9::LoadedCheckpoint ck = tiny9::load_checkpoint(argv[1]);
        std::ifstream manifest(argv[2]);
        if (!manifest) throw std::runtime_error("cannot open manifest: " + std::string(argv[2]));
        std::string line;
        while (std::getline(manifest, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::stringstream ss(line);
            std::string label, path, license;
            if (!std::getline(ss, label, '\t') || !std::getline(ss, path, '\t') || !std::getline(ss, license))
                throw std::runtime_error("invalid manifest row: " + line);
            int unknown = 0;
            const auto ids = ck.tokenizer.encode(read_file(path), &unknown);
            const int T = std::min<int>(ck.model->config().block_size, static_cast<int>(ids.size()) - 1);
            if (T < 1) throw std::runtime_error("source too short for evaluation: " + path);
            double loss = 0.0;
            int windows = 0;
            for (std::size_t start = 0; start + static_cast<std::size_t>(T) < ids.size(); start += static_cast<std::size_t>(T)) {
                loss += ck.model->forward(ids.data() + start, ids.data() + start + 1, T);
                ++windows;
                if (windows >= 64) break;
            }
            loss /= windows;
            std::cout << label << "\tbytes=" << read_file(path).size() << "\ttokens=" << ids.size()
                      << "\tunknown=" << unknown << "\tloss=" << loss << "\tppl=" << std::exp(loss) << "\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
