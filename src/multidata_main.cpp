// TINY9 v0.4 - balanced multilingual dataset packer
#include <algorithm>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
struct Document { std::string label, path, license, text; };
std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open source: " + path);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}
}

int main(int argc, char** argv) {
    try {
        if (argc < 3 || argc > 4) {
            std::cerr << "usage: tiny9_multidata MANIFEST.tsv OUTPUT.txt [max_bytes_per_language]\n";
            return 2;
        }
        std::ifstream manifest(argv[1]);
        if (!manifest) throw std::runtime_error("cannot open manifest: " + std::string(argv[1]));
        std::map<std::string, std::vector<Document>> groups;
        std::set<std::size_t> seen_content;
        std::string line;
        int line_no = 0, duplicates = 0;
        while (std::getline(manifest, line)) {
            ++line_no;
            if (line.empty() || line[0] == '#') continue;
            std::stringstream ss(line);
            Document d;
            if (!std::getline(ss, d.label, '\t') || !std::getline(ss, d.path, '\t') || !std::getline(ss, d.license))
                throw std::runtime_error("manifest line " + std::to_string(line_no) + " must be label<TAB>path<TAB>license");
            d.text = read_file(d.path);
            const std::size_t digest = std::hash<std::string>{}(d.text);
            if (!seen_content.insert(digest).second) { ++duplicates; continue; }
            groups[d.label].push_back(std::move(d));
        }
        if (groups.empty()) throw std::runtime_error("manifest contains no documents");
        std::size_t quota = std::numeric_limits<std::size_t>::max();
        for (const auto& group : groups) {
            std::size_t total = 0;
            for (const auto& d : group.second) total += d.text.size();
            quota = std::min(quota, total);
        }
        if (argc == 4) quota = std::min(quota, static_cast<std::size_t>(std::stoull(argv[3])));
        std::ofstream out(argv[2], std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("cannot open output: " + std::string(argv[2]));
        std::size_t total_out = 0;
        for (const auto& group : groups) {
            out << "<|language=" << group.first << "|>\n";
            std::size_t used = 0;
            for (const auto& d : group.second) {
                if (used >= quota) break;
                const std::size_t remaining = quota - used;
                if (d.text.size() <= remaining) {
                    out.write(d.text.data(), static_cast<std::streamsize>(d.text.size()));
                    used += d.text.size();
                } else if (used == 0) {
                    // Do not discard a labeled source solely because one document is large.
                    out.write(d.text.data(), static_cast<std::streamsize>(d.text.size()));
                    used += d.text.size();
                }
                out << "\n\n";
            }
            total_out += used;
        }
        std::cout << "languages: " << groups.size() << "\n"
                  << "duplicate documents removed: " << duplicates << "\n"
                  << "balanced quota per language: " << quota << " bytes\n"
                  << "output payload bytes (excluding labels/separators): " << total_out << "\n"
                  << "saved: " << argv[2] << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
