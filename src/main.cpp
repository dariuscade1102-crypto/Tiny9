// TINY9 - main.cpp : command-line front end (train / generate / info)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <sstream>
#include <string>
#include <set>
#include <vector>

#include "tiny9/checkpoint.h"
#include "tiny9/model.h"
#include "tiny9/optimizer.h"
#include "tiny9/tokenizer.h"

using namespace tiny9;

namespace {

// ---- tiny argument parser: --key value  /  --flag ---------------------------
struct Args {
    std::string command;
    std::map<std::string, std::string> opt;

    bool has(const std::string& k) const { return opt.count(k) != 0; }
    std::string str(const std::string& k, const std::string& def) const {
        auto it = opt.find(k);
        return it == opt.end() ? def : it->second;
    }
    long long integer(const std::string& k, long long def) const {
        auto it = opt.find(k);
        if (it == opt.end()) return def;
        try { return std::stoll(it->second); } catch (...) { throw std::runtime_error("--" + k + " expects an integer"); }
    }
    float real(const std::string& k, float def) const {
        auto it = opt.find(k);
        if (it == opt.end()) return def;
        try { return std::stof(it->second); } catch (...) { throw std::runtime_error("--" + k + " expects a number"); }
    }
};

Args parse_args(int argc, char** argv) {
    Args a;
    if (argc >= 2) a.command = argv[1];
    for (int i = 2; i < argc; ++i) {
        std::string k = argv[i];
        if (k.rfind("--", 0) != 0) throw std::runtime_error("unexpected argument: " + k);
        k = k.substr(2);
        if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0)
            a.opt[k] = argv[++i];
        else
            a.opt[k] = "1";
    }
    return a;
}

void print_usage() {
    std::puts(
        "TINY9 v0.3 - tiny GPT-style language model in C++17\n"
        "\n"
        "Usage:\n"
        "  tiny9 train    --data FILE[,FILE...] [--data-list FILE] [--out tiny9.ckpt] [--steps 800] [--batch 8] [--lr 0.003]\n"
        "                 [--layers 4] [--heads 4] [--embd 128] [--block 256] [--seed 1]\n"
        "                 [--warmup 100] [--clip 1.0] [--wd 0.01] [--log-every 25]\n"
        "                 [--eval-every 100] [--patience 5] [--save-every 500] [--resume CKPT]\n"
        "  tiny9 generate --ckpt FILE [--prompt TEXT] [--tokens 300] [--temp 0.8] [--topk 20] [--topp 0.95]\n"
        "                 [--repeat 1.1] [--seed 1]  (--temp 0 = greedy)\n"
        "  tiny9 info     --ckpt FILE\n");
}

std::string read_text_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open data file: " + path);
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    text.erase(std::remove(text.begin(), text.end(), '\r'), text.end());  // normalise CRLF
    return text;
}

std::vector<std::string> split_paths(const std::string& value) {
    std::vector<std::string> paths;
    std::size_t start = 0;
    while (start <= value.size()) {
        const std::size_t comma = value.find(',', start);
        const std::string path = value.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        if (!path.empty()) paths.push_back(path);
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return paths;
}

std::string read_training_corpus(const Args& a) {
    std::vector<std::string> paths;
    if (a.has("data")) paths = split_paths(a.str("data", ""));
    if (a.has("data-list")) {
        std::ifstream list(a.str("data-list", ""));
        if (!list) throw std::runtime_error("cannot open data list: " + a.str("data-list", ""));
        std::string line;
        while (std::getline(list, line)) if (!line.empty() && line[0] != '#') paths.push_back(line);
    }
    if (paths.empty()) throw std::runtime_error("train: --data FILE or --data-list FILE is required");
    std::set<std::string> seen;
    std::string merged;
    int duplicates = 0;
    for (const auto& path : paths) {
        const std::string text = read_text_file(path);
        const std::string key = std::to_string(std::hash<std::string>{}(text)) + ":" + std::to_string(text.size());
        if (!seen.insert(key).second) { ++duplicates; continue; }
        if (!merged.empty()) merged += "\n\n";
        merged += text;
    }
    std::printf("sources: %zu, duplicate documents removed: %d\n", paths.size(), duplicates);
    return merged;
}

double now_seconds() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

// Mean loss over `n_batches` random windows taken from data[lo, hi).
float evaluate(Model& model, const std::vector<int>& data, std::size_t lo, std::size_t hi, int n_batches, Rng& rng) {
    const int T = model.config().block_size;
    const int span = static_cast<int>(hi - lo) - T - 1;
    if (span < 0) return 0.0f;
    double sum = 0.0;
    for (int b = 0; b < n_batches; ++b) {
        const std::size_t s = lo + static_cast<std::size_t>(rng.randint(span + 1));
        sum += model.forward(&data[s], &data[s + 1], T);
    }
    return static_cast<float>(sum / n_batches);
}

// ---- train -------------------------------------------------------------------
int cmd_train(const Args& a) {
    const std::string out_path = a.str("out", "tiny9.ckpt");
    const long long total_steps = a.integer("steps", 800);
    const int batch = static_cast<int>(a.integer("batch", 8));
    const float lr = a.real("lr", 3e-3f);
    const long long warmup = a.integer("warmup", 100);
    const float clip = a.real("clip", 1.0f);
    const long long log_every = a.integer("log-every", 25);
    const long long eval_every = a.integer("eval-every", 100);
    const long long patience = a.integer("patience", 5);
    const long long save_every = a.integer("save-every", 500);
    const unsigned long long seed = static_cast<unsigned long long>(a.integer("seed", 1));
    if (batch < 1 || total_steps < 1) throw std::runtime_error("--batch and --steps must be >= 1");

    const std::string text = read_training_corpus(a);
    std::printf("data: %zu UTF-8 bytes\n", text.size());

    Rng rng(seed);
    std::unique_ptr<Model> model;
    Tokenizer tok;
    std::int64_t step = 0;

    if (a.has("resume")) {
        LoadedCheckpoint ck = load_checkpoint(a.str("resume", ""));
        model = std::move(ck.model);
        tok = ck.tokenizer;
        step = ck.step;
        std::printf("resumed from %s at step %lld%s\n", a.str("resume", "").c_str(), static_cast<long long>(step),
                    ck.has_optimizer_state ? "" : " (no optimizer state in file; Adam restarts)");
    } else {
        tok.build(text);
        Config cfg;
        cfg.n_layer = static_cast<int>(a.integer("layers", 4));
        cfg.n_head = static_cast<int>(a.integer("heads", 4));
        cfg.n_embd = static_cast<int>(a.integer("embd", 128));
        cfg.block_size = static_cast<int>(a.integer("block", 256));
        cfg.vocab_size = tok.vocab_size();
        model = std::make_unique<Model>(cfg);
        model->init_weights(rng);  // random initialisation: nothing is pretrained
    }
    const Config& cfg = model->config();

    int unknown = 0;
    const std::vector<int> data = tok.encode(text, &unknown);
    if (unknown > 0) std::printf("warning: %d bytes of the data are not in the checkpoint's vocabulary (<unk>)\n", unknown);
    const std::size_t T = static_cast<std::size_t>(cfg.block_size);
    if (data.size() < T + 2)
        throw std::runtime_error("data is shorter than the context window; use a larger file or a smaller --block");

    // 90 / 10 train / validation split by position (validation only if it can hold a full window).
    std::size_t n_train = data.size();
    std::size_t n_val_start = data.size();
    if (data.size() / 10 >= T + 2) {
        n_train = data.size() - data.size() / 10;
        n_val_start = n_train;
    }
    const bool have_val = n_val_start < data.size();

    std::printf("model: %d layers, %d heads, %d dims, context %d, vocab %d -> %zu parameters (~%.1f MB incl. Adam + activations)\n",
                cfg.n_layer, cfg.n_head, cfg.n_embd, cfg.block_size, cfg.vocab_size, model->num_params(),
                static_cast<double>(model->approx_memory_bytes()) / (1024.0 * 1024.0));
    if (model->num_params() > 500000)
        std::printf("note: requested architecture exceeds the initial 300K-500K target; measured count is authoritative\n");
    std::printf("train tokens: %zu, validation tokens: %zu, batch %d, steps %lld, peak lr %g\n", n_train,
                data.size() - n_val_start, batch, total_steps, static_cast<double>(lr));
    std::printf("untrained loss should be about ln(vocab) = %.3f\n", std::log(static_cast<double>(cfg.vocab_size)));

    AdamConfig adam;
    adam.weight_decay = a.real("wd", 0.01f);
    // Validation uses the same fixed windows every time, so numbers are comparable across evaluations and sessions.
    auto validate = [&](Model& m) {
        Rng eval_rng(seed + 1000);
        return evaluate(m, data, n_val_start, data.size(), 20, eval_rng);
    };
    float best_val = 1e30f;
    long long evaluations_without_improvement = 0;
    if (have_val && a.has("resume")) {  // do not let a resumed session clobber a better existing .best file
        std::ifstream probe(out_path + ".best", std::ios::binary);
        if (probe) {
            try {
                LoadedCheckpoint best = load_checkpoint(out_path + ".best");
                const Config& bc = best.model->config();
                if (bc.n_layer == cfg.n_layer && bc.n_head == cfg.n_head && bc.n_embd == cfg.n_embd &&
                    bc.block_size == cfg.block_size && bc.vocab_size == cfg.vocab_size) {
                    best_val = validate(*best.model);
                    std::printf("existing %s.best has validation loss %.4f\n", out_path.c_str(), static_cast<double>(best_val));
                }
            } catch (const std::exception&) {
            }
        }
    }
    const int span = static_cast<int>(n_train - T - 1);

    double t0 = now_seconds(), t_last = t0;
    double loss_window = 0.0;
    int window_n = 0;
    std::int64_t tokens_window = 0;

    for (std::int64_t s = step + 1; s <= total_steps; ++s) {
        const float cur_lr = lr_schedule(s, total_steps, warmup, lr, lr * 0.1f);
        model->zero_grad();
        double batch_loss = 0.0;
        for (int b = 0; b < batch; ++b) {
            const std::size_t start = static_cast<std::size_t>(rng.randint(span + 1));
            batch_loss += model->forward_backward(&data[start], &data[start + 1], cfg.block_size, 1.0f / static_cast<float>(batch));
        }
        const float gnorm = clip_grad_norm(model->params(), clip);
        adam_step(model->params(), adam, s, cur_lr);

        loss_window += batch_loss / batch;
        ++window_n;
        tokens_window += static_cast<std::int64_t>(batch) * cfg.block_size;

        if (s % log_every == 0 || s == total_steps || s == step + 1) {
            const double now = now_seconds();
            const double avg = loss_window / window_n;
            std::printf("step %5lld/%lld | loss %.4f | ppl %7.2f | lr %.5f | gnorm %.3f | %6.0f tok/s | %.0fs\n",
                        static_cast<long long>(s), total_steps, avg, std::exp(avg), static_cast<double>(cur_lr),
                        static_cast<double>(gnorm), static_cast<double>(tokens_window) / std::max(1e-9, now - t_last), now - t0);
            std::fflush(stdout);
            loss_window = 0.0;
            window_n = 0;
            tokens_window = 0;
            t_last = now;
        }
        if (have_val && eval_every > 0 && (s % eval_every == 0 || s == total_steps)) {
            const float vl = validate(*model);
            std::printf("  >> validation loss %.4f (ppl %.2f)", static_cast<double>(vl), std::exp(static_cast<double>(vl)));
            if (vl < best_val) {  // keep the best-generalising weights separately: tiny corpora overfit quickly
                best_val = vl;
                evaluations_without_improvement = 0;
                save_checkpoint(out_path + ".best", *model, tok, s, true);
                std::printf("  [new best -> %s.best]", out_path.c_str());
            } else if (patience > 0 && ++evaluations_without_improvement >= patience) {
                std::printf("  [early stop: validation has not improved for %lld evaluations]", patience);
                std::printf("\n");
                break;
            }
            std::printf("\n");
            t_last = now_seconds();
        }
        if ((save_every > 0 && s % save_every == 0) || s == total_steps) {
            save_checkpoint(out_path, *model, tok, s, true);
            if (s != total_steps) std::printf("  checkpoint saved: %s (step %lld)\n", out_path.c_str(), static_cast<long long>(s));
        }
    }
    std::printf("final checkpoint saved: %s\n\n--- sample (temp 0.8, top-k 20) ---\n", out_path.c_str());
    Rng srng(seed + 7);
    const std::string sample = generate(*model, tok, "", 300, 0.8f, 20, srng);
    std::printf("%s\n------------------------------------\n", sample.c_str());
    return 0;
}

// ---- generate ------------------------------------------------------------------
int cmd_generate(const Args& a) {
    if (!a.has("ckpt")) throw std::runtime_error("generate: --ckpt FILE is required");
    LoadedCheckpoint ck = load_checkpoint(a.str("ckpt", ""));
    const std::string prompt = a.str("prompt", "");
    int unknown = 0;
    ck.tokenizer.encode(prompt, &unknown);
    if (unknown > 0) std::fprintf(stderr, "warning: %d prompt bytes are not in the vocabulary and become <unk>\n", unknown);

    Rng rng(static_cast<unsigned long long>(a.integer("seed", 1)));
    std::printf("%s", prompt.c_str());
    generate_advanced(*ck.model, ck.tokenizer, prompt, static_cast<int>(a.integer("tokens", 300)), a.real("temp", 0.8f),
             static_cast<int>(a.integer("topk", 20)), a.real("topp", 0.95f), a.real("repeat", 1.1f), rng, [](const std::string& piece) {
                 std::fputs(piece.c_str(), stdout);
                 std::fflush(stdout);
             });
    std::printf("\n");
    return 0;
}

// ---- info ----------------------------------------------------------------------
int cmd_info(const Args& a) {
    if (!a.has("ckpt")) throw std::runtime_error("info: --ckpt FILE is required");
    LoadedCheckpoint ck = load_checkpoint(a.str("ckpt", ""));
    const Config& c = ck.model->config();
    std::printf("checkpoint : %s\n", a.str("ckpt", "").c_str());
    std::printf("step       : %lld\n", static_cast<long long>(ck.step));
    std::printf("layers     : %d\nheads      : %d\nembedding  : %d\ncontext    : %d\nvocab      : %d\n", c.n_layer,
                c.n_head, c.n_embd, c.block_size, c.vocab_size);
    std::printf("parameters : %zu\n", ck.model->num_params());
    std::printf("optimizer  : %s\n", ck.has_optimizer_state ? "state saved (can resume)" : "not saved");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Args args = parse_args(argc, argv);
        if (args.command == "train") return cmd_train(args);
        if (args.command == "generate") return cmd_generate(args);
        if (args.command == "info") return cmd_info(args);
        print_usage();
        return args.command.empty() || args.command == "help" || args.command == "--help" ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
