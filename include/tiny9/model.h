// TINY9 - model.h
// GPT-style decoder-only Transformer with a hand-written backward pass.
//
//   tokens -> wte[tok] + wpe[pos]
//          -> N x { x += Attn(LN1(x)) ; x += MLP(LN2(x)) }      (pre-LN blocks)
//          -> LN_f -> logits = x . wte^T                        (tied embeddings)
#pragma once

#include <deque>
#include <functional>
#include <string>
#include <vector>

#include "tiny9/tensor.h"
#include "tiny9/tokenizer.h"

namespace tiny9 {

struct Config {
    int n_layer = 4;
    int n_head = 4;
    int n_embd = 128;
    int block_size = 256;  // context length
    int vocab_size = 0;    // filled in from the tokenizer

    int ffn_dim() const { return 4 * n_embd; }
    void validate() const;  // throws std::runtime_error on nonsense values
};

class Model {
public:
    explicit Model(const Config& cfg);

    // GPT-2 style init: N(0, 0.02); residual output projections scaled by 1/sqrt(2*n_layer).
    void init_weights(Rng& rng);
    void zero_grad();

    // Forward pass over T <= block_size tokens. Logits ([T, V]) are available
    // through logits(). If `targets` is non-null the mean cross-entropy is returned.
    float forward(const int* tokens, const int* targets, int T);

    // Forward + backward. Gradients are ACCUMULATED into Param::g, multiplied by
    // `grad_scale` (use 1/batch_size for gradient accumulation). Returns the loss.
    float forward_backward(const int* tokens, const int* targets, int T, float grad_scale = 1.0f);

    const float* logits() const { return logits_.data(); }

    const Config& config() const { return cfg_; }
    std::deque<Param>& params() { return params_; }
    const std::deque<Param>& params() const { return params_; }
    std::size_t num_params() const;
    std::size_t approx_memory_bytes() const;  // parameters + Adam state + activations

private:
    struct LayerParams {
        Param *ln1_g, *ln1_b, *w_qkv, *b_qkv, *w_proj, *b_proj;
        Param *ln2_g, *ln2_b, *w_fc, *b_fc, *w_out, *b_out;
    };
    // Activations of one block that the backward pass needs.
    struct LayerCache {
        std::vector<float> ln1_out, ln1_xhat, ln1_rstd, qkv, att, att_out;
        std::vector<float> x_mid, ln2_out, ln2_xhat, ln2_rstd, h, a;
    };

    Param* add_param(const std::string& name, int rows, int cols, bool decay);
    void block_forward(int layer, int T);
    void block_backward(int layer, int T);

    Config cfg_;
    std::deque<Param> params_;  // deque: element addresses stay valid
    Param *wte_ = nullptr, *wpe_ = nullptr, *lnf_g_ = nullptr, *lnf_b_ = nullptr;
    std::vector<LayerParams> layers_;

    // Workspace, allocated once for block_size.
    std::vector<std::vector<float>> x_;  // residual stream, n_layer + 1 buffers
    std::vector<LayerCache> cache_;
    std::vector<float> xf_, xf_hat_, xf_rstd_, logits_, tmp_;
    std::vector<float> dlogits_, dxf_, dx_, dx_mid_, d_a_, d_h_, d_c_, d_qkv_;
};

// Autoregressive sampling. temperature <= 0 selects the argmax (greedy);
// top_k <= 0 disables top-k filtering. `on_piece` (optional) is called with each
// newly generated piece of text so callers can stream output. Returns the continuation.
std::string generate(Model& model, const Tokenizer& tok, const std::string& prompt, int n_new,
                     float temperature, int top_k, Rng& rng,
                     const std::function<void(const std::string&)>& on_piece = nullptr);

// Extended sampler. top_p in (0,1] enables nucleus filtering; repetition_penalty
// >= 1 penalizes tokens already present in the active context.
std::string generate_advanced(Model& model, const Tokenizer& tok, const std::string& prompt, int n_new,
                              float temperature, int top_k, float top_p, float repetition_penalty, Rng& rng,
                              const std::function<void(const std::string&)>& on_piece = nullptr);

}  // namespace tiny9
