// TINY9 - model.cpp
#include "tiny9/model.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>

#include "tiny9/ops.h"

namespace tiny9 {

void Config::validate() const {
    auto fail = [](const std::string& msg) { throw std::runtime_error("invalid config: " + msg); };
    if (n_layer < 1 || n_layer > 32) fail("n_layer must be in [1, 32]");
    if (n_head < 1 || n_head > 32) fail("n_head must be in [1, 32]");
    if (n_embd < 4 || n_embd > 2048 || n_embd % n_head != 0) fail("n_embd must be a multiple of n_head in [4, 2048]");
    if (block_size < 2 || block_size > 4096) fail("block_size must be in [2, 4096]");
    if (vocab_size < 2 || vocab_size > 100000) fail("vocab_size must be in [2, 100000]");
    const std::size_t attention_workspace = static_cast<std::size_t>(n_layer) * static_cast<std::size_t>(block_size) *
        static_cast<std::size_t>(block_size) * static_cast<std::size_t>(n_head);
    if (attention_workspace > 200000000ULL) fail("attention workspace is too large for the reference CPU backend");
}

namespace {
inline std::size_t sz(int a, int b) { return static_cast<std::size_t>(a) * static_cast<std::size_t>(b); }
}  // namespace

Param* Model::add_param(const std::string& name, int rows, int cols, bool decay) {
    params_.emplace_back(name, rows, cols, decay);
    return &params_.back();
}

Model::Model(const Config& cfg) : cfg_(cfg) {
    cfg_.validate();
    const int C = cfg_.n_embd, V = cfg_.vocab_size, B = cfg_.block_size, F = cfg_.ffn_dim();
    const int L = cfg_.n_layer, H = cfg_.n_head;

    wte_ = add_param("wte", V, C, true);
    wpe_ = add_param("wpe", B, C, true);
    for (int l = 0; l < L; ++l) {
        const std::string p = "h" + std::to_string(l) + ".";
        LayerParams lp{};
        lp.ln1_g = add_param(p + "ln1.g", 1, C, false);
        lp.ln1_b = add_param(p + "ln1.b", 1, C, false);
        lp.w_qkv = add_param(p + "attn.qkv.w", C, 3 * C, true);
        lp.b_qkv = add_param(p + "attn.qkv.b", 1, 3 * C, false);
        lp.w_proj = add_param(p + "attn.proj.w", C, C, true);
        lp.b_proj = add_param(p + "attn.proj.b", 1, C, false);
        lp.ln2_g = add_param(p + "ln2.g", 1, C, false);
        lp.ln2_b = add_param(p + "ln2.b", 1, C, false);
        lp.w_fc = add_param(p + "mlp.fc.w", C, F, true);
        lp.b_fc = add_param(p + "mlp.fc.b", 1, F, false);
        lp.w_out = add_param(p + "mlp.out.w", F, C, true);
        lp.b_out = add_param(p + "mlp.out.b", 1, C, false);
        layers_.push_back(lp);
    }
    lnf_g_ = add_param("lnf.g", 1, C, false);
    lnf_b_ = add_param("lnf.b", 1, C, false);

    // Workspace.
    x_.assign(static_cast<std::size_t>(L) + 1, std::vector<float>(sz(B, C), 0.0f));
    cache_.resize(static_cast<std::size_t>(L));
    for (auto& c : cache_) {
        c.ln1_out.assign(sz(B, C), 0.0f);
        c.ln1_xhat.assign(sz(B, C), 0.0f);
        c.ln1_rstd.assign(static_cast<std::size_t>(B), 0.0f);
        c.qkv.assign(sz(B, 3 * C), 0.0f);
        c.att.assign(static_cast<std::size_t>(H) * B * B, 0.0f);
        c.att_out.assign(sz(B, C), 0.0f);
        c.x_mid.assign(sz(B, C), 0.0f);
        c.ln2_out.assign(sz(B, C), 0.0f);
        c.ln2_xhat.assign(sz(B, C), 0.0f);
        c.ln2_rstd.assign(static_cast<std::size_t>(B), 0.0f);
        c.h.assign(sz(B, F), 0.0f);
        c.a.assign(sz(B, F), 0.0f);
    }
    xf_.assign(sz(B, C), 0.0f);
    xf_hat_.assign(sz(B, C), 0.0f);
    xf_rstd_.assign(static_cast<std::size_t>(B), 0.0f);
    logits_.assign(sz(B, V), 0.0f);
    tmp_.assign(sz(B, C), 0.0f);
    dlogits_.assign(sz(B, V), 0.0f);
    dxf_.assign(sz(B, C), 0.0f);
    dx_.assign(sz(B, C), 0.0f);
    dx_mid_.assign(sz(B, C), 0.0f);
    d_a_.assign(sz(B, F), 0.0f);
    d_h_.assign(sz(B, F), 0.0f);
    d_c_.assign(sz(B, C), 0.0f);
    d_qkv_.assign(sz(B, 3 * C), 0.0f);
}

std::size_t Model::num_params() const {
    std::size_t n = 0;
    for (const auto& p : params_) n += p.size();
    return n;
}

std::size_t Model::approx_memory_bytes() const {
    std::size_t bytes = num_params() * 4 * sizeof(float);  // w, g, m, v
    auto add = [&](const std::vector<float>& v) { bytes += v.size() * sizeof(float); };
    for (const auto& v : x_) add(v);
    for (const auto& c : cache_) {
        add(c.ln1_out); add(c.ln1_xhat); add(c.ln1_rstd); add(c.qkv); add(c.att); add(c.att_out);
        add(c.x_mid); add(c.ln2_out); add(c.ln2_xhat); add(c.ln2_rstd); add(c.h); add(c.a);
    }
    for (const auto* v : {&xf_, &xf_hat_, &xf_rstd_, &logits_, &tmp_, &dlogits_, &dxf_, &dx_, &dx_mid_,
                          &d_a_, &d_h_, &d_c_, &d_qkv_})
        add(*v);
    return bytes;
}

void Model::init_weights(Rng& rng) {
    const float std_dev = 0.02f;
    const float resid_std = std_dev / std::sqrt(2.0f * static_cast<float>(cfg_.n_layer));
    auto fill_normal = [&](Param* p, float s) {
        for (std::size_t i = 0; i < p->size(); ++i) p->w.data()[i] = rng.normal() * s;
    };
    auto fill_const = [](Param* p, float v) {
        for (std::size_t i = 0; i < p->size(); ++i) p->w.data()[i] = v;
    };
    fill_normal(wte_, std_dev);
    fill_normal(wpe_, std_dev);
    for (auto& lp : layers_) {
        fill_const(lp.ln1_g, 1.0f);  fill_const(lp.ln1_b, 0.0f);
        fill_normal(lp.w_qkv, std_dev);  fill_const(lp.b_qkv, 0.0f);
        fill_normal(lp.w_proj, resid_std);  fill_const(lp.b_proj, 0.0f);
        fill_const(lp.ln2_g, 1.0f);  fill_const(lp.ln2_b, 0.0f);
        fill_normal(lp.w_fc, std_dev);  fill_const(lp.b_fc, 0.0f);
        fill_normal(lp.w_out, resid_std);  fill_const(lp.b_out, 0.0f);
    }
    fill_const(lnf_g_, 1.0f);
    fill_const(lnf_b_, 0.0f);
    for (auto& p : params_) {
        p.g.zero();
        p.m.zero();
        p.v.zero();
    }
}

void Model::zero_grad() {
    for (auto& p : params_) p.g.zero();
}

// ---------------------------------------------------------------------------
// forward
// ---------------------------------------------------------------------------
void Model::block_forward(int layer, int T) {
    const int C = cfg_.n_embd, F = cfg_.ffn_dim(), H = cfg_.n_head;
    const LayerParams& p = layers_[static_cast<std::size_t>(layer)];
    LayerCache& c = cache_[static_cast<std::size_t>(layer)];
    const float* x_in = x_[static_cast<std::size_t>(layer)].data();
    float* x_out = x_[static_cast<std::size_t>(layer) + 1].data();
    const std::size_t TC = sz(T, C);

    // Attention sub-layer: x_mid = x_in + proj(attn(ln1(x_in)))
    layernorm_forward(x_in, p.ln1_g->w.data(), p.ln1_b->w.data(), c.ln1_out.data(), c.ln1_xhat.data(),
                      c.ln1_rstd.data(), T, C);
    linear_forward(c.ln1_out.data(), p.w_qkv->w.data(), p.b_qkv->w.data(), c.qkv.data(), T, C, 3 * C);
    attention_forward(c.qkv.data(), c.att.data(), c.att_out.data(), T, C, H);
    linear_forward(c.att_out.data(), p.w_proj->w.data(), p.b_proj->w.data(), tmp_.data(), T, C, C);
    for (std::size_t i = 0; i < TC; ++i) c.x_mid[i] = x_in[i] + tmp_[i];

    // MLP sub-layer: x_out = x_mid + W2 gelu(W1 ln2(x_mid))
    layernorm_forward(c.x_mid.data(), p.ln2_g->w.data(), p.ln2_b->w.data(), c.ln2_out.data(),
                      c.ln2_xhat.data(), c.ln2_rstd.data(), T, C);
    linear_forward(c.ln2_out.data(), p.w_fc->w.data(), p.b_fc->w.data(), c.h.data(), T, C, F);
    gelu_forward(c.h.data(), c.a.data(), T * F);
    linear_forward(c.a.data(), p.w_out->w.data(), p.b_out->w.data(), tmp_.data(), T, F, C);
    for (std::size_t i = 0; i < TC; ++i) x_out[i] = c.x_mid[i] + tmp_[i];
}

float Model::forward(const int* tokens, const int* targets, int T) {
    const int C = cfg_.n_embd, V = cfg_.vocab_size;
    if (T < 1 || T > cfg_.block_size) throw std::runtime_error("forward: sequence length out of range");

    float* x0 = x_[0].data();
    for (int t = 0; t < T; ++t) {
        const int tok = tokens[t];
        if (tok < 0 || tok >= V) throw std::runtime_error("forward: token id out of range");
        const float* e = wte_->w.data() + sz(tok, C);
        const float* pos = wpe_->w.data() + sz(t, C);
        float* x = x0 + sz(t, C);
        for (int c = 0; c < C; ++c) x[c] = e[c] + pos[c];
    }
    for (int l = 0; l < cfg_.n_layer; ++l) block_forward(l, T);

    layernorm_forward(x_[static_cast<std::size_t>(cfg_.n_layer)].data(), lnf_g_->w.data(), lnf_b_->w.data(),
                      xf_.data(), xf_hat_.data(), xf_rstd_.data(), T, C);
    matmul_nt(xf_.data(), wte_->w.data(), logits_.data(), T, V, C, false);  // tied embeddings

    if (targets == nullptr) return 0.0f;
    for (int t = 0; t < T; ++t)
        if (targets[t] < 0 || targets[t] >= V) throw std::runtime_error("forward: target id out of range");
    return softmax_cross_entropy(logits_.data(), targets, nullptr, T, V);
}

// ---------------------------------------------------------------------------
// backward
// ---------------------------------------------------------------------------
// On entry dx_ holds dLoss/d(x_[layer+1]); on exit it holds dLoss/d(x_[layer]).
void Model::block_backward(int layer, int T) {
    const int C = cfg_.n_embd, F = cfg_.ffn_dim(), H = cfg_.n_head;
    const LayerParams& p = layers_[static_cast<std::size_t>(layer)];
    const LayerCache& c = cache_[static_cast<std::size_t>(layer)];
    const std::size_t TC = sz(T, C);
    const std::size_t TF = sz(T, F);

    // ---- MLP branch (the residual path passes dx_ straight through) ----
    std::fill(d_a_.begin(), d_a_.begin() + static_cast<std::ptrdiff_t>(TF), 0.0f);
    linear_backward(c.a.data(), p.w_out->w.data(), dx_.data(), d_a_.data(), p.w_out->g.data(),
                    p.b_out->g.data(), T, F, C);
    std::fill(d_h_.begin(), d_h_.begin() + static_cast<std::ptrdiff_t>(TF), 0.0f);
    gelu_backward(c.h.data(), d_a_.data(), d_h_.data(), T * F);
    std::fill(d_c_.begin(), d_c_.begin() + static_cast<std::ptrdiff_t>(TC), 0.0f);
    linear_backward(c.ln2_out.data(), p.w_fc->w.data(), d_h_.data(), d_c_.data(), p.w_fc->g.data(),
                    p.b_fc->g.data(), T, C, F);
    std::copy(dx_.begin(), dx_.begin() + static_cast<std::ptrdiff_t>(TC), dx_mid_.begin());
    layernorm_backward(d_c_.data(), c.ln2_xhat.data(), c.ln2_rstd.data(), p.ln2_g->w.data(), dx_mid_.data(),
                       p.ln2_g->g.data(), p.ln2_b->g.data(), T, C);

    // ---- attention branch ----
    std::fill(d_c_.begin(), d_c_.begin() + static_cast<std::ptrdiff_t>(TC), 0.0f);
    linear_backward(c.att_out.data(), p.w_proj->w.data(), dx_mid_.data(), d_c_.data(), p.w_proj->g.data(),
                    p.b_proj->g.data(), T, C, C);
    std::fill(d_qkv_.begin(), d_qkv_.begin() + static_cast<std::ptrdiff_t>(sz(T, 3 * C)), 0.0f);
    attention_backward(c.qkv.data(), c.att.data(), d_c_.data(), d_qkv_.data(), T, C, H);
    std::fill(d_c_.begin(), d_c_.begin() + static_cast<std::ptrdiff_t>(TC), 0.0f);
    linear_backward(c.ln1_out.data(), p.w_qkv->w.data(), d_qkv_.data(), d_c_.data(), p.w_qkv->g.data(),
                    p.b_qkv->g.data(), T, C, 3 * C);
    std::copy(dx_mid_.begin(), dx_mid_.begin() + static_cast<std::ptrdiff_t>(TC), dx_.begin());
    layernorm_backward(d_c_.data(), c.ln1_xhat.data(), c.ln1_rstd.data(), p.ln1_g->w.data(), dx_.data(),
                       p.ln1_g->g.data(), p.ln1_b->g.data(), T, C);
}

float Model::forward_backward(const int* tokens, const int* targets, int T, float grad_scale) {
    const int C = cfg_.n_embd, V = cfg_.vocab_size;
    if (targets == nullptr) throw std::invalid_argument("forward_backward: targets must not be null");
    if (!std::isfinite(grad_scale)) throw std::invalid_argument("forward_backward: grad_scale must be finite");
    forward(tokens, nullptr, T);
    for (int t = 0; t < T; ++t)
        if (targets[t] < 0 || targets[t] >= V) throw std::runtime_error("forward_backward: target id out of range");
    const float loss = softmax_cross_entropy(logits_.data(), targets, dlogits_.data(), T, V, grad_scale);

    // Output head (tied with wte): logits = xf . wte^T
    std::fill(dxf_.begin(), dxf_.begin() + static_cast<std::ptrdiff_t>(sz(T, C)), 0.0f);
    matmul_nn(dlogits_.data(), wte_->w.data(), dxf_.data(), T, C, V, true);
    matmul_tn(dlogits_.data(), xf_.data(), wte_->g.data(), V, C, T, true);

    // Final LayerNorm.
    std::fill(dx_.begin(), dx_.begin() + static_cast<std::ptrdiff_t>(sz(T, C)), 0.0f);
    layernorm_backward(dxf_.data(), xf_hat_.data(), xf_rstd_.data(), lnf_g_->w.data(), dx_.data(),
                       lnf_g_->g.data(), lnf_b_->g.data(), T, C);

    for (int l = cfg_.n_layer - 1; l >= 0; --l) block_backward(l, T);

    // Embeddings.
    for (int t = 0; t < T; ++t) {
        float* de = wte_->g.data() + sz(tokens[t], C);
        float* dp = wpe_->g.data() + sz(t, C);
        const float* d = dx_.data() + sz(t, C);
        for (int c = 0; c < C; ++c) {
            de[c] += d[c];
            dp[c] += d[c];
        }
    }
    return loss;
}

// ---------------------------------------------------------------------------
// generation
// ---------------------------------------------------------------------------
std::string generate_advanced(Model& model, const Tokenizer& tok, const std::string& prompt, int n_new,
                              float temperature, int top_k, float top_p, float repetition_penalty, Rng& rng,
                              const std::function<void(const std::string&)>& on_piece) {
    const int V = model.config().vocab_size;
    const int block = model.config().block_size;
    if (n_new < 0) throw std::invalid_argument("generate: n_new must be non-negative");
    if (!std::isfinite(temperature) || !std::isfinite(top_p) || !std::isfinite(repetition_penalty))
        throw std::invalid_argument("generate: sampling values must be finite");
    if (top_p <= 0.0f || top_p > 1.0f) throw std::invalid_argument("generate: top_p must be in (0, 1]");
    if (repetition_penalty < 1.0f) throw std::invalid_argument("generate: repetition_penalty must be >= 1");
    std::vector<int> ids = tok.encode(prompt);
    if (ids.empty()) ids.push_back(V > 1 ? 1 : 0);  // need at least one token of context

    std::string out;
    std::vector<float> probs(static_cast<std::size_t>(V));
    std::vector<float> sorted;
    for (int n = 0; n < n_new; ++n) {
        const int T = static_cast<int>(std::min<std::size_t>(ids.size(), static_cast<std::size_t>(block)));
        model.forward(ids.data() + (ids.size() - static_cast<std::size_t>(T)), nullptr, T);
        std::vector<float> logits(model.logits() + sz(T - 1, V), model.logits() + sz(T, V));
        logits[Tokenizer::kUnk] = -std::numeric_limits<float>::infinity();  // never emit <unk>
        if (repetition_penalty > 1.0f) {
            std::vector<bool> seen(static_cast<std::size_t>(V), false);
            const std::size_t first = ids.size() > static_cast<std::size_t>(block) ? ids.size() - static_cast<std::size_t>(block) : 0;
            for (std::size_t i = first; i < ids.size(); ++i)
                if (ids[i] >= 0 && ids[i] < V) seen[static_cast<std::size_t>(ids[i])] = true;
            for (int i = 0; i < V; ++i) if (seen[static_cast<std::size_t>(i)]) {
                float& value = logits[static_cast<std::size_t>(i)];
                value = value >= 0.0f ? value / repetition_penalty : value * repetition_penalty;
            }
        }

        int next = 0;
        if (temperature <= 0.0f) {
            next = static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
        } else {
            if (top_k > 0 && top_k < V) {
                sorted = logits;
                std::nth_element(sorted.begin(), sorted.begin() + (top_k - 1), sorted.end(), std::greater<float>());
                const float cutoff = sorted[static_cast<std::size_t>(top_k) - 1];
                for (float& l : logits)
                    if (l < cutoff) l = -std::numeric_limits<float>::infinity();
            }
            for (float& l : logits) l /= temperature;
            if (top_p < 1.0f) {
                std::vector<int> order(static_cast<std::size_t>(V));
                for (int i = 0; i < V; ++i) order[static_cast<std::size_t>(i)] = i;
                std::sort(order.begin(), order.end(), [&](int a, int b) {
                    return logits[static_cast<std::size_t>(a)] > logits[static_cast<std::size_t>(b)];
                });
                std::vector<float> ordered(static_cast<std::size_t>(V)), ordered_probs(static_cast<std::size_t>(V));
                for (int i = 0; i < V; ++i) ordered[static_cast<std::size_t>(i)] = logits[static_cast<std::size_t>(order[static_cast<std::size_t>(i)])];
                softmax_rows(ordered.data(), ordered_probs.data(), 1, V);
                float cumulative = 0.0f;
                for (int i = 0; i < V; ++i) {
                    const float prior = cumulative;
                    cumulative += ordered_probs[static_cast<std::size_t>(i)];
                    if (prior >= top_p) logits[static_cast<std::size_t>(order[static_cast<std::size_t>(i)])] = -std::numeric_limits<float>::infinity();
                }
            }
            softmax_rows(logits.data(), probs.data(), 1, V);
            float r = rng.uniform(), acc = 0.0f;
            next = V - 1;
            for (int i = 0; i < V; ++i) {
                acc += probs[static_cast<std::size_t>(i)];
                if (r < acc) { next = i; break; }
            }
        }
        ids.push_back(next);
        const std::string piece = tok.decode_token(next);
        out += piece;
        if (on_piece) on_piece(piece);
    }
    return out;
}

std::string generate(Model& model, const Tokenizer& tok, const std::string& prompt, int n_new,
                     float temperature, int top_k, Rng& rng,
                     const std::function<void(const std::string&)>& on_piece) {
    return generate_advanced(model, tok, prompt, n_new, temperature, top_k, 1.0f, 1.0f, rng, on_piece);
}

}  // namespace tiny9
