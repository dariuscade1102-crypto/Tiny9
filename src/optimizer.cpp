// TINY9 - optimizer.cpp
#include "tiny9/optimizer.h"

#include <algorithm>
#include <cmath>

namespace tiny9 {

float clip_grad_norm(std::deque<Param>& params, float max_norm) {
    double sq = 0.0;
    for (const auto& p : params) {
        const float* g = p.g.data();
        for (std::size_t i = 0; i < p.size(); ++i) sq += static_cast<double>(g[i]) * static_cast<double>(g[i]);
    }
    const float norm = static_cast<float>(std::sqrt(sq));
    if (max_norm > 0.0f && norm > max_norm) {
        const float s = max_norm / (norm + 1e-6f);
        for (auto& p : params) {
            float* g = p.g.data();
            for (std::size_t i = 0; i < p.size(); ++i) g[i] *= s;
        }
    }
    return norm;
}

void adam_step(std::deque<Param>& params, const AdamConfig& cfg, std::int64_t t, float lr) {
    const float bc1 = 1.0f - std::pow(cfg.beta1, static_cast<float>(t));
    const float bc2 = 1.0f - std::pow(cfg.beta2, static_cast<float>(t));
    for (auto& p : params) {
        float* w = p.w.data();
        const float* g = p.g.data();
        float* m = p.m.data();
        float* v = p.v.data();
        const float wd = p.decay ? cfg.weight_decay : 0.0f;
        for (std::size_t i = 0; i < p.size(); ++i) {
            m[i] = cfg.beta1 * m[i] + (1.0f - cfg.beta1) * g[i];
            v[i] = cfg.beta2 * v[i] + (1.0f - cfg.beta2) * g[i] * g[i];
            const float mhat = m[i] / bc1;
            const float vhat = v[i] / bc2;
            w[i] -= lr * (mhat / (std::sqrt(vhat) + cfg.eps) + wd * w[i]);
        }
    }
}

float lr_schedule(std::int64_t step, std::int64_t total_steps, std::int64_t warmup_steps, float max_lr,
                  float min_lr) {
    if (warmup_steps > 0 && step <= warmup_steps)
        return max_lr * static_cast<float>(step) / static_cast<float>(warmup_steps);
    if (step >= total_steps) return min_lr;
    const float progress =
        static_cast<float>(step - warmup_steps) / static_cast<float>(std::max<std::int64_t>(1, total_steps - warmup_steps));
    const float cosine = 0.5f * (1.0f + std::cos(3.14159265358979323846f * progress));
    return min_lr + (max_lr - min_lr) * cosine;
}

}  // namespace tiny9
