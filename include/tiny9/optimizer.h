// TINY9 - optimizer.h
// AdamW, global-norm gradient clipping and a warmup + cosine LR schedule.
#pragma once

#include <cstdint>
#include <deque>

#include "tiny9/tensor.h"

namespace tiny9 {

struct AdamConfig {
    float beta1 = 0.9f;
    float beta2 = 0.95f;
    float eps = 1e-8f;
    float weight_decay = 0.01f;  // decoupled (AdamW); only applied to Param::decay tensors
};

// Scales all gradients so their global L2 norm is at most max_norm.
// Returns the norm measured BEFORE clipping. max_norm <= 0 disables clipping.
float clip_grad_norm(std::deque<Param>& params, float max_norm);

// One AdamW update. `t` is the 1-based step number (used for bias correction).
void adam_step(std::deque<Param>& params, const AdamConfig& cfg, std::int64_t t, float lr);

// Linear warmup to max_lr, then cosine decay to min_lr at total_steps. `step` is 1-based.
float lr_schedule(std::int64_t step, std::int64_t total_steps, std::int64_t warmup_steps, float max_lr,
                  float min_lr);

}  // namespace tiny9
