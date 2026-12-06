// TINY9 - checkpoint.h
// Binary checkpoint (little-endian):
//   "TINY9CK1"  u32 version
//   i32 n_layer, n_head, n_embd, block_size, vocab_size
//   i64 step
//   u8  vocab[vocab_size]                       (id -> byte; entry 0 is <unk>)
//   u32 n_tensors, u32 has_optimizer_state
//   per tensor: u32 name_len, name bytes, i32 rows, i32 cols,
//               f32 weights[rows*cols] (+ f32 adam_m[], f32 adam_v[] if optimizer state)
//   "END9"
// All functions throw std::runtime_error on failure.
#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "tiny9/model.h"
#include "tiny9/tokenizer.h"

namespace tiny9 {

struct LoadedCheckpoint {
    std::unique_ptr<Model> model;
    Tokenizer tokenizer;
    std::int64_t step = 0;
    bool has_optimizer_state = false;
};

// Writes to "<path>.tmp" first and then renames, so a crash never leaves a half-written file.
void save_checkpoint(const std::string& path, const Model& model, const Tokenizer& tok, std::int64_t step,
                     bool include_optimizer_state = true);

LoadedCheckpoint load_checkpoint(const std::string& path);

}  // namespace tiny9
