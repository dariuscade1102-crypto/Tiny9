// TINY9 - ops.h
// CPU kernels and their hand-derived backward passes, written on raw float
// pointers. This header is the "backend seam": a future CUDA backend only
// has to provide the same functions.
//
// Conventions
//   * Matrices are row-major.
//   * Every *_backward function ACCUMULATES (+=) into its gradient outputs,
//     so callers must zero those buffers first.
//   * `acc == false` on the matmul functions means "overwrite C".
#pragma once

namespace tiny9 {

// ---- matrix multiplication -------------------------------------------------
// All three compute an [M, N] output with reduction length K.
void matmul_nn(const float* A, const float* B, float* C, int M, int N, int K, bool acc = false);  // C = A[M,K]   . B[K,N]
void matmul_nt(const float* A, const float* B, float* C, int M, int N, int K, bool acc = false);  // C = A[M,K]   . B[N,K]^T
void matmul_tn(const float* A, const float* B, float* C, int M, int N, int K, bool acc = false);  // C = A[K,M]^T . B[K,N]

// ---- linear layer: Y[T,out] = X[T,in] . W[in,out] + b[out] -----------------
void linear_forward(const float* X, const float* W, const float* b, float* Y, int T, int in, int out);
// dX may be nullptr.
void linear_backward(const float* X, const float* W, const float* dY, float* dX, float* dW, float* db,
                     int T, int in, int out);

// ---- layer normalisation (per row) ------------------------------------------
// xhat [T,C] and rstd [T] are saved for the backward pass.
void layernorm_forward(const float* x, const float* gamma, const float* beta, float* y, float* xhat,
                       float* rstd, int T, int C, float eps = 1e-5f);
void layernorm_backward(const float* dy, const float* xhat, const float* rstd, const float* gamma,
                        float* dx, float* dgamma, float* dbeta, int T, int C);

// ---- GELU (tanh approximation) ----------------------------------------------
void gelu_forward(const float* x, float* y, int n);
void gelu_backward(const float* x, const float* dy, float* dx, int n);

// ---- softmax / cross-entropy -------------------------------------------------
void softmax_rows(const float* x, float* y, int T, int N);
// Mean cross-entropy over T rows. If dlogits != nullptr it is OVERWRITTEN with
// grad_scale * d(mean loss)/d(logits). Returns the (unscaled) mean loss.
float softmax_cross_entropy(const float* logits, const int* targets, float* dlogits, int T, int V,
                            float grad_scale = 1.0f);

// ---- causal multi-head self-attention ----------------------------------------
// qkv  : [T, 3C]  (columns [0,C)=Q, [C,2C)=K, [2C,3C)=V; head h owns D=C/H columns of each)
// att  : [H, T, T] softmax probabilities (zero above the diagonal)
// out  : [T, C]   concatenated head outputs (before the output projection)
void attention_forward(const float* qkv, float* att, float* out, int T, int C, int H);
void attention_backward(const float* qkv, const float* att, const float* dout, float* dqkv, int T, int C,
                        int H);

}  // namespace tiny9
