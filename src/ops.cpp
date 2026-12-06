// TINY9 - ops.cpp
#include "tiny9/ops.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace tiny9 {

namespace {
inline std::size_t idx(int r, int stride) { return static_cast<std::size_t>(r) * static_cast<std::size_t>(stride); }
}  // namespace

// ---------------------------------------------------------------------------
// matmul
// ---------------------------------------------------------------------------
void matmul_nn(const float* A, const float* B, float* C, int M, int N, int K, bool acc) {
#ifdef TINY9_USE_OPENMP
#pragma omp parallel for
#endif
    for (int i = 0; i < M; ++i) {
        float* c = C + idx(i, N);
        if (!acc) std::fill(c, c + N, 0.0f);
        for (int k = 0; k < K; ++k) {
            const float a = A[idx(i, K) + k];
            const float* b = B + idx(k, N);
            for (int j = 0; j < N; ++j) c[j] += a * b[j];
        }
    }
}

void matmul_nt(const float* A, const float* B, float* C, int M, int N, int K, bool acc) {
#ifdef TINY9_USE_OPENMP
#pragma omp parallel for
#endif
    for (int i = 0; i < M; ++i) {
        const float* a = A + idx(i, K);
        float* c = C + idx(i, N);
        for (int j = 0; j < N; ++j) {
            const float* b = B + idx(j, K);
            float s = 0.0f;
            for (int k = 0; k < K; ++k) s += a[k] * b[k];
            c[j] = acc ? c[j] + s : s;
        }
    }
}

void matmul_tn(const float* A, const float* B, float* C, int M, int N, int K, bool acc) {
    if (!acc) std::fill(C, C + idx(M, N), 0.0f);
    for (int k = 0; k < K; ++k) {
        const float* b = B + idx(k, N);
        for (int i = 0; i < M; ++i) {
            const float a = A[idx(k, M) + i];
            float* c = C + idx(i, N);
            for (int j = 0; j < N; ++j) c[j] += a * b[j];
        }
    }
}

// ---------------------------------------------------------------------------
// linear
// ---------------------------------------------------------------------------
void linear_forward(const float* X, const float* W, const float* b, float* Y, int T, int in, int out) {
    matmul_nn(X, W, Y, T, out, in, false);
    for (int t = 0; t < T; ++t) {
        float* y = Y + idx(t, out);
        for (int j = 0; j < out; ++j) y[j] += b[j];
    }
}

void linear_backward(const float* X, const float* W, const float* dY, float* dX, float* dW, float* db,
                     int T, int in, int out) {
    // dW[in,out] += X[T,in]^T . dY[T,out]
    matmul_tn(X, dY, dW, in, out, T, true);
    // db[out] += sum_t dY[t,:]
    for (int t = 0; t < T; ++t) {
        const float* dy = dY + idx(t, out);
        for (int j = 0; j < out; ++j) db[j] += dy[j];
    }
    // dX[T,in] += dY[T,out] . W[in,out]^T
    if (dX != nullptr) matmul_nt(dY, W, dX, T, in, out, true);
}

// ---------------------------------------------------------------------------
// layernorm
// ---------------------------------------------------------------------------
void layernorm_forward(const float* x, const float* gamma, const float* beta, float* y, float* xhat,
                       float* rstd, int T, int C, float eps) {
    for (int t = 0; t < T; ++t) {
        const float* xr = x + idx(t, C);
        float* yr = y + idx(t, C);
        float* hr = xhat + idx(t, C);
        float mean = 0.0f;
        for (int c = 0; c < C; ++c) mean += xr[c];
        mean /= static_cast<float>(C);
        float var = 0.0f;
        for (int c = 0; c < C; ++c) {
            const float d = xr[c] - mean;
            var += d * d;
        }
        var /= static_cast<float>(C);
        const float rs = 1.0f / std::sqrt(var + eps);
        rstd[t] = rs;
        for (int c = 0; c < C; ++c) {
            hr[c] = (xr[c] - mean) * rs;
            yr[c] = hr[c] * gamma[c] + beta[c];
        }
    }
}

void layernorm_backward(const float* dy, const float* xhat, const float* rstd, const float* gamma,
                        float* dx, float* dgamma, float* dbeta, int T, int C) {
    for (int t = 0; t < T; ++t) {
        const float* dyr = dy + idx(t, C);
        const float* hr = xhat + idx(t, C);
        float* dxr = dx + idx(t, C);
        float mean1 = 0.0f;  // mean(dxhat)
        float mean2 = 0.0f;  // mean(dxhat * xhat)
        for (int c = 0; c < C; ++c) {
            const float dxh = dyr[c] * gamma[c];
            mean1 += dxh;
            mean2 += dxh * hr[c];
            dgamma[c] += dyr[c] * hr[c];
            dbeta[c] += dyr[c];
        }
        mean1 /= static_cast<float>(C);
        mean2 /= static_cast<float>(C);
        for (int c = 0; c < C; ++c) {
            const float dxh = dyr[c] * gamma[c];
            dxr[c] += rstd[t] * (dxh - mean1 - hr[c] * mean2);
        }
    }
}

// ---------------------------------------------------------------------------
// GELU
// ---------------------------------------------------------------------------
namespace {
constexpr float kGeluK = 0.7978845608028654f;  // sqrt(2/pi)
constexpr float kGeluA = 0.044715f;
}  // namespace

void gelu_forward(const float* x, float* y, int n) {
    for (int i = 0; i < n; ++i) {
        const float v = x[i];
        const float u = kGeluK * (v + kGeluA * v * v * v);
        y[i] = 0.5f * v * (1.0f + std::tanh(u));
    }
}

void gelu_backward(const float* x, const float* dy, float* dx, int n) {
    for (int i = 0; i < n; ++i) {
        const float v = x[i];
        const float u = kGeluK * (v + kGeluA * v * v * v);
        const float th = std::tanh(u);
        const float du = kGeluK * (1.0f + 3.0f * kGeluA * v * v);
        const float d = 0.5f * (1.0f + th) + 0.5f * v * (1.0f - th * th) * du;
        dx[i] += dy[i] * d;
    }
}

// ---------------------------------------------------------------------------
// softmax / cross-entropy
// ---------------------------------------------------------------------------
void softmax_rows(const float* x, float* y, int T, int N) {
    for (int t = 0; t < T; ++t) {
        const float* xr = x + idx(t, N);
        float* yr = y + idx(t, N);
        float mx = -std::numeric_limits<float>::infinity();
        for (int j = 0; j < N; ++j) mx = std::max(mx, xr[j]);
        float sum = 0.0f;
        for (int j = 0; j < N; ++j) {
            yr[j] = std::exp(xr[j] - mx);
            sum += yr[j];
        }
        const float inv = 1.0f / sum;
        for (int j = 0; j < N; ++j) yr[j] *= inv;
    }
}

float softmax_cross_entropy(const float* logits, const int* targets, float* dlogits, int T, int V,
                            float grad_scale) {
    double total = 0.0;
    const float scale = grad_scale / static_cast<float>(T);
    for (int t = 0; t < T; ++t) {
        const float* l = logits + idx(t, V);
        float mx = -std::numeric_limits<float>::infinity();
        for (int j = 0; j < V; ++j) mx = std::max(mx, l[j]);
        double sum = 0.0;
        for (int j = 0; j < V; ++j) sum += std::exp(static_cast<double>(l[j] - mx));
        const double logsum = std::log(sum) + static_cast<double>(mx);
        total += logsum - static_cast<double>(l[targets[t]]);
        if (dlogits != nullptr) {
            float* d = dlogits + idx(t, V);
            for (int j = 0; j < V; ++j) {
                const float p = static_cast<float>(std::exp(static_cast<double>(l[j]) - logsum));
                d[j] = (p - (j == targets[t] ? 1.0f : 0.0f)) * scale;
            }
        }
    }
    return static_cast<float>(total / static_cast<double>(T));
}

// ---------------------------------------------------------------------------
// causal multi-head self-attention
// ---------------------------------------------------------------------------
void attention_forward(const float* qkv, float* att, float* out, int T, int C, int H) {
    const int D = C / H;
    const int stride = 3 * C;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    for (int h = 0; h < H; ++h) {
        for (int i = 0; i < T; ++i) {
            const float* q = qkv + idx(i, stride) + h * D;
            float* a = att + (static_cast<std::size_t>(h) * T + i) * T;
            float mx = -std::numeric_limits<float>::infinity();
            for (int j = 0; j <= i; ++j) {
                const float* k = qkv + idx(j, stride) + C + h * D;
                float s = 0.0f;
                for (int d = 0; d < D; ++d) s += q[d] * k[d];
                a[j] = s * scale;
                mx = std::max(mx, a[j]);
            }
            float sum = 0.0f;
            for (int j = 0; j <= i; ++j) {
                a[j] = std::exp(a[j] - mx);
                sum += a[j];
            }
            const float inv = 1.0f / sum;
            for (int j = 0; j <= i; ++j) a[j] *= inv;
            for (int j = i + 1; j < T; ++j) a[j] = 0.0f;  // causal mask

            float* o = out + idx(i, C) + h * D;
            for (int d = 0; d < D; ++d) o[d] = 0.0f;
            for (int j = 0; j <= i; ++j) {
                const float* v = qkv + idx(j, stride) + 2 * C + h * D;
                const float w = a[j];
                for (int d = 0; d < D; ++d) o[d] += w * v[d];
            }
        }
    }
}

void attention_backward(const float* qkv, const float* att, const float* dout, float* dqkv, int T, int C,
                        int H) {
    const int D = C / H;
    const int stride = 3 * C;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    std::vector<float> datt(static_cast<std::size_t>(T));
    for (int h = 0; h < H; ++h) {
        for (int i = 0; i < T; ++i) {
            const float* a = att + (static_cast<std::size_t>(h) * T + i) * T;
            const float* dO = dout + idx(i, C) + h * D;
            const float* q = qkv + idx(i, stride) + h * D;
            float* dq = dqkv + idx(i, stride) + h * D;

            // out_i = sum_j a_j v_j   =>   da_j = dO . v_j,   dv_j += a_j dO
            float dot_ad = 0.0f;
            for (int j = 0; j <= i; ++j) {
                const float* v = qkv + idx(j, stride) + 2 * C + h * D;
                float* dv = dqkv + idx(j, stride) + 2 * C + h * D;
                float d = 0.0f;
                for (int e = 0; e < D; ++e) {
                    d += dO[e] * v[e];
                    dv[e] += a[j] * dO[e];
                }
                datt[j] = d;
                dot_ad += a[j] * d;
            }
            // softmax backward: ds_j = a_j (da_j - sum_k a_k da_k); s = scale * q.k
            for (int j = 0; j <= i; ++j) {
                const float ds = a[j] * (datt[j] - dot_ad) * scale;
                const float* k = qkv + idx(j, stride) + C + h * D;
                float* dk = dqkv + idx(j, stride) + C + h * D;
                for (int e = 0; e < D; ++e) {
                    dq[e] += ds * k[e];
                    dk[e] += ds * q[e];
                }
            }
        }
    }
}

}  // namespace tiny9
