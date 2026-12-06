// TINY9 - tests/test_tensor.cpp : tensor operations, kernels and RNG
#include <cmath>
#include <numeric>
#include <vector>

#include "test_util.h"
#include "tiny9/ops.h"
#include "tiny9/tensor.h"

using namespace tiny9;
using namespace t9test;

namespace {
// Straightforward reference implementation: C[M,N] = sum_k a(i,k) * b(k,j)
std::vector<float> naive_matmul(const std::vector<float>& A, const std::vector<float>& B, int M, int N, int K,
                                bool a_transposed, bool b_transposed) {
    std::vector<float> C(static_cast<std::size_t>(M) * N, 0.0f);
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) {
            double s = 0;
            for (int k = 0; k < K; ++k) {
                const float a = a_transposed ? A[static_cast<std::size_t>(k) * M + i] : A[static_cast<std::size_t>(i) * K + k];
                const float b = b_transposed ? B[static_cast<std::size_t>(j) * K + k] : B[static_cast<std::size_t>(k) * N + j];
                s += static_cast<double>(a) * b;
            }
            C[static_cast<std::size_t>(i) * N + j] = static_cast<float>(s);
        }
    return C;
}
}  // namespace

T9_TEST(tensor_basic_shape_and_indexing) {
    Tensor t(3, 4);
    T9_CHECK(t.rows() == 3 && t.cols() == 4 && t.size() == 12);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 4; ++c) t(r, c) = static_cast<float>(10 * r + c);
    T9_CHECK(t(2, 3) == 23.0f);
    T9_CHECK(t.data()[1 * 4 + 2] == 12.0f);  // row-major layout
    t.zero();
    T9_CHECK(t(2, 3) == 0.0f);
}

T9_TEST(tensor_matmul_nn_matches_reference) {
    Rng rng(1);
    const int M = 5, N = 3, K = 7;
    auto A = random_vec(rng, M * K), B = random_vec(rng, K * N);
    std::vector<float> C(M * N);
    matmul_nn(A.data(), B.data(), C.data(), M, N, K);
    auto R = naive_matmul(A, B, M, N, K, false, false);
    for (int i = 0; i < M * N; ++i) T9_CHECK_NEAR(C[i], R[i], 1e-5);
}

T9_TEST(tensor_matmul_nt_matches_reference) {
    Rng rng(2);
    const int M = 4, N = 6, K = 5;
    auto A = random_vec(rng, M * K), B = random_vec(rng, N * K);  // B stored as [N,K]
    std::vector<float> C(M * N);
    matmul_nt(A.data(), B.data(), C.data(), M, N, K);
    auto R = naive_matmul(A, B, M, N, K, false, true);
    for (int i = 0; i < M * N; ++i) T9_CHECK_NEAR(C[i], R[i], 1e-5);
}

T9_TEST(tensor_matmul_tn_matches_reference) {
    Rng rng(3);
    const int M = 6, N = 2, K = 9;
    auto A = random_vec(rng, K * M), B = random_vec(rng, K * N);  // A stored as [K,M]
    std::vector<float> C(M * N);
    matmul_tn(A.data(), B.data(), C.data(), M, N, K);
    auto R = naive_matmul(A, B, M, N, K, true, false);
    for (int i = 0; i < M * N; ++i) T9_CHECK_NEAR(C[i], R[i], 1e-5);
}

T9_TEST(tensor_matmul_accumulate_flag) {
    Rng rng(4);
    const int M = 3, N = 3, K = 3;
    auto A = random_vec(rng, M * K), B = random_vec(rng, K * N);
    std::vector<float> once(M * N), twice(M * N);
    matmul_nn(A.data(), B.data(), once.data(), M, N, K, false);
    matmul_nn(A.data(), B.data(), twice.data(), M, N, K, false);
    matmul_nn(A.data(), B.data(), twice.data(), M, N, K, true);  // add the same product again
    for (int i = 0; i < M * N; ++i) T9_CHECK_NEAR(twice[i], 2.0f * once[i], 1e-5);
}

T9_TEST(tensor_softmax_rows_sum_to_one_and_is_stable) {
    std::vector<float> x = {1000.0f, 1001.0f, 1002.0f, -5.0f, 0.0f, 5.0f};
    std::vector<float> y(6);
    softmax_rows(x.data(), y.data(), 2, 3);  // huge logits must not overflow
    for (int r = 0; r < 2; ++r) {
        float sum = 0;
        for (int c = 0; c < 3; ++c) {
            T9_CHECK(std::isfinite(y[r * 3 + c]));
            sum += y[r * 3 + c];
        }
        T9_CHECK_NEAR(sum, 1.0, 1e-6);
    }
    T9_CHECK(y[2] > y[1] && y[1] > y[0]);  // order preserved
}

T9_TEST(tensor_layernorm_forward_has_zero_mean_unit_variance) {
    Rng rng(5);
    const int T = 4, C = 16;
    auto x = random_vec(rng, T * C, 3.0f);
    std::vector<float> g(C, 1.0f), b(C, 0.0f), y(T * C), xhat(T * C), rstd(T);
    layernorm_forward(x.data(), g.data(), b.data(), y.data(), xhat.data(), rstd.data(), T, C);
    for (int t = 0; t < T; ++t) {
        double mean = 0, var = 0;
        for (int c = 0; c < C; ++c) mean += y[t * C + c];
        mean /= C;
        for (int c = 0; c < C; ++c) var += (y[t * C + c] - mean) * (y[t * C + c] - mean);
        var /= C;
        T9_CHECK_NEAR(mean, 0.0, 1e-5);
        T9_CHECK_NEAR(var, 1.0, 1e-3);
    }
}

T9_TEST(tensor_layernorm_backward_matches_numeric_gradient) {
    Rng rng(6);
    const int T = 3, C = 8;
    auto x = random_vec(rng, T * C), g = random_vec(rng, C), b = random_vec(rng, C), w = random_vec(rng, T * C);
    std::vector<float> y(T * C), xhat(T * C), rstd(T);
    auto loss = [&]() {
        layernorm_forward(x.data(), g.data(), b.data(), y.data(), xhat.data(), rstd.data(), T, C);
        double s = 0;
        for (int i = 0; i < T * C; ++i) s += static_cast<double>(y[i]) * w[i];
        return static_cast<float>(s);
    };
    loss();
    std::vector<float> dx(T * C, 0.0f), dg(C, 0.0f), db(C, 0.0f);
    layernorm_backward(w.data(), xhat.data(), rstd.data(), g.data(), dx.data(), dg.data(), db.data(), T, C);
    check_gradient(loss, x.data(), dx.data(), x.size(), "layernorm dx");
    check_gradient(loss, g.data(), dg.data(), g.size(), "layernorm dgamma");
    check_gradient(loss, b.data(), db.data(), b.size(), "layernorm dbeta");
}

T9_TEST(tensor_gelu_known_values_and_gradient) {
    std::vector<float> x = {0.0f, 1.0f, -1.0f, 3.0f, -3.0f, 0.5f}, y(6);
    gelu_forward(x.data(), y.data(), 6);
    T9_CHECK_NEAR(y[0], 0.0, 1e-7);
    T9_CHECK_NEAR(y[1], 0.8412, 1e-3);   // GELU(1)  ~ 0.8412
    T9_CHECK_NEAR(y[2], -0.1588, 1e-3);  // GELU(-1) ~ -0.1588
    T9_CHECK_NEAR(y[3], 2.9964, 1e-3);   // ~identity for large positive x
    T9_CHECK(std::fabs(y[4]) < 0.01f);   // ~0 for large negative x

    std::vector<float> w(6, 1.0f), dx(6, 0.0f), tmp(6);
    auto loss = [&]() {
        gelu_forward(x.data(), tmp.data(), 6);
        double s = 0;
        for (float v : tmp) s += v;
        return static_cast<float>(s);
    };
    gelu_backward(x.data(), w.data(), dx.data(), 6);
    check_gradient(loss, x.data(), dx.data(), 6, "gelu dx");
}

T9_TEST(tensor_linear_backward_matches_numeric_gradient) {
    Rng rng(7);
    const int T = 3, in = 4, out = 5;
    auto X = random_vec(rng, T * in), W = random_vec(rng, in * out), b = random_vec(rng, out),
         wt = random_vec(rng, T * out);
    std::vector<float> Y(T * out);
    auto loss = [&]() {
        linear_forward(X.data(), W.data(), b.data(), Y.data(), T, in, out);
        double s = 0;
        for (int i = 0; i < T * out; ++i) s += static_cast<double>(Y[i]) * wt[i];
        return static_cast<float>(s);
    };
    loss();
    std::vector<float> dX(T * in, 0.0f), dW(in * out, 0.0f), db(out, 0.0f);
    linear_backward(X.data(), W.data(), wt.data(), dX.data(), dW.data(), db.data(), T, in, out);
    check_gradient(loss, X.data(), dX.data(), X.size(), "linear dX");
    check_gradient(loss, W.data(), dW.data(), W.size(), "linear dW");
    check_gradient(loss, b.data(), db.data(), b.size(), "linear db");
}

T9_TEST(tensor_cross_entropy_loss_and_gradient) {
    const int T = 3, V = 5;
    std::vector<float> zeros(T * V, 0.0f);
    std::vector<int> targets = {0, 2, 4};
    T9_CHECK_NEAR(softmax_cross_entropy(zeros.data(), targets.data(), nullptr, T, V), std::log(5.0), 1e-5);

    Rng rng(8);
    auto logits = random_vec(rng, T * V);
    std::vector<float> d(T * V);
    softmax_cross_entropy(logits.data(), targets.data(), d.data(), T, V);
    for (int t = 0; t < T; ++t) {  // softmax - onehot sums to zero
        float s = 0;
        for (int j = 0; j < V; ++j) s += d[t * V + j];
        T9_CHECK_NEAR(s, 0.0, 1e-6);
    }
    auto loss = [&]() { return softmax_cross_entropy(logits.data(), targets.data(), nullptr, T, V); };
    check_gradient(loss, logits.data(), d.data(), logits.size(), "cross-entropy dlogits");

    // grad_scale multiplies the gradient
    std::vector<float> d2(T * V);
    softmax_cross_entropy(logits.data(), targets.data(), d2.data(), T, V, 0.25f);
    for (int i = 0; i < T * V; ++i) T9_CHECK_NEAR(d2[i], 0.25f * d[i], 1e-6);
}

T9_TEST(tensor_rng_is_deterministic_and_normal) {
    Rng a(42), b(42), c(43);
    bool same = true, differs = false;
    for (int i = 0; i < 100; ++i) {
        const auto x = a.next_u64();
        if (x != b.next_u64()) same = false;
        if (x != c.next_u64()) differs = true;
    }
    T9_CHECK(same);
    T9_CHECK(differs);

    Rng r(7);
    double mean = 0, var = 0;
    const int n = 20000;
    for (int i = 0; i < n; ++i) mean += r.normal();
    mean /= n;
    Rng r2(7);
    for (int i = 0; i < n; ++i) {
        const double d = r2.normal() - mean;
        var += d * d;
    }
    var /= n;
    T9_CHECK_NEAR(mean, 0.0, 0.03);
    T9_CHECK_NEAR(var, 1.0, 0.05);
    for (int i = 0; i < 1000; ++i) {
        const float u = r.uniform();
        T9_CHECK(u >= 0.0f && u < 1.0f);
        const int k = r.randint(7);
        T9_CHECK(k >= 0 && k < 7);
    }
}
