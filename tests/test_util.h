// TINY9 - tests/test_util.h : helpers shared by the test files
#pragma once

#include <cmath>
#include <functional>
#include <vector>

#include "test_framework.h"
#include "tiny9/tensor.h"

namespace t9test {

inline std::vector<float> random_vec(tiny9::Rng& rng, std::size_t n, float scale = 1.0f) {
    std::vector<float> v(n);
    for (auto& x : v) x = rng.normal() * scale;
    return v;
}

// Central finite difference of loss() with respect to x[i].
inline float numeric_grad(const std::function<float()>& loss, float* x, std::size_t i, float eps = 1e-2f) {
    const float saved = x[i];
    x[i] = saved + eps;
    const float lp = loss();
    x[i] = saved - eps;
    const float lm = loss();
    x[i] = saved;
    return (lp - lm) / (2.0f * eps);
}

// Mixed absolute/relative comparison for analytic vs numeric gradients.
inline bool grad_close(float analytic, float numeric, float abs_tol, float rel_tol) {
    const float diff = std::fabs(analytic - numeric);
    return diff <= abs_tol + rel_tol * std::fmax(std::fabs(analytic), std::fabs(numeric));
}

// Checks analytic[i] against finite differences for every i in [0, n).
inline void check_gradient(const std::function<float()>& loss, float* x, const float* analytic, std::size_t n,
                           const char* what, float eps = 1e-2f, float abs_tol = 2e-3f, float rel_tol = 2e-2f) {
    for (std::size_t i = 0; i < n; ++i) {
        const float num = numeric_grad(loss, x, i, eps);
        if (!grad_close(analytic[i], num, abs_tol, rel_tol)) {
            std::ostringstream os;
            os << "gradient mismatch in " << what << "[" << i << "]: analytic " << analytic[i] << " vs numeric " << num;
            throw TestFailure(os.str());
        }
    }
}

}  // namespace t9test
