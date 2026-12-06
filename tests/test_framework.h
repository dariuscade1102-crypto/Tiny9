// TINY9 - tests/test_framework.h : a ~40-line test harness (no external dependencies)
#pragma once

#include <cmath>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace t9test {

struct TestFailure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct TestCase {
    std::string name;
    void (*fn)();
};

inline std::vector<TestCase>& registry() {
    static std::vector<TestCase> r;
    return r;
}

struct Registrar {
    Registrar(const char* name, void (*fn)()) { registry().push_back({name, fn}); }
};

}  // namespace t9test

#define T9_TEST(name)                                         \
    static void name();                                       \
    static t9test::Registrar t9_registrar_##name(#name, name); \
    static void name()

#define T9_CHECK(cond)                                                                                  \
    do {                                                                                                \
        if (!(cond)) {                                                                                  \
            std::ostringstream t9_os;                                                                   \
            t9_os << __FILE__ << ":" << __LINE__ << ": CHECK failed: " #cond;                           \
            throw t9test::TestFailure(t9_os.str());                                                     \
        }                                                                                               \
    } while (0)

#define T9_CHECK_NEAR(a, b, tol)                                                                        \
    do {                                                                                                \
        const double t9_a = static_cast<double>(a), t9_b = static_cast<double>(b);                      \
        if (!(std::fabs(t9_a - t9_b) <= static_cast<double>(tol))) {                                    \
            std::ostringstream t9_os;                                                                   \
            t9_os << __FILE__ << ":" << __LINE__ << ": " #a " = " << t9_a << " but " #b " = " << t9_b   \
                  << " (tolerance " << (tol) << ")";                                                    \
            throw t9test::TestFailure(t9_os.str());                                                     \
        }                                                                                               \
    } while (0)
