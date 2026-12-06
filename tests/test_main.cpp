// TINY9 - tests/test_main.cpp
// Usage: tiny9_tests [name-prefix]   (runs only tests whose name starts with the prefix)
#include <cstdio>
#include <exception>
#include <string>

#include "test_framework.h"

int main(int argc, char** argv) {
    const std::string prefix = argc > 1 ? argv[1] : "";
    int ran = 0, failed = 0;
    for (const auto& t : t9test::registry()) {
        if (t.name.rfind(prefix, 0) != 0) continue;
        ++ran;
        try {
            t.fn();
            std::printf("[ PASS ] %s\n", t.name.c_str());
        } catch (const std::exception& e) {
            ++failed;
            std::printf("[ FAIL ] %s\n         %s\n", t.name.c_str(), e.what());
        }
        std::fflush(stdout);
    }
    std::printf("\n%d tests run, %d failed\n", ran, failed);
    if (ran == 0) {
        std::printf("no tests matched prefix '%s'\n", prefix.c_str());
        return 1;
    }
    return failed == 0 ? 0 : 1;
}
