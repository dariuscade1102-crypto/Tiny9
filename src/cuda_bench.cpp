// TINY9 - CUDA backend benchmark and runtime diagnostic.
#include "tiny9/cuda_backend.h"
#include "tiny9/ops.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
std::vector<float> make_data(std::size_t n) {
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = static_cast<float>((static_cast<int>(i % 97) - 48) * 0.01);
    return v;
}
}

int main(int argc, char** argv) {
    int m = 128, k = 256, n = 128, iterations = 20;
    if (argc > 1) m = std::atoi(argv[1]);
    if (argc > 2) k = std::atoi(argv[2]);
    if (argc > 3) n = std::atoi(argv[3]);
    if (argc > 4) iterations = std::atoi(argv[4]);
    if (m <= 0 || k <= 0 || n <= 0 || iterations <= 0) { std::cerr << "usage: tiny9_cuda_bench [M K N iterations]\n"; return 2; }

    const auto a = make_data(static_cast<std::size_t>(m) * k);
    const auto b = make_data(static_cast<std::size_t>(k) * n);
    std::vector<float> cpu(static_cast<std::size_t>(m) * n);
    auto start = Clock::now();
    for (int i = 0; i < iterations; ++i) tiny9::matmul_nn(a.data(), b.data(), cpu.data(), m, n, k, false);
    const double cpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count() / iterations;
    std::cout << std::fixed << std::setprecision(3) << "CPU matmul: " << cpu_ms << " ms/iteration\n";

    const tiny9::CudaDeviceInfo info = tiny9::cuda_device_info();
    if (!info.available) {
        std::cout << "CUDA: unavailable\nReason: " << info.error << "\n";
        return 0;
    }
    const double mib = 1024.0 * 1024.0;
    std::cout << "CUDA: " << info.name << " (compute " << info.compute_major << "." << info.compute_minor
              << ", runtime " << info.runtime_version << ")\n"
              << "VRAM: " << info.free_memory_bytes / mib << " MiB free / " << info.total_memory_bytes / mib << " MiB total\n";
    try {
        tiny9::CudaTensor da(m, k), db(k, n), dc(m, n);
        da.upload(a.data(), a.size()); db.upload(b.data(), b.size()); dc.zero();
        // Synchronization is intentional only at timing boundaries and result validation.
        tiny9::cuda_matmul_nn(da, db, dc);
        const std::vector<float> gpu = dc.to_host();
        float max_error = 0.0f;
        for (std::size_t i = 0; i < gpu.size(); ++i) max_error = std::max(max_error, std::fabs(gpu[i] - cpu[i]));
        start = Clock::now();
        for (int i = 0; i < iterations; ++i) { tiny9::cuda_matmul_nn(da, db, dc); tiny9::cuda_synchronize(); }
        const double gpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count() / iterations;
        std::cout << "CUDA matmul: " << gpu_ms << " ms/iteration\n"
                  << "Max CPU/CUDA absolute error: " << max_error << "\n"
                  << "Speedup: " << (gpu_ms > 0.0 ? cpu_ms / gpu_ms : 0.0) << "x\n";
        return max_error < 1e-3f ? 0 : 1;
    } catch (const tiny9::CudaOutOfMemory& e) {
        std::cerr << "CUDA out of memory (safe fallback: no CPU data was discarded): " << e.what() << "\n";
        return 0;
    } catch (const tiny9::CudaError& e) {
        std::cerr << "CUDA error: " << e.what() << "\n";
        return 1;
    }
}
