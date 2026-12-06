// TINY9 - cuda_backend.h
// Optional CUDA backend. The CPU path does not depend on CUDA headers or a CUDA toolkit.
#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace tiny9 {

enum class Device { CPU, CUDA };

struct CudaDeviceInfo {
    bool available = false;
    int ordinal = -1;
    std::string name;
    std::size_t total_memory_bytes = 0;
    std::size_t free_memory_bytes = 0;
    int compute_major = 0;
    int compute_minor = 0;
    std::string runtime_version;
    std::string error;
};

// requested: "auto", "cpu", "cuda", or "cuda:<ordinal>".
Device select_device(const std::string& requested = "auto");
CudaDeviceInfo cuda_device_info(int ordinal = 0);
bool cuda_available(int ordinal = 0);
void cuda_synchronize(int ordinal = 0);
std::string device_to_string(Device device);

class CudaError : public std::runtime_error {
public:
    explicit CudaError(const std::string& message) : std::runtime_error(message) {}
};

class CudaOutOfMemory : public CudaError {
public:
    explicit CudaOutOfMemory(const std::string& message) : CudaError(message) {}
};

// Owning, contiguous, device-resident row-major float matrix. Copies are
// deliberately disabled to avoid accidental synchronous device transfers.
class CudaTensor {
public:
    CudaTensor() = default;
    CudaTensor(int rows, int cols, int device = 0);
    ~CudaTensor();
    CudaTensor(const CudaTensor&) = delete;
    CudaTensor& operator=(const CudaTensor&) = delete;
    CudaTensor(CudaTensor&& other) noexcept;
    CudaTensor& operator=(CudaTensor&& other) noexcept;

    int rows() const { return rows_; }
    int cols() const { return cols_; }
    std::size_t size() const { return static_cast<std::size_t>(rows_) * static_cast<std::size_t>(cols_); }
    std::size_t bytes() const { return size() * sizeof(float); }
    int device() const { return device_; }
    bool empty() const { return storage_ == nullptr; }

    void upload(const float* host, std::size_t count);
    void download(float* host, std::size_t count) const;
    std::vector<float> to_host() const;
    void zero();

private:
    friend void cuda_matmul_nn(const CudaTensor&, const CudaTensor&, CudaTensor&, bool);
    friend void cuda_gelu_forward(const CudaTensor&, CudaTensor&);
    friend void cuda_softmax_rows(const CudaTensor&, CudaTensor&);
    friend void cuda_add_inplace(CudaTensor&, const CudaTensor&, float);
    void reset() noexcept;
    void* storage_ = nullptr;
    int rows_ = 0;
    int cols_ = 0;
    int device_ = 0;
};

// Device-resident operations. Inputs and outputs must be on the same device.
void cuda_matmul_nn(const CudaTensor& a, const CudaTensor& b, CudaTensor& c, bool accumulate = false);
void cuda_gelu_forward(const CudaTensor& x, CudaTensor& y);
void cuda_softmax_rows(const CudaTensor& x, CudaTensor& y);
void cuda_add_inplace(CudaTensor& dst, const CudaTensor& src, float scale = 1.0f);

}  // namespace tiny9
