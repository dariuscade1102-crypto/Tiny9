// TINY9 - CPU-only stubs for the optional CUDA backend.
#include "tiny9/cuda_backend.h"

#include <cstdlib>
#include <sstream>
#include <stdexcept>

namespace tiny9 {

CudaDeviceInfo cuda_device_info(int ordinal) {
    CudaDeviceInfo info;
    info.ordinal = ordinal;
    info.error = "CUDA backend was not compiled (configure with -DTINY9_ENABLE_CUDA=ON and a CUDA toolkit)";
    return info;
}

bool cuda_available(int) { return false; }
void cuda_synchronize(int) { throw CudaError("CUDA backend unavailable"); }

Device select_device(const std::string& requested) {
    if (requested == "cpu" || requested == "CPU") return Device::CPU;
    if (requested == "auto" || requested.empty()) return Device::CPU;
    throw CudaError("CUDA requested but this build has no CUDA backend");
}

std::string device_to_string(Device device) { return device == Device::CUDA ? "cuda" : "cpu"; }

CudaTensor::CudaTensor(int rows, int cols, int device) : rows_(rows), cols_(cols), device_(device) {
    if (rows < 0 || cols < 0) throw std::invalid_argument("CudaTensor dimensions must be non-negative");
    throw CudaError("CUDA backend unavailable");
}
CudaTensor::~CudaTensor() = default;
CudaTensor::CudaTensor(CudaTensor&& other) noexcept
    : storage_(other.storage_), rows_(other.rows_), cols_(other.cols_), device_(other.device_) {
    other.storage_ = nullptr; other.rows_ = other.cols_ = 0;
}
CudaTensor& CudaTensor::operator=(CudaTensor&& other) noexcept {
    if (this != &other) {
        reset(); storage_ = other.storage_; rows_ = other.rows_; cols_ = other.cols_; device_ = other.device_;
        other.storage_ = nullptr; other.rows_ = other.cols_ = 0;
    }
    return *this;
}
void CudaTensor::reset() noexcept { storage_ = nullptr; rows_ = cols_ = 0; }
void CudaTensor::upload(const float*, std::size_t) { throw CudaError("CUDA backend unavailable"); }
void CudaTensor::download(float*, std::size_t) const { throw CudaError("CUDA backend unavailable"); }
std::vector<float> CudaTensor::to_host() const { throw CudaError("CUDA backend unavailable"); }
void CudaTensor::zero() { throw CudaError("CUDA backend unavailable"); }

static void unavailable() { throw CudaError("CUDA backend unavailable"); }
void cuda_matmul_nn(const CudaTensor&, const CudaTensor&, CudaTensor&, bool) { unavailable(); }
void cuda_gelu_forward(const CudaTensor&, CudaTensor&) { unavailable(); }
void cuda_softmax_rows(const CudaTensor&, CudaTensor&) { unavailable(); }
void cuda_add_inplace(CudaTensor&, const CudaTensor&, float) { unavailable(); }

}  // namespace tiny9
