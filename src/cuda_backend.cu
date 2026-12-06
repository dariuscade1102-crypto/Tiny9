// TINY9 - optional CUDA backend. Kept intentionally conservative for Pascal-class GPUs.
#include "tiny9/cuda_backend.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <sstream>
#include <stdexcept>

namespace tiny9 {
namespace {

std::string cuda_message(cudaError_t status, const char* where) {
    std::ostringstream os;
    os << where << ": " << cudaGetErrorString(status);
    return os.str();
}
void check(cudaError_t status, const char* where) {
    if (status == cudaSuccess) return;
    if (status == cudaErrorMemoryAllocation) throw CudaOutOfMemory(cuda_message(status, where));
    throw CudaError(cuda_message(status, where));
}
void set_device(int device) { check(cudaSetDevice(device), "cudaSetDevice"); }
std::size_t reserve_bytes() {
    const char* env = std::getenv("TINY9_CUDA_RESERVE_MB");
    if (!env || !*env) return 64ULL * 1024ULL * 1024ULL;
    char* end = nullptr;
    const unsigned long long mb = std::strtoull(env, &end, 10);
    if (end == env) return 64ULL * 1024ULL * 1024ULL;
    return static_cast<std::size_t>(mb) * 1024ULL * 1024ULL;
}
void same_device(const CudaTensor& a, const CudaTensor& b, const char* what) {
    if (a.device() != b.device()) throw CudaError(std::string(what) + ": tensors are on different CUDA devices");
}

__global__ void matmul_nn_kernel(const float* a, const float* b, float* c, int m, int n, int k, bool acc) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= m || j >= n) return;
    float sum = 0.0f;
    for (int q = 0; q < k; ++q) sum += a[i * k + q] * b[q * n + j];
    c[i * n + j] = acc ? c[i * n + j] + sum : sum;
}
__global__ void gelu_kernel(const float* x, float* y, std::size_t n) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    const float u = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    y[i] = 0.5f * v * (1.0f + tanhf(u));
}
__global__ void softmax_rows_kernel(const float* x, float* y, int rows, int cols) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* in = x + static_cast<std::size_t>(r) * cols;
    float* out = y + static_cast<std::size_t>(r) * cols;
    float mx = -CUDART_INF_F;
    for (int c = 0; c < cols; ++c) mx = fmaxf(mx, in[c]);
    float sum = 0.0f;
    for (int c = 0; c < cols; ++c) { out[c] = expf(in[c] - mx); sum += out[c]; }
    const float inv = 1.0f / sum;
    for (int c = 0; c < cols; ++c) out[c] *= inv;
}
__global__ void add_kernel(float* dst, const float* src, float scale, std::size_t n) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += scale * src[i];
}

}  // namespace

CudaDeviceInfo cuda_device_info(int ordinal) {
    CudaDeviceInfo info;
    info.ordinal = ordinal;
    int count = 0;
    cudaError_t status = cudaGetDeviceCount(&count);
    if (status != cudaSuccess) { info.error = cuda_message(status, "cudaGetDeviceCount"); cudaGetLastError(); return info; }
    if (ordinal < 0 || ordinal >= count) { info.error = "CUDA device ordinal is out of range"; return info; }
    cudaDeviceProp prop{};
    status = cudaGetDeviceProperties(&prop, ordinal);
    if (status != cudaSuccess) { info.error = cuda_message(status, "cudaGetDeviceProperties"); return info; }
    std::size_t free_bytes = 0, total_bytes = 0;
    status = cudaSetDevice(ordinal);
    if (status != cudaSuccess) { info.error = cuda_message(status, "cudaSetDevice"); return info; }
    status = cudaMemGetInfo(&free_bytes, &total_bytes);
    if (status != cudaSuccess) { info.error = cuda_message(status, "cudaMemGetInfo"); return info; }
    int runtime = 0;
    cudaRuntimeGetVersion(&runtime);
    info.available = true; info.name = prop.name; info.total_memory_bytes = total_bytes; info.free_memory_bytes = free_bytes;
    info.compute_major = prop.major; info.compute_minor = prop.minor;
    info.runtime_version = std::to_string(runtime / 1000) + "." + std::to_string((runtime % 1000) / 10);
    return info;
}

bool cuda_available(int ordinal) { return cuda_device_info(ordinal).available; }
void cuda_synchronize(int ordinal) { set_device(ordinal); check(cudaDeviceSynchronize(), "cudaDeviceSynchronize"); }

Device select_device(const std::string& requested) {
    if (requested == "cpu" || requested == "CPU") return Device::CPU;
    std::string value = requested;
    int ordinal = 0;
    const std::string prefix = "cuda:";
    if (value.rfind(prefix, 0) == 0) { ordinal = std::stoi(value.substr(prefix.size())); value = "cuda"; }
    if (value == "cuda" || value == "CUDA") {
        if (!cuda_available(ordinal)) throw CudaError("CUDA requested but no usable CUDA device was detected");
        return Device::CUDA;
    }
    if (value.empty() || value == "auto") return cuda_available(0) ? Device::CUDA : Device::CPU;
    throw CudaError("unknown device selection: " + requested + " (expected auto, cpu, or cuda[:N])");
}
std::string device_to_string(Device device) { return device == Device::CUDA ? "cuda" : "cpu"; }

CudaTensor::CudaTensor(int rows, int cols, int device) : rows_(rows), cols_(cols), device_(device) {
    if (rows < 0 || cols < 0) throw std::invalid_argument("CudaTensor dimensions must be non-negative");
    set_device(device_);
    const std::size_t allocation = bytes();
    if (allocation == 0) return;
    std::size_t free_bytes = 0, total_bytes = 0;
    check(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");
    const std::size_t reserve = reserve_bytes();
    if (allocation > free_bytes || free_bytes - allocation < reserve)
        throw CudaOutOfMemory("refusing CUDA allocation of " + std::to_string(allocation) + " bytes; free=" +
                              std::to_string(free_bytes) + ", reserve=" + std::to_string(reserve));
    check(cudaMalloc(&storage_, allocation), "cudaMalloc");
}
CudaTensor::~CudaTensor() { reset(); }
CudaTensor::CudaTensor(CudaTensor&& other) noexcept
    : storage_(other.storage_), rows_(other.rows_), cols_(other.cols_), device_(other.device_) {
    other.storage_ = nullptr; other.rows_ = other.cols_ = 0;
}
CudaTensor& CudaTensor::operator=(CudaTensor&& other) noexcept {
    if (this != &other) { reset(); storage_ = other.storage_; rows_ = other.rows_; cols_ = other.cols_; device_ = other.device_; other.storage_ = nullptr; other.rows_ = other.cols_ = 0; }
    return *this;
}
void CudaTensor::reset() noexcept { if (storage_) { cudaSetDevice(device_); cudaFree(storage_); storage_ = nullptr; } rows_ = cols_ = 0; }
void CudaTensor::upload(const float* host, std::size_t count) { if (count != size()) throw std::invalid_argument("CudaTensor::upload size mismatch"); set_device(device_); check(cudaMemcpy(storage_, host, bytes(), cudaMemcpyHostToDevice), "cudaMemcpy H2D"); }
void CudaTensor::download(float* host, std::size_t count) const { if (count != size()) throw std::invalid_argument("CudaTensor::download size mismatch"); set_device(device_); check(cudaMemcpy(host, storage_, bytes(), cudaMemcpyDeviceToHost), "cudaMemcpy D2H"); }
std::vector<float> CudaTensor::to_host() const { std::vector<float> result(size()); download(result.data(), result.size()); return result; }
void CudaTensor::zero() { set_device(device_); check(cudaMemset(storage_, 0, bytes()), "cudaMemset"); }

void cuda_matmul_nn(const CudaTensor& a, const CudaTensor& b, CudaTensor& c, bool accumulate) {
    same_device(a, b, "cuda_matmul_nn"); same_device(a, c, "cuda_matmul_nn");
    if (a.cols() != b.rows() || c.rows() != a.rows() || c.cols() != b.cols()) throw std::invalid_argument("cuda_matmul_nn shape mismatch");
    set_device(a.device()); dim3 block(16, 16), grid((b.cols() + 15) / 16, (a.rows() + 15) / 16);
    matmul_nn_kernel<<<grid, block>>>(static_cast<const float*>(a.storage_), static_cast<const float*>(b.storage_), static_cast<float*>(c.storage_), a.rows(), b.cols(), a.cols(), accumulate);
    check(cudaGetLastError(), "matmul_nn kernel");
}
void cuda_gelu_forward(const CudaTensor& x, CudaTensor& y) {
    same_device(x, y, "cuda_gelu_forward"); if (x.rows() != y.rows() || x.cols() != y.cols()) throw std::invalid_argument("cuda_gelu_forward shape mismatch");
    set_device(x.device()); gelu_kernel<<<(x.size() + 255) / 256, 256>>>(static_cast<const float*>(x.storage_), static_cast<float*>(y.storage_), x.size()); check(cudaGetLastError(), "gelu kernel");
}
void cuda_softmax_rows(const CudaTensor& x, CudaTensor& y) {
    same_device(x, y, "cuda_softmax_rows"); if (x.rows() != y.rows() || x.cols() != y.cols()) throw std::invalid_argument("cuda_softmax_rows shape mismatch");
    set_device(x.device()); softmax_rows_kernel<<<(x.rows() + 255) / 256, 256>>>(static_cast<const float*>(x.storage_), static_cast<float*>(y.storage_), x.rows(), x.cols()); check(cudaGetLastError(), "softmax kernel");
}
void cuda_add_inplace(CudaTensor& dst, const CudaTensor& src, float scale) {
    same_device(dst, src, "cuda_add_inplace"); if (dst.rows() != src.rows() || dst.cols() != src.cols()) throw std::invalid_argument("cuda_add_inplace shape mismatch");
    set_device(dst.device()); add_kernel<<<(dst.size() + 255) / 256, 256>>>(static_cast<float*>(dst.storage_), static_cast<const float*>(src.storage_), scale, dst.size()); check(cudaGetLastError(), "add kernel");
}

}  // namespace tiny9
