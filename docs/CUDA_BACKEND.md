# Optional NVIDIA CUDA backend

TINY9 keeps its existing CPU tensor implementation as the default and adds an explicit CUDA backend for device-resident float matrices. This avoids silently moving the existing `std::vector<float>` model state between host and device and preserves checkpoint compatibility.

## Compatibility

The GTX 1050 is Pascal, compute capability 6.1. Configure with a CUDA Toolkit whose `nvcc` supports the host compiler in use, and build with `-DTINY9_ENABLE_CUDA=ON`. The default target is `sm_61`; override `TINY9_CUDA_ARCHITECTURES` if building for another GPU. The kernels use conservative CUDA Runtime APIs and do not require tensor cores, BF16, or modern asynchronous allocation APIs. Mixed precision is deliberately not enabled: GTX 1050 numerical behavior should remain FP32 until a separate correctness evaluation justifies it.

```bash
cmake -S . -B build-cuda -DTINY9_ENABLE_CUDA=ON -DTINY9_BUILD_TESTS=ON
cmake --build build-cuda --config Release -j2
```

If CUDA is not installed, the default `TINY9_ENABLE_CUDA=OFF` build compiles `cuda_backend_stub.cpp`; all existing CPU targets remain available. Asking for `cuda` in that build fails clearly rather than silently pretending to accelerate.

## Runtime selection and diagnostics

The backend API accepts `auto`, `cpu`, `cuda`, and `cuda:N`. `auto` selects CUDA when a usable device is detected and otherwise selects CPU. Applications can use `cuda_device_info()` to report model name, compute capability, total VRAM, free VRAM, and CUDA runtime version. The included diagnostic benchmark exercises this path:

```bash
./build-cuda/tiny9_cuda_bench       # M=128, K=256, N=128, 20 iterations
./build-cuda/tiny9_cuda_bench 64 256 64 50
```

The benchmark validates CUDA matmul against the CPU implementation and reports absolute error and speedup. Timing synchronizes only at measurement boundaries; tensors remain on the device between operations.

## Memory behavior

`CudaTensor` owns one contiguous device allocation and disables copying to prevent accidental transfers. Allocation checks `cudaMemGetInfo()` before calling `cudaMalloc()` and keeps a safety reserve of 64 MiB by default. Set `TINY9_CUDA_RESERVE_MB` to change that reserve, for example:

```bash
TINY9_CUDA_RESERVE_MB=128 ./build-cuda/tiny9_cuda_bench 64 256 64 50
```

A CUDA allocation failure raises `CudaOutOfMemory`; callers can catch it and continue with the original CPU tensors. The backend provides device-resident matmul, GELU, row softmax, and scaled in-place addition. The last operation is suitable for gradient accumulation without copying partial gradients to the CPU. The current model class remains CPU-native because its training workspace and parameter storage are host vectors; migrating that larger graph should be done as a separate, parity-tested stage rather than replacing working CPU operations untested.

## Known limitations

The CUDA backend currently exposes an explicit tensor/kernel API and benchmark rather than transparently migrating `Model`. The softmax kernel is intentionally conservative and prioritizes correctness on small Pascal GPUs; it is not a replacement for a tuned cuBLAS/cuDNN implementation. No mixed precision is used. CUDA toolkit/compiler availability and actual GPU performance must be verified on the target machine with `tiny9_cuda_bench`.
