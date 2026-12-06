cmake_minimum_required(VERSION 3.16)
project(TINY9 VERSION 0.4.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Single-config generators (Ninja, Makefiles, MinGW): default to an optimised build.
# Multi-config generators (Visual Studio) choose with `--config Release`.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(TINY9_BUILD_TESTS "Build the unit tests" ON)
option(TINY9_NATIVE_ARCH "Optimise for this CPU (AVX2 / -march=native). Faster, but the binary will not run on older CPUs" OFF)
option(TINY9_ENABLE_OPENMP "Parallelise independent CPU matrix rows when OpenMP is available" OFF)
option(TINY9_ENABLE_CUDA "Build the optional CUDA backend (requires nvcc and CUDA Toolkit)" OFF)

set(TINY9_BACKEND_SOURCES src/cuda_backend_stub.cpp)
if(TINY9_ENABLE_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(NOT CMAKE_CUDA_COMPILER)
    message(FATAL_ERROR "TINY9_ENABLE_CUDA=ON but no CUDA compiler was found")
  endif()
  enable_language(CUDA)
  # FindCUDA is available with the stated CMake 3.16 minimum. The backend only
  # needs the CUDA runtime; it intentionally does not depend on cuBLAS/cuDNN.
  find_package(CUDA REQUIRED)
  set(TINY9_BACKEND_SOURCES src/cuda_backend.cu)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  # GTX 1050 is Pascal (compute capability 6.1); keep this explicit and
  # overridable for other GPUs without requiring newer CUDA features.
  set(TINY9_CUDA_ARCHITECTURES "61" CACHE STRING "CUDA architectures to compile")
endif()

# ---------------------------------------------------------------------------
# Core library (tokenizer, kernels, model, optimizer, checkpoints). CPU is
# always retained; the optional backend adds explicit device-resident kernels.
# ---------------------------------------------------------------------------
add_library(tiny9_core STATIC
  src/ops.cpp
  src/tokenizer.cpp
  src/bpe_tokenizer.cpp
  src/model.cpp
  src/optimizer.cpp
  src/checkpoint.cpp
  ${TINY9_BACKEND_SOURCES})
target_include_directories(tiny9_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

if(TINY9_ENABLE_CUDA)
  target_compile_definitions(tiny9_core PUBLIC TINY9_HAS_CUDA=1)
  target_compile_options(tiny9_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-gencode=arch=compute_${TINY9_CUDA_ARCHITECTURES},code=sm_${TINY9_CUDA_ARCHITECTURES}>)
  target_include_directories(tiny9_core PRIVATE ${CUDA_INCLUDE_DIRS})
  target_link_libraries(tiny9_core PUBLIC ${CUDA_LIBRARIES})
endif()

if(TINY9_ENABLE_OPENMP)
  find_package(OpenMP REQUIRED)
  target_link_libraries(tiny9_core PUBLIC OpenMP::OpenMP_CXX)
  target_compile_definitions(tiny9_core PUBLIC TINY9_USE_OPENMP=1)
endif()

if(MSVC)
  target_compile_options(tiny9_core PUBLIC /W4 /permissive- /utf-8)
  target_compile_definitions(tiny9_core PUBLIC _CRT_SECURE_NO_WARNINGS)
  if(TINY9_NATIVE_ARCH)
    target_compile_options(tiny9_core PUBLIC /arch:AVX2)
  endif()
else()
  target_compile_options(tiny9_core PUBLIC -Wall -Wextra)
  if(TINY9_NATIVE_ARCH)
    target_compile_options(tiny9_core PUBLIC -march=native)
  endif()
endif()

# ---------------------------------------------------------------------------
# Command-line tool
# ---------------------------------------------------------------------------
add_executable(tiny9 src/main.cpp)
target_link_libraries(tiny9 PRIVATE tiny9_core)

add_executable(tiny9_bpe src/bpe_main.cpp)
target_link_libraries(tiny9_bpe PRIVATE tiny9_core)

add_executable(tiny9_multidata src/multidata_main.cpp)

add_executable(tiny9_multieval src/multieval_main.cpp)
target_link_libraries(tiny9_multieval PRIVATE tiny9_core)

add_executable(tiny9_cuda_bench src/cuda_bench.cpp)
target_link_libraries(tiny9_cuda_bench PRIVATE tiny9_core)

# ---------------------------------------------------------------------------
# Tests (no external dependencies)
# ---------------------------------------------------------------------------
if(TINY9_BUILD_TESTS)
  enable_testing()
  add_executable(tiny9_tests
    tests/test_main.cpp
    tests/test_tensor.cpp
    tests/test_attention.cpp
    tests/test_training.cpp
    tests/test_bpe.cpp)
  target_link_libraries(tiny9_tests PRIVATE tiny9_core)
  target_include_directories(tiny9_tests PRIVATE tests)

  # One CTest entry per group; the test binary filters by name prefix.
  add_test(NAME tensor    COMMAND tiny9_tests tensor_)
  add_test(NAME attention COMMAND tiny9_tests attention_)
  add_test(NAME training  COMMAND tiny9_tests training_)
  add_test(NAME bpe       COMMAND tiny9_tests tokenizer_bpe_)
endif()
