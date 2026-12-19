# =============================================================================
# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on
# =============================================================================

cmake_minimum_required(VERSION 4.3 FATAL_ERROR)

include(../../cmake/rapids_config.cmake)
include(rapids-cmake)
include(rapids-cuda)

rapids_cuda_init_architectures(LIBWHOLEGRAPH)

project(
  LIBWHOLEGRAPH
  VERSION "${RAPIDS_VERSION}"
  LANGUAGES CXX CUDA
)

# Find C++ libraries from RAPIDS wheels in site-packages.
set_property(GLOBAL PROPERTY FIND_LIBRARY_USE_LIB64_PATHS TRUE)

# Check if wholegraph is already available. If so, it is the user's responsibility to ensure that
# the CMake package is also available at build time of Python packages that need libwholegraph.
find_package(wholegraph "${RAPIDS_VERSION}")

if(wholegraph_FOUND)
  return()
endif()

unset(wholegraph_FOUND)

# * Dependencies

SET(BUILD_TESTS OFF)
SET(BUILD_BENCHMARKS OFF)
SET(USE_NCCL_RUNTIME_WHEEL ON)

add_subdirectory(../../cpp/ libwholegraph)

if(USE_NCCL_RUNTIME_WHEEL)
  list(APPEND rpaths "$ORIGIN/../../nvidia/nccl/lib")
endif()

if(WHOLEGRAPH_SCADA_NVRTC)
  # rapids-build-backend has written the wheel's dependencies into pyproject.toml. They include the
  # NVRTC and nvJitLink wheels only with scada_nvrtc=true (dependencies.yaml).
  file(READ "${CMAKE_CURRENT_SOURCE_DIR}/pyproject.toml" _pyproject)
  string(FIND "${_pyproject}" "cuda-toolkit[nvjitlink,nvrtc]" _nvrtc_wheels)
  if(_nvrtc_wheels EQUAL -1 AND NOT "$ENV{RAPIDS_MATRIX_ENTRY}" MATCHES "use_cuda_wheels=false")
    message(FATAL_ERROR "The WHOLEGRAPH_SCADA_NVRTC wheel needs the NVRTC and nvJitLink wheels: "
                        "build it with RAPIDS_MATRIX_ENTRY=\"cuda_suffixed=true;use_cuda_wheels=true;"
                        "scada_nvrtc=true\" or with ci/build_wheel_libwholegraph.sh"
    )
  endif()
  # libnvrtc and libnvJitLink from the CUDA 13 and CUDA 12 wheels, which librtcx loads at run time.
  list(APPEND rpaths "$ORIGIN/../../nvidia/cu13/lib" "$ORIGIN/../../nvidia/cuda_nvrtc/lib"
       "$ORIGIN/../../nvidia/nvjitlink/lib"
  )
endif()


set_property(
  TARGET wholegraph
  PROPERTY INSTALL_RPATH ${rpaths}
  APPEND
)
