# =============================================================================
# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2018-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on
# =============================================================================

cmake_minimum_required(VERSION 4.3 FATAL_ERROR)

include(../cmake/rapids_config.cmake)
include(rapids-cmake)
include(rapids-cpm)
include(rapids-cuda)
include(rapids-export)
include(rapids-find)

rapids_cuda_init_architectures(WHOLEGRAPH)

project(
  WHOLEGRAPH
  VERSION "${RAPIDS_VERSION}"
  LANGUAGES CXX CUDA
)

# Find CMake packages provided by installed wheels.
find_package(Python COMPONENTS Interpreter)
if(Python_FOUND)
  include(${rapids-cmake-dir}/cython-core/find_prefix_paths.cmake)
  rapids_cython_find_prefix_paths("${Python_EXECUTABLE}" wheel_prefix_paths)
  set_property(GLOBAL PROPERTY FIND_LIBRARY_USE_LIB64_PATHS TRUE)
  list(PREPEND CMAKE_PREFIX_PATH ${wheel_prefix_paths})
endif()

# Write the version header
rapids_cmake_write_version_file(include/wholegraph/version_config.hpp)

# ##################################################################################################
# * User Options  ------------------------------------------------------------
option(BUILD_SHARED_LIBS "Build libwholegraph shared libraries" ON)
option(CMAKE_CUDA_LINEINFO
       "Enable the -lineinfo option for nvcc (useful for cuda-memcheck / profiler" OFF
)
option(BUILD_TESTS "Configure CMake to build tests" ON)
option(BUILD_WITH_NVSHMEM "Enable nvshmem integration" OFF)
option(WHOLEGRAPH_EXCLUDE_NVSHMEM_FROM_ALL "Exclude nvshmem targets from wholeGraph's 'all' target"
       ON
)
option(BUILD_BENCHMARKS "Configure CMake to build benchmark" ON)
option(USE_NCCL_RUNTIME_WHEEL "Use the NCCL wheel at runtime instead of the system library" OFF)

option(BUILD_WITH_SCADA "Enable SCADA integration" OFF)
option(BUILD_WITH_SCADA_WITH_LIB "Enable SCADA integration with pre-installed lib" OFF)
# Defaults to the environment variable, which also reaches the Python package builds.
option(
  WHOLEGRAPH_SCADA_NVRTC
  "Compile the SCADA kernels at run time with NVRTC instead of ahead of time"
  "$ENV{WHOLEGRAPH_SCADA_NVRTC}"
)
option(WHOLEGRAPH_SCADA_BUILD_NVRTC_TEST "Build the standalone test of the NVRTC SCADA kernels" OFF)
option(WHOLEGRAPH_ENABLE_SCADA_OBSERVABILITY
       "Enable SCADA init/ingest logs and sampled SCADA gather/scatter perf metrics" OFF
)

# ##################################################################################################
# * Set options based on user defined one  -----------------------------------

# ##################################################################################################
# * Base rapids options ------------------------------------------------------ default build type
#   rapids_cmake_build_type(Release)
rapids_cmake_build_type(RelWithDebInfo)

# CUDA runtime
rapids_cuda_init_runtime(USE_STATIC ON)

message("CMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}")

if(DETECT_CONDA_ENV)
  rapids_cmake_support_conda_env(conda_env MODIFY_PREFIX_PATH)
  if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT AND DEFINED ENV{CONDA_PREFIX})
    message(STATUS "No CMAKE_INSTALL_PREFIX argument detected, setting to: $ENV{CONDA_PREFIX}")
    set(CMAKE_INSTALL_PREFIX "$ENV{CONDA_PREFIX}")
  endif()
endif()

# ##################################################################################################
# * compiler options -----------------------------------------------------------

# Disable CMake's automatic module scanning for C++ files. This project doesn't use C++20 modules,
# and the scanning can cause issues for some versions of 'sccache'.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

# * find CUDAToolkit package
# * determine GPU architectures
# * enable the CMake CUDA language
# * set other CUDA compilation flags
rapids_find_package(
  CUDAToolkit REQUIRED
  BUILD_EXPORT_SET wholegraph-exports
  INSTALL_EXPORT_SET wholegraph-exports
)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(WHOLEGRAPH_CXX_FLAGS "")
set(WHOLEGRAPH_CUDA_FLAGS "")

if(CMAKE_COMPILER_IS_GNUCXX)
  list(APPEND WHOLEGRAPH_CXX_FLAGS -Werror -Wno-error=deprecated-declarations)
endif(CMAKE_COMPILER_IS_GNUCXX)

message("-- Building for GPU_ARCHS = ${CMAKE_CUDA_ARCHITECTURES}")

# Enable device code compression to reduce binary sizes
include(${rapids-cmake-dir}/cuda/enable_fatbin_compression.cmake)
rapids_cuda_enable_fatbin_compression(VARIABLE WHOLEGRAPH_CUDA_FLAGS TUNE_FOR rapids)

# Option to enable line info in CUDA device compilation to allow introspection when profiling /
# memchecking
if(CMAKE_CUDA_LINEINFO)
  list(APPEND WHOLEGRAPH_CUDA_FLAGS -lineinfo)
endif()

# Debug options
if(CMAKE_BUILD_TYPE MATCHES Debug)
  message(STATUS "Building with debugging flags")
  list(APPEND WHOLEGRAPH_CUDA_FLAGS -G -Xcompiler=-rdynamic)
endif()

# ##################################################################################################
# * find CPM based dependencies  -----------------------------------------------

rapids_cpm_init()

include(./cmake/thirdparty/get_rmm.cmake)
include(./cmake/thirdparty/get_raft.cmake)
include(./cmake/thirdparty/get_nccl.cmake)
if(BUILD_WITH_NVSHMEM)
  include(./cmake/thirdparty/get_nvshmem.cmake)
endif()

# ##################################################################################################
# SCADA Package installation
# ##################################################################################################

# Prefer an installed SCADA package, then fetch the client from GitHub via CPM.

if(BUILD_WITH_SCADA)

    # Conda compiler sysroots do not necessarily search the host's Linux UAPI
    # headers. SCADA needs linux/udmabuf.h both for its configure-time check and
    # while compiling, but adding all of /usr/include breaks CCCL's include_next
    # handling for standard C/C++ headers. Copy only the required header into an
    # isolated build-tree include directory instead.
    find_path(SCADA_UDMABUF_INCLUDE_DIR
        NAMES linux/udmabuf.h
        PATHS /usr/include
        NO_DEFAULT_PATH
        NO_CMAKE_FIND_ROOT_PATH)
    if(NOT SCADA_UDMABUF_INCLUDE_DIR)
        message(FATAL_ERROR
            "SCADA requires linux/udmabuf.h; install the Linux UAPI headers for this host")
    endif()
    set(SCADA_LINUX_INCLUDE_DIR "${CMAKE_BINARY_DIR}/_scada_linux_include")
    file(MAKE_DIRECTORY "${SCADA_LINUX_INCLUDE_DIR}/linux")
    file(COPY_FILE
        "${SCADA_UDMABUF_INCLUDE_DIR}/linux/udmabuf.h"
        "${SCADA_LINUX_INCLUDE_DIR}/linux/udmabuf.h"
        ONLY_IF_DIFFERENT)
    include_directories(BEFORE SYSTEM "${SCADA_LINUX_INCLUDE_DIR}")
    set(CMAKE_REQUIRED_INCLUDES "${SCADA_LINUX_INCLUDE_DIR}")
    unset(UDMABUF_HEADER CACHE)
          
    # When building in conda, psa-result's find_path(CCCL_INCLUDE_DIR) only looks in
    # /usr/local/cuda and /usr. Set CCCL_INCLUDE_DIR so the patched psa-result skips find_path.
    if(DEFINED ENV{CONDA_PREFIX})
        set(_cccl_candidate "$ENV{CONDA_PREFIX}/include/rapids")
        if(EXISTS "${_cccl_candidate}/cuda/std/version")
            set(CCCL_INCLUDE_DIR "${_cccl_candidate}" CACHE PATH "CCCL include directory (e.g. conda rapids)")
            message(STATUS "Using CCCL from conda: ${CCCL_INCLUDE_DIR}")
        endif()
        unset(_cccl_candidate)
    endif()

    find_package(scada-swap 0.6.0 CONFIG QUIET)
    if(NOT TARGET SCADA::swap)
      CPMAddPackage(
       NAME scada-client
       GIT_REPOSITORY https://github.com/NVIDIA/scada-client.git
       GIT_TAG v0.6.1
       OPTIONS "SCADA_CLIENT_BUILD_TESTS OFF"
    )           
    endif()

    if(NOT TARGET SCADA::swap)
      message(FATAL_ERROR "SCADA 0.6.1 client did not provide SCADA::swap")
    endif()
    set(SCADA_SWAP_TARGET SCADA::swap)
             
    # Compile with the selected target's headers. For NVRTC, merge the SCADA header
    # namespaces from that same target and its dependencies into the embedding tree.
    if(WHOLEGRAPH_SCADA_NVRTC)
      include(./cmake/scada_nvrtc_headers.cmake)
      wholegraph_prepare_scada_nvrtc_headers(
        ${SCADA_SWAP_TARGET} WHOLEGRAPH_SCADA_NVRTC_SCADA_INCLUDE_DIR
      )
    endif()

endif()


# ##################################################################################################
# SCADA Package installation END
# ##################################################################################################

if(BUILD_WITH_SCADA)
	file(
	  GLOB
	  WHOLEGRAPH_SOURCES
	  "src/*.cpp"
	  "src/*.cu"
	  "src/wholememory/*.cpp"
	  "src/wholememory/*.cu"
	  "src/wholememory_ops/*.cpp"
	  "src/wholememory_ops/*.cu"
	  "src/wholememory_ops/functions/*.cu"
	  "src/wholegraph_ops/*.cpp"
	  "src/wholegraph_ops/*.cu"
	  "src/graph_ops/*.cu"
	  "src/graph_ops/*.cpp"
	)
else()
	file(
	  GLOB
	  WHOLEGRAPH_SOURCES
	  "src/*.cpp"
	  "src/wholememory/*.cpp"
	  "src/wholememory_ops/*.cpp"
	  "src/wholememory_ops/*.cu"
	  "src/wholememory_ops/functions/*.cu"
	  "src/wholegraph_ops/*.cpp"
	  "src/wholegraph_ops/*.cu"
	  "src/graph_ops/*.cu"
	  "src/graph_ops/*.cpp"
	)
endif()

add_library(wholegraph)
add_library(wholegraph::wholegraph ALIAS wholegraph)

target_sources(wholegraph PRIVATE ${WHOLEGRAPH_SOURCES})

if(BUILD_WITH_SCADA)
	if(WHOLEGRAPH_ENABLE_SCADA_OBSERVABILITY)
		target_compile_definitions(wholegraph PRIVATE WHOLEGRAPH_ENABLE_SCADA_OBSERVABILITY)
	endif()
endif()

set_target_properties(
  wholegraph
  PROPERTIES BUILD_RPATH "\$ORIGIN"
             INSTALL_RPATH "\$ORIGIN"
             # set target compile options
             CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON
             CUDA_STANDARD 20
             CUDA_STANDARD_REQUIRED ON
             POSITION_INDEPENDENT_CODE ON
             INTERFACE_POSITION_INDEPENDENT_CODE ON
)

target_compile_options(
  wholegraph PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${WHOLEGRAPH_CXX_FLAGS}>"
                     "$<$<COMPILE_LANGUAGE:CUDA>:${WHOLEGRAPH_CUDA_FLAGS}>"
)

# ##################################################################################################
# * include paths --------------------------------------------------------------

set(WHOLEGRAPH_INCLUDE_DIR
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    CACHE STRING "Path to wholegraph include directory"
)

target_include_directories(
  wholegraph
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src"
  PUBLIC "$<BUILD_INTERFACE:${NCCL_INCLUDE_DIR}>" "$<BUILD_INTERFACE:${WHOLEGRAPH_INCLUDE_DIR}>"
         "$<INSTALL_INTERFACE:include>"
)

# ##################################################################################################
# * link libraries -------------------------------------------------------------

if(BUILD_WITH_SCADA)
target_link_libraries(
  wholegraph
  PUBLIC CUDA::cuda_driver CUDA::cudart_static raft::raft
  PRIVATE ${SCADA_SWAP_TARGET}
  PRIVATE NCCL::NCCL rmm::rmm
)

else()
target_link_libraries(
  wholegraph
  PUBLIC CUDA::cuda_driver CUDA::cudart_static raft::raft
  PRIVATE NCCL::NCCL rmm::rmm
) 
endif()


# ##################################################################################################
# * run-time (NVRTC) compilation of the SCADA kernels ---------------------------------------------
if(BUILD_WITH_SCADA)
if(WHOLEGRAPH_SCADA_NVRTC)
  if(NOT TARGET CUDA::nvrtc OR NOT TARGET CUDA::nvJitLink)
    message(FATAL_ERROR "WHOLEGRAPH_SCADA_NVRTC needs NVRTC and nvJitLink from the CUDA toolkit")
  endif()
  if(NOT WHOLEGRAPH_SCADA_NVRTC_SCADA_INCLUDE_DIR)
    message(FATAL_ERROR "WHOLEGRAPH_SCADA_NVRTC needs the system SCADA headers")
  endif()
  # SCADA headers that compile with NVRTC fence their host-only parts with __CUDACC_RTC__.
  set(_scada_portal_rtc_fences "")
  if(EXISTS "${WHOLEGRAPH_SCADA_NVRTC_SCADA_INCLUDE_DIR}/scada/swap/portal")
    file(
      STRINGS "${WHOLEGRAPH_SCADA_NVRTC_SCADA_INCLUDE_DIR}/scada/swap/portal"
      _scada_portal_rtc_fences
      REGEX "__CUDACC_RTC__"
      LIMIT_COUNT 1
    )
  endif()
  if(NOT _scada_portal_rtc_fences)
    message(FATAL_ERROR "WHOLEGRAPH_SCADA_NVRTC needs SCADA headers that compile with NVRTC")
  endif()

  include(./cmake/thirdparty/get_rtcx.cmake)
  enable_language(ASM)

  # Everything NVRTC compiles the kernels from is embedded into the library, so it sees exactly the
  # headers the library is compiled with: these, SCADA's, the library's CCCL (RAPIDS ships its own),
  # and the CUDA toolkit headers NVRTC does not provide.
  rtcx_add_embed(wholegraph_nvrtc_embed)
  rtcx_embed_includes(
    wholegraph_nvrtc_embed
    SOURCE_DIRECTORY
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    DEST_DIRECTORY
    wholegraph/src
    FILES
    scada_utils.cuh
    wholememory_ops/functions/gather_scatter_func.cuh
    wholememory_ops/functions/scada_gather_scatter_fun.cuh
    INCLUDE_DIRECTORIES
    wholegraph/src
  )
  rtcx_embed_includes(
    wholegraph_nvrtc_embed
    SOURCE_DIRECTORY
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    DEST_DIRECTORY
    wholegraph/include
    FILES
    wholememory/tensor_description.h
    INCLUDE_DIRECTORIES
    wholegraph/include
  )
  foreach(_dir scada gdakis psa)
    file(REAL_PATH "${WHOLEGRAPH_SCADA_NVRTC_SCADA_INCLUDE_DIR}/${_dir}" _scada_dir)
    rtcx_embed_includes(
      wholegraph_nvrtc_embed SOURCE_DIRECTORY "${_scada_dir}" DEST_DIRECTORY scada/${_dir}
      INCLUDE_DIRECTORIES scada
    )
  endforeach()
  get_target_property(_cccl_include_dirs CCCL::libcudacxx INTERFACE_INCLUDE_DIRECTORIES)
  # A CCCL built from source wraps its directories in $<BUILD_INTERFACE:...>.
  list(TRANSFORM _cccl_include_dirs REPLACE "^\\$<BUILD_INTERFACE:(.*)>$" "\\1")
  list(FILTER _cccl_include_dirs EXCLUDE REGEX "^\\$<|-NOTFOUND$")
  foreach(_dir IN LISTS _cccl_include_dirs)
    cmake_path(GET _dir FILENAME _name)
    rtcx_embed_includes(
      wholegraph_nvrtc_embed SOURCE_DIRECTORY "${_dir}" DEST_DIRECTORY cccl/${_name}
      INCLUDE_DIRECTORIES cccl/${_name}
    )
  endforeach()
  foreach(_dir IN LISTS CUDAToolkit_INCLUDE_DIRS)
    if(EXISTS "${_dir}/cooperative_groups.h")
      file(
        GLOB _cuda_headers
        RELATIVE "${_dir}"
        "${_dir}/cooperative_groups.h" "${_dir}/cuda_awbarrier*.h" "${_dir}/cuda_bf16.h*"
        "${_dir}/cuda_fp16.h*" "${_dir}/cuda_pipeline*.h"
      )
      file(
        GLOB_RECURSE _cuda_cg_headers
        RELATIVE "${_dir}"
        "${_dir}/cooperative_groups/*"
      )
      rtcx_embed_includes(
        wholegraph_nvrtc_embed SOURCE_DIRECTORY "${_dir}" DEST_DIRECTORY cuda FILES
        ${_cuda_headers} ${_cuda_cg_headers} INCLUDE_DIRECTORIES cuda
      )
      break()
    endif()
  endforeach()
  rtcx_embed(
    wholegraph_nvrtc_embed COMPRESSION zstd OUTPUT_DIRECTORY
    "${CMAKE_CURRENT_BINARY_DIR}/nvrtc_embed"
  )

  target_sources(
    wholegraph PRIVATE src/scada_nvrtc/scada_nvrtc.cpp
                       "${wholegraph_nvrtc_embed_SOURCE_DIR}/wholegraph_nvrtc_embed.s"
  )
  add_dependencies(wholegraph wholegraph_nvrtc_embed)
  target_include_directories(wholegraph PRIVATE "${wholegraph_nvrtc_embed_INCLUDE_DIRS}")
  target_link_libraries(wholegraph PRIVATE rtcx::rtcx $<BUILD_LOCAL_INTERFACE:xxhash>)
  target_compile_definitions(wholegraph PRIVATE WHOLEGRAPH_SCADA_NVRTC)
endif()

if(WHOLEGRAPH_SCADA_BUILD_NVRTC_TEST)
  if(NOT WHOLEGRAPH_SCADA_NVRTC)
    message(FATAL_ERROR "WHOLEGRAPH_SCADA_BUILD_NVRTC_TEST needs a WHOLEGRAPH_SCADA_NVRTC build")
  endif()
  add_executable(SCADA_NVRTC_COOP_GATHER_TEST tests/scada_nvrtc/scada_nvrtc_coop_gather_test.cu)
  target_include_directories(
    SCADA_NVRTC_COOP_GATHER_TEST PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src"
                                         "${CMAKE_CURRENT_SOURCE_DIR}/src/wholememory_ops"
  )
  target_link_libraries(
    SCADA_NVRTC_COOP_GATHER_TEST PRIVATE wholegraph ${SCADA_SWAP_TARGET} CUDA::cuda_driver
  )
  set_target_properties(
    SCADA_NVRTC_COOP_GATHER_TEST
    PROPERTIES CUDA_STANDARD 20
               CUDA_STANDARD_REQUIRED ON
               CXX_STANDARD 20
               CXX_STANDARD_REQUIRED ON
  )
  target_compile_options(
    SCADA_NVRTC_COOP_GATHER_TEST PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:--expt-extended-lambda>"
                                         "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>"
  )
endif()
endif()

if(CUDAToolkit_VERSION VERSION_GREATER "12.3")
  # Link the NVML library if CUDA version is greater than 12.3
  target_link_libraries(wholegraph PRIVATE CUDA::nvml)
endif()

if (BUILD_WITH_SCADA)
  target_compile_definitions(wholegraph PRIVATE WITH_SCADA_SUPPORT)
endif()

if(BUILD_WITH_NVSHMEM)

  file(GLOB_RECURSE NVSHMEM_SOURCE_FILES "src/wholememory_ops/functions/nvshmem*.cu")
  set_source_files_properties(${NVSHMEM_SOURCE_FILES} PROPERTIES COMPILE_FLAGS "-rdc=true")
  target_compile_definitions(wholegraph PRIVATE WITH_NVSHMEM_SUPPORT)
  target_link_libraries(wholegraph PRIVATE nvshmem::nvshmem_host nvshmem::nvshmem_device)
endif()

# optionally build tests
if(BUILD_TESTS AND CMAKE_PROJECT_NAME STREQUAL PROJECT_NAME)
  include(${rapids-cmake-dir}/cpm/gtest.cmake)
  rapids_cpm_gtest(BUILD_STATIC)
  include(CTest) # calls enable_testing()

  add_subdirectory(tests)
endif()

if(BUILD_WITH_NVSHMEM)
  get_target_property(NVSHMEM_BINARY_DIR nvshmem BINARY_DIR)
  add_library(nvshmem_wholememory_bootstrap SHARED)
  target_sources(
    nvshmem_wholememory_bootstrap PRIVATE src/nvshmem_plugins/nvshmem_wholememory_bootstrap.cpp
  )
  target_link_libraries(nvshmem_wholememory_bootstrap PRIVATE wholegraph nvshmem::nvshmem_host)
  target_include_directories(
    nvshmem_wholememory_bootstrap
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${NVSHMEM_BINARY_DIR}/include/modules/common
            ${NVSHMEM_BINARY_DIR}/include/modules/bootstrap
  )

endif()

# optionally build benchmark
if(BUILD_BENCHMARKS AND CMAKE_PROJECT_NAME STREQUAL PROJECT_NAME)
  add_subdirectory(bench)
endif()

# ##################################################################################################
# * install targets ----------------------------------------------------------

set(doc_string [=[
]=]
)
set(code_string [=[
]=]
)

set(WHOLEGRAPH_PUBLIC_HEADERS
    wholememory/device_reference.cuh
    wholememory/embedding.h
    wholememory/env_func_ptrs.h
    wholememory/global_reference.h
    wholememory/tensor_description.h
    wholememory/wholememory.h
    wholememory/wholememory_tensor.h
    wholememory/wholememory_op.h
    wholememory/wholegraph_op.h
    wholememory/graph_op.h
)

foreach(file IN LISTS WHOLEGRAPH_PUBLIC_HEADERS)
  cmake_path(GET file PARENT_PATH file_out_)
  string(JOIN "/" out_path "include" ${file_out_})
  install(FILES "${WHOLEGRAPH_INCLUDE_DIR}/${file}" DESTINATION "${out_path}")
endforeach()

rapids_cmake_install_lib_dir(lib_dir)

set(PROGRAM_PERMISSIONS_DEFAULT OWNER_WRITE OWNER_READ OWNER_EXECUTE GROUP_READ GROUP_EXECUTE
                                WORLD_READ WORLD_EXECUTE
)

set(WHOLEGRAPH_INSTALL_LIBS wholegraph)
if(BUILD_WITH_NVSHMEM)
  list(APPEND WHOLEGRAPH_INSTALL_LIBS nvshmem_wholememory_bootstrap nvshmem_host)
endif()

install(
  TARGETS ${WHOLEGRAPH_INSTALL_LIBS}
  DESTINATION ${lib_dir}
  PERMISSIONS ${PROGRAM_PERMISSIONS_DEFAULT}
  EXPORT wholegraph-exports
)

rapids_export(
  INSTALL wholegraph
  EXPORT_SET wholegraph-exports
  GLOBAL_TARGETS wholegraph
  NAMESPACE wholegraph::
  DOCUMENTATION doc_string
  FINAL_CODE_BLOCK code_string
)

# build export targets
rapids_export(
  BUILD wholegraph
  EXPORT_SET wholegraph-exports
  GLOBAL_TARGETS wholegraph
  NAMESPACE wholegraph::
  DOCUMENTATION doc_string
  FINAL_CODE_BLOCK code_string
)

# ##################################################################################################
# * make documentation --------------------------------------------------------- requires doxygen
#   and graphviz to be installed from build directory, run make doxygen

# ##################################################################################################
# * doxygen docs -------------------------------------------------------------

find_package(Doxygen 1.18.0)
if(Doxygen_FOUND)
  add_custom_command(
    OUTPUT WHOLEGRAPH_DOXYGEN
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    COMMAND doxygen Doxyfile
    VERBATIM
  )

  add_custom_target(doxygen DEPENDS WHOLEGRAPH_DOXYGEN)
endif()
