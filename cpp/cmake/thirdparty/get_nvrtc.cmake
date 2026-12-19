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
