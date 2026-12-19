/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: LicenseRef-NvidiaProprietary
 *
 * NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
 * property and proprietary rights in and to this material, related
 * documentation and any modifications thereto. Any use, reproduction,
 * disclosure or distribution of this material and related documentation
 * without an express license agreement from NVIDIA CORPORATION or
 * its affiliates is strictly prohibited.
 */
#pragma once

// Run-time (NVRTC) compilation of the SCADA kernels in a WHOLEGRAPH_SCADA_NVRTC=1 build, with
// librtcx. The headers they are compiled from are embedded into the library. Environment:
//   WHOLEGRAPH_SCADA_NVRTC_CACHE_DIR=<dir>  cubins and unpacked headers
//                                           (default /tmp/wholegraph_scada_nvrtc_<uid>)

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cuda/std/version>

#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>

struct value_4K_type;  // scada_utils.cuh
struct value_2K_type;
struct value_1K_type;
struct value_512B_type;

namespace wholememory_ops::scada_nvrtc {

// Returns the kernel named by name_expression, compiled from scada_gather_scatter_fun.cuh followed
// by declarations for the current device; or nullptr and a message in *error.
CUfunction get_kernel(const std::string& declarations,
                      const std::string& name_expression,
                      std::string* error);

// How T is spelled in the NVRTC source.
template <typename T>
std::string type_name()
{
  if constexpr (std::is_same_v<T, float>) {
    return "float";
  } else if constexpr (std::is_same_v<T, double>) {
    return "double";
  } else if constexpr (std::is_same_v<T, __half>) {
    return "__half";
  } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    return "__nv_bfloat16";
  } else if constexpr (std::is_integral_v<T> && std::is_signed_v<T>) {
    if constexpr (sizeof(T) == 1) return "signed char";
    if constexpr (sizeof(T) == 2) return "short";
    if constexpr (sizeof(T) == 4) return "int";
    if constexpr (sizeof(T) == 8) return "long long";
  } else if constexpr (std::is_same_v<T, value_4K_type>) {
    return "value_4K_type";
  } else if constexpr (std::is_same_v<T, value_2K_type>) {
    return "value_2K_type";
  } else if constexpr (std::is_same_v<T, value_1K_type>) {
    return "value_1K_type";
  } else if constexpr (std::is_same_v<T, value_512B_type>) {
    return "value_512B_type";
  } else {
    static_assert(!sizeof(T*), "type has no NVRTC spelling");
  }
}

// Declares NvrtcPage_ (ValueT) and NvrtcPortal_ for the NVRTC source; PortalT is the library's own
// portal type with these parameters. The compilation fails if NVRTC uses a different CCCL than the
// library, or SCADA headers that lay the portal or its span out differently.
template <typename ValueT, typename PortalT>
std::string portal_declarations(std::size_t cl_size, int auto_batch_buffers)
{
  using SpanT = typename PortalT::span;
  using std::to_string;
  return "using NvrtcPage_ = " + type_name<ValueT>() +
         ";\nusing NvrtcPortal_ = scada::swap::portal<NvrtcPage_, " + to_string(cl_size) +
         ", scada::device_type::cuda, gdakis::thread_scope_device, " +
         to_string(auto_batch_buffers) +
         ">;\nstatic_assert(CCCL_VERSION == " + to_string(CCCL_VERSION) +
         ", \"NVRTC uses a different CCCL than the library\");\n" +
         "static_assert(sizeof(NvrtcPortal_) == " + to_string(sizeof(PortalT)) +
         " && alignof(NvrtcPortal_) == " + to_string(alignof(PortalT)) +
         " && sizeof(NvrtcPortal_::span) == " + to_string(sizeof(SpanT)) +
         " && alignof(NvrtcPortal_::span) == " + to_string(alignof(SpanT)) +
         ", \"NVRTC lays out the SCADA portal differently than the library\");\n";
}

// For tests.
struct stats_snapshot {
  uint64_t compiles    = 0;
  uint64_t disk_hits   = 0;
  uint64_t memory_hits = 0;
};
stats_snapshot stats();

}  // namespace wholememory_ops::scada_nvrtc
