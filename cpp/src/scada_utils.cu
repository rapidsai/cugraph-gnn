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

#ifdef WITH_SCADA_SUPPORT

#include "scada_utils.cuh"
#include "cuda_macros.hpp"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/stat.h>

namespace {

std::atomic<uint64_t> g_scada_portals_created{0};

#if WM_SCADA_OBSERVABILITY_ENABLED
int scada_rank_from_env()
{
  auto parse_env_int = [](const char* name) -> int {
    const char* env_value = std::getenv(name);
    if (env_value == nullptr || env_value[0] == '\0') return -1;
    char* end_ptr = nullptr;
    long parsed   = std::strtol(env_value, &end_ptr, 10);
    if (end_ptr == env_value || *end_ptr != '\0') return -1;
    return static_cast<int>(parsed);
  };
  int rank = parse_env_int("RANK");
  if (rank != -1) return rank;
  return parse_env_int("LOCAL_RANK");
}
#endif

uint64_t note_scada_portal_created()
{
  return g_scada_portals_created.fetch_add(1, std::memory_order_relaxed) + 1;
}

struct scada_portal_count_summary {
  ~scada_portal_count_summary()
  {
#if WM_SCADA_OBSERVABILITY_ENABLED
    std::printf("[SCADA end_of_run_summary][rank=%d][portals] portals_created=%llu\n",
                scada_rank_from_env(),
                static_cast<unsigned long long>(
                  g_scada_portals_created.load(std::memory_order_relaxed)));
    std::fflush(stdout);
#endif
  }
};

scada_portal_count_summary g_scada_portal_count_summary;

/**
 * Get the SCADA socket path based on CUDA_VISIBLE_DEVICES.
 * The SCADA server creates sockets named "scadad.swap.gpu{GPU_ID}.sock".
 * 
 * Search order for socket:
 * 1. SCADA_SOCKET_DIR environment variable (if set)
 * 2. /var/run/scada/ (system default, if socket exists there)
 * 3. Current working directory (fallback for backward compatibility)
 * 
 * If CUDA_VISIBLE_DEVICES is not set or empty, defaults to GPU 0.
 */
std::string get_scada_socket_path() {
  const char* cuda_devices = std::getenv("CUDA_VISIBLE_DEVICES");
  std::string gpu_id = "0";  // Default to GPU 0
  
  if (cuda_devices != nullptr && cuda_devices[0] != '\0') {
    // Extract the first GPU ID (handles comma-separated list like "0,1,2")
    std::string devices(cuda_devices);
    size_t comma_pos = devices.find(',');
    if (comma_pos != std::string::npos) {
      gpu_id = devices.substr(0, comma_pos);
    } else {
      gpu_id = devices;
    }
  }
  
  std::string socket_name = "scadad.swap.gpu" + gpu_id + ".sock";
  
  // Check for SCADA_SOCKET_DIR environment variable first
  const char* socket_dir = std::getenv("SCADA_SOCKET_DIR");
  if (socket_dir != nullptr && socket_dir[0] != '\0') {
    return std::string(socket_dir) + "/" + socket_name;
  }
  
  // Check if socket exists in /var/run/scada/ (system default)
  std::string system_socket_path = "/var/run/scada/" + socket_name;
  struct stat buffer;
  if (stat(system_socket_path.c_str(), &buffer) == 0) {
    return system_socket_path;
  }
  
  // Fall back to current working directory (backward compatibility)
  return socket_name;
}


/**
 * Get the SCADA socket path for the Nth GPU in CUDA_VISIBLE_DEVICES.
 * The SCADA server creates sockets named "scadad.swap.gpu{GPU_ID}.sock".
 *
 * Search order for socket:
 * 1. SCADA_SOCKET_DIR environment variable (if set)
 * 2. /var/run/scada/ (system default, if socket exists there)
 * 3. Current working directory (fallback for backward compatibility)
 *
 * If CUDA_VISIBLE_DEVICES is not set or empty, defaults to GPU 0.
 * SCADA_GPU_INDEX can be set to select the Nth GPU from CUDA_VISIBLE_DEVICES (0-indexed).
 */
std::string get_scada_socket_path_multi(int N) {
  const char* cuda_devices = std::getenv("CUDA_VISIBLE_DEVICES");
  std::string gpu_id = "0";  // Default to GPU 0

  // Clamp N to non-negative
  int gpu_index = (N < 0) ? 0 : N;

  if (cuda_devices != nullptr && cuda_devices[0] != '\0') {
    // Extract the Nth GPU ID from comma-separated list (e.g., "0,1,2")
    std::string devices(cuda_devices);
    size_t start_pos = 0;
    int current_index = 0;

    while (current_index < gpu_index) {
      size_t comma_pos = devices.find(',', start_pos);
      if (comma_pos == std::string::npos) {
        // Requested index beyond available GPUs, use last GPU
        break;
      }
      start_pos = comma_pos + 1;
      current_index++;
    }

    size_t end_pos = devices.find(',', start_pos);
    if (end_pos != std::string::npos) {
      gpu_id = devices.substr(start_pos, end_pos - start_pos);
    } else {
      gpu_id = devices.substr(start_pos);
    }
  }
 
  std::string socket_name = "scadad.swap.gpu" + gpu_id + ".sock";

  // Check for SCADA_SOCKET_DIR environment variable first
  const char* socket_dir = std::getenv("SCADA_SOCKET_DIR");
  if (socket_dir != nullptr && socket_dir[0] != '\0') {
    return std::string(socket_dir) + "/" + socket_name;
  }

 
  // Check if socket exists in /var/run/scada/ (system default)
  std::string system_socket_path = "/var/run/scada/" + socket_name;
  struct stat buffer;
  if (stat(system_socket_path.c_str(), &buffer) == 0) {
    return system_socket_path;
  }
 
  // Fall back to current working directory (backward compatibility)
  return socket_name;
}


std::string get_scada_socket_path_wrapper(int N) {
  if(N == -1){
    std::string socket_path = get_scada_socket_path();
#if WM_SCADA_OBSERVABILITY_ENABLED
    printf("socket_path: %s\n", socket_path.c_str());
#endif
    return socket_path;
  } else {
    std::string socket_path = get_scada_socket_path_multi(N);
#if WM_SCADA_OBSERVABILITY_ENABLED
    printf("gpu_process_id: %d, socket_path: %s\n", N, socket_path.c_str());
#endif
    return socket_path;
  }
}

template <typename StoreT>
StoreT build_scada_store_with_log(int gpu_process_id)
{
  std::string socket_path = get_scada_socket_path_wrapper(gpu_process_id);
#if WM_SCADA_OBSERVABILITY_ENABLED
  std::printf(
    "[SCADA init] building store: gpu_process_id=%d socket=%s\n", gpu_process_id, socket_path.c_str());
  std::fflush(stdout);
#endif
  StoreT store = scada::swap::store<scada::io::socket::domain::local>::build(socket_path);
#if WM_SCADA_OBSERVABILITY_ENABLED
  std::printf("[SCADA init] store build completed.\n");
  std::fflush(stdout);
#endif
  return store;
}

template <typename ValueT, typename StoreT>
auto build_scada_slab_with_log(StoreT& store, size_t elems_num)
{
#if WM_SCADA_OBSERVABILITY_ENABLED
  std::printf("[SCADA init] allocating slab: elements=%zu element_size=%zu bytes=%zu\n",
              elems_num,
              sizeof(ValueT),
              elems_num * sizeof(ValueT));
  std::fflush(stdout);
#endif
  auto slab = store.ok().template alloc<ValueT>(elems_num);
#if WM_SCADA_OBSERVABILITY_ENABLED
  std::printf("[SCADA init] slab allocation completed.\n");
  std::fflush(stdout);
#endif
  return slab;
}

template <typename ValueT, std::size_t CacheLineSize, typename StoreT>
auto build_scada_portal_with_log(StoreT& store)
{
#if WM_SCADA_OBSERVABILITY_ENABLED
  std::printf(
    "[SCADA init] building portal: queue_size=%zu num_cls=%zu cache_line=%zu "
    "auto_batch_buffers=%zu\n",
    static_cast<size_t>(scada_queue_size),
    static_cast<size_t>(scada_num_cls),
    CacheLineSize,
    static_cast<size_t>(scada_num_auto_batch_buffers));
  std::fflush(stdout);
#endif
  auto portal = scada::swap::portal<ValueT,
                                    CacheLineSize,
                                    scada::device_type::cuda,
                                    gdakis::thread_scope_device,
                                    scada_num_auto_batch_buffers>::build(
    store.ok(), scada_queue_size, scada_num_cls);
  const uint64_t portals_created = note_scada_portal_created();
#if WM_SCADA_OBSERVABILITY_ENABLED
  std::printf("[SCADA init][rank=%d] portal build completed. portals_created=%llu\n",
              scada_rank_from_env(),
              static_cast<unsigned long long>(portals_created));
  std::fflush(stdout);
#endif
  return portal;
}

template <typename PortalT, typename SlabT>
auto build_scada_span_with_log(PortalT& portal, SlabT& slab)
{
#if WM_SCADA_OBSERVABILITY_ENABLED
  std::printf("[SCADA init] creating span from portal+slab.\n");
  std::fflush(stdout);
#endif
  auto span = portal.ok().make_span(slab.ok());
#if WM_SCADA_OBSERVABILITY_ENABLED
  std::printf("[SCADA init] span creation completed.\n");
  std::fflush(stdout);
#endif
  return span;
}

}  // namespace

uint64_t get_scada_portals_created()
{
  return g_scada_portals_created.load(std::memory_order_relaxed);
}

template <typename STORET, typename SLABT, typename PORTALT, typename SPANT, typename PortalPtrType, typename VALUET>
scada_nvme_store<STORET, SLABT, PORTALT, SPANT, PortalPtrType, VALUET>::scada_nvme_store(size_t elems_num, int gpu_process_id)
    : local_store_{build_scada_store_with_log<STORET>(gpu_process_id)},
      local_slab_{build_scada_slab_with_log<VALUET>(local_store_, elems_num)},
      local_portal_{build_scada_portal_with_log<VALUET, cl_size>(local_store_)},
      local_span_{build_scada_span_with_log(local_portal_, local_slab_)}
{
#if WM_SCADA_OBSERVABILITY_ENABLED
  std::printf("[SCADA init] store+slab+portal+span are ready.\n");
  std::fflush(stdout);
#endif
}

template <typename STORET, typename SLABT, typename PORTALT, typename SPANT, typename PortalPtrType, typename VALUET>
SPANT* scada_nvme_store<STORET, SLABT, PORTALT, SPANT, PortalPtrType, VALUET>::get_span()
{
  return &local_span_;
}

template <typename STORET, typename SLABT, typename PORTALT, typename SPANT, typename PortalPtrType, typename VALUET>
PortalPtrType scada_nvme_store<STORET, SLABT, PORTALT, SPANT, PortalPtrType, VALUET>::get_portal()
{
  return local_portal_.ok().get();
}

template <typename STORET, typename SLABT, typename PORTALT, typename SPANT, typename PortalPtrType, typename VALUET>
unsigned scada_nvme_store<STORET, SLABT, PORTALT, SPANT, PortalPtrType, VALUET>::get_sid()
{
  unsigned sid = local_slab_.ok().id();
  return sid;
}


using STypeInt        = ReferScadaStoreType<int>;
using SStoreTypeInt   = typename STypeInt::StoreType;
using SStorePortalInt = typename STypeInt::PortalType;
using SStorePortalPtrInt = typename STypeInt::PortalPtrType;
using SStoreSpanInt   = typename STypeInt::SpanType;
using SStoreSlabInt   = typename STypeInt::SlabType;
template class scada_nvme_store<SStoreTypeInt, SStoreSlabInt, SStorePortalInt, SStoreSpanInt, SStorePortalPtrInt, int>;

using STypeInt64        = ReferScadaStoreType<int64_t>;
using SStoreTypeInt64   = typename STypeInt64::StoreType;
using SStorePortalInt64 = typename STypeInt64::PortalType;
using SStorePortalPtrInt64 = typename STypeInt64::PortalPtrType;
using SStoreSpanInt64   = typename STypeInt64::SpanType;
using SStoreSlabInt64   = typename STypeInt64::SlabType;
template class scada_nvme_store<SStoreTypeInt64, SStoreSlabInt64, SStorePortalInt64, SStoreSpanInt64, SStorePortalPtrInt64, int64_t>;

using STypeFloat        = ReferScadaStoreType<float>;
using SStoreTypeFloat   = typename STypeFloat::StoreType;
using SStorePortalFloat = typename STypeFloat::PortalType;
using SStorePortalPtrFloat = typename STypeFloat::PortalPtrType;
using SStoreSpanFloat   = typename STypeFloat::SpanType;
using SStoreSlabFloat   = typename STypeFloat::SlabType;
template class scada_nvme_store<SStoreTypeFloat, SStoreSlabFloat, SStorePortalFloat, SStoreSpanFloat, SStorePortalPtrFloat, float>;

using STypeDouble        = ReferScadaStoreType<double>;
using SStoreTypeDouble   = typename STypeDouble::StoreType;
using SStorePortalDouble = typename STypeDouble::PortalType;
using SStorePortalPtrDouble = typename STypeDouble::PortalPtrType;
using SStoreSpanDouble   = typename STypeDouble::SpanType;
using SStoreSlabDouble   = typename STypeDouble::SlabType;
template class scada_nvme_store<SStoreTypeDouble, SStoreSlabDouble, SStorePortalDouble, SStoreSpanDouble, SStorePortalPtrDouble, double>;

using STypeValue4K        = ReferScadaStoreType<value_4K_type>;
using SStoreTypeValue4K   = typename STypeValue4K::StoreType;
using SStorePortalValue4K = typename STypeValue4K::PortalType;
using SStoreSpanValue4K   = typename STypeValue4K::SpanType;
using SStoreSlabValue4K   = typename STypeValue4K::SlabType;
using SStorePortalPtrValue4K = typename STypeValue4K::PortalPtrType;
template class scada_nvme_store<SStoreTypeValue4K, SStoreSlabValue4K, SStorePortalValue4K, SStoreSpanValue4K, SStorePortalPtrValue4K, value_4K_type>;

using STypeValue2K        = ReferScadaStoreType<value_2K_type>;
using SStoreTypeValue2K   = typename STypeValue2K::StoreType;
using SStorePortalValue2K = typename STypeValue2K::PortalType;
using SStoreSpanValue2K   = typename STypeValue2K::SpanType;
using SStoreSlabValue2K   = typename STypeValue2K::SlabType;
using SStorePortalPtrValue2K = typename STypeValue2K::PortalPtrType;
template class scada_nvme_store<SStoreTypeValue2K, SStoreSlabValue2K, SStorePortalValue2K, SStoreSpanValue2K, SStorePortalPtrValue2K, value_2K_type>;

using STypeValue1K        = ReferScadaStoreType<value_1K_type>;
using SStoreTypeValue1K   = typename STypeValue1K::StoreType;
using SStorePortalValue1K = typename STypeValue1K::PortalType;
using SStoreSpanValue1K   = typename STypeValue1K::SpanType;
using SStoreSlabValue1K   = typename STypeValue1K::SlabType;
using SStorePortalPtrValue1K = typename STypeValue1K::PortalPtrType;
template class scada_nvme_store<SStoreTypeValue1K, SStoreSlabValue1K, SStorePortalValue1K, SStoreSpanValue1K, SStorePortalPtrValue1K, value_1K_type>;

using STypeValue512B        = ReferScadaStoreType<value_512B_type>;
using SStoreTypeValue512B   = typename STypeValue512B::StoreType;
using SStorePortalValue512B = typename STypeValue512B::PortalType;
using SStoreSpanValue512B   = typename STypeValue512B::SpanType;
using SStoreSlabValue512B   = typename STypeValue512B::SlabType;
using SStorePortalPtrValue512B = typename STypeValue512B::PortalPtrType;
template class scada_nvme_store<SStoreTypeValue512B, SStoreSlabValue512B, SStorePortalValue512B, SStoreSpanValue512B, SStorePortalPtrValue512B, value_512B_type>;

#endif

