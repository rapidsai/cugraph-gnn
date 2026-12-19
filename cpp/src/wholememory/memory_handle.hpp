/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <wholememory/wholememory.h>

#include <cuda_runtime_api.h>

#include "communicator.hpp"

namespace wholememory {

class wholememory_impl;

}

struct wholememory_handle_ {
  int handle_id;
  wholememory::wholememory_impl* impl = nullptr;
  ~wholememory_handle_();
};

namespace wholememory {

void set_rmm_enabled(bool enabled) noexcept;

bool is_rmm_enabled() noexcept;

wholememory_error_code_t create_wholememory(wholememory_handle_t* wholememory_handle_ptr,
                                            size_t total_size,
                                            wholememory_comm_t comm,
                                            wholememory_memory_type_t memory_type,
                                            wholememory_memory_location_t memory_location,
                                            size_t data_granularity,
                                            size_t* rank_entry_partition = nullptr,
					    wholememory_dtype_t dtype = WHOLEMEMORY_DT_UNKNOWN,
                                            bool cooperative = false,
                                            int gpu_process_id = -1) noexcept; /* SCADA */

wholememory_error_code_t destroy_wholememory_with_comm_locked(
  wholememory_handle_t wholememory_handle) noexcept;

wholememory_error_code_t destroy_wholememory(wholememory_handle_t wholememory_handle) noexcept;

wholememory_error_code_t get_communicator_from_handle(
  wholememory_comm_t* comm, wholememory_handle_t wholememory_handle) noexcept;

wholememory_error_code_t get_local_communicator_from_handle(
  wholememory_comm_t* comm, wholememory_handle_t wholememory_handle) noexcept;

wholememory_error_code_t get_cross_communicator_from_handle(
  wholememory_comm_t* comm, wholememory_handle_t wholememory_handle) noexcept;

wholememory_memory_type_t get_memory_type(wholememory_handle_t wholememory_handle) noexcept;

wholememory_memory_location_t get_memory_location(wholememory_handle_t wholememory_handle) noexcept;

size_t get_total_size(wholememory_handle_t wholememory_handle) noexcept;

size_t get_data_granularity(wholememory_handle_t wholememory_handle) noexcept;

/* SCADA Function Definitions */

#ifdef WITH_SCADA_SUPPORT
wholememory_dtype_t get_scada_store_dtype(wholememory_handle_t wholememory_handle) noexcept;

void* get_local_span(wholememory_handle_t wholememory_handle) noexcept;

void* get_local_portal(wholememory_handle_t wholememory_handle) noexcept;

unsigned get_local_sid(wholememory_handle_t wholememory_handle) noexcept;

scada_dtype_t get_scada_dtype(wholememory_handle_t wholememory_handle) noexcept;
#endif


wholememory_error_code_t get_local_memory_from_handle(
  void** local_ptr,
  size_t* local_size,
  size_t* local_offset,
  wholememory_handle_t wholememory_handle) noexcept;

wholememory_error_code_t get_local_node_memory_from_handle(
  void** local_ptr,
  size_t* local_size,
  size_t* local_offset,
  wholememory_handle_t wholememory_handle) noexcept;

wholememory_error_code_t get_rank_memory_from_handle(
  void** rank_memory_ptr,
  size_t* rank_memory_size,
  size_t* rank_memory_offset,
  int rank,
  wholememory_handle_t wholememory_handle) noexcept;

wholememory_error_code_t get_local_size_from_handle(
  size_t* size, wholememory_handle_t wholememory_handle) noexcept;

wholememory_error_code_t get_local_offset_from_handle(
  size_t* offset, wholememory_handle_t wholememory_handle) noexcept;

wholememory_error_code_t get_global_pointer_from_handle(
  void** global_ptr, wholememory_handle_t wholememory_handle) noexcept;

wholememory_error_code_t get_global_reference_from_handle(
  wholememory_gref_t* wholememory_gref, wholememory_handle_t wholememory_handle) noexcept;

wholememory_error_code_t equal_partition_plan(size_t* entry_per_rank,
                                              size_t total_entry_count,
                                              int world_size) noexcept;

wholememory_error_code_t get_rank_partition_sizes_from_handle(
  size_t* rank_sizes, wholememory_handle_t wholememory_handle) noexcept;

wholememory_error_code_t get_rank_partition_offsets_from_handle(
  size_t* rank_offsets, wholememory_handle_t wholememory_handle) noexcept;

wholememory_distributed_backend_t get_distributed_backend_t(
  wholememory_handle_t wholememory_handle) noexcept;

#ifdef WITH_NVSHMEM_SUPPORT

wholememory_error_code_t get_nvshmem_reference_frome_handle(
  wholememory_nvshmem_ref_t* wholememory_nvshmem_ref,
  wholememory_handle_t wholememory_handle) noexcept;
#endif

}  // namespace wholememory
