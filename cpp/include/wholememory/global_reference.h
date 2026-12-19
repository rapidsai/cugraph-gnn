/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2024, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "wholememory/tensor_description.h" /* SCADA */
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Global reference of a WholeMemory object
 *
 * A global reference is for Continuous or Chunked WholeMemory Type, in these types, each rank can
 * directly access all memory from all ranks. The global reference is used to do this direct access.
 */
struct wholememory_gref_t {
  void* pointer; /*!< pointer to data for CONTINUOUS WholeMemory or pointer to data pointer array
                    for CHUNKED WholeMemory */
  size_t*
    rank_memory_offsets; /*!< memory offset of each rank, and the length must be world_size+1 */
  int world_size;
  size_t
    stride; /*!< must be 0 for CONTINUOUS WholeMemory or memory size in byte for each pointer */
  bool same_chunk; /*!< if true, rank can be got by offset/stride */
};

/**
 * @brief Create global reference for continuous memory
 * @param ptr : pointer to the memory
 * @return : wholememory_gref_t
 */
wholememory_gref_t wholememory_create_continuous_global_reference(void* ptr);

struct wholememory_nvshmem_ref_t {
  void* pointer;
  size_t* rank_memory_offsets;
  size_t stride;
  int world_rank;
  int world_size;
  bool same_chunk;
};

/* SCADA */
struct wholememory_span_ref_t {
  void* span_pointer;
  size_t ele_offset;
  wholememory_dtype_t dtype;
  void* portal_pointer;
  unsigned sid;
};


#ifdef __cplusplus
}
#endif
