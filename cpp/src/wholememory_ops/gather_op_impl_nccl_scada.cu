/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2024, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifdef WITH_SCADA_SUPPORT
#include <cuda_runtime_api.h>

#include <wholememory/env_func_ptrs.h>
#include <wholememory/wholememory.h>

#include "cuda_macros.hpp"
#include "logger.hpp"
#include "wholememory/communicator.hpp"
#include "wholememory/memory_handle.hpp"
#include "wholememory_ops/functions/bucket_ids_func.h"
#include "wholememory_ops/functions/exchange_embeddings_nccl_func.h"
#include "wholememory_ops/functions/exchange_ids_nccl_func.h"
#include "wholememory_ops/functions/gather_scatter_func.h"
#include "wholememory_ops/gather_op_impl.h"
#include "wholememory_ops/temp_memory_handle.hpp"
#include "wholememory_ops/thrust_allocator.hpp"

namespace wholememory_ops {

wholememory_error_code_t wholememory_gather_nccl_scada(wholememory_handle_t wholememory_handle,
                                                 wholememory_matrix_description_t wholememory_desc,
                                                 void* indices,
                                                 wholememory_array_description_t indice_desc,
                                                 void* output,
                                                 wholememory_matrix_description_t output_desc,
                                                 wholememory_env_func_t* p_env_fns,
                                                 cudaStream_t stream,
                                                 int gather_sms)
{
  try {
    if (wholememory_desc.storage_offset < 0 ||
        wholememory_desc.storage_offset + wholememory_desc.sizes[1] > wholememory_desc.stride) {
      return WHOLEMEMORY_INVALID_INPUT;
    }

    WHOLEMEMORY_CHECK(wholememory_get_memory_location(wholememory_handle) == WHOLEMEMORY_ML_NVME);
    WHOLEMEMORY_CHECK(wholememory_get_memory_type(wholememory_handle) ==
                      WHOLEMEMORY_MT_DISTRIBUTED);

    wm_thrust_allocator thrust_allocator(p_env_fns);

    size_t element_size         = wholememory_dtype_get_element_size(wholememory_desc.dtype);
    size_t embedding_entry_size = element_size * wholememory_desc.stride;

    wholememory_comm_t wm_comm;
    WHOLEMEMORY_RETURN_ON_FAIL(wholememory_get_communicator(&wm_comm, wholememory_handle));

    int world_size;
    WHOLEMEMORY_RETURN_ON_FAIL(wholememory_communicator_get_size(&world_size, wm_comm));

    temp_memory_handle host_rank_id_count(p_env_fns), host_recv_rank_id_count(p_env_fns);
    int64_t* host_rank_id_count_ptr =
      static_cast<int64_t*>(host_rank_id_count.host_malloc(world_size, WHOLEMEMORY_DT_INT64));
    int64_t* host_recv_rank_id_count_ptr =
      static_cast<int64_t*>(host_recv_rank_id_count.host_malloc(world_size, WHOLEMEMORY_DT_INT64));

    temp_memory_handle dev_recv_indice_buffer(p_env_fns);
    temp_memory_handle dev_raw_indice(p_env_fns);
    int64_t* dev_raw_indice_ptr =
      static_cast<int64_t*>(dev_raw_indice.device_malloc(indice_desc.size, WHOLEMEMORY_DT_INT64));

    int64_t total_recv_count = 0;

    temp_memory_handle dev_embedding_entry_offsets_handle(p_env_fns);
    size_t* dev_embedding_entry_offsets_ptr = static_cast<size_t*>(
      dev_embedding_entry_offsets_handle.device_malloc(world_size + 1, WHOLEMEMORY_DT_INT64));
    temp_memory_handle host_embedding_entry_offsets_handle(p_env_fns);
    size_t* host_embedding_entry_offsets_ptr = static_cast<size_t*>(
      host_embedding_entry_offsets_handle.host_malloc(world_size + 1, WHOLEMEMORY_DT_INT64));

    WHOLEMEMORY_RETURN_ON_FAIL(
      wholememory_get_rank_partition_offsets(host_embedding_entry_offsets_ptr, wholememory_handle));
    for (int i = 0; i < world_size + 1; i++) {
      size_t offset = host_embedding_entry_offsets_ptr[i];
      WHOLEMEMORY_EXPECTS_NOTHROW(
        offset % embedding_entry_size == 0,
        "embedding memory offset of rank%d=%ld is not multiple of embedding_entry_size=%ldx%ld",
        i,
        offset,
        element_size,
        wholememory_desc.stride);
      host_embedding_entry_offsets_ptr[i] /= embedding_entry_size;
    }

    WM_CUDA_CHECK(cudaMemcpyAsync(dev_embedding_entry_offsets_ptr,
                                  host_embedding_entry_offsets_ptr,
                                  (world_size + 1) * sizeof(size_t),
                                  cudaMemcpyHostToDevice,
                                  stream));
    {
      WHOLEMEMORY_RETURN_ON_FAIL(bucket_and_exchange_ids_func(indices,
                                                              indice_desc,
                                                              host_recv_rank_id_count_ptr,
                                                              host_rank_id_count_ptr,
                                                              &dev_recv_indice_buffer,
                                                              dev_raw_indice_ptr,
                                                              dev_embedding_entry_offsets_ptr,
                                                              wm_comm,
                                                              &thrust_allocator,
                                                              p_env_fns,
                                                              stream));
    }
    // Local Gather
    for (int i = 0; i < world_size; i++) {
      total_recv_count += host_recv_rank_id_count_ptr[i];
    }
    size_t local_mem_offset, local_mem_size;
    temp_memory_handle dev_local_gather_buffer(p_env_fns);
    temp_memory_handle dev_embedding_recv_buffer(p_env_fns);
    void* dev_local_gather_buffer_ptr = dev_local_gather_buffer.device_malloc(
      wholememory_desc.sizes[1] * total_recv_count, output_desc.dtype);
    void* dev_embedding_recv_buffer_ptr = dev_embedding_recv_buffer.device_malloc(
      wholememory_desc.sizes[1] * indice_desc.size, output_desc.dtype);
    void* local_fake_ptr = nullptr;
    WHOLEMEMORY_RETURN_ON_FAIL(wholememory_get_local_memory(
      &local_fake_ptr, &local_mem_size, &local_mem_offset, wholememory_handle));
    local_fake_ptr = static_cast<char*>(local_fake_ptr) - local_mem_offset;
    wholememory_gref_t local_fake_gref =
      wholememory_create_continuous_global_reference(local_fake_ptr);

    void* local_span_ptr = wholememory_get_local_span(wholememory_handle);
    void* local_portal_ptr = wholememory_get_local_portal(wholememory_handle);
    unsigned local_sid = wholememory_get_local_sid(wholememory_handle);

    WHOLEMEMORY_CHECK(
      local_mem_offset % wholememory_dtype_get_element_size(wholememory_desc.dtype) == 0);

    wholememory_span_ref_t span_ref{
      .span_pointer = local_span_ptr,
      .ele_offset   = local_mem_offset / wholememory_dtype_get_element_size(wholememory_desc.dtype),
      .dtype        = wholememory_desc.dtype,
      .portal_pointer = local_portal_ptr,
      .sid = local_sid
    };

    int64_t local_buffer_size[2] = {total_recv_count, wholememory_desc.sizes[1]};
    wholememory_matrix_description_t local_gather_buffer_desc = wholememory_create_matrix_desc(
      local_buffer_size, wholememory_desc.sizes[1], 0, output_desc.dtype);
    auto dev_recv_indice_desc =
      wholememory_create_array_desc(total_recv_count, 0, indice_desc.dtype);

      scada_dtype_t scada_dtype = wholememory_get_scada_value_dtype(wholememory_handle);


      {
        if(scada_dtype == SCADA_DT_UNKNOWN){
          WHOLEMEMORY_RETURN_ON_FAIL(scada_gather_func(span_ref,
                                                      wholememory_desc,
                                                      dev_recv_indice_buffer.pointer(),
                                                      dev_recv_indice_desc,
                                                      dev_local_gather_buffer_ptr,
                                                      local_gather_buffer_desc,
                                                      stream,
                                                      gather_sms));
        }
        else{
          WHOLEMEMORY_RETURN_ON_FAIL(scada_cooperative_gather_func(span_ref,
            wholememory_desc,
            dev_recv_indice_buffer.pointer(),
            dev_recv_indice_desc,
            dev_local_gather_buffer_ptr,
            local_gather_buffer_desc,
            stream,
            gather_sms,
            scada_dtype));
        }
      }

    // AllToAllV for embeddings
    size_t embedding_size =
      wholememory_desc.sizes[1] * wholememory_dtype_get_element_size(output_desc.dtype);
    {
      WHOLEMEMORY_RETURN_ON_FAIL(exchange_embeddings_nccl_func(dev_local_gather_buffer_ptr,
                                                               host_recv_rank_id_count_ptr,
                                                               host_rank_id_count_ptr,
                                                               dev_embedding_recv_buffer_ptr,
                                                               embedding_size,
                                                               wm_comm,
                                                               stream));
    }
    // Local reorder
    int64_t total_need_indice_count = 0;
    for (int i = 0; i < world_size; i++) {
      total_need_indice_count += host_rank_id_count_ptr[i];
    }
    wholememory_gref_t output_gref = wholememory_create_continuous_global_reference(output);
    wholememory_matrix_description_t local_recv_buffer_desc =
      wholememory_create_matrix_desc(output_desc.sizes, output_desc.sizes[1], 0, output_desc.dtype);
    local_recv_buffer_desc.sizes[0] = total_need_indice_count;
    auto raw_indice_desc =
      wholememory_create_array_desc(total_need_indice_count, 0, WHOLEMEMORY_DT_INT64);
    {
      WHOLEMEMORY_RETURN_ON_FAIL(scatter_func(dev_embedding_recv_buffer_ptr,
                                              local_recv_buffer_desc,
                                              dev_raw_indice_ptr,
                                              raw_indice_desc,
                                              output_gref,
                                              output_desc,
                                              stream));
    }
    WM_CUDA_CHECK(cudaGetLastError());
    // WM_CUDA_CHECK(cudaStreamSynchronize(stream));
  } catch (wholememory::cuda_error& wce) {
    WHOLEMEMORY_ERROR("CUDA logic Error %s\n", wce.what());
    return WHOLEMEMORY_CUDA_ERROR;
  } catch (wholememory::logic_error& wle) {
    WHOLEMEMORY_ERROR("LOGIC Error %s\n", wle.what());
    return WHOLEMEMORY_LOGIC_ERROR;
  } catch (...) {
    return WHOLEMEMORY_UNKNOW_ERROR;
  }

  return WHOLEMEMORY_SUCCESS;
}

}  // namespace wholememory_ops
#endif
