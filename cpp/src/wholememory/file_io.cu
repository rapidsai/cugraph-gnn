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
#include "file_io.cuh"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdlib>
#include <string>
#include <vector>

#include "communicator.hpp"
#include "cuda_macros.hpp"
#include "error.hpp"
#include "integer_utils.hpp"
#include "logger.hpp"

#include "scada_utils.cuh"

namespace wholememory {

#ifdef WITH_SCADA_SUPPORT

#if WM_SCADA_OBSERVABILITY_ENABLED

static const char* scada_ingest_path_description(scada_dtype_t dt)
{
  switch (dt) {
    case SCADA_DT_UNKNOWN: return "Thrust device copy into local SCADA span";
    case SCADA_DT_4K:
    case SCADA_DT_2K:
    case SCADA_DT_1K:
    case SCADA_DT_512B: return "kern_write_to_portal (cooperative SCADA blocks)";
    default: return "unspecified";
  }
}

#endif

#endif

static bool IsFileExist(const char* filename, int mode) { return access(filename, mode) == 0; }

static size_t StatFileSize(const char* filename)
{
  auto filesize = static_cast<size_t>(-1);
  struct stat statbuf {};
  if (stat(filename, &statbuf) < 0) { return filesize; }
  filesize = statbuf.st_size;
  return filesize;
}

/* Commented out to fix warning: function "wholememory::StatFileBlockSize" was declared but never referenced 
static size_t StatFileBlockSize(const char* filename)
{
  auto blocksize = static_cast<size_t>(-1);
  struct stat statbuf {};
  if (stat(filename, &statbuf) < 0) { return blocksize; }
  blocksize = statbuf.st_blksize;
  return blocksize;
} */

static size_t get_handle_partial_size(size_t handle_size,
                                      size_t memory_offset,
                                      size_t memory_entry_stride,
                                      size_t entry_size)
{
  handle_size -= memory_offset;
  size_t tail = handle_size % memory_entry_stride;
  if (tail != 0 && tail < entry_size) {
    WHOLEMEMORY_FAIL_NOTHROW(
      "handle_size=%ld, memory_offset=%ld, memory_entry_stride=%ld, entry_size=%ld, tail=%ld is "
      "not 0"
      " or >= entry_size.",
      handle_size,
      memory_offset,
      memory_entry_stride,
      entry_size,
      tail);
  }
  size_t partial_size = 0;
  if (tail != 0) partial_size = entry_size;
  partial_size += (handle_size / memory_entry_stride) * entry_size;
  return partial_size;
}

/*!
 * Read from file list to local span of WholeMemory. File list are binary files, which are
 * considered to be concatenated together. All ranks in WholeMemory will read the files in parallel
 * and load each part into local scada span of each rank.
 * @param local_ptr : Pointer to local span of WholeMemory
 * @param local_size : Local memory size
 * @param local_offset : The offset of local memory in WholeMemory.
 * @param entry_size : The entry size of each data entry.
 * @param memory_entry_stride : The stride of each entry in WholeMemory
 * @param memory_offset : The start offset to place the read data. Should be in range [0,
 * memory_entry_stride)
 * @param file_count : Total file count of the file list
 * @param file_names : File names of the file list.
 * @param file_sizes : Sizes of each file.
 * @param suggested_buffer_size : Suggested buffer size to read.
 * @param wm_rank : WholeMemory rank.
 */
template<typename DataT>
void read_file_list_to_local_span(wholememory_handle_t wholememory_handle,
                                  size_t entry_size,
                                  size_t memory_entry_stride,
                                  size_t memory_offset,
                                  int file_count,
                                  const char** file_names,
                                  const std::vector<size_t>& file_sizes,
                                  size_t suggested_buffer_size,
                                  int wm_rank)
{
  //using ScadaRefType = decltype(ReferScadaStoreType<DataT>());
  using ScadaRefType = ReferScadaStoreType<DataT>;
  using SpanT = typename ScadaRefType::SpanType;
  void* local_ptr = nullptr; //will not be used
  size_t local_size, local_offset;
  WHOLEMEMORY_CHECK(wholememory_get_local_memory(
                    (void**)(&local_ptr), &local_size, &local_offset, wholememory_handle) ==
                      WHOLEMEMORY_SUCCESS);
  SpanT *local_span = static_cast<SpanT *>(wholememory_get_local_span(wholememory_handle));
  size_t buffer_size;
  size_t buffer_entry_count = 1;
  if (suggested_buffer_size < entry_size) {
    buffer_size = entry_size;
  } else {
    buffer_entry_count = suggested_buffer_size / entry_size;
    buffer_size        = buffer_entry_count * entry_size;
  }
  std::vector<DataT> file_read_buffer(buffer_size / sizeof(DataT));
  thrust::device_vector<DataT> device_buffer(buffer_size / sizeof(DataT));

  size_t local_entry_memory_start_index = local_offset / memory_entry_stride;
  size_t local_entry_file_start_index =
    local_entry_memory_start_index - memory_offset / memory_entry_stride;
  size_t local_entry_count   = local_size / memory_entry_stride;
  size_t local_write_ptr_off = memory_offset % memory_entry_stride;
  if (wm_rank == 0) {
    local_entry_count -= memory_offset / memory_entry_stride;
    local_write_ptr_off += (memory_offset / memory_entry_stride) * memory_entry_stride;
  }

  size_t file_entry_offset = 0;
  size_t total_read_bytes  = 0;
  for (int i = 0; i < file_count; i++) {
    size_t file_entry_count = file_sizes[i] / entry_size;
    // already outside reading window
    if (file_entry_offset >= local_entry_file_start_index + local_entry_count) break;
    // in reading window
    if (file_entry_offset + file_entry_count > local_entry_file_start_index) {
      size_t file_read_start_offset = 0;
      FILE* fp                      = fopen(file_names[i], "rb");
      if (fp == nullptr) { WHOLEMEMORY_ERROR("Open file %s for read failed.", file_names[i]); }
      // maybe in window end, remove possible tailing data that don't belong to current rank.
      size_t to_read_file_entry_count = std::min(
        file_entry_count, local_entry_file_start_index + local_entry_count - file_entry_offset);
      // if in window begin, remove possible data that belongs to previous rank and skip disk
      // data.
      if (file_entry_offset < local_entry_file_start_index) {
        size_t skip_entry_count = local_entry_file_start_index - file_entry_offset;

        file_read_start_offset = skip_entry_count * entry_size;

        if (fseeko(fp, file_read_start_offset, SEEK_SET) != 0) {
          WHOLEMEMORY_ERROR(
            "File %s seek to %ld failed.", file_names[i], skip_entry_count * entry_size);
        }
        to_read_file_entry_count -= skip_entry_count;
      }
      // now all data in file_entry_count need to be read.
      size_t bytes_to_read    = to_read_file_entry_count * entry_size;
      size_t left_entry_count = to_read_file_entry_count;
      size_t bytes_read_this_file = 0;
      size_t last_progress_bytes = 0;
      const size_t progress_interval = 1024ULL * 1024 * 1024;  // Report every 1GB
      while (left_entry_count > 0) {
        size_t read_entry_count = std::min(left_entry_count, buffer_entry_count);

        int ret = fread(file_read_buffer.data(), entry_size, read_entry_count, fp);
        if (ret != read_entry_count) {
          WHOLEMEMORY_ERROR(
            "File %s line %d: reading from file %s, read_entry_count=%ld, entry_size=%ld, "
            "returned %d, error=%s\n",
            __FILE__,
            __LINE__,
            file_names[i],
            read_entry_count,
            entry_size,
            ret,
            strerror(errno));
        }
        size_t copy_ele_num = entry_size * read_entry_count / sizeof(DataT);
        thrust::copy(file_read_buffer.begin(), file_read_buffer.begin() + copy_ele_num,
                     device_buffer.begin());
        //WARNING: here we assume the memory_entry_stride is the same as the entry_size
        thrust::copy(thrust::device, device_buffer.begin(), device_buffer.begin() + copy_ele_num,
                     scada::thrust::begin(*local_span) + local_write_ptr_off / sizeof(DataT));
        local_write_ptr_off += read_entry_count * memory_entry_stride;

        left_entry_count -= read_entry_count;
        bytes_read_this_file += read_entry_count * entry_size;
        
        // Progress reporting every 1GB
        if (bytes_read_this_file - last_progress_bytes >= progress_interval) {

#ifdef WITH_SCADA_SUPPORT
#if WM_SCADA_OBSERVABILITY_ENABLED
          WHOLEMEMORY_INFO(
            "Rank=%d Loading %s: %.1f GB / %.1f GB (%.1f%%)",
            wm_rank,
            file_names[i],
            bytes_read_this_file / (1024.0 * 1024 * 1024),
            bytes_to_read / (1024.0 * 1024 * 1024),
            100.0 * bytes_read_this_file / bytes_to_read);
#endif
#endif

          last_progress_bytes = bytes_read_this_file;
        }
      }
      fclose(fp);

#ifdef WITH_SCADA_SUPPORT
#if WM_SCADA_OBSERVABILITY_ENABLED
      WHOLEMEMORY_INFO(
        "Rank=%d done Reading %ld bytes from file %s size=%ld, starting from offset=%ld.",
        wm_rank,
        bytes_to_read,
        file_names[i],
        file_sizes[i],
        file_read_start_offset);
#endif
#endif

      total_read_bytes += bytes_to_read;
    }
    file_entry_offset += file_entry_count;
  }

#ifdef WITH_SCADA_SUPPORT
#if WM_SCADA_OBSERVABILITY_ENABLED
  WHOLEMEMORY_INFO(
    "Rank=%d done reading total %ld bytes from needed files.", wm_rank, total_read_bytes);
#endif
#endif

}

#ifdef WITH_SCADA_SUPPORT

template<typename SCADADataT, typename PortalT, typename DataT>
__global__ void kern_write_to_portal(DataT* device_ptr, size_t device_ele_num,PortalT portal, unsigned slab_id, size_t local_write_ptr_off, size_t copy_ele_num) {
    uint64_t tid = threadIdx.x + blockIdx.x * blockDim.x;
    uint64_t num_dataT_per_block = sizeof(SCADADataT) / sizeof(DataT);
    if (tid < copy_ele_num) {
        SCADADataT write_value = {0};
        uint64_t device_start_index = tid * num_dataT_per_block;
        uint64_t device_end_index = min(device_start_index + num_dataT_per_block, device_ele_num);

        uint64_t c = 0;
        DataT* write_float_ptr = (DataT*)(write_value.vals_);
        for (uint64_t i = device_start_index; i < device_end_index; i++) {
            write_float_ptr[c++] = device_ptr[i];
        }
        auto val = portal->put({tid + local_write_ptr_off / sizeof(SCADADataT), slab_id}, write_value).ok();
    }
}

/*!
 * Read from file list to local span of WholeMemory. File list are binary files, which are
 * considered to be concatenated together. All ranks in WholeMemory will read the files in parallel
 * and load each part into local scada span of each rank.
 * @param local_ptr : Pointer to local span of WholeMemory
 * @param local_size : Local memory size
 * @param local_offset : The offset of local memory in WholeMemory.
 * @param entry_size : The entry size of each data entry.
 * @param memory_entry_stride : The stride of each entry in WholeMemory
 * @param memory_offset : The start offset to place the read data. Should be in range [0,
 * memory_entry_stride)
 * @param file_count : Total file count of the file list
 * @param file_names : File names of the file list.
 * @param file_sizes : Sizes of each file.
 * @param suggested_buffer_size : Suggested buffer size to read.
 * @param wm_rank : WholeMemory rank.
 */
 template<typename SCADADataT>
 void read_file_list_to_local_span_cooperative(wholememory_handle_t wholememory_handle,
                                   size_t entry_size,
                                   size_t memory_entry_stride,
                                   size_t memory_offset,
                                   int file_count,
                                   const char** file_names,
                                   const std::vector<size_t>& file_sizes,
                                   size_t suggested_buffer_size,
                                   int wm_rank)
 {
   //using ScadaRefType = decltype(ReferScadaStoreType<DataT>());
   using ScadaRefType = ReferScadaStoreType<SCADADataT>;
   using SpanT = typename ScadaRefType::SpanType;
   using PortalPtrT = typename ScadaRefType::PortalPtrType;
   void* local_ptr = nullptr; //will not be used
   size_t local_size, local_offset;
   WHOLEMEMORY_CHECK(wholememory_get_local_memory(
    (void**)(&local_ptr), &local_size, &local_offset, wholememory_handle) ==
      WHOLEMEMORY_SUCCESS);

   SpanT *local_span = static_cast<SpanT *>(wholememory_get_local_span(wholememory_handle));
   PortalPtrT local_portal = static_cast<PortalPtrT>(wholememory_get_local_portal(wholememory_handle));
   unsigned slab_id = (wholememory_get_local_sid(wholememory_handle));
   size_t buffer_size;
   size_t buffer_entry_count = 1;
   if (suggested_buffer_size < entry_size) {
     buffer_size = entry_size;
   } else {
     buffer_entry_count = suggested_buffer_size / entry_size;
     buffer_size        = buffer_entry_count * entry_size;
   }
   std::vector<float> file_read_buffer((buffer_size / sizeof(float))+1);
   thrust::device_vector<float> device_buffer((buffer_size / sizeof(float))+1);
 
   size_t local_entry_memory_start_index = local_offset / memory_entry_stride;
   size_t local_entry_file_start_index =
     local_entry_memory_start_index - memory_offset / memory_entry_stride;
   size_t local_entry_count   = local_size / memory_entry_stride;
   size_t local_write_ptr_off = memory_offset % memory_entry_stride;
   if (wm_rank == 0) {
     local_entry_count -= memory_offset / memory_entry_stride;
     local_write_ptr_off += (memory_offset / memory_entry_stride) * memory_entry_stride;
   }
 
   size_t file_entry_offset = 0;
   size_t total_read_bytes  = 0;
   for (int i = 0; i < file_count; i++) {
     size_t file_entry_count = file_sizes[i] / entry_size;
     // already outside reading window
     if (file_entry_offset >= local_entry_file_start_index + local_entry_count) break;
     // in reading window
     if (file_entry_offset + file_entry_count > local_entry_file_start_index) {
       size_t file_read_start_offset = 0;
       FILE* fp                      = fopen(file_names[i], "rb");
       if (fp == nullptr) { WHOLEMEMORY_ERROR("Open file %s for read failed.", file_names[i]); }
       // maybe in window end, remove possible tailing data that don't belong to current rank.
       size_t to_read_file_entry_count = std::min(
         file_entry_count, local_entry_file_start_index + local_entry_count - file_entry_offset);
       // if in window begin, remove possible data that belongs to previous rank and skip disk
       // data.
       if (file_entry_offset < local_entry_file_start_index) {
         size_t skip_entry_count = local_entry_file_start_index - file_entry_offset;
 
         file_read_start_offset = skip_entry_count * entry_size;
 
         if (fseeko(fp, file_read_start_offset, SEEK_SET) != 0) {
           WHOLEMEMORY_ERROR(
             "File %s seek to %ld failed.", file_names[i], skip_entry_count * entry_size);
         }
         to_read_file_entry_count -= skip_entry_count;
       }
       // now all data in file_entry_count need to be read.
       size_t bytes_to_read    = to_read_file_entry_count * entry_size;
       size_t left_entry_count = to_read_file_entry_count;
       size_t bytes_read_this_file = 0;
       size_t last_progress_bytes = 0;
       const size_t progress_interval = 1024ULL * 1024 * 1024;  // Report every 1GB
       while (left_entry_count > 0) {
         size_t read_entry_count = std::min(left_entry_count, buffer_entry_count);
 
         int ret = fread(file_read_buffer.data(), entry_size, read_entry_count, fp);

         if (ret != read_entry_count) {
           WHOLEMEMORY_ERROR(
             "File %s line %d: reading from file %s, read_entry_count=%ld, entry_size=%ld, "
             "returned %d, error=%s\n",
             __FILE__,
             __LINE__,
             file_names[i],
             read_entry_count,
             entry_size,
             ret,
             strerror(errno));
         }
         size_t copy_ele_num = entry_size * read_entry_count / sizeof(float);
         thrust::copy(file_read_buffer.begin(), file_read_buffer.begin() + copy_ele_num,
                      device_buffer.begin());
         // thrust::copy from host to device is synchronous, no need for extra sync
        float* device_ptr = thrust::raw_pointer_cast(device_buffer.data());

         size_t copy_ele_num_scada = entry_size * read_entry_count / sizeof(SCADADataT);
         int num_blocks = (copy_ele_num_scada + 1024 - 1) / 1024;
         kern_write_to_portal<SCADADataT><<<num_blocks, 1024>>>(device_ptr, copy_ele_num, local_portal, slab_id, local_write_ptr_off, copy_ele_num_scada);
         cudaDeviceSynchronize();  // Required: ensures writes complete before next iteration
         local_write_ptr_off += read_entry_count * memory_entry_stride;
 
         left_entry_count -= read_entry_count;
         bytes_read_this_file += read_entry_count * entry_size;
         
         // Progress reporting every 1GB
         if (bytes_read_this_file - last_progress_bytes >= progress_interval) {
#if WM_SCADA_OBSERVABILITY_ENABLED
           WHOLEMEMORY_INFO(
             "Rank=%d Loading %s: %.1f GB / %.1f GB (%.1f%%)",
             wm_rank,
             file_names[i],
             bytes_read_this_file / (1024.0 * 1024 * 1024),
             bytes_to_read / (1024.0 * 1024 * 1024),
             100.0 * bytes_read_this_file / bytes_to_read);
#endif
           last_progress_bytes = bytes_read_this_file;
         }
       }
       fclose(fp);
#if WM_SCADA_OBSERVABILITY_ENABLED
       WHOLEMEMORY_INFO(
         "Rank=%d done Reading %ld bytes from file %s size=%ld, starting from offset=%ld.",
         wm_rank,
         bytes_to_read,
         file_names[i],
         file_sizes[i],
         file_read_start_offset);
#endif
       total_read_bytes += bytes_to_read;
     }
     file_entry_offset += file_entry_count;

   }

#if WM_SCADA_OBSERVABILITY_ENABLED
   WHOLEMEMORY_INFO(
     "Rank=%d done reading total %ld bytes from needed files.", wm_rank, total_read_bytes);
#endif
 
 }
wholememory_error_code_t load_file_to_scada_span(wholememory_handle_t wholememory_handle,
                                                 size_t memory_offset,
                                                 size_t memory_entry_stride,
                                                 size_t entry_size,
                                                 const char** file_names,
                                                 int file_count,
                                                 int round_robin_size) noexcept
{
  /* Commented out "memory_offset < 0" to fix warning:pointless comparison of unsigned integer with zero */
  if (entry_size <= 0 || memory_offset + entry_size > memory_entry_stride) {
    WHOLEMEMORY_ERROR("Invalid input, entry_size=%ld, memory_entry_stride=%ld, memory_offset=%ld",
                      entry_size,
                      memory_entry_stride,
                      memory_offset);
    return WHOLEMEMORY_INVALID_INPUT;
  }
  size_t wm_data_granularity = wholememory_get_data_granularity(wholememory_handle);
  
  scada_dtype_t scada_dtype = wholememory_get_scada_value_dtype(wholememory_handle);

  if (wm_data_granularity % memory_entry_stride != 0) {
    WHOLEMEMORY_ERROR("Invalid input, memory_entry_stride=%ld, but wm_data_granularity=%ld",
                      memory_entry_stride,
                      wm_data_granularity);
    return WHOLEMEMORY_INVALID_INPUT;
  }

  size_t wm_total_size = wholememory_get_total_size(wholememory_handle);
  size_t expected_file_size =
    get_handle_partial_size(wm_total_size, memory_offset, memory_entry_stride, entry_size);

  if (file_count < 0 || file_count >= 65536) {
    WHOLEMEMORY_ERROR("input file count=%d", file_count);
    return WHOLEMEMORY_INVALID_INPUT;
  }
  std::vector<size_t> file_sizes(file_count, 0);

  size_t file_total_size = 0;

  for (int i = 0; i < file_count; i++) {
    if (file_names[i] == nullptr) {
      WHOLEMEMORY_ERROR("input file %d of %d is nullptr.", i, file_count);
      return WHOLEMEMORY_INVALID_INPUT;
    }
    if (!IsFileExist(file_names[i], R_OK)) {
      WHOLEMEMORY_ERROR(
        "input_file[%d] of %d (%s) cannot open for read.", i, file_count, file_names[i]);
      return WHOLEMEMORY_INVALID_INPUT;
    }
    file_sizes[i] = StatFileSize(file_names[i]);
    if (file_sizes[i] == static_cast<size_t>(-1)) {
      WHOLEMEMORY_ERROR(
        "input_file[%d] of %d (%s) stat size failed.", i, file_count, file_names[i]);
      return WHOLEMEMORY_INVALID_INPUT;
    }
    if (file_sizes[i] % entry_size != 0) {
      WHOLEMEMORY_ERROR("input_file[%d] of %d (%s) size=%ld, but entry_size=%ld failed.",
                        i,
                        file_count,
                        file_names[i],
                        file_sizes[i],
                        entry_size);
      return WHOLEMEMORY_INVALID_INPUT;
    }
    file_total_size += file_sizes[i];
  }

  if (file_total_size > expected_file_size) {
    WHOLEMEMORY_ERROR("all %d input file size is %ld, but expected %ld",
                      file_count,
                      file_total_size,
                      expected_file_size);
    return WHOLEMEMORY_INVALID_VALUE;
  }

  try {
    wholememory_comm_t wm_comm;
    WHOLEMEMORY_CHECK(wholememory_get_communicator(&wm_comm, wholememory_handle) ==
                      WHOLEMEMORY_SUCCESS);

    int wm_rank, wm_world_size;
    WHOLEMEMORY_CHECK(wholememory_communicator_get_rank(&wm_rank, wm_comm) == WHOLEMEMORY_SUCCESS);
    WHOLEMEMORY_CHECK(wholememory_communicator_get_size(&wm_world_size, wm_comm) ==
                      WHOLEMEMORY_SUCCESS);
    WM_COMM_CHECK_ALL_SAME(wm_comm, file_count);

    for (int i = 0; i < file_count; i++) {
      WM_COMM_CHECK_ALL_SAME(wm_comm, file_sizes[i]);
    }

    

    int suggested_buffer_size_mb    = 256;  // Larger buffer reduces sync overhead
    const char* buffer_size_env_var = std::getenv("WG_LOAD_BUFFER_SIZE_MB");
    if (buffer_size_env_var != nullptr) {
      try {
        suggested_buffer_size_mb = std::stoi(buffer_size_env_var);
      } catch (const std::invalid_argument& e) {
        suggested_buffer_size_mb = 16;
        WHOLEMEMORY_WARN(
          "Environment variable WG_LOAD_BUFFER_SIZE_MB value %s is not valid, using default %d",
          buffer_size_env_var,
          suggested_buffer_size_mb);
      }
      if (suggested_buffer_size_mb < 1) {
        suggested_buffer_size_mb = 16;
        WHOLEMEMORY_WARN(
          "Environment variable WG_LOAD_BUFFER_SIZE_MB value %s is not valid, using default %d",
          buffer_size_env_var,
          suggested_buffer_size_mb);
      }
    }
    size_t suggested_buffer_size = static_cast<size_t>(suggested_buffer_size_mb) * 1024 * 1024;

    const char* directio_env_var = std::getenv("WG_LOAD_USE_DIRECTIO");
    bool use_direct_io           = false;
    if (directio_env_var != nullptr && directio_env_var[0] == '1' && directio_env_var[1] == '\0') {
      use_direct_io = true;
    }
    if (use_direct_io)
      WHOLEMEMORY_ERROR("DirectIO is not supported for nvme memory type yet.");
      //printf("DirectIO is not supported for nvme memory type yet.\n");
    if (round_robin_size != 0) {
      WHOLEMEMORY_ERROR("Round-robin shard method is not supported for nvme memory type yet.");
      //printf("Round-robin shard method is not supported for nvme memory type yet.\n");
    }
    void (*read_file_list_fn)(wholememory_handle_t,
                              size_t,
                              size_t,
                              size_t,
                              int,
                              const char**,
                              const std::vector<size_t>&,
                              size_t,
                              int) = nullptr;

      switch (scada_dtype) {
        case SCADA_DT_UNKNOWN: {
          switch (wholememory_get_scada_store_dtype(wholememory_handle)) {
            case WHOLEMEMORY_DT_INT: {
              read_file_list_fn = read_file_list_to_local_span<int>;
              break;
            }
            case WHOLEMEMORY_DT_INT64: {
              read_file_list_fn = read_file_list_to_local_span<int64_t>;
              break;
            }
            case WHOLEMEMORY_DT_FLOAT: {
              read_file_list_fn = read_file_list_to_local_span<float>;
              break;
            }
            case WHOLEMEMORY_DT_DOUBLE: {
              read_file_list_fn = read_file_list_to_local_span<double>;
              break;
            }
            default:{
              WHOLEMEMORY_ERROR("Unsupported dtype");
            }
          }
          break;
        }
        case SCADA_DT_4K: {
          read_file_list_fn = read_file_list_to_local_span_cooperative<value_4K_type>;
          break;
        }
        case SCADA_DT_2K: {
          read_file_list_fn = read_file_list_to_local_span_cooperative<value_2K_type>;
          break;
        }
        case SCADA_DT_1K: {
          read_file_list_fn = read_file_list_to_local_span_cooperative<value_1K_type>;
          break;
        }
        case SCADA_DT_512B: {
          read_file_list_fn = read_file_list_to_local_span_cooperative<value_512B_type>;
          break;
        }
        default:{
          WHOLEMEMORY_ERROR("Unsupported scada dtype");
        }
      }

#if WM_SCADA_OBSERVABILITY_ENABLED
    WHOLEMEMORY_INFO(
      "[SCADA ingest] rank %d/%d: starting load into SCADA store | path=%s (scada_dtype=%d) | "
      "files=%d total_input_bytes=%zu expected_logical_bytes=%zu | "
      "entry_size=%zu stride=%zu memory_offset=%zu wm_granularity=%zu wm_total_size=%zu | "
      "load_buffer_bytes=%zu | first_file=%s",
      wm_rank,
      wm_world_size,
      scada_ingest_path_description(scada_dtype),
      static_cast<int>(scada_dtype),
      file_count,
      file_total_size,
      expected_file_size,
      entry_size,
      memory_entry_stride,
      memory_offset,
      wm_data_granularity,
      wm_total_size,
      suggested_buffer_size,
      file_count > 0 ? file_names[0] : "(none)");
#endif

    read_file_list_fn(wholememory_handle,
                      entry_size,
                      memory_entry_stride,
                      memory_offset,
                      file_count,
                      file_names,
                      file_sizes,
                      suggested_buffer_size,
                      wm_rank);

    wm_comm->barrier();

#if WM_SCADA_OBSERVABILITY_ENABLED
    WHOLEMEMORY_INFO(
      "[SCADA ingest] rank %d/%d: finished load into SCADA store and passed world barrier "
      "(all ranks completed local ingest for this load).",
      wm_rank,
      wm_world_size);
#endif
  } 
  catch (wholememory::logic_error& wle) {
    WHOLEMEMORY_ERROR("Logic error: %s", wle.what());
    return WHOLEMEMORY_LOGIC_ERROR;
  } catch (wholememory::cuda_error& wce) {
    WHOLEMEMORY_ERROR("CUDA error: %s", wce.what());
    return WHOLEMEMORY_CUDA_ERROR;
  } catch (const std::exception& e) {
    WHOLEMEMORY_ERROR("std::exception caught at file %s, line %d: %s", __FILE__, __LINE__, e.what());
    return WHOLEMEMORY_UNKNOW_ERROR;
  } catch (...) {
    WHOLEMEMORY_ERROR("Unknown non-std exception caught at file %s, line %d", __FILE__, __LINE__);
    return WHOLEMEMORY_UNKNOW_ERROR;
  }

  return WHOLEMEMORY_SUCCESS;
}

#endif


} //namespace wholememory
