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
#include "scada_gather_scatter_fun.cuh"

#include <wholememory/wholememory.h>

#include "logger.hpp"
#include "wholememory_ops/register.hpp"

namespace wholememory_ops {

template <typename EmbeddingT, typename OutputT>
void scada_cooperative_gather_floating_int32_temp_func(wholememory_span_ref_t embedding_span_ref,
                                           wholememory_matrix_description_t embedding_desc,
                                           void* indices,
                                           int64_t indice_count,
                                           void* output,
                                           wholememory_matrix_description_t output_desc,
                                           cudaStream_t stream,
                                           int gather_sms,
                                           scada_dtype_t scada_dtype)
{
  if(scada_dtype == SCADA_DT_4K){
    scada_cooperative_gather_temp_func<EmbeddingT, int32_t, OutputT, value_4K_type>(embedding_span_ref,
                                                        embedding_desc,
                                                        indices,
                                                        indice_count,
                                                        output,
                                                        output_desc,
                                                        stream,
                                                        gather_sms,
                                                        scada_dtype);
  }
  else if(scada_dtype == SCADA_DT_2K){
    scada_cooperative_gather_temp_func<EmbeddingT, int32_t, OutputT, value_2K_type>(embedding_span_ref,
                                                        embedding_desc,
                                                        indices,
                                                        indice_count,
                                                        output,
                                                        output_desc,
                                                        stream,
                                                        gather_sms,
                                                        scada_dtype);
  }
  else if(scada_dtype == SCADA_DT_1K){
    scada_cooperative_gather_temp_func<EmbeddingT, int32_t, OutputT, value_1K_type>(embedding_span_ref,
                                                        embedding_desc,
                                                        indices,
                                                        indice_count,
                                                        output,
                                                        output_desc,
                                                        stream,
                                                        gather_sms,
                                                        scada_dtype);
  }
  else if(scada_dtype == SCADA_DT_512B){
    scada_cooperative_gather_temp_func<EmbeddingT, int32_t, OutputT, value_512B_type>(embedding_span_ref,
                                                        embedding_desc,
                                                        indices,
                                                        indice_count,
                                                        output,
                                                        output_desc,
                                                        stream,
                                                        gather_sms,
                                                        scada_dtype);
  }
  else{
    WHOLEMEMORY_ERROR("scada_dtype is not supported");
    return;
  }
}

REGISTER_DISPATCH_TWO_TYPES(ScadaCooperativeGatherFuncFloatingInt32,
                            scada_cooperative_gather_floating_int32_temp_func,
                            HALF_FLOAT_DOUBLE,
                            HALF_FLOAT_DOUBLE)

wholememory_error_code_t scada_cooperative_gather_floating_int32_func(
  wholememory_span_ref_t embedding_span_ref,
  wholememory_matrix_description_t embedding_desc,
  void* indices,
  wholememory_array_description_t indices_desc,
  void* output,
  wholememory_matrix_description_t output_desc,
  cudaStream_t stream,
  int gather_sms,
  scada_dtype_t scada_dtype)
{
  try {
    WHOLEMEMORY_CHECK(wholememory_dtype_is_floating_number(embedding_desc.dtype));
    WHOLEMEMORY_CHECK(wholememory_dtype_is_floating_number(output_desc.dtype));
    WHOLEMEMORY_CHECK(indices_desc.dtype == WHOLEMEMORY_DT_INT);
    DISPATCH_TWO_TYPES(
      embedding_desc.dtype,
      output_desc.dtype,
      ScadaCooperativeGatherFuncFloatingInt32,
      embedding_span_ref,
      embedding_desc,
      static_cast<char*>(indices) +
        indices_desc.storage_offset * wholememory_dtype_get_element_size(indices_desc.dtype),
      indices_desc.size,
      output,
      output_desc,
      stream,
      gather_sms,
      scada_dtype);
  } catch (const wholememory::cuda_error& wle) {
    WHOLEMEMORY_ERROR("gather CUDA LOGIC Error %s\n", wle.what());
    return WHOLEMEMORY_LOGIC_ERROR;
  } catch (const wholememory::logic_error& le) {
    WHOLEMEMORY_ERROR("gather CUDA LOGIC Error %s\n", le.what());
    return WHOLEMEMORY_LOGIC_ERROR;
  } catch (...) {
    return WHOLEMEMORY_LOGIC_ERROR;
  }
  return WHOLEMEMORY_SUCCESS;
}

}  // namespace wholememory_ops
#endif
