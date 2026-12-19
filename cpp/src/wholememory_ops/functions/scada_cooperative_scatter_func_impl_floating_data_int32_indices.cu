/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: LicenseRef-NvidiaProprietary
 */

#ifdef WITH_SCADA_SUPPORT

#include "scada_gather_scatter_fun.cuh"

#include <wholememory/wholememory.h>

#include "logger.hpp"
#include "wholememory_ops/register.hpp"

namespace wholememory_ops {

template <typename InputT, typename EmbeddingT>
void scada_cooperative_scatter_floating_int32_temp_func(
  const void* input,
  wholememory_matrix_description_t input_desc,
  void* indices,
  int64_t indice_count,
  wholememory_span_ref_t embedding_span_ref,
  wholememory_matrix_description_t embedding_desc,
  cudaStream_t stream,
  int scatter_sms,
  scada_dtype_t scada_dtype)
{
#define SCADA_SCATTER_PAGE_CASE(dtype, value_type)                                              \
  if (scada_dtype == dtype) {                                                                   \
    scada_cooperative_scatter_temp_func<InputT, int32_t, EmbeddingT, value_type>(               \
      input,                                                                                    \
      input_desc,                                                                               \
      indices,                                                                                  \
      indice_count,                                                                             \
      embedding_span_ref,                                                                       \
      embedding_desc,                                                                           \
      stream,                                                                                   \
      scatter_sms,                                                                              \
      scada_dtype);                                                                             \
    return;                                                                                     \
  }
  SCADA_SCATTER_PAGE_CASE(SCADA_DT_512B, value_512B_type)
  SCADA_SCATTER_PAGE_CASE(SCADA_DT_1K, value_1K_type)
  SCADA_SCATTER_PAGE_CASE(SCADA_DT_2K, value_2K_type)
  SCADA_SCATTER_PAGE_CASE(SCADA_DT_4K, value_4K_type)
#undef SCADA_SCATTER_PAGE_CASE
  WHOLEMEMORY_FAIL("scada_dtype is not supported");
}

REGISTER_DISPATCH_TWO_TYPES(ScadaCooperativeScatterFuncFloatingInt32,
                            scada_cooperative_scatter_floating_int32_temp_func,
                            HALF_FLOAT_DOUBLE,
                            HALF_FLOAT_DOUBLE)

wholememory_error_code_t scada_cooperative_scatter_floating_int32_func(
  const void* input,
  wholememory_matrix_description_t input_desc,
  void* indices,
  wholememory_array_description_t indices_desc,
  wholememory_span_ref_t embedding_span_ref,
  wholememory_matrix_description_t embedding_desc,
  cudaStream_t stream,
  int scatter_sms,
  scada_dtype_t scada_dtype)
{
  try {
    WHOLEMEMORY_CHECK(wholememory_dtype_is_floating_number(input_desc.dtype));
    WHOLEMEMORY_CHECK(wholememory_dtype_is_floating_number(embedding_desc.dtype));
    WHOLEMEMORY_CHECK(indices_desc.dtype == WHOLEMEMORY_DT_INT);
    DISPATCH_TWO_TYPES(
      input_desc.dtype,
      embedding_desc.dtype,
      ScadaCooperativeScatterFuncFloatingInt32,
      input,
      input_desc,
      static_cast<char*>(indices) +
        indices_desc.storage_offset * wholememory_dtype_get_element_size(indices_desc.dtype),
      indices_desc.size,
      embedding_span_ref,
      embedding_desc,
      stream,
      scatter_sms,
      scada_dtype);
  } catch (const wholememory::cuda_error& wle) {
    WHOLEMEMORY_ERROR("cooperative scatter CUDA LOGIC Error %s\n", wle.what());
    return WHOLEMEMORY_LOGIC_ERROR;
  } catch (const wholememory::logic_error& le) {
    WHOLEMEMORY_ERROR("cooperative scatter LOGIC Error %s\n", le.what());
    return WHOLEMEMORY_LOGIC_ERROR;
  } catch (...) {
    return WHOLEMEMORY_UNKNOW_ERROR;
  }
  return WHOLEMEMORY_SUCCESS;
}

}  // namespace wholememory_ops
#endif
