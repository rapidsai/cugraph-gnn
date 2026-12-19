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
#include "gather_scatter_func.h"

#include "cuda_macros.hpp"
#include "error.hpp"
#include "logger.hpp"

namespace wholememory_ops {

wholememory_error_code_t scada_scatter_integer_int32_func(
  const void* input,
  wholememory_matrix_description_t input_desc,
  void* indices,
  wholememory_array_description_t indices_desc,
  wholememory_span_ref_t embedding_span_ref,
  wholememory_matrix_description_t embedding_desc,
  cudaStream_t stream,
  int scatter_sms);
wholememory_error_code_t scada_scatter_integer_int64_func(
  const void* input,
  wholememory_matrix_description_t input_desc,
  void* indices,
  wholememory_array_description_t indices_desc,
  wholememory_span_ref_t embedding_span_ref,
  wholememory_matrix_description_t embedding_desc,
  cudaStream_t stream,
  int scatter_sms);
wholememory_error_code_t scada_scatter_floating_int32_func(
  const void* input,
  wholememory_matrix_description_t input_desc,
  void* indices,
  wholememory_array_description_t indices_desc,
  wholememory_span_ref_t embedding_span_ref,
  wholememory_matrix_description_t embedding_desc,
  cudaStream_t stream,
  int scatter_sms);
wholememory_error_code_t scada_scatter_floating_int64_func(
  const void* input,
  wholememory_matrix_description_t input_desc,
  void* indices,
  wholememory_array_description_t indices_desc,
  wholememory_span_ref_t embedding_span_ref,
  wholememory_matrix_description_t embedding_desc,
  cudaStream_t stream,
  int scatter_sms);

wholememory_error_code_t scada_cooperative_scatter_integer_int32_func(
  const void* input,
  wholememory_matrix_description_t input_desc,
  void* indices,
  wholememory_array_description_t indices_desc,
  wholememory_span_ref_t embedding_span_ref,
  wholememory_matrix_description_t embedding_desc,
  cudaStream_t stream,
  int scatter_sms,
  scada_dtype_t scada_dtype);
wholememory_error_code_t scada_cooperative_scatter_integer_int64_func(
  const void* input,
  wholememory_matrix_description_t input_desc,
  void* indices,
  wholememory_array_description_t indices_desc,
  wholememory_span_ref_t embedding_span_ref,
  wholememory_matrix_description_t embedding_desc,
  cudaStream_t stream,
  int scatter_sms,
  scada_dtype_t scada_dtype);
wholememory_error_code_t scada_cooperative_scatter_floating_int32_func(
  const void* input,
  wholememory_matrix_description_t input_desc,
  void* indices,
  wholememory_array_description_t indices_desc,
  wholememory_span_ref_t embedding_span_ref,
  wholememory_matrix_description_t embedding_desc,
  cudaStream_t stream,
  int scatter_sms,
  scada_dtype_t scada_dtype);
wholememory_error_code_t scada_cooperative_scatter_floating_int64_func(
  const void* input,
  wholememory_matrix_description_t input_desc,
  void* indices,
  wholememory_array_description_t indices_desc,
  wholememory_span_ref_t embedding_span_ref,
  wholememory_matrix_description_t embedding_desc,
  cudaStream_t stream,
  int scatter_sms,
  scada_dtype_t scada_dtype);

wholememory_error_code_t scada_scatter_func(const void* input,
                                            wholememory_matrix_description_t input_desc,
                                            void* indices,
                                            wholememory_array_description_t indices_desc,
                                            wholememory_span_ref_t embedding_span_ref,
                                            wholememory_matrix_description_t embedding_desc,
                                            cudaStream_t stream,
                                            int scatter_sms)
{
  try {
    bool embedding_is_float = wholememory_dtype_is_floating_number(embedding_desc.dtype);
    WHOLEMEMORY_CHECK(embedding_is_float ||
                      wholememory_dtype_is_integer_number(embedding_desc.dtype));
    bool input_is_float = wholememory_dtype_is_floating_number(input_desc.dtype);
    WHOLEMEMORY_CHECK(input_is_float || wholememory_dtype_is_integer_number(input_desc.dtype));
    WHOLEMEMORY_EXPECTS(
      embedding_is_float == input_is_float,
      "embedding and output should be same number type, e.g. floating number or integer number.");
    if (indices_desc.size == 0) { return WHOLEMEMORY_SUCCESS; }
    wholememory_error_code_t (*p_scatter_func)(const void*,
                                               wholememory_matrix_description_t,
                                               void*,
                                               wholememory_array_description_t,
                                               wholememory_span_ref_t,
                                               wholememory_matrix_description_t,
                                               cudaStream_t,
                                               int) = nullptr;
    if (embedding_is_float) {
      if (indices_desc.dtype == WHOLEMEMORY_DT_INT) {
        p_scatter_func = scada_scatter_floating_int32_func;
      } else {
        p_scatter_func = scada_scatter_floating_int64_func;
      }
    } else {
      if (indices_desc.dtype == WHOLEMEMORY_DT_INT) {
        p_scatter_func = scada_scatter_integer_int32_func;
      } else {
        p_scatter_func = scada_scatter_integer_int64_func;
      }
    }
    return p_scatter_func(input,
                          input_desc,
                          indices,
                          indices_desc,
                          embedding_span_ref,
                          embedding_desc,
                          stream,
                          scatter_sms);
  } catch (const wholememory::cuda_error& wle) {
    WHOLEMEMORY_ERROR("scatter CUDA LOGIC Error %s\n", wle.what());
    return WHOLEMEMORY_LOGIC_ERROR;
  } catch (const wholememory::logic_error& le) {
    WHOLEMEMORY_ERROR("scatter LOGIC Error %s\n", le.what());
    return WHOLEMEMORY_LOGIC_ERROR;
  } catch (...) {
    return WHOLEMEMORY_UNKNOW_ERROR;
  }
  return WHOLEMEMORY_SUCCESS;
}

wholememory_error_code_t scada_cooperative_scatter_func(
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
    bool embedding_is_float = wholememory_dtype_is_floating_number(embedding_desc.dtype);
    WHOLEMEMORY_CHECK(embedding_is_float ||
                      wholememory_dtype_is_integer_number(embedding_desc.dtype));
    bool input_is_float = wholememory_dtype_is_floating_number(input_desc.dtype);
    WHOLEMEMORY_CHECK(input_is_float || wholememory_dtype_is_integer_number(input_desc.dtype));
    WHOLEMEMORY_EXPECTS(
      embedding_is_float == input_is_float,
      "embedding and input should be same number type, e.g. floating number or integer number.");
    if (indices_desc.size == 0) return WHOLEMEMORY_SUCCESS;

    using ScatterFn = wholememory_error_code_t (*)(
      const void*,
      wholememory_matrix_description_t,
      void*,
      wholememory_array_description_t,
      wholememory_span_ref_t,
      wholememory_matrix_description_t,
      cudaStream_t,
      int,
      scada_dtype_t);
    ScatterFn scatter_fn = nullptr;
    if (embedding_is_float) {
      scatter_fn = indices_desc.dtype == WHOLEMEMORY_DT_INT
                     ? scada_cooperative_scatter_floating_int32_func
                     : scada_cooperative_scatter_floating_int64_func;
    } else {
      scatter_fn = indices_desc.dtype == WHOLEMEMORY_DT_INT
                     ? scada_cooperative_scatter_integer_int32_func
                     : scada_cooperative_scatter_integer_int64_func;
    }
    return scatter_fn(input,
                      input_desc,
                      indices,
                      indices_desc,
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
}

}  // namespace wholememory_ops
#endif
