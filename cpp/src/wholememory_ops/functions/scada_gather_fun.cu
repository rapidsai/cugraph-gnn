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

#include "cuda_macros.hpp"
#include "error.hpp"
#include <wholememory/global_reference.h>
#include <wholememory/tensor_description.h>
#include <wholememory/wholememory.h>

namespace wholememory_ops {

wholememory_error_code_t scada_gather_integer_int32_func(
  wholememory_span_ref_t embedding_span_ref,
  wholememory_matrix_description_t embedding_desc,
  void* indices,
  wholememory_array_description_t indices_desc,
  void* output,
  wholememory_matrix_description_t output_desc,
  cudaStream_t stream,
  int gather_sms);
wholememory_error_code_t scada_gather_integer_int64_func(
  wholememory_span_ref_t embedding_span_ref,
  wholememory_matrix_description_t embedding_desc,
  void* indices,
  wholememory_array_description_t indices_desc,
  void* output,
  wholememory_matrix_description_t output_desc,
  cudaStream_t stream,
  int gather_sms);
wholememory_error_code_t scada_gather_floating_int32_func(
  wholememory_span_ref_t embedding_span_ref,
  wholememory_matrix_description_t embedding_desc,
  void* indices,
  wholememory_array_description_t indices_desc,
  void* output,
  wholememory_matrix_description_t output_desc,
  cudaStream_t stream,
  int gather_sms);
wholememory_error_code_t scada_gather_floating_int64_func(
  wholememory_span_ref_t embedding_span_ref,
  wholememory_matrix_description_t embedding_desc,
  void* indices,
  wholememory_array_description_t indices_desc,
  void* output,
  wholememory_matrix_description_t output_desc,
  cudaStream_t stream,
  int gather_sms);


// Cooperative Gather Functions
wholememory_error_code_t scada_cooperative_gather_integer_int32_func(
  wholememory_span_ref_t embedding_span_ref,
  wholememory_matrix_description_t embedding_desc,
  void* indices,
  wholememory_array_description_t indices_desc,
  void* output,
  wholememory_matrix_description_t output_desc,
  cudaStream_t stream,
  int gather_sms, 
  scada_dtype_t scada_dtype);
wholememory_error_code_t scada_cooperative_gather_integer_int64_func(
  wholememory_span_ref_t embedding_span_ref,
  wholememory_matrix_description_t embedding_desc,
  void* indices,
  wholememory_array_description_t indices_desc,
  void* output,
  wholememory_matrix_description_t output_desc,
  cudaStream_t stream,
  int gather_sms,
  scada_dtype_t scada_dtype);
wholememory_error_code_t scada_cooperative_gather_floating_int32_func(
  wholememory_span_ref_t embedding_span_ref,
  wholememory_matrix_description_t embedding_desc,
  void* indices,
  wholememory_array_description_t indices_desc,
  void* output,
  wholememory_matrix_description_t output_desc,
  cudaStream_t stream,
  int gather_sms,
  scada_dtype_t scada_dtype);
wholememory_error_code_t scada_cooperative_gather_floating_int64_func(
  wholememory_span_ref_t embedding_span_ref,
  wholememory_matrix_description_t embedding_desc,
  void* indices,
  wholememory_array_description_t indices_desc,
  void* output,
  wholememory_matrix_description_t output_desc,
  cudaStream_t stream,
  int gather_sms,
  scada_dtype_t scada_dtype);



wholememory_error_code_t scada_gather_func(wholememory_span_ref_t embedding_span_ref,
                                           wholememory_matrix_description_t embedding_desc,
                                           void* indices,
                                           wholememory_array_description_t indices_desc,
                                           void* output,
                                           wholememory_matrix_description_t output_desc,
                                           cudaStream_t stream,
                                           int gather_sms)
{
  try {
    bool embedding_is_float = wholememory_dtype_is_floating_number(embedding_desc.dtype);
    WHOLEMEMORY_CHECK(embedding_is_float ||
                      wholememory_dtype_is_integer_number(embedding_desc.dtype));
    bool output_is_float = wholememory_dtype_is_floating_number(output_desc.dtype);
    WHOLEMEMORY_CHECK(output_is_float || wholememory_dtype_is_integer_number(output_desc.dtype));
    WHOLEMEMORY_EXPECTS(
      embedding_is_float == output_is_float,
      "embedding and output should be same number type, e.g. floating number or integer number.");
    if (indices_desc.size == 0) { return WHOLEMEMORY_SUCCESS; }
    wholememory_error_code_t (*p_gather_func)(wholememory_span_ref_t,
                                              wholememory_matrix_description_t,
                                              void* indices,
                                              wholememory_array_description_t,
                                              void*,
                                              wholememory_matrix_description_t,
                                              cudaStream_t,
                                              int) = nullptr;
    if (embedding_is_float) {
      if (indices_desc.dtype == WHOLEMEMORY_DT_INT) {
        p_gather_func = scada_gather_floating_int32_func;
      } else {
        p_gather_func = scada_gather_floating_int64_func;
      }
    } else {
      if (indices_desc.dtype == WHOLEMEMORY_DT_INT) {
        p_gather_func = scada_gather_integer_int32_func;
      } else {
        p_gather_func = scada_gather_integer_int64_func;
      }
    }
    return p_gather_func(embedding_span_ref,
                         embedding_desc,
                         indices,
                         indices_desc,
                         output,
                         output_desc,
                         stream,
                         gather_sms);
  } catch (const wholememory::cuda_error& rle) {
    return WHOLEMEMORY_LOGIC_ERROR;
  } catch (const wholememory::logic_error& le) {
    return WHOLEMEMORY_LOGIC_ERROR;
  } catch (...) {
    return WHOLEMEMORY_LOGIC_ERROR;
  }
  return WHOLEMEMORY_SUCCESS;
}


wholememory_error_code_t scada_cooperative_gather_func(wholememory_span_ref_t embedding_span_ref,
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
    bool embedding_is_float = wholememory_dtype_is_floating_number(embedding_desc.dtype);
    WHOLEMEMORY_CHECK(embedding_is_float ||
    wholememory_dtype_is_integer_number(embedding_desc.dtype));
    bool output_is_float = wholememory_dtype_is_floating_number(output_desc.dtype);
    WHOLEMEMORY_CHECK(output_is_float || wholememory_dtype_is_integer_number(output_desc.dtype));
    WHOLEMEMORY_EXPECTS(
    embedding_is_float == output_is_float,
    "embedding and output should be same number type, e.g. floating number or integer number.");
    if (indices_desc.size == 0) { return WHOLEMEMORY_SUCCESS; }
    wholememory_error_code_t (*p_gather_func)(wholememory_span_ref_t,
        wholememory_matrix_description_t,
        void* indices,
        wholememory_array_description_t,
        void*,
        wholememory_matrix_description_t,
        cudaStream_t,
        int,
        scada_dtype_t)
       = nullptr;
    if (embedding_is_float) {
    if (indices_desc.dtype == WHOLEMEMORY_DT_INT) {
      p_gather_func = scada_cooperative_gather_floating_int32_func;
    } else {
      p_gather_func = scada_cooperative_gather_floating_int64_func;
    }
    } else {
    if (indices_desc.dtype == WHOLEMEMORY_DT_INT) {
      p_gather_func = scada_cooperative_gather_integer_int32_func;
    } else {
      p_gather_func = scada_cooperative_gather_integer_int64_func;
    }
    }
    return p_gather_func(embedding_span_ref,
                          embedding_desc,
                          indices,
                          indices_desc,
                          output,
                          output_desc,
                          stream,
                          gather_sms,
                          scada_dtype);
    } catch (const wholememory::cuda_error& rle) {
    return WHOLEMEMORY_LOGIC_ERROR;
    } catch (const wholememory::logic_error& le) {
    return WHOLEMEMORY_LOGIC_ERROR;
    } catch (...) {
    return WHOLEMEMORY_LOGIC_ERROR;
    }
  return WHOLEMEMORY_SUCCESS;
}

}  // namespace wholememory_ops
#endif
