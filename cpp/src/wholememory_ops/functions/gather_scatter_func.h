/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2024, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <wholememory/global_reference.h>
#include <wholememory/tensor_description.h>
#include <wholememory/wholememory.h>

namespace wholememory_ops {

wholememory_error_code_t gather_func(wholememory_gref_t embedding_gref,
                                     wholememory_matrix_description_t embedding_desc,
                                     void* indices,
                                     wholememory_array_description_t indices_desc,
                                     void* output,
                                     wholememory_matrix_description_t output_desc,
                                     cudaStream_t stream,
                                     int gather_sms = -1);

wholememory_error_code_t gather_with_sorted_ids_func(
  wholememory_gref_t embedding_gref,
  wholememory_matrix_description_t embedding_desc,
  void* indices,
  wholememory_array_description_t indices_desc,
  void* raw_indices,
  wholememory_array_description_t raw_indices_desc,
  void* output,
  wholememory_matrix_description_t output_desc,
  cudaStream_t stream,
  int gather_sms);

#ifdef WITH_SCADA_SUPPORT
wholememory_error_code_t scada_gather_func(wholememory_span_ref_t embedding_span_ref,
                                           wholememory_matrix_description_t embedding_desc,
                                           void* indices,
                                           wholememory_array_description_t indices_desc,
                                           void* output,
                                           wholememory_matrix_description_t output_desc,
                                           cudaStream_t stream,
                                           int gather_sms = -1);

#endif

wholememory_error_code_t scatter_func(const void* input,
                                      wholememory_matrix_description_t input_desc,
                                      void* indices,
                                      wholememory_array_description_t indices_desc,
                                      wholememory_gref_t embedding_gref,
                                      wholememory_matrix_description_t embedding_desc,
                                      cudaStream_t stream,
                                      int scatter_sms = -1);


#ifdef WITH_SCADA_SUPPORT

wholememory_error_code_t scada_scatter_func(const void* input,
                                            wholememory_matrix_description_t input_desc,
                                            void* indices,
                                            wholememory_array_description_t indices_desc,
                                            wholememory_span_ref_t embedding_span_ref,
                                            wholememory_matrix_description_t embedding_desc,
                                            cudaStream_t stream,
                                            int scatter_sms = -1);

wholememory_error_code_t scada_cooperative_gather_func(wholememory_span_ref_t embedding_span_ref,
                                                       wholememory_matrix_description_t embedding_desc,
                                                       void* indices,
                                                       wholememory_array_description_t indices_desc,
                                                       void* output,
                                                       wholememory_matrix_description_t output_desc,
                                                       cudaStream_t stream,
                                                       int gather_sms = -1,
                                                       scada_dtype_t scada_dtype = SCADA_DT_UNKNOWN);

wholememory_error_code_t scada_cooperative_scatter_func(
  const void* input,
  wholememory_matrix_description_t input_desc,
  void* indices,
  wholememory_array_description_t indices_desc,
  wholememory_span_ref_t embedding_span_ref,
  wholememory_matrix_description_t embedding_desc,
  cudaStream_t stream,
  int scatter_sms          = -1,
  scada_dtype_t scada_dtype = SCADA_DT_UNKNOWN);

#endif


}  // namespace wholememory_ops
