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
#pragma once

#ifdef WITH_SCADA_SUPPORT

#include <wholememory/wholememory.h>

namespace wholememory {

wholememory_error_code_t load_file_to_scada_span(wholememory_handle_t wholememory_handle,
                                                 size_t memory_offset,
                                                 size_t memory_entry_stride,
                                                 size_t entry_size,
                                                 const char** file_names,
                                                 int file_count,
                                                 int round_robin_size) noexcept;
}  // namespace wholememory

#endif
