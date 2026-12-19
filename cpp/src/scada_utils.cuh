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
#if defined(__CUDACC_RTC__)  // NVRTC needs only the record types and constants
#include <cuda/std/cstdint>
#else
#include <cstdint>
#include <scada/io>
#include <scada/swap/portal>
#include <scada/swap/store>
#include <scada/thrust/mdspan/iterator>
#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#endif  // !__CUDACC_RTC__

struct alignas(4096) value_4K_type {uint8_t vals_[4096];};
struct alignas(2048) value_2K_type {uint8_t vals_[2048];};
struct alignas(1024) value_1K_type {uint8_t vals_[1024];};
struct alignas(512) value_512B_type {uint8_t vals_[512];};


static constexpr size_t scada_nvme_page_size = 4096;
constexpr auto scada_num_cls                = 1024 * 1024;  
constexpr auto scada_num_auto_batch_buffers = 8;
constexpr auto scada_queue_size             = 1024 * 4;

#if !defined(__CUDACC_RTC__)
template <typename ValueType>
class ReferScadaStoreType {
 public:
  // using StoreType= scada::swap::store<scada::io::socket::domain::local>::build().ok(),128,
  using StoreType =
    decltype(scada::swap::store<scada::io::socket::domain::local>::build(std::string()));
  using StoreTypeOk              = decltype(std::declval<StoreType>().ok());
  static constexpr auto clz_size = scada_nvme_page_size / sizeof(ValueType);
  using PortalType =
    decltype(scada::swap::portal<ValueType,
                                 clz_size,
                                 scada::device_type::cuda,
                                 gdakis::thread_scope_device,
                                 scada_num_auto_batch_buffers>::build(
      std::declval<StoreType>().ok(), size_t(), size_t()));
  using SlabType = decltype(std::declval<StoreTypeOk>().alloc<ValueType>(size_t()));
  // portal.ok().make_span(slab.ok())
  using SpanType =
    decltype(std::declval<PortalType>().ok().make_span(std::declval<SlabType>().ok()));

  using PortalPtrType = decltype(std::declval<PortalType>().ok().get());
};

template <typename STORET, typename SLABT, typename PORTALT, typename SPANT, typename PortalPtrType, typename SCADA_DATA_TYPE>
class scada_nvme_store {
 public:
  scada_nvme_store(size_t elems_num, int gpu_process_id = -1);
  scada_nvme_store() = delete;
  ~scada_nvme_store();
  SPANT* get_span();
  PortalPtrType get_portal();
  unsigned get_sid();
  static constexpr auto cl_size = scada_nvme_page_size / sizeof(SCADA_DATA_TYPE);

 protected:
  STORET local_store_;
  SLABT local_slab_;
  PORTALT local_portal_;
  SPANT local_span_;
};

// Process-local count of scada::swap::portal<...>::build() calls on this rank.
uint64_t get_scada_portals_created();
#endif  // !__CUDACC_RTC__
