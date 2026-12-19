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

// NVRTC also compiles the SCADA kernels in this header (WHOLEGRAPH_SCADA_NVRTC=1 builds), so
// host-only code is fenced with __CUDACC_RTC__.

#if !defined(__CUDACC_RTC__)
#include <cstdlib>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdio>
#include <cstring>
#include <chrono>
#include <limits>
#include <mutex>
#include <new>
#include <type_traits>
#include <vector>

#include <wholememory/device_reference.cuh>
#include <wholememory/global_reference.h>
#include <wholememory/tensor_description.h>

#include "cuda_macros.hpp"
#include "error.hpp"
#include "scada_utils.cuh"
#include "wholememory/integer_utils.hpp"

#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>

#include <scada/io>
#include <scada/swap/apply_sm>
#include <scada/swap/portal>
#include <scada/swap/store>
#include <scada/thrust/mdspan/iterator>

#ifdef WHOLEGRAPH_SCADA_NVRTC
#include "scada_nvrtc/scada_nvrtc.hpp"

#include <tuple>
#endif
#else
#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>
#include <scada/swap/apply_sm>
#include <scada/swap/portal>
#include <wholememory/tensor_description.h>

#include "scada_utils.cuh"
#endif  // !__CUDACC_RTC__
#include <cuda/std/cstdint>
#include <cuda/std/type_traits>

#include "gather_scatter_func.cuh"

namespace wholememory_ops {

#if !defined(__CUDACC_RTC__)
namespace {

inline bool get_scada_exact_summary_enabled();
inline int get_scada_rank();

enum class scada_group_gather_mode { auto_select, staged, direct, async, invalid };
enum class scada_group_grid_mode { capped, all, invalid };

struct scada_access_summary {
  bool span_seen       = false;
  bool group_seen      = false;
  bool direct_seen     = false;
  bool staged_seen     = false;
  bool async_seen      = false;
  bool synchronous_group_seen = false;
  bool page_bytes_set  = false;
  bool page_bytes_mixed = false;
  size_t page_bytes     = 0;
  bool access_granularity_bytes_set   = false;
  bool access_granularity_bytes_mixed = false;
  size_t access_granularity_bytes     = 0;
  bool tile_size_set                  = false;
  bool tile_size_mixed                = false;
  size_t tile_size                    = 0;
};

struct scada_gather_path_perf {
  uint64_t invocations          = 0;
  uint64_t samples              = 0;
  double sampled_total_ms       = 0.0;
  uint64_t sampled_bytes        = 0;
  uint64_t all_bytes            = 0;
  uint64_t timed_invocations    = 0;
  double timed_total_ms         = 0.0;
  uint64_t active_needed_ctas   = 0;
  uint64_t active_launched_ctas = 0;
  uint64_t active_resident_cta_capacity = 0;
  bool tile_size_set            = false;
  bool tile_size_mixed          = false;
  size_t tile_size              = 0;
};

struct scada_kernel_perf_state {
  std::mutex mu;
  bool wallclock_started                   = false;
  std::chrono::steady_clock::time_point wallclock_start{};
  uint64_t gather_seen                      = 0;
  uint64_t gather_samples                   = 0;
  double gather_sampled_total_ms            = 0.0;
  uint64_t gather_sampled_bytes             = 0;
  uint64_t gather_all_bytes                 = 0;
  uint64_t gather_timed_invocations         = 0;
  double gather_timed_total_ms              = 0.0;
#if WM_SCADA_OBSERVABILITY_ENABLED
  uint64_t gather_index_traces               = 0;
#endif
  uint64_t scatter_seen                     = 0;
  uint64_t scatter_samples                  = 0;
  double scatter_sampled_total_ms           = 0.0;
  uint64_t scatter_sampled_bytes            = 0;
  uint64_t scatter_all_bytes                = 0;
  uint64_t scatter_timed_invocations        = 0;
  double scatter_timed_total_ms             = 0.0;
  scada_access_summary gather_access{};
  scada_access_summary scatter_access{};
  scada_gather_path_perf gather_direct{};
  scada_gather_path_perf gather_staged{};
  scada_gather_path_perf gather_async{};
  scada_gather_path_perf scatter_direct{};
  scada_gather_path_perf scatter_staged{};

  ~scada_kernel_perf_state()
  {
    auto bw_gbs = [](uint64_t bytes, double elapsed_ms) -> double {
      if (elapsed_ms <= 0.0) return 0.0;
      return static_cast<double>(bytes) / (elapsed_ms / 1000.0) / 1.0e9;
    };
    const bool exact_mode = get_scada_exact_summary_enabled();
    const char* aggregate_view =
      exact_mode ? "all_invocation_aggregate" : "sampled_time_aggregate";
    const int rank = get_scada_rank();
    const double wallclock_time_ms =
      wallclock_started
        ? static_cast<double>(std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - wallclock_start)
                                .count()) /
            1000.0
        : 0.0;
    auto access_mode = [](const scada_access_summary& access) -> const char* {
      if (access.span_seen && access.group_seen) return "mixed";
      if (access.group_seen) return "group";
      if (access.span_seen) return "span";
      return "unknown";
    };
    auto direct_vec_copy = [](const scada_access_summary& access) -> const char* {
      if (!access.group_seen) return "n/a";
      if (access.direct_seen && access.staged_seen) return "mixed";
      if (access.direct_seen) return "true";
      if (access.staged_seen) return "false";
      return "unknown";
    };
    auto async_apply = [](const scada_access_summary& access) -> const char* {
      if (!access.group_seen) return "n/a";
      if (access.async_seen && access.synchronous_group_seen) return "mixed";
      if (access.async_seen) return "true";
      if (access.synchronous_group_seen) return "false";
      return "unknown";
    };
    auto format_size = [](char* buffer,
                          size_t buffer_size,
                          bool value_set,
                          bool value_mixed,
                          size_t value) {
      if (!value_set) {
        std::snprintf(buffer, buffer_size, "unknown");
      } else if (value_mixed) {
        std::snprintf(buffer, buffer_size, "mixed");
      } else {
        std::snprintf(buffer, buffer_size, "%zu", value);
      }
    };

    if (gather_seen > 0) {
      const uint64_t gather_active_bytes =
        exact_mode ? gather_all_bytes : gather_sampled_bytes;
      const double gather_active_time_ms =
        exact_mode ? gather_timed_total_ms : gather_sampled_total_ms;
      const uint64_t gather_active_invocations =
        exact_mode ? gather_timed_invocations : gather_samples;
      char page_bytes[32];
      char access_granularity_bytes[32];
      char tile_size[32];
      format_size(page_bytes,
                  sizeof(page_bytes),
                  gather_access.page_bytes_set,
                  gather_access.page_bytes_mixed,
                  gather_access.page_bytes);
      format_size(access_granularity_bytes,
                  sizeof(access_granularity_bytes),
                  gather_access.access_granularity_bytes_set,
                  gather_access.access_granularity_bytes_mixed,
                  gather_access.access_granularity_bytes);
      format_size(tile_size,
                  sizeof(tile_size),
                  gather_access.tile_size_set,
                  gather_access.tile_size_mixed,
                  gather_access.tile_size);
      std::printf(
        "[SCADA end_of_run_summary][rank=%d][gather] aggregate_view=%s "
        "access_mode=%s span=%s group=%s page_bytes=%s "
        "access_granularity_bytes=%s direct_vec_copy=%s async_apply=%s tile_size=%s "
        "read_bw_active=%.3fGB/s read_bw_wallclock=%.3fGB/s "
        "read_active_bytes=%.3fGB read_bytes=%.3fGB "
        "active_time_ms=%.3f wallclock_time_ms=%.3f active_invocations=%llu "
        "total_invocations=%llu\n",
        rank,
        aggregate_view,
        access_mode(gather_access),
        gather_access.span_seen ? "true" : "false",
        gather_access.group_seen ? "true" : "false",
        page_bytes,
        access_granularity_bytes,
        direct_vec_copy(gather_access),
        async_apply(gather_access),
        tile_size,
        bw_gbs(gather_active_bytes, gather_active_time_ms),
        bw_gbs(gather_all_bytes, wallclock_time_ms),
        static_cast<double>(gather_active_bytes) / 1.0e9,
        static_cast<double>(gather_all_bytes) / 1.0e9,
        gather_active_time_ms,
        wallclock_time_ms,
        static_cast<unsigned long long>(gather_active_invocations),
        static_cast<unsigned long long>(gather_seen));
    }

    auto print_gather_path_summary = [&](const char* path,
                                         const scada_gather_path_perf& path_perf) {
      if (path_perf.invocations == 0) return;
      const uint64_t active_bytes =
        exact_mode ? path_perf.all_bytes : path_perf.sampled_bytes;
      const double active_time_ms =
        exact_mode ? path_perf.timed_total_ms : path_perf.sampled_total_ms;
      const uint64_t active_invocations =
        exact_mode ? path_perf.timed_invocations : path_perf.samples;
      const double avg_needed_ctas =
        active_invocations > 0
          ? static_cast<double>(path_perf.active_needed_ctas) /
              static_cast<double>(active_invocations)
          : 0.0;
      const double avg_launched_ctas =
        active_invocations > 0
          ? static_cast<double>(path_perf.active_launched_ctas) /
              static_cast<double>(active_invocations)
          : 0.0;
      const double avg_resident_cta_capacity =
        active_invocations > 0
          ? static_cast<double>(path_perf.active_resident_cta_capacity) /
              static_cast<double>(active_invocations)
          : 0.0;
      char tile_size[32];
      format_size(tile_size,
                  sizeof(tile_size),
                  path_perf.tile_size_set,
                  path_perf.tile_size_mixed,
                  path_perf.tile_size);
      std::printf(
        "[SCADA end_of_run_path_summary][rank=%d][gather][path=%s] "
        "aggregate_view=%s tile_size=%s read_bw_active=%.3fGB/s "
        "read_active_bytes=%.3fGB read_bytes=%.3fGB active_time_ms=%.3f "
        "active_invocations=%llu total_invocations=%llu "
        "avg_needed_ctas=%.3f avg_launched_ctas=%.3f "
        "avg_resident_cta_capacity=%.3f\n",
        rank,
        path,
        aggregate_view,
        tile_size,
        bw_gbs(active_bytes, active_time_ms),
        static_cast<double>(active_bytes) / 1.0e9,
        static_cast<double>(path_perf.all_bytes) / 1.0e9,
        active_time_ms,
        static_cast<unsigned long long>(active_invocations),
        static_cast<unsigned long long>(path_perf.invocations),
        avg_needed_ctas,
        avg_launched_ctas,
        avg_resident_cta_capacity);
    };
    print_gather_path_summary("direct", gather_direct);
    print_gather_path_summary("staged", gather_staged);
    print_gather_path_summary("async", gather_async);

    if (scatter_seen > 0) {
      const uint64_t scatter_active_bytes =
        exact_mode ? scatter_all_bytes : scatter_sampled_bytes;
      const double scatter_active_time_ms =
        exact_mode ? scatter_timed_total_ms : scatter_sampled_total_ms;
      const uint64_t scatter_active_invocations =
        exact_mode ? scatter_timed_invocations : scatter_samples;
      char page_bytes[32];
      char access_granularity_bytes[32];
      char tile_size[32];
      format_size(page_bytes,
                  sizeof(page_bytes),
                  scatter_access.page_bytes_set,
                  scatter_access.page_bytes_mixed,
                  scatter_access.page_bytes);
      format_size(access_granularity_bytes,
                  sizeof(access_granularity_bytes),
                  scatter_access.access_granularity_bytes_set,
                  scatter_access.access_granularity_bytes_mixed,
                  scatter_access.access_granularity_bytes);
      format_size(tile_size,
                  sizeof(tile_size),
                  scatter_access.tile_size_set,
                  scatter_access.tile_size_mixed,
                  scatter_access.tile_size);
      std::printf(
        "[SCADA end_of_run_summary][rank=%d][scatter] aggregate_view=%s "
        "access_mode=%s span=%s group=%s page_bytes=%s "
        "access_granularity_bytes=%s direct_vec_copy=%s tile_size=%s "
        "write_bw_active=%.3fGB/s write_bw_wallclock=%.3fGB/s "
        "write_active_bytes=%.3fGB write_bytes=%.3fGB "
        "active_time_ms=%.3f wallclock_time_ms=%.3f active_invocations=%llu "
        "total_invocations=%llu\n",
        rank,
        aggregate_view,
        access_mode(scatter_access),
        scatter_access.span_seen ? "true" : "false",
        scatter_access.group_seen ? "true" : "false",
        page_bytes,
        access_granularity_bytes,
        direct_vec_copy(scatter_access),
        tile_size,
        bw_gbs(scatter_active_bytes, scatter_active_time_ms),
        bw_gbs(scatter_all_bytes, wallclock_time_ms),
        static_cast<double>(scatter_active_bytes) / 1.0e9,
        static_cast<double>(scatter_all_bytes) / 1.0e9,
        scatter_active_time_ms,
        wallclock_time_ms,
        static_cast<unsigned long long>(scatter_active_invocations),
        static_cast<unsigned long long>(scatter_seen));
    }

    auto print_scatter_path_summary = [&](const char* path,
                                          const scada_gather_path_perf& path_perf) {
      if (path_perf.invocations == 0) return;
      const uint64_t active_bytes =
        exact_mode ? path_perf.all_bytes : path_perf.sampled_bytes;
      const double active_time_ms =
        exact_mode ? path_perf.timed_total_ms : path_perf.sampled_total_ms;
      const uint64_t active_invocations =
        exact_mode ? path_perf.timed_invocations : path_perf.samples;
      const double avg_needed_ctas =
        active_invocations > 0
          ? static_cast<double>(path_perf.active_needed_ctas) /
              static_cast<double>(active_invocations)
          : 0.0;
      const double avg_launched_ctas =
        active_invocations > 0
          ? static_cast<double>(path_perf.active_launched_ctas) /
              static_cast<double>(active_invocations)
          : 0.0;
      const double avg_resident_cta_capacity =
        active_invocations > 0
          ? static_cast<double>(path_perf.active_resident_cta_capacity) /
              static_cast<double>(active_invocations)
          : 0.0;
      char tile_size[32];
      format_size(tile_size,
                  sizeof(tile_size),
                  path_perf.tile_size_set,
                  path_perf.tile_size_mixed,
                  path_perf.tile_size);
      std::printf(
        "[SCADA end_of_run_path_summary][rank=%d][scatter][path=%s] "
        "aggregate_view=%s tile_size=%s write_bw_active=%.3fGB/s "
        "write_active_bytes=%.3fGB write_bytes=%.3fGB active_time_ms=%.3f "
        "active_invocations=%llu total_invocations=%llu "
        "avg_needed_ctas=%.3f avg_launched_ctas=%.3f "
        "avg_resident_cta_capacity=%.3f\n",
        rank,
        path,
        aggregate_view,
        tile_size,
        bw_gbs(active_bytes, active_time_ms),
        static_cast<double>(active_bytes) / 1.0e9,
        static_cast<double>(path_perf.all_bytes) / 1.0e9,
        active_time_ms,
        static_cast<unsigned long long>(active_invocations),
        static_cast<unsigned long long>(path_perf.invocations),
        avg_needed_ctas,
        avg_launched_ctas,
        avg_resident_cta_capacity);
    };
    print_scatter_path_summary("direct", scatter_direct);
    print_scatter_path_summary("staged", scatter_staged);
    std::fflush(stdout);
  }
};

inline scada_kernel_perf_state& get_scada_kernel_perf_state()
{
  static scada_kernel_perf_state state;
  return state;
}

inline void record_scada_access(scada_access_summary& access,
                                bool group,
                                bool direct_vec_copy,
                                size_t page_bytes,
                                size_t access_granularity_bytes)
{
  if (group) {
    access.group_seen = true;
    if (direct_vec_copy) {
      access.direct_seen = true;
    } else {
      access.staged_seen = true;
    }
  } else {
    access.span_seen = true;
  }

  if (!access.page_bytes_set) {
    access.page_bytes     = page_bytes;
    access.page_bytes_set = true;
  } else if (access.page_bytes != page_bytes) {
    access.page_bytes_mixed = true;
  }

  if (!access.access_granularity_bytes_set) {
    access.access_granularity_bytes     = access_granularity_bytes;
    access.access_granularity_bytes_set = true;
  } else if (access.access_granularity_bytes != access_granularity_bytes) {
    access.access_granularity_bytes_mixed = true;
  }
}

inline void record_scada_gather_access(bool group,
                                       bool direct_vec_copy,
                                       bool async_apply,
                                       size_t page_bytes,
                                       size_t access_granularity_bytes,
                                       size_t tile_size)
{
  auto& state = get_scada_kernel_perf_state();
  std::lock_guard<std::mutex> lock(state.mu);
  record_scada_access(
    state.gather_access, group, direct_vec_copy, page_bytes, access_granularity_bytes);
  if (group) {
    state.gather_access.async_seen =
      state.gather_access.async_seen || async_apply;
    state.gather_access.synchronous_group_seen =
      state.gather_access.synchronous_group_seen || !async_apply;
  }
  if (!state.gather_access.tile_size_set) {
    state.gather_access.tile_size     = tile_size;
    state.gather_access.tile_size_set = true;
  } else if (state.gather_access.tile_size != tile_size) {
    state.gather_access.tile_size_mixed = true;
  }
}

inline void record_scada_scatter_access(bool group,
                                        bool direct_vec_copy,
                                        size_t page_bytes,
                                        size_t access_granularity_bytes,
                                        size_t tile_size)
{
  auto& state = get_scada_kernel_perf_state();
  std::lock_guard<std::mutex> lock(state.mu);
  record_scada_access(
    state.scatter_access, group, direct_vec_copy, page_bytes, access_granularity_bytes);
  if (!state.scatter_access.tile_size_set) {
    state.scatter_access.tile_size     = tile_size;
    state.scatter_access.tile_size_set = true;
  } else if (state.scatter_access.tile_size != tile_size) {
    state.scatter_access.tile_size_mixed = true;
  }
}

inline scada_gather_path_perf& get_scada_gather_path_perf(scada_kernel_perf_state& state,
                                                          bool direct_vec_copy,
                                                          bool async_apply)
{
  if (async_apply) return state.gather_async;
  return direct_vec_copy ? state.gather_direct : state.gather_staged;
}

inline void record_scada_gather_path_invocation(bool direct_vec_copy,
                                                bool async_apply,
                                                size_t tile_size)
{
  auto& state = get_scada_kernel_perf_state();
  std::lock_guard<std::mutex> lock(state.mu);
  auto& path = get_scada_gather_path_perf(state, direct_vec_copy, async_apply);
  path.invocations++;
  if (!path.tile_size_set) {
    path.tile_size     = tile_size;
    path.tile_size_set = true;
  } else if (path.tile_size != tile_size) {
    path.tile_size_mixed = true;
  }
}

inline void record_scada_gather_path_bytes(bool direct_vec_copy,
                                           bool async_apply,
                                           size_t read_bytes)
{
  auto& state = get_scada_kernel_perf_state();
  std::lock_guard<std::mutex> lock(state.mu);
  get_scada_gather_path_perf(state, direct_vec_copy, async_apply).all_bytes +=
    static_cast<uint64_t>(read_bytes);
}

inline void record_scada_gather_path_timing(bool direct_vec_copy,
                                            bool async_apply,
                                            bool sampled,
                                            size_t read_bytes,
                                            float elapsed_ms,
                                            int needed_ctas,
                                            int launched_ctas,
                                            int resident_cta_capacity)
{
  auto& state = get_scada_kernel_perf_state();
  std::lock_guard<std::mutex> lock(state.mu);
  auto& path = get_scada_gather_path_perf(state, direct_vec_copy, async_apply);
  path.timed_invocations++;
  path.timed_total_ms += static_cast<double>(elapsed_ms);
  path.active_needed_ctas += static_cast<uint64_t>(needed_ctas);
  path.active_launched_ctas += static_cast<uint64_t>(launched_ctas);
  path.active_resident_cta_capacity += static_cast<uint64_t>(resident_cta_capacity);
  if (sampled) {
    path.samples++;
    path.sampled_total_ms += static_cast<double>(elapsed_ms);
    path.sampled_bytes += static_cast<uint64_t>(read_bytes);
  }
}

inline scada_gather_path_perf& get_scada_scatter_path_perf(scada_kernel_perf_state& state,
                                                           bool direct_vec_copy)
{
  return direct_vec_copy ? state.scatter_direct : state.scatter_staged;
}

inline void record_scada_scatter_path_invocation(bool direct_vec_copy,
                                                 size_t tile_size)
{
  auto& state = get_scada_kernel_perf_state();
  std::lock_guard<std::mutex> lock(state.mu);
  auto& path = get_scada_scatter_path_perf(state, direct_vec_copy);
  path.invocations++;
  if (!path.tile_size_set) {
    path.tile_size     = tile_size;
    path.tile_size_set = true;
  } else if (path.tile_size != tile_size) {
    path.tile_size_mixed = true;
  }
}

inline void record_scada_scatter_path_bytes(bool direct_vec_copy, size_t write_bytes)
{
  auto& state = get_scada_kernel_perf_state();
  std::lock_guard<std::mutex> lock(state.mu);
  get_scada_scatter_path_perf(state, direct_vec_copy).all_bytes +=
    static_cast<uint64_t>(write_bytes);
}

inline void record_scada_scatter_path_timing(bool direct_vec_copy,
                                             bool sampled,
                                             size_t write_bytes,
                                             float elapsed_ms,
                                             int needed_ctas,
                                             int launched_ctas,
                                             int resident_cta_capacity)
{
  auto& state = get_scada_kernel_perf_state();
  std::lock_guard<std::mutex> lock(state.mu);
  auto& path = get_scada_scatter_path_perf(state, direct_vec_copy);
  path.timed_invocations++;
  path.timed_total_ms += static_cast<double>(elapsed_ms);
  path.active_needed_ctas += static_cast<uint64_t>(needed_ctas);
  path.active_launched_ctas += static_cast<uint64_t>(launched_ctas);
  path.active_resident_cta_capacity += static_cast<uint64_t>(resident_cta_capacity);
  if (sampled) {
    path.samples++;
    path.sampled_total_ms += static_cast<double>(elapsed_ms);
    path.sampled_bytes += static_cast<uint64_t>(write_bytes);
  }
}

struct scada_timing_events {
  cudaEvent_t start = nullptr;
  cudaEvent_t stop  = nullptr;

  ~scada_timing_events()
  {
    if (start != nullptr) cudaEventDestroy(start);
    if (stop != nullptr) cudaEventDestroy(stop);
  }
};

inline scada_timing_events& get_scada_timing_events()
{
  thread_local scada_timing_events events;
  if (events.start == nullptr) { WM_CUDA_CHECK(cudaEventCreateWithFlags(&events.start, cudaEventDefault)); }
  if (events.stop == nullptr) { WM_CUDA_CHECK(cudaEventCreateWithFlags(&events.stop, cudaEventDefault)); }
  return events;
}

inline uint64_t get_scada_sample_every()
{
  static const uint64_t sample_every = []() -> uint64_t {
    constexpr uint64_t kDefaultSampleEvery = 5;
    const char* env_value                  = std::getenv("WHOLEGRAPH_SCADA_SAMPLE_EVERY");
    if (env_value == nullptr || env_value[0] == '\0') { return kDefaultSampleEvery; }
    char* end_ptr = nullptr;
    unsigned long long parsed =
      std::strtoull(env_value, &end_ptr, 10);  // NOLINT(runtime/int)
    if (end_ptr == env_value || *end_ptr != '\0' || parsed == 0ULL) { return kDefaultSampleEvery; }
    return static_cast<uint64_t>(parsed);
  }();
  return sample_every;
}

inline int get_scada_group_tile_size()
{
  static const int tile_size = []() -> int {
    constexpr int kDefaultTileSize = 4;
    const char* env_value          = std::getenv("WHOLEGRAPH_SCADA_GROUP_TILE_SIZE");
    if (env_value == nullptr || env_value[0] == '\0') return kDefaultTileSize;
    if (std::strcmp(env_value, "4") == 0) return 4;
    if (std::strcmp(env_value, "8") == 0) return 8;
    if (std::strcmp(env_value, "16") == 0) return 16;
    if (std::strcmp(env_value, "32") == 0) return 32;
    return -1;
  }();
  return tile_size;
}

inline int get_scada_group_block_size()
{
  static const int block_size = []() -> int {
    constexpr int kDefaultBlockSize = 1024;
    const char* env_value           = std::getenv("WHOLEGRAPH_SCADA_GROUP_BLOCK_SIZE");
    if (env_value == nullptr || env_value[0] == '\0') return kDefaultBlockSize;
    if (std::strcmp(env_value, "32") == 0) return 32;
    if (std::strcmp(env_value, "64") == 0) return 64;
    if (std::strcmp(env_value, "128") == 0) return 128;
    if (std::strcmp(env_value, "256") == 0) return 256;
    if (std::strcmp(env_value, "512") == 0) return 512;
    if (std::strcmp(env_value, "1024") == 0) return 1024;
    return -1;
  }();
  return block_size;
}

inline scada_group_grid_mode get_scada_group_grid_mode()
{
  static const scada_group_grid_mode mode = []() -> scada_group_grid_mode {
    const char* env_value = std::getenv("WHOLEGRAPH_SCADA_GROUP_GRID_MODE");
    if (env_value == nullptr || env_value[0] == '\0' ||
        std::strcmp(env_value, "all") == 0) {
      return scada_group_grid_mode::all;
    }
    if (std::strcmp(env_value, "capped") == 0) return scada_group_grid_mode::capped;
    return scada_group_grid_mode::invalid;
  }();
  return mode;
}

inline const char* get_scada_group_grid_mode_name(scada_group_grid_mode mode)
{
  switch (mode) {
    case scada_group_grid_mode::capped: return "capped";
    case scada_group_grid_mode::all: return "all";
    case scada_group_grid_mode::invalid: return "invalid";
    default: return "invalid";
  }
}

inline scada_group_gather_mode get_scada_group_gather_mode()
{
  static const scada_group_gather_mode mode = []() -> scada_group_gather_mode {
    const char* env_value = std::getenv("WHOLEGRAPH_SCADA_GROUP_GATHER_MODE");
    if (env_value == nullptr || env_value[0] == '\0' ||
        std::strcmp(env_value, "auto") == 0) {
      return scada_group_gather_mode::auto_select;
    }
    if (std::strcmp(env_value, "staged") == 0) return scada_group_gather_mode::staged;
    if (std::strcmp(env_value, "direct") == 0) return scada_group_gather_mode::direct;
    if (std::strcmp(env_value, "async") == 0) return scada_group_gather_mode::async;
    return scada_group_gather_mode::invalid;
  }();
  return mode;
}

inline const char* get_scada_group_gather_mode_name(scada_group_gather_mode mode)
{
  switch (mode) {
    case scada_group_gather_mode::auto_select: return "auto";
    case scada_group_gather_mode::staged: return "staged";
    case scada_group_gather_mode::direct: return "direct";
    case scada_group_gather_mode::async: return "async";
    case scada_group_gather_mode::invalid: return "invalid";
    default: return "invalid";
  }
}

inline bool get_scada_exact_summary_enabled()
{
  static const bool enabled = []() -> bool {
    const char* env_value = std::getenv("CUGRAPH_SCADA_EXACT_SUMMARY");
    if (env_value == nullptr) return false;
    return std::strcmp(env_value, "1") == 0 || std::strcmp(env_value, "true") == 0 ||
           std::strcmp(env_value, "TRUE") == 0 || std::strcmp(env_value, "on") == 0 ||
           std::strcmp(env_value, "ON") == 0 || std::strcmp(env_value, "yes") == 0 ||
           std::strcmp(env_value, "YES") == 0;
  }();
  return enabled;
}

#if WM_SCADA_OBSERVABILITY_ENABLED
inline const char* get_scada_gather_index_trace_file()
{
  static const char* trace_file = []() -> const char* {
    const char* env_value = std::getenv("WHOLEGRAPH_SCADA_GATHER_INDEX_TRACE_FILE");
    return env_value != nullptr && env_value[0] != '\0' ? env_value : nullptr;
  }();
  return trace_file;
}

inline uint64_t next_scada_gather_index_trace_number()
{
  auto& state = get_scada_kernel_perf_state();
  std::lock_guard<std::mutex> lock(state.mu);
  return ++state.gather_index_traces;
}

template <typename IndexT>
uint64_t trace_scada_gather_indices_before_launch(const IndexT* indices,
                                                  int64_t indice_count,
                                                  cudaStream_t stream,
                                                  const char* selected_path,
                                                  unsigned sid,
                                                  uint64_t gather_invocation,
                                                  bool sample_this_call)
{
  const char* trace_path = get_scada_gather_index_trace_file();
  if (trace_path == nullptr || !sample_this_call || indice_count <= 0) return 0;

  FILE* trace_file = std::fopen(trace_path, "a");
  if (trace_file == nullptr) return 0;

  std::vector<IndexT> host_indices(static_cast<size_t>(indice_count));
  WM_CUDA_CHECK(cudaMemcpyAsync(host_indices.data(),
                                indices,
                                static_cast<size_t>(indice_count) * sizeof(IndexT),
                                cudaMemcpyDeviceToHost,
                                stream));
  WM_CUDA_CHECK(cudaStreamSynchronize(stream));

  const uint64_t trace_number = next_scada_gather_index_trace_number();
  std::fprintf(trace_file,
               "===== BEGIN SCADA GATHER INDEX TRACE "
               "trace_number=%llu rank=%d invocation=%llu selected_path=%s sid=%u "
               "indice_count=%lld =====\n",
               static_cast<unsigned long long>(trace_number),
               get_scada_rank(),
               static_cast<unsigned long long>(gather_invocation),
               selected_path,
               sid,
               static_cast<long long>(indice_count));
  for (int64_t output_idx = 0; output_idx < indice_count; ++output_idx) {
    std::fprintf(trace_file,
                 "trace_number=%llu rank=%d invocation=%llu sid=%u "
                 "output_idx=%lld embedding_table_idx=%lld\n",
                 static_cast<unsigned long long>(trace_number),
                 get_scada_rank(),
                 static_cast<unsigned long long>(gather_invocation),
                 sid,
                 static_cast<long long>(output_idx),
                 static_cast<long long>(host_indices[static_cast<size_t>(output_idx)]));
  }
  std::fprintf(trace_file,
               "===== END SCADA GATHER INDEX TRACE "
               "trace_number=%llu rank=%d invocation=%llu indice_count=%lld =====\n",
               static_cast<unsigned long long>(trace_number),
               get_scada_rank(),
               static_cast<unsigned long long>(gather_invocation),
               static_cast<long long>(indice_count));
  std::fclose(trace_file);

  std::printf(
    "[SCADA group_kernel_trace][rank=%d][gather] trace_number=%llu invocation=%llu "
    "selected_path=%s sid=%u indice_count=%lld trace_file=%s\n",
    get_scada_rank(),
    static_cast<unsigned long long>(trace_number),
    static_cast<unsigned long long>(gather_invocation),
    selected_path,
    sid,
    static_cast<long long>(indice_count),
    trace_path);
  std::fflush(stdout);
  return trace_number;
}
#endif

inline int get_scada_rank()
{
  static const int rank = []() -> int {
    auto parse_env_int = [](const char* name) -> int {
      const char* env_value = std::getenv(name);
      if (env_value == nullptr || env_value[0] == '\0') return -1;
      char* end_ptr = nullptr;
      long parsed   = std::strtol(env_value, &end_ptr, 10);
      if (end_ptr == env_value || *end_ptr != '\0') return -1;
      return static_cast<int>(parsed);
    };
    int rank = parse_env_int("RANK");
    if (rank != -1) return rank;
    return parse_env_int("LOCAL_RANK");
  }();
  return rank;
}

inline const char* get_scada_dtype_name(scada_dtype_t dtype)
{
  switch (dtype) {
    case SCADA_DT_4K: return "4K";
    case SCADA_DT_2K: return "2K";
    case SCADA_DT_1K: return "1K";
    case SCADA_DT_512B: return "512B";
    case SCADA_DT_UNKNOWN: return "unknown";
    default: return "invalid";
  }
}

inline const char* get_wholememory_dtype_name(wholememory_dtype_t dtype)
{
  switch (dtype) {
    case WHOLEMEMORY_DT_FLOAT: return "float32";
    case WHOLEMEMORY_DT_HALF: return "float16";
    case WHOLEMEMORY_DT_DOUBLE: return "float64";
    case WHOLEMEMORY_DT_BF16: return "bfloat16";
    case WHOLEMEMORY_DT_INT: return "int32";
    case WHOLEMEMORY_DT_INT64: return "int64";
    case WHOLEMEMORY_DT_INT16: return "int16";
    case WHOLEMEMORY_DT_INT8: return "int8";
    case WHOLEMEMORY_DT_UNKNOWN: return "unknown";
    default: return "invalid";
  }
}

inline bool should_sample_gather(uint64_t* gather_seen_invocation)
{
  const uint64_t kSampleEvery     = get_scada_sample_every();
  auto& state                      = get_scada_kernel_perf_state();
  std::lock_guard<std::mutex> lock(state.mu);
  if (!state.wallclock_started) {
    state.wallclock_start   = std::chrono::steady_clock::now();
    state.wallclock_started = true;
  }
  state.gather_seen++;
  *gather_seen_invocation = state.gather_seen;
  return (state.gather_seen % kSampleEvery) == 0;
}

inline bool should_sample_scatter(uint64_t* scatter_seen_invocation)
{
  const uint64_t kSampleEvery     = get_scada_sample_every();
  auto& state                      = get_scada_kernel_perf_state();
  std::lock_guard<std::mutex> lock(state.mu);
  if (!state.wallclock_started) {
    state.wallclock_start   = std::chrono::steady_clock::now();
    state.wallclock_started = true;
  }
  state.scatter_seen++;
  *scatter_seen_invocation = state.scatter_seen;
  return (state.scatter_seen % kSampleEvery) == 0;
}

inline void print_scada_gather_perf(const char* mode,
                                    uint64_t gather_seen_invocation,
                                    int64_t indice_count,
                                    int64_t embedding_width,
                                    uint64_t read_elements,
                                    size_t read_bytes,
                                    float elapsed_ms)
{
  double elapsed_s = static_cast<double>(elapsed_ms) / 1000.0;
  double sample_bw = elapsed_s > 0.0 ? static_cast<double>(read_bytes) / elapsed_s / 1.0e9 : 0.0;

  auto& state = get_scada_kernel_perf_state();
  uint64_t sample_idx             = 0;
  double sampled_avg_active_bw_gb = 0.0;
  {
    std::lock_guard<std::mutex> lock(state.mu);
    state.gather_samples++;
    state.gather_sampled_total_ms += static_cast<double>(elapsed_ms);
    state.gather_sampled_bytes += static_cast<uint64_t>(read_bytes);
    sample_idx = state.gather_samples;
    sampled_avg_active_bw_gb =
      state.gather_sampled_total_ms > 0.0
        ? static_cast<double>(state.gather_sampled_bytes) /
            (state.gather_sampled_total_ms / 1000.0) / 1.0e9
        : 0.0;
  }

  std::printf(
    "[SCADA perf][rank=%d][gather][%s] invocation=%llu sample=%llu rows=%lld width=%lld reads=%llu "
    "time_ms=%.3f sample_bw=%.3fGB/s sampled_avg_active_bw=%.3fGB/s\n",
    get_scada_rank(),
    mode,
    static_cast<unsigned long long>(gather_seen_invocation),
    static_cast<unsigned long long>(sample_idx),
    static_cast<long long>(indice_count),
    static_cast<long long>(embedding_width),
    static_cast<unsigned long long>(read_elements),
    static_cast<double>(elapsed_ms),
    sample_bw,
    sampled_avg_active_bw_gb);
  std::fflush(stdout);
}

inline void print_scada_scatter_perf(uint64_t scatter_seen_invocation,
                                     int64_t indice_count,
                                     int64_t embedding_width,
                                     uint64_t write_elements,
                                     size_t write_bytes,
                                     float elapsed_ms)
{
  double elapsed_s = static_cast<double>(elapsed_ms) / 1000.0;
  double sample_bw = elapsed_s > 0.0 ? static_cast<double>(write_bytes) / elapsed_s / 1.0e9 : 0.0;

  auto& state = get_scada_kernel_perf_state();
  uint64_t sample_idx             = 0;
  double sampled_avg_active_bw_gb = 0.0;
  {
    std::lock_guard<std::mutex> lock(state.mu);
    state.scatter_samples++;
    state.scatter_sampled_total_ms += static_cast<double>(elapsed_ms);
    state.scatter_sampled_bytes += static_cast<uint64_t>(write_bytes);
    sample_idx = state.scatter_samples;
    sampled_avg_active_bw_gb =
      state.scatter_sampled_total_ms > 0.0
        ? static_cast<double>(state.scatter_sampled_bytes) /
            (state.scatter_sampled_total_ms / 1000.0) / 1.0e9
        : 0.0;
  }

  std::printf(
    "[SCADA perf][rank=%d][scatter] invocation=%llu sample=%llu rows=%lld width=%lld writes=%llu "
    "time_ms=%.3f sample_bw=%.3fGB/s sampled_avg_active_bw=%.3fGB/s\n",
    get_scada_rank(),
    static_cast<unsigned long long>(scatter_seen_invocation),
    static_cast<unsigned long long>(sample_idx),
    static_cast<long long>(indice_count),
    static_cast<long long>(embedding_width),
    static_cast<unsigned long long>(write_elements),
    static_cast<double>(elapsed_ms),
    sample_bw,
    sampled_avg_active_bw_gb);
  std::fflush(stdout);
}

}  // namespace
#endif  // !__CUDACC_RTC__

// Bound register allocation so independent page requests from multiple CTAs can overlap.
// Staged group kernels keep page-sized records in shared memory, so use a lower portable target.
constexpr int kScadaSpanMinBlocksPerSm         = 8;
constexpr int kScadaStagedGroupMinBlocksPerSm  = 2;
constexpr int kScadaDirectGroupMinThreadsPerSm = 1024;

template <int BLOCK_SIZE>
struct direct_group_launch_config {
  static_assert(BLOCK_SIZE == 32 || BLOCK_SIZE == 64 || BLOCK_SIZE == 128 ||
                  BLOCK_SIZE == 256 || BLOCK_SIZE == 512 || BLOCK_SIZE == 1024,
                "direct SCADA group block size must be 32, 64, 128, 256, 512, or 1024");
  static constexpr int kMinBlocksPerSm = kScadaDirectGroupMinThreadsPerSm / BLOCK_SIZE;
};

/*
template <int N>
struct IsPowerOfTwo {
  static constexpr bool value = (N > 0) && ((N & (N - 1)) == 0);
}; */

template <typename EmbeddingT,
          typename IndexT,
          typename OutputT,
          typename SpanT,
          int SUB_WARP_SIZE = 32,
          int ALIGNMENT     = 1>
__launch_bounds__(128, kScadaSpanMinBlocksPerSm) __global__ void gather_func_scada_kernel(
  SpanT span,
  size_t ele_offset,
  wholememory_matrix_description_t embedding_desc,
  const IndexT* indices,
  int64_t indice_count,
  OutputT* output,
  wholememory_matrix_description_t output_desc)

{
  static_assert(ALIGNMENT == 1, "scada doesn't support vectorize load.\n");
  static_assert(IsPowerOfTwo<SUB_WARP_SIZE>::value && SUB_WARP_SIZE <= 32,
                "SUB_WARP_SIZE must be the power of 2,and smaller than 32.");

  auto block = cooperative_groups::this_thread_block();

  auto subwarp     = cooperative_groups::tiled_partition<SUB_WARP_SIZE>(block);
  int sub_warp_id  = subwarp.meta_group_size() * blockIdx.x + subwarp.meta_group_rank();
  int sub_warp_num = subwarp.meta_group_size() * gridDim.x;

  int lane_id_in_sub_warp = subwarp.thread_rank();

  int embedding_size       = embedding_desc.sizes[1];
  int64_t embedding_stride = embedding_desc.stride;
  int64_t output_stride    = output_desc.stride;

  for (int64_t output_idx = sub_warp_id; output_idx < indice_count; output_idx += sub_warp_num) {
    OutputT* output_ptr        = output + output_desc.storage_offset + output_stride * output_idx;
    IndexT embedding_table_idx = indices[output_idx];
    if (embedding_table_idx < 0) continue;
    // -span_ref.ele_offset. which usually equal 0
    int64_t embedding_offset =
      embedding_desc.storage_offset + embedding_table_idx * embedding_stride - ele_offset;

    for (int emb_idx = lane_id_in_sub_warp; emb_idx < embedding_size; emb_idx += SUB_WARP_SIZE) {
      EmbeddingT embedding_ele = span[embedding_offset + emb_idx];
      *(output_ptr + emb_idx)  = convert_type<EmbeddingT, OutputT>(embedding_ele);
    }
  }
}


// Staged group blocks hold one page per tile in shared memory, within a 32 KiB budget.
constexpr int staged_group_block_size(int page_bytes, int tile_size, int max_block_size)
{
  int tiles_by_threads       = max_block_size / tile_size;
  int tiles_by_shared_memory = 32 * 1024 / page_bytes;
  return (tiles_by_threads < tiles_by_shared_memory ? tiles_by_threads : tiles_by_shared_memory) *
         tile_size;
}

template <typename PageT, int TILE_SIZE, int MAX_BLOCK_SIZE = 128>
struct staged_group_launch_config {
  static_assert(MAX_BLOCK_SIZE == 32 || MAX_BLOCK_SIZE == 64 || MAX_BLOCK_SIZE == 128 ||
                  MAX_BLOCK_SIZE == 256 || MAX_BLOCK_SIZE == 512 || MAX_BLOCK_SIZE == 1024,
                "staged SCADA group maximum block size must be 32, 64, 128, 256, 512, or 1024");
  static constexpr int kBlockSize =
    staged_group_block_size(static_cast<int>(sizeof(PageT)), TILE_SIZE, MAX_BLOCK_SIZE);

  static_assert(kBlockSize >= 32, "staged group block must contain at least one physical warp");
};

template <typename EmbeddingT,
          typename IndexT,
          typename OutputT,
          typename EmbeddingPageT,
          typename PortalPtrT,
          int BLOCK_SIZE = 128,
          int SUB_WARP_SIZE = 32>
__launch_bounds__(BLOCK_SIZE,
                  direct_group_launch_config<BLOCK_SIZE>::kMinBlocksPerSm) __global__ void
cooperative_gather_direct_func_scada_kernel(
  PortalPtrT portal,
  unsigned sid,
  size_t ele_offset,
  wholememory_matrix_description_t embedding_desc,
  const IndexT* indices,
  int64_t indice_count,
  OutputT* output,
  wholememory_matrix_description_t output_desc)
{
  static_assert(cuda::std::is_same<EmbeddingT, OutputT>::value,
                "direct cooperative gather requires identical storage and output types");
  static_assert(IsPowerOfTwo<SUB_WARP_SIZE>::value && SUB_WARP_SIZE >= 4 &&
                  SUB_WARP_SIZE <= 32,
                "direct cooperative SCADA gather requires a 4, 8, 16, or 32-thread tile");
  static_assert(BLOCK_SIZE % SUB_WARP_SIZE == 0,
                "block size must contain an integral number of tiles");

  auto block = cooperative_groups::this_thread_block();
  auto tile  = cooperative_groups::tiled_partition<SUB_WARP_SIZE>(block);

  int tile_id    = tile.meta_group_size() * blockIdx.x + tile.meta_group_rank();
  int tile_count = tile.meta_group_size() * gridDim.x;

  int64_t embedding_stride = embedding_desc.stride;
  int64_t output_stride    = output_desc.stride;

  for (int64_t output_idx = tile_id; output_idx < indice_count; output_idx += tile_count) {
    IndexT embedding_table_idx = indices[output_idx];
    if (embedding_table_idx < 0) continue;

    int64_t embedding_offset =
      embedding_desc.storage_offset + embedding_table_idx * embedding_stride - ele_offset;
    int64_t embedding_record_offset = embedding_offset / embedding_stride;
    OutputT* output_ptr =
      output + output_desc.storage_offset + output_stride * output_idx;
    auto& output_page = *reinterpret_cast<EmbeddingPageT*>(output_ptr);

    portal
      ->get_group(
        tile, {static_cast<unsigned long>(embedding_record_offset), sid}, output_page)
      .ok();
    tile.sync();
  }
}

template <typename EmbeddingT,
          typename IndexT,
          typename OutputT,
          typename EmbeddingPageT,
          typename PortalPtrT,
          int BLOCK_SIZE = 128,
          int SUB_WARP_SIZE = 32>
__launch_bounds__(BLOCK_SIZE) __global__ void cooperative_gather_async_func_scada_kernel(
  PortalPtrT portal,
  unsigned sid,
  size_t ele_offset,
  wholememory_matrix_description_t embedding_desc,
  const IndexT* indices,
  int64_t indice_count,
  OutputT* output,
  wholememory_matrix_description_t output_desc)
{
  static_assert(cuda::std::is_same<EmbeddingT, OutputT>::value,
                "async cooperative gather requires identical storage and output types");
  static_assert(IsPowerOfTwo<SUB_WARP_SIZE>::value && SUB_WARP_SIZE >= 4 &&
                  SUB_WARP_SIZE <= 32,
                "async cooperative SCADA gather requires a 4, 8, 16, or 32-thread tile");
  static_assert(BLOCK_SIZE % SUB_WARP_SIZE == 0,
                "block size must contain an integral number of tiles");

  __shared__ __align__(alignof(scada::swap::apply_sm::state_t))
    unsigned char state_storage[BLOCK_SIZE * sizeof(scada::swap::apply_sm::state_t)];
  auto* all_states = reinterpret_cast<scada::swap::apply_sm::state_t*>(state_storage);

  auto block = cooperative_groups::this_thread_block();
  auto tile  = cooperative_groups::tiled_partition<SUB_WARP_SIZE>(block);

  const unsigned lane      = tile.thread_rank();
  const unsigned tile_base = tile.meta_group_rank() * SUB_WARP_SIZE;
  auto* states             = all_states + tile_base;

  const int64_t output_base = static_cast<int64_t>(blockIdx.x) * BLOCK_SIZE;
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * BLOCK_SIZE;
  auto* output_pages =
    reinterpret_cast<EmbeddingPageT*>(output + output_desc.storage_offset);

  for (int64_t block_output_idx = output_base; block_output_idx < indice_count;
       block_output_idx += grid_stride) {
    const int64_t output_idx = block_output_idx + static_cast<int64_t>(threadIdx.x);
    bool active = output_idx < indice_count;
    IndexT embedding_table_idx = active ? indices[output_idx] : IndexT{0};
    active                       = active && embedding_table_idx >= 0;

    int64_t embedding_record_offset = 0;
    if (active) {
      int64_t embedding_offset =
        embedding_desc.storage_offset + embedding_table_idx * embedding_desc.stride - ele_offset;
      embedding_record_offset = embedding_offset / embedding_desc.stride;
    }

    new (&states[lane]) scada::swap::apply_sm::state_t();
    block.sync();

    using PortalT = typename cuda::std::remove_pointer<PortalPtrT>::type;
    typename PortalT::index_type index{
      .offset = static_cast<cuda::std::uint64_t>(embedding_record_offset),
      .id     = static_cast<cuda::std::uint16_t>(sid),
    };

    const int64_t tile_output_idx = block_output_idx + static_cast<int64_t>(tile_base);
    const int64_t safe_tile_output_idx =
      tile_output_idx < indice_count ? tile_output_idx : 0;
    auto* records = output_pages + safe_tile_output_idx;

    auto callback =
      [&](auto& callback_group,
          EmbeddingPageT& destination,
          unsigned request_slot) noexcept {
        (void)callback_group;
        (void)destination;
        (void)request_slot;
      };
    auto apply_result =
      portal->template coop_apply_target<SUB_WARP_SIZE, BLOCK_SIZE>(
        tile, states, index, records, callback, active);

    bool failed    = apply_result.is_err() || (active && states[lane].is_invalid());
    bool any_failed = tile.ballot(failed) != 0;
    if (lane == 0 && any_failed) {
      printf("SCADA coop_apply_target gather failed in block %u tile %u\n",
             blockIdx.x,
             tile.meta_group_rank());
    }
    tile.sync();
    block.sync();
  }
}

template <typename EmbeddingT,
          typename IndexT,
          typename OutputT,
          typename EmbeddingPageT,
          typename PortalPtrT,
          int BLOCK_SIZE = 128,
          int SUB_WARP_SIZE = 32>
__launch_bounds__(BLOCK_SIZE,
                  kScadaStagedGroupMinBlocksPerSm) __global__ void
cooperative_gather_func_scada_kernel(
  PortalPtrT portal,
  unsigned sid,
  size_t ele_offset,
  wholememory_matrix_description_t embedding_desc,
  const IndexT* indices,
  int64_t indice_count,
  OutputT* output,
  wholememory_matrix_description_t output_desc)
{
  __shared__ EmbeddingPageT page_values[BLOCK_SIZE / SUB_WARP_SIZE];

  static_assert(IsPowerOfTwo<SUB_WARP_SIZE>::value && SUB_WARP_SIZE >= 4 &&
                  SUB_WARP_SIZE <= 32,
                "staged cooperative SCADA gather requires a 4, 8, 16, or 32-thread tile");
  static_assert(BLOCK_SIZE % SUB_WARP_SIZE == 0,
                "block size must contain an integral number of tiles");

  auto block = cooperative_groups::this_thread_block();
  auto tile  = cooperative_groups::tiled_partition<SUB_WARP_SIZE>(block);

  int tile_rank  = tile.meta_group_rank();
  int tile_id    = tile.meta_group_size() * blockIdx.x + tile_rank;
  int tile_count = tile.meta_group_size() * gridDim.x;
  int lane       = tile.thread_rank();

  int embedding_size       = embedding_desc.sizes[1];
  int64_t embedding_stride = embedding_desc.stride;
  int64_t output_stride    = output_desc.stride;

  for (int64_t output_idx = tile_id; output_idx < indice_count; output_idx += tile_count) {
    IndexT embedding_table_idx = indices[output_idx];
    if (embedding_table_idx < 0) continue;

    int64_t embedding_offset =
      embedding_desc.storage_offset + embedding_table_idx * embedding_stride - ele_offset;
    int64_t embedding_record_offset = embedding_offset / embedding_stride;
    int64_t column_offset           = embedding_offset % embedding_stride;
    if (column_offset < 0) column_offset += embedding_stride;

    EmbeddingPageT& page_value = page_values[tile_rank];
    portal
      ->get_group(
        tile, {static_cast<unsigned long>(embedding_record_offset), sid}, page_value)
      .ok();
    tile.sync();

    OutputT* output_ptr =
      output + output_desc.storage_offset + output_stride * output_idx;
    const auto* page_value_ptr = reinterpret_cast<const EmbeddingT*>(&page_value);
    for (int emb_idx = lane; emb_idx < embedding_size; emb_idx += SUB_WARP_SIZE) {
      output_ptr[emb_idx] =
        convert_type<EmbeddingT, OutputT>(page_value_ptr[column_offset + emb_idx]);
    }
    tile.sync();
  }
}

#if !defined(__CUDACC_RTC__)
template <typename EmbeddingT, typename IndexT, typename OutputT, typename PageT, typename PortalPtrT>
using cooperative_gather_kernel_fn_t = void (*)(PortalPtrT,
                                                 unsigned,
                                                 size_t,
                                                 wholememory_matrix_description_t,
                                                 const IndexT*,
                                                 int64_t,
                                                 OutputT*,
                                                 wholememory_matrix_description_t);

template <int BLOCK_SIZE,
          typename EmbeddingT,
          typename IndexT,
          typename OutputT,
          typename PageT,
          typename PortalPtrT>
cooperative_gather_kernel_fn_t<EmbeddingT, IndexT, OutputT, PageT, PortalPtrT>
select_direct_group_gather_kernel(int tile_size)
{
  switch (tile_size) {
    case 4:
      return cooperative_gather_direct_func_scada_kernel<
        EmbeddingT, IndexT, OutputT, PageT, PortalPtrT, BLOCK_SIZE, 4>;
    case 8:
      return cooperative_gather_direct_func_scada_kernel<
        EmbeddingT, IndexT, OutputT, PageT, PortalPtrT, BLOCK_SIZE, 8>;
    case 16:
      return cooperative_gather_direct_func_scada_kernel<
        EmbeddingT, IndexT, OutputT, PageT, PortalPtrT, BLOCK_SIZE, 16>;
    case 32:
      return cooperative_gather_direct_func_scada_kernel<
        EmbeddingT, IndexT, OutputT, PageT, PortalPtrT, BLOCK_SIZE, 32>;
    default: return nullptr;
  }
}

template <int BLOCK_SIZE,
          typename EmbeddingT,
          typename IndexT,
          typename OutputT,
          typename PageT,
          typename PortalPtrT>
cooperative_gather_kernel_fn_t<EmbeddingT, IndexT, OutputT, PageT, PortalPtrT>
select_async_group_gather_kernel(int tile_size)
{
  switch (tile_size) {
    case 4:
      return cooperative_gather_async_func_scada_kernel<
        EmbeddingT, IndexT, OutputT, PageT, PortalPtrT, BLOCK_SIZE, 4>;
    case 8:
      return cooperative_gather_async_func_scada_kernel<
        EmbeddingT, IndexT, OutputT, PageT, PortalPtrT, BLOCK_SIZE, 8>;
    case 16:
      return cooperative_gather_async_func_scada_kernel<
        EmbeddingT, IndexT, OutputT, PageT, PortalPtrT, BLOCK_SIZE, 16>;
    case 32:
      return cooperative_gather_async_func_scada_kernel<
        EmbeddingT, IndexT, OutputT, PageT, PortalPtrT, BLOCK_SIZE, 32>;
    default: return nullptr;
  }
}

template <int MAX_BLOCK_SIZE,
          typename EmbeddingT,
          typename IndexT,
          typename OutputT,
          typename PageT,
          typename PortalPtrT>
cooperative_gather_kernel_fn_t<EmbeddingT, IndexT, OutputT, PageT, PortalPtrT>
select_staged_group_gather_kernel(int tile_size, int* block_size)
{
  switch (tile_size) {
    case 4: {
      using Config = staged_group_launch_config<PageT, 4, MAX_BLOCK_SIZE>;
      *block_size  = Config::kBlockSize;
      return cooperative_gather_func_scada_kernel<
        EmbeddingT, IndexT, OutputT, PageT, PortalPtrT, Config::kBlockSize, 4>;
    }
    case 8: {
      using Config = staged_group_launch_config<PageT, 8, MAX_BLOCK_SIZE>;
      *block_size  = Config::kBlockSize;
      return cooperative_gather_func_scada_kernel<
        EmbeddingT, IndexT, OutputT, PageT, PortalPtrT, Config::kBlockSize, 8>;
    }
    case 16: {
      using Config = staged_group_launch_config<PageT, 16, MAX_BLOCK_SIZE>;
      *block_size  = Config::kBlockSize;
      return cooperative_gather_func_scada_kernel<
        EmbeddingT, IndexT, OutputT, PageT, PortalPtrT, Config::kBlockSize, 16>;
    }
    case 32: {
      using Config = staged_group_launch_config<PageT, 32, MAX_BLOCK_SIZE>;
      *block_size  = Config::kBlockSize;
      return cooperative_gather_func_scada_kernel<
        EmbeddingT, IndexT, OutputT, PageT, PortalPtrT, Config::kBlockSize, 32>;
    }
    default: return nullptr;
  }
}

#ifdef WHOLEGRAPH_SCADA_NVRTC
// Compiles wholememory_ops::kernel<FirstT, IndexT, SecondT, params> with NVRTC. params can use
// NvrtcPage_ (ValueT) and NvrtcPortal_ (the portal PortalPtrT points to).
template <typename ValueT, typename PortalPtrT, typename FirstT, typename IndexT, typename SecondT>
CUfunction get_nvrtc_kernel(const char* kernel, const std::string& params)
{
  constexpr size_t cl_size = scada_nvme_page_size / sizeof(ValueT);
  static_assert(std::is_same_v<std::remove_pointer_t<PortalPtrT>,
                               scada::swap::portal<ValueT,
                                                   cl_size,
                                                   scada::device_type::cuda,
                                                   gdakis::thread_scope_device,
                                                   scada_num_auto_batch_buffers>>,
                "NvrtcPortal_ does not match the portal type");
  using scada_nvrtc::type_name;
  std::string declarations =
    scada_nvrtc::portal_declarations<ValueT, std::remove_pointer_t<PortalPtrT>>(
      cl_size, scada_num_auto_batch_buffers);
  std::string name = std::string("wholememory_ops::") + kernel + "<" + type_name<FirstT>() + ", " +
                     type_name<IndexT>() + ", " + type_name<SecondT>() + ", " + params + ">";
  std::string error;
  CUfunction fn = scada_nvrtc::get_kernel(declarations, name, &error);
  WHOLEMEMORY_EXPECTS(fn != nullptr,
                      "NVRTC compilation of %s failed (log on stderr): %s",
                      name.c_str(),
                      error.c_str());
  return fn;
}

inline int nvrtc_max_blocks_per_sm(CUfunction fn, int block_size)
{
  int blocks = 0;
  CUresult r = cuOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, block_size, 0);
  WHOLEMEMORY_EXPECTS(r == CUDA_SUCCESS,
                      "cuOccupancyMaxActiveBlocksPerMultiprocessor: error %d",
                      static_cast<int>(r));
  return blocks;
}

// Launches fn like aot_kernel<<<grid, block, 0, stream>>>(args...), converting args to the
// parameter types of the AOT kernel, which the NVRTC kernel shares.
template <typename... Params, typename... Args>
void launch_nvrtc_kernel(
  void (*)(Params...), CUfunction fn, int grid, int block, cudaStream_t stream, Args&&... args)
{
  std::tuple<Params...> params(std::forward<Args>(args)...);
  std::apply(
    [&](auto&... p) {
      void* ptrs[] = {&p...};
      CUresult r   = cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, stream, ptrs, nullptr);
      WHOLEMEMORY_EXPECTS(r == CUDA_SUCCESS, "cuLaunchKernel: error %d", static_cast<int>(r));
    },
    params);
}

// Threads per embedding of the span kernels, as chosen for the AOT kernels.
inline int nvrtc_span_sub_warp_size(int64_t embedding_columns)
{
  int size = 32;
  while (size > 1 && size > embedding_columns) {
    size /= 2;
  }
  return size;
}
#endif


template <typename EmbeddingT, typename IndexT, typename OutputT>
void scada_gather_temp_func(wholememory_span_ref_t embedding_span_ref,
                            wholememory_matrix_description_t embedding_desc,
                            void* indices,
                            int64_t indice_count,
                            void* output,
                            wholememory_matrix_description_t output_desc,
                            cudaStream_t stream,
                            int gather_sms)
{
  WHOLEMEMORY_CHECK(embedding_span_ref.dtype == embedding_desc.dtype);

  using ScadaRefType = ReferScadaStoreType<EmbeddingT>;
  using SpanT        = typename ScadaRefType::SpanType;

  WHOLEMEMORY_EXPECTS(output_desc.sizes[0] == indice_count,
                      "gather_func, output shape[0]=%ld, but indice_count=%ld",
                      output_desc.sizes[0],
                      indice_count);
  if (indice_count == 0 || embedding_desc.sizes[1] == 0) return;

  void (*kernel_fn)(SpanT,
                    size_t,
                    wholememory_matrix_description_t,
                    const IndexT*,
                    int64_t,
                    OutputT*,
                    wholememory_matrix_description_t) = nullptr;
  int threads_per_embedding                           = 32;
  
#ifdef WHOLEGRAPH_SCADA_NVRTC
  using PortalPtrT = typename ScadaRefType::PortalPtrType;
  static_assert(std::is_same_v<SpanT, typename std::remove_pointer_t<PortalPtrT>::span>);
  threads_per_embedding = nvrtc_span_sub_warp_size(embedding_desc.sizes[1]);
  CUfunction nvrtc_fn   = get_nvrtc_kernel<EmbeddingT, PortalPtrT, EmbeddingT, IndexT, OutputT>(
    "gather_func_scada_kernel", "NvrtcPortal_::span, " + std::to_string(threads_per_embedding));
#else
  if (embedding_desc.sizes[1] >= 32) {
    kernel_fn             = gather_func_scada_kernel<EmbeddingT, IndexT, OutputT, SpanT, 32>;
    threads_per_embedding = 32;
  } else if (embedding_desc.sizes[1] < 32 && embedding_desc.sizes[1] >= 16) {
    kernel_fn             = gather_func_scada_kernel<EmbeddingT, IndexT, OutputT, SpanT, 16>;
    threads_per_embedding = 16;
  } else if (embedding_desc.sizes[1] < 16 && embedding_desc.sizes[1] >= 8) {
    kernel_fn             = gather_func_scada_kernel<EmbeddingT, IndexT, OutputT, SpanT, 8>;
    threads_per_embedding = 8;
  } else if (embedding_desc.sizes[1] < 8 && embedding_desc.sizes[1] >= 4) {
    kernel_fn             = gather_func_scada_kernel<EmbeddingT, IndexT, OutputT, SpanT, 4>;
    threads_per_embedding = 4;
  } else if (embedding_desc.sizes[1] < 4 && embedding_desc.sizes[1] >= 2) {
    kernel_fn             = gather_func_scada_kernel<EmbeddingT, IndexT, OutputT, SpanT, 2>;
    threads_per_embedding = 2;
  } else {
    kernel_fn             = gather_func_scada_kernel<EmbeddingT, IndexT, OutputT, SpanT, 1>;
    threads_per_embedding = 1;
  }
#endif

  int block_size        = 128;
  int max_blocks_per_sm = 8;
#ifdef WHOLEGRAPH_SCADA_NVRTC
  max_blocks_per_sm = nvrtc_max_blocks_per_sm(nvrtc_fn, block_size);
#else
  WM_CUDA_CHECK(
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, kernel_fn, block_size, 0));
#endif

  int sm_count  = 100;
  int device_id = 0;
  WM_CUDA_CHECK(cudaGetDevice(&device_id));
  WM_CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device_id));

  // block_count = indice_count > 1568 ? 1568 : indice_count;
  int min_embedding_per_block = block_size / threads_per_embedding;
  int block_count = min((int)(indice_count + min_embedding_per_block - 1) / min_embedding_per_block,
                        sm_count * max_blocks_per_sm * 4);
  if (gather_sms != -1) block_count = gather_sms * max_blocks_per_sm;

#if WM_SCADA_OBSERVABILITY_ENABLED
  record_scada_gather_access(false,
                             false,
                             false,
                             static_cast<size_t>(embedding_desc.stride) * sizeof(EmbeddingT),
                             sizeof(EmbeddingT),
                             static_cast<size_t>(threads_per_embedding));
  uint64_t gather_invocation  = 0;
  bool sample_this_call       = should_sample_gather(&gather_invocation);
  bool exact_summary_enabled  = get_scada_exact_summary_enabled();
  bool time_this_call         = sample_this_call || exact_summary_enabled;
  scada_timing_events* events = nullptr;
  if (time_this_call) {
    events = &get_scada_timing_events();
    WM_CUDA_CHECK(cudaEventRecord(events->start, stream));
  }
#endif
#ifdef WHOLEGRAPH_SCADA_NVRTC
  launch_nvrtc_kernel(kernel_fn,
                      nvrtc_fn,
                      block_count,
                      block_size,
                      stream,
                      *(static_cast<SpanT*>(embedding_span_ref.span_pointer)),
                      embedding_span_ref.ele_offset,
                      embedding_desc,
                      static_cast<const IndexT*>(indices),
                      indice_count,
                      static_cast<OutputT*>(output),
                      output_desc);
#else
  kernel_fn<<<block_count, block_size, 0, stream>>>(*(static_cast<SpanT *>(embedding_span_ref.span_pointer)),
                                                    embedding_span_ref.ele_offset,
                                                    embedding_desc,
                                                    static_cast<const IndexT*>(indices),
                                                    indice_count,
                                                    static_cast<OutputT*>(output),
                                                    output_desc);
#endif
  WM_CUDA_CHECK(cudaGetLastError());
#if WM_SCADA_OBSERVABILITY_ENABLED
  uint64_t rw_elements = static_cast<uint64_t>(indice_count) *
                         static_cast<uint64_t>(embedding_desc.sizes[1]);
  size_t read_bytes = static_cast<size_t>(rw_elements) * sizeof(EmbeddingT);
  {
    auto& state = get_scada_kernel_perf_state();
    std::lock_guard<std::mutex> lock(state.mu);
    state.gather_all_bytes += static_cast<uint64_t>(read_bytes);
  }
  if (!time_this_call) return;
  WM_CUDA_CHECK(cudaEventRecord(events->stop, stream));
  WM_CUDA_CHECK(cudaEventSynchronize(events->stop));
  float kernel_elapsed_ms = 0.0f;
  WM_CUDA_CHECK(cudaEventElapsedTime(&kernel_elapsed_ms, events->start, events->stop));
  {
    auto& state = get_scada_kernel_perf_state();
    std::lock_guard<std::mutex> lock(state.mu);
    state.gather_timed_invocations++;
    state.gather_timed_total_ms += static_cast<double>(kernel_elapsed_ms);
  }
  if (sample_this_call) {
    print_scada_gather_perf("span",
                            gather_invocation,
                            indice_count,
                            embedding_desc.sizes[1],
                            rw_elements,
                            read_bytes,
                            kernel_elapsed_ms);
  }
#endif
}


template <typename EmbeddingT, typename IndexT, typename OutputT, typename ScadaValueType>
void scada_cooperative_gather_temp_func(wholememory_span_ref_t embedding_span_ref,
                            wholememory_matrix_description_t embedding_desc,
                            void* indices,
                            int64_t indice_count,
                            void* output,
                            wholememory_matrix_description_t output_desc,
                            cudaStream_t stream,
                            int gather_sms,
                            scada_dtype_t scada_dtype)
{
  WHOLEMEMORY_CHECK(embedding_span_ref.dtype == embedding_desc.dtype);

  using ScadaRefType = ReferScadaStoreType<ScadaValueType>;
  using PortalPtrT   = typename ScadaRefType::PortalPtrType;

  WHOLEMEMORY_EXPECTS(output_desc.sizes[0] == indice_count,
                      "gather_func, output shape[0]=%ld, but indice_count=%ld",
                      output_desc.sizes[0],
                      indice_count);
  WHOLEMEMORY_EXPECTS(embedding_desc.stride > 0, "embedding stride must be positive");
  int64_t local_storage_offset =
    embedding_desc.storage_offset - static_cast<int64_t>(embedding_span_ref.ele_offset);
  int64_t column_offset = local_storage_offset % embedding_desc.stride;
  if (column_offset < 0) column_offset += embedding_desc.stride;
  WHOLEMEMORY_EXPECTS(
    static_cast<size_t>(column_offset + embedding_desc.sizes[1]) * sizeof(EmbeddingT) <=
      sizeof(ScadaValueType),
    "embedding row view exceeds SCADA record size");
  if (indice_count == 0 || embedding_desc.sizes[1] == 0) return;

  bool direct_vec_copy_eligible = false;
  bool async_apply_eligible     = false;
  if constexpr (std::is_same<EmbeddingT, OutputT>::value) {
    const auto* output_start =
      static_cast<const OutputT*>(output) + output_desc.storage_offset;
    const size_t record_alignment = alignof(ScadaValueType);
    direct_vec_copy_eligible =
      column_offset == 0 &&
      static_cast<size_t>(embedding_desc.sizes[1]) * sizeof(EmbeddingT) ==
        sizeof(ScadaValueType) &&
      static_cast<size_t>(embedding_desc.stride) * sizeof(EmbeddingT) ==
        sizeof(ScadaValueType) &&
      output_desc.sizes[1] == embedding_desc.sizes[1] &&
      output_desc.stride >= output_desc.sizes[1] &&
      reinterpret_cast<uintptr_t>(output_start) % record_alignment == 0 &&
      static_cast<size_t>(output_desc.stride) * sizeof(OutputT) % record_alignment == 0;
    async_apply_eligible =
      direct_vec_copy_eligible && output_desc.stride == output_desc.sizes[1];
  }

  int requested_tile_size = get_scada_group_tile_size();
  WHOLEMEMORY_EXPECTS(
    requested_tile_size == 4 || requested_tile_size == 8 || requested_tile_size == 16 ||
      requested_tile_size == 32,
    "WHOLEGRAPH_SCADA_GROUP_TILE_SIZE must be one of 4, 8, 16, or 32; got '%s'",
    std::getenv("WHOLEGRAPH_SCADA_GROUP_TILE_SIZE"));
  int requested_block_size = get_scada_group_block_size();
  WHOLEMEMORY_EXPECTS(
    requested_block_size == 32 || requested_block_size == 64 ||
      requested_block_size == 128 || requested_block_size == 256 ||
      requested_block_size == 512 || requested_block_size == 1024,
    "WHOLEGRAPH_SCADA_GROUP_BLOCK_SIZE must be 32, 64, 128, 256, 512, or 1024; got '%s'",
    std::getenv("WHOLEGRAPH_SCADA_GROUP_BLOCK_SIZE"));

  scada_group_gather_mode configured_mode = get_scada_group_gather_mode();
  WHOLEMEMORY_EXPECTS(
    configured_mode != scada_group_gather_mode::invalid,
    "WHOLEGRAPH_SCADA_GROUP_GATHER_MODE must be auto, staged, direct, or async; got '%s'",
    std::getenv("WHOLEGRAPH_SCADA_GROUP_GATHER_MODE"));

  bool use_direct_vec_copy = direct_vec_copy_eligible;
  bool use_async_apply     = false;
  if (configured_mode == scada_group_gather_mode::staged) {
    use_direct_vec_copy = false;
  } else if (configured_mode == scada_group_gather_mode::direct) {
    WHOLEMEMORY_EXPECTS(
      direct_vec_copy_eligible,
      "direct SCADA group gather requested, but input/output types, page layout, stride, or "
      "alignment do not satisfy direct vector-copy requirements");
    use_direct_vec_copy = true;
  } else if (configured_mode == scada_group_gather_mode::async) {
    if (requested_tile_size < 32) {
      int async_device_id = 0;
      int compute_major   = 0;
      WM_CUDA_CHECK(cudaGetDevice(&async_device_id));
      WM_CUDA_CHECK(
        cudaDeviceGetAttribute(&compute_major, cudaDevAttrComputeCapabilityMajor, async_device_id));
      WHOLEMEMORY_EXPECTS(
        compute_major != 9,
        "async SCADA group gather with tile size %d is disabled on SM90 because "
        "cooperative_groups sub-warp broadcast can generate an illegal R2UR instruction; "
        "use WHOLEGRAPH_SCADA_GROUP_TILE_SIZE=32",
        requested_tile_size);
    }
    use_async_apply     = async_apply_eligible;
    use_direct_vec_copy = async_apply_eligible;
  }

  using GatherKernelFn =
    cooperative_gather_kernel_fn_t<EmbeddingT, IndexT, OutputT, ScadaValueType, PortalPtrT>;
  GatherKernelFn kernel_fn  = nullptr;
  int block_size            = requested_block_size;
  int threads_per_embedding = requested_tile_size;

#ifdef WHOLEGRAPH_SCADA_NVRTC
  if (!use_direct_vec_copy) {
    block_size = staged_group_block_size(
      static_cast<int>(sizeof(ScadaValueType)), requested_tile_size, requested_block_size);
  }
  CUfunction nvrtc_fn = get_nvrtc_kernel<ScadaValueType, PortalPtrT, EmbeddingT, IndexT, OutputT>(
    use_async_apply       ? "cooperative_gather_async_func_scada_kernel"
    : use_direct_vec_copy ? "cooperative_gather_direct_func_scada_kernel"
                          : "cooperative_gather_func_scada_kernel",
    "NvrtcPage_, NvrtcPortal_*, " + std::to_string(block_size) + ", " +
      std::to_string(requested_tile_size));
#else
  if constexpr (std::is_same<EmbeddingT, OutputT>::value) {
    if (use_direct_vec_copy) {
      if (requested_block_size == 32) {
        kernel_fn =
          use_async_apply
            ? select_async_group_gather_kernel<
                32, EmbeddingT, IndexT, OutputT, ScadaValueType, PortalPtrT>(requested_tile_size)
            : select_direct_group_gather_kernel<
                32, EmbeddingT, IndexT, OutputT, ScadaValueType, PortalPtrT>(requested_tile_size);
      } else if (requested_block_size == 64) {
        kernel_fn =
          use_async_apply
            ? select_async_group_gather_kernel<
                64, EmbeddingT, IndexT, OutputT, ScadaValueType, PortalPtrT>(requested_tile_size)
            : select_direct_group_gather_kernel<
                64, EmbeddingT, IndexT, OutputT, ScadaValueType, PortalPtrT>(requested_tile_size);
      } else if (requested_block_size == 128) {
        kernel_fn =
          use_async_apply
            ? select_async_group_gather_kernel<
                128, EmbeddingT, IndexT, OutputT, ScadaValueType, PortalPtrT>(requested_tile_size)
            : select_direct_group_gather_kernel<
                128, EmbeddingT, IndexT, OutputT, ScadaValueType, PortalPtrT>(requested_tile_size);
      } else if (requested_block_size == 256) {
        kernel_fn =
          use_async_apply
            ? select_async_group_gather_kernel<
                256, EmbeddingT, IndexT, OutputT, ScadaValueType, PortalPtrT>(requested_tile_size)
            : select_direct_group_gather_kernel<
                256, EmbeddingT, IndexT, OutputT, ScadaValueType, PortalPtrT>(requested_tile_size);
      } else if (requested_block_size == 512) {
        kernel_fn =
          use_async_apply
            ? select_async_group_gather_kernel<
                512, EmbeddingT, IndexT, OutputT, ScadaValueType, PortalPtrT>(requested_tile_size)
            : select_direct_group_gather_kernel<
                512, EmbeddingT, IndexT, OutputT, ScadaValueType, PortalPtrT>(requested_tile_size);
      } else {
        kernel_fn =
          use_async_apply
            ? select_async_group_gather_kernel<
                1024, EmbeddingT, IndexT, OutputT, ScadaValueType, PortalPtrT>(requested_tile_size)
            : select_direct_group_gather_kernel<
                1024, EmbeddingT, IndexT, OutputT, ScadaValueType, PortalPtrT>(requested_tile_size);
      }
    }
  }
  if (!use_direct_vec_copy) {
    if (requested_block_size == 32) {
      kernel_fn = select_staged_group_gather_kernel<
        32, EmbeddingT, IndexT, OutputT, ScadaValueType, PortalPtrT>(
        requested_tile_size, &block_size);
    } else if (requested_block_size == 64) {
      kernel_fn = select_staged_group_gather_kernel<
        64, EmbeddingT, IndexT, OutputT, ScadaValueType, PortalPtrT>(
        requested_tile_size, &block_size);
    } else if (requested_block_size == 128) {
      kernel_fn = select_staged_group_gather_kernel<
        128, EmbeddingT, IndexT, OutputT, ScadaValueType, PortalPtrT>(
        requested_tile_size, &block_size);
    } else if (requested_block_size == 256) {
      kernel_fn = select_staged_group_gather_kernel<
        256, EmbeddingT, IndexT, OutputT, ScadaValueType, PortalPtrT>(
        requested_tile_size, &block_size);
    } else if (requested_block_size == 512) {
      kernel_fn = select_staged_group_gather_kernel<
        512, EmbeddingT, IndexT, OutputT, ScadaValueType, PortalPtrT>(
        requested_tile_size, &block_size);
    } else {
      kernel_fn = select_staged_group_gather_kernel<
        1024, EmbeddingT, IndexT, OutputT, ScadaValueType, PortalPtrT>(
        requested_tile_size, &block_size);
    }
  }
  WHOLEMEMORY_EXPECTS(
    kernel_fn != nullptr,
    "failed to select SCADA group gather kernel for block size %d and tile size %d",
    requested_block_size,
    requested_tile_size);
#endif

  static std::once_flag direct_kernel_log_once;
  static std::once_flag async_kernel_log_once;
  static std::once_flag staged_kernel_log_once;
  std::once_flag& kernel_log_once = use_async_apply     ? async_kernel_log_once
                                    : use_direct_vec_copy ? direct_kernel_log_once
                                                          : staged_kernel_log_once;

  int max_blocks_per_sm = 8;
#ifdef WHOLEGRAPH_SCADA_NVRTC
  max_blocks_per_sm = nvrtc_max_blocks_per_sm(nvrtc_fn, block_size);
#else
  WM_CUDA_CHECK(
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, kernel_fn, block_size, 0));
#endif

  scada_group_grid_mode grid_mode = get_scada_group_grid_mode();
  WHOLEMEMORY_EXPECTS(
    grid_mode != scada_group_grid_mode::invalid,
    "WHOLEGRAPH_SCADA_GROUP_GRID_MODE must be capped or all; got '%s'",
    std::getenv("WHOLEGRAPH_SCADA_GROUP_GRID_MODE"));

  int sm_count  = 100;
  int device_id = 0;
  WM_CUDA_CHECK(cudaGetDevice(&device_id));
  WM_CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device_id));

  int embeddings_per_block =
    use_async_apply ? block_size : block_size / threads_per_embedding;
  int64_t needed_block_count_64 =
    indice_count / embeddings_per_block + (indice_count % embeddings_per_block != 0);
  WHOLEMEMORY_EXPECTS(
    needed_block_count_64 <= std::numeric_limits<int>::max(),
    "SCADA group gather requires more CTAs than CUDA grid dimension x can represent");
  int needed_block_count = static_cast<int>(needed_block_count_64);
  int resident_block_capacity = sm_count * max_blocks_per_sm;
  int block_count              = needed_block_count;
  if (grid_mode == scada_group_grid_mode::capped) {
    block_count = min(needed_block_count, resident_block_capacity * 4);
    if (gather_sms != -1) block_count = gather_sms * max_blocks_per_sm;
  }

  std::call_once(kernel_log_once, [&]() {
    std::printf(
      "[SCADA group_kernel][rank=%d][gather] running=true api=%s "
      "embedding_dtype=%s output_dtype=%s scada_dtype=%s page_bytes=%zu "
      "configured_mode=%s selected_path=%s direct_vec_copy=%s tile_size=%d "
      "requested_block_size=%d block_size=%d tiles_per_block=%d requests_per_block=%d "
      "shared_bytes=%zu "
      "launch_bound_min_blocks_per_sm=%d occupancy_max_active_ctas_per_sm=%d "
      "grid_mode=%s needed_ctas=%d launched_ctas=%d resident_cta_capacity=%d\n",
      get_scada_rank(),
      use_async_apply ? "coop_apply_target" : "get_group",
      get_wholememory_dtype_name(embedding_desc.dtype),
      get_wholememory_dtype_name(output_desc.dtype),
      get_scada_dtype_name(scada_dtype),
      sizeof(ScadaValueType),
      get_scada_group_gather_mode_name(configured_mode),
      use_async_apply ? "async" : use_direct_vec_copy ? "direct" : "staged",
      use_direct_vec_copy ? "true" : "false",
      threads_per_embedding,
      requested_block_size,
      block_size,
      block_size / threads_per_embedding,
      embeddings_per_block,
      use_async_apply
        ? static_cast<size_t>(block_size) * sizeof(scada::swap::apply_sm::state_t)
        : use_direct_vec_copy ? 0
        : static_cast<size_t>(block_size / threads_per_embedding) *
            sizeof(ScadaValueType),
      use_async_apply ? 0
      : use_direct_vec_copy ? kScadaDirectGroupMinThreadsPerSm / block_size
                          : kScadaStagedGroupMinBlocksPerSm,
      max_blocks_per_sm,
      get_scada_group_grid_mode_name(grid_mode),
      needed_block_count,
      block_count,
      resident_block_capacity);
    std::fflush(stdout);
  });

#if WM_SCADA_OBSERVABILITY_ENABLED
  const char* selected_path =
    use_async_apply ? "async" : use_direct_vec_copy ? "direct" : "staged";
  uint64_t gather_invocation = 0;
  bool sample_this_call      = should_sample_gather(&gather_invocation);
  trace_scada_gather_indices_before_launch(static_cast<const IndexT*>(indices),
                                           indice_count,
                                           stream,
                                           selected_path,
                                           embedding_span_ref.sid,
                                           gather_invocation,
                                           sample_this_call);

  record_scada_gather_access(true,
                             use_direct_vec_copy,
                             use_async_apply,
                             sizeof(ScadaValueType),
                             sizeof(ScadaValueType),
                             static_cast<size_t>(threads_per_embedding));
  record_scada_gather_path_invocation(
    use_direct_vec_copy, use_async_apply, static_cast<size_t>(threads_per_embedding));
  bool exact_summary_enabled  = get_scada_exact_summary_enabled();
  bool time_this_call         = sample_this_call || exact_summary_enabled;
  scada_timing_events* events = nullptr;
  if (time_this_call) {
    events = &get_scada_timing_events();
    WM_CUDA_CHECK(cudaEventRecord(events->start, stream));
  }
#endif
#ifdef WHOLEGRAPH_SCADA_NVRTC
  launch_nvrtc_kernel(kernel_fn,
                      nvrtc_fn,
                      block_count,
                      block_size,
                      stream,
                      static_cast<PortalPtrT>(embedding_span_ref.portal_pointer),
                      embedding_span_ref.sid,
                      embedding_span_ref.ele_offset,
                      embedding_desc,
                      static_cast<const IndexT*>(indices),
                      indice_count,
                      static_cast<OutputT*>(output),
                      output_desc);
#else
  kernel_fn<<<block_count, block_size, 0, stream>>>(static_cast<PortalPtrT>(embedding_span_ref.portal_pointer),
                                                    embedding_span_ref.sid,
                                                    embedding_span_ref.ele_offset,
                                                    embedding_desc,
                                                    static_cast<const IndexT*>(indices),
                                                    indice_count,
                                                    static_cast<OutputT*>(output),
                                                    output_desc);
#endif
  WM_CUDA_CHECK(cudaGetLastError());
#if WM_SCADA_OBSERVABILITY_ENABLED
  uint64_t rw_elements = static_cast<uint64_t>(indice_count) *
                         static_cast<uint64_t>(embedding_desc.sizes[1]);
  size_t read_bytes = static_cast<size_t>(rw_elements) * sizeof(EmbeddingT);
  {
    auto& state = get_scada_kernel_perf_state();
    std::lock_guard<std::mutex> lock(state.mu);
    state.gather_all_bytes += static_cast<uint64_t>(read_bytes);
  }
  record_scada_gather_path_bytes(use_direct_vec_copy, use_async_apply, read_bytes);
  if (!time_this_call) return;
  WM_CUDA_CHECK(cudaEventRecord(events->stop, stream));
  WM_CUDA_CHECK(cudaEventSynchronize(events->stop));
  float kernel_elapsed_ms = 0.0f;
  WM_CUDA_CHECK(cudaEventElapsedTime(&kernel_elapsed_ms, events->start, events->stop));
  {
    auto& state = get_scada_kernel_perf_state();
    std::lock_guard<std::mutex> lock(state.mu);
    state.gather_timed_invocations++;
    state.gather_timed_total_ms += static_cast<double>(kernel_elapsed_ms);
  }
  record_scada_gather_path_timing(
    use_direct_vec_copy,
    use_async_apply,
    sample_this_call,
    read_bytes,
    kernel_elapsed_ms,
    needed_block_count,
    block_count,
    resident_block_capacity);
  if (sample_this_call) {
    print_scada_gather_perf(use_async_apply ? "portal_async"
                                           : use_direct_vec_copy ? "portal_direct"
                                                                 : "portal_staged",
                            gather_invocation,
                            indice_count,
                            embedding_desc.sizes[1],
                            rw_elements,
                            read_bytes,
                            kernel_elapsed_ms);
  }
#endif
}
#endif  // !__CUDACC_RTC__

template <typename InputT,
          typename IndexT,
          typename EmbeddingT,
          typename SpanT,
          int SUB_WARP_SIZE = 32,
          int ALIGNMENT     = 1>

__launch_bounds__(128, kScadaSpanMinBlocksPerSm) __global__ void scatter_func_scada_kernel(
  const InputT* input,
  wholememory_matrix_description_t input_desc,
  const IndexT* indices,
  int64_t indice_count,
  SpanT span,
  size_t ele_offset,
  wholememory_matrix_description_t embedding_desc)
{
  static_assert(ALIGNMENT == 1, "scada doesn't support vectorize load.\n");
  static_assert(IsPowerOfTwo<SUB_WARP_SIZE>::value && SUB_WARP_SIZE <= 32,
                "SUB_WARP_SIZE must be the power of 2,and smaller than 32.");

  auto block = cooperative_groups::this_thread_block();

  auto subwarp     = cooperative_groups::tiled_partition<SUB_WARP_SIZE>(block);
  int sub_warp_id  = subwarp.meta_group_size() * blockIdx.x + subwarp.meta_group_rank();
  int sub_warp_num = subwarp.meta_group_size() * gridDim.x;

  int lane_id_in_sub_warp = subwarp.thread_rank();

  int embedding_size       = embedding_desc.sizes[1];
  int64_t embedding_stride = embedding_desc.stride;
  int64_t input_stride     = input_desc.stride;

  for (int64_t input_idx = sub_warp_id; input_idx < indice_count; input_idx += sub_warp_num) {
    const InputT* input_ptr    = input + input_desc.storage_offset + input_stride * input_idx;
    IndexT embedding_table_idx = indices[input_idx];
    if (embedding_table_idx < 0) continue;
    // -span_ref.ele_offset. which usually equal 0
    int64_t embedding_offset = embedding_desc.storage_offset +
                               embedding_table_idx * embedding_stride -
                               ele_offset;

    for (int emb_idx = lane_id_in_sub_warp; emb_idx < embedding_size; emb_idx += SUB_WARP_SIZE) {
      InputT input_ele                 = *(input_ptr + emb_idx);
      span[embedding_offset + emb_idx] = convert_type<InputT, EmbeddingT>(input_ele);
    }
  }
}

#if !defined(__CUDACC_RTC__)
template <typename InputT, typename IndexT, typename EmbeddingT>
void scada_scatter_temp_func(const void* input,
                             wholememory_matrix_description_t input_desc,
                             void* indices,
                             int64_t indice_count,
                             wholememory_span_ref_t wholememory_span_ref,
                             wholememory_matrix_description_t embedding_desc,
                             cudaStream_t stream,
                             int scatter_sms)
{
  WHOLEMEMORY_EXPECTS(input_desc.sizes[0] == indice_count,
                      "scatter_func, input shape[0]=%ld, but indice_count=%ld",
                      input_desc.sizes[0],
                      indice_count);
  if (indice_count == 0 || embedding_desc.sizes[1] == 0) return;

  using ScadaRefType = ReferScadaStoreType<EmbeddingT>;
  using SpanT        = typename ScadaRefType::SpanType;

  void (*kernel_fn)(const InputT*,
                    wholememory_matrix_description_t,
                    const IndexT*,
                    int64_t,
                    SpanT,
                    size_t,
                    wholememory_matrix_description_t) = nullptr;

  int threads_per_embedding = 32;
#ifdef WHOLEGRAPH_SCADA_NVRTC
  using PortalPtrT = typename ScadaRefType::PortalPtrType;
  static_assert(std::is_same_v<SpanT, typename std::remove_pointer_t<PortalPtrT>::span>);
  threads_per_embedding = nvrtc_span_sub_warp_size(embedding_desc.sizes[1]);
  CUfunction nvrtc_fn   = get_nvrtc_kernel<EmbeddingT, PortalPtrT, InputT, IndexT, EmbeddingT>(
    "scatter_func_scada_kernel", "NvrtcPortal_::span, " + std::to_string(threads_per_embedding));
#else
  if (embedding_desc.sizes[1] >= 32) {
    kernel_fn             = scatter_func_scada_kernel<InputT, IndexT, EmbeddingT, SpanT, 32>;
    threads_per_embedding = 32;
  } else if (embedding_desc.sizes[1] < 32 && embedding_desc.sizes[1] >= 16) {
    kernel_fn             = scatter_func_scada_kernel<InputT, IndexT, EmbeddingT, SpanT, 16>;
    threads_per_embedding = 16;
  } else if (embedding_desc.sizes[1] < 16 && embedding_desc.sizes[1] >= 8) {
    kernel_fn             = scatter_func_scada_kernel<InputT, IndexT, EmbeddingT, SpanT, 8>;
    threads_per_embedding = 8;
  } else if (embedding_desc.sizes[1] < 8 && embedding_desc.sizes[1] >= 4) {
    kernel_fn             = scatter_func_scada_kernel<InputT, IndexT, EmbeddingT, SpanT, 4>;
    threads_per_embedding = 4;
  } else if (embedding_desc.sizes[1] < 4 && embedding_desc.sizes[1] >= 2) {
    kernel_fn             = scatter_func_scada_kernel<InputT, IndexT, EmbeddingT, SpanT, 2>;
    threads_per_embedding = 2;
  } else {
    kernel_fn             = scatter_func_scada_kernel<InputT, IndexT, EmbeddingT, SpanT, 1>;
    threads_per_embedding = 1;
  }
#endif

  int block_size        = 128;
  int max_blocks_per_sm = 8;
#ifdef WHOLEGRAPH_SCADA_NVRTC
  max_blocks_per_sm = nvrtc_max_blocks_per_sm(nvrtc_fn, block_size);
#else
  WM_CUDA_CHECK(
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, kernel_fn, block_size, 0));
#endif

  int sm_count  = 100;
  int device_id = 0;
  WM_CUDA_CHECK(cudaGetDevice(&device_id));
  WM_CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device_id));

  // block_count = indice_count > 1568 ? 1568 : indice_count;
  int min_embedding_per_block = block_size / threads_per_embedding;
  int block_count = min((int)(indice_count + min_embedding_per_block - 1) / min_embedding_per_block,
                        sm_count * max_blocks_per_sm * 4);
  if (scatter_sms != -1) block_count = scatter_sms * max_blocks_per_sm;

#if WM_SCADA_OBSERVABILITY_ENABLED
  record_scada_scatter_access(false,
                              false,
                              static_cast<size_t>(embedding_desc.stride) * sizeof(EmbeddingT),
                              sizeof(EmbeddingT),
                              static_cast<size_t>(threads_per_embedding));
  uint64_t scatter_invocation = 0;
  bool sample_this_call       = should_sample_scatter(&scatter_invocation);
  bool exact_summary_enabled  = get_scada_exact_summary_enabled();
  bool time_this_call         = sample_this_call || exact_summary_enabled;
  scada_timing_events* events = nullptr;
  if (time_this_call) {
    events = &get_scada_timing_events();
    WM_CUDA_CHECK(cudaEventRecord(events->start, stream));
  }
#endif
#ifdef WHOLEGRAPH_SCADA_NVRTC
  launch_nvrtc_kernel(kernel_fn,
                      nvrtc_fn,
                      block_count,
                      block_size,
                      stream,
                      static_cast<const InputT*>(input),
                      input_desc,
                      static_cast<const IndexT*>(indices),
                      indice_count,
                      *(static_cast<SpanT*>(wholememory_span_ref.span_pointer)),
                      wholememory_span_ref.ele_offset,
                      embedding_desc);
#else
  kernel_fn<<<block_count, block_size, 0, stream>>>(static_cast<const InputT*>(input),
                                                    input_desc,
                                                    static_cast<const IndexT*>(indices),
                                                    indice_count,
                                                    *(static_cast<SpanT *>(wholememory_span_ref.span_pointer)),
                                                    wholememory_span_ref.ele_offset,
                                                    embedding_desc);
#endif
  WM_CUDA_CHECK(cudaGetLastError());
#if WM_SCADA_OBSERVABILITY_ENABLED
  uint64_t rw_elements = static_cast<uint64_t>(indice_count) *
                         static_cast<uint64_t>(embedding_desc.sizes[1]);
  size_t write_bytes = static_cast<size_t>(rw_elements) * sizeof(EmbeddingT);
  {
    auto& state = get_scada_kernel_perf_state();
    std::lock_guard<std::mutex> lock(state.mu);
    state.scatter_all_bytes += static_cast<uint64_t>(write_bytes);
  }
  if (!time_this_call) return;
  WM_CUDA_CHECK(cudaEventRecord(events->stop, stream));
  WM_CUDA_CHECK(cudaEventSynchronize(events->stop));
  float kernel_elapsed_ms = 0.0f;
  WM_CUDA_CHECK(cudaEventElapsedTime(&kernel_elapsed_ms, events->start, events->stop));
  {
    auto& state = get_scada_kernel_perf_state();
    std::lock_guard<std::mutex> lock(state.mu);
    state.scatter_timed_invocations++;
    state.scatter_timed_total_ms += static_cast<double>(kernel_elapsed_ms);
  }
  if (sample_this_call) {
    print_scada_scatter_perf(scatter_invocation,
                             indice_count,
                             embedding_desc.sizes[1],
                             rw_elements,
                             write_bytes,
                             kernel_elapsed_ms);
  }
#endif
}
#endif  // !__CUDACC_RTC__

template <typename InputT,
          typename IndexT,
          typename EmbeddingT,
          typename ScadaValueType,
          typename PortalPtrT,
          int BLOCK_SIZE    = 128,
          int SUB_WARP_SIZE = 32>
__launch_bounds__(BLOCK_SIZE,
                  direct_group_launch_config<BLOCK_SIZE>::kMinBlocksPerSm) __global__ void
cooperative_scatter_direct_func_scada_kernel(
  const InputT* input,
  wholememory_matrix_description_t input_desc,
  const IndexT* indices,
  int64_t indice_count,
  PortalPtrT portal,
  unsigned sid,
  size_t ele_offset,
  wholememory_matrix_description_t embedding_desc)
{
  static_assert(cuda::std::is_same<InputT, EmbeddingT>::value,
                "direct cooperative scatter requires identical input and storage types");
  static_assert(IsPowerOfTwo<SUB_WARP_SIZE>::value && SUB_WARP_SIZE >= 4 &&
                  SUB_WARP_SIZE <= 32,
                "direct cooperative SCADA scatter requires a 4, 8, 16, or 32-thread tile");
  static_assert(BLOCK_SIZE % SUB_WARP_SIZE == 0,
                "block size must contain an integral number of tiles");

  auto block = cooperative_groups::this_thread_block();
  auto tile  = cooperative_groups::tiled_partition<SUB_WARP_SIZE>(block);

  int tile_id    = tile.meta_group_size() * blockIdx.x + tile.meta_group_rank();
  int tile_count = tile.meta_group_size() * gridDim.x;

  int64_t embedding_stride = embedding_desc.stride;
  int64_t input_stride     = input_desc.stride;

  for (int64_t input_idx = tile_id; input_idx < indice_count; input_idx += tile_count) {
    IndexT global_idx = indices[input_idx];
    if (global_idx < 0) continue;

    int64_t embedding_offset =
      embedding_desc.storage_offset + global_idx * embedding_stride - ele_offset;
    int64_t record_offset = embedding_offset / embedding_stride;
    const InputT* input_ptr =
      input + input_desc.storage_offset + input_stride * input_idx;
    const auto& input_page = *reinterpret_cast<const ScadaValueType*>(input_ptr);

    portal
      ->put_group(tile, {static_cast<unsigned long>(record_offset), sid}, input_page)
      .ok();
    tile.sync();
  }
}

template <typename InputT,
          typename IndexT,
          typename EmbeddingT,
          typename ScadaValueType,
          typename PortalPtrT,
          int BLOCK_SIZE    = 128,
          int SUB_WARP_SIZE = 32>
__launch_bounds__(BLOCK_SIZE,
                  kScadaStagedGroupMinBlocksPerSm) __global__ void
cooperative_scatter_func_scada_kernel(
  const InputT* input,
  wholememory_matrix_description_t input_desc,
  const IndexT* indices,
  int64_t indice_count,
  PortalPtrT portal,
  unsigned sid,
  size_t ele_offset,
  wholememory_matrix_description_t embedding_desc)
{
  static_assert(IsPowerOfTwo<SUB_WARP_SIZE>::value && SUB_WARP_SIZE >= 4 &&
                  SUB_WARP_SIZE <= 32,
                "staged cooperative SCADA scatter requires a 4, 8, 16, or 32-thread tile");
  static_assert(BLOCK_SIZE % SUB_WARP_SIZE == 0,
                "block size must contain an integral number of tiles");

  __shared__ ScadaValueType shared_pages[BLOCK_SIZE / SUB_WARP_SIZE];

  auto block = cooperative_groups::this_thread_block();
  auto tile  = cooperative_groups::tiled_partition<SUB_WARP_SIZE>(block);

  int tile_rank = tile.meta_group_rank();
  int tile_id   = tile.meta_group_size() * blockIdx.x + tile_rank;
  int tile_count = tile.meta_group_size() * gridDim.x;
  int lane       = tile.thread_rank();

  int embedding_size       = embedding_desc.sizes[1];
  int64_t embedding_stride = embedding_desc.stride;
  int64_t input_stride     = input_desc.stride;

  for (int64_t input_idx = tile_id; input_idx < indice_count; input_idx += tile_count) {
    IndexT global_idx = indices[input_idx];
    if (global_idx < 0) continue;

    int64_t embedding_offset =
      embedding_desc.storage_offset + global_idx * embedding_stride - ele_offset;
    int64_t page_offset   = embedding_offset / embedding_stride;
    int64_t column_offset = embedding_offset % embedding_stride;

    ScadaValueType& shared_page = shared_pages[tile_rank];
    const bool writes_full_page =
      column_offset == 0 &&
      static_cast<size_t>(embedding_size) * sizeof(EmbeddingT) == sizeof(ScadaValueType);
    if (!writes_full_page) {
      portal
        ->get_group(
          tile, {static_cast<unsigned long>(page_offset), sid}, shared_page)
        .ok();
    }
    tile.sync();

    const InputT* input_ptr =
      input + input_desc.storage_offset + input_stride * input_idx;
    auto* shared_page_values = reinterpret_cast<EmbeddingT*>(&shared_page);
    for (int emb_idx = lane; emb_idx < embedding_size; emb_idx += SUB_WARP_SIZE) {
      shared_page_values[column_offset + emb_idx] =
        convert_type<InputT, EmbeddingT>(input_ptr[emb_idx]);
    }
    tile.sync();

    portal
      ->put_group(
        tile, {static_cast<unsigned long>(page_offset), sid}, shared_page)
      .ok();
    tile.sync();
  }
}

#if !defined(__CUDACC_RTC__)
template <typename InputT, typename IndexT, typename EmbeddingT, typename PageT, typename PortalPtrT>
using cooperative_scatter_kernel_fn_t = void (*)(const InputT*,
                                                  wholememory_matrix_description_t,
                                                  const IndexT*,
                                                  int64_t,
                                                  PortalPtrT,
                                                  unsigned,
                                                  size_t,
                                                  wholememory_matrix_description_t);

template <int BLOCK_SIZE,
          typename InputT,
          typename IndexT,
          typename EmbeddingT,
          typename PageT,
          typename PortalPtrT>
cooperative_scatter_kernel_fn_t<InputT, IndexT, EmbeddingT, PageT, PortalPtrT>
select_direct_group_scatter_kernel(int tile_size)
{
  switch (tile_size) {
    case 4:
      return cooperative_scatter_direct_func_scada_kernel<
        InputT, IndexT, EmbeddingT, PageT, PortalPtrT, BLOCK_SIZE, 4>;
    case 8:
      return cooperative_scatter_direct_func_scada_kernel<
        InputT, IndexT, EmbeddingT, PageT, PortalPtrT, BLOCK_SIZE, 8>;
    case 16:
      return cooperative_scatter_direct_func_scada_kernel<
        InputT, IndexT, EmbeddingT, PageT, PortalPtrT, BLOCK_SIZE, 16>;
    case 32:
      return cooperative_scatter_direct_func_scada_kernel<
        InputT, IndexT, EmbeddingT, PageT, PortalPtrT, BLOCK_SIZE, 32>;
    default: return nullptr;
  }
}

template <int MAX_BLOCK_SIZE,
          typename InputT,
          typename IndexT,
          typename EmbeddingT,
          typename PageT,
          typename PortalPtrT>
cooperative_scatter_kernel_fn_t<InputT, IndexT, EmbeddingT, PageT, PortalPtrT>
select_staged_group_scatter_kernel(int tile_size, int* block_size)
{
  switch (tile_size) {
    case 4: {
      using Config = staged_group_launch_config<PageT, 4, MAX_BLOCK_SIZE>;
      *block_size  = Config::kBlockSize;
      return cooperative_scatter_func_scada_kernel<
        InputT, IndexT, EmbeddingT, PageT, PortalPtrT, Config::kBlockSize, 4>;
    }
    case 8: {
      using Config = staged_group_launch_config<PageT, 8, MAX_BLOCK_SIZE>;
      *block_size  = Config::kBlockSize;
      return cooperative_scatter_func_scada_kernel<
        InputT, IndexT, EmbeddingT, PageT, PortalPtrT, Config::kBlockSize, 8>;
    }
    case 16: {
      using Config = staged_group_launch_config<PageT, 16, MAX_BLOCK_SIZE>;
      *block_size  = Config::kBlockSize;
      return cooperative_scatter_func_scada_kernel<
        InputT, IndexT, EmbeddingT, PageT, PortalPtrT, Config::kBlockSize, 16>;
    }
    case 32: {
      using Config = staged_group_launch_config<PageT, 32, MAX_BLOCK_SIZE>;
      *block_size  = Config::kBlockSize;
      return cooperative_scatter_func_scada_kernel<
        InputT, IndexT, EmbeddingT, PageT, PortalPtrT, Config::kBlockSize, 32>;
    }
    default: return nullptr;
  }
}

template <typename InputT, typename IndexT, typename EmbeddingT, typename ScadaValueType>
void scada_cooperative_scatter_temp_func(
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
  WHOLEMEMORY_CHECK(embedding_span_ref.dtype == embedding_desc.dtype);
  WHOLEMEMORY_EXPECTS(input_desc.sizes[0] == indice_count,
                      "scatter_func, input shape[0]=%ld, but indice_count=%ld",
                      input_desc.sizes[0],
                      indice_count);
  WHOLEMEMORY_EXPECTS(embedding_desc.stride > 0, "embedding stride must be positive");
  int64_t local_storage_offset =
    embedding_desc.storage_offset - static_cast<int64_t>(embedding_span_ref.ele_offset);
  int64_t column_offset = local_storage_offset % embedding_desc.stride;
  if (column_offset < 0) column_offset += embedding_desc.stride;
  WHOLEMEMORY_EXPECTS(
    static_cast<size_t>(column_offset + embedding_desc.sizes[1]) * sizeof(EmbeddingT) <=
      sizeof(ScadaValueType),
    "embedding row view exceeds SCADA page size");
  if (indice_count == 0 || embedding_desc.sizes[1] == 0) return;

  bool use_direct_vec_copy = false;
  if constexpr (std::is_same<InputT, EmbeddingT>::value) {
    const auto* input_start =
      static_cast<const InputT*>(input) + input_desc.storage_offset;
    const size_t record_alignment = alignof(ScadaValueType);
    use_direct_vec_copy =
      column_offset == 0 &&
      static_cast<size_t>(embedding_desc.sizes[1]) * sizeof(EmbeddingT) ==
        sizeof(ScadaValueType) &&
      static_cast<size_t>(embedding_desc.stride) * sizeof(EmbeddingT) ==
        sizeof(ScadaValueType) &&
      input_desc.sizes[1] == embedding_desc.sizes[1] &&
      input_desc.stride >= input_desc.sizes[1] &&
      reinterpret_cast<uintptr_t>(input_start) % record_alignment == 0 &&
      static_cast<size_t>(input_desc.stride) * sizeof(InputT) % record_alignment == 0;
  }

  int requested_tile_size = get_scada_group_tile_size();
  WHOLEMEMORY_EXPECTS(
    requested_tile_size == 4 || requested_tile_size == 8 || requested_tile_size == 16 ||
      requested_tile_size == 32,
    "WHOLEGRAPH_SCADA_GROUP_TILE_SIZE must be one of 4, 8, 16, or 32; got '%s'",
    std::getenv("WHOLEGRAPH_SCADA_GROUP_TILE_SIZE"));
  int requested_block_size = get_scada_group_block_size();
  WHOLEMEMORY_EXPECTS(
    requested_block_size == 32 || requested_block_size == 64 ||
      requested_block_size == 128 || requested_block_size == 256 ||
      requested_block_size == 512 || requested_block_size == 1024,
    "WHOLEGRAPH_SCADA_GROUP_BLOCK_SIZE must be 32, 64, 128, 256, 512, or 1024; got '%s'",
    std::getenv("WHOLEGRAPH_SCADA_GROUP_BLOCK_SIZE"));

  using ScadaRefType = ReferScadaStoreType<ScadaValueType>;
  using PortalPtrT   = typename ScadaRefType::PortalPtrType;

  using KernelFn =
    cooperative_scatter_kernel_fn_t<InputT, IndexT, EmbeddingT, ScadaValueType, PortalPtrT>;
  KernelFn kernel_fn        = nullptr;
  int block_size            = requested_block_size;
  int threads_per_embedding = requested_tile_size;

#ifdef WHOLEGRAPH_SCADA_NVRTC
  if (!use_direct_vec_copy) {
    block_size = staged_group_block_size(
      static_cast<int>(sizeof(ScadaValueType)), requested_tile_size, requested_block_size);
  }
  CUfunction nvrtc_fn = get_nvrtc_kernel<ScadaValueType, PortalPtrT, InputT, IndexT, EmbeddingT>(
    use_direct_vec_copy ? "cooperative_scatter_direct_func_scada_kernel"
                        : "cooperative_scatter_func_scada_kernel",
    "NvrtcPage_, NvrtcPortal_*, " + std::to_string(block_size) + ", " +
      std::to_string(requested_tile_size));
#else
  if constexpr (std::is_same<InputT, EmbeddingT>::value) {
    if (use_direct_vec_copy) {
      if (requested_block_size == 32) {
        kernel_fn = select_direct_group_scatter_kernel<
          32, InputT, IndexT, EmbeddingT, ScadaValueType, PortalPtrT>(requested_tile_size);
      } else if (requested_block_size == 64) {
        kernel_fn = select_direct_group_scatter_kernel<
          64, InputT, IndexT, EmbeddingT, ScadaValueType, PortalPtrT>(requested_tile_size);
      } else if (requested_block_size == 128) {
        kernel_fn = select_direct_group_scatter_kernel<
          128, InputT, IndexT, EmbeddingT, ScadaValueType, PortalPtrT>(requested_tile_size);
      } else if (requested_block_size == 256) {
        kernel_fn = select_direct_group_scatter_kernel<
          256, InputT, IndexT, EmbeddingT, ScadaValueType, PortalPtrT>(requested_tile_size);
      } else if (requested_block_size == 512) {
        kernel_fn = select_direct_group_scatter_kernel<
          512, InputT, IndexT, EmbeddingT, ScadaValueType, PortalPtrT>(requested_tile_size);
      } else {
        kernel_fn = select_direct_group_scatter_kernel<
          1024, InputT, IndexT, EmbeddingT, ScadaValueType, PortalPtrT>(requested_tile_size);
      }
    }
  }
  if (!use_direct_vec_copy) {
    if (requested_block_size == 32) {
      kernel_fn = select_staged_group_scatter_kernel<
        32, InputT, IndexT, EmbeddingT, ScadaValueType, PortalPtrT>(
        requested_tile_size, &block_size);
    } else if (requested_block_size == 64) {
      kernel_fn = select_staged_group_scatter_kernel<
        64, InputT, IndexT, EmbeddingT, ScadaValueType, PortalPtrT>(
        requested_tile_size, &block_size);
    } else if (requested_block_size == 128) {
      kernel_fn = select_staged_group_scatter_kernel<
        128, InputT, IndexT, EmbeddingT, ScadaValueType, PortalPtrT>(
        requested_tile_size, &block_size);
    } else if (requested_block_size == 256) {
      kernel_fn = select_staged_group_scatter_kernel<
        256, InputT, IndexT, EmbeddingT, ScadaValueType, PortalPtrT>(
        requested_tile_size, &block_size);
    } else if (requested_block_size == 512) {
      kernel_fn = select_staged_group_scatter_kernel<
        512, InputT, IndexT, EmbeddingT, ScadaValueType, PortalPtrT>(
        requested_tile_size, &block_size);
    } else {
      kernel_fn = select_staged_group_scatter_kernel<
        1024, InputT, IndexT, EmbeddingT, ScadaValueType, PortalPtrT>(
        requested_tile_size, &block_size);
    }
  }
  WHOLEMEMORY_EXPECTS(
    kernel_fn != nullptr,
    "failed to select SCADA group scatter kernel for block size %d and tile size %d",
    requested_block_size,
    requested_tile_size);
#endif

  static std::once_flag direct_kernel_log_once;
  static std::once_flag staged_kernel_log_once;
  std::once_flag& kernel_log_once =
    use_direct_vec_copy ? direct_kernel_log_once : staged_kernel_log_once;

  int max_blocks_per_sm = 8;
#ifdef WHOLEGRAPH_SCADA_NVRTC
  max_blocks_per_sm = nvrtc_max_blocks_per_sm(nvrtc_fn, block_size);
#else
  WM_CUDA_CHECK(
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, kernel_fn, block_size, 0));
#endif

  scada_group_grid_mode grid_mode = get_scada_group_grid_mode();
  WHOLEMEMORY_EXPECTS(
    grid_mode != scada_group_grid_mode::invalid,
    "WHOLEGRAPH_SCADA_GROUP_GRID_MODE must be capped or all; got '%s'",
    std::getenv("WHOLEGRAPH_SCADA_GROUP_GRID_MODE"));

  int sm_count  = 100;
  int device_id = 0;
  WM_CUDA_CHECK(cudaGetDevice(&device_id));
  WM_CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device_id));

  int embeddings_per_block = block_size / threads_per_embedding;
  int64_t needed_block_count_64 =
    indice_count / embeddings_per_block + (indice_count % embeddings_per_block != 0);
  WHOLEMEMORY_EXPECTS(
    needed_block_count_64 <= std::numeric_limits<int>::max(),
    "SCADA group scatter requires more CTAs than CUDA grid dimension x can represent");
  int needed_block_count = static_cast<int>(needed_block_count_64);
  int resident_block_capacity = sm_count * max_blocks_per_sm;
  int block_count              = needed_block_count;
  if (grid_mode == scada_group_grid_mode::capped) {
    block_count = min(needed_block_count, resident_block_capacity * 4);
    if (scatter_sms != -1) block_count = scatter_sms * max_blocks_per_sm;
  }

  std::call_once(kernel_log_once, [&]() {
    std::printf(
      "[SCADA group_kernel][rank=%d][scatter] running=true api=put_group "
      "input_dtype=%s embedding_dtype=%s scada_dtype=%s page_bytes=%zu "
      "selected_path=%s direct_vec_copy=%s tile_size=%d requested_block_size=%d "
      "block_size=%d tiles_per_block=%d shared_bytes=%zu launch_bound_min_blocks_per_sm=%d "
      "occupancy_max_active_ctas_per_sm=%d grid_mode=%s needed_ctas=%d launched_ctas=%d "
      "resident_cta_capacity=%d\n",
      get_scada_rank(),
      get_wholememory_dtype_name(input_desc.dtype),
      get_wholememory_dtype_name(embedding_desc.dtype),
      get_scada_dtype_name(scada_dtype),
      sizeof(ScadaValueType),
      use_direct_vec_copy ? "direct" : "staged",
      use_direct_vec_copy ? "true" : "false",
      threads_per_embedding,
      requested_block_size,
      block_size,
      block_size / threads_per_embedding,
      use_direct_vec_copy
        ? 0
        : static_cast<size_t>(block_size / threads_per_embedding) *
            sizeof(ScadaValueType),
      use_direct_vec_copy ? kScadaDirectGroupMinThreadsPerSm / block_size
                          : kScadaStagedGroupMinBlocksPerSm,
      max_blocks_per_sm,
      get_scada_group_grid_mode_name(grid_mode),
      needed_block_count,
      block_count,
      resident_block_capacity);
    std::fflush(stdout);
  });

#if WM_SCADA_OBSERVABILITY_ENABLED
  record_scada_scatter_access(true,
                              use_direct_vec_copy,
                              sizeof(ScadaValueType),
                              sizeof(ScadaValueType),
                              static_cast<size_t>(threads_per_embedding));
  record_scada_scatter_path_invocation(
    use_direct_vec_copy, static_cast<size_t>(threads_per_embedding));
  uint64_t scatter_invocation = 0;
  bool sample_this_call       = should_sample_scatter(&scatter_invocation);
  bool exact_summary_enabled  = get_scada_exact_summary_enabled();
  bool time_this_call         = sample_this_call || exact_summary_enabled;
  scada_timing_events* events = nullptr;
  if (time_this_call) {
    events = &get_scada_timing_events();
    WM_CUDA_CHECK(cudaEventRecord(events->start, stream));
  }
#endif
#ifdef WHOLEGRAPH_SCADA_NVRTC
  launch_nvrtc_kernel(kernel_fn,
                      nvrtc_fn,
                      block_count,
                      block_size,
                      stream,
                      static_cast<const InputT*>(input),
                      input_desc,
                      static_cast<const IndexT*>(indices),
                      indice_count,
                      static_cast<PortalPtrT>(embedding_span_ref.portal_pointer),
                      embedding_span_ref.sid,
                      embedding_span_ref.ele_offset,
                      embedding_desc);
#else
  kernel_fn<<<block_count, block_size, 0, stream>>>(
    static_cast<const InputT*>(input),
    input_desc,
    static_cast<const IndexT*>(indices),
    indice_count,
    static_cast<PortalPtrT>(embedding_span_ref.portal_pointer),
    embedding_span_ref.sid,
    embedding_span_ref.ele_offset,
    embedding_desc);
#endif
  WM_CUDA_CHECK(cudaGetLastError());
#if WM_SCADA_OBSERVABILITY_ENABLED
  uint64_t rw_elements = static_cast<uint64_t>(indice_count) *
                         static_cast<uint64_t>(embedding_desc.sizes[1]);
  size_t write_bytes = static_cast<size_t>(rw_elements) * sizeof(EmbeddingT);
  {
    auto& state = get_scada_kernel_perf_state();
    std::lock_guard<std::mutex> lock(state.mu);
    state.scatter_all_bytes += static_cast<uint64_t>(write_bytes);
  }
  record_scada_scatter_path_bytes(use_direct_vec_copy, write_bytes);
  if (!time_this_call) return;
  WM_CUDA_CHECK(cudaEventRecord(events->stop, stream));
  WM_CUDA_CHECK(cudaEventSynchronize(events->stop));
  float kernel_elapsed_ms = 0.0f;
  WM_CUDA_CHECK(cudaEventElapsedTime(&kernel_elapsed_ms, events->start, events->stop));
  {
    auto& state = get_scada_kernel_perf_state();
    std::lock_guard<std::mutex> lock(state.mu);
    state.scatter_timed_invocations++;
    state.scatter_timed_total_ms += static_cast<double>(kernel_elapsed_ms);
  }
  record_scada_scatter_path_timing(use_direct_vec_copy,
                                   sample_this_call,
                                   write_bytes,
                                   kernel_elapsed_ms,
                                   needed_block_count,
                                   block_count,
                                   resident_block_capacity);
  if (sample_this_call) {
    print_scada_scatter_perf(scatter_invocation,
                             indice_count,
                             embedding_desc.sizes[1],
                             rw_elements,
                             write_bytes,
                             kernel_elapsed_ms);
  }
#endif
}
#endif  // !__CUDACC_RTC__

}  // namespace wholememory_ops
