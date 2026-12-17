/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <gtest/gtest.h>

#include <array>
#include <cstdlib>
#include <functional>
#include <numeric>
#include <string>
#include <vector>

#include "parallel_utils.hpp"
#include "wholememory/communicator.hpp"
#include "wholememory/initialize.hpp"
#include "wholememory/memory_handle.hpp"
#include "wholememory_test_utils.hpp"

// NVMe counterpart of wholememory_handle_tests.cpp: exercises handle allocation,
// metadata, partitioning, ID reuse, and ownership when communicators are destroyed.
// These are lifecycle tests; they do not issue gather/scatter operations or verify
// stored payloads, persistence, or NVMe throughput.
//
// Build prerequisites: BUILD_TESTS=ON and BUILD_WITH_SCADA=ON. Runtime requires at
// least one CUDA GPU and a running SCADA server for every visible GPU.
// SCADA_SOCKET_DIR and CUDA_VISIBLE_DEVICES select the endpoints using the
// library's normal rules. A missing server is a test failure, not a skip.
//
// After configuring cpp/build with those options:
//   cmake --build cpp/build --target WHOLEMEMORY_HANDLE_NVME_TEST
//   ctest --test-dir cpp/build -R '^WHOLEMEMORY_HANDLE_NVME_TEST$' --output-on-failure
// CTest runs this executable serially to avoid competing SCADA test allocations.
//
// Coverage: 20 create/destroy cases (four dtypes times five access configurations)
// plus two multi-create cases (span and cooperative), for 22 GoogleTest cases.
namespace {

struct NvmeHandleParam {
  wholememory_dtype_t dtype;
  size_t granularity;
  bool cooperative;
};

std::vector<NvmeHandleParam> NvmeHandleParams()
{
  // Span access uses scalar storage with a 128-byte row. Cooperative access
  // stores one 512-, 1024-, 2048-, or 4096-byte record per row. An explicit dtype
  // is required to select the NVMe allocator specialization in both modes.
  std::vector<NvmeHandleParam> params;
  for (auto dtype :
       {WHOLEMEMORY_DT_INT, WHOLEMEMORY_DT_INT64, WHOLEMEMORY_DT_FLOAT, WHOLEMEMORY_DT_DOUBLE}) {
    params.push_back({dtype, 128UL, false});
    for (size_t granularity : {512UL, 1024UL, 2048UL, 4096UL}) {
      params.push_back({dtype, granularity, true});
    }
  }
  return params;
}

scada_dtype_t ExpectedScadaValueType(const NvmeHandleParam& param)
{
  // This tag describes the stored cooperative record size, independently of
  // the scalar dtype. Scalar span storage has no cooperative-size tag.
  if (!param.cooperative) return SCADA_DT_UNKNOWN;
  switch (param.granularity) {
    case 512: return SCADA_DT_512B;
    case 1024: return SCADA_DT_1K;
    case 2048: return SCADA_DT_2K;
    case 4096: return SCADA_DT_4K;
    default: return SCADA_DT_UNKNOWN;
  }
}

void RunNvmeHandleTest(const std::function<void(wholememory_comm_t, int, int)>& test)
{
  // Use one process per visible GPU and establish a shared communicator through
  // pipes, matching the existing handle tests. Device discovery itself forks
  // so it does not initialize CUDA in the parent before the worker processes.
  int const device_count = ForkGetDeviceCount();
  ASSERT_GE(device_count, 1);
  std::vector<std::array<int, 2>> pipes;
  CreatePipes(&pipes, device_count);
  // Always fork, even for one GPU, so CUDA initialization and environment changes
  // stay in the workers and cannot affect later tests in the parent process.
  MultiProcessRun(device_count, [&pipes, &test](int rank, int world_size) {
    const char* visible_devices = std::getenv("CUDA_VISIBLE_DEVICES");
    if (visible_devices == nullptr || visible_devices[0] == '\0') {
      // The SCADA endpoint resolver defaults to GPU 0 without this list, even
      // when gpu_process_id is supplied. Preserve explicit device mappings.
      std::string devices;
      for (int device = 0; device < world_size; ++device) {
        if (device != 0) devices += ',';
        devices += std::to_string(device);
      }
      EXPECT_EQ(setenv("CUDA_VISIBLE_DEVICES", devices.c_str(), 1), 0);
    }
    EXPECT_EQ(cudaSetDevice(rank), cudaSuccess);
    EXPECT_EQ(wholememory_init(0), WHOLEMEMORY_SUCCESS);
    WHOLEMEMORY_CHECK(!::testing::Test::HasFailure());

    wholememory_comm_t comm = create_communicator_by_pipes(pipes, rank, world_size);
    // The generic capability query currently handles HOST/DEVICE only. Querying
    // it for NVME here would silently skip every SCADA allocation test.
    test(comm, rank, world_size);

    // Also releases handles deliberately left live by the multi-create test.
    EXPECT_EQ(wholememory::destroy_all_communicators(), WHOLEMEMORY_SUCCESS);
    EXPECT_EQ(wholememory_finalize(), WHOLEMEMORY_SUCCESS);
    // Child GoogleTest failures alone would still allow MultiProcessRun's child
    // to exit successfully. Make them visible to the parent's process-status check.
    WHOLEMEMORY_CHECK(!::testing::Test::HasFailure());
  });
  ClosePipes(&pipes);
}

void CheckNvmeHandle(wholememory_handle_t handle,
                     wholememory_comm_t comm,
                     const NvmeHandleParam& param,
                     const std::vector<size_t>& rank_entries,
                     int rank)
{
  ASSERT_NE(handle, nullptr);
  // Check the requested logical size and dtype, rather than the allocator's
  // potentially padded physical slab size. NVMe handles use distributed storage.
  size_t const total_entries = std::accumulate(rank_entries.begin(), rank_entries.end(), size_t{0});
  EXPECT_EQ(wholememory_get_memory_location(handle), WHOLEMEMORY_ML_NVME);
  EXPECT_EQ(wholememory_get_memory_type(handle), WHOLEMEMORY_MT_DISTRIBUTED);
  EXPECT_EQ(wholememory_get_total_size(handle), total_entries * param.granularity);
  EXPECT_EQ(wholememory_get_data_granularity(handle), param.granularity);
  EXPECT_EQ(wholememory_get_scada_store_dtype(handle), param.dtype);
  EXPECT_EQ(wholememory_get_scada_value_dtype(handle), ExpectedScadaValueType(param));
  // A valid span and portal show that SCADA backing objects were constructed;
  // these pointers are inspected only and are not dereferenced by the CPU.
  EXPECT_NE(wholememory_get_local_span(handle), nullptr);
  EXPECT_NE(wholememory_get_local_portal(handle), nullptr);

  wholememory_comm_t handle_comm = nullptr;
  EXPECT_EQ(wholememory_get_communicator(&handle_comm, handle), WHOLEMEMORY_SUCCESS);
  EXPECT_EQ(handle_comm, comm);

  std::vector<size_t> sizes(rank_entries.size());
  // Offsets include one extra sentinel: the exclusive end of the final rank.
  // Verify contiguous, nonoverlapping logical partitions and the local view.
  std::vector<size_t> offsets(rank_entries.size() + 1);
  EXPECT_EQ(wholememory_get_rank_partition_sizes(sizes.data(), handle), WHOLEMEMORY_SUCCESS);
  EXPECT_EQ(wholememory_get_rank_partition_offsets(offsets.data(), handle), WHOLEMEMORY_SUCCESS);
  size_t expected_offset = 0;
  for (size_t i = 0; i < rank_entries.size(); ++i) {
    EXPECT_EQ(sizes[i], rank_entries[i] * param.granularity);
    EXPECT_EQ(offsets[i], expected_offset);
    expected_offset += rank_entries[i] * param.granularity;
  }
  EXPECT_EQ(offsets.back(), total_entries * param.granularity);
  size_t local_size = 0, local_offset = 0;
  EXPECT_EQ(wholememory_get_local_size(&local_size, handle), WHOLEMEMORY_SUCCESS);
  EXPECT_EQ(wholememory_get_local_offset(&local_offset, handle), WHOLEMEMORY_SUCCESS);
  EXPECT_EQ(local_size, sizes[rank]);
  EXPECT_EQ(local_offset, offsets[rank]);
}

}  // namespace

class WholeMemoryNvmeHandleCreateDestroyTests : public ::testing::TestWithParam<NvmeHandleParam> {};

TEST_P(WholeMemoryNvmeHandleCreateDestroyTests, CreateDestroy)
{
  // Each parameter case allocates twice, freeing the first handle before the
  // second allocation: once with the default partition and once with an explicit
  // partition. This also checks that an empty communicator can reuse handle ID 0.
  auto const param = GetParam();
  RunNvmeHandleTest([&param](wholememory_comm_t comm, int rank, int world_size) {
    for (bool custom_partition : {false, true}) {
      SCOPED_TRACE(custom_partition ? "explicit uneven partition" : "default equal partition");
      std::vector<size_t> rank_entries(world_size, 256UL);
      // Default: 256 rows per rank. Explicit: rank r owns 256 * (r + 1)
      // rows, so ownership is uneven when more than one GPU participates.
      if (custom_partition) {
        for (int i = 0; i < world_size; ++i) {
          rank_entries[i] *= static_cast<size_t>(i + 1);
        }
      }
      size_t const total_entries =
        std::accumulate(rank_entries.begin(), rank_entries.end(), size_t{0});
      wholememory_handle_t handle = nullptr;
      ASSERT_EQ(wholememory::create_wholememory(&handle,
                                                total_entries * param.granularity,
                                                comm,
                                                WHOLEMEMORY_MT_DISTRIBUTED,
                                                WHOLEMEMORY_ML_NVME,
                                                param.granularity,
                                                custom_partition ? rank_entries.data() : nullptr,
                                                param.dtype,
                                                param.cooperative,
                                                // Select this rank's entry in CUDA_VISIBLE_DEVICES.
                                                rank),
                WHOLEMEMORY_SUCCESS);
      ASSERT_NE(handle, nullptr);
      EXPECT_EQ(handle->handle_id, 0);
      EXPECT_EQ(comm->wholememory_map.size(), 1UL);
      CheckNvmeHandle(handle, comm, param, rank_entries, rank);
      EXPECT_EQ(wholememory::destroy_wholememory(handle), WHOLEMEMORY_SUCCESS);
      EXPECT_TRUE(comm->wholememory_map.empty());
    }
  });
}

INSTANTIATE_TEST_SUITE_P(WholeMemoryNvmeHandleTests,
                         WholeMemoryNvmeHandleCreateDestroyTests,
                         ::testing::ValuesIn(NvmeHandleParams()));

class WholeMemoryNvmeHandleMultiCreateTests : public ::testing::TestWithParam<bool> {};

TEST_P(WholeMemoryNvmeHandleMultiCreateTests, ReusesIdsAndCleansUpLiveHandles)
{
  // Exercise ID allocation and cleanup with float32 storage in both scalar
  // span mode (128-byte rows) and cooperative mode (4096-byte records).
  bool const cooperative = GetParam();
  RunNvmeHandleTest([cooperative](wholememory_comm_t comm, int rank, int world_size) {
    NvmeHandleParam const param{WHOLEMEMORY_DT_FLOAT, cooperative ? 4096UL : 128UL, cooperative};
    std::vector<size_t> const rank_entries(world_size, 256UL);
    auto create = [&](wholememory_handle_t* handle) {
      return wholememory::create_wholememory(handle,
                                             256UL * world_size * param.granularity,
                                             comm,
                                             WHOLEMEMORY_MT_DISTRIBUTED,
                                             WHOLEMEMORY_ML_NVME,
                                             param.granularity,
                                             nullptr,
                                             param.dtype,
                                             param.cooperative,
                                             rank);
    };
    wholememory_handle_t first = nullptr, second = nullptr, third = nullptr;
    // Three simultaneously live handles must have distinct IDs 0, 1, and 2.
    ASSERT_EQ(create(&first), WHOLEMEMORY_SUCCESS);
    ASSERT_NE(first, nullptr);
    EXPECT_EQ(first->handle_id, 0);
    ASSERT_EQ(create(&second), WHOLEMEMORY_SUCCESS);
    ASSERT_NE(second, nullptr);
    EXPECT_EQ(second->handle_id, 1);
    ASSERT_EQ(create(&third), WHOLEMEMORY_SUCCESS);
    ASSERT_NE(third, nullptr);
    EXPECT_EQ(third->handle_id, 2);
    EXPECT_EQ(comm->wholememory_map.size(), 3UL);

    // Free the middle handle, then verify the next allocation reuses ID 1
    // while the handles with IDs 0 and 2 remain live.
    ASSERT_EQ(wholememory::destroy_wholememory(second), WHOLEMEMORY_SUCCESS);
    EXPECT_EQ(comm->wholememory_map.size(), 2UL);
    ASSERT_EQ(create(&second), WHOLEMEMORY_SUCCESS);
    ASSERT_NE(second, nullptr);
    EXPECT_EQ(second->handle_id, 1);
    CheckNvmeHandle(second, comm, param, rank_entries, rank);

    // Leave ID 1 live, free IDs 0 and 2, and verify that ID 0 is reused next.
    ASSERT_EQ(wholememory::destroy_wholememory(first), WHOLEMEMORY_SUCCESS);
    ASSERT_EQ(wholememory::destroy_wholememory(third), WHOLEMEMORY_SUCCESS);
    EXPECT_EQ(comm->wholememory_map.size(), 1UL);
    ASSERT_EQ(create(&first), WHOLEMEMORY_SUCCESS);
    ASSERT_NE(first, nullptr);
    EXPECT_EQ(first->handle_id, 0);
    EXPECT_EQ(comm->wholememory_map.size(), 2UL);
    // RunNvmeHandleTest destroys the communicator with first and second live,
    // matching the ownership/cleanup coverage of wholememory_handle_tests.cpp.
  });
}

INSTANTIATE_TEST_SUITE_P(WholeMemoryNvmeHandleTests,
                         WholeMemoryNvmeHandleMultiCreateTests,
                         ::testing::Values(false, true));
