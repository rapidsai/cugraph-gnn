# Files changed to enable SCADA in `main-cugraph-gnn`

This inventory lists **87 SCADA-related files** in the current `main-cugraph-gnn` checkout. It includes 50 added files and 37 modified files, covering the core NVMe integration, tests, launchers, examples, and documentation. The snapshot is branch `scada-cugraph-gnn` at `f0cc8e5` plus its working tree before this report was created. The comparison uses the upstream `27.02-cugraph-gnn` checkout at `c74adf1` and their shared ancestor `88c9275`. [Checkout comparison](SCADA_CHECKOUT_COMPARISON.md)

| Status | Meaning |
| --- | --- |
| Added / Modified | The SCADA branch committed the addition or modification. |
| Added, local edits / Modified, local edits | The branch committed the addition or modification and the working tree has further edits. |
| Local addition / Local edit | The change exists only in the working tree. |

## Build and packaging

| File | Status | SCADA change |
| --- | --- | --- |
| [build.sh](../build.sh) | Modified | Adds the SCADA and observability build flags and passes the SCADA, NVRTC, and observability settings to CMake. |
| [ci/build_wheel_libwholegraph.sh](../ci/build_wheel_libwholegraph.sh) | Modified | Selects the `scada_nvrtc=true` dependency matrix for NVRTC wheels. |
| [conda/recipes/libwholegraph/recipe.yaml](../conda/recipes/libwholegraph/recipe.yaml) | Modified | Passes the NVRTC environment setting and adds conditional NVRTC and nvJitLink development dependencies. |
| [cpp/CMakeLists.txt](../cpp/CMakeLists.txt) | Modified, local edits | Configures the SCADA client, Linux and CCCL headers, native and runtime compilation, and observability. Local edits resolve headers and linking through the selected `SCADA::swap` target. |
| [cpp/cmake/scada_nvrtc_headers.cmake](../cpp/cmake/scada_nvrtc_headers.cmake) | Local addition | Stages the `scada`, `gdakis`, and `psa` headers found through the selected client target and its dependencies. |
| [cpp/cmake/thirdparty/get_rtcx.cmake](../cpp/cmake/thirdparty/get_rtcx.cmake) | Added | Configures the `rtcx` dependency for runtime compilation, caching, and header embedding. |
| [dependencies.yaml](../dependencies.yaml) | Modified | Declares conditional NVRTC and nvJitLink dependencies for Conda and CUDA wheels. |
| [python/libwholegraph/CMakeLists.txt](../python/libwholegraph/CMakeLists.txt) | Modified | Checks wheel dependency metadata and adds runtime library search paths for NVRTC and nvJitLink. |

## C++ APIs, allocation, and ingestion

| File | Status | SCADA change |
| --- | --- | --- |
| [cpp/include/wholememory/embedding.h](../cpp/include/wholememory/embedding.h) | Modified | Extends the native embedding constructor with cooperative access and GPU endpoint selection. |
| [cpp/include/wholememory/global_reference.h](../cpp/include/wholememory/global_reference.h) | Modified | Adds `wholememory_span_ref_t` for SCADA span, portal, and slab references. |
| [cpp/include/wholememory/tensor_description.h](../cpp/include/wholememory/tensor_description.h) | Modified | Defines cooperative SCADA record types and uses CUDA standard headers during NVRTC compilation. |
| [cpp/include/wholememory/wholememory.h](../cpp/include/wholememory/wholememory.h) | Modified | Adds the NVMe location, initialization entry point, allocation arguments, and store accessors. |
| [cpp/include/wholememory/wholememory_tensor.h](../cpp/include/wholememory/wholememory_tensor.h) | Modified | Extends the tensor constructor with cooperative access and GPU endpoint selection. |
| [cpp/src/cuda_macros.hpp](../cpp/src/cuda_macros.hpp) | Modified | Defines the compile-time switch used by SCADA observability code. |
| [cpp/src/scada_nvrtc/scada_nvrtc.cpp](../cpp/src/scada_nvrtc/scada_nvrtc.cpp) | Added | Compiles and loads SCADA CUDA kernels on demand and manages the compiled kernel cache. |
| [cpp/src/scada_nvrtc/scada_nvrtc.hpp](../cpp/src/scada_nvrtc/scada_nvrtc.hpp) | Added | Declares runtime compilation and kernel launch interfaces used by SCADA operations. |
| [cpp/src/scada_utils.cu](../cpp/src/scada_utils.cu) | Added | Resolves per-GPU SCADA sockets and implements the typed store lifecycle. |
| [cpp/src/scada_utils.cuh](../cpp/src/scada_utils.cuh) | Added | Declares typed SCADA store wrappers and fixed-size cooperative record types. |
| [cpp/src/wholememory/embedding.cpp](../cpp/src/wholememory/embedding.cpp) | Modified | Passes cooperative access and endpoint selection through embedding allocation. |
| [cpp/src/wholememory/embedding.hpp](../cpp/src/wholememory/embedding.hpp) | Modified | Updates the internal embedding allocation declaration with the SCADA arguments. |
| [cpp/src/wholememory/file_io.cu](../cpp/src/wholememory/file_io.cu) | Added | Implements binary file ingestion into scalar and cooperative SCADA storage. |
| [cpp/src/wholememory/file_io.cuh](../cpp/src/wholememory/file_io.cuh) | Added | Declares the SCADA file-ingestion function called by WholeMemory. |
| [cpp/src/wholememory/memory_handle.cpp](../cpp/src/wholememory/memory_handle.cpp) | Modified | Implements distributed NVMe handles, typed store allocation, and access to SCADA backing objects. |
| [cpp/src/wholememory/memory_handle.hpp](../cpp/src/wholememory/memory_handle.hpp) | Modified | Declares the extended internal allocator and SCADA handle accessors. |
| [cpp/src/wholememory/wholememory.cpp](../cpp/src/wholememory/wholememory.cpp) | Modified | Exposes initialization and store accessors, forwards allocation parameters, and routes NVMe file ingestion to SCADA. |
| [cpp/src/wholememory/wholememory_tensor.cpp](../cpp/src/wholememory/wholememory_tensor.cpp) | Modified | Forwards tensor dtype and SCADA arguments to the native allocator. |

## Distributed gather, scatter, and CUDA kernels

The first six files are under `cpp/src/wholememory_ops/`. All other files in this section are under its `functions/` subdirectory.

| File | Status | SCADA change |
| --- | --- | --- |
| [gather_op_impl.h](../cpp/src/wholememory_ops/gather_op_impl.h) | Modified | Declares the SCADA NCCL gather implementation. |
| [gather_op_impl_nccl.cu](../cpp/src/wholememory_ops/gather_op_impl_nccl.cu) | Modified | Dispatches NVMe gathers to SCADA and checks the NCCL backend. |
| [gather_op_impl_nccl_scada.cu](../cpp/src/wholememory_ops/gather_op_impl_nccl_scada.cu) | Added | Exchanges row requests and values, reads rows through SCADA on owner ranks, and restores request order. |
| [scatter_op_impl.h](../cpp/src/wholememory_ops/scatter_op_impl.h) | Modified | Declares the SCADA NCCL scatter implementation. |
| [scatter_op_impl_nccl.cu](../cpp/src/wholememory_ops/scatter_op_impl_nccl.cu) | Modified | Dispatches NVMe scatters to SCADA and checks the NCCL backend. |
| [scatter_op_impl_nccl_scada.cu](../cpp/src/wholememory_ops/scatter_op_impl_nccl_scada.cu) | Added | Routes row IDs and values to owner ranks and writes their local SCADA partitions. |
| [gather_scatter_func.cuh](../cpp/src/wholememory_ops/functions/gather_scatter_func.cuh) | Modified | Guards host-only dependencies and code so the shared device helpers can compile under NVRTC. |
| [gather_scatter_func.h](../cpp/src/wholememory_ops/functions/gather_scatter_func.h) | Modified | Declares the SCADA gather and scatter dispatch entry points. |
| [scada_gather_scatter_fun.cuh](../cpp/src/wholememory_ops/functions/scada_gather_scatter_fun.cuh) | Added | Implements scalar span and cooperative portal kernels and their launch logic. |
| [scada_gather_fun.cu](../cpp/src/wholememory_ops/functions/scada_gather_fun.cu) | Added | Dispatches SCADA gather by access mode, data type, and index type. |
| [scada_scatter_func.cu](../cpp/src/wholememory_ops/functions/scada_scatter_func.cu) | Added | Dispatches SCADA scatter by access mode, data type, and index type. |
| [scada_gather_func_impl_floating_data_int32_indices.cu](../cpp/src/wholememory_ops/functions/scada_gather_func_impl_floating_data_int32_indices.cu) | Added | Scalar gather for floating-point data with 32-bit row IDs. |
| [scada_gather_func_impl_floating_data_int64_indices.cu](../cpp/src/wholememory_ops/functions/scada_gather_func_impl_floating_data_int64_indices.cu) | Added | Scalar gather for floating-point data with 64-bit row IDs. |
| [scada_gather_func_impl_integer_data_int32_indices.cu](../cpp/src/wholememory_ops/functions/scada_gather_func_impl_integer_data_int32_indices.cu) | Added | Scalar gather for integer data with 32-bit row IDs. |
| [scada_gather_func_impl_integer_data_int64_indices.cu](../cpp/src/wholememory_ops/functions/scada_gather_func_impl_integer_data_int64_indices.cu) | Added | Scalar gather for integer data with 64-bit row IDs. |
| [scada_scatter_func_impl_floating_data_int32_indices.cu](../cpp/src/wholememory_ops/functions/scada_scatter_func_impl_floating_data_int32_indices.cu) | Added | Scalar scatter for floating-point data with 32-bit row IDs. |
| [scada_scatter_func_impl_floating_data_int64_indices.cu](../cpp/src/wholememory_ops/functions/scada_scatter_func_impl_floating_data_int64_indices.cu) | Added | Scalar scatter for floating-point data with 64-bit row IDs. |
| [scada_scatter_func_impl_integer_data_int32_indices.cu](../cpp/src/wholememory_ops/functions/scada_scatter_func_impl_integer_data_int32_indices.cu) | Added | Scalar scatter for integer data with 32-bit row IDs. |
| [scada_scatter_func_impl_integer_data_int64_indices.cu](../cpp/src/wholememory_ops/functions/scada_scatter_func_impl_integer_data_int64_indices.cu) | Added | Scalar scatter for integer data with 64-bit row IDs. |
| [scada_cooperative_gather_func_impl_floating_data_int32_indices.cu](../cpp/src/wholememory_ops/functions/scada_cooperative_gather_func_impl_floating_data_int32_indices.cu) | Added | Cooperative gather for floating-point data with 32-bit row IDs. |
| [scada_cooperative_gather_func_impl_floating_data_int64_indices.cu](../cpp/src/wholememory_ops/functions/scada_cooperative_gather_func_impl_floating_data_int64_indices.cu) | Added | Cooperative gather for floating-point data with 64-bit row IDs. |
| [scada_cooperative_gather_func_impl_integer_data_int32_indices.cu](../cpp/src/wholememory_ops/functions/scada_cooperative_gather_func_impl_integer_data_int32_indices.cu) | Added | Cooperative gather for integer data with 32-bit row IDs. |
| [scada_cooperative_gather_func_impl_integer_data_int64_indices.cu](../cpp/src/wholememory_ops/functions/scada_cooperative_gather_func_impl_integer_data_int64_indices.cu) | Added | Cooperative gather for integer data with 64-bit row IDs. |
| [scada_cooperative_scatter_func_impl_floating_data_int32_indices.cu](../cpp/src/wholememory_ops/functions/scada_cooperative_scatter_func_impl_floating_data_int32_indices.cu) | Added | Cooperative scatter for floating-point data with 32-bit row IDs. |
| [scada_cooperative_scatter_func_impl_floating_data_int64_indices.cu](../cpp/src/wholememory_ops/functions/scada_cooperative_scatter_func_impl_floating_data_int64_indices.cu) | Added | Cooperative scatter for floating-point data with 64-bit row IDs. |
| [scada_cooperative_scatter_func_impl_integer_data_int32_indices.cu](../cpp/src/wholememory_ops/functions/scada_cooperative_scatter_func_impl_integer_data_int32_indices.cu) | Added | Cooperative scatter for integer data with 32-bit row IDs. |
| [scada_cooperative_scatter_func_impl_integer_data_int64_indices.cu](../cpp/src/wholememory_ops/functions/scada_cooperative_scatter_func_impl_integer_data_int64_indices.cu) | Added | Cooperative scatter for integer data with 64-bit row IDs. |

## Python integration and feature loading

The cuGraph-PyG files are under `python/cugraph-pyg/cugraph_pyg/`. The binding and Torch helper files are under `python/pylibwholegraph/pylibwholegraph/`.

| File | Status | SCADA change |
| --- | --- | --- |
| [data/feature_store.py](../python/cugraph-pyg/cugraph_pyg/data/feature_store.py) | Modified | Carries `gpu_process_id` into distributed feature construction. |
| [tensor/dist_tensor.py](../python/cugraph-pyg/cugraph_pyg/tensor/dist_tensor.py) | Modified | Adds cooperative access and GPU endpoint options to distributed tensor and embedding construction. |
| [tensor/utils.py](../python/cugraph-pyg/cugraph_pyg/tensor/utils.py) | Modified | Forwards SCADA arguments from cuGraph-PyG to the tensor and embedding factories. |
| [binding/wholememory_binding.pyx](../python/pylibwholegraph/pylibwholegraph/binding/wholememory_binding.pyx) | Modified, local edits | Exposes `MlNvme`, SCADA initialization, and the extended native constructors. Local edits release the Python GIL during native scatter. |
| [torch/common_options.py](../python/pylibwholegraph/pylibwholegraph/torch/common_options.py) | Modified | Adds command-line options for the embedding location and cooperative SCADA access. |
| [torch/tensor.py](../python/pylibwholegraph/pylibwholegraph/torch/tensor.py) | Modified | Passes access mode and endpoint selection to Cython and explicitly rejects direct generic Parquet loading into NVMe. |
| [torch/utils.py](../python/pylibwholegraph/pylibwholegraph/torch/utils.py) | Local edit | Maps the Python location string `"nvme"` to `MlNvme`. |
| [loader/neighbor_loader.py](../python/cugraph-pyg/cugraph_pyg/loader/neighbor_loader.py) | Local edit | Documents the inherited `iter_without_features()` API used by RecSys. |
| [loader/node_loader.py](../python/cugraph-pyg/cugraph_pyg/loader/node_loader.py) | Local edit | Exposes iteration with deferred feature fetching. |
| [sampler/sampler.py](../python/cugraph-pyg/cugraph_pyg/sampler/sampler.py) | Local edit | Allows sampled batches to be assembled with feature gathering deferred to the caller. |

## Examples and launchers

| File | Status | SCADA change |
| --- | --- | --- |
| [scada/examples/MAG/scada_mag_lp_mnmg.py](examples/MAG/scada_mag_lp_mnmg.py) | Added | Provides a multi-GPU MAG link-prediction example with an NVMe feature location. |
| [scada/examples/RecSys/scada_recsys_fp32.py](examples/RecSys/scada_recsys_fp32.py) | Added, local edits | Provides the RecSys training example. Local edits cover paired feature gathers, training and validation work, and performance reporting. |
| [scada/examples/RecSys/feature_loading.py](examples/RecSys/feature_loading.py) | Added, local edits | Stages Parquet features and populates the distributed tensor through scatter. Local edits add one-shard lookahead prefetch. |
| [scada/examples/RecSys/make_dummy_dataset.py](examples/RecSys/make_dummy_dataset.py) | Added, local edits | Generates input datasets for RecSys. Local edits improve sharding, parallel generation and writing, and Parquet output. |
| [scada/examples/RecSys/dataset_utils.py](examples/RecSys/dataset_utils.py) | Local addition | Checks output-directory readiness and computes per-rank validation partitions. |
| [scada/examples/RecSys/performance_timing.py](examples/RecSys/performance_timing.py) | Added, local edits | Records RecSys wall-clock and CUDA event timings. Local edits extend training measurements. |
| [scada/examples/performance_timing.py](examples/performance_timing.py) | Added | Provides wall-clock and CUDA timing helpers for SCADA examples. |
| [scada/scripts/run_rapids_ci_arm64.sh](scripts/run_rapids_ci_arm64.sh) | Added, local edits | Builds and smoke-tests the ARM64 container with SCADA host paths mounted. Local edits improve argument handling, restart behavior, and dependency imports. |
| [scada/scripts/run_rapids_ci_x86.sh](scripts/run_rapids_ci_x86.sh) | Added, local edits | Builds and smoke-tests the x86 container with SCADA host paths mounted. Local edits improve argument handling, restart behavior, and dependency imports. |

## Tests

| File | Status | SCADA change |
| --- | --- | --- |
| [cpp/tests/CMakeLists.txt](../cpp/tests/CMakeLists.txt) | Local edit | Registers the serial SCADA NVMe handle test when `BUILD_WITH_SCADA` is enabled. |
| [cpp/tests/wholememory/wholememory_handle_nvme_tests.cpp](../cpp/tests/wholememory/wholememory_handle_nvme_tests.cpp) | Local addition | Covers scalar and cooperative NVMe handle allocation, partitions, IDs, and cleanup. |
| [python/cugraph-pyg/cugraph_pyg/tests/loader/test_neighbor_loader.py](../python/cugraph-pyg/cugraph_pyg/tests/loader/test_neighbor_loader.py) | Local edit | Tests the deferred feature-fetching iterator used by RecSys. |
| [python/pylibwholegraph/pylibwholegraph/tests/pylibwholegraph/test_tensor_file_formats.py](../python/pylibwholegraph/pylibwholegraph/tests/pylibwholegraph/test_tensor_file_formats.py) | Local edit | Checks that the NVMe location and SCADA arguments reach the mocked native tensor constructor. |
| [scada/examples/RecSys/tests/test_dataset_generation.py](examples/RecSys/tests/test_dataset_generation.py) | Local addition | Verifies dataset generation, sharding, and output handling. |
| [scada/examples/RecSys/tests/test_dataset_regressions.py](examples/RecSys/tests/test_dataset_regressions.py) | Local addition | Covers dataset and loader regressions relevant to the RecSys workflow. |
| [scada/scripts/tests/test_launchers.py](scripts/tests/test_launchers.py) | Local addition | Exercises both launchers with mocked builds, smoke checks, dataset mounts, and restarts. |

## Documentation and release metadata

| File | Status | SCADA change |
| --- | --- | --- |
| [scada/SCADA_CHANGELOG.md](SCADA_CHANGELOG.md) | Added | Records SCADA integration release changes. |
| [scada/SCADA_VERSION](SCADA_VERSION) | Added | Records the SCADA integration version. |
| [scada/examples/MAG/README.md](examples/MAG/README.md) | Added | Documents installation, host setup, container launch, and the MAG example. |
| [scada/examples/RecSys/README.md](examples/RecSys/README.md) | Added, local edits | Documents host setup, dataset generation, RecSys execution, and profiling. |
| [scada/NVME_SCADA_IMPLEMENTATION_SUMMARY.md](NVME_SCADA_IMPLEMENTATION_SUMMARY.md) | Local addition | Traces SCADA NVMe allocation, bindings, distributed I/O, and verification limits. |
| [scada/SCADA_CHECKOUT_COMPARISON.md](SCADA_CHECKOUT_COMPARISON.md) | Local addition | Compares upstream 27.02 with the SCADA checkout. |
| [scada/examples/RecSys/DATA_GENERATION_REPORT.md](examples/RecSys/DATA_GENERATION_REPORT.md) | Local addition | Records dataset generation and parallel write changes with local CPU results. |
| [scada/examples/RecSys/OPTIMIZATION_REPORT.md](examples/RecSys/OPTIMIZATION_REPORT.md) | Local addition | Records RecSys training and feature-loading optimizations, including WholeMemory scatter. |

## Reconciliation with Git

The committed diff from `88c9275` contains 72 files. Two match their upstream counterparts byte for byte and carry upstream changes. [CHANGELOG.md](../CHANGELOG.md) is the upstream release changelog update. [wholememory_handle_tests.cpp](../cpp/tests/wholememory/wholememory_handle_tests.cpp) contains the upstream RMM statistics-resource compatibility change. The SCADA-specific handle coverage is in the new NVMe test file listed above.

The other 70 committed paths comprise 40 additions and 30 modifications. Nine of those files also have local edits. The working tree contributes seven additional edits to existing files and ten new files, yielding 87 distinct paths before this report.

Five further working-tree entries are symlinks replaced with regular files. Each replacement has the same bytes as the original symlink's target, so these entries are outside the SCADA total.

- [python/cugraph-pyg/LICENSE](../python/cugraph-pyg/LICENSE)
- [python/cugraph-pyg/cugraph_pyg/VERSION](../python/cugraph-pyg/cugraph_pyg/VERSION)
- [python/libwholegraph/libwholegraph/VERSION](../python/libwholegraph/libwholegraph/VERSION)
- [python/pylibwholegraph/LICENSE](../python/pylibwholegraph/LICENSE)
- [python/pylibwholegraph/pylibwholegraph/VERSION](../python/pylibwholegraph/pylibwholegraph/VERSION)

The inventory records net differences in the current checkout. It was checked against Git and the files on disk. No build or hardware validation was part of this report.
