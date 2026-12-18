# SCADA support in `27.02-cugraph-gnn` and `main-cugraph-gnn`

Both checkouts report RAPIDS version `27.02.00`. The upstream `27.02-cugraph-gnn` checkout exposes host and GPU device storage through WholeMemory. The `main-cugraph-gnn` checkout adds SCADA-backed NVMe as a third storage location, with changes across the native build, distributed allocation and CUDA operations, Python bindings, and example applications. Enabling it requires the SCADA-capable build and a running SCADA service on the host.

## Checkouts compared

| Checkout | Revision | Scope |
| --- | --- | --- |
| `27.02-cugraph-gnn` | `main` at `c74adf1` | Clean upstream checkout. The build, WholeMemory API, and Python bindings have no SCADA integration. |
| `main-cugraph-gnn` | `scada-cugraph-gnn` at `f0cc8e5` | SCADA branch plus the current working-tree changes, including uncommitted fixes and tests. |

The checkouts share upstream commit `88c9275`. The upstream checkout also contains subsequent CI and wheel changes. The comparison below covers differences that affect SCADA enablement. [Upstream WholeMemory storage enum](../../27.02-cugraph-gnn/cpp/include/wholememory/wholememory.h) · [SCADA branch storage enum and allocation API](../cpp/include/wholememory/wholememory.h)

## 1. Build and dependencies

| Component | Difference in `main-cugraph-gnn` |
| --- | --- |
| Build entry point | `build.sh --enable-scada` passes `BUILD_WITH_SCADA=ON` and `WHOLEGRAPH_SCADA_NVRTC=1` to CMake. An explicit CMake build can enable SCADA and select ahead-of-time kernel compilation with `WHOLEGRAPH_SCADA_NVRTC=OFF`. `--enable-scada-observability` also enables initialization and ingestion logs and sampled gather/scatter metrics. |
| SCADA client | CMake requests the installed `scada-swap` 0.6.0-compatible package first. If the package does not supply `SCADA::swap`, CMake uses CPM to obtain `NVIDIA/scada-client` at `v0.6.1`. The working-tree fix links the selected `SCADA::swap` target through CMake and uses its transitive dependencies. |
| Linux headers and CCCL | The build stages the host's `linux/udmabuf.h` in an isolated include directory. This gives the SCADA dependency access to the required Linux header without altering CCCL's search for standard headers. CMake can also use CCCL from the active Conda environment. |
| Runtime CUDA compilation | The NVRTC path requires NVRTC and nvJitLink. It embeds the needed headers, compiles SCADA kernels on demand with `rtcx`, and caches compiled code. The working-tree fix takes the SCADA headers from the same CMake dependency graph used for native linking. `WHOLEGRAPH_SCADA_NVRTC_CACHE_DIR` controls the cache location. |
| Wheel dependencies | The `scada_nvrtc=true` dependency matrix entry adds the CUDA runtime compilation dependencies. The `libwholegraph` wheel configuration checks for those dependencies when the NVRTC build uses CUDA wheels. This dependency setting is separate from the native `BUILD_WITH_SCADA` switch. |

The upstream build lacks the SCADA build options, client dependency, and runtime kernel compilation path. [Build script](../build.sh) · [WholeGraph CMake](../cpp/CMakeLists.txt) · [SCADA header staging](../cpp/cmake/scada_nvrtc_headers.cmake) · [Runtime compiler](../cpp/src/scada_nvrtc/scada_nvrtc.cpp) · [Wheel configuration](../python/libwholegraph/CMakeLists.txt) · [Dependency matrix](../dependencies.yaml)

## 2. Native allocation and distributed reads and writes

The upstream WholeMemory location enum contains host and device storage. The SCADA branch adds `WHOLEMEMORY_ML_NVME`. It uses the existing distributed partitioning model and creates a typed SCADA store for each rank's local partition. A store connects to a SCADA endpoint, allocates a slab, and exposes the span or portal that GPU kernels use to access it. [Public API](../cpp/include/wholememory/wholememory.h) · [Handle allocation](../cpp/src/wholememory/memory_handle.cpp) · [SCADA store wrapper](../cpp/src/scada_utils.cuh)

The endpoint resolver derives a socket name of the form `scadad.swap.gpu<ID>.sock`. It uses `gpu_process_id` to select a device from `CUDA_VISIBLE_DEVICES` and checks `SCADA_SOCKET_DIR` before its default locations. When `CUDA_VISIBLE_DEVICES` is unset or empty, the resolver defaults to GPU 0. RecSys passes the local CUDA device index so the endpoint selection follows the process's visible-device list. [Socket selection](../cpp/src/scada_utils.cu) · [RecSys application](examples/RecSys/scada_recsys_fp32.py)

For NVMe, the distributed operation uses NCCL to route indices and values between ranks. Gather sends requested row IDs to their owners, reads the rows through SCADA, returns the values to requesters, and restores request order. Scatter sends row IDs and input values to the owners and writes those rows through SCADA. Both access modes support `int32`, `int64`, `float32`, and `float64` storage. [SCADA gather](../cpp/src/wholememory_ops/gather_op_impl_nccl_scada.cu) · [SCADA scatter](../cpp/src/wholememory_ops/scatter_op_impl_nccl_scada.cu) · [CUDA kernels](../cpp/src/wholememory_ops/functions/scada_gather_scatter_fun.cuh)

| Access mode | How it reads and writes | Record sizing |
| --- | --- | --- |
| Scalar span | GPU threads access typed values through a SCADA span. | Uses the scalar type. |
| Cooperative group | CUDA thread groups read and write fixed-size records through a SCADA portal. | The row stride in bytes must be 512, 1024, 2048, or 4096. A contiguous 1024-column `float32` row uses 4096 bytes. |

NVMe backs the stored tensor. Gathered batches and NCCL staging buffers still need GPU memory. Every rank must participate in the collective operation in the same order, including ranks with empty inputs. [Native implementation summary](NVME_SCADA_IMPLEMENTATION_SUMMARY.md)

## 3. Python APIs and ingestion

- **Tensor creation.** `DistTensor` and the feature-store adapters pass the storage location and endpoint selection into the WholeGraph Python factories. `DistTensor` also forwards the cooperative access flag. The Cython binding passes these arguments to the extended native creation API. The working-tree converter fix maps `"nvme"` to `WholeMemoryMemoryLocation.MlNvme`. At the SCADA branch's committed revision, the enum existed in the binding while this converter still accepted only `"cpu"` and `"cuda"`. [DistTensor](../python/cugraph-pyg/cugraph_pyg/tensor/dist_tensor.py) · [FeatureStore](../python/cugraph-pyg/cugraph_pyg/data/feature_store.py) · [Converter](../python/pylibwholegraph/pylibwholegraph/torch/utils.py) · [Cython binding](../python/pylibwholegraph/pylibwholegraph/binding/wholememory_binding.pyx)
- **Build compatibility.** The SCADA branch extends native tensor and allocation signatures. Use `libwholegraph`, `pylibwholegraph`, and `cugraph-pyg` built from the same SCADA checkout so the compiled bindings and Python callers agree on those signatures. [Native allocation API](../cpp/include/wholememory/wholememory.h) · [Python tensor factory](../python/pylibwholegraph/pylibwholegraph/torch/tensor.py)
- **Binary input.** The native file loader dispatches NVMe handles to SCADA-specific ingestion, including the scalar and cooperative paths. [File-loading dispatch](../cpp/src/wholememory/wholememory.cpp) · [Native ingestion](../cpp/src/wholememory/file_io.cu)
- **Parquet input.** The generic WholeMemory Parquet constructor requires local tensor views and rejects direct NVMe loading. RecSys reads Parquet shard metadata and stages rows in GPU buffers, then scatters into an NVMe `DistTensor` using global row IDs. Ranks with no shard in a step contribute empty inputs. With the `pylibcudf` path, the working-tree version can prefetch the next shard while the current shard is written. `FeatureStore` registers the populated `DistTensor` by reference. [Generic constructor](../python/pylibwholegraph/pylibwholegraph/torch/tensor.py) · [RecSys loader](examples/RecSys/feature_loading.py) · [FeatureStore](../python/cugraph-pyg/cugraph_pyg/data/feature_store.py)

## 4. Examples, launchers, and host setup

The SCADA checkout adds multi-GPU examples for Microsoft Academic Graph (MAG) link prediction and RecSys training. The RecSys working-tree changes also support deferred feature fetching through `NeighborLoader.iter_without_features()` and shared feature gathers across two training views. These reduce work in the application after SCADA storage has been configured. [MAG runbook](examples/MAG/README.md) · [RecSys runbook](examples/RecSys/README.md) · [RecSys optimization report](examples/RecSys/OPTIMIZATION_REPORT.md)

The ARM64 and x86 container launchers mount the host source checkout, datasets, SCADA sockets, and SCADA development files. The documented commands pass `--build-arg --enable-scada` to enable the native build. The launchers currently require the host package layout, including the headers and static libraries they bind-mount, even though the working-tree CMake change can resolve the client dependency without a hardcoded archive path. The host setup guides cover device configuration, starting the SCADA service, and checking socket visibility and client permissions. [ARM64 launcher](scripts/run_rapids_ci_arm64.sh) · [x86 launcher](scripts/run_rapids_ci_x86.sh) · [Host setup](examples/RecSys/README.md)

The updated launcher smoke checks import the modules appropriate to the selected build targets and run small GPU operations. The default dependency set supplies `pylibcugraph`, which the smoke test imports. This avoids the reported `ModuleNotFoundError` from trying to import the separate `cugraph` package in that environment. A passing smoke test confirms basic package and GPU availability. An NVMe allocation and I/O test is needed to verify the SCADA path. [Launcher smoke checks](scripts/run_rapids_ci_arm64.sh) · [Mocked launcher tests](scripts/tests/test_launchers.py)

## 5. Tests and current limits

| Check | What it covers |
| --- | --- |
| `WHOLEMEMORY_HANDLE_NVME_TEST` | Working-tree C++ suite registered only for SCADA builds with tests enabled. It covers 20 create/destroy parameter combinations across four dtypes and five access configurations, plus two multi-handle lifecycle cases. It checks partition metadata, the SCADA span and portal, and communicator cleanup. |
| Python NVMe creation regression | Checks that a request for `"nvme"` reaches the WholeMemory binding with the correct location enum, cooperative setting, and endpoint index. The test substitutes the native allocation call. |
| Launcher regressions | Exercise mocked Docker and container entry points for both architectures, including build, smoke checks, and restart behavior. |

[CTest registration](../cpp/tests/CMakeLists.txt) · [NVMe handle tests](../cpp/tests/wholememory/wholememory_handle_nvme_tests.cpp) · [Python regression test](../python/pylibwholegraph/pylibwholegraph/tests/pylibwholegraph/test_tensor_file_formats.py) · [Launcher regressions](scripts/tests/test_launchers.py)

- The cache-policy embedding adapters forward `cooperative` and `gpu_process_id`. The corresponding embedding factories currently lack those parameters, so this path can fail before allocation. The ordinary tensor path has the required arguments. [cuGraph-PyG adapters](../python/cugraph-pyg/cugraph_pyg/tensor/utils.py) · [WholeGraph embedding factories](../python/pylibwholegraph/pylibwholegraph/torch/embedding.py)
- The communicator capability query recognizes host and device locations and currently reports NVMe as unsupported. The NVMe handle tests exercise allocation directly. [Communicator capability query](../cpp/src/wholememory/communicator.cpp) · [NVMe handle tests](../cpp/tests/wholememory/wholememory_handle_nvme_tests.cpp)
- The NVMe handle suite verifies allocation and lifecycle. Data integrity for distributed gather/scatter, persistence, and throughput still require runtime validation on a SCADA host. This report is based on local source inspection. It adds no new CUDA build, hardware run, or benchmark result. [Implementation and verification notes](NVME_SCADA_IMPLEMENTATION_SUMMARY.md)
