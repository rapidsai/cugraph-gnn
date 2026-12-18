# SCADA tests in `main-cugraph-gnn`

`WHOLEMEMORY_HANDLE_NVME_TEST` is the native suite that allocates real SCADA-backed NVMe storage. Python regressions check the arguments passed to WholeGraph and the feature-loading behavior used by RecSys. Launcher checks cover build, import, and restart behavior. This report describes the current working tree on branch `scada-cugraph-gnn` at `f0cc8e5`, including the local tests and registration changes. [SCADA file inventory](SCADA_FILE_INVENTORY.md)

## Test inventory

| Check | Cases | What it exercises | Runtime needed |
| --- | --- | --- | --- |
| [C++ NVMe handle suite](../cpp/tests/wholememory/wholememory_handle_nvme_tests.cpp) | 22 GoogleTest cases in one CTest target | Real NVMe handle allocation, partition metadata, ID reuse, and cleanup | SCADA-enabled build, CUDA GPU, and a reachable SCADA server for each selected GPU |
| [Python NVMe tensor creation regression](../python/pylibwholegraph/pylibwholegraph/tests/pylibwholegraph/test_tensor_file_formats.py#L18) | 2 pytest parameters | Public PyTorch tensor factory and conversion to the Cython binding's NVMe enum | Installed `pylibwholegraph` with the matching compiled binding, PyTorch, NumPy, and pytest. The allocation call is mocked. |
| [NeighborLoader deferred feature regression](../python/cugraph-pyg/cugraph_pyg/tests/loader/test_neighbor_loader.py#L49) | 3 pytest parameters | Sampled topology and IDs with feature fetching deferred, plus restoration of feature fetching for ordinary iteration | Single CUDA GPU, NCCL, and the cuGraph-PyG test environment |
| [RecSys application regressions](examples/RecSys/tests/test_dataset_regressions.py) | 11 `unittest` cases | Feature-gather ordering, staged scatter orchestration, partitioning, and training and validation edge cases | CPU only. GPU and distributed collaborators are replaced by test doubles. |
| [RecSys dataset generation tests](examples/RecSys/tests/test_dataset_generation.py) | 3 `unittest` cases | Worker assignment and Parquet output | CPU with PyTorch and PyArrow |
| [Launcher regression tests](scripts/tests/test_launchers.py) | 6 `unittest` cases | ARM64 and x86 host validation, Docker arguments, smoke import selection, and restart | CPU with Bash and Python. Docker, the build, and GPU commands are mocked. |
| [Launcher runtime smoke checks](scripts/run_rapids_ci_arm64.sh#L411) | One sequence after the initial build on either architecture | Package imports, native library installation, and basic CUDA operations | Running GPU container with the selected build and dependencies |

## Native WholeMemory NVMe suite

`cpp/CMakeLists.txt` loads the CTest targets when `BUILD_TESTS=ON` in a top-level WholeGraph build. With `BUILD_WITH_SCADA=ON`, `cpp/tests/CMakeLists.txt` creates `WHOLEMEMORY_HANDLE_NVME_TEST`, defines `WITH_SCADA_SUPPORT` for it, and applies the `SCADA` and `NVME` CTest labels. `RUN_SERIAL=TRUE` keeps this executable from running alongside other CTest jobs. The executable itself starts one worker process per visible GPU. [Top-level test setup](../cpp/CMakeLists.txt#L462) · [NVMe CTest registration](../cpp/tests/CMakeLists.txt#L107)

| Test family | Configurations | Assertions |
| --- | --- | --- |
| `CreateDestroy` | 20 cases from `int32`, `int64`, `float32`, and `float64`. Each dtype is tested with a 128-byte scalar span row and cooperative records of 512, 1024, 2048, and 4096 bytes. | Each case allocates with a default equal partition and then an explicit partition of `256 * (rank + 1)` rows per rank. It checks distributed NVMe location and type, logical size, granularity, dtype tags, non-null local span and portal, communicator identity, per-rank sizes and offsets, and the offset at the end of the last partition. It checks handle ID `0` and an empty handle map after each destroy. |
| `ReusesIdsAndCleansUpLiveHandles` | 2 `float32` cases. One uses a 128-byte scalar span row and one uses a 4096-byte cooperative record. | Creates three live handles with IDs `0`, `1`, and `2`, then verifies that freed IDs `1` and `0` are reused. It leaves two handles live so communicator destruction exercises ownership cleanup. |

The test discovers CUDA devices in a child process and initializes CUDA and WholeMemory in the GPU workers. It shares the communicator ID through pipes. When `CUDA_VISIBLE_DEVICES` is set, it keeps the supplied mapping and passes each worker's local rank as the GPU endpoint index. When the variable is unset or empty, the workers populate it with consecutive device IDs. The test fails if there are no visible GPUs or allocation cannot reach the required SCADA service. It allocates directly because the generic communicator capability query currently handles only host and device locations. [Test harness and assertions](../cpp/tests/wholememory/wholememory_handle_nvme_tests.cpp#L75) · [Capability query](../cpp/src/wholememory/communicator.cpp#L347) · [SCADA endpoint selection](../cpp/src/scada_utils.cu#L112)

### Running on a configured SCADA host

From the repository root, with the matching CUDA and SCADA build dependencies active, select the GPUs with reachable SCADA endpoints. The example uses two GPUs and the default socket directory. A single GPU can exercise allocation and cleanup. Two or more GPUs are needed to exercise unequal partitions across ranks. [Host and socket setup](examples/RecSys/README.md#step-3-verify-scada-and-mps-services) · [Build flags](../build.sh#L163)

```bash
./build.sh libwholegraph tests --enable-scada
CUDA_VISIBLE_DEVICES=0,1 SCADA_SOCKET_DIR=/var/run/scada \
  ctest --test-dir cpp/build -R '^WHOLEMEMORY_HANDLE_NVME_TEST$' --output-on-failure
```

For an existing `cpp/build` configured with `BUILD_TESTS=ON` and `BUILD_WITH_SCADA=ON`, build just the executable with `cmake --build cpp/build --target WHOLEMEMORY_HANDLE_NVME_TEST`. Use `ctest --test-dir cpp/build -L '^SCADA$' -N` to confirm CTest registration. [Test source usage notes](../cpp/tests/wholememory/wholememory_handle_nvme_tests.cpp#L20)

## Python and RecSys coverage

- **NVMe location conversion.** The pytest test calls `create_wholememory_tensor` with location `"nvme"`, type `"distributed"`, shape `[4, 1024]`, dtype `float32`, partition `[2, 2]`, GPU endpoint index `1`, and each value of the cooperative flag. It asserts that the binding receives `MlNvme`, `MtDistributed`, the original communicator and partition, and the expected access mode and endpoint index. The test replaces the allocation call and the return wrapper, so it checks the Python-to-binding contract before native allocation. [Tensor creation regression](../python/pylibwholegraph/pylibwholegraph/tests/pylibwholegraph/test_tensor_file_formats.py#L18)
- **Deferred feature fetching.** The `NeighborLoader` regression covers homogeneous CSR, homogeneous COO, and heterogeneous COO. It fails on any feature-store lookup during `iter_without_features()`, checks sampled edges, global IDs, and batch metadata, then verifies that ordinary iteration fetches features. This single-GPU test supports the RecSys paired-gather path and uses regular feature storage. [NeighborLoader regression](../python/cugraph-pyg/cugraph_pyg/tests/loader/test_neighbor_loader.py#L49) · [Single-GPU fixture](../python/cugraph-pyg/cugraph_pyg/tests/conftest.py#L55)
- **RecSys orchestration.** CPU doubles verify that paired gather deduplicates row IDs and restores each view's order, and that the loader starts reading the next shard during the current mock scatter and supplies an empty scatter step when needed. Other cases cover preserving an existing dataset, empty training ranks, explicit held-out links, partial batches, and edge-weighted validation that excludes padding. [RecSys application regressions](examples/RecSys/tests/test_dataset_regressions.py)
- **RecSys input generation.** CPU tests check that each shard has one assigned writer, including when workers outnumber tasks. The Parquet tests check row-group sizes, row and column order, exact values, Snappy compression, dictionary settings, and the named float columns of an empty shard. [Dataset generation tests](examples/RecSys/tests/test_dataset_generation.py)

Run the focused pytest cases from an environment with the matching source builds installed. The NeighborLoader command also requires a CUDA GPU. Run the `unittest` suite from the repository root. The three generator cases skip when PyTorch or PyArrow is unavailable.

```bash
python -m pytest -q \
  python/pylibwholegraph/pylibwholegraph/tests/pylibwholegraph/test_tensor_file_formats.py::test_create_nvme_tensor_reaches_binding
python -m pytest -q \
  python/cugraph-pyg/cugraph_pyg/tests/loader/test_neighbor_loader.py::test_neighbor_loader_iter_without_features
python -B -m unittest discover -s scada/examples/RecSys/tests -v
```

## Launcher and environment checks

The six mocked launcher tests cover both architectures. They verify accepted dataset argument forms, paths containing spaces, invalid paths rejected before Docker, platform flags, optional image pulls, build and restart markers, and restored CUDA build variables when a retained environment reopens. They also assert that the default smoke test requests `pylibcugraph`, addressing the earlier missing `cugraph` import. [Mocked tests](scripts/tests/test_launchers.py) · [Launcher report](scripts/SCADA_LAUNCHER_REPORT.md)

On an actual container build, the launcher lists visible GPUs, checks for `libwholegraph.so` when the build target requires it, and imports modules selected from the build targets and the dependency set. The default environment adds CuPy and PyTorch device checks and verifies that a four-element CUDA reduction returns `6` in each library. [Runtime smoke checks](scripts/run_rapids_ci_arm64.sh#L411)

```bash
python -B -m unittest discover -s scada/scripts/tests -v
```

## Coverage gaps and verification status

- **NVMe payloads.** The handle suite checks allocation, metadata, and lifecycle. The generic WholeMemory gather and scatter suites exercise host and CUDA-device storage. NVMe gather/scatter round trips, including cross-rank row ownership, empty index batches, and binary ingestion, remain uncovered by a dedicated native payload test here. Persistence and throughput also require separate measurements. [Handle suite scope](../cpp/tests/wholememory/wholememory_handle_nvme_tests.cpp#L20) · [Generic gather cases](../cpp/tests/wholememory_ops/wholememory_gather_tests.cu) · [Generic scatter cases](../cpp/tests/wholememory_ops/wholememory_scatter_tests.cu)
- **Standalone NVRTC gather test.** CMake defines the opt-in `WHOLEGRAPH_SCADA_BUILD_NVRTC_TEST` flag and a `SCADA_NVRTC_COOP_GATHER_TEST` executable target. The target references `cpp/tests/scada_nvrtc/scada_nvrtc_coop_gather_test.cu`, which is absent in this checkout. The flag defaults to `OFF`. Enabling it on a SCADA NVRTC build requires restoring the source or changing the target definition. [NVRTC test option](../cpp/CMakeLists.txt#L59) · [Executable declaration](../cpp/CMakeLists.txt#L419)
- **Verified for this report.** The 11 CPU RecSys regressions and six mocked launcher cases passed. The three generator cases were skipped because PyTorch and PyArrow were unavailable locally. An isolated CMake configure with stub dependencies verified that the NVMe target is registered only with SCADA enabled, with both labels and serial execution. That check did not compile the executable.
- **Pending runtime checks.** The native CUDA build, 22 GPU/SCADA handle cases, focused pytest cases, and in-container CUDA smoke operations were not run here. The local environment lacks the matching Python package builds and a CUDA/SCADA host, and its CMake 4.2.3 is below the project's 4.3 minimum. [CMake minimum](../cpp/CMakeLists.txt#L8)
