# NVMe support through SCADA: Python and C++ implementation summary

Prepared December 13, 2026, from the current checkout, including the uncommitted
fixes and tests added in this session. This describes the branch's implementation,
not a diff against a specified upstream revision or a claim of GPU validation.

The implementation adds SCADA-backed NVMe as a WholeMemory storage location.
Distributed feature tensors keep their partitioning and gather/scatter interface,
while their owning ranks access SCADA stores through GPU kernels. Model weights,
sampled feature batches, communication buffers, and SCADA portal resources still
need memory outside NVMe.

**Current status:** the C++ allocation and operation paths are present, and the
Python location converter now maps `"nvme"` to `MlNvme`. A regression test checks
that tensor creation reaches the binding with the SCADA configuration intact.
The cache-enabled embedding path still has the argument mismatch documented in
item 12. Full CUDA/SCADA execution remains unverified locally.

**1. Storage model and access modes**

`WHOLEMEMORY_ML_NVME` identifies the storage location. It is distinct from the
memory type: SCADA allocations use `WHOLEMEMORY_MT_DISTRIBUTED`. The allocator
currently forces NVMe requests to that memory type. NVMe gather/scatter requires
the NCCL distributed backend; NVSHMEM is not an interchangeable NVMe backend.

Two SCADA access modes are implemented:

| Mode | Python selector | Storage representation | Row constraints |
| --- | --- | --- | --- |
| Scalar span | `cooperative=False` | Scalar values accessed through a SCADA span | Does not use the cooperative record-size tag |
| Cooperative group | `cooperative=True` | Fixed-size SCADA records accessed by CUDA thread groups | Row stride in bytes must match 512, 1024, 2048, or 4096 |

The NVMe allocator specializes for `int32`, `int64`, `float32`, and `float64`.
The broader WholeMemory dtype enum does not imply NVMe support for every dtype.
A contiguous 1024-column float32 feature row occupies 4096 bytes and therefore
fits the largest cooperative record. Padded tensors must account for row stride,
not only the logical number of columns.

Primary definitions:
[wholememory.h](../cpp/include/wholememory/wholememory.h),
[tensor_description.h](../cpp/include/wholememory/tensor_description.h), and
[memory_handle.cpp](../cpp/src/wholememory/memory_handle.cpp).

**2. Python distributed tensor and feature-store APIs**

[dist_tensor.py](../python/cugraph-pyg/cugraph_pyg/tensor/dist_tensor.py) adds
`cooperative` and `gpu_process_id` to tensor and embedding construction and
forwards them through empty, in-memory, and file-backed construction paths.
The existing indexing interface remains the application's gather/scatter entry
point: reading selected rows gathers them, and assigning rows scatters values.

[tensor/utils.py](../python/cugraph-pyg/cugraph_pyg/tensor/utils.py) passes storage
location, dtype, partition information, cooperative mode, and endpoint selection
to the WholeGraph factories. `backend="nccl"` selects distributed memory in this
adapter. The ordinary tensor factory and the cache-policy embedding factory are
separate branches; the latter currently has the mismatch described in item 12.

[feature_store.py](../python/cugraph-pyg/cugraph_pyg/data/feature_store.py) accepts
`gpu_process_id` and forwards it when constructing distributed feature storage.
It also recognizes an already-created `DistTensor` and retains it by reference.
Registration does not relocate that tensor to the FeatureStore's configured
location, so the tensor's own location and cooperative setting remain decisive.

The RecSys example supplies `torch.cuda.current_device()` as the endpoint index
for NVMe tensors. This is a local visible-device index; it should not be confused
with a global distributed rank on a multi-node deployment.

**3. Python-to-C++ binding propagation**

[torch/tensor.py](../python/pylibwholegraph/pylibwholegraph/torch/tensor.py) extends
WholeMemory tensor creation and file-list construction with `cooperative` and
`gpu_process_id`. It builds a tensor description containing shape, strides, and
dtype, converts the memory type/location, and calls the Cython binding.

[wholememory_binding.pyx](../python/pylibwholegraph/pylibwholegraph/binding/wholememory_binding.pyx)
exposes `MlNvme`, declares the extended native signatures, and passes the new
arguments into tensor and embedding creation. It also exposes `init_scada_env`.

The normal tensor creation chain is:

```text
DistTensor
  -> create_wg_dist_tensor
  -> create_wholememory_tensor (Python)
  -> Cython create_wholememory_tensor
  -> wholememory_create_tensor (C++)
  -> wholememory_malloc
  -> create_wholememory
  -> distributed_scada_wholememory_impl
```

The location converter accepts `"cuda"`, `"cpu"`, and `"nvme"`, mapping them to
device, host, and NVMe binding enums respectively.

**4. Native tensor descriptions and handles**

[wholememory_tensor.cpp](../cpp/src/wholememory/wholememory_tensor.cpp) forwards
the tensor dtype, cooperative flag, and GPU process ID to allocation. It derives
allocation size from the tensor description and derives allocation granularity
from element size multiplied by the first stride. Passing dtype explicitly is
necessary because the SCADA allocator chooses typed store implementations.

[wholememory.cpp](../cpp/src/wholememory/wholememory.cpp) forwards these arguments
through the public allocation API. Its `wholememory_scada_init` entry point can
set a process-wide memory type/location override. That override is separate from
explicit per-tensor storage selection and affects subsequent public allocation
requests when set.

The native API also exposes the store dtype, cooperative record-size tag, local
span, local portal, and slab ID for NVMe handles.

**5. SCADA allocation, endpoint selection, and lifecycle**

[memory_handle.cpp](../cpp/src/wholememory/memory_handle.cpp) implements
`distributed_scada_wholememory_impl<VALUET, SCADA_DATA_TYPE>`. Creation follows
the existing distributed partition strategy, computes each rank's local
allocation, and creates a typed SCADA store for that rank. Destruction releases
the store and its owned SCADA resources. Handles remain registered in the
communicator's handle map, so explicit handle destruction and communicator
cleanup use the existing ownership mechanism.

[scada_utils.cuh](../cpp/src/scada_utils.cuh) and
[scada_utils.cu](../cpp/src/scada_utils.cu) provide the typed store wrapper. Its
construction sequence connects to a SCADA endpoint, allocates a slab, creates a
portal, and creates a span over the slab. Scalar storage uses the scalar dtype;
cooperative storage uses aligned fixed-size record types. The wrapper exposes
the span, portal pointer, and slab identifier needed by the kernels.

Endpoint selection uses `gpu_process_id` to select an entry from
`CUDA_VISIBLE_DEVICES`. The socket is named `scadad.swap.gpu<id>.sock` and is
resolved under `SCADA_SOCKET_DIR`, then the system SCADA socket directory if
present, with a current-directory fallback. Without a visible-device list, the
current resolver defaults to GPU 0. The new handle tests construct a list in
their child processes when none was supplied.

**6. Distributed CUDA gather and scatter**

[global_reference.h](../cpp/include/wholememory/global_reference.h) introduces
`wholememory_span_ref_t`, carrying the span, element offset, scalar dtype,
portal pointer, and slab ID. NVMe operations use this SCADA reference rather
than dereferencing NVMe as ordinary CUDA-addressable tensor memory.

The distributed dispatchers in
[gather_op_impl_nccl.cu](../cpp/src/wholememory_ops/gather_op_impl_nccl.cu) and
[scatter_op_impl_nccl.cu](../cpp/src/wholememory_ops/scatter_op_impl_nccl.cu)
detect NVMe and route to SCADA-specific implementations.

Gather, in
[gather_op_impl_nccl_scada.cu](../cpp/src/wholememory_ops/gather_op_impl_nccl_scada.cu),
buckets requested row IDs by owner rank, exchanges IDs, gathers local owner
features through SCADA kernels, exchanges the resulting feature rows through
NCCL, and restores the requesting rank's output order.

Scatter, in
[scatter_op_impl_nccl_scada.cu](../cpp/src/wholememory_ops/scatter_op_impl_nccl_scada.cu),
routes IDs and input rows to owner ranks, then writes the local SCADA storage.
The scalar/cooperative dispatch uses the handle's record-size tag.

[scada_gather_scatter_fun.cuh](../cpp/src/wholememory_ops/functions/scada_gather_scatter_fun.cuh)
contains the CUDA implementations and launch selection. Scalar kernels access
spans; cooperative kernels use portal operations such as `get_group` and
`put_group`, with staged, direct, and asynchronous gather variants. Separate
instantiation files cover scalar dtype/index combinations.

The distributed operation still needs GPU staging and communication buffers.
All ranks must participate consistently in collective tensor operations, even
when a rank supplies no indices during a particular loading step.

**7. File ingestion and bounded feature loading**

The public binary-file loading path in
[wholememory.cpp](../cpp/src/wholememory/wholememory.cpp) selects
`load_file_to_scada_span` for NVMe storage. Its implementation in
[file_io.cu](../cpp/src/wholememory/file_io.cu) populates scalar or cooperative
SCADA storage through the corresponding typed ingestion path.

Direct generic Parquet-to-NVMe loading is explicitly rejected in
[torch/tensor.py](../python/pylibwholegraph/pylibwholegraph/torch/tensor.py).
The generic Parquet loader relies on local tensor views that SCADA storage does
not expose. The RecSys example instead implements a separate staging path in
[feature_loading.py](examples/RecSys/feature_loading.py):

- Read Parquet footers to obtain schemas, dtypes, row counts, and global offsets.
- Assign shards to ranks and decode them into GPU buffers. The pylibcudf path
  can prepare one lookahead shard while the caller scatters the current shard.
- Prepare row-major contiguous values and global row indices.
- Make matching distributed scatter calls across ranks, with empty inputs on
  ranks that have no shard at that step.
- Synchronize before releasing temporary values, then register the populated
  `DistTensor` in the FeatureStore by reference.

Feature staging holds up to two shards per active rank with prefetch enabled.
The serial mode and the cuDF fallback stage one shard. Cooperative-mode
validation checks both dtype and row width before allocation.

**8. Runtime compilation and observability**

`WHOLEGRAPH_SCADA_NVRTC` adds runtime compilation as an alternative to compiling
the SCADA kernel specializations ahead of time. The implementation lives in
[scada_nvrtc.cpp](../cpp/src/scada_nvrtc/scada_nvrtc.cpp) and its companion header.
It uses librtcx, embeds required headers, selects the current GPU architecture,
and compiles specialized CUDA kernels on demand. Kernel cache keys incorporate
source, name expressions, compiler options, NVRTC version, and embedded-header
content. The implementation maintains in-process and disk caches and uses file
locks to coordinate equivalent compilations across processes.

`WHOLEGRAPH_SCADA_NVRTC_CACHE_DIR` controls the cache location. NVRTC-compatible
header guards keep host-only code out of runtime compilation.

`WHOLEGRAPH_ENABLE_SCADA_OBSERVABILITY` enables initialization/ingestion logs and
sampled gather/scatter measurements. Runtime controls include
`WHOLEGRAPH_SCADA_SAMPLE_EVERY`, group tile/block size, group grid mode, and group
gather mode. These controls select or report execution behavior; no throughput
improvement is established by the local checks performed in this session.

**9. Build integration and dependency discovery**

[cpp/CMakeLists.txt](../cpp/CMakeLists.txt) adds SCADA/NVRTC/observability options,
SCADA source selection, the `WITH_SCADA_SUPPORT` definition, and SCADA linking.
It looks for an installed `scada-swap` package and otherwise fetches the public
client at `v0.6.1`. It also prepares an isolated Linux `udmabuf.h` include path
and handles a Conda CCCL include candidate.

The fixes made in this session remove the unconditional
`/usr/lib/libscada-core.a` link and rely on `SCADA::swap` for its dependency
closure. NVRTC header staging now follows the selected target and its linked
dependencies through
[scada_nvrtc_headers.cmake](../cpp/cmake/scada_nvrtc_headers.cmake). It merges the
SCADA/GDAKIS/PSA namespaces, refreshes edited or added headers, and removes stale
staged headers when the selected package changes.

[get_rtcx.cmake](../cpp/cmake/thirdparty/get_rtcx.cmake),
[dependencies.yaml](../dependencies.yaml), and
[python/libwholegraph/CMakeLists.txt](../python/libwholegraph/CMakeLists.txt)
cover runtime compilation dependencies, embedding support, wheel dependency
checks, and runtime search paths. The `scada_nvrtc=true` matrix selector requests
NVRTC/nvJitLink dependencies. `build.sh --enable-scada` currently enables both
SCADA and NVRTC; direct CMake configuration exposes the options separately.

The [ARM64](scripts/run_rapids_ci_arm64.sh) and
[x86](scripts/run_rapids_ci_x86.sh) launchers provide host mounts and build
environments. Session fixes repair dataset arguments, quoted/validated mounts,
image pull control, custom CUDA toolkit selection, and reuse of initialized
environments on restart. Their fixed host SCADA mount prerequisites remain
separate from CMake's package discovery support.

**10. RecSys application changes**

[scada_recsys_fp32.py](examples/RecSys/scada_recsys_fp32.py) exposes NVMe, unified,
and pinned feature-storage choices plus span/group SCADA access. In this example,
`unified` selects WholeMemory CUDA storage with the configured RMM managed-memory
resource; it is not another name for NVMe. Model computation still operates on
gathered GPU tensors.

The example configures CUDA, cuGraph, WholeMemory communicators, and allocation
resources before data loading. It releases loaders, graph/feature stores,
optimizer, and model allocations before finalizing communications.
[performance_timing.py](examples/RecSys/performance_timing.py) separates host wall
timing from CUDA event timing for loading and model stages.

The correctness fixes from this session keep test edges out of the sampling
graph, evaluate explicit held-out pairs, let empty local ranks draw training
seeds from the global training matrix, retain partial batches, and exclude
validation padding from an edge-weighted global mean. The generator refuses
nonempty output directories before any rank writes, preventing mixed datasets
with obsolete shards. These are application correctness changes supporting
meaningful experiments; they are not additional storage primitives.

**11. Tests and verification status**

The new
[wholememory_handle_nvme_tests.cpp](../cpp/tests/wholememory/wholememory_handle_nvme_tests.cpp)
is modeled on the existing handle tests. It contains 22 parameterized cases:

- Twenty create/destroy cases: four scalar dtypes times one span configuration
  and four cooperative record sizes. Each checks default and explicit partitions.
- Two multi-create cases: span and cooperative float32 storage, checking unique
  IDs, reuse of freed IDs, and communicator cleanup of deliberately live handles.

Assertions cover location/type, logical size, granularity, scalar and record
dtypes, non-null SCADA span/portal objects, communicator identity, partition
sizes/offsets, and handle-map bookkeeping. Tests use one process per visible GPU.
They exercise allocation/lifecycle, not gather/scatter payload correctness,
persistence, or performance.

[cpp/tests/CMakeLists.txt](../cpp/tests/CMakeLists.txt) registers
`WHOLEMEMORY_HANDLE_NVME_TEST` only with SCADA enabled and labels it for serial
CTest execution. Formatting and isolated CMake registration checks passed.

Nine CPU RecSys regression checks and six mocked launcher regression tests passed
during this session. Isolated CMake checks also covered selected-dependency
header staging and transitive core-library linking. These checks do not execute
the complete Python/Cython/CUDA/SCADA data path. The local environment lacks the
GPU dependencies and CUDA compiler, and its CMake is 4.2.3 versus the project's
required 4.3; full native compilation and GPU execution were not performed.

**12. Remaining integration gaps and practical limits**

| Area | Evidence in the current checkout | Consequence |
| --- | --- | --- |
| Cache-enabled embedding API | [tensor/utils.py](../python/cugraph-pyg/cugraph_pyg/tensor/utils.py) passes `cooperative` and `gpu_process_id`; [torch/embedding.py](../python/pylibwholegraph/pylibwholegraph/torch/embedding.py) does not accept those keywords | The cache-policy factory branch is not fully wired; the mismatch also exists when default values are forwarded |
| Communicator capability query | [communicator.cpp](../cpp/src/wholememory/communicator.cpp) checks HOST and DEVICE, then returns false | NVMe capability probes report unsupported; the new handle tests deliberately do not gate on this probe |
| Generic Parquet constructor | Direct Parquet/NVMe loading raises `NotImplementedError` | Use the example's staged scatter approach |
| Supported configurations | Native NVMe allocation specializes for four scalar dtypes, distributed storage, and the NCCL operation path | General CPU/CUDA tensor capabilities must not be assumed to apply to NVMe |
| Input split quality | RecSys does not remove overlapping train/test pairs in supplied datasets | Inputs must already have disjoint pairs for genuinely held-out link evaluation |

The next end-to-end validation should close the remaining embedding API gap, then run
the handle executable on a configured SCADA host and add distributed payload
round-trip checks for span and cooperative gather/scatter, including uneven and
empty per-rank index batches. Application runs should then compare feature
values across storage backends before collecting performance results.
