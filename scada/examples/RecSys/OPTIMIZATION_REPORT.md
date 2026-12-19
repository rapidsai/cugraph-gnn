# RecSys performance optimization report

The RecSys application now defers training metrics to the end of each epoch,
shares feature reads between independently sampled training views, skips the
contrastive projection during held-out link validation, and overlaps Parquet
prefetch with distributed feature scatter. A separate encoder change makes
final-layer embeddings the default. These changes target training throughput,
validation cost, and dataset startup time. Local checks covered Python control
flow with mocked GPU operations. Throughput, GPU memory use, and model quality
still need measurement on a SCADA host.

## Training timing and loss reporting

The previous training loop synchronized the CUDA device after each of four
training stages and read three scalar losses on every step. The updated loop
queues forward, loss, backward, and optimizer work without those timing waits.
It accumulates detached loss totals on the GPU and transfers the epoch averages
and completed 100-step windows together. Detaching the losses prevents metric
accumulation from retaining their autograd graphs.

Use `--cuda-timing` for a diagnostic run. It records a distinct event pair for
each measured interval, then reads durations at the epoch boundary after the
metric transfer has completed on the training stream. Validation uses the
same approach after transferring its reduced loss and edge count. The default
run skips detailed event recording and prints `Training steps/s` on rank 0.
That number covers the entire local training epoch, including loader setup and
metric reduction to host values, so the first epoch can include NVRTC startup
and other warm-up costs. Some sampler and collective operations still have
their own synchronization requirements. [Training loop](scada_recsys_fp32.py)
and [timing helpers](performance_timing.py).

## Shared feature gathers for two training views

Training still samples two separate neighborhoods around the same seed products.
The topology-only loader returns each view's node IDs, local edge indices,
and sampler metadata before feature lookup. For each node type, the training
loop concatenates the two ID lists, computes their unique IDs and inverse
indices, then performs one distributed feature gather. It uses the inverse
indices to restore each view's original feature row order. The local edge
indices and the positions of the seed nodes therefore continue to refer to the
correct rows. Every rank calls the customer and product gathers in that order,
including when its local request for a node type is empty.

If two views contain \(A\) and \(B\) sampled rows of a type and their combined
list contains \(U\) unique IDs, the shared gather requests \(U\) rows instead of
\(A+B\) across the two separate feature lookups. The counts describe logical
row requests. Physical NVMe reads and network traffic depend on rank ownership,
SCADA caching, and the selected access mode. The union and remapping add GPU
work, and the gathered union can briefly coexist with the two remapped feature
tensors. The net benefit depends on how much the views overlap and on which
part of the pipeline is slow. Use `--separate-view-features` to compare both
paths on the same build. [Paired gather and training](scada_recsys_fp32.py),
[node loader](../../../python/cugraph-pyg/cugraph_pyg/loader/node_loader.py), and
[sample iterator](../../../python/cugraph-pyg/cugraph_pyg/sampler/sampler.py).

## Encoder work during held-out link validation

Validation now calls the GNN encoder directly. Previously it also computed and
normalized the contrastive product projection, then discarded it. The held-out
link scorer uses encoder outputs for both customers and products. It continues
to normalize those embeddings, score the explicit test edges, and average BCE
over real edges across ranks. Padding still carries zero weight. The saving is
limited to projection work over sampled products in the validation phase.
[Validation](scada_recsys_fp32.py).

The encoder aggregation is another variable to control during comparisons.
The default `--layer-aggregation last` uses the last normalized representation
with the existing residual connections. With two layers it produces vectors
of width `hidden_channels`, compared with twice that width under
`--layer-aggregation jk-concat`. Both convolutions still run. Use `jk-concat`
when comparing against a checkpoint trained with the concatenated projection.
Compare encoder modes in a separate experiment to isolate both quality and
performance effects. [Encoder and CLI](scada_recsys_fp32.py).

## Parquet prefetch and distributed scatter

For supported dtypes, the pylibcudf path can stage one lookahead shard per rank
on a dedicated CUDA stream while the caller scatters the current shard. The
worker decodes columns, prepares contiguous values and global row indices,
then records a readiness event. The scatter stream waits for that event before
using the shard. The caller keeps values and indices alive until scatter
completes. The worker only prepares local inputs. The caller still issues one
collective per step in the same order on every rank, supplying empty inputs
when the rank has no shard assigned to that step.

The WholeMemory Cython scatter binding releases the Python GIL while native
scatter runs so the producer thread can prepare the next shard during that
call. The extension must be rebuilt for this change to take effect. Prefetch
requires the stream-aware pylibcudf decoder and at least two nonempty local
shards. The cuDF fallback stays serial. Use `--serial-feature-loading` for a
control run or when memory headroom is limited. The pipeline can hold two
staged shards per rank, plus decoder scratch and communication buffers. The
potential gain comes from overlapping decode and scatter. If one dominates,
or both compete for the same GPU resources, the wall-time improvement may be
small. [Feature loading](feature_loading.py) and
[native scatter binding](../../../python/pylibwholegraph/pylibwholegraph/binding/wholememory_binding.pyx).

### WholeMemory scatter implementation

Scatter writes each input feature row to the destination row given by its
global index. The rank that decodes a Parquet shard can hold rows owned by
several ranks, so WholeMemory uses the tensor partition to decide where each
row goes. In RecSys the call starts at `tensor[indices] = values`.
[Feature population](feature_loading.py#L305).

1. **Prepare the call.** `DistTensor.__setitem__()` moves indices to CUDA and
   converts values to the destination dtype if needed. `WholeMemoryTensor.scatter()`
   checks that the index count matches the number of input rows and that the
   feature widths agree. It passes the wrapped tensors and the current PyTorch
   CUDA stream to the Cython binding, which calls `wholememory_scatter()`.
   [DistTensor](../../../python/cugraph-pyg/cugraph_pyg/tensor/dist_tensor.py#L314),
   [PyTorch tensor wrapper](../../../python/pylibwholegraph/pylibwholegraph/torch/tensor.py#L430),
   [native entry point](../../../cpp/src/wholememory_ops/scatter_op.cpp).
2. **Route rows to their owners.** The distributed NVMe path requires NCCL.
   It converts rank partition offsets from bytes to rows, groups global row
   IDs by destination rank, and exchanges the IDs. It reorders the input
   values to match those groups and exchanges the corresponding payloads with
   a variable-size all-to-all. A rank with no local input can still receive
   rows that it owns. [Backend dispatch](../../../cpp/src/wholememory_ops/scatter_op_impl_nccl.cu#L173),
   [SCADA scatter](../../../cpp/src/wholememory_ops/scatter_op_impl_nccl_scada.cu#L72).
3. **Write to the local store.** On the receiving rank, the CUDA kernel uses
   the local partition offset to address the SCADA storage. Span mode writes
   scalar elements through the span. Cooperative mode uses a CUDA thread tile
   and the local portal's `put_group` operation to write fixed-size records to
   the slab. [Local dispatch](../../../cpp/src/wholememory_ops/scatter_op_impl_nccl_scada.cu#L143),
   [SCADA kernels](../../../cpp/src/wholememory_ops/functions/scada_gather_scatter_fun.cuh#L1980).

The native SCADA scatter synchronizes the supplied stream before returning.
Releasing the GIL lets the producer prepare the next shard during that wait.
The application also waits on a scatter-stream completion event before dropping
its references to the staged values and indices. When reading the performance
logs, `distributed_scatter_submit` includes time waiting inside native scatter.
`distributed_scatter_wait` measures the subsequent application-side wait and
does not represent the full time spent scattering. [Native synchronization](../../../cpp/src/wholememory_ops/scatter_op_impl_nccl_scada.cu#L195),
[prefetch and scatter timing](feature_loading.py#L310).

## Benchmark plan

Start from the existing `torchrun` command on a configured CUDA and SCADA host.
Rebuild the WholeMemory Python extension first. Choose a dataset with enough
nonempty shards per rank for prefetch to run, and use disjoint train and test
edge pairs. Keep dataset, visible GPUs, seed, fanout, batch size, model width,
encoder aggregation, access mode, and iteration limits fixed. Record the exact
revisions and flags with each run. [RecSys setup and launch instructions](README.md).

| Comparison | Control | Changed run | Primary measurements |
| --- | --- | --- | --- |
| Training timing | Previous revision with its original per-stage timing | Current revision without `--cuda-timing`, with separate feature gathers and serial loading | Steps per second and training wall time. Use the previous encoder aggregation on both revisions if it differs from the current default. |
| Feature sharing | `--separate-view-features --serial-feature-loading` | `--serial-feature-loading` | Steps per second, combined loader and feature-gather time, and peak GPU memory |
| Validation projection | Previous validation path or a focused comparison that runs the projection in addition to the encoder | Encoder-only validation | Validation wall time and held-out BCE from the same sampled batches and negative draws |
| Parquet prefetch | `--serial-feature-loading` | Prefetch enabled by default | Feature population and Phase 1 wall time, prefetch wait, and peak GPU memory |
| Encoder aggregation | `--layer-aggregation jk-concat` | `--layer-aggregation last` | Forward and training time, peak GPU memory, and held-out BCE after training |

Use repeated runs and report median elapsed time. Report first-run startup
separately from warm steady-state training, especially with NVRTC. Use the
slowest rank's elapsed time for distributed throughput when per-rank timing
is available. Treat rank 0's printed steps per second as a quick indicator.
Compare `PY_train_step_loader_next` together with `paired_feature_gather`
because shared feature retrieval has moved out of loader iteration. For
prefetch, use end-to-end population wall time to measure improvement. Decode
and scatter durations can overlap, so adding those components can overstate
elapsed time. Use a separate profiled run to collect detailed CUDA event timing.

## Verification and open measurements

Eleven CPU regression tests passed. The checks exercised per-view row ordering,
overlapping and empty ID requests, overlap between mocked decode and scatter,
empty-rank collective participation, and validation loss aggregation. A focused
mocked sampler check also verified that topology-only batches carry node IDs,
edge indices, and input metadata without fetching features. Python syntax and
whitespace checks passed. [Regression tests](tests/test_dataset_regressions.py).

The native extension build and live CUDA/SCADA runs remain unverified locally.
On the target host, compare feature values from the serial and prefetched
loaders and from separate and shared gathers before comparing throughput.
Include an uneven shard assignment and a rank with an empty request in the
multi-GPU checks. Record any change in startup time, steady-state training rate,
validation time, peak GPU memory, and held-out link BCE alongside the run
configuration.
