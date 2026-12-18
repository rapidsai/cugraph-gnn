# RecSys dataset generation optimization report

The generator keeps one source tensor at a time per worker and converts only
one feature row group at a time to Arrow. Workers own individual output files,
which lets more ranks contribute when there are fewer shard IDs than workers.
The changes preserve the component names, shard filenames, column order, row
counts, and seed used to generate each file. [Generator](make_dummy_dataset.py)

## What changed

| Change | Performance effect and tradeoff |
| --- | --- |
| Generate and write one component in a short-lived function | Completed edge and feature tensors can be released before the next file is generated. Each worker still generates the full tensor for its current shard to preserve the seeded values. |
| Write feature rows in bounded groups | `ParquetWriter` writes consecutive row groups into the same shard file. Each group is transposed into one contiguous buffer so Arrow can use its individual NumPy columns. The default target is 64 MiB of uncompressed rows. The limit covers the converted feature buffer, excluding the full source tensor and writer scratch. A smaller row group reduces conversion memory but increases Parquet metadata and encoding overhead. |
| Disable dictionaries by default for random features | The feature writer defaults to Snappy and skips dictionary building for random floats. `--feature-dictionary` restores dictionary encoding for a comparison run. `--feature-compression` accepts `snappy`, `none`, or `zstd`. Edge files still use the existing PyArrow defaults. |
| Assign `(component, shard ID)` pairs to workers | Every file has one producer. Four shards across eight workers now give each rank two files. The cost of writing each file still depends on its row count and width, so equal file counts can yield unequal work. With four components, a worker count above four times the shard count leaves idle ranks. |
| Publish metadata after all writes finish | Rank 0 creates the component directories before workers write. The final barrier keeps `metadata.json` from appearing while another rank still has open files. |

Feature grouping changes the physical layout inside each Parquet file. The
RecSys loader can still read each file as one logical shard. If the loader's
decoded GPU memory is the limit, choose a smaller shard size at generation
time. `--feature-row-group-mib` controls the generator's Arrow conversion
buffer. [Loader](feature_loading.py)

## Parallel generation and writes

`torchrun --nproc-per-node=N` starts `N` generator processes on one host. They
generate tensors on the CPU and write separate Parquet files concurrently to
the same dataset directory. Each worker generates and closes one file at a
time. Within a feature file, its `ParquetWriter` writes row groups sequentially.
[Generator](make_dummy_dataset.py#L67)

The unit of work is one `(component, shard ID)` pair. The generator numbers
the files by component in the order `train_edges`, `test_edges`,
`customer_features`, and `product_features`. Rank `r` takes task IDs `r`,
`r + WORLD_SIZE`, and so on. Dividing each task ID by `--num-shards` gives the
component index as the quotient and the shard ID as the remainder. The seed
and row count for a file depend on its component and shard ID, so changing the
worker count preserves the values generated for a fixed shard count and seed.
[Task assignment and seed calculation](make_dummy_dataset.py#L137)

With four shard IDs and eight workers, all 16 files receive exactly one writer.

| Ranks | Shard ID on each rank | Files written by each rank |
| --- | --- | --- |
| 0–3 | `rank` | Train edges and customer features |
| 4–7 | `rank - 4` | Test edges and product features |

Rank 0 prepares the output directory and broadcasts the result through Gloo
before any worker starts. Workers then write their assigned files independently.
Ranks with zero files still join the final barrier, and rank 0 publishes
`metadata.json` after every worker has closed its files. All workers need access
to the same output directory. [Distributed setup and completion](make_dummy_dataset.py#L219)

Two files can take very different amounts of time to generate and encode.
When comparing worker counts, use the per-rank component timings to see whether
the slowest rank owns the widest feature shards or whether more writers are
competing for the same disk bandwidth. Budget host memory for the active
workers together, since each worker can hold its own source tensor and Arrow
conversion buffer. Assignment tests passed locally. The live multi-rank run
timed out during rendezvous, so parallel write throughput remains unmeasured.
[Worker assignment test](tests/test_dataset_generation.py)

## Profiling a target workload

Add `--profile` to the generator command to get one JSON record per worker.
Each record has the worker's total file processing time and peak process RSS,
plus per-component file counts, rows, bytes written, tensor generation time,
Arrow conversion time, and Parquet writing time. The file processing timer
starts after directory preparation and excludes the final distributed barrier.
Peak RSS is the high-water mark for the whole worker process, including imports.
The slowest rank's file processing time is useful alongside full launch time,
which includes process startup and synchronization.

To isolate worker scaling, keep the seed, shard count, and writer flags fixed
and vary `torchrun --nproc-per-node` across one, two, and four workers. Use a
fresh output path for each run. Then compare feature dictionary and compression
settings at a fixed worker count. Record both generation and RecSys loading
time if the dataset will be regenerated frequently. [Run instructions](README.md)

## Local CPU results

The benchmark used an ARM64 Mac, PyTorch 2.11.0, PyArrow 23.0.1, one worker,
and one OpenMP thread. Each run generated 24,000 customers, 12,000 products,
1,024 float32 features per node, 200,000 training edges, and 20,000 test edges
with seed 17 and four shards per component. The table shows the median of three
runs per configuration, each writing to a fresh directory. Process wall time
includes startup, and Parquet size excludes the small JSON metadata file.

| Configuration | Process wall time | Peak process RSS | Parquet size |
| --- | ---: | ---: | ---: |
| Previous generator | 2.485 s | 367.92 MiB | 199.95 MiB |
| Updated defaults | 1.654 s | 346.92 MiB | 143.94 MiB |
| Updated with `--feature-dictionary` | 2.406 s | 351.62 MiB | 199.95 MiB |

The updated defaults reduced median wall time by about 33% and output size by
about 28% for this workload. Reenabling feature dictionaries brought file size
back to the previous size and raised median feature write time from 0.228 s to
0.990 s. This benchmark had one feature row group per shard at the 64 MiB
default, so it does not measure the cost of splitting larger shards into
multiple row groups. RecSys GPU loader throughput still needs a target-host
measurement.

## Verification

The integration tests cover bounded row groups, column order and values,
typed empty shards, feature encoding, and complete file assignment with more
workers than shard IDs. [Generator tests](tests/test_dataset_generation.py)

All 14 local RecSys tests passed. A file-by-file comparison against the
previous generator found identical schemas and decoded values in all 16
Parquet files and identical `metadata.json` contents.

The live local `torchrun` sweep timed out during rendezvous. Worker assignment
was verified in tests. End-to-end distributed scaling and synchronization
still need a run on the target host.
