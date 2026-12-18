# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Bounded-memory loading of sharded feature tensors into WholeMemory."""

import gc
import glob
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from typing import NamedTuple, Tuple

import cudf
import pyarrow as pa
import pyarrow.parquet as pq
import pylibcudf as plc
import rmm
import torch

from cugraph_pyg.tensor import DistTensor
from performance_timing import TimingAccumulator


FEATURE_STORAGE_LOCATIONS = {
    "nvme": "nvme",
    "unified": "cuda",
    "pinned": "cpu",
}
SCADA_ACCESS_MODES = ("span", "group")
SCADA_COOPERATIVE_ROW_BYTES = frozenset((512, 1024, 2048, 4096))
SCADA_COOPERATIVE_DTYPES = frozenset(
    (torch.int32, torch.int64, torch.float32, torch.float64)
)
_PARQUET_COLUMN_TYPES = {
    torch.int8: plc.TypeId.INT8,
    torch.int16: plc.TypeId.INT16,
    torch.int32: plc.TypeId.INT32,
    torch.int64: plc.TypeId.INT64,
    torch.float32: plc.TypeId.FLOAT32,
    torch.float64: plc.TypeId.FLOAT64,
}


def get_wholememory_location(feature_storage_location):
    try:
        return FEATURE_STORAGE_LOCATIONS[feature_storage_location]
    except KeyError as error:
        choices = ", ".join(FEATURE_STORAGE_LOCATIONS)
        raise ValueError(
            f"feature storage location must be one of: {choices}"
        ) from error


class FeatureTensorMetadata(NamedTuple):
    shape: Tuple[int, int]
    dtype: torch.dtype
    shards: Tuple[Tuple[str, int, int], ...]


def _get_parquet_files(directory):
    files = sorted(glob.glob(os.path.join(directory, "*.parquet")))
    if not files:
        raise FileNotFoundError(f"No Parquet feature shards in {directory}")
    return files


def _arrow_type_to_torch_dtype(arrow_type):
    type_map = (
        (pa.int8(), torch.int8),
        (pa.int16(), torch.int16),
        (pa.int32(), torch.int32),
        (pa.int64(), torch.int64),
        (pa.float16(), torch.float16),
        (pa.float32(), torch.float32),
        (pa.float64(), torch.float64),
    )
    for expected_type, torch_dtype in type_map:
        if arrow_type == expected_type:
            return torch_dtype
    raise ValueError(f"Unsupported Parquet feature dtype {arrow_type}")


def _get_parquet_metadata(files):
    """Read schemas and row counts from Parquet footers only."""
    reference_schema = None
    shards = []
    row_offset = 0

    for filename in files:
        parquet_file = pq.ParquetFile(filename)
        schema = parquet_file.schema_arrow
        if len(schema) == 0:
            raise ValueError(f"Parquet feature shard {filename} has no columns")
        if reference_schema is None:
            reference_schema = schema
        elif not schema.equals(reference_schema):
            raise ValueError(
                f"Parquet feature shard {filename} has a different schema"
            )

        row_count = parquet_file.metadata.num_rows
        shards.append((filename, row_offset, row_count))
        row_offset += row_count

    column_type = reference_schema.field(0).type
    if any(field.type != column_type for field in reference_schema):
        raise ValueError("Parquet feature columns must have one common dtype")

    return FeatureTensorMetadata(
        (row_offset, len(reference_schema)),
        _arrow_type_to_torch_dtype(column_type),
        tuple(shards),
    )


def get_feature_tensor_metadata(directory):
    """Read Parquet footers to get shape and offsets without loading values."""
    return _get_parquet_metadata(_get_parquet_files(directory))


def _rank_shard_slice(item_count, rank, world_size):
    items_per_rank, remainder = divmod(item_count, world_size)
    start = rank * items_per_rank + min(rank, remainder)
    stop = start + items_per_rank + (rank < remainder)
    return start, stop


def _read_feature_shard_with_cudf(filename):
    # cuDF and DLPack keep the decoded shard in the configured RMM resource.
    frame = cudf.read_parquet(filename)
    values = torch.utils.dlpack.from_dlpack(frame.to_dlpack())

    if not isinstance(values, torch.Tensor) or values.ndim != 2:
        raise ValueError(f"Expected a 2D feature tensor in {filename}")
    # cuDF exports multi-column frames in column-major order, while
    # WholeMemory requires the innermost tensor stride to be one.
    return values.contiguous()


def _read_feature_shard(filename, dtype, memory_resource):
    """Decode one shard and copy its columns directly into row-major order."""
    if memory_resource is None:
        return _read_feature_shard_with_cudf(filename)

    stream = torch.cuda.current_stream()
    options = plc.io.parquet.ParquetReaderOptions.builder(
        plc.io.SourceInfo([filename])
    ).build()
    table = plc.io.parquet.read_parquet(
        options, stream=rmm.pylibrmm.stream.Stream(stream), mr=memory_resource
    ).tbl
    columns = table.columns()
    num_rows = table.num_rows()
    if not columns:
        raise ValueError(f"Parquet feature shard {filename} has no columns")

    views = []
    for column in columns:
        if column.type().id() != _PARQUET_COLUMN_TYPES[dtype]:
            raise ValueError(f"Unexpected feature column dtype in {filename}")
        if column.null_count() != 0:
            raise ValueError(f"Null feature values in {filename}")
        raw = torch.as_tensor(column.data(), device=stream.device)
        offset = column.offset()
        views.append(raw.view(dtype)[offset : offset + num_rows])

    values = torch.empty((num_rows, len(columns)), dtype=dtype, device=stream.device)
    torch.stack(views, dim=1, out=values)
    # The column views borrow device buffers from the decoded table.
    stream.synchronize()
    return values


def load_feature_tensor(
    feature_store,
    group_name,
    metadata,
    rank,
    world_size,
    feature_storage_location,
    scada_access_mode="span",
    nvtx_range_factory=None,
    *,
    prefetch=True,
):
    """Scatter feature shards with at most one lookahead shard per rank."""
    timing = TimingAccumulator()
    loaded_shards = 0
    loaded_bytes = 0
    component_range = (
        nvtx_range_factory
        if nvtx_range_factory is not None
        else lambda _name: nullcontext()
    )
    if scada_access_mode not in SCADA_ACCESS_MODES:
        choices = ", ".join(SCADA_ACCESS_MODES)
        raise ValueError(f"SCADA access mode must be one of: {choices}")
    if scada_access_mode == "group":
        if feature_storage_location != "nvme":
            raise ValueError("SCADA group access requires NVMe feature storage")
        if metadata.dtype not in SCADA_COOPERATIVE_DTYPES:
            supported = ", ".join(
                str(dtype).removeprefix("torch.")
                for dtype in sorted(
                    SCADA_COOPERATIVE_DTYPES, key=lambda dtype: str(dtype)
                )
            )
            raise ValueError(
                f"SCADA group access does not support {metadata.dtype}; "
                f"supported dtypes are {supported}"
            )
        row_bytes = metadata.shape[1] * torch.empty(
            (), dtype=metadata.dtype
        ).element_size()
        if row_bytes not in SCADA_COOPERATIVE_ROW_BYTES:
            supported = ", ".join(
                str(size) for size in sorted(SCADA_COOPERATIVE_ROW_BYTES)
            )
            raise ValueError(
                f"SCADA group access requires each feature row to occupy one "
                f"supported page ({supported} bytes), but {group_name} rows "
                f"occupy {row_bytes} bytes"
            )
        dtype_name = str(metadata.dtype).removeprefix("torch.")
        print(
            f"[SCADA config][rank={rank}][tensor={group_name}] "
            f"access_mode=group cooperative=true dtype={dtype_name} "
            f"rows={metadata.shape[0]} width={metadata.shape[1]} "
            f"row_bytes={row_bytes}"
        )

    wholememory_location = get_wholememory_location(feature_storage_location)
    tensor_kwargs = dict(
        shape=metadata.shape,
        dtype=metadata.dtype,
        device=wholememory_location,
        backend="nccl",
        cooperative=scada_access_mode == "group",
    )
    if feature_storage_location == "nvme":
        tensor_kwargs["gpu_process_id"] = torch.cuda.current_device()
    with component_range("PY_feature_population_dist_tensor_create"):
        with timing.measure_wall("dist_tensor_create"):
            tensor = DistTensor(**tensor_kwargs)

    feature_dim = metadata.shape[1]
    empty_values = torch.empty(
        (0, feature_dim), dtype=metadata.dtype, device="cuda"
    )
    empty_indices = torch.empty(0, dtype=torch.int64, device="cuda")
    # Keep Parquet scratch allocations in device memory and release the
    # decoder's pool when this feature component has been loaded.
    decode_memory = (
        rmm.mr.CudaAsyncMemoryResource()
        if metadata.dtype in _PARQUET_COLUMN_TYPES
        else None
    )

    # Every rank computes the same scatter count from the shared shard metadata.
    shards_by_rank = []
    for owner_rank in range(world_size):
        start, stop = _rank_shard_slice(len(metadata.shards), owner_rank, world_size)
        shards_by_rank.append(
            [shard for shard in metadata.shards[start:stop] if shard[2] > 0]
        )
    own_shards = shards_by_rank[rank]
    scatter_stream = torch.cuda.current_stream()
    # The pylibcudf decoder accepts a CUDA stream explicitly. The cuDF fallback
    # uses its own stream conventions and stays on the serial path.
    pipeline = prefetch and decode_memory is not None and len(own_shards) > 1
    decode_stream = torch.cuda.Stream(device=scatter_stream.device) if pipeline else scatter_stream

    def prepare_shard(shard):
        filename, row_offset, row_count = shard
        with torch.cuda.device(decode_stream.device), torch.cuda.stream(decode_stream):
            with component_range("PY_feature_population_parquet_read_prepare"):
                with timing.measure_wall("owner_parquet_read_prepare"):
                    values = _read_feature_shard(filename, metadata.dtype, decode_memory)
            expected_shape = (row_count, feature_dim)
            if values.shape != expected_shape:
                raise ValueError(
                    f"Feature shard {filename} has shape {values.shape}, "
                    f"expected {expected_shape}"
                )
            if values.dtype != metadata.dtype:
                raise ValueError(
                    f"Feature shard {filename} has dtype {values.dtype}, "
                    f"expected {metadata.dtype}"
                )
            with component_range("PY_feature_population_index_create"):
                with timing.measure_wall("owner_index_create"):
                    indices = torch.arange(
                        row_offset, row_offset + row_count, dtype=torch.int64,
                        device=decode_stream.device,
                    )
            ready = decode_stream.record_event() if pipeline else None
        return indices, values, ready

    # The worker only decodes and prepares local shards. Collective scatters
    # stay on the caller's thread and follow the same sequence on every rank.
    executor_context = ThreadPoolExecutor(max_workers=1) if pipeline else nullcontext()
    try:
        with executor_context as executor:
            pending = executor.submit(prepare_shard, own_shards[0]) if pipeline else None
            for step in range(max(map(len, shards_by_rank))):
                owns_shard = step < len(own_shards)
                if owns_shard:
                    if executor is None:
                        indices, values, ready = prepare_shard(own_shards[step])
                    else:
                        with timing.measure_wall("owner_prefetch_wait"):
                            indices, values, ready = pending.result()
                        scatter_stream.wait_event(ready)
                        pending = (
                            executor.submit(prepare_shard, own_shards[step + 1])
                            if step + 1 < len(own_shards) else None
                        )
                    loaded_shards += 1
                    loaded_bytes += values.numel() * values.element_size()
                else:
                    indices, values = empty_indices, empty_values

                try:
                    with component_range("PY_feature_population_scatter_submit"):
                        with timing.measure_wall("distributed_scatter_submit"):
                            tensor[indices] = values
                finally:
                    # Hold both Python references until the consumer stream
                    # has finished using them, including on error.
                    with component_range("PY_feature_population_scatter_wait"):
                        with timing.measure_wall("distributed_scatter_wait"):
                            scatter_stream.record_event().synchronize()
                    del indices, values
    finally:
        if pipeline:
            # The executor has joined. Finish any outstanding producer work
            # before its RMM resource is released, including on error.
            decode_stream.synchronize()

    # FeatureStore recognizes DistTensor and retains this object by reference.
    with component_range("PY_feature_population_store_register"):
        with timing.measure_wall("feature_store_register"):
            feature_store[group_name, "x", None] = tensor
    timing.emit(
        rank=rank,
        scope=f"feature_population_{group_name}",
        backend=feature_storage_location,
        metric="host_wall",
    )

    if feature_storage_location == "nvme":
        print(
         f"[APP perf][rank={rank}][scope=feature_population_{group_name}] "
         f"backend={feature_storage_location} metric=payload "
         f"owner_shards={loaded_shards} owner_bytes={loaded_bytes}"
        )
