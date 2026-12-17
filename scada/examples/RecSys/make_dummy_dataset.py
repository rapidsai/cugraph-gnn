"""
Generate a sharded synthetic customer-product dataset.

Layout produced under {dataset}/dataset/:
    train_edges/shard_<fid>.parquet
    test_edges/shard_<fid>.parquet
    customer_features/shard_<fid>.parquet
    product_features/shard_<fid>.parquet
    metadata.json                     # {"num_nodes": {"customer": N_c, "product": N_p}}

Edge endpoints are sampled from [0, num_customers) / [0, num_products) so they
stay in range of the node counts written to metadata.json and the feature
tensors above. scada_recsys_fp32.py uses training edges for message passing
and test edges for held-out link scoring, so edge indices and node counts
must agree exactly.

Usage:
    python make_dummy_dataset.py --dataset /tmp/recsys_dummy
    torchrun --standalone --nproc-per-node=4 make_dummy_dataset.py --dataset /tmp/recsys_dummy
"""
import argparse
import json
import os
import resource
import sys
from collections import defaultdict
from dataclasses import dataclass
from time import perf_counter

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from dataset_utils import prepare_dataset_directory


MIB = 1024 * 1024


@dataclass
class ComponentStats:
    files: int = 0
    rows: int = 0
    bytes_written: int = 0
    generation_seconds: float = 0.0
    conversion_seconds: float = 0.0
    write_seconds: float = 0.0


def make_edges(num_edges, num_customers, num_products, seed):
    g = torch.Generator().manual_seed(seed)
    src = torch.randint(0, num_customers, (num_edges,), generator=g, dtype=torch.int64)
    dst = torch.randint(0, num_products, (num_edges,), generator=g, dtype=torch.int64)
    return torch.stack([src, dst], dim=0)


def feature_row_group_size(tensor, target_bytes):
    row_bytes = tensor.shape[1] * tensor.element_size()
    return max(1, target_bytes // row_bytes)


def to_arrow_table(column_tensor, columns, stats):
    start = perf_counter()
    # Arrow can use contiguous NumPy columns directly. Transpose only the
    # current row group so the column buffer stays bounded for wide features.
    column_values = column_tensor.contiguous().numpy()
    table = pa.Table.from_arrays(
        [pa.array(values) for values in column_values], names=columns
    )
    stats.conversion_seconds += perf_counter() - start
    return table


def write_feature_shard(tensor, path, columns, args, stats):
    rows_per_group = feature_row_group_size(tensor, args.feature_row_group_mib * MIB)
    # An empty tensor still needs a typed Parquet file for this shard ID.
    table = to_arrow_table(tensor[:rows_per_group].T, columns, stats)
    start = perf_counter()
    with pq.ParquetWriter(
        path,
        table.schema,
        use_dictionary=args.feature_dictionary,
        compression=args.feature_compression,
    ) as writer:
        writer.write_table(table)
        stats.write_seconds += perf_counter() - start
        del table
        for offset in range(rows_per_group, tensor.shape[0], rows_per_group):
            table = to_arrow_table(
                tensor[offset : offset + rows_per_group].T, columns, stats
            )
            start = perf_counter()
            writer.write_table(table)
            stats.write_seconds += perf_counter() - start
            del table
        start = perf_counter()
    stats.write_seconds += perf_counter() - start


def generate_component_shard(
    out_dir, component, component_id, count, columns, is_feature, fid, args, stats
):
    """Own one source tensor at a time, releasing it before the next file."""
    size = get_shard_size(count, args.num_shards, fid)
    seed = get_shard_seed(args.seed, component_id, fid, args.num_shards)
    path = os.path.join(out_dir, component, f"shard_{fid:05d}.parquet")
    start = perf_counter()
    if is_feature:
        tensor = make_features(size, len(columns), seed)
    else:
        tensor = make_edges(size, args.num_customers, args.num_products, seed)
    stats.generation_seconds += perf_counter() - start

    if is_feature:
        write_feature_shard(tensor, path, columns, args, stats)
    else:
        table = to_arrow_table(tensor, columns, stats)
        start = perf_counter()
        pq.write_table(table, path)
        stats.write_seconds += perf_counter() - start
    stats.files += 1
    stats.rows += size
    if args.profile:
        stats.bytes_written += os.path.getsize(path)


def get_worker_info():
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size < 1:
        raise ValueError("WORLD_SIZE must be at least 1")
    if rank < 0 or rank >= world_size:
        raise ValueError(f"RANK must be in [0, {world_size}), got {rank}")
    return rank, world_size


def get_worker_tasks(num_shards, num_components, rank, world_size):
    """Assign independent files across workers without changing seeds or row offsets."""
    for task in range(rank, num_shards * num_components, world_size):
        yield divmod(task, num_shards)


def get_shard_size(total_size, num_shards, fid):
    base_size, remainder = divmod(total_size, num_shards)
    return base_size + (fid < remainder)


def get_shard_seed(seed, component, fid, num_shards):
    return seed + component * (num_shards + 1) + fid


def make_features(num_rows, feature_dim, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(num_rows, feature_dim, generator=g)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--dataset", required=True,
        help="Top-level dataset dir (matches --dataset in scada_recsys_fp32.py)",
    )
    p.add_argument("--num-customers", type=int, default=10_000)
    p.add_argument("--num-products", type=int, default=5_000)
    p.add_argument("--num-train-edges", type=int, default=200_000)
    p.add_argument("--num-test-edges", type=int, default=20_000)
    # product_feature_dim must be > 2: HeteroGNN splits the first 2 columns
    # off as categorical features and normalizes the rest separately.
    p.add_argument("--cust-feat-dim", type=int, default=128)
    p.add_argument("--prod-feat-dim", type=int, default=128)
    p.add_argument("--num-shards", type=int, default=4,
                   help="Number of files per dataset component.")
    p.add_argument(
        "--feature-row-group-mib", type=int, default=64,
        help="Target uncompressed MiB per feature row group (default: 64)",
    )
    p.add_argument(
        "--feature-dictionary", action="store_true",
        help="Enable dictionary encoding for random feature columns",
    )
    p.add_argument(
        "--feature-compression", choices=("snappy", "none", "zstd"), default="snappy",
        help="Compression codec for feature files (default: snappy)",
    )
    p.add_argument(
        "--profile", action="store_true",
        help=("Report per-worker generation, Arrow conversion, and Parquet write times, "
              "plus bytes written and peak RSS"),
    )
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if args.num_shards < 1:
        p.error("--num-shards must be at least 1")
    if args.feature_row_group_mib < 1:
        p.error("--feature-row-group-mib must be at least 1")
    if args.cust_feat_dim < 1:
        p.error("--cust-feat-dim must be at least 1")

    if args.prod_feat_dim <= 2:
        raise ValueError("--prod-feat-dim must be > 2 (HeteroGNN reserves the "
                          "first 2 columns for categorical features)")

    rank, world_size = get_worker_info()
    components = (
        ("train_edges", args.num_train_edges, ("src", "dst"), False),
        ("test_edges", args.num_test_edges, ("src", "dst"), False),
        ("customer_features", args.num_customers,
         tuple(f"feature_{i}" for i in range(args.cust_feat_dim)), True),
        ("product_features", args.num_products,
         tuple(f"feature_{i}" for i in range(args.prod_feat_dim)), True),
    )
    num_tasks = len(range(rank, args.num_shards * len(components), world_size))
    print(
        f"Worker {rank}/{world_size} generating {num_tasks} Parquet files",
        flush=True,
    )

    distributed = world_size > 1
    if distributed:
        torch.distributed.init_process_group("gloo")

    out_dir = os.path.join(args.dataset, "dataset")
    try:
        # Rank 0 creates component directories before workers start writing.
        output_error = [None]
        if rank == 0:
            try:
                prepare_dataset_directory(out_dir)
                for component, *_ in components:
                    os.mkdir(os.path.join(out_dir, component))
            except OSError as error:
                output_error[0] = str(error)
        if distributed:
            torch.distributed.broadcast_object_list(output_error, src=0)
        if output_error[0] is not None:
            raise RuntimeError(output_error[0])
        start = perf_counter()
        stats_by_component = defaultdict(ComponentStats)
        tasks = get_worker_tasks(args.num_shards, len(components), rank, world_size)
        for component_id, fid in tasks:
            component, count, columns, is_feature = components[component_id]
            generate_component_shard(
                out_dir, component, component_id, count, columns, is_feature,
                fid, args, stats_by_component[component],
            )

        if args.profile:
            elapsed = perf_counter() - start
            peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            peak_rss_bytes = peak_rss if sys.platform == "darwin" else peak_rss * 1024
            profile = {
                "rank": rank,
                "files": num_tasks,
                "work_seconds": elapsed,
                "peak_rss_bytes": peak_rss_bytes,
                "components": {name: vars(stats) for name, stats in stats_by_component.items()},
            }
            print(f"[generation profile] {json.dumps(profile)}", flush=True)

        # Publish metadata after all workers have closed their Parquet files.
        if distributed:
            torch.distributed.barrier()

        if rank == 0:
            meta = {"num_nodes": {"customer": args.num_customers,
                                  "product": args.num_products}}
            with open(os.path.join(out_dir, "metadata.json"), "w") as f:
                json.dump(meta, f, indent=2)

            print(f"Wrote dummy dataset to {out_dir}")
            print(f"  customers: {args.num_customers}, feat dim: {args.cust_feat_dim}")
            print(f"  products: {args.num_products}, feat dim: {args.prod_feat_dim}")
            print(f"  format: parquet, {args.num_shards} shards per component")
            print(f"  train edges: {args.num_train_edges}")
            print(f"  test  edges: {args.num_test_edges}")
    finally:
        if distributed and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
