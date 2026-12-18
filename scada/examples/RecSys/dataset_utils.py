# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Dataset checks and equal-length evaluation partitions."""

from pathlib import Path


def prepare_dataset_directory(directory):
    """Create an empty output directory, refusing to mix old and new datasets."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError(
            f"Dataset output directory {directory} is not empty. "
            "Choose a new --dataset path or move the existing dataset first."
        )


def validation_partition(num_edges, rank, world_size, max_edges_per_rank=None):
    """Return (start, padded_count, evaluated_count) for held-out edge indices.

    All workers receive the same padded_count, including when there are fewer
    edges than workers. Indices at or above evaluated_count are padding and must
    have zero metric weight; gather them using a valid placeholder edge.
    """
    if num_edges <= 0:
        raise ValueError("The test split must contain at least one edge")
    if world_size < 1 or not 0 <= rank < world_size:
        raise ValueError("Invalid distributed rank or world size")
    if max_edges_per_rank is not None:
        if max_edges_per_rank <= 0:
            raise ValueError("The validation edge limit must be positive")
        num_edges = min(num_edges, max_edges_per_rank * world_size)
    count = (num_edges + world_size - 1) // world_size
    return rank * count, count, num_edges
