# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest


EXAMPLE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXAMPLE))
try:
    import pyarrow.parquet as pq
    import torch
except ModuleNotFoundError:
    pq = None
else:
    from make_dummy_dataset import ComponentStats, get_worker_tasks, write_feature_shard
finally:
    sys.path.pop(0)


@unittest.skipUnless(pq is not None, "Dataset generation requires PyTorch and PyArrow")
class DatasetGenerationTests(unittest.TestCase):
    def test_each_file_is_assigned_once_with_more_workers_than_shards(self):
        expected = [(component, shard) for component in range(4) for shard in range(3)]
        for workers in (1, 2, 5, 12, 14):
            with self.subTest(workers=workers):
                assigned = [list(get_worker_tasks(3, 4, rank, workers)) for rank in range(workers)]
                self.assertEqual(sorted(task for tasks in assigned for task in tasks), expected)
                self.assertEqual(sum(bool(tasks) for tasks in assigned), min(workers, 12))

    def test_bounded_row_groups_preserve_values_order_and_feature_encoding(self):
        values = torch.arange(513 * 1024, dtype=torch.float32).reshape(513, 1024)
        columns = tuple(f"feature_{i}" for i in range(values.shape[1]))
        args = SimpleNamespace(feature_row_group_mib=1, feature_dictionary=False,
                               feature_compression="snappy")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "features.parquet"
            write_feature_shard(values, path, columns, args, ComponentStats())
            parquet = pq.ParquetFile(path)
            metadata = parquet.metadata
            self.assertEqual(metadata.num_row_groups, 3)
            self.assertEqual([metadata.row_group(i).num_rows for i in range(3)], [256, 256, 1])
            self.assertNotIn("RLE_DICTIONARY", metadata.row_group(0).column(0).encodings)
            self.assertEqual(metadata.row_group(0).column(0).compression, "SNAPPY")
            self.assertEqual(tuple(parquet.schema_arrow.names), columns)
            self.assertEqual(metadata.num_rows, values.shape[0])
            for row_group, expected in zip(parquet.iter_batches(batch_size=256), values.split(256)):
                actual = torch.stack(
                    [torch.tensor(column.to_numpy().copy()) for column in row_group.columns],
                    dim=1,
                )
                torch.testing.assert_close(actual, expected)

    def test_empty_feature_shard_preserves_named_float_columns(self):
        columns = ("feature_0", "feature_1", "feature_2")
        args = SimpleNamespace(feature_row_group_mib=1, feature_dictionary=False,
                               feature_compression="none")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.parquet"
            write_feature_shard(torch.empty(0, 3), path, columns, args, ComponentStats())
            table = pq.read_table(path)
            self.assertEqual(table.num_rows, 0)
            self.assertEqual(tuple(table.column_names), columns)
            self.assertTrue(all(str(field.type) == "float" for field in table.schema))


if __name__ == "__main__":
    unittest.main()
