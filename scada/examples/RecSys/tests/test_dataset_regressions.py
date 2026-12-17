# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only regressions; the application entrypoint otherwise imports GPU libraries."""

import ast
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import importlib.util
from pathlib import Path
import tempfile
from threading import Event
from types import SimpleNamespace
import unittest


EXAMPLE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("dataset_utils", EXAMPLE / "dataset_utils.py")
dataset_utils = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dataset_utils)


def application_function(name, source="scada_recsys_fp32.py", **globals_):
    # Compile the real function without importing CUDA/cuDF/cuGraph. Collaborators
    # are replaced by small protocol doubles so orchestration runs on CPU-only CI.
    tree = ast.parse((EXAMPLE / source).read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                    and node.name == name)
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(EXAMPLE), "exec"), globals_)
    return globals_[name]


class DatasetTests(unittest.TestCase):
    def test_existing_dataset_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            shard = Path(directory) / "train_edges/shard_00003.parquet"
            shard.parent.mkdir()
            shard.write_bytes(b"old dataset")
            with self.assertRaisesRegex(FileExistsError, "not empty"):
                dataset_utils.prepare_dataset_directory(directory)
            self.assertEqual(shard.read_bytes(), b"old dataset")

    def test_empty_and_new_destinations_are_allowed(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "new/dataset"
            dataset_utils.prepare_dataset_directory(output)
            dataset_utils.prepare_dataset_directory(output)
            self.assertEqual(list(output.iterdir()), [])

    def test_validation_covers_edges_once_and_keeps_rank_lengths_equal(self):
        for size, workers, limit in [(1, 4, None), (7, 3, None), (100, 4, 6), (5, 1, 10)]:
            with self.subTest(size=size, workers=workers, limit=limit):
                partitions = [dataset_utils.validation_partition(size, rank, workers, limit)
                              for rank in range(workers)]
                self.assertEqual(len({count for _, count, _ in partitions}), 1)
                real_indices = [index for start, count, total in partitions
                                for index in range(start, start + count) if index < total]
                self.assertEqual(real_indices, list(range(min(size, (limit or size) * workers))))

    def test_empty_validation_and_invalid_limits_are_rejected(self):
        for arguments in [(0, 0, 2), (1, 2, 2), (1, 0, 0), (3, 0, 1, 0)]:
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                dataset_utils.validation_partition(*arguments)


class LoaderTests(unittest.TestCase):
    def test_paired_gather_restores_view_order_and_calls_empty_node_type(self):
        class Rows(list):
            def numel(self):
                return len(self)

            def index_select(self, dim, indices):
                return [self[i] for i in indices]

        def unique(ids, return_inverse):
            ordered = sorted(set(ids))
            return Rows(ordered), [ordered.index(i) for i in ids]

        calls = []

        class Store:
            def __getitem__(self, key):
                node_type, name, ids = key
                calls.append((node_type, name, list(ids)))
                return Rows(f"{node_type}:{i}" for i in ids)

        gather = application_function(
            "gather_paired_features",
            torch=SimpleNamespace(cat=lambda pair: pair[0] + pair[1], unique=unique),
        )
        a = {"customer": SimpleNamespace(n_id=Rows([5, 2, 5])),
             "product": SimpleNamespace(n_id=Rows())}
        b = {"customer": SimpleNamespace(n_id=Rows([8, 5, 2])),
             "product": SimpleNamespace(n_id=Rows())}
        gather(Store(), a, b)
        self.assertEqual(calls, [("customer", "x", [2, 5, 8]), ("product", "x", [])])
        self.assertEqual(a["customer"].x, ["customer:5", "customer:2", "customer:5"])
        self.assertEqual(b["customer"].x, ["customer:8", "customer:5", "customer:2"])

    def test_empty_rank_still_builds_its_part_of_the_global_graph(self):
        class Sizes:
            values = [3, 0]

            def sum(self):
                return sum(self.values)

            def __getitem__(self, index):
                result = Sizes()
                result.values = self.values[index]
                return result

        assignments = []

        class Matrix:
            def __init__(self, **kwargs):
                self.shape = kwargs["shape"]

            def __setitem__(self, indices, values):
                assignments.append((list(indices), values))

            def transpose(self, view):
                return self

        torch = SimpleNamespace(
            int64="int64", tensor=lambda value, **kwargs: value,
            empty=lambda *args, **kwargs: Sizes(),
            arange=lambda start, stop, **kwargs: range(start, stop),
            distributed=SimpleNamespace(
                get_rank=lambda: 1, get_world_size=lambda: 2,
                all_gather_into_tensor=lambda *args: None))
        build = application_function("_make_cpu_dist_edge_indices", torch=torch, DistMatrix=Matrix)
        local = SimpleNamespace(shape=(2, 0), dtype="int64", device="cuda")
        graph, _ = build(local, "training")
        self.assertEqual(graph.shape, (3, 3))
        self.assertEqual(assignments, [([], local)])
        Sizes.values = [0, 0]
        with self.assertRaisesRegex(ValueError, "training split"):
            build(local, "training")

    def test_validation_uses_explicit_links_and_keeps_partial_batches(self):
        train_edges = SimpleNamespace(shape=(2, 1))
        test_edges = SimpleNamespace(shape=(2, 1))
        weights = object()
        create = application_function(
            "create_graph_loaders", global_rank=1, batch_size=1024,
            get_node_list=lambda *args, **kwargs: [1],
            NeighborLoader=lambda **kwargs: kwargs,
            LinkNeighborLoader=lambda **kwargs: kwargs,
        )
        train, validation = create(train_edges, (test_edges, weights), object(), object(), [16, 16], .4)
        self.assertFalse(train["drop_last"])
        self.assertFalse(validation["drop_last"])
        self.assertIs(validation["edge_label_index"][1], test_edges)
        self.assertIs(validation["edge_label"], weights)
        self.assertNotIn("input_nodes", validation)

    def test_training_draws_from_global_matrix_even_on_empty_input_ranks(self):
        class Matrix:
            shape = (3, 3)

            def __getitem__(self, indices):
                return [(10 + index, 20 + index) for index in indices]

        def randint(high, shape, device):
            self.assertEqual(high, 3)
            return [index % high for index in range(shape[0])]

        subset = application_function("_random_edge_subset", torch=SimpleNamespace(randint=randint))
        self.assertEqual(subset(Matrix(), 5), [(10, 20), (11, 21), (12, 22), (10, 20), (11, 21)])
        with self.assertRaisesRegex(ValueError, "training split"):
            subset(SimpleNamespace(shape=(0, 0)), 5)


class Vector:
    """Only the tensor operations used to accumulate validation metrics."""

    def __init__(self, values):
        self.values = list(values)

    def __getitem__(self, index):
        return self.values[index]

    def __setitem__(self, index, value):
        self.values[index] = value

    def __mul__(self, other):
        return Vector(a * b for a, b in zip(self.values, other.values))

    def to(self, dtype):
        return self

    def sum(self):
        return sum(self.values)

    def tolist(self):
        return self.values[:]


class FeaturePrefetchTests(unittest.TestCase):
    def test_prefetch_overlaps_scatter_and_keeps_empty_collective_step(self):
        second_started = Event()
        first_scatter = Event()
        calls = []
        waits = []
        registered = {}

        class Stream:
            device = "cuda:0"

            def record_event(self):
                return SimpleNamespace(synchronize=lambda: None)

            def wait_event(self, event):
                waits.append(event)

            def synchronize(self):
                pass

        class Tensor:
            def __init__(self, **kwargs):
                pass

            def __setitem__(self, indices, values):
                calls.append(tuple(indices))
                if len(calls) == 1:
                    first_scatter.set()
                    if not second_started.wait(2):
                        raise AssertionError("Lookahead did not start during scatter")

        def read(shard, dtype, resource):
            if shard == "b":
                if not first_scatter.wait(2):
                    raise AssertionError("First scatter waited for the lookahead")
                second_started.set()
            return SimpleNamespace(shape=(1, 2), dtype=dtype,
                                   numel=lambda: 2, element_size=lambda: 4)

        load = application_function(
            "load_feature_tensor", source="feature_loading.py", nullcontext=nullcontext,
            ThreadPoolExecutor=ThreadPoolExecutor, DistTensor=Tensor,
            TimingAccumulator=lambda: SimpleNamespace(measure_wall=lambda name: nullcontext(),
                                                      emit=lambda **kwargs: None),
            SCADA_ACCESS_MODES=("span", "group"), _PARQUET_COLUMN_TYPES={"float": None},
            _read_feature_shard=read, _rank_shard_slice=lambda count, rank, size: ((0, 3), (3, 6))[rank],
            get_wholememory_location=lambda location: location,
            rmm=SimpleNamespace(mr=SimpleNamespace(CudaAsyncMemoryResource=object)),
            torch=SimpleNamespace(
                int64="int64", empty=lambda *args, **kwargs: [],
                arange=lambda start, stop, **kwargs: range(start, stop),
                cuda=SimpleNamespace(current_stream=Stream, Stream=lambda device: Stream(),
                                     device=lambda device: nullcontext(),
                                     stream=lambda stream: nullcontext()),
            ),
        )
        shards = [("a", 0, 1), ("empty", 1, 0), ("b", 1, 1),
                  ("c", 2, 1), ("d", 3, 1), ("e", 4, 1)]
        load(registered, "customer", SimpleNamespace(shape=(5, 2), dtype="float", shards=shards),
             rank=0, world_size=2, feature_storage_location="cuda")
        self.assertEqual(calls, [(0,), (1,), ()])
        self.assertEqual(len(waits), 2)
        self.assertIsInstance(registered["customer", "x", None], Tensor)


class ValidationTests(unittest.TestCase):
    def validation(self, loss_values):
        edge_type = ("customer", "purchased", "product")
        labels = object()
        edge_store = SimpleNamespace(edge_label_index=labels, edge_index=object(),
                                     edge_label=Vector([1, 0]))

        class Batch(dict):
            def to(self, device):
                return self

        batch = Batch({edge_type: edge_store,
                       ("product", "rev_purchased", "customer"): SimpleNamespace(edge_index=object()),
                       "customer": SimpleNamespace(x=object()),
                       "product": SimpleNamespace(x=object())})
        timing = SimpleNamespace(measure_wall=lambda name: nullcontext(),
                                 measure=lambda name: nullcontext())
        progress = SimpleNamespace(update=lambda count: None, close=lambda: None)
        model = SimpleNamespace(eval=lambda: None,
                                _encode=lambda *args, **kwargs: {"customer": 1, "product": 2})
        reductions = []

        def loss(**kwargs):
            self.assertIs(kwargs["edge_index"], labels)
            self.assertEqual(kwargs["reduction"], "none")
            return Vector(loss_values)

        def all_reduce(totals, op):
            reductions.append(totals.tolist())
            # Simulate another rank with three real edges, total loss 12.
            totals[0] += 12
            totals[1] += 3

        validate = application_function(
            "validate", global_rank=1, DDP=type("DDP", (), {}),
            F=SimpleNamespace(normalize=lambda value, **kwargs: value),
            torch=SimpleNamespace(
                device=lambda device: device,
                cuda=SimpleNamespace(current_device=lambda: 0),
                no_grad=nullcontext, float64="float64",
                zeros=lambda *args, **kwargs: Vector([0, 0]),
                distributed=SimpleNamespace(all_reduce=all_reduce, ReduceOp=SimpleNamespace(SUM="SUM"))),
            tqdm=lambda **kwargs: progress,
            link_prediction_loss=loss,
        )
        return validate, batch, model, timing, reductions

    def test_padding_is_ignored_and_global_loss_is_edge_weighted(self):
        validate, batch, model, timing, reductions = self.validation([2, 1000])
        result = validate(model, [batch], timing, timing)
        self.assertEqual(reductions, [[2, 1]])
        self.assertEqual(result, 3.5)  # (2 + 12) / (1 + 3), not a mean of rank means.

    def test_empty_evaluation_is_rejected(self):
        validate, _, model, timing, _ = self.validation([])
        # All workers have no evaluated edges in this scenario.
        validate.__globals__["torch"].distributed.all_reduce = lambda *args, **kwargs: None
        with self.assertRaisesRegex(ValueError, "no held-out edges"):
            validate(model, [], timing, timing)


if __name__ == "__main__":
    unittest.main()
