# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from pylibwholegraph.torch.tensor import (
    _get_filelist_entry_count,
    _iter_parquet_tensors,
    _resolve_file_format,
    _resolve_filelist_shape,
    create_wholememory_tensor_from_filelist,
)

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("cooperative", [False, True])
def test_create_nvme_tensor_reaches_binding(monkeypatch, cooperative):
    from types import SimpleNamespace

    import pylibwholegraph.torch.tensor as tensor_module

    binding = tensor_module.wmb
    comm = SimpleNamespace(wmb_comm=object())
    partition = [2, 2]
    native_handle = object()
    calls = []

    def create_native(*args):
        calls.append(args)
        return native_handle

    # Exercise the public Python factory and real location/dtype conversion,
    # stopping before allocation so no CUDA or SCADA service is required.
    monkeypatch.setattr(binding, "create_wholememory_tensor", create_native)
    monkeypatch.setattr(tensor_module, "WholeMemoryTensor", lambda handle: handle)
    result = tensor_module.create_wholememory_tensor(
        comm,
        "distributed",
        "nvme",
        [4, 1024],
        torch.float32,
        strides=None,
        tensor_entry_partition=partition,
        cooperative=cooperative,
        gpu_process_id=1,
    )

    assert result is native_handle
    assert len(calls) == 1
    _, native_comm, memory_type, location, entries, group_access, gpu_id = calls[0]
    assert native_comm is comm.wmb_comm
    assert memory_type == binding.WholeMemoryMemoryType.MtDistributed
    assert location == binding.WholeMemoryMemoryLocation.MlNvme
    assert entries is partition
    assert group_access is cooperative
    assert gpu_id == 1


def _collect_parquet_tensors(*args, **kwargs):
    """Materialize tiny test inputs; production code consumes these lazily."""
    return torch.cat(list(_iter_parquet_tensors(*args, **kwargs)))


def test_resolve_file_format():
    assert _resolve_file_format(["tensor.parquet"], "auto") == "parquet"
    assert _resolve_file_format(["tensor.bin"], "auto") == "binary"

    with pytest.raises(ValueError, match="same format"):
        _resolve_file_format(["tensor.bin", "tensor.parquet"], "auto")

    with pytest.raises(ValueError, match=r"\.pt files are not supported"):
        _resolve_file_format(["tensor.pt"], "auto")

    with pytest.raises(ValueError, match="must be one of"):
        _resolve_file_format(["tensor.pt"], "pytorch")

    with pytest.raises(ValueError, match=r"\.npy files are not supported"):
        _resolve_file_format(["tensor.npy"], "auto")

    with pytest.raises(ValueError, match=r"\.npy files are not supported"):
        _resolve_file_format(["tensor.npy"], "binary")


def test_load_parquet_tensor(tmp_path):
    pyarrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    expected = np.arange(12, dtype=np.float32).reshape(4, 3)
    filename = tmp_path / "tensor.parquet"
    parquet.write_table(
        pyarrow.table({f"feature_{i}": expected[:, i] for i in range(3)}),
        filename,
    )

    actual = _collect_parquet_tensors(str(filename), torch.float32, 2, 3)

    torch.testing.assert_close(actual, torch.from_numpy(expected))


def test_get_parquet_filelist_entry_count_uses_metadata(tmp_path):
    pyarrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    filenames = []
    for index, row_count in enumerate([4, 6]):
        filename = tmp_path / f"tensor_{index}.parquet"
        parquet.write_table(
            pyarrow.table(
                {
                    f"feature_{i}": np.arange(row_count, dtype=np.float32)
                    for i in range(3)
                }
            ),
            filename,
        )
        filenames.append(str(filename))

    assert _get_filelist_entry_count(filenames, "parquet", torch.float32, 3) == 10

    with pytest.raises(ValueError, match="expected_entry_count is 11"):
        create_wholememory_tensor_from_filelist(
            None,
            "distributed",
            "cuda",
            filenames,
            torch.float32,
            3,
            file_format="parquet",
            expected_entry_count=11,
        )


def test_parquet_shape_inference(tmp_path):
    pyarrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    filename = tmp_path / "tensor.parquet"
    parquet.write_table(
        pyarrow.table(
            {f"feature_{i}": np.arange(4, dtype=np.float32) for i in range(3)}
        ),
        filename,
    )

    assert _resolve_filelist_shape([str(filename)], "parquet", torch.float32, None) == (
        4,
        3,
    )


def test_one_column_parquet_shape_inference(tmp_path):
    pyarrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    filename = tmp_path / "tensor.parquet"
    parquet.write_table(
        pyarrow.table({"feature": np.arange(4, dtype=np.float32)}),
        filename,
    )

    assert _resolve_filelist_shape([str(filename)], "parquet", torch.float32, None) == (
        4,
    )
    assert _resolve_filelist_shape(
        [str(filename)], "parquet", torch.float32, None, (4, 1)
    ) == (4, 1)


def test_expected_shape_validation(tmp_path):
    pyarrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    filename = tmp_path / "tensor.parquet"
    parquet.write_table(
        pyarrow.table({"feature": np.arange(4, dtype=np.float32)}),
        filename,
    )

    with pytest.raises(ValueError, match=r"expected_shape is \(5,\)"):
        _resolve_filelist_shape([str(filename)], "parquet", torch.float32, None, (5,))


def test_binary_requires_last_dim_size():
    with pytest.raises(ValueError, match="last_dim_size is required"):
        _resolve_filelist_shape(["tensor.bin"], "binary", torch.float32, None)


def test_parquet_dtype_mismatch_warns(tmp_path):
    pyarrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    filename = tmp_path / "tensor.parquet"
    parquet.write_table(
        pyarrow.table({"feature": np.arange(4, dtype=np.int64)}),
        filename,
    )

    with pytest.warns(UserWarning, match="do not match requested dtype"):
        assert _resolve_filelist_shape(
            [str(filename)], "parquet", torch.float32, None
        ) == (4,)


def test_parquet_dtype_mismatch_can_fail(tmp_path):
    pyarrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    filename = tmp_path / "tensor.parquet"
    parquet.write_table(
        pyarrow.table({"feature": np.arange(4, dtype=np.int64)}),
        filename,
    )

    with pytest.raises(ValueError, match="do not match requested dtype"):
        create_wholememory_tensor_from_filelist(
            None,
            "distributed",
            "cuda",
            [str(filename)],
            torch.float32,
            file_format="parquet",
            fail_on_dtype_mismatch=True,
        )

    with pytest.raises(ValueError, match="do not match requested dtype"):
        _resolve_filelist_shape(
            [str(filename)],
            "parquet",
            torch.float32,
            None,
            fail_on_dtype_mismatch=True,
        )


def test_iter_parquet_tensors_reads_requested_rows(tmp_path):
    pyarrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    expected = np.arange(36, dtype=np.float32).reshape(12, 3)
    filename = tmp_path / "tensor.parquet"
    parquet.write_table(
        pyarrow.table({f"feature_{i}": expected[:, i] for i in range(3)}),
        filename,
        row_group_size=3,
    )

    batches = list(
        _iter_parquet_tensors(
            str(filename), torch.float32, 2, 3, row_start=2, row_end=10
        )
    )

    torch.testing.assert_close(torch.cat(batches), torch.from_numpy(expected[2:10]))


def test_parquet_rejects_non_numeric_columns(tmp_path):
    pyarrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    filename = tmp_path / "tensor.parquet"
    parquet.write_table(pyarrow.table({"name": ["a", "b"]}), filename)

    with pytest.raises(ValueError, match="scalar numeric columns"):
        _get_filelist_entry_count([str(filename)], "parquet", torch.float32, 1)


def test_parquet_tensor_shape_validation(tmp_path):
    pyarrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    filename = tmp_path / "tensor.parquet"
    parquet.write_table(
        pyarrow.table(
            {
                "feature_0": np.arange(4, dtype=np.float32),
                "feature_1": np.arange(4, dtype=np.float32),
            }
        ),
        filename,
    )
    with pytest.raises(ValueError, match=r"expected shape \(N, 3\)"):
        list(_iter_parquet_tensors(str(filename), torch.float32, 2, 3))
