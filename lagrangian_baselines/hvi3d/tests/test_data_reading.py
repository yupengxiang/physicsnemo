"""Compact reads preserve original rows and HDF5 semantics across storage layouts."""

import h5py
import numpy as np
import pytest
import torch

from lagrangian_baselines.hvi3d.data.hdf5 import HVISource, _mapped_array
from lagrangian_baselines.hvi3d.data.splits import split_cases
from lagrangian_baselines.hvi3d.schema import FIELD_SPECS

from .helpers import make_canonical


@pytest.fixture
def canonical(tmp_path):
    return make_canonical(tmp_path)


def test_source_preserves_external_links_rows_and_physical_times(canonical):
    root, keys, ids, times = canonical
    assert split_cases(root, "train") == keys
    with HVISource(root / "dataset.h5") as source:
        assert source.case_keys == tuple(sorted(keys))
        assert source.n_frames(keys[0]) == 3 and source.n_particles(keys[0]) == 4
        state = source.read_state(keys[0], 1)
        assert (
            state.device.type == "cpu"
            and state.dtype == torch.float32
            and state.shape == (4, 16)
        )
        np.testing.assert_array_equal(source.particle_ids(keys[0]), ids)
        np.testing.assert_array_equal(source.times(keys[0]), times)
        assert source.case_name(keys[0]) == "physical_case"
        refs = source.read_references(keys[0])
        assert set(refs) == {"object", "mass_initial", "density_initial"}
        assert refs["object"].flatten().tolist() == [1, 0, 1, 0]
        with pytest.raises(IndexError):
            source.read_state(keys[0], 3)
        before = source.fingerprint()
    with h5py.File(root / f"{keys[0]}.h5", "r+") as case:
        case[keys[0]].attrs["new_metadata"] = "changed"
    with HVISource(root / "dataset.h5") as source:
        assert source.fingerprint() != before


def test_missing_physical_time_is_never_replaced_with_frame_indices(canonical):
    root, keys, _, _ = canonical
    with h5py.File(root / f"{keys[0]}.h5", "r+") as case:
        del case[keys[0]]["times"]
    with HVISource(root / "dataset.h5") as source:
        with pytest.raises(ValueError, match="frame indices are not seconds"):
            source.times(keys[0])


def source_file(tmp_path, layout="contiguous"):
    key = "trajectory_000001"
    path = tmp_path / "data.h5"
    backing = tmp_path / "backing.h5"
    values = {}
    for _, name, width in FIELD_SPECS:
        array = np.arange(3 * 17 * width).reshape(3, 17, width).astype(np.float32)
        array /= 1000
        values[name] = array
    values.update(
        object=np.arange(17, dtype=np.int32).reshape(-1, 1) % 2,
        mass_initial=np.full((17,), 2.224e-8, dtype=np.float32),
        density_initial=np.full((17, 1), 2700, dtype=np.float32),
    )
    if layout == "virtual":
        with h5py.File(backing, "w") as handle:
            for name, array in values.items():
                handle.create_dataset(name, data=array)
    with h5py.File(path, "w") as handle:
        group = handle.create_group(key)
        for name, array in values.items():
            if layout == "virtual":
                virtual = h5py.VirtualLayout(shape=array.shape, dtype=array.dtype)
                virtual[:] = h5py.VirtualSource(str(backing), name, shape=array.shape)
                group.create_virtual_dataset(name, virtual)
            else:
                kwargs = {}
                if layout == "gzip":
                    kwargs.update(chunks=True, compression="gzip")
                elif layout == "big_endian":
                    array = array.astype(array.dtype.newbyteorder(">"))
                elif layout == "external_raw":
                    kwargs["external"] = [
                        (str(tmp_path / f"{name}.raw"), 0, h5py.h5f.UNLIMITED)
                    ]
                group.create_dataset(name, data=array, **kwargs)
    return path, key


@pytest.mark.parametrize(
    "layout", ["contiguous", "gzip", "big_endian", "virtual", "external_raw"]
)
def test_compact_reads_match_full_frames_and_references_for_all_layouts(
    tmp_path, layout
):
    path, key = source_file(tmp_path, layout)
    rows = np.array([16, 2, 2, 0, 11], dtype=np.int64)
    with HVISource(path) as source:
        for frame in (0, 2):
            full = source.read_state(key, frame)
            positions = source.read_positions(key, frame)
            selected = source.read_state_rows(key, frame, rows)
            torch.testing.assert_close(positions, full[:, :3], rtol=0, atol=0)
            torch.testing.assert_close(selected, full[rows], rtol=0, atol=0)
            assert positions.is_contiguous() and selected.is_contiguous()
            assert selected.dtype == positions.dtype == torch.float32
        references = source.read_references(key)
        compact = source.read_references_rows(key, rows)
        for name, array in compact.items():
            torch.testing.assert_close(array, references[name][rows], rtol=0, atol=0)
        before = selected.clone()
        source.read_state_rows(key, 1, rows[::-1].copy())
        torch.testing.assert_close(before, selected, rtol=0, atol=0)
        assert source.read_state_rows(key, 0, np.array([], dtype=np.int64)).shape == (
            0,
            16,
        )
        assert all(
            value.shape == (0, 1)
            for value in source.read_references_rows(
                key, np.array([], dtype=np.int64)
            ).values()
        )
    # Returned tensors do not borrow a scratch buffer or depend on an H5 handle.
    torch.testing.assert_close(before, selected, rtol=0, atol=0)


def test_private_mapping_does_not_modify_dataset_and_owns_lifetime(tmp_path):
    path, key = source_file(tmp_path)
    with h5py.File(path, "r") as handle:
        dataset = handle[key]["position"]
        mapped = _mapped_array(dataset, 1)
        assert mapped is not None
        original = dataset[1]
        mapped[:] = -123
        np.testing.assert_array_equal(dataset[1], original)
    np.testing.assert_array_equal(mapped, np.full_like(original, -123))
    with HVISource(path) as source:
        positions = source.read_positions(key, 1)
        positions[:] = -456
        torch.testing.assert_close(
            source.read_positions(key, 1), torch.from_numpy(original)
        )


@pytest.mark.parametrize("layout", ["gzip", "big_endian", "virtual", "external_raw"])
def test_non_native_storage_declines_direct_mapping(tmp_path, layout):
    path, key = source_file(tmp_path, layout)
    with h5py.File(path, "r") as handle:
        assert _mapped_array(handle[key]["position"], 0) is None


def test_enum_storage_uses_hdf5_conversion_and_preserves_class_ids(tmp_path):
    path, key = source_file(tmp_path)
    expected = np.arange(17, dtype=np.int32).reshape(-1, 1) % 2
    with h5py.File(path, "r+") as handle:
        group = handle[key]
        del group["object"]
        group.create_dataset(
            "object",
            data=expected,
            dtype=h5py.enum_dtype({"target": 0, "projectile": 1}, basetype=np.int32),
        )
        assert _mapped_array(group["object"]) is None
    rows = np.array([9, 1, 4])
    with HVISource(path) as source:
        torch.testing.assert_close(
            source.read_references_rows(key, rows)["object"],
            torch.from_numpy(expected[rows].astype(np.int64)),
        )


@pytest.mark.parametrize(
    "rows,error",
    [
        (np.array([-1]), IndexError),
        (np.array([17]), IndexError),
        (np.array([2**64 - 1], dtype=np.uint64), IndexError),
        (np.array([1.0]), ValueError),
        (np.array([True]), ValueError),
        (np.array([[1]]), ValueError),
    ],
)
def test_invalid_rows_are_never_silently_clipped(tmp_path, rows, error):
    path, key = source_file(tmp_path)
    with HVISource(path) as source:
        with pytest.raises(error):
            source.read_state_rows(key, 0, rows)
        with pytest.raises(error):
            source.read_references_rows(key, rows)


@pytest.mark.parametrize("name,value", [("damage", -0.1), ("energy", float("nan"))])
def test_consumed_state_values_are_validated_without_reading_unused_rows(
    tmp_path, name, value
):
    path, key = source_file(tmp_path)
    with h5py.File(path, "r+") as handle:
        handle[key][name][1, 4, 0] = value
    with HVISource(path) as source:
        assert source.read_state_rows(key, 1, np.array([0, 1])).shape == (2, 16)
        with pytest.raises(ValueError):
            source.read_state_rows(key, 1, np.array([4]))
        with pytest.raises(ValueError):
            source.read_state(key, 1)


@pytest.mark.parametrize(
    "name,value",
    [("object", 2), ("mass_initial", 0), ("density_initial", float("inf"))],
)
def test_consumed_reference_validation_is_preserved(tmp_path, name, value):
    path, key = source_file(tmp_path)
    with h5py.File(path, "r+") as handle:
        handle[key][name][4] = value
    with HVISource(path) as source:
        source.read_references_rows(key, np.array([0, 1]))
        with pytest.raises(ValueError):
            source.read_references_rows(key, np.array([4]))


def test_all_positions_are_validated_and_frame_bounds_are_preserved(tmp_path):
    path, key = source_file(tmp_path)
    with h5py.File(path, "r+") as handle:
        handle[key]["position"][0, 16, 2] = float("nan")
    with HVISource(path) as source:
        with pytest.raises(ValueError, match="Non-finite positions"):
            source.read_positions(key, 0)
        with pytest.raises(IndexError):
            source.read_positions(key, 3)
        with pytest.raises(IndexError):
            source.read_state_rows(key, 3, np.array([0]))


def test_compressed_scratch_is_released_on_close(tmp_path):
    path, key = source_file(tmp_path, "gzip")
    source = HVISource(path)
    source.read_state_rows(key, 1, np.array([3, 2]))
    handle = source._handle
    assert source._scratch is not None
    source.close()
    assert source._scratch is None and not handle.id.valid
