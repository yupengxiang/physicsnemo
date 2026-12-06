"""Synthetic H5/XMF checks for identity, row order and restart completion."""

import xml.etree.ElementTree as ET

import h5py
import numpy as np
import pytest

from ..data.hdf5 import HVISource
from ..evaluation import export
from ..evaluation.export import PredictionExport, trajectory_complete
from .helpers import make_canonical


@pytest.fixture
def canonical(tmp_path):
    return make_canonical(tmp_path)


def _arguments(source, key):
    return dict(
        identity={"checkpoint": "sha256:example", "data": source.fingerprint()},
        times=source.times(key),
        references=source.read_references(key),
        particle_ids=source.particle_ids(key),
        case_name=source.case_name(key),
    )


def test_export_atomic_completion_skip_and_mismatched_identity(canonical, tmp_path):
    root, keys, ids, times = canonical
    key = keys[0]
    output = tmp_path / "predictions"
    metrics = {"case_key": key, "avg": {"normalized_rms_state_error": 1.25}}
    with HVISource(root / "dataset.h5") as source:
        args = _arguments(source, key)
        with PredictionExport(output, key, **args) as writer:
            assert not writer.skip
            assert not writer.path.exists()
            writer.write_frame(1, source.read_state(key, 1))
            with pytest.raises(ValueError, match="incomplete"):
                writer.finish(metrics)
            writer.write_frame(2, source.read_state(key, 2))
            path = writer.finish(metrics)
            assert writer.metrics == metrics
        assert not writer.partial_path.exists() and not writer.partial_xmf_path.exists()
        with h5py.File(path, "r") as result:
            group = result[key]
            assert result.attrs["complete"] and group.attrs["complete"]
            fields = (
                ("position", 3),
                ("velocity", 3),
                ("density", 1),
                ("energy", 1),
                ("stressd", 6),
                ("eps_equiv", 1),
                ("damage", 1),
            )
            first = 0
            for name, width in fields:
                dataset = group[name]
                assert dataset.shape == (2, 4, width)
                assert dataset.dtype == np.dtype("f4")
                assert dataset.chunks == (1, 4, width)
                for frame in (1, 2):
                    np.testing.assert_array_equal(
                        dataset[frame - 1],
                        source.read_state(key, frame)[:, first : first + width],
                    )
                first += width
            np.testing.assert_array_equal(group["frame_indices"][:], [1, 2])
            np.testing.assert_array_equal(group["times"][:], times[1:])
            np.testing.assert_array_equal(
                group["reference/particle_id"][:].flatten(), ids
            )
            for name, values in args["references"].items():
                np.testing.assert_array_equal(group[f"reference/{name}"][:], values)
                assert group[f"reference/{name}"].dtype == values.numpy().dtype
        sidecar = ET.parse(output / f"{key}.xmf").getroot()
        assert [
            float(node.get("Value")) for node in sidecar.findall(".//Time")
        ] == times[1:].tolist()
        with PredictionExport(output, key, **args) as writer:
            assert writer.skip and writer.metrics == metrics
        with pytest.raises(FileExistsError, match="different identity"):
            PredictionExport(
                output, key, **{**args, "identity": {"checkpoint": "different"}}
            )


def test_partial_or_missing_sidecar_rewrites_from_frame_one(canonical, tmp_path):
    root, keys, _, _ = canonical
    key = keys[0]
    output = tmp_path / "restart"
    with HVISource(root / "dataset.h5") as source:
        args = _arguments(source, key)
        with pytest.raises(RuntimeError, match="interruption"):
            with PredictionExport(output, key, **args) as writer:
                writer.write_frame(1, source.read_state(key, 1))
                raise RuntimeError("interruption")
        assert writer.partial_path.exists() and not writer.path.exists()
        with PredictionExport(output, key, **args) as writer:
            assert not writer.skip and writer.next_frame == 1
            with pytest.raises(ValueError, match="Expected prediction frame"):
                writer.write_frame(0, source.read_state(key, 0))
            for frame in (1, 2):
                writer.write_frame(frame, source.read_state(key, frame))
            writer.finish({"case_key": key})
        writer.xmf_path.unlink()
        with PredictionExport(output, key, **args) as rewritten:
            assert not rewritten.skip and rewritten.next_frame == 1


@pytest.mark.parametrize("check", ["writer", "pair"])
def test_completion_propagates_permission_errors(
    canonical, tmp_path, monkeypatch, check
):
    root, keys, _, _ = canonical
    key = keys[0]
    output = tmp_path / "permission"
    with HVISource(root / "dataset.h5") as source:
        args = _arguments(source, key)
        with PredictionExport(output, key, **args) as writer:
            for frame in (1, 2):
                writer.write_frame(frame, source.read_state(key, frame))
            writer.finish({"case_key": key})
    original_h5 = writer.path.read_bytes()
    original_xmf = writer.xmf_path.read_bytes()

    def denied(*args, **kwargs):
        raise PermissionError("injected read denial")

    monkeypatch.setattr(export.h5py, "File", denied)
    with pytest.raises(PermissionError, match="read denial"):
        if check == "writer":
            PredictionExport(output, key, **args)
        else:
            trajectory_complete(output, key, args["identity"])
    assert not writer.partial_path.exists() and not writer.partial_xmf_path.exists()
    assert writer.path.read_bytes() == original_h5
    assert writer.xmf_path.read_bytes() == original_xmf
