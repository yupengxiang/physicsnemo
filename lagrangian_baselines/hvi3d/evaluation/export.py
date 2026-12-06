"""Restartable per-case HDF5/XMF export with an explicit completion identity.

The physical layout and XDMF convention follow the TF3 HVI3D exporter. Publication
uses temporary files and atomic replacement for each file; a completed result is
accepted only when BOTH files carry the same identity. A failed/interrupted case
is rewritten from frame one, never resumed from an unverified partial trajectory.
"""

import hashlib
import json
import os
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from pathlib import Path

import h5py
import numpy as np

from ..schema import FIELD_SPECS
from .metrics import METRIC_PROTOCOL


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _fsync(path):
    with Path(path).open("rb") as stream:
        os.fsync(stream.fileno())


def _xdmf(h5_path, case_key, times, count, digest):
    root = ET.Element("Xdmf", Version="3.0")
    domain = ET.SubElement(root, "Domain")
    ET.SubElement(domain, "Information", Name="identity_sha256", Value=digest)
    collection = ET.SubElement(
        domain,
        "Grid",
        Name="HVI3D GNS prediction",
        GridType="Collection",
        CollectionType="Temporal",
    )

    def slab(parent, field, frame, width):
        item = ET.SubElement(
            parent,
            "DataItem",
            ItemType="HyperSlab",
            Type="HyperSlab",
            Dimensions=f"{count} {width}",
        )
        selector = ET.SubElement(item, "DataItem", Dimensions="3 3", Format="XML")
        selector.text = f"{frame} 0 0\n1 1 1\n1 {count} {width}"
        data = ET.SubElement(
            item,
            "DataItem",
            Dimensions=f"{len(times)} {count} {width}",
            NumberType="Float",
            Precision="4",
            Format="HDF",
        )
        data.text = f"{h5_path.name}:/{case_key}/{field}"

    for offset, physical_time in enumerate(times):
        grid = ET.SubElement(
            collection, "Grid", Name=f"frame_{offset + 1:04d}", GridType="Uniform"
        )
        ET.SubElement(grid, "Time", Value=format(float(physical_time), ".17g"))
        ET.SubElement(
            grid, "Topology", TopologyType="Polyvertex", NumberOfElements=str(count)
        )
        slab(ET.SubElement(grid, "Geometry", GeometryType="XYZ"), "position", offset, 3)
        for _, name, width in FIELD_SPECS:
            kind = "Tensor6" if width == 6 else "Vector" if width == 3 else "Scalar"
            attribute = ET.SubElement(
                grid, "Attribute", Name=name, AttributeType=kind, Center="Node"
            )
            slab(attribute, name, offset, width)
        for name in ("particle_id", "object", "mass_initial", "density_initial"):
            attribute = ET.SubElement(
                grid, "Attribute", Name=name, AttributeType="Scalar", Center="Node"
            )
            integer = name in ("particle_id", "object")
            data = ET.SubElement(
                attribute,
                "DataItem",
                Dimensions=f"{count} 1",
                Format="HDF",
                NumberType="Int" if integer else "Float",
                Precision="8" if integer else "4",
            )
            data.text = f"{h5_path.name}:/{case_key}/reference/{name}"
    ET.indent(root)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


class PredictionExport:
    """Stream physical frames 1..T-1 into a single independently usable case.

    Usage::

        with PredictionExport(directory, key, identity=run_identity, times=times,
                              references=refs, particle_ids=ids,
                              case_name=name) as output:
            if not output.skip:
                for frame, physical_state in predicted_frames:
                    output.write_frame(frame, physical_state)
                output.finish(case_metrics)

    Metadata comes from HVISource; predicted states are finite FP32 CPU tensors
    from the task's physical advance. Their physical validation belongs to those
    producers. The writer owns frame order and completed artifact publication.
    The identity must include checkpoint/config/data identities chosen by the
    caller. A completed different identity raises FileExistsError. Missing or
    incomplete results are rewritten. The caller owns serialization of writers
    for one case; different cases can be written independently.
    """

    def __init__(
        self,
        output_dir,
        case_key,
        *,
        identity,
        times,
        references,
        particle_ids,
        case_name,
    ):
        self.file = None
        self.datasets = []
        self.next_frame = 1
        self.skip = False
        self.metrics = None
        if (
            not isinstance(case_key, str)
            or not case_key
            or Path(case_key).name != case_key
            or case_key in (".", "..")
        ):
            raise ValueError("case_key must be a single safe file/group name")
        if not isinstance(identity, Mapping) or not identity:
            raise ValueError("A nonempty export identity is required")
        self.identity_json = _json(dict(identity))
        self.identity_sha256 = hashlib.sha256(self.identity_json.encode()).hexdigest()
        self.case_key, self.case_name = case_key, case_name
        self.source_times = times
        self.times = self.source_times[1:]
        self.ids = particle_ids
        self.num_particles = self.ids.size
        self.references = {name: value.numpy() for name, value in references.items()}
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f"{case_key}.h5"
        self.xmf_path = directory / f"{case_key}.xmf"
        self.partial_path = directory / f"{case_key}.partial.h5"
        self.partial_xmf_path = directory / f"{case_key}.partial.xmf"
        self.skip = self._completed_match()
        if self.skip:
            return
        self.partial_xmf_path.unlink(missing_ok=True)
        self.file = h5py.File(self.partial_path, "w")
        try:
            self.file.attrs.update(
                format="hvi3d_prediction_v1",
                total_cases=1,
                metric_protocol=METRIC_PROTOCOL,
                complete=False,
                identity=self.identity_json,
                identity_sha256=self.identity_sha256,
                inference=_json({"start_frame": 0, "rollout_mode": "physical"}),
            )
            self.group = self.file.create_group(case_key)
            self.group.attrs.update(
                case_name=self.case_name,
                trajectory_key=case_key,
                complete=False,
                num_frames=len(self.times),
                time_axis_kind="physical_seconds",
                initial_time_seconds=float(self.source_times[0]),
            )
            self.group.create_dataset(
                "frame_indices", data=np.arange(1, len(self.source_times)), dtype="i8"
            )
            self.group.create_dataset("times", data=self.times, dtype="f8")
            static = self.group.create_group("reference")
            static.create_dataset(
                "particle_id", data=self.ids.reshape(-1, 1), dtype="i8"
            )
            for name, values in self.references.items():
                static.create_dataset(name, data=values)
            for _, name, width in FIELD_SPECS:
                self.datasets.append(
                    self.group.create_dataset(
                        name,
                        shape=(len(self.times), self.num_particles, width),
                        dtype="f4",
                        chunks=(1, min(65536, self.num_particles), width),
                    )
                )
        except BaseException:
            self.close()
            raise

    def _completed_match(self):
        try:
            with h5py.File(self.path, "r") as existing:
                if self.case_key not in existing:
                    return False
                group = existing[self.case_key]
                if not (
                    existing.attrs.get("complete", False)
                    and group.attrs.get("complete", False)
                ):
                    return False
                if existing.attrs.get("identity") != self.identity_json:
                    raise FileExistsError(
                        f"Completed export has a different identity: {self.path}"
                    )
                if (
                    existing.attrs.get("format") != "hvi3d_prediction_v1"
                    or group.attrs.get("case_name") != self.case_name
                    or group.attrs.get("initial_time_seconds")
                    != float(self.source_times[0])
                    or not np.array_equal(group["times"][:], self.times)
                    or not np.array_equal(
                        group["frame_indices"][:], np.arange(1, len(self.source_times))
                    )
                    or not np.array_equal(
                        group["reference/particle_id"][:].reshape(-1), self.ids
                    )
                ):
                    return False
                for _, name, width in FIELD_SPECS:
                    if group[name].shape != (
                        len(self.times),
                        self.num_particles,
                        width,
                    ) or group[name].dtype != np.dtype("f4"):
                        return False
                for name, values in self.references.items():
                    if not np.array_equal(group[f"reference/{name}"][:], values):
                        return False
                metrics = json.loads(group.attrs["metrics"])
                if not isinstance(metrics, dict):
                    return False
            sidecar = ET.parse(self.xmf_path).getroot()  # noqa: S314 -- this task's own generated sidecar
            info = sidecar.find("./Domain/Information[@Name='identity_sha256']")
            matches = info is not None and info.get("Value") == self.identity_sha256
            if matches:
                self.metrics = metrics
            return matches
        except (FileNotFoundError, KeyError, ValueError, ET.ParseError):
            return False

    def write_frame(self, frame, state):
        if self.skip or self.file is None:
            raise RuntimeError("Cannot write to a skipped or closed export")
        if frame != self.next_frame or frame > len(self.times):
            raise ValueError(
                f"Expected prediction frame {self.next_frame}, got {frame}"
            )
        values = state.numpy()
        offset = 0
        for dataset, (_, _, width) in zip(self.datasets, FIELD_SPECS):
            dataset[frame - 1] = values[:, offset : offset + width]
            offset += width
        self.next_frame += 1

    def finish(self, report):
        if self.file is None or self.next_frame != len(self.source_times):
            raise ValueError("Cannot publish an incomplete prediction trajectory")
        self.group.attrs["metrics"] = _json(report)
        self.metrics = report
        self.partial_xmf_path.write_bytes(
            _xdmf(
                self.path,
                self.case_key,
                self.times,
                self.num_particles,
                self.identity_sha256,
            )
        )
        self.group.attrs["complete"] = True
        self.file.attrs["complete"] = True
        self.file.flush()
        self.close()
        _fsync(self.partial_path)
        _fsync(self.partial_xmf_path)
        os.replace(self.partial_path, self.path)
        os.replace(self.partial_xmf_path, self.xmf_path)
        return self.path

    def close(self):
        if self.file is not None:
            self.file.close()
            self.file = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def trajectory_complete(directory, case_key, identity):
    """Cheap pair check before loading any particle arrays on resume."""
    directory = Path(directory)
    identity_json = _json(identity)
    expected = hashlib.sha256(identity_json.encode()).hexdigest()
    try:
        with h5py.File(directory / f"{case_key}.h5", "r") as handle:
            if not handle.attrs["complete"] or not handle[case_key].attrs["complete"]:
                return False
            if handle.attrs["identity"] != identity_json:
                raise FileExistsError("Trajectory identity mismatch")
        sidecar = ET.parse(directory / f"{case_key}.xmf").getroot()  # noqa: S314 -- own generated artifact
        info = sidecar.find("./Domain/Information[@Name='identity_sha256']")
        return info is not None and info.get("Value") == expected
    except (FileNotFoundError, KeyError, ET.ParseError):
        return False
