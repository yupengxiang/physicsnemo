"""Canonical HVI3D physical arrays and consumed-data validation.

Sampling follows Transolver-3/lagrangian_baselines/hvi3d/data/{sampling,dataset}.py.
The implementation is self-contained: no runtime dependency on another baseline.
The canonical particle row order is retained in every field and reference.
"""

import hashlib
import json
import mmap
from math import prod
from numbers import Integral
from pathlib import Path

import h5py
import numpy as np
import torch

from ..schema import FIELD_SPECS, STATE_WIDTH

try:
    import hdf5plugin  # noqa: F401 -- registers filters for compressed case files
except ModuleNotFoundError as error:
    if error.name != "hdf5plugin":
        raise


class InvalidCaseData(ValueError):
    """A consumed case violates the physical data contract."""


def _integer(value, name, minimum=0):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Integral)
        or value < minimum
    ):
        raise InvalidCaseData(f"{name} must be an integer >= {minimum}")
    return int(value)


def _mapped_array(dataset, frame=None):
    """Private zero-copy view for ordinary native contiguous HDF5 storage.

    Adapted from NLS ``datasets/hdf5.py::_mapped_dynamic_window``. Mapping is
    only an I/O optimization: filtered, virtual, external-raw, foreign-endian,
    and nonstandard HDF5 datatypes continue through HDF5. The returned array
    owns the private mapping, so writes cannot modify the source file.
    """
    offset = dataset.id.get_offset()
    if (
        offset is None
        or dataset.chunks is not None
        or dataset.is_virtual
        or dataset.external is not None
        or dataset.file.driver != "sec2"
        or dataset.dtype.kind not in "iuf"
        or not dataset.dtype.isnative
        or dataset.id.get_type() != h5py.h5t.py_create(dataset.dtype)
    ):
        return None
    shape = dataset.shape if frame is None else dataset.shape[1:]
    size = prod(shape) * dataset.dtype.itemsize
    if frame is not None:
        offset += frame * size
    page_offset = offset % mmap.ALLOCATIONGRANULARITY
    mapping = mmap.mmap(
        dataset.file.id.get_vfd_handle(),
        size + page_offset,
        access=mmap.ACCESS_COPY,
        offset=offset - page_offset,
    )
    return np.ndarray(shape, dtype=dataset.dtype, buffer=mapping, offset=page_offset)


def _rows(indices, count):
    values = np.asarray(indices)
    if values.ndim != 1 or values.dtype.kind not in "iu":
        raise InvalidCaseData("Particle rows must be a one-dimensional integer array")
    if values.size and (values.min() < 0 or values.max() >= count):
        raise IndexError("Particle rows are outside the case's particle range")
    return values.astype(np.int64, copy=False)


class HVISource:
    """Worker-owned canonical reader; cache only the current case's metadata.

    Arrays always leave the reader in owned CPU storage. Contiguous native HDF5
    fields use private mmap; other storage layouts retain HDF5 conversion.
    """

    def __init__(self, index_path):
        self.index_path = Path(index_path).expanduser().resolve()
        self._handle = None
        self._scratch = None
        self._case_key = None
        self._group = None
        self._fields = {}
        with h5py.File(self.index_path, "r") as index:
            self.case_keys = tuple(
                sorted(key for key in index if key.startswith("trajectory_"))
            )
        if not self.case_keys:
            raise InvalidCaseData(f"No trajectory cases in {self.index_path}")

    @property
    def file(self):
        if self._handle is None:
            self._handle = h5py.File(self.index_path, "r")
        return self._handle

    def _case(self, case_key):
        if self._case_key != case_key:
            if case_key not in self.case_keys:
                raise InvalidCaseData(f"Unknown case: {case_key}")
            try:
                group = self.file[case_key]
                shape = group["position"].shape
            except (KeyError, OSError) as error:
                raise InvalidCaseData(f"Cannot open {case_key}: {error}") from error
            if len(shape) != 3 or shape[2] != 3 or shape[0] < 2 or shape[1] < 1:
                raise InvalidCaseData(f"Invalid position shape for {case_key}: {shape}")
            self._case_key, self._group, self._fields = case_key, group, {}
        return self._group

    def _field(self, case_key, name, width=None):
        group = self._case(case_key)
        if name not in self._fields:
            try:
                field = group[name]
            except KeyError as error:
                raise InvalidCaseData(f"Missing field {case_key}/{name}") from error
            frames, count, _ = group["position"].shape
            shapes = (
                ((frames, count, width),)
                if width is not None
                else ((count,), (count, 1))
            )
            if field.shape not in shapes or field.dtype.kind not in "iuf":
                raise InvalidCaseData(
                    f"Invalid field shape or dtype: {case_key}/{name}"
                )
            self._fields[name] = field
        return self._fields[name]

    def n_frames(self, case_key):
        return int(self._case(case_key)["position"].shape[0])

    def n_particles(self, case_key):
        return int(self._case(case_key)["position"].shape[1])

    def _frame_buffer(self, dataset):
        shape = dataset.shape[1:]
        dtype = dataset.dtype.newbyteorder("=")
        nbytes = prod(shape) * dtype.itemsize
        if self._scratch is None or self._scratch.nbytes < nbytes:
            self._scratch = np.empty(nbytes, dtype=np.uint8)
        return self._scratch[:nbytes].view(dtype).reshape(shape)

    def _values(self, dataset, rows=None, frame=None):
        values = _mapped_array(dataset, frame)
        if values is None:
            if frame is None:
                values = np.asarray(dataset[:])
            else:
                values = self._frame_buffer(dataset)
                dataset.read_direct(values, source_sel=np.s_[frame])
        # Bounds were checked at the reader boundary; clip mode avoids NumPy's
        # extra raising-mode buffer. All valid row identities remain unchanged.
        return values if rows is None else np.take(values, rows, axis=0, mode="clip")

    def _frame(self, case_key, frame):
        frame = _integer(frame, "frame")
        if frame >= self.n_frames(case_key):
            raise IndexError(f"Frame {frame} is outside {case_key}'s frames")
        return frame

    def read_positions(self, case_key, frame):
        frame = self._frame(case_key, frame)
        values = self._values(self._field(case_key, "position", 3), frame=frame)
        positions = np.array(values, dtype=np.float32, copy=True, order="C")
        if not np.isfinite(positions).all():
            raise InvalidCaseData(f"Non-finite positions in {case_key} frame {frame}")
        return torch.from_numpy(positions)

    def read_state(self, case_key, frame):
        return self._read_state(case_key, frame, None)

    def read_state_rows(self, case_key, frame, rows):
        rows = _rows(rows, self.n_particles(case_key))
        return self._read_state(case_key, frame, rows)

    def _read_state(self, case_key, frame, rows):
        frame = self._frame(case_key, frame)
        count = self.n_particles(case_key) if rows is None else len(rows)
        state = np.empty((count, STATE_WIDTH), dtype=np.float32)
        first = 0
        for _, name, width in FIELD_SPECS:
            state[:, first : first + width] = self._values(
                self._field(case_key, name, width), rows, frame
            )
            first += width
        if not np.isfinite(state).all():
            raise InvalidCaseData(f"Non-finite state in {case_key} frame {frame}")
        if np.any((state[:, -1] < 0) | (state[:, -1] > 1)):
            raise InvalidCaseData(f"Damage outside [0, 1] in {case_key} frame {frame}")
        return torch.from_numpy(state)

    def read_references_rows(self, case_key, rows):
        return self._references(case_key, _rows(rows, self.n_particles(case_key)))

    def read_references(self, case_key):
        return self._references(case_key, None)

    def _references(self, case_key, rows):
        result = {}
        for name in ("object", "mass_initial", "density_initial"):
            values = self._values(self._field(case_key, name), rows).reshape(-1, 1)
            if name == "object":
                if not np.isin(values, (0, 1)).all():
                    raise InvalidCaseData(f"Object IDs must be 0 or 1 in {case_key}")
                values = values.astype(np.int64)
            else:
                values = values.astype(np.float32)
                if not np.isfinite(values).all() or np.any(values <= 0):
                    raise InvalidCaseData(f"Invalid positive FP32 {case_key}/{name}")
            result[name] = torch.from_numpy(values)
        return result

    def particle_ids(self, case_key):
        values = self._values(self._field(case_key, "particle_id")).reshape(-1)
        if not np.isfinite(values).all():
            raise InvalidCaseData(f"Non-finite particle IDs in {case_key}")
        if values.dtype.kind == "f" and np.any(values != np.floor(values)):
            raise InvalidCaseData(f"Noninteger particle IDs in {case_key}")
        if int(values.min()) < -(2**63) or int(values.max()) >= 2**63:
            raise InvalidCaseData(f"Particle IDs outside int64 in {case_key}")
        values = values.astype(np.int64)
        if np.unique(values).size != values.size:
            raise InvalidCaseData(f"Duplicate particle IDs in {case_key}")
        return values

    def times(self, case_key):
        group = self._case(case_key)
        if "times" not in group:
            raise InvalidCaseData(
                f"Missing physical timestamps for {case_key}; frame indices are not seconds"
            )
        values = np.asarray(group["times"][:], dtype=np.float64).reshape(-1)
        if (
            values.size != self.n_frames(case_key)
            or not np.isfinite(values).all()
            or np.any(np.diff(values) <= 0)
        ):
            raise InvalidCaseData(f"Invalid physical timestamps for {case_key}")
        return values

    def case_name(self, case_key):
        group = self._case(case_key)
        value = group["case_name"][()] if "case_name" in group else case_key
        return value.decode("utf-8") if isinstance(value, bytes) else str(value)

    def identity(self):
        """Index hash plus resolved case file stats; no large array hashing.

        Recomputed on every call, so edits to an external case invalidate an
        export even when the small index itself did not change.
        """
        files, bindings = {}, {}
        for key in self.case_keys:
            link = self.file.get(key, getlink=True)
            if isinstance(link, h5py.ExternalLink):
                candidate = Path(link.filename)
                path = (self.index_path.parent / candidate).resolve()
                group_path = link.path
            else:
                group = self.file[key]
                path = Path(group.file.filename).resolve()
                group_path = group.name
            stat = path.stat()
            files[str(path)] = {
                "path": str(path),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
            bindings[key] = {"path": str(path), "group": group_path}
        return {
            "index": str(self.index_path),
            "index_sha256": hashlib.sha256(self.index_path.read_bytes()).hexdigest(),
            "files": files,
            "bindings": bindings,
        }

    def fingerprint(self):
        return hashlib.sha256(
            json.dumps(self.identity(), sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    def close(self):
        self._case_key, self._group, self._fields = None, None, {}
        if self._handle is not None:
            self._handle.close()
        self._handle = None
        self._scratch = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
