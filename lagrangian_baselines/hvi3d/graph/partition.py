"""Select one regular-grid cell on the input device, without sorting the cloud.

A uniform anchor picks
one fixed-origin cell, with probability proportional to its particle count.
Overfull cells are refined into octants along that same anchor; the complete
message-passing halo is constructed separately and is never truncated here.
"""

import hashlib
import json
import math
from dataclasses import dataclass, field
from numbers import Integral

import numpy as np
import torch

# Preserve the anchor stream used by the completed training experiment.
_ANCHOR_STREAM = "uniform_anchor_longest_axis_median_row_id_v1"
_MAX_GRID_DEPTH = 52
_MAX_SCALED_COORDINATE = 2**48


@dataclass(frozen=True, eq=False)
class GridCoreSelection:
    """An owned coordinate snapshot and one sorted, device-resident core.

    ``core`` exposes device row IDs; the reader boundary makes the CPU copy.
    ``core_count`` avoids a device-to-host copy when only the count is needed.
    The maximum of 52 octree levels prevents unbounded floating-point
    refinement; an unresolved or coincident leaf then splits by row ID.
    """

    _coordinates: torch.Tensor = field(repr=False)
    _core: torch.Tensor = field(repr=False)
    _lower: torch.Tensor = field(repr=False)
    anchor: int
    grid_depth: int = 0
    row_id_splits: int = 0

    @property
    def core(self):
        return self._core

    @property
    def core_count(self):
        return self._core.numel()

    @property
    def depth(self):
        return self.grid_depth + self.row_id_splits

    def _split_rows(self):
        middle = self.core_count // 2
        slot = int(torch.searchsorted(self._core, self.anchor).item())
        child = self._core[:middle] if slot < middle else self._core[middle:]
        return GridCoreSelection(
            self._coordinates,
            child.clone(),
            self._lower,
            self.anchor,
            self.grid_depth,
            self.row_id_splits + 1,
        )

    @torch.no_grad()
    def split(self):
        """Return a strictly smaller child with the same anchor.

        Skip unoccupied octants until the particle set strictly shrinks.
        Refinement decisions depend on the leaf, never on anchor identity.
        """
        if self.core_count <= 1:
            raise ValueError("Cannot split a singleton grid core")
        if self.row_id_splits or self.grid_depth >= _MAX_GRID_DEPTH:
            return self._split_rows()
        points = self._coordinates[self._core]
        anchor_point = self._coordinates[self.anchor]
        lower = self._lower
        level = self.grid_depth
        while level < _MAX_GRID_DEPTH:
            midpoint = lower + math.ldexp(1.0, -(level + 1))
            anchor_upper = anchor_point >= midpoint
            same_octant = ((points >= midpoint) == anchor_upper).all(dim=1)
            child = self._core[same_octant]
            lower = torch.where(anchor_upper, midpoint, lower)
            level += 1
            if child.numel() < self.core_count:
                return GridCoreSelection(
                    self._coordinates,
                    child,
                    lower,
                    self.anchor,
                    level,
                )
            if bool((points == points[0]).all().item()):
                # A spatial partition cannot separate coincident particles.
                # Fixed row-ID splits retain disjoint leaves and size-weighted
                # selection without a nearest-neighbor or median-coordinate search.
                return GridCoreSelection(
                    self._coordinates,
                    self._core,
                    lower,
                    self.anchor,
                    level,
                )._split_rows()
        return GridCoreSelection(
            self._coordinates,
            self._core,
            lower,
            self.anchor,
            level,
        )._split_rows()


@torch.no_grad()
def select_grid_core(
    positions, target_size, cell_size, seed, case_key, frame, draw, *, anchor=None
):
    """Pick an anchor's grid leaf on CPU or CUDA, without a full hash table.

    For one query cell, a vectorized membership pass avoids constructing and
    sorting an entire cell index. Fixed-origin half-open cells are defined in
    FP64 normalized coordinates. Subsequent octants split only their parent
    membership, making the hierarchy disjoint even at rounded boundaries.
    """
    if (
        isinstance(target_size, (bool, np.bool_))
        or not isinstance(target_size, Integral)
        or target_size < 1
    ):
        raise ValueError("target_size must be a positive integer")
    if (
        isinstance(cell_size, (bool, str))
        or not isinstance(cell_size, (int, float))
        or not math.isfinite(cell_size)
        or cell_size <= 0
    ):
        raise ValueError("cell_size must be finite and positive, in metres")
    if not isinstance(positions, torch.Tensor):
        raise TypeError("positions must be a CPU or CUDA tensor")
    if positions.ndim != 2 or positions.shape[1] != 3 or not len(positions):
        raise ValueError("positions must have nonempty shape (N, 3)")
    if positions.device.type not in ("cpu", "cuda") or positions.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    ):
        raise ValueError(
            "positions must contain real floating coordinates on CPU or CUDA"
        )
    count = len(positions)
    if anchor is None:
        token = json.dumps(
            [_ANCHOR_STREAM, seed, case_key, frame, draw],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode()
        entropy = np.frombuffer(hashlib.sha256(token).digest(), dtype="<u4")
        generator = np.random.default_rng(np.random.SeedSequence(entropy))
        anchor = int(generator.integers(count))
    else:
        if (
            isinstance(anchor, (bool, np.bool_))
            or not isinstance(anchor, Integral)
            or not 0 <= anchor < count
        ):
            raise ValueError("anchor must be within the particle row range")
        anchor = int(anchor)
    # Division owns a snapshot even when the input is already FP64. The bound
    # leaves sufficient FP64 integer precision for reliable root-cell limits.
    coordinates = positions.detach().to(torch.float64) / float(cell_size)
    valid = torch.isfinite(coordinates) & (coordinates.abs() < _MAX_SCALED_COORDINATE)
    if not bool(valid.all().item()):
        raise ValueError(
            "positions must be finite with abs(position / cell_size) < 2**48"
        )
    lower = torch.floor(coordinates[anchor])
    selected = ((coordinates >= lower) & (coordinates < lower + 1.0)).all(dim=1)
    rows = torch.nonzero(selected, as_tuple=False).flatten()
    selection = GridCoreSelection(coordinates, rows, lower, anchor)
    while selection.core_count > target_size:
        selection = selection.split()
    return selection
