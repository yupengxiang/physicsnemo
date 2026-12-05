"""Deterministic adjacent-frame training windows and committed draw order."""

from functools import lru_cache
from numbers import Integral
from pathlib import Path

import numpy as np
import torch

from ..data.hdf5 import HVISource, InvalidCaseData
from ..data.splits import split_cases


def _nonnegative_integer(value, name):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Integral)
        or value < 0
    ):
        raise InvalidCaseData(f"{name} must be an integer >= 0")
    return int(value)


@lru_cache(maxsize=8)
def _windows(root_string, index_mtime, split_mtime):
    root = Path(root_string)
    with HVISource(root / "dataset.h5") as source:
        return tuple(
            (key, frame)
            for key in split_cases(root, "train")
            for frame in range(source.n_frames(key) - 1)
        )


@lru_cache(maxsize=4)
def _epoch_order(size, seed, epoch):
    return torch.randperm(
        size, generator=torch.Generator().manual_seed(seed + epoch)
    ).tolist()


def training_window(data_root, seed, draw):
    """Return TF3's (case_key, current_frame) for a global committed draw."""
    seed, draw = _nonnegative_integer(seed, "seed"), _nonnegative_integer(draw, "draw")
    root = Path(data_root).expanduser().resolve()
    windows = _windows(
        str(root),
        (root / "dataset.h5").stat().st_mtime_ns,
        (root / "train.json").stat().st_mtime_ns,
    )
    if not windows:
        raise ValueError("Training split has no adjacent-frame windows")
    epoch, offset = divmod(draw, len(windows))
    return windows[_epoch_order(len(windows), seed, epoch)[offset]]
