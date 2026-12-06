"""Deterministic adjacent-frame training windows and committed draw order."""

from functools import lru_cache
from pathlib import Path

import torch

from ..data.hdf5 import HVISource
from ..data.splits import split_cases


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
    root = Path(data_root).expanduser().resolve()
    windows = _windows(
        str(root),
        (root / "dataset.h5").stat().st_mtime_ns,
        (root / "train.json").stat().st_mtime_ns,
    )
    epoch, offset = divmod(draw, len(windows))
    return windows[_epoch_order(len(windows), seed, epoch)[offset]]
