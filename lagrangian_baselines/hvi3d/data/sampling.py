"""Published splits and deterministic adjacent-frame draws."""

import json
from functools import lru_cache
from pathlib import Path

import torch

from .source import HVISource, _integer


def split_cases(data_root, split):
    """Read one explicit split, preserving its published case order."""
    if split not in ("train", "valid", "test", "extra"):
        raise ValueError(f"Unknown split: {split}")
    path = Path(data_root) / f"{split}.json"
    keys = json.loads(path.read_text())
    if (
        not isinstance(keys, list)
        or not keys
        or not all(isinstance(key, str) and key for key in keys)
        or len(set(keys)) != len(keys)
    ):
        raise ValueError(f"{path} must contain a nonempty list of unique case keys")
    return keys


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
    seed, draw = _integer(seed, "seed"), _integer(draw, "draw")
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
