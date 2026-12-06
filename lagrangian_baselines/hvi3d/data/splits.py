"""Published case splits and explicit evaluation selections."""

import json
from pathlib import Path

from .hdf5 import HVISource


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


def select_evaluation_cases(data_root, evaluation_index, split, requested=None):
    """Return the index, ordered requested cases and source fingerprint."""
    index = (
        Path(evaluation_index) if split == "extra" else Path(data_root) / "dataset.h5"
    )
    with HVISource(index) as source:
        fingerprint = source.fingerprint()
        if split == "extra":
            with HVISource(Path(data_root) / "dataset.h5") as main:
                allowed = sorted(set(source.case_keys) - set(main.case_keys))
        else:
            allowed = split_cases(
                data_root, "train" if split == "background" else split
            )
    if split == "background" and requested is None:
        raise ValueError("Background requires its explicit frozen 118-case list")
    cases = allowed if requested is None else requested
    if (
        not isinstance(cases, list)
        or not cases
        or not all(isinstance(case, str) for case in cases)
    ):
        raise ValueError("Case selection must be a nonempty unique string list")
    selected = set(cases)
    if len(selected) != len(cases):
        raise ValueError("Case selection must be a nonempty unique string list")
    if not selected <= set(allowed):
        raise ValueError(f"Requested cases do not belong to {split}")
    return index, [case for case in allowed if case in selected], fingerprint
