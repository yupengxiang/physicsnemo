"""Record the repository revision, task source, and installed runtime."""

import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess

from ..config import ROOT


def provenance():
    files = {}
    for directory in (
        ROOT,
        *(
            ROOT / name
            for name in (
                "models",
                "data",
                "graph",
                "training",
                "evaluation",
                "runtime",
                "diagnostics",
            )
        ),
    ):
        for path in sorted(directory.glob("*.py")):
            key = path.relative_to(ROOT).as_posix()
            files[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    packages = {}
    for name in (
        "torch",
        "nvidia-physicsnemo",
        "torch-geometric",
        "torch-scatter",
        "numpy",
        "scipy",
        "h5py",
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    try:
        git = shutil.which("git")
        if git is None:
            raise FileNotFoundError("git")
        commit = subprocess.check_output(  # noqa: S603 -- fixed git query in this checkout
            [git, "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {
        "repository_commit": commit,
        "task_source_sha256": files,
        "packages": packages,
        "allocator": {
            name: os.environ.get(name)
            for name in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF")
        },
    }


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def file_digest(path):
    result = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b""):
            result.update(block)
    return result.hexdigest()


def write_json(path, value):
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    temporary.replace(path)


def append_jsonl(path, value):
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, allow_nan=False) + "\n")
