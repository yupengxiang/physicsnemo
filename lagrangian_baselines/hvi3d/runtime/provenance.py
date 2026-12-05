"""Record the repository revision, task source, and installed runtime."""

import hashlib
import importlib.metadata
import os
import shutil
import subprocess

from .. import TASK_ROOT


def provenance():
    files = {}
    for path in sorted(TASK_ROOT.rglob("*.py")):
        relative = path.relative_to(TASK_ROOT)
        if "tests" in relative.parts:
            continue
        files[relative.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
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
            [git, "rev-parse", "HEAD"],
            cwd=TASK_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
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
