"""Small torchrun/DDP boundary shared by training, checkpoints and diagnostics."""

import fcntl
import hashlib
import os
import random
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from physicsnemo.distributed import DistributedManager
from torch.nn.parallel import DistributedDataParallel


def world_size():
    return dist.get_world_size() if dist.is_initialized() else 1


def rank():
    return dist.get_rank() if dist.is_initialized() else 0


def is_primary():
    return rank() == 0


def sample_draw(update, local_samples, offset=0):
    """Disjoint, reproducible global draws, ordered by update then rank."""
    return update * local_samples * world_size() + offset * world_size() + rank()


def initialize(device):
    """Delegate torchrun initialization to PhysicsNeMo; return group ownership.

    CPU launches hide CUDA, matching DistributedManager's device selection.
    initialize_env leaves task RNG seeding to the training loop.
    """
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    requested = int(os.environ.get("WORLD_SIZE", "1"))
    if requested <= 1 or dist.is_initialized():
        return False
    DistributedManager.initialize_env(timeout=timedelta(minutes=10))
    return True


def close(owned):
    if owned:
        DistributedManager.cleanup()


def unwrap(model):
    return model.module if isinstance(model, DistributedDataParallel) else model


def wrap(model, device):
    if world_size() == 1:
        return model
    device = torch.device(device)
    return DistributedDataParallel(
        model,
        device_ids=[device.index] if device.type == "cuda" else None,
        output_device=device.index if device.type == "cuda" else None,
        forward_sync_buffers=False,
        gradient_as_bucket_view=True,
    )


def gather(value):
    if world_size() == 1:
        return [value]
    values = [None] * world_size()
    dist.all_gather_object(values, value)
    return values


def primary_call(function):
    """Run shared I/O or unwrapped validation once; propagate errors to every rank."""
    if world_size() == 1:
        return function()
    result = [None]
    error = None
    if is_primary():
        try:
            result[0] = {"value": function(), "error": None}
        except Exception as caught:
            error = caught
            result[0] = {"error": f"{type(caught).__name__}: {caught}"}
    dist.broadcast_object_list(result, src=0)
    if result[0]["error"] is not None:
        if error is not None:
            raise error
        raise RuntimeError(f"Rank 0 operation failed: {result[0]['error']}")
    return result[0]["value"]


@contextmanager
def run_lock(output):
    """Hold the output directory itself exclusively, without creating lock files."""

    def acquire():
        directory = Path(output)
        directory.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(directory, os.O_RDONLY)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(descriptor)
            raise RuntimeError(f"Output is already in use: {directory}") from None
        return descriptor

    descriptor = primary_call(acquire)
    try:
        yield
    finally:
        # Never wait for peers while unwinding a rank-local failure.
        if is_primary():
            os.close(descriptor)


def rng_state(device):
    device = torch.device(device)
    return {
        "rng_python": random.getstate(),
        "rng_numpy": np.random.get_state(),
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": [torch.cuda.get_rng_state(device)]
        if device.type == "cuda" and torch.cuda.is_available()
        else [],
    }


def restore_rng(state, device):
    random.setstate(state["rng_python"])
    np.random.set_state(state["rng_numpy"])
    torch.set_rng_state(state["rng_torch"])
    device = torch.device(device)
    if device.type == "cuda" and state["rng_cuda"]:
        torch.cuda.set_rng_state(state["rng_cuda"][0], device)


def parameter_digest(model):
    """Small CPU copy at checkpoint boundaries verifies replicas are identical."""
    result = hashlib.sha256()
    for name, value in unwrap(model).state_dict().items():
        result.update(name.encode())
        raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        result.update(raw.numpy().tobytes())
    return result.hexdigest()
