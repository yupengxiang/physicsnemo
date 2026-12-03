"""Explicit GPU selection, precision, and process memory limits."""

import csv
import io
import os
import subprocess
import time

import psutil


def gpu_inventory():
    def query(arguments):
        result = subprocess.run(  # noqa: S603 -- fixed executable/queries, no shell
            ["nvidia-smi", *arguments, "--format=csv,noheader,nounits"],  # noqa: S607
            check=True,
            capture_output=True,
            text=True,
        )
        return list(csv.reader(io.StringIO(result.stdout), skipinitialspace=True))

    devices = query(["--query-gpu=index,uuid,memory.total,memory.used,utilization.gpu"])
    processes = query(["--query-compute-apps=gpu_uuid,pid,used_gpu_memory"])
    return [
        {
            "index": int(row[0]),
            "uuid": row[1],
            "total_mib": int(row[2]),
            "used_mib": int(row[3]),
            "utilization": int(row[4]),
            "pids": [int(p[1]) for p in processes if p[0] == row[1]],
        }
        for row in devices
    ]


def process_tree_rss(pid):
    try:
        parent = psutil.Process(pid)
        processes = [parent, *parent.children(recursive=True)]
    except psutil.NoSuchProcess:
        return 0
    total = 0
    for process in processes:
        try:
            total += process.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return total


def check_cpu_budget(gib):
    rss = process_tree_rss(os.getpid())
    if rss > gib * 1024**3:
        raise MemoryError(f"Own process tree exceeded CPU budget {gib} GiB")
    return rss


def wait_for_idle_gpus(requested, timeout=0, poll_seconds=10):
    """Select every explicitly requested device together, preserving rank order."""
    if not requested:
        raise ValueError("Specify at least one physical GPU")
    started = time.monotonic()
    while True:
        inventory = gpu_inventory()
        selected = []
        for identifier in requested:
            matches = [
                gpu
                for gpu in inventory
                if str(identifier) in (str(gpu["index"]), gpu["uuid"])
            ]
            if len(matches) != 1:
                raise ValueError(f"Unknown GPU: {identifier}")
            selected.append(matches[0])
        if len({gpu["uuid"] for gpu in selected}) != len(selected):
            raise ValueError("Each requested GPU must be distinct")
        busy = [
            gpu["index"]
            for gpu in selected
            if gpu["pids"] or gpu["used_mib"] >= 1024 or gpu["utilization"] >= 5
        ]
        if not busy:
            return selected
        remaining = timeout - (time.monotonic() - started)
        if remaining <= 0:
            raise RuntimeError(f"Requested GPUs are busy: {busy}")
        time.sleep(min(poll_seconds, remaining))


def configure_device(device, gpu_memory_limit_gib):
    import torch

    device = torch.device(device)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    if device.type != "cuda":
        return {"device": str(device), "allocator_limit_gib": None}
    torch.cuda.set_device(device)
    total = torch.cuda.get_device_properties(device).total_memory
    fraction = min(gpu_memory_limit_gib * 1024**3 / total, 0.95)
    torch.cuda.set_per_process_memory_fraction(fraction, device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return {
        "device": str(device),
        "name": torch.cuda.get_device_name(device),
        "allocator_limit_gib": total * fraction / 1024**3,
    }


def synchronize(device):
    import torch

    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def autocast(device, precision):
    from contextlib import nullcontext

    import torch

    return (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if torch.device(device).type == "cuda" and precision == "bf16"
        else nullcontext()
    )


def seed_everything(seed):
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def memory_peaks(device):
    import torch

    return (
        {
            "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
            "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 1024**3,
        }
        if torch.device(device).type == "cuda"
        else {}
    )
