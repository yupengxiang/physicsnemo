"""Fixed-input update measurement using the production preparation and trainer."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

from .. import TASK_ROOT
from ..config import TrainConfig, load_config
from ..runtime.device import wait_for_idle_gpus


def run(args):
    """Measure updates inside the selected torchrun worker."""
    import torch

    from ..checkpoint import load_checkpoint
    from ..data.hdf5 import HVISource
    from ..models.gns import ModelSpec, build_model
    from ..runtime import distributed
    from ..runtime.device import configure_device, seed_everything, synchronize
    from ..runtime.files import write_json
    from ..runtime.provenance import provenance
    from ..task import HVI3DTask
    from ..training.step import make_optimizer, train_update

    config = load_config(TrainConfig, args.config)
    device = torch.device(f"cuda:{os.environ['LOCAL_RANK']}")
    owned = distributed.initialize(device)
    try:
        device_info = configure_device(device, config.gpu_memory_limit_gib)
        seed_everything(config.seed)
        checkpoint = load_checkpoint(args.checkpoint) if args.checkpoint else None
        model = build_model(
            ModelSpec.from_config(config), config.checkpoint_segments
        ).to(device)
        if checkpoint is not None:
            model.load_state_dict(checkpoint["model"], strict=True)
        task = HVI3DTask(
            checkpoint["normalization"] if checkpoint else config.normalization_path
        )
        optimizer = make_optimizer(model, config)
        model = distributed.wrap(model, device)
        keys = [
            (
                args.case,
                args.frame,
                args.draw + offset * distributed.world_size() + distributed.rank(),
            )
            for offset in range(config.accumulation_steps)
        ]
        with HVISource(Path(config.data_root) / "dataset.h5") as source:
            records = []
            for update in range(args.warmup + args.iterations):
                synchronize(device)
                started = time.perf_counter()
                record = train_update(
                    model,
                    optimizer,
                    task,
                    source,
                    config,
                    update,
                    device,
                    sample_keys=keys,
                    profile=args.profile,
                )
                synchronize(device)
                elapsed = time.perf_counter() - started
                # Include DDP reporting and optimizer cleanup in the measured call.
                # This diagnostic collective happens outside the measured interval.
                record["end_to_end_seconds"] = max(distributed.gather(elapsed))
                records.append(record)
        if distributed.is_primary():
            measured = records[args.warmup :]
            durations = sorted(record["end_to_end_seconds"] for record in measured)
            report = {
                "case_key": args.case,
                "frame": args.frame,
                "sample_keys_rank0": keys,
                "warmup": args.warmup,
                "iterations": args.iterations,
                "profile": args.profile,
                "world_size": distributed.world_size(),
                "device": device_info,
                "provenance": provenance(),
                "timing_scope": "complete_train_update_including_reporting",
                "cold_update_seconds": records[0]["end_to_end_seconds"],
                "p50_seconds": median(durations),
                "p95_seconds": durations[
                    min(len(durations) - 1, int(0.95 * len(durations)))
                ],
                "updates": records,
            }
            write_json(args.output, report)
            print(
                json.dumps(
                    {
                        key: value
                        for key, value in report.items()
                        if key not in ("updates", "provenance")
                    }
                ),
                flush=True,
            )
        return 0
    finally:
        distributed.close(owned)


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=TASK_ROOT / "configs/gns_train.yaml"
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", nargs="+", required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--frame", type=int, required=True)
    parser.add_argument("--draw", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--profile", action="store_true")
    arguments = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(arguments)
    if args.warmup < 0 or args.iterations < 1:
        parser.error("warmup must be nonnegative; iterations must be positive")
    if "LOCAL_RANK" in os.environ:
        return run(args)
    devices = wait_for_idle_gpus(args.gpus)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ",".join(device["uuid"] for device in devices)
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={len(devices)}",
        "--module",
        "lagrangian_baselines.hvi3d.diagnostics",
        "benchmark",
        *arguments,
    ]
    return subprocess.run(command, env=env, check=False).returncode  # noqa: S603
