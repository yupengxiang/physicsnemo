"""Two user commands; choose physical devices before importing the model."""

import argparse
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

from . import TASK_ROOT
from .config import EvalConfig, TrainConfig, load_config, validate


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="HVI3D local-core GNS training and full-graph evaluation"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument(
            "--config",
            type=Path,
            default=TASK_ROOT
            / "configs"
            / ("gns_train.yaml" if name == "train" else "gns_eval.yaml"),
        )
        command.add_argument("--output-dir", type=Path, required=True)
        command.add_argument(
            "--gpus", nargs="+", required=True, help="Physical GPU indices or UUIDs"
        )
        command.add_argument("--wait-gpu", type=int, default=0)
        if name == "train":
            command.add_argument("--resume", type=Path)
            command.add_argument("--stop-after", type=int)
        else:
            command.add_argument("--checkpoint", type=Path, required=True)
            command.add_argument(
                "--splits",
                nargs="+",
                choices=("train", "valid", "test", "extra", "background"),
                default=["test", "valid"],
            )
            command.add_argument("--resume", action="store_true")
            command.add_argument("--export-trajectories", action="store_true")
            selection = command.add_mutually_exclusive_group()
            selection.add_argument("--case", nargs="+")
            selection.add_argument("--case-file", type=Path)
            command.add_argument("--rollout-steps", type=int)
    args = parser.parse_args(argv)
    if args.wait_gpu < 0:
        parser.error("--wait-gpu must be nonnegative")
    config = load_config(
        TrainConfig if args.command == "train" else EvalConfig, args.config
    )
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    if args.command == "train" and "LOCAL_RANK" in os.environ:
        from .training.runner import run_train

        run_train(
            config,
            args.output_dir,
            device=f"cuda:{os.environ['LOCAL_RANK']}",
            resume=args.resume,
            stop_after=args.stop_after,
        )
        return 0
    from .runtime.device import wait_for_idle_gpus

    devices = wait_for_idle_gpus(args.gpus, args.wait_gpu)
    if args.command == "train":
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ",".join(device["uuid"] for device in devices)
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={len(devices)}",
            "--module",
            "lagrangian_baselines.hvi3d",
            *(sys.argv[1:] if argv is None else argv),
        ]
        return subprocess.run(command, env=env, check=False).returncode  # noqa: S603
    if args.rollout_steps is not None:
        config = validate(replace(config, rollout_steps=args.rollout_steps))
    cases = json.loads(args.case_file.read_text()) if args.case_file else args.case
    from .evaluation.runner import run_evaluate

    result = run_evaluate(
        config,
        args.checkpoint,
        args.output_dir,
        devices,
        splits=args.splits,
        cases=cases,
        resume=args.resume,
        export=args.export_trajectories,
    )
    return 0 if result["status"] == "complete" else 1
