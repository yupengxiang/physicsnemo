"""Coordinate case selection, GPU workers, resumable results, and summaries."""

import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

from ..checkpoint import load_checkpoint
from ..config import validate
from ..data.splits import select_evaluation_cases
from ..runtime.files import digest, directory_lock, file_digest, write_json
from ..runtime.provenance import provenance
from .metrics import METRIC_PROTOCOL
from .results import completed_case, summarize_experiment, summarize_split

EXECUTION_VERSION = "hvi3d_full_graph_edge_batches_v2"


def run_evaluate(
    config,
    checkpoint_path,
    output_dir,
    devices,
    *,
    splits=("test", "valid"),
    cases=None,
    resume=False,
    export=False,
):
    validate(config)
    if len(splits) != len(set(splits)) or not splits:
        raise ValueError("Specify distinct splits")
    if cases is not None and len(splits) != 1:
        raise ValueError("Explicit cases require one split")
    output = Path(output_dir).resolve()
    checkpoint_path = Path(checkpoint_path).resolve()
    checkpoint = load_checkpoint(checkpoint_path)
    checkpoint_sha = file_digest(checkpoint_path)
    with directory_lock(output):
        run_path = output / "_records/run.json"
        if any(output.iterdir()) and not resume:
            raise FileExistsError("Use a new evaluation output or --resume")
        if resume and not run_path.exists():
            raise FileNotFoundError("--resume requires an existing evaluation run")
        selections = {}
        identities = {}
        for split in splits:
            index, keys, fingerprint = select_evaluation_cases(
                config.data_root, config.evaluation_index, split, cases
            )
            selections[split] = {"index": str(index), "cases": keys}
            identities[split] = {
                "task_protocol": checkpoint["task_protocol"],
                "graph_protocol": checkpoint["graph_protocol"],
                "metrics": METRIC_PROTOCOL,
                "checkpoint_sha256": checkpoint_sha,
                "normalization": digest(checkpoint["normalization"]),
                "data": fingerprint,
                "radius": checkpoint["radius"],
                "model_spec": checkpoint["model_spec"],
                "rollout_steps": config.rollout_steps,
                "precision": config.precision,
                "edge_batch_size": config.edge_batch_size,
                "query_chunk_size": config.query_chunk_size,
                "execution_version": EXECUTION_VERSION,
            }
        run = {
            "checkpoint": str(checkpoint_path),
            "checkpoint_update": checkpoint["completed_update"],
            "parameters": sum(value.numel() for value in checkpoint["model"].values()),
            "configuration": asdict(config),
            "splits": list(splits),
            "selections": selections,
            "identities": identities,
            "export_trajectories": export,
            "devices": devices,
            "provenance": provenance(),
        }
        if resume:
            previous = json.loads(run_path.read_text())
            if (
                previous["identities"] != identities
                or previous["selections"] != selections
            ):
                raise ValueError(
                    "Resume identity or requested case set differs from the existing run"
                )
            write_json(
                output / f"_records/run.before_resume.{time.time_ns()}.json", previous
            )
        write_json(run_path, run)
        summaries = {}
        for split in splits:
            keys = selections[split]["cases"]
            pending = [
                case
                for case in keys
                if completed_case(output / split, case, identities[split], export)
                is None
            ]
            processes = []
            errors = []
            try:
                for rank, device in enumerate(devices):
                    assigned = pending[rank :: len(devices)]
                    if not assigned:
                        continue
                    job_path = output / f"_records/{split}.worker{rank}.json"
                    job = {
                        "config": asdict(config),
                        "checkpoint": str(checkpoint_path),
                        "output": str(output),
                        "split": split,
                        "index": selections[split]["index"],
                        "cases": assigned,
                        "identity": identities[split],
                        "export": export,
                        "rank": rank,
                    }
                    write_json(job_path, job)
                    env = os.environ.copy()
                    env["CUDA_VISIBLE_DEVICES"] = device["uuid"]
                    env.setdefault("OMP_NUM_THREADS", "4")
                    env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
                    log_path = (
                        output / f"_records/{split}.worker{rank}.{time.time_ns()}.log"
                    )
                    with log_path.open("w") as log:
                        process = subprocess.Popen(  # noqa: S603 -- fixed internal worker, explicit argv and GPU environment
                            [
                                sys.executable,
                                "-m",
                                "lagrangian_baselines.hvi3d.evaluation.worker",
                                "--job",
                                str(job_path),
                            ],
                            env=env,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                        )  # noqa: S603
                        processes.append((process, rank, log_path))
                for process, rank, log_path in processes:
                    code = process.wait()
                    if code:
                        errors.append(
                            {"rank": rank, "exit_code": code, "log": str(log_path)}
                        )
            finally:
                for process, _, _ in processes:
                    if process.poll() is None:
                        process.terminate()
                        process.wait()
            summaries[split] = summarize_split(
                output,
                split,
                keys,
                identities[split],
                export=export,
                worker_errors=errors,
                skipped_cases=[case for case in keys if case not in pending],
            )
            result = summarize_experiment(output, summaries, run)
        return result
