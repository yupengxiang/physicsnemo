"""One case worker per requested GPU; test completes before valid starts."""

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path

from ..config import EvalConfig, validate
from ..data.sampling import split_cases
from ..data.source import HVISource, InvalidCaseData
from ..runtime.artifacts import digest, file_digest, provenance, write_json
from ..runtime.checkpoint import load_checkpoint
from ..runtime.distributed import run_lock
from .metrics import METRIC_PROTOCOL
from .results import completed_case, summarize_experiment, summarize_split

EXECUTION_VERSION = "hvi3d_full_graph_edge_batches_v2"


def select_cases(config, split, requested=None):
    index = (
        Path(config.evaluation_index)
        if split == "extra"
        else Path(config.data_root) / "dataset.h5"
    )
    with HVISource(index) as source:
        fingerprint = source.fingerprint()
        if split == "extra":
            with HVISource(Path(config.data_root) / "dataset.h5") as main:
                allowed = sorted(set(source.case_keys) - set(main.case_keys))
        else:
            allowed = split_cases(
                config.data_root, "train" if split == "background" else split
            )
    if split == "background" and requested is None:
        raise ValueError("Background requires its explicit frozen 118-case list")
    cases = allowed if requested is None else list(requested)
    if (
        not cases
        or not all(isinstance(case, str) for case in cases)
        or len(cases) != len(set(cases))
    ):
        raise ValueError("Case selection must be a nonempty unique string list")
    if not set(cases) <= set(allowed):
        raise ValueError(f"Requested cases do not belong to {split}")
    return index, [case for case in allowed if case in set(cases)], fingerprint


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
    with run_lock(output):
        run_path = output / "_records/run.json"
        if any(output.iterdir()) and not resume:
            raise FileExistsError("Use a new evaluation output or --resume")
        if resume and not run_path.exists():
            raise FileNotFoundError("--resume requires an existing evaluation run")
        selections = {}
        identities = {}
        for split in splits:
            index, keys, fingerprint = select_cases(config, split, cases)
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
                            [sys.executable, "-m", __name__, "--job", str(job_path)],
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


def run_worker(job):
    import torch

    from ..models.gns import ModelSpec, build_model
    from ..runtime.device import configure_device
    from ..task import HVI3DTask
    from .rollout import run_case

    config = validate(EvalConfig(**job["config"]))
    device = torch.device("cuda:0")
    output = Path(job["output"])
    device_record = configure_device(device, config.gpu_memory_limit_gib)
    write_json(
        output / f"_records/{job['split']}.device{job['rank']}.json", device_record
    )
    checkpoint = load_checkpoint(job["checkpoint"])
    model = build_model(ModelSpec(**checkpoint["model_spec"])).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    task = HVI3DTask(checkpoint["normalization"])
    progress = output / f"_records/{job['split']}.progress{job['rank']}.json"
    with HVISource(job["index"]) as source:
        for case in job["cases"]:
            failure = None
            try:
                run_case(
                    model,
                    task,
                    source,
                    case,
                    checkpoint["radius"],
                    config,
                    device,
                    output / job["split"],
                    job["identity"],
                    export=job["export"],
                    progress_path=progress,
                )
            except (
                torch.cuda.OutOfMemoryError,
                InvalidCaseData,
                FloatingPointError,
            ) as error:
                failure = {
                    "case_key": case,
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "identity": job["identity"],
                    "traceback": traceback.format_exc(),
                }
            except Exception as error:
                write_json(
                    output / job["split"] / case / "failure.json",
                    {
                        "case_key": case,
                        "error_type": type(error).__name__,
                        "error": str(error),
                        "identity": job["identity"],
                        "traceback": traceback.format_exc(),
                        "worker_fatal": True,
                    },
                )
                raise
            # Exiting the exception block releases the traceback and its GPU tensors.
            if failure is not None:
                write_json(output / job["split"] / case / "failure.json", failure)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Internal assigned-case worker")
    parser.add_argument("--job", required=True)
    run_worker(json.loads(Path(parser.parse_args().job).read_text()))
