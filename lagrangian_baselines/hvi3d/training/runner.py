"""Training lifecycle, validation, and committed-update recovery."""

import json
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import torch

from ..checkpoint import (
    load_checkpoint,
    reconcile_log,
    restore_training,
    save_checkpoint,
)
from ..config import validate
from ..data.hdf5 import HVISource
from ..models.gns import ModelSpec, build_model
from ..runtime import distributed
from ..runtime.device import configure_device, seed_everything
from ..runtime.files import append_jsonl, digest, file_digest, write_json
from ..runtime.provenance import provenance
from ..task import TASK_PROTOCOL, HVI3DTask
from .step import make_optimizer, train_update
from .validation import (
    build_validation_bank,
    record_validation,
    restore_validation_history,
)


def run_train(config, output_dir, *, device="cuda:0", resume=None, stop_after=None):
    validate(config)
    device = torch.device(device)
    owned = distributed.initialize(device)
    try:
        with (
            distributed.run_lock(output_dir),
            HVISource(Path(config.data_root) / "dataset.h5") as source,
        ):
            return _run_train(
                config, Path(output_dir).resolve(), source, device, resume, stop_after
            )
    finally:
        distributed.close(owned)


def _run_train(config, output, source, device, resume, stop_after):
    def check_output():
        if resume:
            if any(output.iterdir()) and Path(resume).resolve() != output / "last.pt":
                raise FileExistsError("Existing run must resume from its own last.pt")
        elif any(output.iterdir()):
            raise FileExistsError("Use a fresh output directory or explicitly resume")

    distributed.primary_call(check_output)
    device_record = configure_device(device, config.gpu_memory_limit_gib)
    seed_everything(config.seed)
    task = HVI3DTask(config.normalization_path)
    model = build_model(ModelSpec.from_config(config), config.checkpoint_segments).to(
        device
    )
    optimizer = make_optimizer(model, config)
    bank = build_validation_bank(source, config) if config.validation_every else None
    identity = {
        "task_protocol": TASK_PROTOCOL,
        "config": digest(asdict(config)),
        "normalization": digest(task.metadata),
        "data": source.fingerprint(),
        "train_split": file_digest(Path(config.data_root) / "train.json"),
        "world_size": distributed.world_size(),
        "validation_bank": bank["digest"] if bank else None,
    }
    launch = provenance()
    start = 0
    exposure = {"logical_samples": 0, "supervised_particles": 0}
    if resume:
        saved = load_checkpoint(resume, training=True)
        restore_training(saved, model, optimizer, identity, device)
        start = saved["completed_update"]
        exposure = saved["training"]["exposure"].copy()
    end = (
        config.max_updates
        if stop_after is None
        else min(config.max_updates, stop_after)
    )
    if end < start or (not resume and end == start):
        raise ValueError(
            "Training target must advance a new run or reach the resumed update"
        )

    def prepare_output():
        reconcile_log(output / "updates.jsonl", start)
        if (output / "result.json").exists():
            (output / "result.json").replace(
                output / f"result.before_resume_{time.time_ns()}.json"
            )
        write_json(output / "configuration.json", asdict(config))
        write_json(output / "normalization.json", task.metadata)
        write_json(output / "identity.json", identity)
        write_json(output / f"provenance_from_update_{start:08d}.json", launch)
        if bank is not None:
            write_json(output / "validation_bank.json", bank)

    distributed.primary_call(prepare_output)
    write_json(output / f"device.rank{distributed.rank()}.json", device_record)
    model = distributed.wrap(model, device)
    best = None
    committed = completed = start
    progress = {"phase": "initialization", "update": start, "rank": distributed.rank()}

    def set_progress(phase, update):
        progress.update(phase=phase, update=update)
        write_json(output / f"progress.rank{distributed.rank()}.json", progress)

    def save(update):
        save_checkpoint(
            output / "last.pt",
            model,
            optimizer,
            task,
            config,
            update,
            identity,
            exposure,
            bank,
            best,
            launch,
            device,
        )

    def validate_at(update):
        set_progress("validation", update)
        return distributed.primary_call(
            lambda: record_validation(
                distributed.unwrap(model),
                task,
                source,
                config,
                bank,
                output,
                update,
                best,
                device,
            )
        )

    try:
        set_progress("initialization", start)
        if (resume or bank is not None) and distributed.primary_call(
            lambda: not (output / "last.pt").exists()
        ):
            save(start)
        if bank is not None:
            history, best = distributed.primary_call(
                lambda: restore_validation_history(
                    output,
                    Path(resume).resolve().parent if resume else output,
                    start,
                    identity,
                    bank,
                )
            )
            if not history or history[-1]["update"] != start:
                best = validate_at(start)
        for update in range(start, end):
            set_progress("training", update + 1)
            record = train_update(
                model, optimizer, task, source, config, update, device
            )
            completed = update + 1
            exposure["logical_samples"] += record["logical_samples"]
            exposure["supervised_particles"] += record["supervised_particles"]
            record["cumulative_exposure"] = exposure.copy()

            def publish():
                append_jsonl(output / "updates.jsonl", record)
                print(
                    json.dumps(
                        {
                            key: value
                            for key, value in record.items()
                            if key not in ("samples", "ranks")
                        }
                    ),
                    flush=True,
                )

            distributed.primary_call(publish)
            validate_now = bank is not None and (
                completed % config.validation_every == 0 or completed == end
            )
            if completed % config.save_every == 0 or completed == end or validate_now:
                save(completed)
                committed = completed
            if validate_now:
                best = validate_at(completed)
    except Exception as error:
        write_json(
            output / f"failure.rank{distributed.rank()}.json",
            {
                **progress,
                "error_type": type(error).__name__,
                "error": str(error),
                "last_completed_update": completed,
                "last_checkpoint_update": committed,
                "traceback": traceback.format_exc(),
            },
        )
        raise
    result = {
        "status": "complete",
        "updates": end,
        "production_training_complete": end == config.max_updates,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "checkpoint": str(output / "last.pt"),
        "world_size": distributed.world_size(),
        "effective_batch": distributed.world_size() * config.accumulation_steps,
        "exposure": exposure,
        "best_validation": best,
    }
    distributed.primary_call(lambda: write_json(output / "result.json", result))
    set_progress("complete", end)
    return result
