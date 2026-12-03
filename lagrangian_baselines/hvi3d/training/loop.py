"""Equal-weight local samples, one DDP average, and committed-update recovery."""

import json
import math
import time
import traceback
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import torch

from ..config import validate
from ..data.sampling import training_window
from ..data.source import HVISource
from ..models.gns import ModelSpec, build_model
from ..runtime import distributed
from ..runtime.artifacts import (
    append_jsonl,
    digest,
    file_digest,
    provenance,
    write_json,
)
from ..runtime.checkpoint import (
    load_checkpoint,
    reconcile_log,
    restore_training,
    save_checkpoint,
)
from ..runtime.device import (
    configure_device,
    memory_peaks,
    seed_everything,
    synchronize,
)
from ..task import FIELD_NAMES, TASK_PROTOCOL, HVI3DTask
from .sample import forward_loss, prepare_sample
from .validation import (
    build_validation_bank,
    record_validation,
    restore_validation_history,
)


def learning_rate(config, update, world_size=1):
    peak = config.lr_reference * math.sqrt(
        world_size * config.accumulation_steps / config.lr_reference_batch
    )
    if update < config.warmup_updates:
        return peak * (update + 1) / config.warmup_updates
    progress = (update - config.warmup_updates) / (
        config.max_updates - config.warmup_updates
    )
    return peak * (
        config.min_lr_ratio
        + (1 - config.min_lr_ratio) * (1 + math.cos(math.pi * progress)) / 2
    )


def make_optimizer(model, config):
    return torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate(config, 0, distributed.world_size()),
        betas=config.adam_betas,
        eps=config.adam_eps,
        weight_decay=config.weight_decay,
        foreach=False,
    )


def train_update(
    model,
    optimizer,
    task,
    source,
    config,
    update,
    device,
    *,
    sample_keys=None,
    profile=False,
):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    rate = learning_rate(config, update, distributed.world_size())
    for group in optimizer.param_groups:
        group["lr"] = rate
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    synchronize(device)
    began = time.perf_counter()
    samples = []
    if sample_keys is None:
        sample_keys = []
        for offset in range(config.accumulation_steps):
            draw = distributed.sample_draw(update, config.accumulation_steps, offset)
            case, frame = training_window(config.data_root, config.seed, draw)
            sample_keys.append((case, frame, draw))
    if len(sample_keys) != config.accumulation_steps:
        raise ValueError(
            "An update requires exactly accumulation_steps samples per rank"
        )
    for offset, (case, frame, draw) in enumerate(sample_keys):
        sample_started = time.perf_counter()
        batch = prepare_sample(
            source, task, (case, frame, draw), config, device, profile=profile
        )
        # DDP's no_sync must enclose forward as well as backward.
        sync = (
            model.no_sync()
            if distributed.world_size() > 1 and offset + 1 < config.accumulation_steps
            else nullcontext()
        )
        with sync:
            forward_started = time.perf_counter()
            loss, terms = forward_loss(model, batch)
            if profile:
                synchronize(device)
            forward_seconds = time.perf_counter() - forward_started
            backward_started = time.perf_counter()
            (loss / config.accumulation_steps).backward()
            synchronize(device)
        samples.append(
            {
                **batch.metadata,
                "rank": distributed.rank(),
                "loss": float(loss.detach()),
                "field_losses": dict(
                    zip(FIELD_NAMES, [float(term.detach()) for term in terms])
                ),
                **(
                    {
                        "forward_seconds": forward_seconds,
                        "backward_seconds": time.perf_counter() - backward_started,
                    }
                    if profile
                    else {}
                ),
                "total_seconds": time.perf_counter() - sample_started,
            }
        )
        del batch, loss, terms
    optimizer_started = time.perf_counter()
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), config.clip_grad_norm, error_if_nonfinite=True
    )
    optimizer.step()
    synchronize(device)
    local = {
        "rank": distributed.rank(),
        "samples": samples,
        "grad_norm": float(norm),
        "optimizer_seconds": time.perf_counter() - optimizer_started,
        "total_seconds": time.perf_counter() - began,
        **memory_peaks(device),
    }
    reports = distributed.gather(local)
    all_samples = [sample for report in reports for sample in report["samples"]]
    return {
        "update": update + 1,
        "learning_rate": rate,
        "effective_batch": len(all_samples),
        "logical_samples": len(all_samples),
        "supervised_particles": sum(
            sample["supervised_nodes"] for sample in all_samples
        ),
        "loss": sum(sample["loss"] for sample in all_samples) / len(all_samples),
        "field_losses": {
            name: sum(sample["field_losses"][name] for sample in all_samples)
            / len(all_samples)
            for name in FIELD_NAMES
        },
        "grad_norm": max(report["grad_norm"] for report in reports),
        "total_seconds": max(report["total_seconds"] for report in reports),
        "samples": all_samples,
        "ranks": [
            {key: value for key, value in report.items() if key != "samples"}
            for report in reports
        ],
    }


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
    if end <= start:
        raise ValueError("stop_after must exceed the committed update")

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
        if bank is not None:
            if distributed.primary_call(lambda: not (output / "last.pt").exists()):
                save(start)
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
                progress.update(phase="validation", update=start)
                best = validate_at(start)
        for update in range(start, end):
            progress.update(phase="training", update=update + 1)
            write_json(output / f"progress.rank{distributed.rank()}.json", progress)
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
                progress.update(phase="validation")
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
    return result
