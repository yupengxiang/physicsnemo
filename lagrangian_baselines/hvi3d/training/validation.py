"""Frozen Valid patches for inexpensive one-step training diagnostics.

These metrics average a fixed set of local cores, each with the complete model
receptive field. They are not full-field rollout metrics. Sampling and execution
reuse the training implementation; only the split, draws and gradient mode differ.
"""

import json
import math
import random
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from ..data.sampling import split_cases
from ..runtime.artifacts import digest, write_json
from ..runtime.checkpoint import load_checkpoint, reconcile_log
from ..task import FIELD_NAMES
from .sample import forward_loss, prepare_sample

VALIDATION_PROTOCOL = "hvi_fixed_valid_local_core_one_step_v1"
VALIDATION_SEED_OFFSET = 1_000_003


def _sampling_identity(config):
    return {
        key: getattr(config, key)
        for key in (
            "seed",
            "core_target_size",
            "grid_cell_size",
            "processor_steps",
            "radius",
        )
    }


def build_validation_bank(source, config):
    """Choose fixed case/frame/core draws without touching training RNG state.

    Cases are shuffled once per pass through the published Valid list. Thus the
    first pass covers distinct cases; a bank larger than the split revisits cases
    with new frame/core draws. Frame selection is uniform over valid t -> t+1
    pairs, and all selected cores are deterministic under the recorded config.
    """
    count = config.validation_samples
    train_cases = split_cases(config.data_root, "train")
    valid_cases = split_cases(config.data_root, "valid")
    overlap = set(train_cases).intersection(valid_cases)
    if overlap:
        raise ValueError(f"Train and Valid cases overlap: {sorted(overlap)}")
    missing = set(valid_cases).difference(source.case_keys)
    if missing:
        raise ValueError(f"Valid cases missing from source: {sorted(missing)}")

    seed = int(config.seed) + VALIDATION_SEED_OFFSET
    generator = random.Random(seed)
    samples = []
    frame_counts = {}
    while len(samples) < count:
        order = list(valid_cases)
        generator.shuffle(order)
        for case_key in order[: count - len(samples)]:
            if case_key not in frame_counts:
                frame_counts[case_key] = int(source.n_frames(case_key))
            pairs = frame_counts[case_key] - 1
            if pairs < 1:
                raise ValueError(f"Valid case {case_key} has no one-step frame pair")
            samples.append(
                {
                    "case_key": case_key,
                    "frame": generator.randrange(pairs),
                    "draw": VALIDATION_SEED_OFFSET + len(samples),
                }
            )
    bank = {
        "protocol": VALIDATION_PROTOCOL,
        "split": "valid",
        "scope": "fixed_local_core_one_step_not_full_field_or_rollout",
        "selection": "shuffled_case_passes_uniform_frame_uniform_anchor_core",
        "seed": seed,
        "train_cases_digest": digest(train_cases),
        "valid_cases_digest": digest(valid_cases),
        "sampling": _sampling_identity(config),
        "sample_count": int(count),
        "frame_counts": frame_counts,
        "samples": samples,
    }
    return {**bank, "digest": digest(bank)}


@contextmanager
def _evaluation_state(model, device):
    """Restore modes and all RNG streams even when a validation sample fails."""
    modes = [(module, module.training) for module in model.modules()]
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    device = torch.device(device)
    cuda_devices = (
        [torch.cuda.current_device() if device.index is None else device.index]
        if device.type == "cuda"
        else []
    )
    try:
        with torch.random.fork_rng(devices=cuda_devices), torch.no_grad():
            model.eval()
            yield
    finally:
        for module, training in modes:
            module.training = training
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def run_validation(model, task, source, config, bank, device):
    """Evaluate every frozen patch or raise; never silently omit a failed patch."""
    content = {key: value for key, value in bank.items() if key != "digest"}
    if bank.get("digest") != digest(content):
        raise ValueError("Validation bank digest does not match its content")
    if bank.get("protocol") != VALIDATION_PROTOCOL or bank.get("split") != "valid":
        raise ValueError("Unsupported validation bank protocol or split")
    if bank.get("sampling") != _sampling_identity(config):
        raise ValueError("Validation bank sampling differs from current config")
    samples = bank.get("samples", [])
    if not samples or len(samples) != bank.get("sample_count"):
        raise ValueError("Validation bank must contain its complete sample list")

    started = time.perf_counter()
    records = []
    with _evaluation_state(model, device):
        for sample in samples:
            batch = prepare_sample(
                source,
                task,
                (sample["case_key"], sample["frame"], sample["draw"]),
                config,
                device,
            )
            loss, terms = forward_loss(model, batch)
            record = {
                **batch.metadata,
                "loss": float(loss),
                "field_losses": dict(zip(FIELD_NAMES, [float(term) for term in terms])),
            }
            del batch, loss, terms
            records.append(record)
    return {
        "protocol": VALIDATION_PROTOCOL,
        "bank_digest": bank["digest"],
        "split": "valid",
        "scope": bank["scope"],
        "aggregation": "mean_over_fixed_local_samples",
        "sample_count": len(records),
        "supervised_particles": sum(record["supervised_nodes"] for record in records),
        "loss": sum(record["loss"] for record in records) / len(records),
        "field_losses": {
            name: sum(record["field_losses"][name] for record in records) / len(records)
            for name in FIELD_NAMES
        },
        "total_seconds": time.perf_counter() - started,
        "samples": records,
    }


def _copy_checkpoint(source, destination):
    """Publish a complete checkpoint without reserializing its optimizer state."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    shutil.copyfile(source, temporary)
    temporary.replace(destination)


def _best_generation(update):
    return Path("best_checkpoints") / f"update_{update:08d}.pt"


def _publish_best(output, record):
    generation = _best_generation(record["update"])
    _copy_checkpoint(output / generation, output / "best.pt")
    best = {
        key: record[key]
        for key in (
            "update",
            "loss",
            "field_losses",
            "bank_digest",
            "scope",
            "aggregation",
        )
    }
    best["checkpoint"] = str(output / "best.pt")
    best["generation"] = str(generation)
    write_json(output / "best.json", best)
    return best


def restore_validation_history(output, source_output, update, identity, bank):
    """Recover committed scores and their immutable best checkpoint generation."""
    path = output / "validation.jsonl"
    if source_output != output and not path.exists():
        source_log = source_output / path.name
        if source_log.exists():
            shutil.copyfile(source_log, path)
    reconcile_log(path, update)
    records = (
        [json.loads(line) for line in path.read_text().splitlines()]
        if path.exists()
        else []
    )
    previous = -1
    for record in records:
        if (
            record["bank_digest"] != bank["digest"]
            or not isinstance(record["update"], int)
            or not previous < record["update"] <= update
            or not math.isfinite(record["loss"])
        ):
            raise ValueError(
                "Validation history differs from its committed bank or updates"
            )
        previous = record["update"]
    if not records:
        # A crash can leave best publication newer than the surviving score log.
        # Preserve it as evidence, but never let it participate in selection.
        for name in ("best.pt", "best.json"):
            stale = output / name
            if stale.exists():
                stale.replace(output / f"{name}.uncommitted.{time.time_ns()}")
        return records, None
    best = min(records, key=lambda record: record["loss"])
    generation = _best_generation(best["update"])
    destination = output / generation
    if source_output != output and not destination.exists():
        _copy_checkpoint(source_output / generation, destination)
    saved = load_checkpoint(destination, training=True)
    if (
        saved["completed_update"] != best["update"]
        or saved["training"]["identity"] != identity
    ):
        raise ValueError("Best validation checkpoint differs from its committed score")
    return records, _publish_best(output, best)


def record_validation(model, task, source, config, bank, output, update, best, device):
    record = run_validation(model, task, source, config, bank, device)
    record["update"] = update
    improved = best is None or record["loss"] < best["loss"]
    if improved:
        # last.pt is already committed at this exact update. Keep immutable best
        # generations so crash recovery can roll back a future best publication.
        _copy_checkpoint(output / "last.pt", output / _best_generation(update))
    with (output / "validation.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps(record, allow_nan=False) + "\n")
        log.flush()
    if improved:
        best = _publish_best(output, record)
    write_json(
        output / "progress.json",
        {"stage": "validation_complete", "update": update, "loss": record["loss"]},
    )
    print(
        json.dumps(
            {
                "stage": "validation",
                **{key: value for key, value in record.items() if key != "samples"},
            },
            allow_nan=False,
        ),
        flush=True,
    )
    return best
