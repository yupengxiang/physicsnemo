"""One checkpoint format, atomic commits, and exact current-format training resume."""

import json
import time
from dataclasses import asdict
from pathlib import Path

import torch

from .models.gns import ModelSpec
from .runtime import distributed
from .task import TASK_PROTOCOL

FORMAT = "hvi3d_checkpoint_v2"
GRAPH_PROTOCOL = "strict_radius_fp64_all_incoming_edges_v1"


def weights_payload(model, task, spec, radius, completed_update, provenance):
    return {
        "format": FORMAT,
        "task_protocol": TASK_PROTOCOL,
        "graph_protocol": GRAPH_PROTOCOL,
        "model_spec": asdict(spec),
        "model": distributed.unwrap(model).state_dict(),
        "normalization": task.metadata,
        "radius": radius,
        "completed_update": completed_update,
        "provenance": provenance,
        "training": None,
    }


def atomic_save(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def save_checkpoint(
    path,
    model,
    optimizer,
    task,
    config,
    completed_update,
    identity,
    exposure,
    bank,
    best,
    provenance,
    device,
):
    states = distributed.gather(distributed.rng_state(device))
    hashes = distributed.gather(distributed.parameter_digest(model))
    if len(set(hashes)) != 1:
        raise RuntimeError("DDP replicas diverged at checkpoint commit")

    def publish():
        payload = weights_payload(
            model,
            task,
            ModelSpec.from_config(config),
            config.radius,
            completed_update,
            provenance,
        )
        payload["training"] = {
            "optimizer": optimizer.state_dict(),
            "config": asdict(config),
            "identity": identity,
            "world_size": distributed.world_size(),
            "rank_rng": states,
            "exposure": exposure,
            "validation_bank": bank,
            "best_validation": best,
        }
        atomic_save(path, payload)

    distributed.primary_call(publish)


def load_checkpoint(path, *, training=False):
    # This command consumes the user's trusted local task artifacts (RNG tuples included).
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload["format"] != FORMAT:
        raise ValueError(f"Requires {FORMAT}; convert historical weights offline")
    if (
        payload["task_protocol"] != TASK_PROTOCOL
        or payload["graph_protocol"] != GRAPH_PROTOCOL
    ):
        raise ValueError("Checkpoint task or graph protocol mismatch")
    if training and payload["training"] is None:
        raise ValueError("Weights-only artifacts cannot resume training")
    return payload


def restore_training(payload, model, optimizer, identity, device):
    state = payload["training"]
    if (
        state is None
        or state["identity"] != identity
        or state["world_size"] != distributed.world_size()
    ):
        raise ValueError(
            "Resume requires matching configuration, data, normalization and world size"
        )
    distributed.unwrap(model).load_state_dict(payload["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    distributed.restore_rng(state["rank_rng"][distributed.rank()], device)


def reconcile_log(path, completed_update):
    """Archive torn or future log records; last.pt defines the commit boundary."""
    path = Path(path)
    if not path.exists():
        return
    original = path.read_text()
    kept = []
    for line in original.splitlines(keepends=True):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            break
        if record["update"] > completed_update:
            break
        kept.append(line)
    committed = "".join(kept)
    if committed != original:
        path.with_name(f"{path.stem}.uncommitted.{time.time_ns()}.jsonl").write_text(
            original
        )
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(committed)
        temporary.replace(path)
