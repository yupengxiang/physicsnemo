"""Equal-weight local samples and one committed optimizer update."""

import math
import time
from contextlib import nullcontext

import torch

from ..runtime import distributed
from ..runtime.device import memory_peaks, synchronize
from ..schema import FIELD_NAMES
from .sample import forward_loss, prepare_sample
from .windows import training_window


def sample_draw(update, local_samples, offset=0):
    """Disjoint, reproducible global draws, ordered by update then rank."""
    return (
        update * local_samples * distributed.world_size()
        + offset * distributed.world_size()
        + distributed.rank()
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
            draw = sample_draw(update, config.accumulation_steps, offset)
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
