"""Two explicit run configurations; scientific evaluation settings live in weights."""

import math
from dataclasses import dataclass, fields
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class TrainConfig:
    data_root: str
    normalization_path: str
    precision: str = "bf16"
    processor_width: int = 128
    encoder_width: int = 256
    decoder_width: int = 256
    processor_steps: int = 10
    radius: float = 0.0004
    core_target_size: int = 16384
    grid_cell_size: float = 0.006
    query_chunk_size: int = 2_000_000
    checkpoint_segments: int = 5
    seed: int = 42
    accumulation_steps: int = 1
    max_updates: int = 120000
    warmup_updates: int = 5000
    min_lr_ratio: float = 0.1
    lr_reference: float = 0.001
    lr_reference_batch: int = 32
    weight_decay: float = 0.0001
    adam_betas: tuple = (0.9, 0.95)
    adam_eps: float = 1e-8
    clip_grad_norm: float = 1.0
    save_every: int = 1000
    validation_every: int = 1000
    validation_samples: int = 12
    gpu_memory_limit_gib: float = 120
    cpu_memory_limit_gib: float = 96


@dataclass(frozen=True)
class EvalConfig:
    data_root: str
    evaluation_index: str
    precision: str = "bf16"
    query_chunk_size: int = 2_000_000
    edge_batch_size: int = 1_000_000
    rollout_steps: int = 36
    gpu_memory_limit_gib: float = 133
    cpu_memory_limit_gib: float = 96


def validate(config):
    """Reject malformed external configuration once, before allocating a model."""
    for field in fields(config):
        value = getattr(config, field.name)
        if field.type is int:
            minimum = (
                0
                if field.name
                in {"seed", "checkpoint_segments", "warmup_updates", "validation_every"}
                else 1
            )
            if type(value) is not int or value < minimum:
                raise ValueError(f"{field.name} must be an integer >= {minimum}")
        elif field.type is float:
            minimum = 0 if field.name in {"weight_decay", "min_lr_ratio"} else 1e-300
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value < minimum
            ):
                raise ValueError(f"Invalid finite number: {field.name}={value!r}")
        elif field.type is str and (not isinstance(value, str) or not value):
            raise ValueError(f"{field.name} must be a nonempty string")
    if config.precision not in ("bf16", "fp32"):
        raise ValueError("precision must be bf16 or fp32")
    if isinstance(config, TrainConfig):
        if (
            config.checkpoint_segments
            and 2 * config.processor_steps % config.checkpoint_segments
        ):
            raise ValueError("checkpoint_segments must divide 2 * processor_steps")
        if (
            config.warmup_updates >= config.max_updates
            or not 0 <= config.min_lr_ratio <= 1
        ):
            raise ValueError("Invalid learning rate schedule")
        if len(config.adam_betas) != 2 or not all(
            type(x) in (float, int) and 0 <= x < 1 for x in config.adam_betas
        ):
            raise ValueError("adam_betas must contain two numbers in [0, 1)")
    elif not 1 <= config.rollout_steps <= 36:
        raise ValueError("rollout_steps must be in [1, 36]")
    return config


def load_config(kind, path=None):
    """YAML paths resolve against that YAML; command-line paths use cwd."""
    values = {}
    if path is not None:
        path = Path(path).expanduser().resolve()
        values = yaml.safe_load(path.read_text()) or {}
        if not isinstance(values, dict):
            raise ValueError("Configuration must be a mapping")
        unknown = set(values) - {field.name for field in fields(kind)}
        if unknown:
            raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
        for key in ("data_root", "normalization_path", "evaluation_index"):
            if key in values:
                candidate = Path(values[key]).expanduser()
                values[key] = str((path.parent / candidate).resolve())
        if "adam_betas" in values:
            values["adam_betas"] = tuple(values["adam_betas"])
    return validate(kind(**values))
