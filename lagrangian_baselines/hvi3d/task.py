"""Frozen TF3 seven-field increment protocol for the independent GNS baseline.

Adapted from Transolver-3/lagrangian_baselines/hvi3d/task.py and data/schema.py.
No other baseline repository is imported at runtime. The TF3 normalization and
physical projection rules are intentionally preserved, including the energy
inverse clamp and density-reference scaling.
"""

import copy
import json
from collections.abc import Mapping
from pathlib import Path

import torch
import torch.nn.functional as F

FIELD_SPECS = (
    ("pos", "position", 3),
    ("vel", "velocity", 3),
    ("density", "density", 1),
    ("energy", "energy", 1),
    ("stressd", "stressd", 6),
    ("eps_equiv", "eps_equiv", 1),
    ("damage", "damage", 1),
)
FIELD_NAMES = tuple(name for name, _, _ in FIELD_SPECS)
FIELD_WIDTHS = tuple(width for _, _, width in FIELD_SPECS)
STATE_WIDTH = sum(FIELD_WIDTHS)
NORMALIZATION_SCHEMA = "hvi3d_normalization_v1"


CONTINUOUS_WIDTH = STATE_WIDTH - 1
MASS_REFERENCE = 2.224e-8


def _finite(value, name):
    if not torch.isfinite(value).all():
        raise FloatingPointError(f"Non-finite {name}")


class HVI3DTask:
    """Encode 18 inputs and predict all seven fields' 16 state increments.

    Files and in-memory statistics use the same versioned normalization schema.
    """

    def __init__(self, normalization):
        if isinstance(normalization, (str, Path)):
            with Path(normalization).open(encoding="utf-8") as handle:
                metadata = json.load(handle)
        elif isinstance(normalization, Mapping):
            metadata = copy.deepcopy(dict(normalization))
        else:
            raise TypeError("normalization must be a JSON path or mapping")
        if (
            not isinstance(metadata, dict)
            or metadata.get("schema") != NORMALIZATION_SCHEMA
        ):
            raise ValueError(f"Normalization requires schema {NORMALIZATION_SCHEMA}")
        self.metadata = metadata
        self.variables = metadata.get("variables")
        if not isinstance(self.variables, dict):
            raise ValueError("Normalization requires a variables mapping")
        statistics = {}
        for delta in (False, True):
            for name, _, width in FIELD_SPECS[:-1]:
                if name == "density" and not delta:
                    continue  # Input density is scaled only by the particle reference.
                field = f"d_{name}" if delta else name
                kind = {"density": "linear", "energy": "asinh"}.get(name, "raw")
                statistics[field] = self._read_statistics(field, kind, width)
        self._statistics_by_device = {torch.device("cpu"): statistics}

    def _read_statistics(self, name, kind, width):
        keys = (
            ("mean", "std", "reference_scale") if kind == "asinh" else ("mean", "std")
        )
        try:
            statistics = self.variables[name][kind]
            values = {
                key: torch.as_tensor(statistics[key], dtype=torch.float32, device="cpu")
                for key in keys
            }
        except (KeyError, TypeError, ValueError, RuntimeError) as error:
            raise ValueError(
                f"Invalid normalization statistics: {name}.{kind}"
            ) from error
        for key, value in values.items():
            if value.ndim > 1 or value.numel() not in (1, width):
                raise ValueError(
                    f"{name}.{kind}.{key} must contain 1 or {width} values"
                )
            if not torch.isfinite(value).all():
                raise ValueError(f"{name}.{kind}.{key} must be finite in FP32")
            if key != "mean" and not torch.all(value > 0):
                raise ValueError(f"{name}.{kind}.{key} must be positive")
        return values

    def _statistics_on(self, device):
        if device not in self._statistics_by_device:
            cpu = self._statistics_by_device[torch.device("cpu")]
            self._statistics_by_device[device] = {
                name: {key: tensor.to(device) for key, tensor in field.items()}
                for name, field in cpu.items()
            }
        return self._statistics_by_device[device]

    def _continuous(self, value, references, *, delta=False, inverse=False):
        density_initial = references["density_initial"].to(
            device=value.device, dtype=torch.float32
        )
        statistics = self._statistics_on(value.device)
        fields = value[..., :CONTINUOUS_WIDTH].split(FIELD_WIDTHS[:-1], dim=-1)
        parts = []
        for (name, _, _), field in zip(FIELD_SPECS[:-1], fields):
            if name == "density" and not delta:
                parts.append(field / density_initial)
                continue
            stats = statistics[f"d_{name}" if delta else name]
            if inverse:
                field = field * stats["std"] + stats["mean"]
                if name == "density":
                    field = field * density_initial
                elif name == "energy":
                    field = torch.sinh(field.clamp(-25, 25)) * stats["reference_scale"]
            else:
                if name == "density":
                    field = field / density_initial
                elif name == "energy":
                    field = torch.asinh(field / stats["reference_scale"])
                field = (field - stats["mean"]) / stats["std"]
            parts.append(field)
        return torch.cat(parts, dim=-1)

    def encode(self, state, references):
        # The reader validates physical state/reference values once at consumption.
        state = state.float()
        normalized = self._continuous(state, references)
        object_id = references["object"].to(device=state.device, dtype=torch.float32)
        mass = references["mass_initial"].to(device=state.device, dtype=torch.float32)
        inputs = torch.cat(
            (normalized, state[..., -1:], object_id, mass / MASS_REFERENCE), dim=-1
        )
        _finite(inputs, "encoded inputs")
        return inputs

    def targets(self, current, next_state, references):
        current, next_state = current.float(), next_state.float()
        delta = self._continuous(next_state - current, references, delta=True)
        targets = torch.cat((delta, next_state[..., -1:] - current[..., -1:]), dim=-1)
        _finite(targets, "normalized targets")
        return targets

    def advance(self, current, outputs, references):
        current, outputs = current.float(), outputs.float()
        _finite(outputs, "model outputs")
        delta = self._continuous(outputs, references, delta=True, inverse=True)
        # Constrain only the physical update; raw outputs remain the MSE targets' prediction.
        damage = current[..., -1:]
        increment = torch.minimum(
            outputs[..., -1:].clamp_min(0), (1 - damage).clamp_min(0)
        )
        next_state = torch.cat(
            (current[..., :CONTINUOUS_WIDTH] + delta, damage + increment), dim=-1
        )
        _finite(next_state, "advanced state")
        return next_state


def loss_from_outputs(outputs, targets):
    """Sum seven per-field MSE terms in FP32, averaging each field internally."""
    outputs, targets = outputs.float(), targets.float()
    components = []
    offset = 0
    for width in FIELD_WIDTHS:
        components.append(
            F.mse_loss(
                outputs[..., offset : offset + width],
                targets[..., offset : offset + width],
            )
        )
        offset += width
    loss = torch.stack(components).sum()
    _finite(loss, "training loss")
    return loss, components


TASK_PROTOCOL = "hvi_gns_mgn_seven_field_delta_v1"
