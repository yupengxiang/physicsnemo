"""FP64 frame reductions and case-macro scoring, adapted from TF3 HVI3D.

Public API: FrameMetrics.update(prediction, target), report(frame, time_seconds),
summarize_case(case_key, reports), and aggregate_cases(case_reports). Frame zero
is excluded; the comparison score is avg.normalized_rms_state_error.
"""

import math
from statistics import fmean

import numpy as np

from ..schema import FIELD_NAMES, FIELD_WIDTHS

METRIC_PROTOCOL = "hvi3d_seven_field_case_macro_v1"
TOLERANCES = dict(zip(FIELD_NAMES, (0.045, 0.1, 0.045, 0.3, 0.3, 0.15, 0.035)))
_OFFSETS = np.cumsum((0,) + FIELD_WIDTHS)


class FrameMetrics:
    """Sum particle blocks before computing a frame's relative errors."""

    def __init__(self):
        self.squared_error = np.zeros(len(FIELD_NAMES), dtype=np.float64)
        self.squared_target = np.zeros(len(FIELD_NAMES), dtype=np.float64)
        self.absolute_error = np.zeros(len(FIELD_NAMES), dtype=np.float64)
        self.num_particles = 0

    def update(self, prediction, target):
        # Promote before subtraction: finite FP32 values may overflow during
        # FP32 subtraction or squaring despite their finite physical error.
        prediction = np.asarray(prediction, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        if (
            prediction.shape != target.shape
            or prediction.ndim != 2
            or prediction.shape[1] != _OFFSETS[-1]
        ):
            raise ValueError("Metrics require matching [particles, 16] physical states")
        if not np.isfinite(prediction).all() or not np.isfinite(target).all():
            raise ValueError("Non-finite predicted or target physical state")
        for index in range(len(FIELD_NAMES)):
            reference = target[:, _OFFSETS[index] : _OFFSETS[index + 1]]
            difference = (
                prediction[:, _OFFSETS[index] : _OFFSETS[index + 1]] - reference
            )
            self.squared_error[index] += np.sum(
                difference * difference, dtype=np.float64
            )
            self.squared_target[index] += np.sum(
                reference * reference, dtype=np.float64
            )
            self.absolute_error[index] += np.sum(np.abs(difference), dtype=np.float64)
        self.num_particles += prediction.shape[0]

    def report(self, frame, time_seconds=None):
        if self.num_particles < 1:
            raise ValueError("A scored frame must contain particles")
        if not all(
            np.isfinite(values).all()
            for values in (
                self.squared_error,
                self.squared_target,
                self.absolute_error,
            )
        ):
            raise ValueError("Non-finite metric accumulation")
        values = {}
        for index, name in enumerate(FIELD_NAMES):
            count = self.num_particles * FIELD_WIDTHS[index]
            values[f"mae_{name}"] = float(self.absolute_error[index] / count)
            values[f"rmse_{name}"] = math.sqrt(self.squared_error[index] / count)
            if name != "damage":
                values[f"rel_l2_{name}"] = math.sqrt(self.squared_error[index]) / (
                    math.sqrt(self.squared_target[index]) + 1e-8
                )
        report = {"frame": int(frame), "num_particles": self.num_particles, **values}
        if time_seconds is not None:
            report["time_seconds"] = float(time_seconds)
        return report


def summarize_case(case_key, frame_reports):
    """Mean frames, normalize seven fields, then take one case's RMS."""
    if not frame_reports:
        raise ValueError("Scoring requires at least one predicted frame")
    frames = [frame["frame"] for frame in frame_reports]
    if frames != list(range(1, len(frames) + 1)):
        raise ValueError(
            "Scoring must cover consecutive predicted frames, excluding frame zero"
        )
    particle_counts = [frame["num_particles"] for frame in frame_reports]
    if any(count < 1 for count in particle_counts):
        raise ValueError("Every scored frame must contain particles")
    total_particles = sum(particle_counts)
    average = {}
    for name in FIELD_NAMES:
        average[f"mae_{name}"] = (
            sum(
                frame[f"mae_{name}"] * count
                for frame, count in zip(frame_reports, particle_counts)
            )
            / total_particles
        )
        average[f"rmse_{name}"] = math.sqrt(
            sum(
                frame[f"rmse_{name}"] ** 2 * count
                for frame, count in zip(frame_reports, particle_counts)
            )
            / total_particles
        )
        if name != "damage":
            average[f"rel_l2_{name}"] = fmean(
                frame[f"rel_l2_{name}"] for frame in frame_reports
            )
        error = average["mae_damage"] if name == "damage" else average[f"rel_l2_{name}"]
        average[f"normalized_error_{name}"] = error / TOLERANCES[name]
    average["rel_l2_total"] = fmean(
        average[f"rel_l2_{name}"] for name in FIELD_NAMES[:-1]
    )
    normalized = [average[f"normalized_error_{name}"] for name in FIELD_NAMES]
    scale = max(normalized)
    scaled = [value / scale for value in normalized] if scale else normalized
    average["normalized_macro_state_error"] = scale * fmean(scaled)
    average["normalized_rms_state_error"] = scale * math.sqrt(
        fmean(value * value for value in scaled)
    )
    average["worst_mean_variable_normalized_error"] = scale
    if not all(math.isfinite(value) for value in average.values()):
        raise ValueError(f"Non-finite case metrics for {case_key}")
    return {
        "case_key": case_key,
        "requested_steps": len(frame_reports),
        "scored_steps": len(frame_reports),
        "avg": average,
        "per_frame_metrics": frame_reports,
    }


def aggregate_cases(reports):
    """Macro-average completed cases, including their independently computed RMS."""
    if not reports:
        raise ValueError("Evaluation requires at least one case")
    keys = [report["case_key"] for report in reports]
    if len(set(keys)) != len(keys):
        raise ValueError("Evaluation case keys must be unique")
    names = set(reports[0]["avg"])
    for report in reports:
        if set(report["avg"]) != names or not all(
            math.isfinite(value) for value in report["avg"].values()
        ):
            raise ValueError(
                f"Incomplete or non-finite metrics for {report['case_key']}"
            )
        if (
            report["requested_steps"] != report["scored_steps"]
            or report["scored_steps"] < 1
        ):
            raise ValueError(f"Incomplete scored horizon for {report['case_key']}")
    average = {
        name: fmean(report["avg"][name] for report in reports) for name in sorted(names)
    }
    average["worst_mean_variable_normalized_error"] = max(
        average[f"normalized_error_{name}"] for name in FIELD_NAMES
    )
    return {"n_cases": len(reports), "avg": average}
