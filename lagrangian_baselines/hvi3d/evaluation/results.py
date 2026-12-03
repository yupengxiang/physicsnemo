"""Case commit and exact requested-set summaries, independent of model execution."""

import csv
import json
import time
from pathlib import Path

from ..runtime.artifacts import write_json
from .metrics import METRIC_PROTOCOL, aggregate_cases


def completed_case(directory, case_key, identity, export=False):
    path = Path(directory) / case_key / "metrics.json"
    if not path.exists():
        return None
    saved = json.loads(path.read_text())
    if saved["identity"] != identity:
        raise FileExistsError(f"Metric identity mismatch: {path}")
    if not saved["complete"]:
        return None
    if export:
        from .export import trajectory_complete

        if not trajectory_complete(path.parent, case_key, identity):
            return None
    return saved["case"]


def commit_case(directory, report, identity):
    case_dir = Path(directory) / report["case_key"]
    write_json(
        case_dir / "metrics.json",
        {
            "protocol": METRIC_PROTOCOL,
            "identity": identity,
            "complete": True,
            "case": report,
        },
    )
    failure = case_dir / "failure.json"
    if failure.exists():
        archive = case_dir / "_history"
        archive.mkdir(exist_ok=True)
        failure.replace(archive / f"failure.{time.time_ns()}.json")


def summarize_split(
    output, split, cases, identity, *, export=False, worker_errors=(), skipped_cases=()
):
    directory = Path(output) / split
    reports, failures = [], []
    for case in cases:
        record = completed_case(directory, case, identity, export)
        if record is not None:
            reports.append(record)
        elif (directory / case / "failure.json").exists():
            failures.append(json.loads((directory / case / "failure.json").read_text()))
        else:
            failures.append(
                {
                    "case_key": case,
                    "error_type": "MissingResult",
                    "error": "No complete result from worker",
                }
            )
    complete = not failures and not worker_errors
    summary = {
        "split": split,
        "protocol": f"full_field_autoregressive_{identity['rollout_steps']}_steps",
        "metric_protocol": METRIC_PROTOCOL,
        "identity": identity,
        "complete_split": complete,
        "benchmark_eligible": split == "test",
        "status": "complete" if complete else "failed",
        "requested_cases": cases,
        "cases": reports,
        "failures": failures,
        "worker_errors": list(worker_errors),
        "skipped_cases": list(skipped_cases),
        "overall": aggregate_cases(reports) if complete else None,
    }
    write_json(directory / "summary.json", summary)
    return summary


def summarize_experiment(output, summaries, run):
    output = Path(output)
    failed = any(not item["complete_split"] for item in summaries.values())
    finished = len(summaries) == len(run["splits"])
    result = {
        "status": "failed" if failed else "complete" if finished else "running",
        "checkpoint": run["checkpoint"],
        "checkpoint_update": run["checkpoint_update"],
        "parameters": run["parameters"],
        "splits": {
            split: {
                "cases": len(value["cases"]),
                "requested_cases": len(value["requested_cases"]),
                "complete_split": value["complete_split"],
                "failures": len(value["failures"]),
                "score": value["overall"]["avg"]["normalized_rms_state_error"]
                if value["overall"]
                else None,
                "summary": f"{split}/summary.json",
            }
            for split, value in summaries.items()
        },
    }
    write_json(output / "experiment_summary.json", result)
    names = (
        "split",
        "case_key",
        "case_name",
        "num_particles",
        "requested_steps",
        "elapsed_seconds",
        "normalized_rms_state_error",
    )
    temporary = output / "cases.csv.tmp"
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        for split, summary in summaries.items():
            for report in summary["cases"]:
                writer.writerow(
                    {
                        "split": split,
                        **{name: report[name] for name in names[1:-1]},
                        "normalized_rms_state_error": report["avg"][
                            "normalized_rms_state_error"
                        ],
                    }
                )
    temporary.replace(output / "cases.csv")
    return result
