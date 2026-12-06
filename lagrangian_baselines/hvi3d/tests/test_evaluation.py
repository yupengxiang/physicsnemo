"""Exact requested-set reporting, worker failures, and resumable paired exports."""

import json
import subprocess
import sys
import weakref
from dataclasses import asdict
from pathlib import Path

import h5py
import pytest
import torch

from ..checkpoint import atomic_save, weights_payload
from ..config import EvalConfig
from ..data.hdf5 import HVISource
from ..data.splits import select_evaluation_cases
from ..evaluation import results, rollout, runner, worker
from ..evaluation.metrics import FrameMetrics, summarize_case
from ..models.gns import ModelSpec, build_model
from ..runtime import device as runtime_device
from ..task import HVI3DTask
from .helpers import make_canonical, statistics


def fixture(tmp_path):
    root, keys, _, _ = make_canonical(tmp_path)
    (root / "test.json").write_text(json.dumps([keys[0]]))
    (root / "valid.json").write_text(json.dumps([keys[1]]))
    checkpoint = tmp_path / "checkpoint.pt"
    spec = ModelSpec(8, 8, 8, 2)
    model = build_model(spec)
    atomic_save(
        checkpoint, weights_payload(model, HVI3DTask(statistics()), spec, 1.0, 7, {})
    )
    return (
        EvalConfig(
            data_root=str(root),
            evaluation_index=str(root / "dataset.h5"),
            rollout_steps=2,
        ),
        keys,
        checkpoint,
    )


def report_for(case):
    frames = []
    for frame in (1, 2):
        scorer = FrameMetrics()
        scorer.update(torch.ones(4, 16).numpy(), torch.ones(4, 16).numpy())
        frames.append(scorer.report(frame, frame * 1e-6))
    return {
        **summarize_case(case, frames),
        "case_name": "case",
        "num_particles": 4,
        "elapsed_seconds": 1.0,
    }


def fake_workers(monkeypatch, exit_code=0):
    jobs = []
    monkeypatch.setattr(runner, "provenance", lambda: {"test": True})

    class Worker:
        def __init__(self, command, env, **kwargs):
            assert command[:3] == [
                sys.executable,
                "-m",
                "lagrangian_baselines.hvi3d.evaluation.worker",
            ]
            assert command[-2] == "--job"
            self.job = json.loads(Path(command[-1]).read_text())
            jobs.append(self.job)
            if not exit_code:
                for case in self.job["cases"]:
                    results.commit_case(
                        Path(self.job["output"]) / self.job["split"],
                        report_for(case),
                        self.job["identity"],
                    )

        def wait(self):
            return exit_code

        def poll(self):
            return exit_code

    monkeypatch.setattr(runner.subprocess, "Popen", Worker)
    return jobs


def test_empty_shards_do_not_launch_and_resume_skips_without_inference(
    tmp_path, monkeypatch
):
    config, keys, checkpoint = fixture(tmp_path)
    jobs = fake_workers(monkeypatch)
    output = tmp_path / "evaluation"
    devices = [{"uuid": str(i)} for i in range(4)]
    result = runner.run_evaluate(config, checkpoint, output, devices)
    assert result["status"] == "complete"
    assert [job["split"] for job in jobs] == ["test", "valid"]
    assert all(len(job["cases"]) == 1 for job in jobs)
    result = runner.run_evaluate(config, checkpoint, output, devices, resume=True)
    assert len(jobs) == 2 and result["status"] == "complete"
    assert json.loads((output / "test/summary.json").read_text())["skipped_cases"] == [
        keys[0]
    ]
    with pytest.raises(FileExistsError):
        runner.run_evaluate(config, checkpoint, output, devices)
    with pytest.raises(ValueError, match="identity"):
        runner.run_evaluate(
            EvalConfig(
                data_root=config.data_root,
                evaluation_index=config.evaluation_index,
                rollout_steps=1,
            ),
            checkpoint,
            output,
            devices,
            resume=True,
        )


def test_unknown_worker_failure_cannot_publish_complete_score(tmp_path, monkeypatch):
    config, _, checkpoint = fixture(tmp_path)
    fake_workers(monkeypatch, exit_code=17)
    output = tmp_path / "evaluation"
    result = runner.run_evaluate(config, checkpoint, output, [{"uuid": "0"}])
    assert result["status"] == "failed"
    summary = json.loads((output / "test/summary.json").read_text())
    assert summary["overall"] is None and summary["worker_errors"][0]["exit_code"] == 17


def test_partial_worker_startup_cleans_up_started_processes(tmp_path, monkeypatch):
    config, keys, checkpoint = fixture(tmp_path)
    (Path(config.data_root) / "test.json").write_text(json.dumps(keys))
    monkeypatch.setattr(runner, "provenance", lambda: {})
    started = []

    class Worker:
        def __init__(self, *args, **kwargs):
            if started:
                raise OSError("injected worker startup failure")
            self.stopped = False
            self.waited = False
            started.append(self)

        def poll(self):
            return -15 if self.stopped else None

        def terminate(self):
            self.stopped = True

        def wait(self):
            self.waited = True
            return -15

    monkeypatch.setattr(runner.subprocess, "Popen", Worker)
    with pytest.raises(OSError, match="worker startup failure"):
        runner.run_evaluate(
            config,
            checkpoint,
            tmp_path / "evaluation",
            [{"uuid": "0"}, {"uuid": "1"}],
            splits=["test"],
        )
    assert len(started) == 1 and started[0].stopped and started[0].waited


def test_summary_uses_exact_requested_cases_and_archives_failure(tmp_path):
    identity = {"rollout_steps": 2}
    case = "trajectory_000001"
    output = tmp_path / "test" / case
    output.mkdir(parents=True)
    (output / "failure.json").write_text(
        '{"case_key":"trajectory_000001","error":"OOM"}'
    )
    results.commit_case(tmp_path / "test", report_for(case), identity)
    results.commit_case(tmp_path / "test", report_for("trajectory_000002"), identity)
    summary = results.summarize_split(tmp_path, "test", [case], identity)
    assert summary["overall"]["n_cases"] == 1 and not (output / "failure.json").exists()
    assert "benchmark_eligible" not in summary
    assert len(list((output / "_history").glob("failure.*.json"))) == 1
    metrics_path = output / "metrics.json"
    saved = json.loads(metrics_path.read_text())
    assert "complete" not in saved
    saved["complete"] = True  # Previously committed reports remain readable.
    metrics_path.write_text(json.dumps(saved))
    assert results.completed_case(tmp_path / "test", case, identity) == report_for(case)
    with pytest.raises(FileExistsError, match="identity"):
        results.completed_case(tmp_path / "test", case, {"rollout_steps": 1})
    progress = results.summarize_experiment(
        tmp_path,
        {"test": summary},
        {
            "splits": ["test", "valid"],
            "checkpoint": "fixture.pt",
            "checkpoint_update": 7,
            "parameters": 16,
        },
    )
    assert progress["status"] == "running"
    missing = results.summarize_split(
        tmp_path, "test", [case, "trajectory_000003"], identity
    )
    assert missing["overall"] is None
    assert "benchmark_eligible" not in missing


def test_metrics_only_avoids_ids_and_export_scores_are_identical(tmp_path, monkeypatch):
    config, keys, _ = fixture(tmp_path)
    key = keys[0]
    identity = {"rollout_steps": 2, "weights": "fixed"}
    model = object()
    task = object()
    predictions = []

    def predict(model, task, state, refs, gpu_refs, radius, config, device):
        predictions.append(len(state))
        return state, {"nodes": len(state), "edges": len(state)}

    monkeypatch.setattr(rollout, "predict_frame", predict)
    with HVISource(Path(config.data_root) / "dataset.h5") as source:
        original = source.particle_ids
        source.particle_ids = lambda case: (_ for _ in ()).throw(
            AssertionError("metrics-only must not read IDs")
        )
        a = rollout.run_case(
            model, task, source, key, 1.0, config, "cpu", tmp_path / "metrics", identity
        )
        assert not list((tmp_path / "metrics").rglob("*.h5"))
        source.particle_ids = original
        arguments = dict(
            model=model,
            task=task,
            source=source,
            case=key,
            radius=1.0,
            config=config,
            device="cpu",
            directory=tmp_path / "export",
            identity=identity,
            export=True,
        )
        b = rollout.run_case(**arguments)
        case_dir = tmp_path / "export" / key
        metrics_path = case_dir / "metrics.json"
        metrics_path.unlink()
        assert len(predictions) == 4
        recovered = rollout.run_case(**arguments)
        assert recovered == b and len(predictions) == 4
        assert results.completed_case(tmp_path / "export", key, identity) == b

        # A published pair without its report cannot satisfy the skip contract.
        with h5py.File(case_dir / f"{key}.h5", "r+") as handle:
            del handle[key].attrs["metrics"]
        metrics_path.unlink()
        recomputed = rollout.run_case(**arguments)
        assert len(predictions) == 6
        assert recomputed["per_frame_metrics"] == b["per_frame_metrics"]
        assert recomputed["avg"] == b["avg"]
    assert a["avg"] == b["avg"] and a["per_frame_metrics"] == b["per_frame_metrics"]
    assert (
        results.completed_case(tmp_path / "metrics", key, identity, export=True) is None
    )
    assert (
        results.completed_case(tmp_path / "export", key, identity, export=True)
        is not None
    )
    (tmp_path / "export" / key / f"{key}.xmf").unlink()
    assert (
        results.completed_case(tmp_path / "export", key, identity, export=True) is None
    )


def test_split_scope_rejects_unknown_or_empty_explicit_cases(tmp_path):
    config, keys, _ = fixture(tmp_path)
    with pytest.raises(ValueError, match="belong"):
        select_evaluation_cases(
            config.data_root, config.evaluation_index, "valid", [keys[0]]
        )
    with pytest.raises(ValueError, match="nonempty"):
        select_evaluation_cases(config.data_root, config.evaluation_index, "test", [])
    with pytest.raises(ValueError, match="list"):
        select_evaluation_cases(
            config.data_root, config.evaluation_index, "test", {keys[0]: False}
        )
    with pytest.raises(ValueError, match="frozen"):
        select_evaluation_cases(config.data_root, config.evaluation_index, "background")


def test_requested_cases_preserve_published_split_order(tmp_path):
    root, keys, _, _ = make_canonical(tmp_path)
    (root / "test.json").write_text(json.dumps(keys))
    index, selected, fingerprint = select_evaluation_cases(
        root, root / "dataset.h5", "test", list(reversed(keys))
    )
    assert index == root / "dataset.h5"
    assert selected == keys
    with HVISource(index) as source:
        assert fingerprint == source.fingerprint()


def test_extra_cases_are_sorted_extended_index_difference(tmp_path):
    root, keys, _, _ = make_canonical(tmp_path)
    extended_index = root / "extended.h5"
    with h5py.File(extended_index, "w", track_order=True) as index:
        for key in ("trajectory_000004", keys[0], "trajectory_000003"):
            index.create_group(key)
    index, selected, fingerprint = select_evaluation_cases(
        root, extended_index, "extra"
    )
    assert index == extended_index
    assert selected == ["trajectory_000003", "trajectory_000004"]
    with HVISource(index) as source:
        assert fingerprint == source.fingerprint()


def test_background_accepts_explicit_legal_subset(tmp_path):
    root, keys, _, _ = make_canonical(tmp_path)
    _, selected, _ = select_evaluation_cases(
        root, root / "dataset.h5", "background", [keys[-1]]
    )
    assert selected == [keys[-1]]


def test_worker_module_entry_help_needs_only_standard_library():
    result = subprocess.run(  # noqa: S603 -- fixed interpreter and internal module
        [
            sys.executable,
            "-S",
            "-m",
            "lagrangian_baselines.hvi3d.evaluation.worker",
            "--help",
        ],
        cwd=Path(__file__).resolve().parents[3],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert "--job" in result.stdout
    assert "Internal assigned-case worker" in result.stdout


@pytest.mark.parametrize("fatal", [False, True])
def test_worker_releases_failed_case_and_stops_on_programming_error(
    tmp_path, monkeypatch, fatal
):
    config, keys, checkpoint = fixture(tmp_path)
    monkeypatch.setattr(runtime_device, "configure_device", lambda *args: {})
    monkeypatch.setattr(torch.nn.Module, "to", lambda self, *args: self)
    calls, references, cleanup = [], [], []

    def case_run(model, task, source, case, *args, **kwargs):
        calls.append(case)
        if len(calls) == 1:
            tensor = torch.ones(8)
            references.append(weakref.ref(tensor))
            error = RuntimeError if fatal else torch.cuda.OutOfMemoryError
            raise error("injected case failure")
        assert references[0]() is None

    def empty_cache():
        assert references[0]() is None
        cleanup.append(True)

    monkeypatch.setattr(rollout, "run_case", case_run)
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    output = tmp_path / "worker"
    job = {
        "config": asdict(config),
        "checkpoint": str(checkpoint),
        "output": str(output),
        "split": "test",
        "index": str(Path(config.data_root) / "dataset.h5"),
        "cases": keys[:2],
        "identity": {"checkpoint": "fixture"},
        "export": False,
        "rank": 0,
    }
    if fatal:
        with pytest.raises(RuntimeError, match="injected case failure"):
            worker.run_worker(job)
        assert calls == keys[:1] and not cleanup
    else:
        worker.run_worker(job)
        assert calls == keys[:2] and len(cleanup) == 2
    failure = json.loads((output / "test" / keys[0] / "failure.json").read_text())
    assert failure.get("worker_fatal", False) is fatal
    assert "injected case failure" in failure["traceback"]
