"""Loss ownership, update weighting, fixed validation, and exact CPU restart."""

import copy
import errno
import json
import os
from dataclasses import replace

import numpy as np
import pytest
import torch

from ..checkpoint import (
    atomic_save,
    load_checkpoint,
    reconcile_log,
    weights_payload,
)
from ..config import TrainConfig
from ..data.hdf5 import HVISource
from ..models.gns import ModelSpec, build_model
from ..runtime import distributed, files
from ..runtime.files import append_jsonl, directory_lock, file_digest
from ..task import HVI3DTask
from ..training import runner, sample, step, validation
from .helpers import MemorySource, dense_graph, make_canonical, statistics


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def cpu_config(tmp_path):
    root, keys, _, _ = make_canonical(tmp_path)
    (root / "train.json").write_text(json.dumps([keys[0]]))
    (root / "valid.json").write_text(json.dumps([keys[1]]))
    normalization = tmp_path / "normalization.json"
    normalization.write_text(json.dumps(statistics()))
    return TrainConfig(
        data_root=str(root),
        normalization_path=str(normalization),
        precision="fp32",
        processor_width=8,
        encoder_width=8,
        decoder_width=8,
        processor_steps=2,
        checkpoint_segments=0,
        radius=1.0,
        core_target_size=2,
        grid_cell_size=1.0,
        max_updates=6,
        warmup_updates=2,
        save_every=3,
        validation_every=3,
        validation_samples=2,
    )


def assert_training_state_equal(left, right):
    assert left["completed_update"] == right["completed_update"]
    torch.testing.assert_close(left["model"], right["model"], rtol=0, atol=0)
    a, b = left["training"], right["training"]
    torch.testing.assert_close(a["optimizer"], b["optimizer"], rtol=0, atol=0)
    for key in ("identity", "world_size", "exposure", "validation_bank"):
        assert a[key] == b[key]
    for rng_a, rng_b in zip(a["rank_rng"], b["rank_rng"], strict=True):
        assert rng_a["rng_python"] == rng_b["rng_python"]
        np.testing.assert_equal(rng_a["rng_numpy"], rng_b["rng_numpy"])
        torch.testing.assert_close(
            rng_a["rng_torch"], rng_b["rng_torch"], rtol=0, atol=0
        )
        torch.testing.assert_close(rng_a["rng_cuda"], rng_b["rng_cuda"], rtol=0, atol=0)


@pytest.fixture
def cpu_topology(monkeypatch):
    monkeypatch.setattr(
        sample,
        "build_radius_graph",
        lambda positions, radius, **kw: dense_graph(positions, radius),
    )


def test_sample_preparation_loss_does_not_backward_and_keeps_core(cpu_topology):
    config = replace(
        TrainConfig(data_root="unused", normalization_path="unused"),
        precision="fp32",
        radius=0.75,
        core_target_size=7,
        grid_cell_size=3.0,
    )
    source = MemorySource()
    batch = sample.prepare_sample(
        source, HVI3DTask(statistics()), ("case", 0, 0), config, "cpu"
    )
    model = build_model(ModelSpec(8, 8, 8, 10))
    loss, terms = sample.forward_loss(model, batch)
    assert loss.requires_grad and len(terms) == 7
    assert all(parameter.grad is None for parameter in model.parameters())
    assert batch.metadata["context_nodes"] > batch.metadata["supervised_nodes"]
    assert batch.metadata["supervised_nodes"] == len(batch.targets)


def test_training_resume_reproduces_updates_weights_exposure_and_validation(
    tmp_path, cpu_topology
):
    config = cpu_config(tmp_path)
    runner.run_train(config, tmp_path / "straight", device="cpu")
    runner.run_train(config, tmp_path / "resumed", device="cpu", stop_after=3)
    output = tmp_path / "resumed"
    with (output / "updates.jsonl").open("a") as handle:
        handle.write('{"update":4,"uncommitted":true}\n{"update":')
    runner.run_train(config, output, device="cpu", resume=output / "last.pt")
    a = load_checkpoint(tmp_path / "straight/last.pt", training=True)
    b = load_checkpoint(output / "last.pt", training=True)
    assert_training_state_equal(a, b)
    logs = [
        [
            json.loads(line)
            for line in (folder / "updates.jsonl").read_text().splitlines()
        ]
        for folder in (tmp_path / "straight", output)
    ]
    assert [r["loss"] for r in logs[0]] == [r["loss"] for r in logs[1]]
    assert [r["learning_rate"] for r in logs[0]] == [
        r["learning_rate"] for r in logs[1]
    ]
    assert list(output.glob("updates.uncommitted.*.jsonl"))
    best = json.loads((output / "best.json").read_text())
    assert (
        load_checkpoint(output / best["generation"])["completed_update"]
        == best["update"]
    )
    with pytest.raises(ValueError, match="Resume requires"):
        runner.run_train(
            replace(config, accumulation_steps=2),
            output,
            device="cpu",
            resume=output / "last.pt",
        )


@pytest.mark.parametrize("interrupted_update", [3, 6])
def test_interrupted_validation_is_retried_before_next_update(
    tmp_path, cpu_topology, monkeypatch, interrupted_update
):
    config = cpu_config(tmp_path)
    output = tmp_path / "run"
    original = runner.record_validation

    def interrupted(*args):
        if args[6] == interrupted_update:
            raise RuntimeError("injected validation interruption")
        return original(*args)

    monkeypatch.setattr(runner, "record_validation", interrupted)
    with pytest.raises(RuntimeError, match="injected"):
        runner.run_train(config, output, device="cpu")
    saved = load_checkpoint(output / "last.pt", training=True)
    assert saved["completed_update"] == interrupted_update
    checkpoint_digest = file_digest(output / "last.pt")
    updates_before = (output / "updates.jsonl").read_bytes()
    seen = []

    def observe(*args):
        assert json.loads((output / "progress.rank0.json").read_text()) == {
            "phase": "validation",
            "update": args[6],
            "rank": 0,
        }
        seen.append(args[6])
        return original(*args)

    monkeypatch.setattr(runner, "record_validation", observe)
    updates = []
    original_update = runner.train_update

    def observe_update(*args):
        updates.append(args[5])
        return original_update(*args)

    monkeypatch.setattr(runner, "train_update", observe_update)
    result = runner.run_train(config, output, device="cpu", resume=output / "last.pt")
    assert seen == list(range(interrupted_update, 7, 3))
    assert updates == list(range(interrupted_update, 6))
    assert result["status"] == "complete" and result["updates"] == 6
    assert json.loads((output / "progress.rank0.json").read_text()) == {
        "phase": "complete",
        "update": 6,
        "rank": 0,
    }
    assert not (output / "progress.json").exists()
    if interrupted_update == 6:
        assert file_digest(output / "last.pt") == checkpoint_digest
        assert (output / "updates.jsonl").read_bytes() == updates_before
        assert_training_state_equal(
            saved, load_checkpoint(output / "last.pt", training=True)
        )


def test_equal_target_resume_owns_checkpoint_without_validation(
    tmp_path, cpu_topology, monkeypatch
):
    config = replace(cpu_config(tmp_path), validation_every=0)
    original = tmp_path / "original"
    runner.run_train(config, original, device="cpu", stop_after=3)
    checkpoint = original / "last.pt"
    saved = load_checkpoint(checkpoint, training=True)
    original_digest = file_digest(checkpoint)

    def unexpected_update(*args):
        pytest.fail("Equal-target resume must not execute an optimizer update")

    monkeypatch.setattr(runner, "train_update", unexpected_update)
    output = tmp_path / "resumed"
    result = runner.run_train(
        config, output, device="cpu", resume=checkpoint, stop_after=3
    )
    assert result["updates"] == 3 and not result["production_training_complete"]
    assert result["checkpoint"] == str(output / "last.pt")
    assert not (output / "updates.jsonl").exists()
    assert_training_state_equal(
        saved, load_checkpoint(output / "last.pt", training=True)
    )
    assert file_digest(checkpoint) == original_digest
    with pytest.raises(ValueError, match="Training target"):
        runner.run_train(
            config,
            tmp_path / "backwards",
            device="cpu",
            resume=checkpoint,
            stop_after=2,
        )
    with pytest.raises(ValueError, match="Training target"):
        runner.run_train(config, tmp_path / "zero", device="cpu", stop_after=0)


def test_reconcile_complete_last_line_allows_next_append(tmp_path):
    path = tmp_path / "updates.jsonl"
    original = '{"update":1}'
    path.write_text(original)
    reconcile_log(path, 1)
    append_jsonl(path, {"update": 2})
    reconcile_log(path, 2)
    assert [json.loads(line) for line in path.read_text().splitlines()] == [
        {"update": 1},
        {"update": 2},
    ]
    (archived,) = path.parent.glob("updates.uncommitted.*.jsonl")
    assert archived.read_text() == original


def test_validation_preserves_modes_gradients_rng_and_uses_valid_only(
    tmp_path, cpu_topology
):
    config = cpu_config(tmp_path)
    model = build_model(ModelSpec.from_config(config)).train()
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    before = copy.deepcopy(model.state_dict())
    rng = torch.get_rng_state()
    with HVISource(tmp_path / "data/dataset.h5") as source:
        bank = validation.build_validation_bank(source, config)
        assert {s["case_key"] for s in bank["samples"]} == {"trajectory_000001"}
        report = validation.run_validation(
            model, HVI3DTask(statistics()), source, config, bank, "cpu"
        )
    assert report["sample_count"] == 2 and model.training
    assert torch.equal(rng, torch.get_rng_state())
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)
    assert all(torch.equal(p.grad, torch.ones_like(p)) for p in model.parameters())


def test_weights_only_rejected_for_resume_and_artifact_commit(tmp_path):
    model = build_model(ModelSpec(8, 8, 8, 2))
    payload = weights_payload(
        model, HVI3DTask(statistics()), ModelSpec(8, 8, 8, 2), 1.0, 10, {}
    )
    path = tmp_path / "weights.pt"
    atomic_save(path, payload)
    assert load_checkpoint(path)["completed_update"] == 10
    with pytest.raises(ValueError, match="Weights-only"):
        load_checkpoint(path, training=True)
    assert not path.with_suffix(".pt.tmp").exists()


def test_schedule_and_accumulation_draw_contract(monkeypatch):
    config = TrainConfig(data_root="unused", normalization_path="unused")
    peak = 0.001 * (3 / 32) ** 0.5
    assert step.learning_rate(config, 0, 3) == pytest.approx(peak / 5000)
    assert step.learning_rate(config, 4999, 3) == pytest.approx(peak)
    assert step.learning_rate(config, 120000, 3) == pytest.approx(peak * 0.1)
    monkeypatch.setattr(distributed, "world_size", lambda: 3)
    for rank in range(3):
        monkeypatch.setattr(distributed, "rank", lambda: rank)
        assert [step.sample_draw(7, 2, a) for a in range(2)] == [
            42 + rank,
            45 + rank,
        ]


def test_directory_lock_excludes_second_writer(tmp_path):
    with directory_lock(tmp_path):
        with pytest.raises(RuntimeError, match="already in use"):
            with directory_lock(tmp_path):
                pass
    with directory_lock(tmp_path):
        assert not list(tmp_path.iterdir())


def test_directory_lock_releases_after_body_error(tmp_path):
    with pytest.raises(RuntimeError, match="injected local failure"):
        with directory_lock(tmp_path):
            raise RuntimeError("injected local failure")
    with directory_lock(tmp_path):
        assert not list(tmp_path.iterdir())


def test_directory_lock_preserves_non_contention_error_and_closes_fd(
    tmp_path, monkeypatch
):
    error = OSError(errno.EOPNOTSUPP, "injected unsupported locking")
    descriptors = []

    def unavailable(descriptor, operation):
        descriptors.append(descriptor)
        raise error

    monkeypatch.setattr(files.fcntl, "flock", unavailable)
    with pytest.raises(OSError) as caught:
        with directory_lock(tmp_path):
            pytest.fail("Lock acquisition should fail before entering the body")
    assert caught.value is error
    with pytest.raises(OSError) as closed:
        os.fstat(descriptors[0])
    assert closed.value.errno == errno.EBADF
