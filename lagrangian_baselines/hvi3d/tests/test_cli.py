"""Configuration and launcher contracts without importing the native model."""

import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

from ..config import TrainConfig, load_config, validate
from ..diagnostics import __main__ as diagnostics
from ..diagnostics import benchmark_training


def test_configuration_is_explicit_and_paths_belong_to_yaml(tmp_path):
    path = tmp_path / "experiment.yaml"
    path.write_text("data_root: data\nnormalization_path: norm.json\n")
    cfg = load_config(TrainConfig, path)
    assert cfg.data_root == str(tmp_path / "data")
    assert cfg.normalization_path == str(tmp_path / "norm.json")
    path.write_text("max_block_edges: 12\n")
    with pytest.raises(ValueError, match="Unknown"):
        load_config(TrainConfig, path)
    with pytest.raises(ValueError, match="precision"):
        validate(replace(cfg, precision="fp16"))


@pytest.mark.parametrize("text", ["", "false", "[]"])
def test_configuration_requires_yaml_mapping(tmp_path, text):
    path = tmp_path / "experiment.yaml"
    path.write_text(text)
    with pytest.raises(ValueError, match="mapping"):
        load_config(TrainConfig, path)


@pytest.mark.parametrize(
    ("field", "value"),
    [("grid_cell_size", x) for x in [0, -1, True, float("nan"), float("inf"), "0.005"]]
    + [("core_target_size", x) for x in [0, -1, True, 1.5]],
)
def test_sampling_parameters_are_validated_at_configuration(field, value):
    config = TrainConfig(data_root="unused", normalization_path="unused")
    with pytest.raises(ValueError, match=field):
        validate(replace(config, **{field: value}))


@pytest.mark.parametrize("entry", ["explicit", "shell"])
def test_benchmark_forwards_the_selected_arguments(monkeypatch, tmp_path, entry):
    arguments = [
        "--output",
        str(tmp_path / "benchmark.json"),
        "--gpus",
        "3",
        "7",
        "--case",
        "trajectory_000002",
        "--frame",
        "2",
        "--iterations",
        "1",
    ]
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.setattr(sys, "argv", ["unrelated-driver", "foreign-marker"])
    monkeypatch.setattr(
        benchmark_training,
        "wait_for_idle_gpus",
        lambda requested: [{"uuid": f"GPU-{index}"} for index in requested],
    )
    launched = []

    def launch(command, *, env, check):
        launched.append(command)
        assert env["CUDA_VISIBLE_DEVICES"] == "GPU-3,GPU-7"
        assert check is False
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(benchmark_training.subprocess, "run", launch)
    if entry == "explicit":
        assert benchmark_training.main(arguments) == 0
    else:
        monkeypatch.setattr(sys, "argv", ["diagnostics", "benchmark", *arguments])
        assert diagnostics.main() == 0
    assert launched == [
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=2",
            "--module",
            "lagrangian_baselines.hvi3d.diagnostics",
            "benchmark",
            *arguments,
        ]
    ]
