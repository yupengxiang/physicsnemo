"""Scientific invariants of the independent TF3-compatible increment protocol."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from lagrangian_baselines.hvi3d.evaluation.metrics import (
    FrameMetrics,
    aggregate_cases,
    summarize_case,
)
from lagrangian_baselines.hvi3d.schema import FIELD_WIDTHS
from lagrangian_baselines.hvi3d.task import (
    HVI3DTask,
    loss_from_outputs,
)

from .helpers import references, states, statistics


def test_reference_scaling_and_nonlinear_transform_are_field_specific():
    task = HVI3DTask(statistics())
    current, following = states()
    refs = references()
    encoded = task.encode(current, refs)
    assert encoded.shape == (4, 18)
    torch.testing.assert_close(encoded[:, 6], torch.full((4,), 1.2))
    torch.testing.assert_close(
        encoded[:, 7], (torch.asinh(current[:, 7] / 2.5) - 0.2) / 1.3
    )
    torch.testing.assert_close(encoded[:, 14], (current[:, 14] - 0.2) / 1.3)
    torch.testing.assert_close(encoded[:, 15], current[:, 15])
    torch.testing.assert_close(encoded[:, 16], refs["object"].flatten().float())
    torch.testing.assert_close(encoded[:, 17], torch.ones(4))
    target = task.targets(current, following, refs)
    torch.testing.assert_close(target[:, 6], torch.full((4,), (0.25 / 10 - 0.2) / 1.3))
    torch.testing.assert_close(task.advance(current, target, refs), following)


def test_only_damage_is_projected_and_raw_output_is_supervised():
    task = HVI3DTask(statistics())
    current, following = states()
    refs = references()
    target = task.targets(current, following, refs)
    target[:, 15] = torch.tensor([-2.0, 0.1, 1.0, 4.0])
    target[:, 14] = -10.0
    predicted = task.advance(current, target, refs)
    torch.testing.assert_close(predicted[:, 15], torch.tensor([0.2, 0.3, 1.0, 1.0]))
    assert (predicted[:, 14] < 0).all()  # No extra eps_equiv/nonnegativity projection.
    loss, terms = loss_from_outputs(target, torch.zeros_like(target))
    torch.testing.assert_close(terms[-1], target[:, 15].square().mean())
    assert loss > 0


def test_energy_inverse_clamp_uses_denormalized_asinh_coordinate():
    task = HVI3DTask(statistics())
    current, _ = states()
    output = torch.zeros_like(current)
    output[:, 7] = 100
    predicted = task.advance(current, output, references())
    expected = current[:, 7] + torch.sinh(torch.tensor(25.0)) * 2.5
    torch.testing.assert_close(predicted[:, 7], expected)
    assert torch.isfinite(predicted).all()


def test_equal_fields_and_windows_with_unequal_chunk_gradient_accumulation():
    output = torch.cat(
        [
            torch.full((7, 11, width), float(i + 1))
            for i, width in enumerate(FIELD_WIDTHS)
        ],
        dim=-1,
    ).requires_grad_()
    target = torch.zeros_like(output)
    loss, _ = loss_from_outputs(output, target)
    assert loss.item() == pytest.approx(sum(i * i for i in range(1, 8)))
    loss.backward()
    reference_gradient = output.grad.clone()
    output.grad = None
    for window in range(7):
        for first, last in ((0, 3), (3, 11)):
            chunk_loss, _ = loss_from_outputs(
                output[window, first:last], target[window, first:last]
            )
            (chunk_loss * ((last - first) / 11) / 7).backward()
    torch.testing.assert_close(output.grad, reference_gradient)


def test_real_frozen_statistics_roundtrip_when_available():
    path = Path(
        "/home/jade/Projects/Transolver-3/output/hvi3d_seven_field/normalization.json"
    )
    if not path.is_file():
        pytest.skip("Optional host's frozen TF3 normalization artifact is unavailable")
    metadata = json.loads(path.read_text())
    task = HVI3DTask(metadata)
    current, following = states()
    encoded = task.encode(current, references())
    target = task.targets(current, following, references())
    assert torch.isfinite(encoded).all() and torch.isfinite(target).all()
    torch.testing.assert_close(
        task.advance(current, target, references()), following, rtol=2e-3, atol=2e-3
    )


def test_frame_reductions_precede_case_rms_and_case_macro_average():
    target = np.ones((5, 16), dtype=np.float64)
    prediction = target.copy()
    prediction[:, :3] = 1.045  # pos normalized error 1
    target[:, -1], prediction[:, -1] = 0.0, 0.035  # damage normalized error 1
    full = FrameMetrics()
    full.update(prediction, target)
    chunked = FrameMetrics()
    chunked.update(prediction[:1], target[:1])
    chunked.update(prediction[1:], target[1:])
    a = full.report(1, 0.49e-6)
    b = chunked.report(1, 0.49e-6)
    assert b == pytest.approx(a)
    report = summarize_case("case_a", [a])
    assert report["avg"]["normalized_rms_state_error"] == pytest.approx(
        np.sqrt(2 / 7), rel=1e-7
    )
    zero = FrameMetrics()
    zero.update(target, target)
    second = summarize_case("case_b", [zero.report(1)])
    aggregate = aggregate_cases([report, second])
    assert aggregate["avg"]["normalized_rms_state_error"] == pytest.approx(
        np.sqrt(2 / 7) / 2, rel=1e-7
    )
    with pytest.raises(ValueError, match="frame zero"):
        summarize_case("wrong", [full.report(0)])
    with pytest.raises(ValueError, match="unique"):
        aggregate_cases([report, report])


def test_metric_subtraction_is_fp64_before_squaring():
    target = np.full((2, 16), np.float32(3e38), dtype=np.float32)
    prediction = -target
    reducer = FrameMetrics()
    reducer.update(prediction, target)
    assert reducer.report(1)["rel_l2_pos"] == pytest.approx(2)
