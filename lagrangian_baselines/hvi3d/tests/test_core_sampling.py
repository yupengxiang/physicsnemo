"""Fixed grid cells preserve exact row identities and size-weighted sampling."""
# ruff: noqa: S101

from collections import Counter

import numpy as np
import pytest
import torch

from ..training.core_sampling import select_grid_core


def select(points, target=8, cell_size=1.0, anchor=None, **overrides):
    args = dict(seed=42, case_key="trajectory_000571", frame=6, draw=0)
    args.update(overrides)
    return select_grid_core(
        torch.as_tensor(points), target, cell_size, anchor=anchor, **args
    )


def assert_partition(points, target, cell_size):
    selections = []
    for anchor in range(len(points)):
        sample = select(points, target, cell_size, anchor)
        selections.append(sample)
        assert anchor in sample.core
        assert 1 <= sample.core_count <= target
        np.testing.assert_array_equal(sample.core, np.sort(sample.core))
    frequencies = Counter(tuple(sample.core.tolist()) for sample in selections)
    assert sorted(row for core in frequencies for row in core) == list(
        range(len(points))
    )
    assert all(len(core) == frequency for core, frequency in frequencies.items())
    values = np.arange(len(points), dtype=np.float64) ** 2
    estimate = np.mean([values[sample.core].mean() for sample in selections])
    assert estimate == pytest.approx(values.mean(), abs=1e-12, rel=1e-14)
    return selections


def test_fixed_origin_half_open_cells_handle_negative_and_exact_boundaries():
    points = np.zeros((9, 3), dtype=np.float64)
    points[:, 0] = [-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2]
    expected = {(0, 1), (2, 3), (4, 5), (6, 7), (8,)}
    samples = assert_partition(points, 9, 1.0)
    assert {tuple(sample.core.tolist()) for sample in samples} == expected
    for sample in samples:
        assert sample.depth == 0


@pytest.mark.parametrize("target,cell_size", [(1, 0.5), (3, 2.0), (8, 1.0), (100, 2.0)])
def test_exhaustive_anchors_form_disjoint_leaves_and_unbiased_core_means(
    target, cell_size
):
    points = np.random.default_rng(6).normal(size=(39, 3)).astype(np.float32)
    assert_partition(points, target, cell_size)


def test_same_cell_but_different_octants_give_expected_children():
    points = np.array(
        [
            [0.1, 0.2, 0.1],
            [0.3, 0.1, 0.3],
            [0.9, 0.1, 0.3],
            [0.1, 0.9, 0.3],
            [0.1, 0.2, 0.9],
        ],
        dtype=np.float64,
    )
    root = select(points, target=10, anchor=0)
    child = root.split()
    assert child.core.tolist() == [0, 1]
    assert child.depth == 1


def test_empty_octants_are_skipped_without_returning_identical_core():
    points = np.array(
        [[0.1, 0.1, 0.1], [0.11, 0.1, 0.1], [0.12, 0.1, 0.1], [0.13, 0.1, 0.1]],
        dtype=np.float64,
    )
    root = select(points, target=10, anchor=0)
    child = root.split()
    assert 0 < child.core_count < root.core_count
    assert child.depth > 1
    assert child.anchor == 0


def test_coincident_points_split_by_row_and_finish_without_knn():
    points = np.zeros((17, 3), dtype=np.float32)
    samples = assert_partition(points, 3, 0.005)
    assert all(sample.row_id_splits > 0 for sample in samples)
    leaf = select(points, target=20, cell_size=0.005, anchor=16)
    while leaf.core_count > 1:
        parent = leaf
        leaf = leaf.split()
        assert set(leaf.core.tolist()) < set(parent.core.tolist())
        assert leaf.anchor == 16
    with pytest.raises(ValueError, match="singleton"):
        leaf.split()


def test_near_coincident_points_cannot_refine_forever():
    points = np.zeros((11, 3), dtype=np.float64)
    points[:, 0] = np.arange(11) * 1e-100
    samples = assert_partition(points, 2, 1.0)
    assert all(sample.grid_depth <= 52 for sample in samples)
    assert all(sample.row_id_splits > 0 for sample in samples)


def test_coordinate_snapshot_is_independent_of_caller_mutation():
    points = torch.from_numpy(np.random.default_rng(8).uniform(0, 1, (31, 3)))
    sample = select(points, target=40, anchor=7)
    expected = sample.split().core
    points.fill_(999)
    np.testing.assert_array_equal(sample.split().core, expected)


@pytest.mark.parametrize(
    "cell_size", [0, -1, True, float("nan"), float("inf"), "0.005"]
)
def test_invalid_cell_size(cell_size):
    with pytest.raises(ValueError, match="cell_size"):
        select(np.zeros((4, 3)), cell_size=cell_size)


@pytest.mark.parametrize("target", [0, -1, True, 1.5])
def test_invalid_target(target):
    with pytest.raises(ValueError, match="target_size"):
        select(np.zeros((4, 3)), target=target)


@pytest.mark.parametrize("anchor", [-1, 4, True, 1.5])
def test_invalid_anchor(anchor):
    with pytest.raises(ValueError, match="anchor"):
        select(np.zeros((4, 3)), anchor=anchor)


@pytest.mark.parametrize(
    "points",
    [
        np.empty((0, 3)),
        np.zeros((2, 2)),
        np.full((2, 3), np.nan),
        np.full((2, 3), np.inf),
        np.full((2, 3), 2.0**50),
    ],
)
def test_invalid_positions(points):
    with pytest.raises(ValueError, match="positions"):
        select(points)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_grid_matches_cpu_on_boundaries_duplicates_and_refinement():
    points = (
        np.random.default_rng(82).uniform(-0.02, 0.02, (1009, 3)).astype(np.float32)
    )
    points[:50] = 0.005
    for anchor in (0, 51, 100, 500, 1008):
        cpu = select(points, target=30, cell_size=0.005, anchor=anchor)
        gpu = select(
            torch.tensor(points, device="cuda:0"),
            target=30,
            cell_size=0.005,
            anchor=anchor,
        )
        torch.testing.assert_close(cpu.core, gpu.core.cpu(), rtol=0, atol=0)
        while cpu.core_count > 1:
            cpu, gpu = cpu.split(), gpu.split()
            torch.testing.assert_close(cpu.core, gpu.core.cpu(), rtol=0, atol=0)
            assert cpu.depth == gpu.depth
