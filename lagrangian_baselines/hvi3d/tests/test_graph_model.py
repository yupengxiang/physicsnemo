"""Strict topology and complete receptive-field output/gradient invariants."""

import copy
import math

import numpy as np
import pytest
import torch

from ..graph import radius as radius_module
from ..graph.halo import core_halo
from ..graph.radius import build_radius_graph, edge_features, make_graph
from ..models.gns import ModelSpec, build_model, predict_full_graph
from .helpers import dense_graph, oracle_halo

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires visible CUDA")


@pytest.fixture(autouse=True)
def threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA)])
@pytest.mark.parametrize("hops", [0, 1, 10])
def test_incoming_multigraph_closure_and_core_order(device, hops):
    rng = np.random.default_rng(147)
    fixtures = [
        torch.tensor(
            [[i + 1, i] for i in range(14)] + [[i, i] for i in range(15)] + [[1, 0]]
        ).T
    ]
    fixtures += [torch.from_numpy(rng.integers(0, 18, size=(2, 140))) for _ in range(3)]
    for pairs in fixtures:
        graph = make_graph(pairs.to(device), 20)
        expected_order = np.argsort(pairs[1].numpy(), kind="stable")
        np.testing.assert_array_equal(graph.edge_index.cpu(), pairs[:, expected_order])
        core = torch.tensor([19, 1, 0], device=device)
        original = graph.edge_index.clone()
        rows, _, edges, local = oracle_halo(graph, core, hops)
        result = core_halo(graph, core, hops)
        assert result.node_ids.tolist() == rows
        assert result.core_local.tolist() == local
        torch.testing.assert_close(result.graph.edge_index.cpu(), edges, rtol=0, atol=0)
        torch.testing.assert_close(graph.edge_index, original, rtol=0, atol=0)


@CUDA
@pytest.mark.parametrize("radius,offset", [(1.0, 0.0), (0.0004, 0.2), (0.3, 1e5)])
def test_warp_strict_topology_and_order(radius, offset):
    points = np.random.default_rng(782).normal(size=(24, 3)).astype(np.float32) * radius
    points[0] = points[3] = 0
    points[1] = [radius, 0, 0]
    points[2] = [np.nextafter(np.float32(radius), np.float32(0)), 0, 0]
    points += np.float32(offset)
    xyz = torch.from_numpy(points).cuda()
    graph = build_radius_graph(xyz, radius, query_chunk_size=7)
    oracle = dense_graph(xyz, radius)
    torch.testing.assert_close(
        torch.sort(graph.edge_index[1] * len(xyz) + graph.edge_index[0]).values,
        torch.sort(oracle.edge_index[1] * len(xyz) + oracle.edge_index[0]).values,
        rtol=0,
        atol=0,
    )
    # Preserve candidate traversal order while an independent CPU predicate filters it.
    from physicsnemo.nn.functional.neighbors.radius_search import radius_search

    parts = []
    for begin in range(0, len(xyz), 7):
        found = (
            radius_search(
                xyz,
                xyz[begin : begin + 7],
                radius_module._candidate_radius(xyz, radius),
                max_points=None,
                implementation="warp",
            )
            .cpu()
            .numpy()
        )
        src, dst = found[1], found[0] + begin
        delta = points[dst].astype(np.float64) - points[src].astype(np.float64)
        keep = np.einsum("ij,ij->i", delta, delta) < radius * radius
        parts.append(np.stack((src[keep], dst[keep])))
    expected = np.concatenate(parts, axis=1)
    expected = expected[:, np.argsort(expected[1], kind="stable")]
    np.testing.assert_array_equal(graph.edge_index.cpu(), expected)


@CUDA
def test_dense_coincident_no_cap_and_empty():
    graph = build_radius_graph(torch.zeros(65, 3, device="cuda"), 1.0)
    assert graph.num_edges == 65**2
    assert torch.bincount(graph.edge_index[1], minlength=65).tolist() == [65] * 65
    graph = build_radius_graph(torch.empty(0, 3, device="cuda"), 1.0)
    assert graph.num_nodes == 0 and graph.edge_index.shape == (2, 0)


@CUDA
@pytest.mark.parametrize(
    "radius,boundary", [(1.0, [1, 0, 0]), (math.sqrt(2), [1, 1, 0])]
)
def test_fp64_boundary_uses_cpu_oracle(radius, boundary, monkeypatch):
    points = np.array([[0, 0, 0], boundary, [0, 0, 0], [3, 3, 3]], dtype=np.float64)
    dst, src = np.indices((len(points), len(points))).reshape(2, -1)
    delta = points[dst] - points[src]
    keep = np.einsum("ij,ij->i", delta, delta) < radius * radius
    boundary_count = []
    original = radius_module._strict_candidate_mask

    def observe_cpu_boundary(points, src, dst, radius):
        boundary_count.append(len(src))
        return original(points, src, dst, radius)

    monkeypatch.setattr(radius_module, "_strict_candidate_mask", observe_cpu_boundary)
    actual = radius_module.gpu_strict_candidate_edges(
        torch.tensor(points, device="cuda"),
        torch.tensor(src, device="cuda"),
        torch.tensor(dst, device="cuda"),
        radius,
    )
    np.testing.assert_array_equal(actual.cpu(), np.stack((src[keep], dst[keep])))
    assert sum(boundary_count) > 0


def test_cpu_strict_mask_keeps_only_interior_edges():
    points = np.zeros((4, 3), dtype=np.float64)
    points[:, 0] = [0, 1, np.nextafter(1.0, 0.0), np.nextafter(1.0, 2.0)]
    keep = radius_module._strict_candidate_mask(
        points, np.zeros(4, dtype=np.int64), np.arange(4), 1.0
    )
    np.testing.assert_array_equal(keep, [True, False, True, False])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA)])
def test_ten_hop_model_outputs_all_parameter_and_input_gradients(device):
    torch.manual_seed(9)
    spec = ModelSpec(8, 8, 8, 10)
    full = build_model(spec).to(device)
    local = copy.deepcopy(full)
    graph = make_graph(
        torch.tensor(
            [[i, i] for i in range(31)]
            + [[i + 1, i] for i in range(30)]
            + [[i, i + 1] for i in range(30)],
            device=device,
        ).T,
        31,
    )
    core = torch.tensor([15], device=device)
    halo = core_halo(graph, core, 10)
    _, edge_ids, _, _ = oracle_halo(graph, core, 10)
    nodes = torch.randn(31, 18, device=device, requires_grad=True)
    edges = torch.randn(graph.num_edges, 4, device=device, requires_grad=True)
    local_nodes = nodes.detach()[halo.node_ids].clone().requires_grad_()
    local_edges = edges.detach()[edge_ids].clone().requires_grad_()
    a = full(nodes, edges, graph)[core]
    b = local(local_nodes, local_edges, halo.graph)[halo.core_local]
    torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)
    a.square().sum().backward()
    b.square().sum().backward()
    for left, right in zip(full.parameters(), local.parameters()):
        torch.testing.assert_close(left.grad, right.grad, rtol=3e-5, atol=3e-6)
    torch.testing.assert_close(
        nodes.grad[halo.node_ids], local_nodes.grad, rtol=3e-5, atol=3e-6
    )
    torch.testing.assert_close(
        edges.grad[edge_ids], local_edges.grad, rtol=3e-5, atol=3e-6
    )


def test_nine_hops_cannot_supply_ten_rounds():
    graph = make_graph(torch.tensor([[i + 1, i] for i in range(11)]).T, 12)

    def propagate(halo):
        x = (halo.node_ids == 10).float()
        for _ in range(10):
            updated = torch.zeros_like(x)
            updated.index_add_(0, halo.graph.edge_index[1], x[halo.graph.edge_index[0]])
            x = updated
        return x[halo.core_local].item()

    core = torch.tensor([0])
    assert propagate(core_halo(graph, core, 10)) == 1
    assert propagate(core_halo(graph, core, 9)) == 0


@pytest.mark.parametrize("edges", [0, 47])
def test_bounded_inference_workspace_is_native_fp32_and_read_only(edges):
    torch.manual_seed(81)
    model = build_model(ModelSpec(16, 16, 16, 10)).eval()
    graph = make_graph(torch.randint(0, 10, (2, edges)), 11)
    nodes = torch.randn(11, 18)
    features = torch.randn(edges, 4)
    before = copy.deepcopy(model.state_dict())
    with torch.no_grad():
        expected = model(nodes, features, graph)
        actual = predict_full_graph(model, nodes, features, graph, 13)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key], atol=0, rtol=0)
    with pytest.raises(RuntimeError, match="inference-only"):
        predict_full_graph(model, nodes, features, graph, 13)


def test_default_model_size_and_edge_features():
    model = build_model()
    assert sum(p.numel() for p in model.parameters()) == 1794320
    pos = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    features = edge_features(pos, torch.tensor([[0, 1], [1, 1]]), 2.0)
    torch.testing.assert_close(
        features[:, :3], torch.tensor([[0.5, 0.0, 0.0], [0.0, 0.0, 0.0]])
    )
    torch.testing.assert_close(features[:, 3], torch.exp(torch.tensor([-0.25, 0.0])))
