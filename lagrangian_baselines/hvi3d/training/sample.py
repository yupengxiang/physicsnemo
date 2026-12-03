"""Prepare one local core with its full receptive field, then compute its loss."""

import time
from dataclasses import dataclass

import torch
from torch_geometric.data import Data

from ..graph.halo import core_halo
from ..graph.partition import select_grid_core
from ..graph.radius import build_radius_graph, edge_features
from ..runtime.device import autocast, check_cpu_budget, synchronize
from ..task import loss_from_outputs


@dataclass
class LocalBatch:
    graph: Data
    node_features: torch.Tensor
    edge_features: torch.Tensor
    core_indices: torch.Tensor
    targets: torch.Tensor
    metadata: dict
    precision: str


def prepare_sample(source, task, sample_key, config, device, *, profile=False):
    case, frame, draw = sample_key
    started = time.perf_counter()
    positions = source.read_positions(case, frame).to(device)
    if profile:
        synchronize(device)
    timings = {"read_positions_seconds": time.perf_counter() - started}
    began = time.perf_counter()
    selection = select_grid_core(
        positions,
        config.core_target_size,
        config.grid_cell_size,
        config.seed,
        case,
        frame,
        draw,
    )
    core = selection.core
    anchor, depth = selection.anchor, selection.depth
    del selection
    if profile:
        synchronize(device)
    timings["partition_seconds"] = time.perf_counter() - began
    began = time.perf_counter()
    graph = build_radius_graph(
        positions, config.radius, query_chunk_size=config.query_chunk_size
    )
    if profile:
        synchronize(device)
    timings["graph_seconds"] = time.perf_counter() - began
    nodes, edges = graph.num_nodes, graph.num_edges
    began = time.perf_counter()
    halo = core_halo(graph, core, hops=config.processor_steps)
    if profile:
        synchronize(device)
    timings["halo_seconds"] = time.perf_counter() - began
    del graph, positions
    began = time.perf_counter()
    rows = halo.node_ids.cpu().numpy()
    core_rows = core.cpu().numpy()
    state = source.read_state_rows(case, frame, rows).to(device)
    next_state = source.read_state_rows(case, frame + 1, core_rows).to(device)
    refs = {
        key: value.to(device)
        for key, value in source.read_references_rows(case, rows).items()
    }
    local_core = halo.core_local
    targets = task.targets(
        state[local_core],
        next_state,
        {key: value[local_core] for key, value in refs.items()},
    )
    node_inputs = task.encode(state, refs)
    edge_inputs = edge_features(state[:, :3], halo.graph.edge_index, config.radius)
    if profile:
        synchronize(device)
    timings["read_encode_seconds"] = time.perf_counter() - began
    metadata = dict(
        case_key=case,
        frame=frame,
        draw=draw,
        nodes=nodes,
        edges=edges,
        supervised_nodes=len(core),
        context_nodes=halo.graph.num_nodes,
        context_edges=halo.graph.num_edges,
        anchor=anchor,
        partition_depth=depth,
        **(timings if profile else {}),
        rss_bytes=check_cpu_budget(config.cpu_memory_limit_gib),
    )
    return LocalBatch(
        halo.graph,
        node_inputs,
        edge_inputs,
        local_core,
        targets,
        metadata,
        config.precision,
    )


def forward_loss(model, batch):
    with autocast(batch.node_features.device, batch.precision):
        outputs = model(batch.node_features, batch.edge_features, batch.graph)
    return loss_from_outputs(outputs[batch.core_indices].float(), batch.targets)
