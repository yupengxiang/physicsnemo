"""Autoregressive full-resolution inference and FP64 physical-field scoring."""

import time
from contextlib import nullcontext
from pathlib import Path

import torch

from ..graph.radius import build_radius_graph, edge_features
from ..models.gns import predict_full_graph
from ..runtime.artifacts import write_json
from ..runtime.device import autocast, check_cpu_budget, memory_peaks, synchronize
from .export import PredictionExport
from .metrics import FrameMetrics, summarize_case
from .results import commit_case


@torch.no_grad()
def predict_frame(model, task, state, refs, gpu_refs, radius, config, device):
    """All nodes update after complete graph aggregation at each processor layer.

    Physical advancement remains on CPU: the measured GPU candidate did not
    reach the required end-to-end benefit. Static references stay on the GPU.
    """
    started = time.perf_counter()
    current = state.to(device)
    graph = build_radius_graph(
        current[:, :3].contiguous(), radius, query_chunk_size=config.query_chunk_size
    )
    synchronize(device)
    graph_seconds = time.perf_counter() - started
    began = time.perf_counter()
    inputs = task.encode(current, gpu_refs)
    edges = edge_features(current[:, :3], graph.edge_index, radius)
    with autocast(device, config.precision):
        outputs = predict_full_graph(
            model, inputs, edges, graph, config.edge_batch_size
        )
    outputs = outputs.float().cpu()
    forward_seconds = time.perf_counter() - began
    began = time.perf_counter()
    next_state = task.advance(state, outputs, refs)
    return next_state, {
        "nodes": graph.num_nodes,
        "edges": graph.num_edges,
        "graph_seconds": graph_seconds,
        "forward_seconds": forward_seconds,
        "advance_seconds": time.perf_counter() - began,
    }


def run_case(
    model,
    task,
    source,
    case,
    radius,
    config,
    device,
    directory,
    identity,
    *,
    export=False,
    progress_path=None,
):
    from ..data.source import InvalidCaseData

    if source.n_frames(case) < config.rollout_steps + 1:
        raise InvalidCaseData("Insufficient source frames for requested rollout")
    refs = source.read_references(case)
    gpu_refs = {key: value.to(device) for key, value in refs.items()}
    times = source.times(case)[: config.rollout_steps + 1]
    name = source.case_name(case)
    writer = (
        PredictionExport(
            Path(directory) / case,
            case,
            identity=identity,
            times=times,
            references=refs,
            particle_ids=source.particle_ids(case),
            case_name=name,
        )
        if export
        else None
    )
    with writer if writer is not None else nullcontext():
        if writer is not None and writer.skip:
            report = writer.metrics
        else:
            state = source.read_state(case, 0)
            frames, performance = [], []
            started = time.perf_counter()
            with torch.inference_mode():
                for frame in range(1, config.rollout_steps + 1):
                    if torch.device(device).type == "cuda":
                        torch.cuda.reset_peak_memory_stats(device)
                    began = time.perf_counter()
                    state, record = predict_frame(
                        model, task, state, refs, gpu_refs, radius, config, device
                    )
                    scorer = FrameMetrics()
                    score_started = time.perf_counter()
                    scorer.update(state.numpy(), source.read_state(case, frame).numpy())
                    frames.append(scorer.report(frame, times[frame]))
                    record["score_read_seconds"] = time.perf_counter() - score_started
                    if writer is not None:
                        writer.write_frame(frame, state)
                    record.update(
                        frame=frame,
                        elapsed_seconds=time.perf_counter() - began,
                        rss_bytes=check_cpu_budget(config.cpu_memory_limit_gib),
                        **memory_peaks(device),
                    )
                    performance.append(record)
                    if progress_path is not None:
                        write_json(progress_path, {"case_key": case, **record})
                    print(
                        f"{case} frame={frame}/{config.rollout_steps} edges={record['edges']}",
                        flush=True,
                    )
            report = {
                **summarize_case(case, frames),
                "elapsed_seconds": time.perf_counter() - started,
                "inference_performance": performance,
                "case_name": name,
                "num_particles": len(state),
            }
            if writer is not None:
                writer.finish(metrics=report)
    commit_case(directory, report, identity)
    return report
