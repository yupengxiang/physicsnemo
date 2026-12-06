"""Check the installed native GNN runtime without inventing package provenance."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--gpu", help="Optional physical GPU index or UUID; default checks CPU"
    )
    args = parser.parse_args(argv)
    if args.gpu is not None:
        from ..runtime.device import wait_for_idle_gpus

        os.environ["CUDA_VISIBLE_DEVICES"] = wait_for_idle_gpus([args.gpu])[0]["uuid"]
    import torch
    import torch_scatter
    from torch_geometric.data import Data

    from ..models.gns import ModelSpec, build_model
    from ..runtime.files import write_json
    from ..runtime.provenance import provenance

    device = "cuda:0" if args.gpu is not None else "cpu"
    torch.set_num_threads(2)
    torch.manual_seed(42)
    values = torch.tensor([1.0, 3.0, 2.0, 5.0], device=device, requires_grad=True)
    groups = torch.tensor([0, 0, 1, 1], device=device)
    maxima = torch_scatter.scatter(values, groups, dim=0, reduce="max")
    torch.testing.assert_close(maxima, torch.tensor([3.0, 5.0], device=device))
    maxima.sum().backward()
    torch.testing.assert_close(
        values.grad, torch.tensor([0.0, 1.0, 0.0, 1.0], device=device)
    )
    model = build_model(ModelSpec(16, 16, 16, 2)).to(device)
    nodes = torch.randn(6, 18, device=device, requires_grad=True)
    edges = torch.randn(6, 4, device=device, requires_grad=True)
    index = torch.stack(
        (torch.arange(6, device=device), torch.arange(6, device=device).roll(1))
    )
    prediction = model(nodes, edges, Data(edge_index=index, num_nodes=6))
    prediction.square().mean().backward()
    if not all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    ):
        raise FloatingPointError("Nonfinite or missing native MGN gradients")
    metadata = importlib.metadata.distribution("torch-scatter").read_text(
        "direct_url.json"
    )
    report = {
        "status": "passed",
        "device": device,
        "provenance": provenance(),
        "torch_cuda": torch.version.cuda,
        "torch_scatter_compiled_cuda": torch.ops.torch_scatter.cuda_version(),
        "torch_scatter_source": json.loads(metadata)
        if metadata
        else {
            "status": "unknown",
            "reason": "installed distribution has no direct_url.json",
        },
        "checks": ["scatter max forward/backward", "native MGN forward/backward"],
    }
    write_json(args.output, report)
    print(json.dumps(report, indent=2))
    return 0
