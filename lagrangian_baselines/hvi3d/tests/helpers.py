"""Small independent scientific oracles and synthetic data fixtures."""

import json

import h5py
import numpy as np
import torch

from ..graph.radius import make_graph
from ..schema import FIELD_SPECS
from ..task import MASS_REFERENCE, NORMALIZATION_SCHEMA


def statistics():
    variables = {}
    for delta in (False, True):
        for name, _, width in FIELD_SPECS[:-1]:
            if name == "density" and not delta:
                continue
            kind = {"density": "linear", "energy": "asinh"}.get(name, "raw")
            values = {"mean": [0.2] * width, "std": [1.3] * width}
            if kind == "asinh":
                values["reference_scale"] = [2.5] * width
            variables[("d_" if delta else "") + name] = {kind: values}
    return {"schema": NORMALIZATION_SCHEMA, "variables": variables}


def references(n=4):
    return {
        "object": torch.arange(n).remainder(2).reshape(-1, 1),
        "mass_initial": torch.full((n, 1), MASS_REFERENCE),
        "density_initial": torch.full((n, 1), 10.0),
    }


def states(n=4):
    current = torch.linspace(-1, 1, n * 16).reshape(n, 16)
    current[:, 6] = 12.0
    current[:, 7] = 3.0
    current[:, -1] = 0.2
    target = current + 0.25
    target[:, -1] = 0.4
    return current, target


def make_canonical(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    keys = ["trajectory_000002", "trajectory_000001"]
    ids = np.array([42, 13, 7, 9], dtype=np.int64)
    times = np.array([0.0, 0.49e-6, 1.01e-6], dtype=np.float64)
    with h5py.File(root / "dataset.h5", "w") as index:
        for key in keys:
            with h5py.File(root / f"{key}.h5", "w") as case:
                group = case.create_group(key)
                for _, name, width in FIELD_SPECS:
                    values = (
                        np.arange(3 * 4 * width, dtype=np.float32).reshape(3, 4, width)
                        / 10
                    )
                    if name == "damage":
                        values = np.linspace(0, 1, 12, dtype=np.float32).reshape(
                            3, 4, 1
                        )
                    group.create_dataset(name, data=values)
                group.create_dataset("particle_id", data=ids.reshape(-1, 1))
                group.create_dataset(
                    "object", data=np.array([1, 0, 1, 0]).reshape(-1, 1)
                )
                group.create_dataset(
                    "mass_initial", data=np.full((4, 1), 2e-8, dtype=np.float32)
                )
                group.create_dataset(
                    "density_initial", data=np.full((4, 1), 2700, dtype=np.float32)
                )
                group.create_dataset("times", data=times)
                group.create_dataset("case_name", data="physical_case")
            index[key] = h5py.ExternalLink(f"{key}.h5", f"/{key}")
    (root / "train.json").write_text(json.dumps(keys))
    return root, keys, ids, times


def dense_graph(positions, radius):
    points = positions.detach().cpu().double().numpy()
    difference = points[:, None, :] - points[None, :, :]
    destination, source = np.where(
        np.einsum("ijk,ijk->ij", difference, difference) < radius * radius
    )
    return make_graph(
        torch.from_numpy(np.stack((source, destination))).to(positions.device),
        len(points),
    )


def oracle_halo(graph, core, hops):
    pairs = graph.edge_index.T.cpu().tolist()
    selected = set(core.cpu().tolist())
    for _ in range(hops):
        selected |= {src for src, dst in pairs if dst in selected}
    rows = sorted(selected)
    edge_ids = [
        i for i, (src, dst) in enumerate(pairs) if src in selected and dst in selected
    ]
    mapping = {row: i for i, row in enumerate(rows)}
    edges = (
        torch.tensor(
            [[mapping[pairs[i][0]], mapping[pairs[i][1]]] for i in edge_ids],
            dtype=torch.int64,
        )
        .reshape(-1, 2)
        .T
    )
    return rows, edge_ids, edges, [mapping[row] for row in core.cpu().tolist()]


class MemorySource:
    def __init__(self, count=61):
        self.current, self.following = states(count)
        self.current[:, :3] = 0
        self.current[:, 0] = torch.arange(count) * 0.5
        self.following[:, :3] = self.current[:, :3] + 0.1
        self.refs = references(count)

    def read_positions(self, case, frame):
        return self.current[:, :3].contiguous().clone()

    def read_state_rows(self, case, frame, rows):
        return (self.current if frame == 0 else self.following)[
            torch.as_tensor(rows)
        ].clone()

    def read_references_rows(self, case, rows):
        return {
            key: value[torch.as_tensor(rows)].clone()
            for key, value in self.refs.items()
        }
