"""Complete incoming-hop context via the PyG operation used by NVIDIA examples."""

from dataclasses import dataclass

import torch
from torch_geometric.data import Data
from torch_geometric.utils import k_hop_subgraph


@dataclass(frozen=True)
class HaloGraph:
    graph: Data
    node_ids: torch.Tensor
    core_local: torch.Tensor


@torch.no_grad()
def core_halo(graph, core_nodes, hops=10):
    nodes, edges, core_local, _ = k_hop_subgraph(
        core_nodes.to(device=graph.edge_index.device, dtype=torch.int64),
        hops,
        graph.edge_index,
        num_nodes=graph.num_nodes,
        relabel_nodes=True,
        flow="source_to_target",
        directed=False,
    )
    return HaloGraph(
        Data(edge_index=edges, num_nodes=len(nodes)),
        nodes,
        core_local,
    )
