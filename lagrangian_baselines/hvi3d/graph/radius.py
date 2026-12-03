"""Complete strict-radius CUDA topology; no neighbor cap or edge budget."""

import numpy as np
import torch
from torch_geometric import EdgeIndex
from torch_geometric.data import Data


def make_graph(edge_index, num_nodes):
    """Native PyG graph with stable destination order and unmerged duplicate edges."""
    index = EdgeIndex(
        edge_index.long().contiguous(), sparse_size=(num_nodes, num_nodes)
    )
    edges = index.sort_by("col", stable=True).values.as_tensor()
    return Data(edge_index=edges, num_nodes=num_nodes)


def _candidate_radius(pos: torch.Tensor, radius: float) -> float:
    """Expand a float32 Warp search conservatively; this is not the graph radius.

    The supported envelope is 2**-30 <= radius <= 2**30 and
    max(abs(coordinate)) / radius <= 2**20. This keeps squared distances finite
    and hash-cell indices far inside int32. In that envelope, an 8*eps32*(M+r)
    margin covers float32 subtraction/dot rounding and query-box q +/- r
    rounding at coordinate scale M. Radius-only relative padding cannot cover
    the latter when M >> r. Upward float32 rounding preserves the margin when
    the official kernel casts its radius argument.

    For the hash grid, multiplication by its shared positive inverse cell width
    and floor are monotone: enclosing each reference coordinate in the rounded
    query box also encloses its cell. This argument assumes the current Warp
    float32 hash-grid/dot implementation, not arbitrary future search kernels.
    The final graph always uses the original radius and CPU FP64 predicate.
    """
    if pos.dtype != torch.float32:
        raise ValueError("Warp candidate bounds require float32 positions")
    scale = float(pos.detach().abs().max().item()) if pos.numel() else 0.0
    if not (2.0**-30 <= radius <= 2.0**30) or scale / radius > 2.0**20:
        raise ValueError(
            "Warp conservative candidate search is outside its supported range: "
            "require 2**-30 <= radius <= 2**30 and max_abs_coordinate/radius "
            f"<= 2**20; got radius={radius}, max_abs_coordinate={scale}. "
        )
    expanded = radius + 8.0 * np.finfo(np.float32).eps * (scale + radius)
    return float(np.nextafter(np.float32(expanded), np.float32(np.inf)))


def _strict_candidate_edges(
    points: np.ndarray, src: np.ndarray, dst: np.ndarray, radius: float
) -> np.ndarray:
    """Apply precisely the scipy path's NumPy FP64 predicate to candidates."""
    if points.dtype != np.float64:
        raise ValueError("Strict candidate filtering requires float64 coordinates")
    delta = points[dst] - points[src]
    keep = np.einsum("ij,ij->i", delta, delta) < radius * radius
    return np.stack((src[keep], dst[keep]))


@torch.no_grad()
def gpu_strict_candidate_edges(points64, src, dst, radius, *, statistics=None):
    """FP64 strict filter with CPU resolution of all near-boundary decisions.

    Float32 coordinates convert exactly to FP64. In the supported Warp radius
    envelope all squared distances are far from FP64 overflow/underflow. The
    sum contains only three nonnegative squared differences; 64 eps64 relative
    slack safely covers ordinary FP64 operation/reduction-order differences.
    Borderline candidates use precisely the reference CPU einsum predicate.
    No full edge list or full coordinate array is transferred to CPU here.
    """
    if points64.dtype != torch.float64 or points64.device.type != "cuda":
        raise ValueError("GPU strict filtering requires CUDA float64 coordinates")
    src = src.to(dtype=torch.int64)
    dst = dst.to(dtype=torch.int64)
    delta = points64[dst] - points64[src]
    distance2 = delta.square().sum(dim=1)
    radius2 = radius * radius
    tolerance = (
        64
        * torch.finfo(torch.float64).eps
        * torch.maximum(
            distance2,
            torch.full((), radius2, dtype=torch.float64, device=distance2.device),
        )
    )
    ambiguous = torch.nonzero((distance2 - radius2).abs() <= tolerance).flatten()
    keep = distance2 < radius2
    if ambiguous.numel():
        # Reindex only ambiguous edge endpoints into a compact CPU point array.
        # The arithmetic inputs and reference NumPy reduction remain identical.
        a_src = src[ambiguous]
        a_dst = dst[ambiguous]
        compact_points = (
            torch.cat((points64[a_src], points64[a_dst]), dim=0).cpu().numpy()
        )
        count = ambiguous.numel()
        cpu_src = np.arange(count, dtype=np.int64)
        cpu_dst = cpu_src + count
        exact = _strict_candidate_edges(compact_points, cpu_src, cpu_dst, radius)
        exact_keep = np.zeros(count, dtype=bool)
        exact_keep[exact[0]] = True
        keep[ambiguous] = torch.from_numpy(exact_keep).to(device=keep.device)
    if statistics is not None:
        statistics["candidate_edges"] = statistics.get("candidate_edges", 0) + len(src)
        statistics["ambiguous_edges"] = (
            statistics.get("ambiguous_edges", 0) + ambiguous.numel()
        )
        statistics["cpu_boundary_endpoint_coordinates"] = (
            statistics.get("cpu_boundary_endpoint_coordinates", 0)
            + 2 * ambiguous.numel()
        )
        statistics["full_edge_d2h_during_construction"] = False
    return torch.stack((src[keep], dst[keep]))


@torch.no_grad()
def build_radius_graph(pos, radius, *, query_chunk_size=2_000_000, statistics=None):
    if (
        pos.device.type != "cuda"
        or pos.dtype != torch.float32
        or pos.ndim != 2
        or pos.shape[1] != 3
    ):
        raise ValueError("Radius search requires CUDA float32 [N, 3] positions")
    if not torch.isfinite(pos).all():
        raise FloatingPointError("Non-finite graph positions")
    from physicsnemo.nn.functional.neighbors.radius_search import radius_search

    points = pos.detach().contiguous()
    candidate_radius = _candidate_radius(points, radius)
    points64 = points.to(torch.float64)
    chunks = []
    for begin in range(0, len(points), query_chunk_size):
        end = min(begin + query_chunk_size, len(points))
        found = radius_search(
            points,
            points[begin:end],
            candidate_radius,
            max_points=None,
            implementation="warp",
        )
        for edge_begin in range(0, found.shape[1], 1_000_000):
            indices = found[:, edge_begin : edge_begin + 1_000_000]
            chunk = gpu_strict_candidate_edges(
                points64,
                indices[1],
                indices[0].to(torch.int64) + begin,
                radius,
                statistics=statistics,
            )
            chunks.append(chunk)
        del found
    edges = (
        torch.cat(chunks, dim=1)
        if chunks
        else torch.empty((2, 0), dtype=torch.int64, device=points.device)
    )
    result = make_graph(edges, len(points))
    if statistics is not None:
        statistics["strict_edges"] = result.num_edges
        statistics["candidate_radius"] = candidate_radius
        statistics["radius"] = radius
        statistics["device"] = str(points.device)
    return result


def edge_features(
    pos: torch.Tensor, edge_index: torch.Tensor, radius: float
) -> torch.Tensor:
    """Return normalized displacement and Gaussian distance, in edge order."""
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError("positions must have shape (N, 3)")
    if edge_index.device != pos.device:
        raise ValueError("positions and edge_index must be on the same device")
    displacement = (pos[edge_index[1]] - pos[edge_index[0]]) / radius
    weight = torch.exp(-displacement.square().sum(-1, keepdim=True))
    return torch.cat((displacement, weight), dim=-1)
