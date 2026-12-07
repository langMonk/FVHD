"""What the Metal and CUDA kernels share: the bits of their flags, and for each point the
edges and random pairs that end at it, so that its thread can pull them in."""

import torch
from torch import Tensor

(
    LATE,
    CAUCHY,
    SHIFTED,
    AVERAGE,
    SPREAD,
    LIMIT,
    ETA_ON_DEVICE,
    COLUMN_WEIGHTS,
    EDGE_WEIGHTS,
    ONE_WAY,
) = (1 << bit for bit in range(10))


def inverse(ends: Tensor, n_points: int, kept: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """CSR of the positions in `ends` that hold each point, in increasing order. Positions
    outside `kept` sort last, counted as zero weights: bincount on MPS fills one bucket serially."""
    ends = ends.reshape(-1)
    weights = None if kept is None else kept.reshape(-1).to(torch.float32)
    starts = torch.zeros(n_points + 1, dtype=torch.int32, device=ends.device)
    starts[1:] = torch.bincount(ends, weights, minlength=n_points).long().cumsum(0)
    if kept is not None:
        ends = torch.where(kept.reshape(-1), ends, n_points)
    return starts, torch.argsort(ends, stable=True).to(torch.int32)


def reverse_edges(
    neighbors: Tensor, weights: Tensor | None, reactions: Tensor | None = None
) -> tuple[Tensor, Tensor, Tensor]:
    """For each point, the points that list it as a neighbour where `reactions` is set,
    and those edges' weights."""
    count, n_points = neighbors.shape
    starts, slots = inverse(neighbors, n_points, reactions)
    if weights is None:
        return starts, slots % n_points, torch.zeros(1, device=neighbors.device)
    edge_weights = weights.expand(count, n_points).reshape(-1)
    return starts, slots % n_points, edge_weights[slots.long()].contiguous()


def reverse_pool(pool: Tensor) -> tuple[Tensor, Tensor]:
    """For each pool row, the points that have each point as their partner."""
    rows, n_points = pool.shape
    lists = [inverse(pool[row], n_points) for row in range(rows)]
    return torch.stack([s for s, _ in lists]), torch.stack([p for _, p in lists])
