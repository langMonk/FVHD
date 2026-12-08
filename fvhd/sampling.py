from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from scipy.sparse import issparse
from torch import Tensor

MINKOWSKI_ORDERS = {
    "euclidean": 2,
    "l2": 2,
    "minkowski": 2,
    "sqeuclidean": 2,
    "manhattan": 1,
    "l1": 1,
    "cityblock": 1,
    "chebyshev": float("inf"),
}
TARGET_METRICS = (*MINKOWSKI_ORDERS, "cosine", "precomputed")
ROWS_PER_CHUNK = 65_536
COSINE_EPS = 1e-8


def random_partners(
    n_points: int,
    count: int,
    device: str | torch.device = "cpu",
    generator: torch.Generator | None = None,
    dtype: torch.dtype = torch.int64,
) -> Tensor:
    offsets = torch.randint(1, n_points, (count, n_points), device=device, generator=generator)
    return ((torch.arange(n_points, device=device) + offsets) % n_points).to(dtype)


def device_generator(source: torch.Generator | None, device: str) -> torch.Generator | None:
    if source is None:
        return None
    seed = torch.randint(torch.iinfo(torch.int32).max, (1,), generator=source)
    return torch.Generator(device=device).manual_seed(int(seed))


def original_distances(X: Tensor | Any, partners: Tensor, metric: str) -> Tensor:
    if issparse(X):
        return torch.from_numpy(_sparse_distances(X, partners.numpy(), metric))
    rows = [
        torch.stack(
            [
                _paired_distances(
                    X, partners[start : start + ROWS_PER_CHUNK, k].long(), metric, start
                )
                for k in range(partners.shape[1])
            ],
            dim=1,
        )
        for start in range(0, len(partners), ROWS_PER_CHUNK)
    ]
    return torch.cat(rows)


def _paired_distances(X: Tensor, partner: Tensor, metric: str, start: int) -> Tensor:
    points = X[start : start + len(partner)]
    if metric == "precomputed":
        return points[torch.arange(len(partner)), partner]
    other = X[partner]
    if metric == "cosine":
        return 1 - F.cosine_similarity(points, other, dim=1)
    distance = torch.linalg.vector_norm(points - other, ord=MINKOWSKI_ORDERS[metric], dim=1)
    return distance.square() if metric == "sqeuclidean" else distance


def _sparse_distances(X: Any, partners: NDArray, metric: str) -> NDArray:
    if metric == "precomputed":
        raise ValueError("rn_targets='distance' needs a dense matrix with metric='precomputed'")
    norms = None
    if metric == "cosine":
        norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
    starts = range(0, len(partners), ROWS_PER_CHUNK)
    columns = [
        np.concatenate(
            [
                _sparse_pairs(X, start, partners[start : start + ROWS_PER_CHUNK, k], metric, norms)
                for start in starts
            ]
        )
        for k in range(partners.shape[1])
    ]
    return np.stack(columns, axis=1)


def _sparse_pairs(
    X: Any, start: int, partner: NDArray, metric: str, norms: NDArray | None
) -> NDArray:
    points = slice(start, start + len(partner))
    if norms is not None:
        dots = np.asarray(X[points].multiply(X[partner]).sum(axis=1)).ravel()
        return 1 - dots / np.maximum(norms[points] * norms[partner], COSINE_EPS)
    difference = abs(X[points] - X[partner])
    order = MINKOWSKI_ORDERS[metric]
    if order == float("inf"):
        return difference.max(axis=1).toarray().ravel()
    distance = np.asarray(difference.power(order).sum(axis=1)).ravel() ** (1 / order)
    return distance**2 if metric == "sqeuclidean" else distance


def scaled_targets(distances: Tensor, exponent: float = 1.0) -> Tensor:
    powered = distances**exponent
    mean = powered.mean()
    return torch.where(mean > 0, powered / mean, torch.ones_like(distances))


class PartnerSampler:
    """Draws rows of a fixed pool of partners and their targets."""

    draws_per_block = 256
    shifted = False

    def __init__(
        self,
        partners: Tensor,
        targets: Tensor,
        count: int,
        every: int = 0,
        generator: torch.Generator | None = None,
    ) -> None:
        self.pool = partners
        self.targets = targets
        self.count = count
        self.every = every
        self.generator = generator
        self._blocks = torch.empty((0, count), dtype=torch.long, device=partners.device)
        first = torch.arange(count, device=partners.device)
        self.rows = first if len(partners) == count else self._next_rows()

    @classmethod
    def fixed(cls, partners: Tensor, targets: Tensor) -> "PartnerSampler":
        return cls(partners, targets, len(partners))

    def step_inputs(self) -> tuple[Tensor, Tensor, Tensor]:
        return self.pool, self.targets, self.rows

    def current(self) -> tuple[Tensor, Tensor | None]:
        return self.pool.index_select(0, self.rows), self.targets.index_select(0, self.rows)

    def draw(self, epoch: int) -> None:
        if self.every and epoch and not epoch % self.every and len(self.pool) > self.count:
            self.rows = self._next_rows()

    def _next_rows(self) -> Tensor:
        if len(self._blocks) == 0:
            scores = torch.rand(
                (self.draws_per_block, len(self.pool)),
                device=self.pool.device,
                generator=self.generator,
            )
            self._blocks = scores.argsort(dim=1)[:, : self.count].contiguous()
        rows, self._blocks = self._blocks[0], self._blocks[1:]
        return rows


class ShiftSampler:
    """Pairs each point with the ones `shift` places after it in a fixed random order.

    Every point has exactly one partner and one point that partners it per shift. The
    shifts are distinct and change every `every` epochs; all targets are 1.
    """

    draws_per_block = 256
    shifted = True

    def __init__(
        self,
        order: Tensor,
        count: int,
        every: int = 0,
        generator: torch.Generator | None = None,
    ) -> None:
        self.order = order
        self.position = torch.empty_like(order)
        self.position[order] = torch.arange(len(order), device=order.device, dtype=order.dtype)
        self.count = count
        self.every = every
        self.generator = generator
        self._blocks = torch.empty((0, count), dtype=order.dtype, device=order.device)
        self.shifts = self._next_shifts()

    @classmethod
    def random(
        cls,
        n_points: int,
        count: int,
        every: int,
        device: torch.device,
        dtype: torch.dtype,
        generator: torch.Generator | None = None,
        draws: torch.Generator | None = None,
    ) -> "ShiftSampler":
        order = torch.randperm(n_points, generator=generator).to(device, dtype)
        return cls(order, count, every, draws)

    def step_inputs(self) -> tuple[Tensor, Tensor, Tensor]:
        return self.order, self.position, self.shifts

    def current(self) -> tuple[Tensor, None]:
        return shifted_partners(self.order, self.position, self.shifts), None

    def draw(self, epoch: int) -> None:
        if self.every and epoch and not epoch % self.every:
            self.shifts = self._next_shifts()

    def _next_shifts(self) -> Tensor:
        if len(self._blocks) == 0:
            n_points, device = len(self.order), self.order.device
            spacing = max(1, (n_points - 1) // self.count)
            starts = torch.randint(
                n_points - 1, (self.draws_per_block, 1), device=device, generator=self.generator
            )
            offsets = torch.arange(self.count, device=device) * spacing
            blocks = (starts + offsets) % max(1, n_points - 1) + 1
            self._blocks = blocks.to(self.order.dtype)
        shifts, self._blocks = self._blocks[0], self._blocks[1:]
        return shifts


def shifted_partners(order: Tensor, position: Tensor, shifts: Tensor) -> Tensor:
    return order[(position + shifts[:, None]) % len(order)]
