import torch
import torch.nn.functional as F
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


def original_distances(X: Tensor, partners: Tensor, metric: str) -> Tensor:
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


def scaled_targets(distances: Tensor) -> Tensor:
    mean = distances.mean()
    return torch.where(mean > 0, distances / mean, torch.ones_like(distances))


class PartnerSampler:
    draws_per_block = 256

    def __init__(
        self,
        partners: Tensor,
        targets: Tensor,
        count: int,
        every: int = 0,
        generator: torch.Generator | None = None,
        fresh: bool = False,
    ) -> None:
        self.pool = partners
        self.targets = targets
        self.count = count
        self.every = every
        self.generator = generator
        self.fresh = fresh
        self._first_rows = torch.arange(count, device=partners.device)
        self._blocks = torch.empty((0, count), dtype=torch.long, device=partners.device)
        self.rows = self._first_rows if fresh or len(partners) == count else self._next_rows()

    @classmethod
    def fixed(cls, partners: Tensor, targets: Tensor) -> "PartnerSampler":
        return cls(partners, targets, len(partners))

    @classmethod
    def random(
        cls,
        n_points: int,
        count: int,
        every: int,
        device: torch.device,
        dtype: torch.dtype,
        generator: torch.Generator | None = None,
    ) -> "PartnerSampler":
        partners = random_partners(n_points, count, device, generator, dtype)
        targets = torch.ones(partners.shape, device=device)
        return cls(partners, targets, count, every, generator, fresh=True)

    def current(self) -> tuple[Tensor, Tensor]:
        return self.pool.index_select(0, self.rows), self.targets.index_select(0, self.rows)

    def draw(self, epoch: int) -> None:
        if not self.every or not epoch or epoch % self.every:
            return
        if self.fresh:
            self.pool = random_partners(
                self.pool.shape[1], self.count, self.pool.device, self.generator, self.pool.dtype
            )
        elif len(self.pool) > self.count:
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
