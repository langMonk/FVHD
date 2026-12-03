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


def random_partners(
    n_points: int,
    count: int,
    device: str = "cpu",
    generator: torch.Generator | None = None,
) -> Tensor:
    offsets = torch.randint(1, n_points, (n_points, count), device=device, generator=generator)
    return (torch.arange(n_points, device=device)[:, None] + offsets) % n_points


def device_generator(source: torch.Generator | None, device: str) -> torch.Generator | None:
    if source is None:
        return None
    seed = torch.randint(torch.iinfo(torch.int32).max, (1,), generator=source)
    return torch.Generator(device=device).manual_seed(int(seed))


def original_distances(X: Tensor, partners: Tensor, metric: str) -> Tensor:
    columns = [
        _paired_distances(X, partners[:, k].long(), metric) for k in range(partners.shape[1])
    ]
    return torch.stack(columns, dim=1)


def _paired_distances(X: Tensor, partner: Tensor, metric: str) -> Tensor:
    if metric == "precomputed":
        return X[torch.arange(len(X), device=X.device), partner]
    other = X[partner]
    if metric == "cosine":
        return 1 - F.cosine_similarity(X, other, dim=1)
    distance = torch.linalg.vector_norm(X - other, ord=MINKOWSKI_ORDERS[metric], dim=1)
    return distance.square() if metric == "sqeuclidean" else distance


def scaled_targets(distances: Tensor) -> Tensor:
    mean = distances.mean()
    return torch.where(mean > 0, distances / mean, torch.ones_like(distances))


class PartnerPool:
    draws_per_block = 256

    def __init__(
        self,
        X: Tensor,
        metric: str,
        size: int,
        device: str = "cpu",
        generator: torch.Generator | None = None,
    ) -> None:
        self.device = device
        self.partners = random_partners(len(X), size, device, generator).int()
        self.targets = scaled_targets(original_distances(X, self.partners, metric))
        self._columns = torch.empty((0, 0), dtype=torch.long, device=device)

    def draw(self, count: int, generator: torch.Generator | None = None) -> tuple[Tensor, Tensor]:
        if len(self._columns) == 0 or self._columns.shape[1] != count:
            self._columns = self._column_block(count, generator)
        columns, self._columns = self._columns[0], self._columns[1:]
        return self.partners.index_select(1, columns), self.targets.index_select(1, columns)

    def _column_block(self, count: int, generator: torch.Generator | None) -> Tensor:
        shape = (self.draws_per_block, self.partners.shape[1])
        scores = torch.rand(shape, device=self.device, generator=generator)
        return scores.argsort(dim=1)[:, :count]
