import torch
from torch import Tensor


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
