from typing import Literal

import torch
from torch import Tensor

Kernel = Literal["stress", "cauchy"]


def stress(
    nn_dist: Tensor,
    rn_dist: Tensor,
    c: float,
    tail: Tensor | float | None = None,
    nn_weights: Tensor | None = None,
    kernel: Kernel = "stress",
    rn_targets: Tensor | float | None = 1.0,
) -> Tensor:
    """With `tail`, the late phase's pull: linear in the distance up to `tail`, then
    logarithmic."""
    if tail is not None:
        tail = torch.as_tensor(tail, dtype=nn_dist.dtype, device=nn_dist.device)
        beyond = tail * (1 + torch.log(nn_dist.clamp(min=tail) / tail))
        pull = 2 * torch.where(nn_dist <= tail, nn_dist, beyond)
    elif kernel == "cauchy":
        pull = 2 * torch.log1p(nn_dist.square() / 2)
    else:
        pull = nn_dist.square()
    attraction = (pull if nn_weights is None else nn_weights * pull).sum()

    if kernel == "cauchy":
        push = 2 * torch.log1p(1 / (1 + rn_dist.square()))
    else:
        push = ((1.0 if rn_targets is None else rn_targets) - rn_dist).square()
    return attraction + c * push.sum()
