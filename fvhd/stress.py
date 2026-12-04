from typing import Literal

import torch
from torch import Tensor

Kernel = Literal["stress", "cauchy"]


def stress(
    nn_dist: Tensor,
    rn_dist: Tensor,
    c: float,
    constant_pull: bool = False,
    nn_weights: Tensor | None = None,
    kernel: Kernel = "stress",
    rn_targets: Tensor | float | None = 1.0,
) -> Tensor:
    if constant_pull:
        pull = 2 * nn_dist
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
