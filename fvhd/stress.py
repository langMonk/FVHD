from torch import Tensor


def stress(
    nn_dist: Tensor,
    rn_dist: Tensor,
    c: float,
    constant_pull: bool = False,
    nn_weights: Tensor | None = None,
) -> Tensor:
    pull = 2 * nn_dist if constant_pull else nn_dist.square()
    attraction = (pull if nn_weights is None else nn_weights * pull).sum()
    return attraction + c * (1 - rn_dist).square().sum()
