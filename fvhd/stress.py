from torch import Tensor


def stress(nn_dist: Tensor, rn_dist: Tensor, c: float, constant_pull: bool = False) -> Tensor:
    attraction = 2 * nn_dist.sum() if constant_pull else nn_dist.square().sum()
    return attraction + c * (1 - rn_dist).square().sum()
