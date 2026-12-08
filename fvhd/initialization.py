from typing import Literal

import numpy as np
import torch
from numpy.typing import NDArray
from sklearn.decomposition import PCA
from torch import Tensor

Init = Literal["pca", "random"]

PCA_STD = 1.0
PCA_JITTER = 1e-4


def initial_positions(
    X: NDArray | None,
    init: Init | NDArray,
    n_components: int,
    device: str,
    generator: torch.Generator | None = None,
    n_points: int | None = None,
) -> Tensor:
    shape = (X.shape[0] if X is not None else n_points or 0, n_components)
    if isinstance(init, np.ndarray):
        return _from_array(init, shape, device)
    if init == "pca" and X is not None:
        projection = _principal_components(X, n_components)
        if projection is not None:
            jitter = PCA_JITTER * torch.randn(shape, generator=generator)
            return (torch.tensor(projection, dtype=torch.float32) + jitter).to(device)
    return torch.rand(shape, generator=generator).to(device)


def _from_array(init: NDArray, shape: tuple[int, int], device: str) -> Tensor:
    if init.shape != shape:
        raise ValueError(f"init must have shape {shape}, got {init.shape}")
    if not np.isfinite(init).all():
        raise ValueError("init contains NaN or infinite values")
    return torch.tensor(init, dtype=torch.float32, device=device)


def _principal_components(X: NDArray, n_components: int) -> NDArray | None:
    if n_components > min(X.shape) or (X.max(axis=0) - X.min(axis=0)).max() == 0:
        return None
    projection = PCA(n_components, random_state=0).fit_transform(X)
    return projection * (PCA_STD / projection[:, 0].std())
