"""Benchmark datasets. Nothing is downloaded unless ``download=True``."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from sklearn.decomposition import PCA

# Folder names match the ones used by main.py and .gitignore
IMAGE_DATASETS = {"mnist": "MNIST", "fmnist": "FashionMNIST", "emnist": "EMNIST"}


@dataclass
class Dataset:
    """A preprocessed dataset, ready for kNN search."""

    name: str
    X: NDArray
    labels: NDArray | None


def _images(name: str, root: Path, download: bool) -> tuple[NDArray, NDArray]:
    from torchvision import datasets

    kwargs = {"split": "balanced"} if name == "emnist" else {}
    loader = getattr(datasets, IMAGE_DATASETS[name])
    try:
        data = loader(str(root / name), train=True, download=download, **kwargs)
    except RuntimeError as error:
        raise FileNotFoundError(
            f"{name} not found under {root / name}. Pass --data-root, or --download to fetch it."
        ) from error
    return data.data.numpy().reshape(len(data.data), -1) / 255.0, data.targets.numpy()


def _digits() -> tuple[NDArray, NDArray]:
    from sklearn.datasets import load_digits

    digits = load_digits()
    return digits.data / 16.0, digits.target


def _grid(side: int = 100) -> tuple[NDArray, None]:
    """Regular 2D grid."""
    axis = np.arange(side, dtype=float)
    return np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2), None


def _torus(n: int = 10_000, major: float = 3.0, minor: float = 1.0) -> tuple[NDArray, None]:
    """Random points on a torus surface in 3D."""
    u, v = np.random.default_rng(0).uniform(0, 2 * np.pi, (2, n))
    ring = major + minor * np.cos(v)
    return np.stack([ring * np.cos(u), ring * np.sin(u), minor * np.sin(v)], axis=1), None


def _npz(path: str) -> tuple[NDArray, NDArray | None]:
    with np.load(path) as archive:
        return archive["X"], archive["y"] if "y" in archive else None


GENERATED: dict[str, Callable[[], tuple[NDArray, NDArray | None]]] = {
    "digits": _digits,
    "grid": _grid,
    "torus": _torus,
}


def load(
    name: str,
    root: Path = Path("."),
    max_samples: int | None = None,
    pca: int = 50,
    download: bool = False,
) -> Dataset:
    """
    Load a dataset, shuffle it, subsample it and reduce it with PCA.

    Args:
        name: One of the built-in names, or ``npz:<path>`` for a file with an ``X`` array
            and an optional ``y`` array of integer labels.
        root: Folder that holds the image datasets.
        max_samples: Keep at most this many points.
        pca: Reduce to this many dimensions if the data has more; 0 disables PCA.
        download: Let torchvision download missing image datasets.
    """
    if name in IMAGE_DATASETS:
        X, labels = _images(name, root, download)
    elif name in GENERATED:
        X, labels = GENERATED[name]()
    elif name.startswith("npz:"):
        X, labels = _npz(name.removeprefix("npz:"))
        name = Path(name.removeprefix("npz:")).stem
    else:
        known = ", ".join([*IMAGE_DATASETS, *GENERATED])
        raise ValueError(f"Unknown dataset {name!r}. Known: {known}, npz:<path>")

    # Always shuffled: the metrics break distance ties by index, which would favour
    # collapsed embeddings if the points were sorted by class.
    chosen = np.random.default_rng(0).permutation(len(X))[:max_samples]
    X = X[chosen]
    labels = None if labels is None else labels[chosen]

    if pca and X.shape[1] > pca:
        X = PCA(n_components=pca, random_state=0).fit_transform(X)
    return Dataset(name, np.ascontiguousarray(X, dtype=np.float32), labels)
