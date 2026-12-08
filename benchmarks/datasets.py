from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import issparse
from sklearn.decomposition import PCA

IMAGE_DATASETS = {
    "mnist": "MNIST",
    "fmnist": "FashionMNIST",
    "emnist": "EMNIST",
    "emnist-byclass": "EMNIST ByClass",
}
TITLES = {**IMAGE_DATASETS, "higgs": "HIGGS", "newsgroups": "20 Newsgroups"}
HIGGS_URL = "https://archive.ics.uci.edu/static/public/280/higgs.zip"
NEWSGROUPS_WORDS = 1500


@dataclass
class Dataset:
    name: str
    X: Any
    labels: NDArray | None
    classes: list[str] | None = None


def _images(name: str, root: Path, download: bool) -> tuple[NDArray, NDArray, list[str]]:
    """The training images; for EMNIST ByClass, all 814,255 images, test split included."""
    from torchvision import datasets

    folder, kwargs, parts = name, {}, (True,)
    if name == "emnist":
        kwargs = {"split": "balanced"}
    elif name == "emnist-byclass":
        folder, kwargs, parts = "emnist", {"split": "byclass"}, (True, False)
    loader = getattr(datasets, IMAGE_DATASETS[name].split()[0])
    try:
        loaded = [
            loader(str(root / folder), train=train, download=download, **kwargs) for train in parts
        ]
    except RuntimeError as error:
        raise FileNotFoundError(
            f"{name} not found under {root / folder}. Pass --data-root, or --download to fetch it."
        ) from error
    X = np.concatenate([part.data.numpy().reshape(len(part.data), -1) for part in loaded]) / 255.0
    labels = np.concatenate([part.targets.numpy() for part in loaded])
    return X, labels, [name.split(" - ")[0] for name in loaded[0].classes]


def _higgs(root: Path, download: bool) -> tuple[NDArray, NDArray, list[str]]:
    """The 11,000,000 events of UCI HIGGS, each feature scaled to zero mean and unit variance,
    cached next to the download as `higgs.npz`."""
    folder = root / "higgs"
    cache = folder / "higgs.npz"
    if not cache.exists():
        archive = folder / "higgs.zip"
        if not archive.exists():
            if not download:
                raise FileNotFoundError(
                    f"higgs not found under {folder}. Pass --data-root, or --download to fetch it."
                )
            import urllib.request

            folder.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(HIGGS_URL, archive)
        import zipfile

        import pandas as pd

        with zipfile.ZipFile(archive) as outer, outer.open("HIGGS.csv.gz") as inner:
            table = pd.read_csv(inner, compression="gzip", header=None, dtype=np.float32)
        values = table.to_numpy()
        del table
        X = values[:, 1:]
        X -= X.mean(0, dtype=np.float64)
        X /= X.std(0, dtype=np.float64)
        np.savez(cache, X=X, y=values[:, 0].astype(np.int8))
    with np.load(cache) as data:
        return data["X"], data["y"], ["background", "signal"]


def _newsgroups(root: Path, download: bool) -> tuple[Any, NDArray, list[str]]:
    """The posts of 20 Newsgroups without headers, footers and quotes, as sparse TF-IDF of the
    1,500 most frequent words, 2% non-zeros; posts with none of them are left out."""
    from sklearn.datasets import fetch_20newsgroups
    from sklearn.feature_extraction.text import TfidfVectorizer

    folder = root / "newsgroups"
    try:
        news = fetch_20newsgroups(
            data_home=str(folder),
            subset="all",
            remove=("headers", "footers", "quotes"),
            download_if_missing=download,
        )
    except OSError as error:
        raise FileNotFoundError(
            f"newsgroups not found under {folder}. Pass --data-root, or --download to fetch it."
        ) from error
    words = TfidfVectorizer(stop_words="english", max_features=NEWSGROUPS_WORDS, sublinear_tf=True)
    X = words.fit_transform(news.data)
    kept = X.getnnz(axis=1) > 0
    return X[kept], news.target[kept], list(news.target_names)


def _digits() -> tuple[NDArray, NDArray]:
    from sklearn.datasets import load_digits

    digits = load_digits()
    return digits.data / 16.0, digits.target


def _flat_grid(side: int = 100) -> tuple[NDArray, None]:
    axis = np.arange(side, dtype=float)
    return np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2), None


def _torus_surface(n: int = 10_000, major: float = 3.0, minor: float = 1.0) -> tuple[NDArray, None]:
    u, v = np.random.default_rng(0).uniform(0, 2 * np.pi, (2, n))
    ring = major + minor * np.cos(v)
    return np.stack([ring * np.cos(u), ring * np.sin(u), minor * np.sin(v)], axis=1), None


def _npz(path: str) -> tuple[NDArray, NDArray | None]:
    with np.load(path) as archive:
        return archive["X"], archive["y"] if "y" in archive else None


GENERATED: dict[str, Callable[[], tuple[NDArray, NDArray | None]]] = {
    "digits": _digits,
    "grid": _flat_grid,
    "torus": _torus_surface,
}


def load(
    name: str,
    root: Path = Path("."),
    max_samples: int | None = None,
    pca: int = 50,
    download: bool = False,
) -> Dataset:
    classes = None
    if name in IMAGE_DATASETS:
        X, labels, classes = _images(name, root, download)
    elif name == "higgs":
        X, labels, classes = _higgs(root, download)
    elif name == "newsgroups":
        X, labels, classes = _newsgroups(root, download)
    elif name in GENERATED:
        X, labels = GENERATED[name]()
    elif name.startswith("npz:"):
        X, labels = _npz(name.removeprefix("npz:"))
        name = Path(name.removeprefix("npz:")).stem
    else:
        known = ", ".join([*IMAGE_DATASETS, "higgs", "newsgroups", *GENERATED])
        raise ValueError(f"Unknown dataset {name!r}. Known: {known}, npz:<path>")

    shuffled = np.random.default_rng(0).permutation(X.shape[0])[:max_samples]
    X = X[shuffled]
    labels = None if labels is None else labels[shuffled]

    if issparse(X):
        return Dataset(name, X.astype(np.float32), labels, classes)
    if pca and X.shape[1] > pca:
        X = PCA(n_components=pca, random_state=0).fit_transform(X)
    return Dataset(name, np.ascontiguousarray(X, dtype=np.float32), labels, classes)
