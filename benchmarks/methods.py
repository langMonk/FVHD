import ast
import hashlib
import importlib
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.sparse import issparse

from fvhd import FVHD
from fvhd.knn.search import nearest_neighbors

TRIMAP_EXTRA_NEIGHBORS = 50
TITLES = {
    "fvhd": "FVHD",
    "pca": "PCA",
    "umap": "UMAP",
    "opentsne": "t-SNE (openTSNE)",
    "pacmap": "PaCMAP",
    "trimap": "TriMap",
}


@dataclass
class Method:
    name: str
    options: dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> str:
        if not self.options:
            return self.name
        return f"{self.name}:" + ",".join(f"{k}={v}" for k, v in self.options.items())

    @property
    def title(self) -> str:
        return self.label.replace(self.name, TITLES[self.name], 1)


@dataclass
class Run:
    embedding: NDArray
    embed_s: float
    graph_s: float | None


def parse(spec: str) -> Method:
    name, _, text = spec.partition(":")
    if name not in RUNNERS:
        raise ValueError(f"Unknown method {name!r}. Known: {', '.join(RUNNERS)}")
    options: dict[str, Any] = {}
    for item in filter(None, text.split(",")):
        key, separator, value = item.partition("=")
        if not separator:
            raise ValueError(f"Expected key=value, got {item!r} in {spec!r}")
        try:
            options[key.strip()] = ast.literal_eval(value.strip())
        except (ValueError, SyntaxError):
            options[key.strip()] = value.strip()
    return Method(name, options)


def _content_hash(X: Any) -> bytes:
    digest = hashlib.blake2b()
    for part in (X.data, X.indices, X.indptr) if issparse(X) else (X,):
        digest.update(np.ascontiguousarray(part).data)
    return digest.digest()


class FVHDRunner:
    def __init__(self) -> None:
        self._graphs: dict[Any, tuple[NDArray, NDArray | None, NDArray | None, float]] = {}

    def __call__(self, X: Any, options: dict[str, Any], seed: int, device: str) -> Run:
        arguments: dict[str, Any] = {"device": device, "verbose": False, **options}
        model = FVHD(**arguments)

        key = (
            _content_hash(X),
            model.nn,
            model.metric,
            model.knn_backend,
            model.mutual_neighbors_epochs,
            model.mutual_helper_factor,
            model.shared_neighbors,
            model.optimizer,
        )
        if key not in self._graphs:
            start = time.perf_counter()
            nn_idx, mutual_idx, nn_weights = model._compute_graphs(X)
            self._graphs[key] = (nn_idx, mutual_idx, nn_weights, time.perf_counter() - start)
        nn_idx, mutual_idx, nn_weights, graph_s = self._graphs[key]

        torch.manual_seed(seed)
        start = time.perf_counter()
        embedding = model.fit_transform(
            X, nn_idx=nn_idx, mutual_idx=mutual_idx, nn_weights=nn_weights
        )
        return Run(embedding, time.perf_counter() - start, graph_s)


def _import(module: str, group: str) -> Any:
    try:
        return importlib.import_module(module)
    except ImportError as error:
        raise ImportError(f"{module} is not installed. Run: uv sync --group {group}") from error


def _dense(X: Any) -> NDArray:
    return X.toarray() if issparse(X) else X


def _cpu_baseline(
    module: str, build: Callable[[Any, dict[str, Any], int], Any], dense: bool = False
) -> Callable[..., Run]:
    def run(X: Any, options: dict[str, Any], seed: int, device: str) -> Run:
        np.random.seed(seed)
        model = build(_import(module, "benchmark"), options, seed)
        start = time.perf_counter()
        fit = model.fit if module == "openTSNE" else model.fit_transform
        embedding = np.asarray(fit(_dense(X) if dense else X))
        return Run(embedding, time.perf_counter() - start, None)

    return run


def _trimap_on_fvhd_graph(X: Any, options: dict[str, Any], seed: int, device: str) -> Run:
    package = _import("trimap", "benchmark-trimap")
    np.random.seed(seed)
    model = package.TRIMAP(verbose=False, **options)

    start = time.perf_counter()
    n = X.shape[0]
    k = min(model.n_inliers + TRIMAP_EXTRA_NEIGHBORS, n - 1)
    neighbors, distances = nearest_neighbors(X, k - 1, random_state=seed)
    itself = np.arange(n)[:, None]
    model.knn_tuple = (
        np.hstack([itself, neighbors]).astype(np.int32),
        np.hstack([np.zeros((n, 1)), distances]).astype(np.float32),
    )
    graph_s = time.perf_counter() - start

    start = time.perf_counter()
    embedding = model.fit_transform(_dense(X))
    return Run(np.asarray(embedding), time.perf_counter() - start, graph_s)


def _pca(X: NDArray, options: dict[str, Any], seed: int, device: str) -> Run:
    from sklearn.decomposition import PCA

    start = time.perf_counter()
    arguments: dict[str, Any] = {"n_components": 2, "random_state": seed, **options}
    embedding = PCA(**arguments).fit_transform(X)
    return Run(embedding, time.perf_counter() - start, None)


RUNNERS: dict[str, Callable[..., Run]] = {
    "fvhd": FVHDRunner(),
    "pca": _pca,
    "umap": _cpu_baseline("umap", lambda m, o, seed: m.UMAP(**o)),
    "opentsne": _cpu_baseline(
        "openTSNE", lambda m, o, seed: m.TSNE(random_state=seed, n_jobs=-1, **o)
    ),
    "pacmap": _cpu_baseline(
        "pacmap", lambda m, o, seed: m.PaCMAP(random_state=seed, **o), dense=True
    ),
    "trimap": _trimap_on_fvhd_graph,
}


def run(method: Method, X: Any, seed: int, device: str) -> Run:
    return RUNNERS[method.name](X, method.options, seed, device)
