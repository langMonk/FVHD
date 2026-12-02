"""
Adapters that run FVHD and the baseline methods behind one interface.

A method is written as ``name`` or ``name:key=value,key=value``, for example
``fvhd:nn=3,c=0.05`` or ``umap:n_neighbors=30``. The options go to the constructor.
"""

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
from sklearn.neighbors import NearestNeighbors

from fvhd import FVHD


@dataclass
class Method:
    """A named method with its constructor options."""

    name: str
    options: dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> str:
        if not self.options:
            return self.name
        return f"{self.name}:" + ",".join(f"{k}={v}" for k, v in self.options.items())


@dataclass
class Run:
    """
    Result of one run.

    ``graph_s`` is the neighbour-graph time, or None if the method does not report it
    separately. It is then included in ``embed_s``.
    """

    embedding: NDArray
    embed_s: float
    graph_s: float | None


def parse(spec: str) -> Method:
    """Parse ``name[:key=value,...]``. Values are Python literals, or else strings."""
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


class FVHDRunner:
    """
    Runs FVHD, building its neighbour graphs only once per dataset and graph options.

    This is the only place that touches FVHD internals. The graphs come from FVHD itself,
    so the benchmark measures the package as shipped, including its graph construction.
    """

    def __init__(self) -> None:
        self._graphs: dict[Any, tuple[NDArray, NDArray, float]] = {}

    def __call__(self, X: NDArray, options: dict[str, Any], seed: int, device: str) -> Run:
        arguments: dict[str, Any] = {"device": device, "verbose": False, **options}
        model = FVHD(**arguments)

        # Keyed by content: id() can be reused once an earlier dataset has been freed
        key = (hashlib.blake2b(np.ascontiguousarray(X)).digest(), model.nn, model.metric)
        if key not in self._graphs:
            start = time.perf_counter()
            nn_idx, _, mutual_idx, _ = model._compute_graphs(X)
            self._graphs[key] = (nn_idx, mutual_idx, time.perf_counter() - start)
        nn_idx, mutual_idx, graph_s = self._graphs[key]

        torch.manual_seed(seed)
        start = time.perf_counter()
        # The embedding is returned as a NumPy array, so device work has finished here
        embedding = model.fit_transform(X, nn_idx=nn_idx, mutual_idx=mutual_idx)
        return Run(embedding, time.perf_counter() - start, graph_s)


def _import(module: str, group: str) -> Any:
    try:
        return importlib.import_module(module)
    except ImportError as error:
        raise ImportError(f"{module} is not installed. Run: uv sync --group {group}") from error


def _external(module: str, build: Callable[[Any, dict[str, Any], int], Any]) -> Callable[..., Run]:
    """Wrap an optional baseline that computes its own neighbour graph on the CPU."""

    def run(X: NDArray, options: dict[str, Any], seed: int, device: str) -> Run:
        np.random.seed(seed)
        model = build(_import(module, "benchmark"), options, seed)
        start = time.perf_counter()
        fit = model.fit if module == "openTSNE" else model.fit_transform
        embedding = np.asarray(fit(X))
        return Run(embedding, time.perf_counter() - start, None)

    return run


def _trimap(X: NDArray, options: dict[str, Any], seed: int, device: str) -> Run:
    """
    TriMap on an exact neighbour graph.

    Its own search uses annoy, which has no wheels for recent Python versions and was
    seen to return a single neighbour per query when built from source on Apple silicon.
    """
    package = _import("trimap", "benchmark-trimap")
    np.random.seed(seed)
    model = package.TRIMAP(verbose=False, **options)

    start = time.perf_counter()
    k = min(model.n_inliers + 50, len(X) - 1)  # the number TriMap searches for itself
    search = NearestNeighbors(n_neighbors=k, n_jobs=-1).fit(X)
    distances, neighbors = search.kneighbors(X)
    model.knn_tuple = (neighbors.astype(np.int32), distances.astype(np.float32))
    graph_s = time.perf_counter() - start

    start = time.perf_counter()
    embedding = model.fit_transform(X)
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
    # UMAP is left unseeded: random_state would force it onto a single thread
    "umap": _external("umap", lambda m, o, seed: m.UMAP(**o)),
    "opentsne": _external("openTSNE", lambda m, o, seed: m.TSNE(random_state=seed, n_jobs=-1, **o)),
    "pacmap": _external("pacmap", lambda m, o, seed: m.PaCMAP(random_state=seed, **o)),
    "trimap": _trimap,
}


def run(method: Method, X: NDArray, seed: int, device: str) -> Run:
    """Embed ``X`` with the given method."""
    return RUNNERS[method.name](X, method.options, seed, device)
