"""Milliseconds per epoch, compile time and peak device memory on synthetic graphs."""

import statistics
import time
from typing import Any

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from fvhd import FVHD

FEATURES = 16
WARM_POINTS = 5000


def synchronize(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def random_graph(n_points: int, nn: int, rng: np.random.Generator) -> np.ndarray:
    return (
        np.arange(n_points)[:, None] + rng.integers(1, n_points, size=(n_points, nn))
    ) % n_points


def fit_seconds(
    X: np.ndarray, graph: np.ndarray, epochs: int, device: str, compile: bool, late: bool, **options
) -> float:
    model = FVHD(
        epochs=epochs,
        device=device,
        compile=compile,
        mutual_neighbors_epochs=epochs if late else None,
        verbose=False,
        random_state=0,
        **options,
    )
    synchronize(device)
    start = time.perf_counter()
    model.fit_transform(X, nn_idx=graph, mutual_idx=graph if late else None)
    synchronize(device)
    return time.perf_counter() - start


class MpsPeak(TorchDispatchMode):
    """Highest allocation seen after any operation; the driver's own counter is too coarse."""

    peak = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        self.peak = max(self.peak, torch.mps.current_allocated_memory())
        return out


def peak_bytes(
    X: np.ndarray, graph: np.ndarray, device: str, compile: bool, **options
) -> int | None:
    def fit() -> None:
        model = FVHD(
            epochs=30, mutual_neighbors_epochs=10, device=device, compile=compile, verbose=False
        )
        model.set_params(**options).fit_transform(X, nn_idx=graph, mutual_idx=graph)

    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        fit()
        return torch.cuda.max_memory_allocated()
    if device == "mps" and not compile:
        with MpsPeak() as tracker:
            fit()
        return tracker.peak
    return None


def measure(
    device: str,
    n_points: int,
    compile: bool,
    nn: int = 8,
    short: int = 100,
    long: int = 600,
    repeats: int = 3,
    **options,
) -> dict[str, Any]:
    rng = np.random.default_rng(0)
    warm = rng.normal(size=(WARM_POINTS, FEATURES)).astype(np.float32)
    fit_seconds(warm, random_graph(WARM_POINTS, nn, rng), 20, device, compile, False, nn=nn)

    X = rng.normal(size=(n_points, FEATURES)).astype(np.float32)
    graph = random_graph(n_points, nn, rng)
    setup = fit_seconds(X, graph, 2, device, False, False, nn=nn, **options)
    first = fit_seconds(X, graph, 2, device, compile, False, nn=nn, **options)
    result: dict[str, Any] = {
        "device": device,
        "points": n_points,
        "compile": compile,
        "options": options,
        "setup_s": round(setup, 2),
        "compile_s": round(max(first - setup, 0.0), 2) if compile else None,
    }
    for phase, late in (("main", False), ("late", True)):
        per_epoch = []
        for _ in range(repeats):
            fast = fit_seconds(X, graph, short, device, compile, late, nn=nn, **options)
            slow = fit_seconds(X, graph, long, device, compile, late, nn=nn, **options)
            per_epoch.append((slow - fast) / (long - short) * 1000)
        result[f"{phase}_ms"] = round(statistics.median(per_epoch), 3)
    peak = peak_bytes(X, graph, device, compile, nn=nn, **options)
    result["peak_mib"] = None if peak is None else round(peak / 2**20)
    return result


COLUMNS = {
    "Device": "device",
    "Points": "points",
    "Compiled": "compile",
    "Setup [s]": "setup_s",
    "Compile [s]": "compile_s",
    "Main [ms]": "main_ms",
    "Late [ms]": "late_ms",
    "Peak [MiB]": "peak_mib",
}


def markdown(rows: list[dict[str, Any]]) -> str:
    def cell(value: Any) -> str:
        if value is None:
            return "–"
        if isinstance(value, int) and not isinstance(value, bool):
            return f"{value:,}"
        return str(value)

    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    for row in rows:
        lines.append("| " + " | ".join(cell(row[key]) for key in COLUMNS.values()) + " |")
    return "\n".join(lines) + "\n"
