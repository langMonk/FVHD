"""Static plots of embeddings and quality curves. Values are in the JSON and Markdown output."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from numpy.typing import NDArray

from .metrics import Evaluation

SURFACE, INK, MUTED, BACKDROP = "#fcfcfb", "#0b0b0b", "#52514e", "#d9d8d4"
# Fixed order, checked for colour-vision deficiency on neighbouring lines
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
BLUES = LinearSegmentedColormap.from_list("blues", ["#cde2fb", "#6da7ec", "#256abf", "#0d366b"])
MAX_PANELS = 12

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": BACKDROP,
        "axes.labelcolor": MUTED,
        "axes.titlecolor": INK,
        "axes.titlesize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "grid.color": "#ecebe7",
    }
)


def _grid(count: int, size: float, columns: int = 4):
    columns = min(columns, count)
    rows = -(-count // columns)
    figure, axes = plt.subplots(
        rows, columns, figsize=(size * columns, size * rows), squeeze=False, layout="constrained"
    )
    for axis in axes.flat[count:]:
        axis.set_visible(False)
    return figure, axes.flat


def embedding(path: Path, title: str, points: NDArray, labels: NDArray | None) -> None:
    """
    Scatter plot with one panel per class, highlighted over all points in grey.

    One colour per class cannot be told apart for ten or more classes, and separate
    panels also show whether a class is fragmented. Only the largest classes are drawn.
    """
    if labels is None:
        classes, caption = [None], title
    else:
        values, counts = np.unique(labels, return_counts=True)
        classes = sorted(values[np.argsort(-counts, kind="stable")][:MAX_PANELS].tolist())
        shown = "" if len(values) <= MAX_PANELS else f" ({MAX_PANELS} largest of {len(values)})"
        caption = f"{title}, one class per panel{shown}"

    figure, axes = _grid(len(classes), 2.6 if labels is not None else 6)
    size = float(np.clip(20_000 / len(points), 0.2, 8))
    for axis, label in zip(axes, classes, strict=False):
        chosen = slice(None) if label is None else labels == label
        if label is not None:
            axis.scatter(*points[:, :2].T, s=size, c=BACKDROP, linewidths=0, rasterized=True)
            axis.set_title(f"class {label}")
        axis.scatter(*points[chosen, :2].T, s=size, c=SERIES[0], linewidths=0, rasterized=True)
        axis.set(xticks=[], yticks=[], aspect="equal")
        axis.spines[:].set_visible(False)
    figure.suptitle(caption, fontsize=11)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def shepard(path: Path, dataset: str, evaluations: dict[str, Evaluation]) -> None:
    """Shepard diagrams: density of original vs embedded distance for random pairs."""
    figure, axes = _grid(len(evaluations), 3.2)
    for axis, (method, evaluation) in zip(axes, evaluations.items(), strict=False):
        high, low = evaluation.shepard
        axis.hexbin(high, low, gridsize=45, bins="log", mincnt=1, cmap=BLUES, linewidths=0)
        axis.set_title(f"{method}\nspearman {evaluation.scores['spearman']:.2f}", fontsize=8)
        axis.set(xlabel="original distance", ylabel="embedded distance")
    figure.suptitle(f"{dataset}: Shepard diagrams, darker = more pairs (log)", fontsize=11)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def curves(path: Path, dataset: str, evaluations: dict[str, Evaluation]) -> None:
    """R_NX(k) and, for labelled data, G_NN(k) over all neighbourhood sizes."""
    if len(evaluations) > len(SERIES):
        print(f"curves: drawing the first {len(SERIES)} of {len(evaluations)} methods")
    panels = [("r_nx", "R_NX(k): neighbourhood agreement above chance")]
    if all(evaluation.g_nn is not None for evaluation in evaluations.values()):
        panels.append(("g_nn", "G_NN(k): class purity gained over the original space"))

    figure, axes = plt.subplots(
        1, len(panels), figsize=(5.5 * len(panels), 4.4), squeeze=False, layout="constrained"
    )
    for axis, (attribute, title) in zip(axes.flat, panels, strict=True):
        for color, (method, evaluation) in zip(SERIES, evaluations.items(), strict=False):
            values = getattr(evaluation, attribute)
            # Log-spaced sample: a line through every k would be drawn N times
            k = np.unique(np.geomspace(1, len(values), 300).astype(int))
            axis.plot(k, values[k - 1], color=color, linewidth=2, label=method)
        axis.set_xscale("log")
        axis.set_title(title)
        axis.set_xlabel("neighbourhood size k")
        axis.grid(axis="y")
        axis.set_axisbelow(True)
    handles, names = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, names, loc="outside lower center", ncols=2, frameon=False, fontsize=8)
    figure.suptitle(dataset, fontsize=11)
    figure.savefig(path, dpi=130)
    plt.close(figure)
