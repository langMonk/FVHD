from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from numpy.typing import NDArray

from .datasets import Dataset
from .metrics import Evaluation

SURFACE, INK, MUTED, BACKDROP = "#fcfcfb", "#0b0b0b", "#52514e", "#d9d8d4"
SERIES_COLORS = (
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#008300",
    "#6250d6",
    "#e34948",
)
CLASS_COLORS = (*SERIES_COLORS, "#8c5a2b", "#58616a")
BLUES = LinearSegmentedColormap.from_list("blues", ["#cde2fb", "#6da7ec", "#256abf", "#0d366b"])
MAX_PANELS = 12
LEGEND_CLASSES = 3
VIEW_QUANTILE = 0.001
SHARE_POINTS = 500_000
SHARE_QUANTILE = 0.001
SHARE_RANGE = 0.3
SHARE_PIXELS = 360
SHARE_PSEUDOCOUNT = 10
SHARE_COLORS = LinearSegmentedColormap.from_list(
    "share", [CLASS_COLORS[0], "#b4b2ac", CLASS_COLORS[1]]
)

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
        axis.scatter(
            *points[chosen, :2].T, s=size, c=SERIES_COLORS[0], linewidths=0, rasterized=True
        )
        axis.set(xticks=[], yticks=[], aspect="equal")
        axis.spines[:].set_visible(False)
    figure.suptitle(caption, fontsize=11)
    figure.savefig(path, dpi=130)
    plt.close(figure)


@dataclass
class Panel:
    title: str
    caption: str
    points: NDArray


def _classes_with_labels(axis, points: NDArray, data: Dataset, key: bool) -> None:
    labels = np.zeros(len(points), dtype=int) if data.labels is None else data.labels
    colors = np.asarray(CLASS_COLORS)[labels % len(CLASS_COLORS)]
    size = float(np.clip(15_000 / len(points), 0.15, 8))
    axis.scatter(*points[:, :2].T, s=size, c=colors, linewidths=0, rasterized=True)
    if data.labels is None:
        return
    classes = np.unique(labels)
    if len(classes) <= LEGEND_CLASSES:
        if not key:
            return
        names = [data.classes[c] if data.classes else str(c) for c in classes]
        handles = [
            plt.Line2D([], [], ls="", marker="o", ms=5, color=CLASS_COLORS[c % len(CLASS_COLORS)])
            for c in classes
        ]
        legend = axis.legend(handles, names, loc="lower right", fontsize=8, handletextpad=0.2)
        legend.get_frame().set(facecolor=SURFACE, edgecolor="none", alpha=0.9)
        return
    halo = [patheffects.withStroke(linewidth=2.5, foreground=SURFACE)]
    for label in classes:
        x, y = np.median(points[labels == label, :2], axis=0)
        text = data.classes[label] if data.classes else str(label)
        fontsize = 9 if len(classes) <= MAX_PANELS else 6.5
        axis.annotate(
            text,
            (x, y),
            xytext=(0, fontsize),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=fontsize,
            path_effects=halo,
        )


def _view(points: NDArray, quantile: float) -> tuple[NDArray, NDArray]:
    low, high = np.quantile(points[:, :2], [quantile, 1 - quantile], axis=0)
    margin = 0.05 * (high - low)
    return low - margin, high + margin


def _robust_view(axis, points: NDArray) -> None:
    """Frame the bulk of the points, so that a few far outliers do not shrink it."""
    low, high = _view(points, VIEW_QUANTILE)
    axis.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]))


def _shows_share(points: NDArray, data: Dataset) -> bool:
    return data.labels is not None and len(data.classes or ()) == 2 and len(points) >= SHARE_POINTS


def _class_share(axis, points: NDArray, data: Dataset, key: bool) -> None:
    """Colour each pixel by its share of the second class, fading where few points fall.

    Millions of dots hide each other, so a scatter shows only whichever was drawn last.
    """
    low, high = _view(points, SHARE_QUANTILE)
    width = high - low
    bins = np.maximum(1, np.round(SHARE_PIXELS * width / width.max())).astype(int)
    edges = [np.linspace(low[i], high[i], bins[i] + 1) for i in range(2)]
    second = np.asarray(data.labels) == 1
    count = np.histogram2d(*points[:, :2].T, bins=edges)[0]
    hits = np.histogram2d(*points[second, :2].T, bins=edges)[0]
    prior = second.mean()
    share = (hits + SHARE_PSEUDOCOUNT * prior) / (count + SHARE_PSEUDOCOUNT)
    color = SHARE_COLORS(np.clip((share - prior) / SHARE_RANGE, -1, 1) / 2 + 0.5)[..., :3]
    density = np.log1p(count) / np.log1p(np.quantile(count[count > 0], 0.99))
    weight = np.clip(density, 0, 1)[..., None]
    image = weight * color + (1 - weight) * np.asarray(to_rgb(SURFACE))
    extent = (low[0], high[0], low[1], high[1])
    axis.imshow(image.transpose(1, 0, 2), origin="lower", extent=extent, interpolation="nearest")
    if not key:
        return
    scale = ScalarMappable(Normalize(prior - SHARE_RANGE, prior + SHARE_RANGE), SHARE_COLORS)
    bar = axis.figure.colorbar(
        scale, cax=axis.inset_axes([0.58, 0.07, 0.38, 0.03]), orientation="horizontal"
    )
    ticks = [prior - SHARE_RANGE, prior, prior + SHARE_RANGE]
    bar.set_ticks(ticks, labels=[f"{tick:.0%}" for tick in ticks])
    bar.ax.tick_params(labelsize=7, length=2, colors=MUTED)
    bar.outline.set_visible(False)
    name = data.classes[1] if data.classes else "class 1"
    bar.ax.set_title(f"{name} share", fontsize=7.5, color=MUTED, pad=2)


def gallery(path: Path, rows: list[tuple[str, list[tuple[Dataset, Panel]]]]) -> None:
    columns = max(len(panels) for _, panels in rows)
    figure, axes = plt.subplots(
        len(rows), columns, figsize=(3.6 * columns, 3.75 * len(rows)), layout="constrained"
    )
    axes = np.asarray(axes).reshape(len(rows), columns)
    for row_axes, (row_title, panels) in zip(axes, rows, strict=True):
        for column, (axis, (data, panel)) in enumerate(zip(row_axes, panels, strict=False)):
            if _shows_share(panel.points, data):
                _class_share(axis, panel.points, data, key=column == 0)
            else:
                _classes_with_labels(axis, panel.points, data, key=column == 0)
                _robust_view(axis, panel.points)
            axis.set_title(panel.title, fontsize=11)
            axis.set_xlabel(panel.caption, fontsize=8.5)
            axis.set(xticks=[], yticks=[], aspect="equal", adjustable="datalim")
            axis.spines[:].set_visible(False)
        row_axes[0].set_ylabel(row_title, fontsize=10, color=INK)
        for axis in row_axes[len(panels) :]:
            axis.set_visible(False)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def shepard(path: Path, dataset: str, evaluations: dict[str, Evaluation]) -> None:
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
    if len(evaluations) > len(SERIES_COLORS):
        print(f"curves: drawing the first {len(SERIES_COLORS)} of {len(evaluations)} methods")
    panels = [("r_nx", "R_NX(k): neighbourhood agreement above chance")]
    if all(evaluation.g_nn is not None for evaluation in evaluations.values()):
        panels.append(("g_nn", "G_NN(k): class purity gained over the original space"))

    figure, axes = plt.subplots(
        1, len(panels), figsize=(5.5 * len(panels), 4.4), squeeze=False, layout="constrained"
    )
    for axis, (attribute, title) in zip(axes.flat, panels, strict=True):
        for color, (method, evaluation) in zip(SERIES_COLORS, evaluations.items(), strict=False):
            values = getattr(evaluation, attribute)
            log_spaced_k = np.unique(np.geomspace(1, len(values), 300).astype(int))
            axis.plot(
                log_spaced_k, values[log_spaced_k - 1], color=color, linewidth=2, label=method
            )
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
