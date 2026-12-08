import argparse
import json
import platform
import re
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import datasets, methods, report, speed
from .metrics import Evaluation, Evaluator

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASETS = ["mnist", "emnist", "grid", "torus"]
DEFAULT_METHODS = [
    "fvhd:mutual_neighbors_epochs=None",
    "fvhd:mutual_neighbors_epochs=100",
    "fvhd",
    "pca",
]
BASELINE_PACKAGES = ("umap-learn", "openTSNE", "pacmap", "trimap")


def _installed(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def _git(*arguments: str) -> str:
    result = subprocess.run(["git", *arguments], cwd=ROOT, capture_output=True, text=True)
    return result.stdout.strip()


def _package_has_local_changes() -> bool:
    return bool(_git("status", "--porcelain", "--", "fvhd", "knn"))


def _metadata() -> dict[str, Any]:
    return {
        "fvhd": version("fvhd"),
        "commit": _git("rev-parse", "HEAD"),
        "dirty": _package_has_local_changes(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": f"{platform.system()} {platform.machine()}",
        "baselines": {package: _installed(package) for package in BASELINE_PACKAGES},
    }


def _auto_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _plot(out: Path, data: datasets.Dataset, first: dict[str, tuple[Evaluation, Any]]) -> None:
    from . import plots

    evaluations = {label: evaluation for label, (evaluation, _) in first.items()}
    out.mkdir(parents=True, exist_ok=True)
    for label, (_, embedding) in first.items():
        name = re.sub(r"[^\w.=-]+", "_", f"{data.name}_{label}")
        plots.embedding(out / f"{name}.png", f"{data.name}, {label}", embedding, data.labels)
    plots.shepard(out / f"{data.name}_shepard.png", data.name, evaluations)
    plots.curves(out / f"{data.name}_curves.png", data.name, evaluations)


def _caption(runs: list[dict[str, Any]]) -> str:
    good = [run for run in runs if "error" not in run]
    if not good:
        return "failed"
    seconds = np.median([(run["graph_s"] or 0) + run["embed_s"] for run in good])
    caption = f"{seconds / 3600:.1f} h" if seconds >= 3600 else f"{seconds:.1f} s"
    if "cf10" in good[0]["scores"]:
        caption += f", cf10 {np.mean([run['scores']['cf10'] for run in good]):.3f}"
    return caption


def _gallery_row(
    data: datasets.Dataset,
    chosen: list[methods.Method],
    runs: list[dict[str, Any]],
    first: dict[str, tuple[Evaluation, Any]],
):
    from . import plots

    panels = []
    for method in chosen:
        if method.label in first:
            own = [
                run for run in runs if run["dataset"] == data.name and run["method"] == method.label
            ]
            panel = plots.Panel(method.title, _caption(own), first[method.label][1])
            panels.append((data, panel))
    return _row_title(data.name, data.X.shape[0]), panels


def _row_title(name: str, n: int) -> str:
    return f"{datasets.TITLES.get(name, name)}, {n:,} points"


def _embedding_file(folder: Path, dataset: str, n: int, label: str) -> Path:
    return folder / re.sub(r"[^\w.=-]+", "_", f"{dataset}_{n}_{label}.npz")


def _save_embedding(folder: Path, data: datasets.Dataset, label: str, embedding: Any) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = {"embedding": np.asarray(embedding, dtype=np.float32)}
    if data.labels is not None:
        arrays["labels"] = data.labels
    if data.classes:
        arrays["classes"] = np.asarray(data.classes)
    np.savez(_embedding_file(folder, data.name, data.X.shape[0], label), **arrays)


def gallery(args: argparse.Namespace) -> int:
    """Rows are datasets and columns methods, in the order given. When a method has runs at
    several sizes of one dataset, the panel shows the largest that succeeded, and says so."""
    from . import plots

    runs = [run for path in args.files for run in json.loads(path.read_text())["runs"]]
    rows = []
    for name in args.datasets:
        own = [run for run in runs if run["dataset"] == name]
        if not own:
            raise ValueError(f"No runs of {name!r} in {', '.join(map(str, args.files))}")
        full = max(run["n"] for run in own)
        panels = []
        for label in args.methods:
            good = [run for run in own if run["method"] == label and "error" not in run]
            if not good:
                continue
            n = max(run["n"] for run in good)
            with np.load(_embedding_file(args.embeddings, name, n, label)) as saved:
                labels = saved["labels"] if "labels" in saved else None
                classes = [str(c) for c in saved["classes"]] if "classes" in saved else None
                points = saved["embedding"]
            caption = _caption([run for run in good if run["n"] == n])
            if n < full:
                caption = f"{n:,}-point sample, {caption}"
            panel = plots.Panel(methods.parse(label).title, caption, points)
            panels.append((datasets.Dataset(name, points, labels, classes), panel))
        rows.append((_row_title(name, full), panels))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    plots.gallery(args.out, rows)
    print(f"Written to {args.out}")
    return 0


def run(args: argparse.Namespace) -> int:
    device = _auto_device() if args.device == "auto" else args.device
    chosen = [methods.parse(spec) for spec in args.methods]
    settings = {
        "device": device,
        "seeds": args.seeds,
        "max_samples": args.max_samples,
        "pca": args.pca,
        "anchors": args.anchors,
    }
    result: dict[str, Any] = {"meta": _metadata(), "settings": settings, "runs": []}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    gallery_rows = []

    for name in args.datasets:
        data = datasets.load(name, args.data_root, args.max_samples, args.pca, args.download)
        evaluator = Evaluator(data.X, data.labels, anchors=args.anchors)
        first: dict[str, tuple[Evaluation, Any]] = {}
        for method in chosen:
            for seed in range(args.seeds):
                entry: dict[str, Any] = {
                    "dataset": data.name,
                    "n": data.X.shape[0],
                    "dims": data.X.shape[1],
                    "method": method.label,
                    "seed": seed,
                }
                try:
                    outcome = methods.run(method, data.X, seed, device)
                    evaluation = evaluator(outcome.embedding)
                except Exception as error:
                    failures += 1
                    entry |= {"error": f"{type(error).__name__}: {error}", "scores": {}}
                    summary = entry["error"]
                else:
                    entry |= {
                        "graph_s": None if outcome.graph_s is None else round(outcome.graph_s, 3),
                        "embed_s": round(outcome.embed_s, 3),
                        "scores": {key: round(v, 5) for key, v in evaluation.scores.items()},
                    }
                    first.setdefault(method.label, (evaluation, outcome.embedding))
                    summary = f"{outcome.embed_s:.1f}s AUC R_NX={evaluation.scores['auc_rnx']:.3f}"
                print(f"{data.name} {method.label} seed={seed}: {summary}", flush=True)
                result["runs"].append(entry)
                args.out.write_text(json.dumps(result, indent=1) + "\n")
        if args.plots and first:
            _plot(args.plots, data, first)
        if args.gallery and first:
            gallery_rows.append(_gallery_row(data, chosen, result["runs"], first))
        if args.embeddings:
            for label, (_, embedding) in first.items():
                _save_embedding(args.embeddings, data, label, embedding)

    if gallery_rows:
        from . import plots

        args.gallery.parent.mkdir(parents=True, exist_ok=True)
        plots.gallery(args.gallery, gallery_rows)

    table = report.markdown([args.out])
    args.out.with_suffix(".md").write_text(table)
    print(f"\n{table}\nWritten to {args.out} and {args.out.with_suffix('.md')}")
    return 1 if failures else 0


def time_epochs(args: argparse.Namespace) -> int:
    device = _auto_device() if args.device == "auto" else args.device
    options = methods.parse("fvhd:" + ",".join(args.options)).options
    rows = []
    for n_points in args.points:
        for compile in args.compile:
            row = speed.measure(device, n_points, compile == "on", repeats=args.repeats, **options)
            rows.append(row)
            print(row, flush=True)
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps({"meta": _metadata(), "rows": rows}, indent=1))
    print(f"\n{speed.markdown(rows)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks",
        description="Measure embedding quality and speed. See https://github.com/langMonk/FVHD/wiki/Benchmarks.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    runner = commands.add_parser("run", help="embed, score and write a result file")
    runner.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    runner.add_argument("--methods", nargs="+", default=DEFAULT_METHODS, metavar="NAME[:K=V,...]")
    runner.add_argument("--seeds", type=int, default=5)
    runner.add_argument("--device", default="auto", help="auto, cpu, cuda or mps (default: auto)")
    runner.add_argument("--max-samples", type=int, default=60_000)
    runner.add_argument(
        "--pca",
        type=int,
        default=50,
        help="0 disables PCA, sparse data keep their features (default: 50)",
    )
    runner.add_argument("--anchors", type=int, default=1000, help="query points for rank metrics")
    runner.add_argument("--data-root", type=Path, default=ROOT)
    runner.add_argument("--download", action="store_true", help="fetch missing datasets")
    runner.add_argument("--plots", type=Path, help="folder for PNG plots of the first seed")
    runner.add_argument("--gallery", type=Path, help="PNG of all embeddings side by side")
    runner.add_argument("--embeddings", type=Path, help="folder for the first seed's embeddings")
    runner.add_argument("--out", type=Path, default=Path("benchmark-results/latest.json"))

    reporter = commands.add_parser("report", help="print tables for one or more result files")
    reporter.add_argument("files", nargs="+", type=Path)

    painter = commands.add_parser("gallery", help="draw saved embeddings from several runs")
    painter.add_argument("files", nargs="+", type=Path, help="result files")
    painter.add_argument("--embeddings", type=Path, required=True, help="folder given to run")
    painter.add_argument("--datasets", nargs="+", required=True, help="one row each")
    painter.add_argument("--methods", nargs="+", required=True, help="one column each")
    painter.add_argument("--out", type=Path, required=True)

    timer = commands.add_parser("speed", help="time epochs and peak memory on random graphs")
    timer.add_argument("--device", default="auto", help="auto, cpu, cuda or mps (default: auto)")
    timer.add_argument("--points", nargs="+", type=int, default=[60_000, 1_000_000])
    timer.add_argument("--compile", nargs="+", choices=["off", "on"], default=["off", "on"])
    timer.add_argument("--repeats", type=int, default=3)
    timer.add_argument("--options", nargs="*", default=[], metavar="K=V", help="FVHD options")
    timer.add_argument("--out", type=Path, help="JSON file for the rows")

    args = parser.parse_args(argv)
    if args.command == "report":
        print(report.markdown(args.files))
        return 0
    if args.command == "speed":
        return time_epochs(args)
    if args.command == "gallery":
        return gallery(args)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
