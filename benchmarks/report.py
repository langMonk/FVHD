"""Turn benchmark result files into Markdown tables."""

import json
from pathlib import Path
from typing import Any

import numpy as np

COLUMNS = {
    "cf2": "cf2",
    "cf10": "cf10",
    "cf100": "cf100",
    "qnx15": "Q_NX(15)",
    "auc_rnx": "AUC R_NX",
    "auc_gnn": "AUC G_NN",
    "trust15": "trust15",
    "cont15": "cont15",
    "triplet": "triplet",
    "spearman": "spearman",
}


def _mean_std(values: list[float | None]) -> str:
    present = [value for value in values if value is not None]
    if not present:
        return "–"
    mean = f"{np.mean(present):.3f}"
    return mean if len(present) == 1 else f"{mean} ± {np.std(present):.3f}"


def _median(values: list[float | None]) -> str:
    """Median time. The first run of a method can include just-in-time compilation."""
    present = [value for value in values if value is not None]
    return f"{np.median(present):.1f}" if present else "–"


def markdown(paths: list[Path]) -> str:
    """
    Render one table per dataset. With several files, rows are labelled with the file
    name, so that two versions can be compared side by side.
    """
    results = {path.stem: json.loads(path.read_text()) for path in paths}
    lines: list[str] = []

    for name, result in results.items():
        meta, settings = result["meta"], result["settings"]
        code = f"commit `{meta['commit'][:7]}`" + (" + local changes" if meta["dirty"] else "")
        lines += [
            f"**{name}**: fvhd {meta['fvhd']} ({code}), device `{settings['device']}`, "
            f"{meta['platform']}, torch {meta['torch']}, Python {meta['python']}",
            "",
        ]

    datasets: dict[str, list[dict[str, Any]]] = {}
    for name, result in results.items():
        for run in result["runs"]:
            datasets.setdefault(run["dataset"], []).append({**run, "file": name})

    for dataset, runs in datasets.items():
        groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for run in runs:
            groups.setdefault((run["method"], run["file"]), []).append(run)
        reported = {key for run in runs for key in run["scores"]}
        columns = {key: title for key, title in COLUMNS.items() if key in reported}

        sizes = sorted({f"{run['n']:,} × {run['dims']}" for run in runs})
        header = ["method", *(["file"] if len(paths) > 1 else []), "seeds"]
        header += [*columns.values(), "graph [s]", "embed [s]"]
        lines += [f"### {dataset} ({', '.join(sizes)})", ""]
        lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]

        for (method, file), group in sorted(groups.items()) if len(paths) > 1 else groups.items():
            good = [run for run in group if "error" not in run]
            row = [f"`{method}`", *([file] if len(paths) > 1 else []), str(len(good))]
            if len(good) < len(group):
                row[-1] += f" ({len(group) - len(good)} failed)"
            row += [_mean_std([run["scores"].get(key) for run in good]) for key in columns]
            row += [_median([run[key] for run in good]) for key in ("graph_s", "embed_s")]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    return "\n".join(lines)
