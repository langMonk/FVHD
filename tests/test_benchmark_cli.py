import json

import numpy as np
import pytest

from benchmarks import datasets, methods, report
from benchmarks.__main__ import main
from benchmarks.metrics import Evaluator


def test_parse_method_options():
    method = methods.parse("fvhd:nn=3,c=0.05,mutual_neighbors_epochs=None,metric=cosine")

    assert method.name == "fvhd"
    assert method.options == {
        "nn": 3,
        "c": 0.05,
        "mutual_neighbors_epochs": None,
        "metric": "cosine",
    }


@pytest.mark.parametrize("spec", ["unknown", "fvhd:nn"])
def test_parse_rejects_bad_specs(spec):
    with pytest.raises(ValueError):
        methods.parse(spec)


def test_unknown_dataset_lists_known_names():
    with pytest.raises(ValueError, match="digits"):
        datasets.load("nope")


def test_missing_images_are_not_downloaded(tmp_path):
    with pytest.raises(FileNotFoundError, match="--download"):
        datasets.load("mnist", tmp_path)


def test_npz_dataset_is_shuffled_subsampled_and_reduced(tmp_path):
    X = np.random.default_rng(0).normal(size=(200, 60))
    y = np.repeat(np.arange(4), 50)
    np.savez(tmp_path / "custom.npz", X=X, y=y)

    data = datasets.load(f"npz:{tmp_path / 'custom.npz'}", max_samples=120, pca=10)

    assert (data.name, data.X.shape, data.X.dtype) == ("custom", (120, 10), np.float32)
    assert data.labels is not None
    assert (np.diff(data.labels) < 0).any()


def test_datasets_of_equal_shape_do_not_share_a_cached_graph():
    rng = np.random.default_rng(0)
    runner = methods.FVHDRunner()
    for _ in range(3):
        X = rng.normal(size=(100, 4)).astype(np.float32)
        runner(X, {"epochs": 1, "nn": 3}, 0, "cpu")
        del X

    assert len(runner._graphs) == 3


def test_cached_graphs_are_separate_for_each_helper_factor():
    X = np.random.default_rng(0).normal(size=(100, 4)).astype(np.float32)
    runner = methods.FVHDRunner()
    for factor in (1, 4):
        runner(X, {"epochs": 1, "nn": 3, "mutual_helper_factor": factor}, 0, "cpu")

    assert len(runner._graphs) == 2


def test_same_seed_gives_same_embedding_on_cpu():
    X = datasets.load("digits", max_samples=300).X
    method = methods.parse("fvhd:epochs=20")
    first, again, other = (methods.run(method, X, seed, "cpu").embedding for seed in (0, 0, 1))

    np.testing.assert_allclose(first, again, atol=1e-5)
    assert np.abs(first - other).mean() > 0.01


def test_cli_writes_results_and_compares_files(tmp_path, capsys):
    out = tmp_path / "old.json"
    arguments = ["run", "--datasets", "digits", "--max-samples", "300", "--device", "cpu"]
    arguments += ["--methods", "fvhd:epochs=20", "pca", "--seeds", "2", "--out", str(out)]
    arguments += ["--plots", str(tmp_path / "plots"), "--gallery", str(tmp_path / "gallery.png")]

    assert main(arguments) == 0
    result = json.loads(out.read_text())
    assert len(result["runs"]) == 4
    assert result["settings"]["device"] == "cpu"
    assert "`fvhd:epochs=20` | 2 |" in out.with_suffix(".md").read_text()
    assert len(list((tmp_path / "plots").glob("*.png"))) == 4
    assert (tmp_path / "gallery.png").stat().st_size > 0

    new = tmp_path / "new.json"
    new.write_text(out.read_text())
    capsys.readouterr()
    assert main(["report", str(out), str(new)]) == 0
    table = capsys.readouterr().out
    assert "`pca` | new | 2 |" in table
    assert "`pca` | old | 2 |" in table


def test_failed_method_is_reported_but_does_not_stop_the_run(tmp_path):
    out = tmp_path / "result.json"
    arguments = ["run", "--datasets", "digits", "--max-samples", "200", "--device", "cpu"]
    arguments += ["--methods", "fvhd:not_an_option=1", "pca", "--seeds", "1", "--out", str(out)]

    assert main(arguments) == 1
    assert "0 (1 failed)" in report.markdown([out])
    assert "TypeError" in json.loads(out.read_text())["runs"][0]["error"]


@pytest.mark.parametrize(
    ("name", "module"),
    [("umap", "umap"), ("opentsne", "openTSNE"), ("pacmap", "pacmap"), ("trimap", "trimap")],
)
def test_installed_baselines_are_not_silently_broken(name, module):
    pytest.importorskip(module)
    data = datasets.load("digits")
    embedding = methods.run(methods.parse(name), data.X, 0, "cpu").embedding

    assert Evaluator(data.X, data.labels)(embedding).scores["cf10"] > 0.9


def test_speed_writes_a_row_per_size_and_setting(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("benchmarks.speed.WARM_POINTS", 300)
    out = tmp_path / "speed.json"
    arguments = ["speed", "--device", "cpu", "--points", "400", "--repeats", "1"]
    main([*arguments, "--options", "rn_targets=unit", "--out", str(out)])

    rows = json.loads(out.read_text())["rows"]
    assert [row["compile"] for row in rows] == [False, True]
    assert all(row["options"] == {"rn_targets": "unit"} and row["main_ms"] > 0 for row in rows)
    assert "| cpu | 400 | False |" in capsys.readouterr().out
