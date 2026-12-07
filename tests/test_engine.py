from typing import Any

import numpy as np
import pytest
import torch
from sklearn.datasets import load_digits
from sklearn.manifold import trustworthiness
from sklearn.neighbors import KNeighborsClassifier

from fvhd import FVHD, metal, native
from fvhd.engine import COMPILE_AFTER, MPS_AFTER, Backend, Engine, pick_device, worth_compiling

X = np.random.default_rng(0).normal(size=(120, 6)).astype(np.float32)
HOST_READS = ("item", "tolist", "numpy", "cpu", "__bool__", "__float__", "__int__", "__index__")


def refuse(name):
    def read(*args, **kwargs):
        raise AssertionError(f"Tensor.{name} reads a value on the host")

    return read


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"schedule": "autoadapt"},
        {"rn_targets": "unit"},
        {"kernel": "cauchy"},
        {"shared_neighbors": 15},
        {"rn_resample_every": 0},
        {"spread": 1.0, "rank_decay": 0.5},
    ],
)
def test_the_loop_never_reads_a_tensor_on_the_host(monkeypatch, options):
    step = Engine.step

    def strict_step(self, epoch):
        with monkeypatch.context() as strict:
            for name in HOST_READS:
                strict.setattr(torch.Tensor, name, refuse(name))
            step(self, epoch)

    monkeypatch.setattr(Engine, "step", strict_step)
    model = FVHD(epochs=40, mutual_neighbors_epochs=10, verbose=False, random_state=0, **options)

    assert np.isfinite(model.fit_transform(X)).all()


def backends():
    available = [("cpu", False)]
    if native.numba_installed():
        available.append(("cpu", True))
    if torch.backends.mps.is_available():
        available += [("mps", False), ("mps", True)]
    if torch.cuda.is_available():
        available += [("cuda", False), ("cuda", True)]
    return available


@pytest.fixture(scope="module")
def digits():
    data = load_digits()
    nn_idx, mutual_idx, _ = FVHD(verbose=False)._compute_graphs(data.data)
    return data.data, data.target, nn_idx, mutual_idx


def quality(digits, device, compile):
    X_digits, labels, nn_idx, mutual_idx = digits
    model = FVHD(device=device, compile=compile, verbose=False, random_state=0)
    embedding = model.fit_transform(X_digits, nn_idx=nn_idx, mutual_idx=mutual_idx)
    purity = KNeighborsClassifier(10).fit(embedding, labels).score(embedding, labels)
    return purity, trustworthiness(X_digits, embedding, n_neighbors=10)


@pytest.mark.parametrize(("device", "compile"), backends())
def test_every_backend_gives_the_same_quality(digits, device, compile):
    reference = quality(digits, "cpu", False)

    np.testing.assert_allclose(quality(digits, device, compile), reference, atol=0.01)


def test_a_failed_compile_falls_back_to_the_plain_step(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("no compiler")

    def torch_only(device, compile, *args):
        return Backend(device, compile)

    monkeypatch.setattr(torch, "compile", lambda function, **options: broken)
    monkeypatch.setattr("fvhd.fvhd.make_backend", torch_only)
    with pytest.warns(UserWarning, match="running without it"):
        embedding = FVHD(epochs=20, compile=True, verbose=False, random_state=0).fit_transform(X)

    expected = FVHD(epochs=20, compile=False, verbose=False, random_state=0).fit_transform(X)
    np.testing.assert_array_equal(embedding, expected)


def test_compiling_is_chosen_by_device_and_size(monkeypatch):
    monkeypatch.delitem(__import__("sys").modules, "torch._dynamo", raising=False)
    mps, cpu = torch.device("mps"), torch.device("cpu")

    assert worth_compiling(mps, COMPILE_AFTER)
    assert not worth_compiling(mps, COMPILE_AFTER / 10)
    assert not worth_compiling(cpu, COMPILE_AFTER * 100)
    assert Backend("cpu", compile=None, point_epochs=COMPILE_AFTER * 100).compiled is False


def test_auto_picks_a_gpu_when_it_pays_off(monkeypatch):
    monkeypatch.setattr(native, "numba_installed", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(metal, "available", lambda: True)

    assert pick_device("auto", 1000) == "mps"
    assert pick_device("auto", MPS_AFTER, compile=False) == "mps"
    assert pick_device("auto", MPS_AFTER / 10, compile=False) == "cpu"
    assert pick_device("auto", MPS_AFTER / 10, dims=4) == "cpu"
    assert pick_device("cpu", MPS_AFTER) == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert pick_device("auto", 0) == "cuda"


def test_the_fit_records_the_device_it_picked():
    model = FVHD(device="auto", epochs=10, verbose=False, random_state=0).fit(X)

    assert model.device_ == pick_device("auto", len(X) * 10)


def graph_only(**options: Any):
    nn_idx = FVHD(verbose=False)._compute_graphs(X)[0]
    model = FVHD(epochs=30, verbose=False, random_state=0, **options)
    return model.fit_transform(None, nn_idx=nn_idx)


def test_a_graph_is_enough_with_a_random_start_and_unit_targets():
    embedding = graph_only(init="random", rn_targets="unit")

    assert embedding.shape == (len(X), 2) and np.isfinite(embedding).all()


@pytest.mark.parametrize(
    ("options", "message"),
    [({"rn_targets": "unit"}, "init='pca'"), ({"init": "random"}, "rn_targets='distance'")],
)
def test_a_graph_alone_rejects_what_needs_the_data(options, message):
    with pytest.raises(ValueError, match=message):
        graph_only(**options)


def test_data_or_a_graph_is_required():
    with pytest.raises(ValueError, match="nn_idx or graph"):
        FVHD(verbose=False).fit_transform(None)


def test_the_data_never_reaches_the_device(monkeypatch):
    uploads = []
    to = torch.Tensor.to

    def traced(self, *args, **kwargs):
        uploads.append(tuple(self.shape))
        return to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", traced)
    FVHD(epochs=5, verbose=False, random_state=0).fit(X)

    assert X.shape not in uploads
