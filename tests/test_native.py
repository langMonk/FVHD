import itertools

import numpy as np
import pytest
import torch

from fvhd import FVHD, native
from fvhd.engine import NATIVE_AFTER, Backend, NativeBackend, make_backend
from fvhd.sampling import PartnerSampler, ShiftSampler, random_partners
from fvhd.spread import DensityField

pytestmark = pytest.mark.skipif(not native.numba_installed(), reason="needs numba (fvhd[fast])")
N_POINTS = 500
X = np.random.default_rng(0).normal(size=(300, 6)).astype(np.float32)


def run(backend, dims, kernel, late, weighted, shifted, limit, autoadapt, spread=False):
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(N_POINTS, dims, generator=generator)
    velocity = torch.randn(N_POINTS, dims, generator=generator)
    neighbors = random_partners(N_POINTS, 8, generator=generator)
    neighbors[:, :20] = torch.arange(20)
    shape = (8, 1) if weighted == "column" else (8, N_POINTS)
    weights = torch.rand(shape, generator=generator) + 0.5 if weighted else None
    reactions = torch.rand((8, N_POINTS), generator=generator) < 0.7 if late else None
    if shifted:
        cpu = torch.device("cpu")
        sampler = ShiftSampler.random(N_POINTS, 2, 1, cpu, torch.int64, generator, generator)
    else:
        pool = random_partners(N_POINTS, 32, generator=generator)
        targets = torch.rand(32, N_POINTS, generator=generator) + 0.5
        sampler = PartnerSampler(pool, targets, 2, 1, generator)
    params = torch.tensor([0.9, 0.3, 2.0, 1.0 if limit else 0.0, 0.95, 0.8, 0.7, 0.4])
    eta, speeds = torch.tensor(0.2), torch.zeros(10)
    pushes = torch.randn(N_POINTS, dims, generator=generator)
    field, frame = DensityField(0.5, N_POINTS, 1).update(x, 0) if spread else (None, None)
    for _ in range(3):
        x, velocity, eta, speeds, pushes = backend.step(
            x,
            velocity,
            eta,
            speeds,
            neighbors,
            *sampler.step_inputs(),
            weights,
            params,
            kernel=kernel,
            late=late,
            limit=limit,
            autoadapt=autoadapt,
            shifted=shifted,
            pushes=pushes,
            field=field,
            frame=frame,
            reactions=reactions,
        )
    return x, velocity, eta, pushes


@pytest.mark.parametrize("dims", [2, 3])
@pytest.mark.parametrize(
    "options", list(itertools.product(["stress", "cauchy"], *[[False, True]] * 5))
)
def test_the_kernel_takes_the_same_step_as_torch(dims, options):
    expected = run(Backend("cpu", compile=False), dims, *options)
    found = run(NativeBackend(), dims, *options)

    for value, reference in zip(found, expected):
        np.testing.assert_allclose(value, reference, atol=1e-4)


@pytest.mark.parametrize("late", [False, True])
def test_one_weight_per_column_takes_the_same_step_as_torch(late):
    options = ("stress", late, "column", False, True, False)
    expected = run(Backend("cpu", compile=False), 2, *options)
    found = run(NativeBackend(), 2, *options)

    for value, reference in zip(found, expected):
        np.testing.assert_allclose(value, reference, atol=1e-4)


@pytest.mark.parametrize("shifted", [False, True])
def test_the_kernel_spreads_like_torch(shifted):
    options = ("stress", True, False, shifted, True, False)
    expected = run(Backend("cpu", compile=False), 2, *options, spread=True)
    found = run(NativeBackend(), 2, *options, spread=True)
    plain = run(Backend("cpu", compile=False), 2, *options)

    for value, reference in zip(found, expected):
        np.testing.assert_allclose(value, reference, atol=1e-4)
    assert not np.allclose(expected[0], plain[0], atol=1e-3)


def test_a_failing_kernel_falls_back_to_torch(monkeypatch):
    def broken(*args):
        raise RuntimeError("no kernel")

    monkeypatch.setattr(native, "epoch", broken)
    with pytest.warns(UserWarning, match="running without it"):
        found = run(NativeBackend(), 2, "stress", False, False, False, True, False)

    expected = run(Backend("cpu", compile=False), 2, "stress", False, False, False, True, False)
    for value, reference in zip(found, expected):
        np.testing.assert_array_equal(value, reference)


def test_the_fit_leaves_the_initial_positions_alone():
    init = np.random.default_rng(1).normal(size=(len(X), 2)).astype(np.float32)
    kept = init.copy()
    FVHD(init=init, epochs=20, compile=True, verbose=False, random_state=0).fit(X)

    np.testing.assert_array_equal(init, kept)


def test_the_cpu_backend_is_chosen_by_size_and_dimensions():
    assert isinstance(make_backend("cpu", None, NATIVE_AFTER), NativeBackend)
    assert isinstance(make_backend("cpu", None, NATIVE_AFTER / 10), Backend)
    assert isinstance(make_backend("cpu", False, NATIVE_AFTER * 10), Backend)
    with pytest.warns(UserWarning, match="2 or 3 dimensions"):
        assert isinstance(make_backend("cpu", True, 0, dims=4), Backend)


def test_compiling_on_the_cpu_without_numba_warns(monkeypatch):
    monkeypatch.setattr(native, "numba_installed", lambda: False)

    with pytest.warns(UserWarning, match="fvhd\\[fast\\]"):
        assert isinstance(make_backend("cpu", True, 0), Backend)


def test_the_kernel_runs_on_n_jobs_threads():
    import numba

    backend = NativeBackend(n_jobs=2)
    run(backend, 2, "stress", False, False, False, True, False)

    assert backend.threads == numba.get_num_threads() == 2
    assert NativeBackend(n_jobs=-1).threads == min(native.all_threads(), native.thread_limit())


def test_the_thread_count_does_not_change_the_embedding():
    def fit(n_jobs):
        model = FVHD(epochs=30, compile=True, n_jobs=n_jobs, verbose=False, random_state=0)
        return model.fit_transform(X)

    np.testing.assert_array_equal(fit(1), fit(4))
