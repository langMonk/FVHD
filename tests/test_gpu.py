import itertools

import numpy as np
import pytest
import torch

from fvhd import FVHD, cuda, gpu, metal
from fvhd.engine import Backend, CudaBackend, KernelBackend, MetalBackend, make_backend
from fvhd.sampling import PartnerSampler, ShiftSampler, random_partners
from fvhd.spread import DensityField, cloud_in_cell, splat

pytestmark = pytest.mark.filterwarnings("error:The .* kernel failed:UserWarning")
N_POINTS = 500
X = np.random.default_rng(0).normal(size=(300, 6)).astype(np.float32)
KERNELS = {"mps": (metal, MetalBackend), "cuda": (cuda, CudaBackend)}


@pytest.fixture(
    params=[
        pytest.param("mps", marks=pytest.mark.skipif(not metal.available(), reason="needs MPS")),
        pytest.param("cuda", marks=pytest.mark.skipif(not cuda.available(), reason="needs CUDA")),
    ]
)
def device(request):
    return request.param


def run(device, dims, kernel, late, weighted, shifted, limit, autoadapt, spread=False, flip=False):
    generator = torch.Generator().manual_seed(0)
    shape = (dims, N_POINTS) if flip else (N_POINTS, dims)
    x = torch.randn(shape, generator=generator)
    velocity = torch.randn(shape, generator=generator)
    if flip:
        x, velocity = x.T, velocity.T
    neighbors = random_partners(N_POINTS, 8, generator=generator)
    neighbors[:, :20] = torch.arange(20)
    neighbors[:, 20:40] = 7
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

    backend = Backend("cpu", compile=False) if device == "cpu" else KERNELS[device][1]()
    move = backend.device

    def index(tensor):
        return tensor.to(move, backend.index_dtype)

    pool, pool_targets, rows = sampler.step_inputs()
    pool = index(pool)
    pool_targets = index(pool_targets) if shifted else pool_targets.to(move)
    rows = index(rows) if shifted else rows.to(move)
    if autoadapt:
        eta, speeds = eta.to(move), speeds.to(move)
    x, velocity, pushes = x.to(move), velocity.to(move), pushes.to(move)
    neighbors = index(neighbors)
    weights, params = None if weights is None else weights.to(move), params.to(move)
    field = None if field is None else field.to(move)
    frame = None if frame is None else frame.to(move)
    reactions = None if reactions is None else reactions.to(move)
    for _ in range(3):
        x, velocity, eta, speeds, pushes = backend.step(
            x,
            velocity,
            eta,
            speeds,
            neighbors,
            pool,
            pool_targets,
            rows,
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
    assert pushes is not None
    return [value.cpu() for value in (x, velocity, eta, pushes)]


def assert_same_step(device, *options, **keywords):
    expected = run("cpu", *options, **keywords)
    found = run(device, *options, **keywords)
    for value, reference in zip(found, expected):
        np.testing.assert_allclose(value, reference, rtol=1e-5, atol=1e-4)
    return expected


@pytest.mark.parametrize("dims", [2, 3])
@pytest.mark.parametrize(
    "options", list(itertools.product(["stress", "cauchy"], *[[False, True]] * 5))
)
def test_the_kernel_takes_the_same_step_as_torch(device, dims, options):
    assert_same_step(device, dims, *options)


def test_positions_stored_by_column_take_the_same_step_as_torch(device):
    assert_same_step(device, 2, "stress", True, False, False, True, False, flip=True)


@pytest.mark.parametrize("late", [False, True])
def test_one_weight_per_column_takes_the_same_step_as_torch(device, late):
    assert_same_step(device, 2, "stress", late, "column", False, True, False)


@pytest.mark.parametrize("shifted", [False, True])
def test_the_kernel_spreads_like_torch(device, shifted):
    expected = assert_same_step(device, 2, "stress", True, False, shifted, True, False, spread=True)
    plain = run("cpu", 2, "stress", True, False, shifted, True, False)

    assert not np.allclose(expected[0], plain[0], atol=1e-3)


def test_the_reverse_lists_match_a_stable_sort(device):
    ends = torch.randint(0, 1000, (8, 1000), generator=torch.Generator().manual_seed(0))
    ends[:, :300] = 5
    starts, slots = gpu.inverse(ends.to(device), 1000)

    order = torch.sort(ends.reshape(-1), stable=True).indices
    counts = torch.bincount(ends.reshape(-1), minlength=1000)
    np.testing.assert_array_equal(slots.cpu(), order)
    np.testing.assert_array_equal(starts.cpu()[1:], counts.cumsum(0))


def test_the_density_matches_an_exact_scatter(device):
    x = torch.randn((3000, 2), generator=torch.Generator().manual_seed(0))
    x[:500] = 0.3
    x[500:1000] = 40.0
    frame = torch.tensor([-3.0, -3.0, 5.0])
    found = splat(x.to(device), frame.to(device), 40, kernel=True).cpu()

    index, weights = cloud_in_cell(x, frame, 40)
    exact = torch.zeros(40 * 40, dtype=torch.float64)
    exact.index_add_(0, index.reshape(-1), weights.reshape(-1).double())
    torch.testing.assert_close(found, exact.float())
    assert found.sum() == pytest.approx(len(x))


def test_a_failing_kernel_falls_back_to_torch(device, monkeypatch):
    def broken(*args):
        raise RuntimeError("no kernel")

    monkeypatch.setattr(gpu, "reverse_edges", broken)
    with pytest.warns(UserWarning, match="running without it"):
        embedding = FVHD(epochs=20, device=device, verbose=False, random_state=0).fit_transform(X)

    assert np.isfinite(embedding).all()


@pytest.mark.parametrize("kind", KERNELS)
def test_the_kernel_backend_is_chosen_by_compile_and_dimensions(kind, monkeypatch):
    kernels, kernel_backend = KERNELS[kind]
    monkeypatch.setattr(kernels, "available", lambda: True)

    assert isinstance(make_backend(kind, None, 0), kernel_backend)
    assert isinstance(make_backend(kind, True, 0, dims=3), kernel_backend)
    assert type(make_backend(kind, False, 0)) is Backend
    assert type(make_backend(kind, None, 0, dims=4)) is Backend
    monkeypatch.setattr(kernels, "available", lambda: False)
    assert not isinstance(make_backend(kind, None, 0), KernelBackend)


@pytest.mark.parametrize("options", [{}, {"rn_targets": "unit"}, {"schedule": "autoadapt"}])
def test_a_seed_repeats_the_embedding(device, options):
    def fit():
        model = FVHD(epochs=60, device=device, verbose=False, random_state=0, **options)
        return model.fit_transform(X)

    np.testing.assert_array_equal(fit(), fit())
