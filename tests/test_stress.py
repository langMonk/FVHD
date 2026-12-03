import numpy as np
import pytest
import torch

from fvhd import FVHD
from fvhd.stress import stress

N = 40
NN = 5
RN = 2


def model_at_epoch(epoch, kernel="stress", graded=False):
    generator = torch.Generator().manual_seed(0)
    model = FVHD(nn=NN, rn=RN, c=0.3, epochs=100, mutual_neighbors_epochs=20, verbose=False)
    model._n_samples = N
    model._current_epoch = epoch
    model._c = 0.3
    model._kernel = kernel
    if graded:
        model._rn_targets = 0.5 + torch.rand((N, RN, 1), dtype=torch.float64, generator=generator)
    model._x = torch.randn((N, 1, 2), dtype=torch.float64, generator=generator)
    return model


def random_pairs(count, seed):
    return torch.randint(N, (N * count,), generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize(
    ("kernel", "graded"), [("stress", False), ("stress", True), ("cauchy", False)]
)
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("epoch", [0, 90])
def test_force_is_half_the_stress_gradient(epoch, weighted, kernel, graded):
    model = model_at_epoch(epoch, kernel, graded)
    if weighted:
        model._nn_weights = torch.rand(
            (N, NN, 1), dtype=torch.float64, generator=torch.Generator().manual_seed(3)
        )
    nn, rn = random_pairs(NN, 1), random_pairs(RN, 2)
    nn_diffs, nn_dist = model._calculate_distances(nn)
    rn_diffs, rn_dist = model._calculate_distances(rn)
    f_nn, f_rn = getattr(model, "_FVHD__compute_forces")(
        rn_dist, nn_diffs.clone(), rn_diffs.clone(), nn_dist, nn, rn
    )

    assert model._x is not None
    model._x.requires_grad_()
    _, nn_dist = model._calculate_distances(nn)
    _, rn_dist = model._calculate_distances(rn)
    model._stress(nn_dist, rn_dist, model._in_late_phase()).backward()

    assert model._x.grad is not None
    torch.testing.assert_close(f_nn + model._c * f_rn, model._x.grad / 2, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_net_force_adds_each_pair_force_and_its_reaction(device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS is not available")
    model = model_at_epoch(0)
    pair_forces = torch.randn((N, NN, 2), generator=torch.Generator().manual_seed(4))
    partners = random_pairs(NN, 5)
    expected = pair_forces.sum(dim=1).numpy()
    np.subtract.at(expected, partners.numpy(), pair_forces.reshape(-1, 2).numpy())

    net = model._net_force(pair_forces.to(device), partners.to(device))

    np.testing.assert_allclose(net.squeeze(1).cpu().numpy(), expected, atol=1e-5)


def test_reported_stress_sums_over_edges():
    nn_dist = torch.full((N, NN, 1), 2.0)
    rn_dist = torch.full((N, RN, 1), 3.0)

    assert stress(nn_dist, rn_dist, 0.5).item() == pytest.approx(N * NN * 4 + 0.5 * N * RN * 4)


def test_constant_pull_counts_distance_linearly():
    nn_dist = torch.full((N, NN, 1), 2.0)
    rn_dist = torch.full((N, RN, 1), 1.0)

    assert stress(nn_dist, rn_dist, 0.5, constant_pull=True).item() == pytest.approx(2 * N * NN * 2)


@pytest.mark.parametrize("optimizer", [torch.optim.SGD, torch.optim.Adam])
def test_optimizer_result_does_not_depend_on_the_number_of_points(optimizer):
    copies = 5
    X = np.random.default_rng(0).normal(size=(N, 4)).astype(np.float32)
    nn_idx = FVHD(nn=NN, verbose=False, mutual_neighbors_epochs=None)._compute_graphs(X)[0]
    rn_idx = random_pairs(RN, 3).numpy().reshape(N, RN)
    init = np.random.default_rng(1).normal(size=(N, 2))

    def fit(n_copies):
        offsets = np.arange(n_copies).repeat(N)[:, None] * N
        model = FVHD(
            nn=NN,
            rn=RN,
            epochs=30,
            verbose=False,
            optimizer=optimizer,
            optimizer_kwargs={"lr": 0.05},
            init=np.tile(init, (n_copies, 1)),
        )
        return model.fit_transform(
            np.tile(X, (n_copies, 1)),
            nn_idx=np.tile(nn_idx, (n_copies, 1)) + offsets,
            rn_idx=np.tile(rn_idx, (n_copies, 1)) + offsets,
        )

    np.testing.assert_allclose(fit(copies)[:N], fit(1), atol=1e-4)


def test_diverging_optimizer_raises_an_error():
    X = np.random.default_rng(0).normal(size=(300, 4)).astype(np.float32)
    model = FVHD(
        epochs=500,
        verbose=False,
        optimizer=torch.optim.SGD,
        optimizer_kwargs={"lr": 1000.0},
        random_state=0,
    )

    with pytest.raises(RuntimeError, match="smaller learning rate"):
        model.fit(X)


def test_graded_targets_pull_random_pairs_to_their_target():
    nn_dist = torch.zeros((N, NN, 1))
    rn_dist = torch.full((N, RN, 1), 2.0)

    assert stress(nn_dist, rn_dist, 1.0, rn_targets=2.0).item() == 0.0
    assert stress(nn_dist, rn_dist, 1.0).item() == pytest.approx(N * RN)


def test_cauchy_forces_are_bounded():
    distances = torch.logspace(-3, 3, 200, dtype=torch.float64).reshape(-1, 1, 1)
    nn_dist = distances.clone().requires_grad_()
    rn_dist = distances.clone().requires_grad_()
    stress(nn_dist, rn_dist, 1.0, kernel="cauchy").backward()

    assert nn_dist.grad is not None and rn_dist.grad is not None
    assert nn_dist.grad.max() <= np.sqrt(2) + 1e-9
    assert (rn_dist.grad <= 0).all() and rn_dist.grad.min() > -1
    assert stress(nn_dist, torch.zeros_like(rn_dist), 1.0, kernel="cauchy").isfinite()


def test_optimizer_mode_builds_no_mutual_graph():
    X = np.random.default_rng(0).normal(size=(N, 4)).astype(np.float32)
    nn_idx, mutual_idx, _ = FVHD(optimizer=torch.optim.Adam, verbose=False)._compute_graphs(X)

    assert nn_idx.shape == (N, 8)
    assert mutual_idx is None
