import numpy as np
import pytest
import torch

from fvhd import FVHD
from fvhd.engine import add_reactions, force_step, pair_distances
from fvhd.stress import stress

N = 40
NN = 5
RN = 2
C = 0.3
TAIL = 1.0


def pairs(count, seed):
    return torch.randint(N, (count, N), generator=torch.Generator().manual_seed(seed))


def half_gradient_and_net_force(kernel, graded, weighted, late, per_column):
    generator = torch.Generator().manual_seed(0)
    x = torch.randn((N, 2), dtype=torch.float64, generator=generator)
    neighbors, partners = pairs(NN, 1), pairs(RN, 2)
    targets = 0.5 + torch.rand((RN, N), dtype=torch.float64, generator=generator)
    if not graded:
        targets = torch.ones_like(targets)
    weights = torch.rand((NN, N), dtype=torch.float64, generator=generator) if weighted else None
    params = torch.tensor([0.0, 1.0, C, 0.0, 1.0, 0.0, TAIL, 0.5], dtype=torch.float64)

    _, velocity, *_ = force_step(
        x,
        torch.zeros_like(x),
        torch.tensor(0.0),
        torch.zeros(10),
        neighbors,
        partners,
        targets,
        torch.arange(RN),
        weights,
        params,
        kernel=kernel,
        late=late,
        limit=False,
        autoadapt=False,
        per_column=per_column,
    )

    x.requires_grad_()
    near, far = pair_distances(x, neighbors), pair_distances(x, partners)
    stress(near, far, C, TAIL if late else None, weights, kernel, targets).backward()
    assert x.grad is not None
    return x.grad / 2, -velocity


@pytest.mark.parametrize(
    ("kernel", "graded"), [("stress", False), ("stress", True), ("cauchy", False)]
)
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("per_column", [False, True])
def test_force_is_half_the_stress_gradient(kernel, graded, weighted, late, per_column):
    half_gradient, net_force = half_gradient_and_net_force(
        kernel, graded, weighted, late, per_column
    )

    torch.testing.assert_close(net_force, half_gradient, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize(("device", "per_column"), [("cpu", True), ("cpu", False), ("mps", False)])
def test_reactions_push_back_on_each_partner(device, per_column):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS is not available")
    forces = torch.randn((NN, N, 2), generator=torch.Generator().manual_seed(4))
    partners = pairs(NN, 5)
    expected = np.zeros((N, 2), dtype=np.float32)
    np.add.at(expected, partners.reshape(-1).numpy(), forces.reshape(-1, 2).numpy())

    total = torch.zeros((N, 2), device=device)
    reactions = add_reactions(total, forces.to(device), partners.to(device), per_column)

    np.testing.assert_allclose(reactions.cpu().numpy(), expected, atol=1e-5)


def test_reported_stress_sums_over_edges():
    nn_dist = torch.full((N, NN, 1), 2.0)
    rn_dist = torch.full((N, RN, 1), 3.0)

    assert stress(nn_dist, rn_dist, 0.5).item() == pytest.approx(N * NN * 4 + 0.5 * N * RN * 4)


def test_the_late_pull_counts_distance_linearly_then_logarithmically():
    nn_dist = torch.full((N, NN, 1), 2.0)
    rn_dist = torch.full((N, RN, 1), 1.0)

    assert stress(nn_dist, rn_dist, 0.5, tail=3.0).item() == pytest.approx(2 * N * NN * 2)
    beyond = 2 * N * NN * 0.5 * (1 + np.log(4))
    assert stress(nn_dist, rn_dist, 0.5, tail=0.5).item() == pytest.approx(beyond)


def test_the_late_pull_weakens_beyond_the_tail():
    near = torch.tensor([[0.5], [1.0], [2.0], [8.0]], dtype=torch.float64).requires_grad_()
    stress(near, torch.ones((1, 1), dtype=torch.float64), 0.0, tail=1.0).backward()

    assert near.grad is not None
    np.testing.assert_allclose(near.grad.squeeze(), [2.0, 2.0, 1.0, 0.25])


@pytest.mark.parametrize("optimizer", [torch.optim.SGD, torch.optim.Adam])
def test_optimizer_result_does_not_depend_on_the_number_of_points(optimizer):
    copies = 5
    X = np.random.default_rng(0).normal(size=(N, 4)).astype(np.float32)
    nn_idx = FVHD(nn=NN, verbose=False, mutual_neighbors_epochs=None)._compute_graphs(X)[0]
    rn_idx = pairs(RN, 3).T.numpy()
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
