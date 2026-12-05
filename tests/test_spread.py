import numpy as np
import pytest
import torch

from fvhd import FVHD
from fvhd.config import FVHDConfig
from fvhd.spread import MAX_CELLS, MIN_CELLS, DensityField, cells_for, field_force, splat


def generator():
    return torch.Generator().manual_seed(0)


def test_about_one_point_per_cell_within_bounds():
    assert cells_for(60_000) == 245
    assert cells_for(10) == MIN_CELLS
    assert cells_for(10**8) == MAX_CELLS


def test_the_kernel_splats_like_torch():
    pytest.importorskip("numba")
    x = torch.randn((3000, 2), generator=generator())
    frame = torch.tensor([-3.0, -3.0, 5.0])
    found = splat(x, frame, 40, kernel=True)

    expected = splat(x, frame, 40).view(40, 40)
    torch.testing.assert_close(found, expected)
    assert found.sum() == pytest.approx(len(x))


def test_points_beside_a_pile_are_pushed_away_from_it():
    draws = generator()
    background = torch.rand((4000, 2), generator=draws) * 10
    pile = 5 + 0.1 * torch.randn((1000, 2), generator=draws)
    x = torch.cat([background, pile])
    field, frame = DensityField(1.0, len(x), 1).update(x, 0)
    probes = torch.tensor([[5.6, 5.0], [4.4, 5.0], [5.0, 5.6], [5.0, 4.4]])

    force = field_force(field, frame, probes)

    moves = -force
    assert moves[0, 0] > 0 and moves[1, 0] < 0 and moves[2, 1] > 0 and moves[3, 1] < 0
    assert force[:, 0].abs()[:2].min() > 10 * force[:, 1].abs()[:2].max()


def test_a_uniform_layout_feels_almost_nothing_inside():
    side = torch.linspace(0, 1, 200)
    x = torch.cartesian_prod(side, side)
    field, frame = DensityField(1.0, len(x), 1).update(x, 0)

    inside = torch.rand((500, 2), generator=generator()) * 0.6 + 0.2
    edge = torch.tensor([[0.0, 0.5], [1.0, 0.5]])
    assert field_force(field, frame, inside).abs().max() < 0.05
    assert field_force(field, frame, edge).abs().max() > 0.2


def test_the_grid_stays_put_and_the_density_is_refreshed_every_few_epochs(monkeypatch):
    refreshed = []
    compute = DensityField._field

    def counted(self, x, frame):
        refreshed.append(frame)
        return compute(self, x, frame)

    monkeypatch.setattr(DensityField, "_field", counted)
    monkeypatch.setattr(FVHD, "_spread_every", 3)
    X = np.random.default_rng(0).normal(size=(300, 5)).astype(np.float32)
    FVHD(epochs=20, mutual_neighbors_epochs=7, spread=1.0, verbose=False).fit(X)

    assert len(refreshed) == 3
    assert all(frame is refreshed[0] for frame in refreshed)


@pytest.mark.parametrize(
    ("dimensions", "late", "spread"), [(3, 2, 1.0), (2, None, 1.0), (2, 2, 0.0), (2, 2, None)]
)
def test_it_needs_a_late_phase_in_two_dimensions(monkeypatch, dimensions, late, spread):
    created = []
    monkeypatch.setattr(DensityField, "update", lambda *args: created.append(args))
    X = np.random.default_rng(0).normal(size=(100, 5)).astype(np.float32)
    model = FVHD(n_components=dimensions, epochs=5, mutual_neighbors_epochs=late, spread=spread)
    model.set_params(verbose=False).fit(X)

    assert not created


def test_the_strength_cannot_be_negative():
    with pytest.raises(ValueError, match="greater than or equal to 0"):
        FVHDConfig(spread=-1)
