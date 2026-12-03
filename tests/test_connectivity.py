import numpy as np
import pytest

from fvhd import FVHD
from fvhd.knn import largest_component_share, smallest_connected_k

TWO_PAIRS_JOINED_BY_SECOND_NEIGHBOR = np.array([[1, 2], [0, 3], [3, 0], [2, 1]])


def test_share_counts_points_in_the_largest_component():
    triangle_and_pair = np.array([[1], [2], [0], [4], [3]])

    assert largest_component_share(triangle_and_pair) == pytest.approx(3 / 5)


def test_edges_connect_points_in_both_directions():
    all_point_to_first = np.array([[1], [0], [0], [0]])

    assert largest_component_share(all_point_to_first) == 1.0


def test_smallest_connected_k_stops_at_the_first_covering_k():
    assert smallest_connected_k(TWO_PAIRS_JOINED_BY_SECOND_NEIGHBOR, 0.5) == 1
    assert smallest_connected_k(TWO_PAIRS_JOINED_BY_SECOND_NEIGHBOR, 0.99) == 2


def test_smallest_connected_k_is_none_when_coverage_is_out_of_reach():
    two_separate_pairs = np.array([[1], [0], [3], [2]])

    assert smallest_connected_k(two_separate_pairs, 0.99) is None


def two_lines(spacing, n=40):
    line = np.arange(n, dtype=np.float32)
    return np.stack([np.tile(line, 2), np.repeat([0, spacing], n)], axis=1).astype(np.float32)


def test_fit_warns_about_a_disconnected_graph_and_names_a_connecting_nn():
    X = two_lines(spacing=3.5)
    model = FVHD(nn=3, epochs=1, verbose=False)

    with pytest.warns(UserWarning, match=r"holds only 50.0%.*nn=4 connects"):
        model.fit_transform(X)


def test_warning_suggests_a_larger_nn_when_the_helper_graph_is_also_disconnected():
    with pytest.warns(UserWarning, match="a larger nn may connect"):
        FVHD(nn=3, epochs=1, verbose=False).fit_transform(two_lines(spacing=1000))


@pytest.mark.filterwarnings("error")
def test_fit_is_silent_on_a_connected_graph():
    X = np.random.default_rng(0).normal(size=(200, 2)).astype(np.float32)
    FVHD(nn=8, epochs=1, verbose=False).fit_transform(X)
