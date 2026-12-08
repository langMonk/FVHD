import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.manifold import trustworthiness

from benchmarks.metrics import Evaluator, class_purity, drop_self, embedding_neighbors

N = 400


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 4, N)
    centers = np.array([[0, 0], [20, 0], [0, 20], [20, 20]])
    return centers[labels] + rng.normal(size=(N, 2)), labels


def test_perfect_embedding_scores_one(data):
    X, labels = data
    scores = Evaluator(X, labels, anchors=N)(3.0 * X + 7.0).scores

    for name in ("auc_rnx", "qnx15", "trust15", "cont15", "trust50", "triplet", "spearman"):
        assert scores[name] == pytest.approx(1.0), name
    assert scores["auc_gnn"] == pytest.approx(0.0)
    assert scores["cf10"] == pytest.approx(1.0)


def test_random_embedding_scores_chance_level(data):
    X, labels = data
    random = np.random.default_rng(1).normal(size=(N, 2))
    scores = Evaluator(X, labels, anchors=N)(random).scores

    assert abs(scores["auc_rnx"]) < 0.02
    assert scores["triplet"] == pytest.approx(0.5, abs=0.02)
    assert abs(scores["spearman"]) < 0.05
    assert scores["cf100"] == pytest.approx(0.25, abs=0.03)
    assert scores["trust15"] == pytest.approx(0.5, abs=0.05)
    assert scores["auc_gnn"] < -0.5


def test_collapsed_embedding_does_not_look_good(data):
    X, labels = data
    scores = Evaluator(X, labels, anchors=N)(np.zeros((N, 2))).scores

    assert abs(scores["auc_rnx"]) < 0.05
    assert scores["spearman"] == 0.0


def test_rank_metrics_match_set_based_definitions():
    rng = np.random.default_rng(2)
    X, Y, labels = rng.normal(size=(60, 5)), rng.normal(size=(60, 2)), rng.integers(0, 3, 60)
    result = Evaluator(X, labels, anchors=60)(Y)

    def order(points):
        distances = np.linalg.norm(points[:, None] - points[None], axis=2)
        np.fill_diagonal(distances, np.inf)
        return distances.argsort(axis=1)[:, :-1]

    hd, ld = order(X), order(Y)
    for k in (1, 5, 30, 58):
        overlap = np.mean([len(set(hd[i, :k]) & set(ld[i, :k])) / k for i in range(60)])
        assert result.r_nx[k - 1] == pytest.approx((59 * overlap - k) / (59 - k))
        own = labels[:, None]
        gain = (labels[ld[:, :k]] == own).mean() - (labels[hd[:, :k]] == own).mean()
        assert result.g_nn is not None
        assert result.g_nn[k - 1] == pytest.approx(gain)


def test_trustworthiness_and_continuity_match_sklearn(data):
    X = np.random.default_rng(3).normal(size=(N, 6))
    Y = X[:, :2]
    scores = Evaluator(X, anchors=N)(Y).scores

    for k in (15, 50):
        assert scores[f"trust{k}"] == pytest.approx(trustworthiness(X, Y, n_neighbors=k))
        assert scores[f"cont{k}"] == pytest.approx(trustworthiness(Y, X, n_neighbors=k))


def test_anchor_sample_estimates_full_metric(data):
    X, labels = data
    Y = X + np.random.default_rng(4).normal(scale=1.0, size=X.shape)
    full = Evaluator(X, labels, anchors=N)(Y).scores
    sampled = Evaluator(X, labels, anchors=150)(Y).scores

    assert sampled["auc_rnx"] == pytest.approx(full["auc_rnx"], abs=0.03)
    assert sampled["trust15"] == pytest.approx(full["trust15"], abs=0.02)


def test_cached_ranks_give_identical_scores(data):
    X, labels = data
    Y = np.random.default_rng(5).normal(size=(N, 2))
    evaluator = Evaluator(X, labels)

    assert evaluator(Y).scores == evaluator(Y).scores


def test_unlabelled_data_skips_class_metrics(data):
    scores = Evaluator(data[0])(data[0]).scores

    assert not any(name.startswith("cf") or name == "auc_gnn" for name in scores)


def test_invalid_embeddings_are_rejected(data):
    evaluator = Evaluator(data[0])
    with pytest.raises(ValueError, match="NaN"):
        evaluator(np.full((N, 2), np.nan))
    with pytest.raises(ValueError, match="points"):
        evaluator(np.zeros((N - 1, 2)))


def test_drop_self_handles_duplicates():
    self_first = [0, 1, 2]
    self_second = [0, 1, 2]
    self_missing = [0, 1, 3]
    indices = np.array([self_first, self_second, self_missing])

    np.testing.assert_array_equal(drop_self(indices, 2), [[1, 2], [0, 2], [0, 1]])


def test_class_purity_by_hand():
    neighbors = np.array([[1, 2], [0, 2], [1, 0]])
    labels = np.array([0, 0, 1])

    np.testing.assert_allclose(class_purity(neighbors, labels), [2 / 3, 1 / 3])


def test_embedding_neighbors_excludes_self_with_duplicate_points():
    neighbors = embedding_neighbors(np.zeros((30, 2)), 5)

    assert neighbors.shape == (30, 5)
    assert not (neighbors == np.arange(30)[:, None]).any()


def test_sparse_data_score_like_the_same_data_dense(data):
    X, labels = data
    embedding = np.random.default_rng(1).normal(size=(N, 2))

    dense = Evaluator(X, labels, anchors=100)(embedding).scores
    sparse = Evaluator(csr_matrix(X), labels, anchors=100)(embedding).scores

    assert sparse == dense
