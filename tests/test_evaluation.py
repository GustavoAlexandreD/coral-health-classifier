"""Testes de evaluation.py (RF-15): bootstrap por grupo, metricas e desfecho de H3."""
import numpy as np

from src import evaluation as EV


def test_bootstrap_keeps_whole_groups(rng):
    groups = np.repeat(np.arange(20), 3)
    for idx in EV.group_bootstrap_indices(groups, 50, seed=1):
        counts = np.bincount(groups[idx], minlength=20)
        assert set(np.unique(counts)) <= {0, 3, 6, 9, 12, 15, 18, 21}
        assert len(idx) == 60


def test_bootstrap_deterministic():
    groups = np.arange(30) // 2
    a = EV.group_bootstrap_indices(groups, 10, seed=7)
    b = EV.group_bootstrap_indices(groups, 10, seed=7)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_unitary_groups_equal_image_bootstrap():
    n = 40
    idx = EV.group_bootstrap_indices(np.arange(n), 5, seed=3)
    rng = np.random.default_rng(3)
    for got in idx:
        np.testing.assert_array_equal(got, rng.integers(0, n, n))


def test_ci_and_paired_diff(rng):
    y = rng.integers(0, 3, 200)
    good = np.where(rng.random(200) < 0.9, y, (y + 1) % 3)
    bad = np.where(rng.random(200) < 0.5, y, (y + 1) % 3)
    groups = np.arange(200) // 2
    f1, lo, hi = EV.bootstrap_ci(y, good, groups, [0, 1, 2], 200)
    assert lo <= f1 <= hi
    d, dlo, dhi = EV.paired_bootstrap_diff(y, good, bad, groups, [0, 1, 2], 200)
    assert d > 0 and dlo > 0
    _, zlo, zhi = EV.paired_bootstrap_diff(y, good, good, groups, [0, 1, 2], 50)
    assert zlo == zhi == 0


def test_metrics_and_confusion():
    y = np.array([0, 0, 1, 1, 2, 2])
    p = np.array([0, 1, 1, 1, 2, 0])
    m = EV.compute_metrics(y, p, [0, 1, 2], ["healthy", "bleached", "dead"])
    assert abs(m["accuracy"] - 4 / 6) < 1e-12 and m["recall_bleached"] == 1.0
    cm, cmn = EV.confusion(y, p, [0, 1, 2])
    assert cm.sum() == 6 and np.allclose(cmn.sum(axis=1), 1)


def test_h3_outcome():
    assert EV.h3_outcome(-0.02, 0.04) == "basta"
    assert EV.h3_outcome(0.01, 0.2) == "nao basta"
    assert EV.h3_outcome(-0.05, 0.2) == "inconclusivo"
