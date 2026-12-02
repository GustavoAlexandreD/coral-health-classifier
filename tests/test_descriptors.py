"""Testes de descriptors.py (RF-08) contra SciPy e por propriedade."""
import numpy as np
from scipy import stats

from src import descriptors as D


def test_histogram_matches_numpy(rng):
    x = rng.random(5000)
    ours = D.histogram(x, 16, (0, 1))
    ref, _ = np.histogram(x, bins=16, range=(0, 1))
    np.testing.assert_allclose(ours, ref / ref.sum())
    assert abs(ours.sum() - 1) < 1e-12
    w = rng.random(5000)
    refw, _ = np.histogram(x, bins=16, range=(0, 1), weights=w)
    np.testing.assert_allclose(D.histogram(x, 16, (0, 1), weights=w), refw / refw.sum())
    assert D.histogram(x, 4, (0, 1), weights=np.zeros(5000)).sum() == 0


def test_shannon_entropy_matches_scipy(gray):
    hist = D.histogram(gray, 256, (0, 1))
    assert abs(D.shannon_entropy(gray) - stats.entropy(hist, base=2)) < 1e-10


def test_local_entropy(rng):
    np.testing.assert_allclose(D.local_entropy(np.full((64, 64), 0.4), 16), 0.0)
    noise = rng.integers(0, 256, (64, 64)) / 255.0
    le = D.local_entropy(noise, 16)
    assert le.shape == (4, 4)
    assert le.mean() > 0.85 * 8  # perto do maximo log2(256) = 8 bits


def test_moments_match_scipy(gray):
    mean, std, sk, ku = D.moments(gray)
    assert abs(mean - gray.mean()) < 1e-12 and abs(std - gray.std()) < 1e-12
    assert abs(sk - stats.skew(gray.ravel())) < 1e-8
    assert abs(ku - stats.kurtosis(gray.ravel())) < 1e-8
    assert D.moments(np.ones(10))[2:] == (0.0, 0.0)


def test_circular_moments(rng):
    h = rng.uniform(0, 360, 1000)
    c, s, sd = D.circular_moments(h)
    rad = np.deg2rad(h)
    mean = np.arctan2(s, c) % (2 * np.pi)
    ref = stats.circmean(rad)
    assert min(abs(mean - ref), 2 * np.pi - abs(mean - ref)) < 1e-6
    assert abs(sd - stats.circstd(rad)) < 1e-6
    c2, s2, _ = D.circular_moments(np.array([350.0, 10.0]))
    assert abs(np.degrees(np.arctan2(s2, c2))) < 1e-9
    w = rng.random(1000)
    cw, sw, _ = D.circular_moments(h, w)
    assert abs(cw - (w * np.cos(rad)).sum() / w.sum()) < 1e-12
    assert D.circular_moments(h, np.zeros(1000)) == (0.0, 0.0, 0.0)
