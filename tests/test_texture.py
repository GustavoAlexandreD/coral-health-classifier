"""Testes de texture.py (RF-09) contra scikit-image."""
import numpy as np
import pytest
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

from src import texture as T


@pytest.mark.parametrize("angle", [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4])
def test_glcm_matches_skimage(rng, angle):
    q = rng.integers(0, 32, (40, 40))
    ours = T.glcm(q, 32, 1, angle)
    ref = graycomatrix(q.astype(np.uint8), [1], [angle], levels=32, symmetric=True, normed=True)
    assert np.abs(ours - ref[:, :, 0, 0]).max() < 1e-10
    props = T.glcm_props(ours)
    for name in ("contrast", "homogeneity", "energy", "correlation"):
        assert abs(props[name] - graycoprops(ref, name)[0, 0]) < 1e-10


def test_glcm_constant_correlation():
    P = T.glcm(np.zeros((10, 10), int), 4, 1, 0.0)
    assert T.glcm_props(P)["correlation"] == 1.0


@pytest.mark.parametrize("P,R", [(8, 1), (16, 2)])
def test_lbp_matches_skimage(rng, P, R):
    img = (rng.random((50, 50)) * 255).astype(np.uint8)
    img[10:20, 10:20] = 100  # regiao plana (empates)
    ours = T.lbp(img.astype(float), P, R)
    ref = local_binary_pattern(img, P, R, method="uniform")
    b = int(np.ceil(R))
    inner_o, inner_r = ours[b:-b, b:-b], ref[b:-b, b:-b]
    mismatch = (inner_o != inner_r).mean()
    assert mismatch <= 0.001  # empates por arredondamento de ponto flutuante tolerados
    ho = T.lbp_histogram(inner_o, P)
    hr = np.bincount(inner_r.astype(int).ravel(), minlength=P + 2) / inner_r.size
    assert np.abs(ho - hr).max() < 1e-3


def test_lbp_histogram_compact(rng):
    img = rng.random((40, 40)) * 255
    for P, R in [(8, 1), (16, 2)]:
        h = T.lbp_histogram(T.lbp(img, P, R), P, compact=True)
        assert h.shape == (10,) and abs(h.sum() - 1) < 1e-12
    full = T.lbp_histogram(T.lbp(img, 16, 2), 16)
    assert full.shape == (18,)
