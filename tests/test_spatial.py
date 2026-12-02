"""Testes de spatial.py (RF-06) contra SciPy e OpenCV."""
import cv2
import numpy as np
import pytest
from scipy import ndimage

from src import spatial as SP

MODES = {"reflect": "mirror", "zero": "constant", "edge": "nearest"}


@pytest.mark.parametrize("padding", list(MODES))
def test_convolve2d_matches_scipy(gray, rng, padding):
    k = rng.standard_normal((5, 3))
    ours = SP.convolve2d(gray, k, padding=padding)
    ref = ndimage.convolve(gray, k, mode=MODES[padding], cval=0.0)
    assert np.abs(ours - ref).max() < 1e-8


def test_convolve2d_3d(rgb, rng):
    k = rng.standard_normal((3, 3))
    out = SP.convolve2d(rgb, k)
    for c in range(3):
        ref = ndimage.convolve(rgb[..., c], k, mode="mirror")
        assert np.abs(out[..., c] - ref).max() < 1e-8


def test_gaussian_matches_cv2(gray):
    ours = SP.gaussian_filter(gray, 5, 1.0)
    ref = cv2.GaussianBlur(gray, (5, 5), 1.0, borderType=cv2.BORDER_REFLECT_101)
    assert np.abs(ours - ref).mean() < 1e-3
    np.testing.assert_allclose(SP.gaussian_kernel(5, 1.0).sum(), 1.0)


def test_sobel_magnitude_matches_cv2(gray):
    mag, _ = SP.sobel(gray)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    assert np.abs(mag - np.hypot(gx, gy)).mean() < 1e-3


def test_sobel_gradient_sign():
    ramp_x = np.tile(np.arange(10, dtype=float), (10, 1))
    gx, gy = SP.sobel_gradients(ramp_x)
    assert (gx[2:-2, 2:-2] > 0).all() and np.allclose(gy[2:-2, 2:-2], 0)
    _, direction = SP.sobel(ramp_x.T)  # cresce para baixo
    np.testing.assert_allclose(direction[2:-2, 2:-2], np.pi / 2)


def test_median_matches_cv2(rng):
    img = (rng.random((40, 40)) * 255).astype(np.uint8)
    ours = SP.median_filter(img, 3)
    ref = cv2.medianBlur(img, 3)
    assert np.array_equal(ours[1:-1, 1:-1], ref[1:-1, 1:-1])


def test_equalize_matches_cv2(gray):
    v8 = np.round(gray * 255).astype(np.uint8)
    ours = SP.equalize_hist(v8)
    ref = cv2.equalizeHist(v8)
    assert np.abs(ours.astype(int) - ref.astype(int)).max() <= 1
    # Canal float em [0, 1] (como o V do pipeline) devolve float no mesmo intervalo.
    outf = SP.equalize_hist(v8 / 255.0)
    assert np.abs(np.round(outf * 255).astype(int) - ref.astype(int)).max() <= 1
