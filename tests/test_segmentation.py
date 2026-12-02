"""Testes de segmentation.py (RF-18): Otsu contra scikit-image; morfologia contra OpenCV."""
import cv2
import numpy as np
from skimage.filters import threshold_otsu

from src import segmentation as S


def test_otsu_matches_skimage(rng):
    x = np.concatenate([rng.normal(0.3, 0.05, 3000), rng.normal(0.7, 0.08, 2000)])
    x = np.clip(x, 0, 1)
    ours = S.otsu_threshold(x)
    ref = threshold_otsu(x, nbins=256)
    bin_w = (x.max() - x.min()) / 256
    assert abs(ours - ref) <= bin_w + 1e-12
    assert S.otsu_threshold(np.full(10, 0.4)) == 0.4


def test_erode_dilate_match_cv2(rng):
    m = rng.random((40, 40)) > 0.4
    se = S.disk(2)
    k = se.astype(np.uint8)
    assert np.array_equal(S.erode(m, se), cv2.erode(m.astype(np.uint8), k).astype(bool))
    assert np.array_equal(S.dilate(m, se), cv2.dilate(m.astype(np.uint8), k).astype(bool))


def test_open_close_removes_small_noise():
    m = np.zeros((40, 40), bool)
    m[10:30, 10:30] = True
    noisy = m.copy()
    noisy[2, 2] = True  # ruido menor que o elemento estruturante
    noisy[20, 20] = False  # furo pequeno
    out = S.open_close(noisy, S.disk(1))
    assert not out[2, 2] and out[20, 20]


def test_coral_mask_shape_and_fallback(rng):
    hsv = np.zeros((64, 64, 3))
    hsv[..., 2] = 0.2
    hsv[16:48, 16:48, 2] = 0.8  # objeto claro no centro
    m, fb, cover = S.coral_mask(hsv, "V", return_info=True)
    assert m.shape == (64, 64) and m.dtype == bool and not fb
    assert m[32, 32] and not m[2, 2]
    flat = np.zeros((32, 32, 3)) + 0.5
    m2, fb2, _ = S.coral_mask(flat, "V", return_info=True)
    assert fb2 and m2.all()
