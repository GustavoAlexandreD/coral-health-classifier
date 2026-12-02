"""Testes de preprocessing.py (RF-05): equivalencia com OpenCV e propriedades."""
import cv2
import numpy as np
import pytest

from src import preprocessing as P


def test_center_crop_square(rgb):
    out = P.center_crop_square(rgb)
    assert out.shape[:2] == (40, 40)
    sq = rgb[:40, :40]
    np.testing.assert_array_equal(P.center_crop_square(sq), sq)


@pytest.mark.parametrize("n_in,n_out", [(227, 64), (128, 64), (100, 37), (227, 128)])
def test_resize_area_matches_cv2(rng, n_in, n_out):
    img = rng.random((n_in, n_in, 3))
    ours = P.resize_area(img, (n_out, n_out))
    ref = cv2.resize(img.astype(np.float32), (n_out, n_out), interpolation=cv2.INTER_AREA)
    assert np.abs(ours - ref).mean() * 255 < 1.0


def test_resize_area_weights_and_constant():
    for n_in, n_out in [(227, 64), (10, 3), (64, 64)]:
        w = P.area_weights(n_in, n_out)
        np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1e-12)
    const = np.full((50, 30, 3), 0.37)
    np.testing.assert_allclose(P.resize_area(const, (20, 11)), 0.37, atol=1e-12)


@pytest.mark.parametrize("n_in,n_out", [(32, 64), (17, 50), (64, 128)])
def test_resize_bilinear_matches_cv2(rng, n_in, n_out):
    img = rng.random((n_in, n_in, 3))
    ours = P.resize_bilinear(img, (n_out, n_out))
    ref = cv2.resize(img.astype(np.float32), (n_out, n_out), interpolation=cv2.INTER_LINEAR)
    assert np.abs(ours - ref).mean() * 255 < 1.0


def test_resize_image_shape_and_range(rgb):
    for size in [(20, 20), (64, 64), (48, 40)]:
        out = P.resize_image(rgb, size)
        assert out.shape == (*size, 3)
        assert out.min() >= 0 and out.max() <= 1


def test_gray_world_equalizes_means(rng):
    img = np.clip(rng.random((32, 32, 3)) * np.array([0.3, 0.6, 0.5]), 0, 1)
    out = P.gray_world(img)
    if not np.any(out >= 1.0):
        m = out.reshape(-1, 3).mean(axis=0)
        assert m.max() - m.min() < 1e-3


def test_red_compensation(rgb):
    img = rgb.copy()
    img[..., 0] *= 0.4  # agua absorve o vermelho
    out = P.red_compensation(img)
    assert out.min() >= 0 and out.max() <= 1
    assert out[..., 0].mean() > img[..., 0].mean()
    np.testing.assert_array_equal(out[..., 1:], img[..., 1:])


def test_rgb_to_hsv_matches_cv2(rng):
    img = rng.random((40, 40, 3))
    img[0, 0] = [0.5, 0.5, 0.5]  # cinza: S = 0
    img[0, 1] = [0, 0, 0]
    ours = P.rgb_to_hsv(img)
    ref = cv2.cvtColor(img.astype(np.float32)[..., ::-1].copy(), cv2.COLOR_BGR2HSV).astype(np.float64)
    dh = np.abs(ours[..., 0] - ref[..., 0])
    dh = np.minimum(dh, 360 - dh)
    assert dh.max() <= 1.0
    assert np.abs(ours[..., 1:] - ref[..., 1:]).max() <= 1e-3


def test_hsv_roundtrip(rng):
    img = rng.random((30, 30, 3))
    np.testing.assert_allclose(P.hsv_to_rgb(P.rgb_to_hsv(img)), img, atol=1e-6)


def test_rgb_to_gray_quantized(rgb):
    g = P.rgb_to_gray(rgb)
    np.testing.assert_allclose(g * 255, np.round(g * 255), atol=1e-9)
    ref = cv2.cvtColor(P.to_uint8(rgb)[..., ::-1].copy(), cv2.COLOR_BGR2GRAY)
    assert np.abs(P.to_uint8(g).astype(int) - ref.astype(int)).max() <= 1


def test_normalize01():
    x = np.array([2.0, 4.0, 6.0])
    np.testing.assert_allclose(P.normalize01(x), [0, 0.5, 1])
    np.testing.assert_array_equal(P.normalize01(np.ones(4)), np.zeros(4))


# ------------------------------------------------------------------ D-018: desrotacao

def _scene(s=227):
    """Cena sintetica suave e sem pixels pretos (para nao confundir com os cantos)."""
    yy, xx = np.mgrid[0:s, 0:s] / s
    r = 0.55 + 0.3 * np.sin(7 * xx + 2 * yy)
    g = 0.5 + 0.3 * np.cos(5 * yy - 3 * xx)
    b = 0.6 + 0.25 * np.sin(4 * xx * yy * 6)
    return np.clip(np.stack([r, g, b], axis=-1), 0.1, 1.0)


def _corr(a, b):
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


@pytest.mark.parametrize("angle", [10.0, 27.0, 45.0, -18.0])
def test_derotate_recovers_rotated_square(angle):
    s = 227
    img = _scene(s)
    t = np.radians(abs(angle))
    m = cv2.getRotationMatrix2D(((s - 1) / 2, (s - 1) / 2), angle, 1.0 / (np.cos(t) + np.sin(t)))
    rot = cv2.warpAffine(img.astype(np.float32), m, (s, s), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(np.float64)
    est, scale, _ = P.estimate_rotation(rot)
    assert abs(abs(est) - abs(angle)) < 1.5 or abs(abs(est) - 45.0) < 1.5 and abs(abs(angle) - 45.0) < 1.5
    assert abs(scale - 1.0 / (np.cos(t) + np.sin(t))) < 0.03
    out, ang = P.derotate(rot)
    assert (out.max(axis=-1) <= 0.02).mean() < 0.005  # sem cantos pretos
    ref = P.resize_area(img[7:-7, 7:-7], out.shape[:2])  # margem de 3%
    best = max(_corr(np.rot90(out, k), ref) for k in range(4))  # 45 graus: orientacao ambigua (D-018)
    assert best > 0.9


def test_derotate_shear():
    s = 227
    img = _scene(s)
    p = s / 3
    m = np.array([[(s - p) / s, -p / s, p], [0.0, 1.0, 0.0]])
    sh = cv2.warpAffine(img.astype(np.float32), m, (s, s), flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(np.float64)
    out, ang = P.derotate(sh)
    assert np.isnan(ang)
    assert out.shape == sh.shape
    assert (out.max(axis=-1) <= 0.02).mean() < 0.005
    assert _corr(out[:, 10:-10], img[:, 10:-10]) > 0.9


def test_derotate_identity_without_black_corners(rgb):
    sq = P.center_crop_square(rgb)
    out, ang = P.derotate(sq)
    assert ang == 0.0
    np.testing.assert_array_equal(out, sq)
    assert P.estimate_rotation(sq)[:2] == (0.0, 1.0)


def test_rotate_crop_identity():
    img = _scene(32)
    np.testing.assert_allclose(P.rotate_crop(img, 0.0, 1.0), img, atol=1e-12)
