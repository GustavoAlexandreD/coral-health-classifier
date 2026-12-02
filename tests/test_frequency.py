"""Testes de frequency.py (RF-07): DCT contra SciPy; Huffman, quantizacao e bandas por propriedade."""
import numpy as np
from scipy.fft import dctn
from scipy.stats import entropy as sp_entropy

from src import frequency as F


def test_dct_matrix_orthonormal():
    c = F.dct_matrix(8)
    np.testing.assert_allclose(c @ c.T, np.eye(8), atol=1e-12)


def test_dct2_full_matches_scipy(rng):
    x = rng.random((32, 32))
    assert np.abs(F.dct2_full(x) - dctn(x, norm="ortho")).max() < 1e-8


def test_dct2_blocks_matches_scipy_and_roundtrip(gray):
    x = gray * 255 - 128
    coefs = F.dct2_blocks(x)
    assert coefs.shape == (8, 8, 8, 8)
    ref = dctn(x[8:16, 16:24], norm="ortho")
    assert np.abs(coefs[1, 2] - ref).max() < 1e-8
    assert np.abs(F.idct2_blocks(coefs) - x).max() < 1e-6


def test_zigzag():
    zz = F.zigzag_indices(8)
    assert [tuple(p) for p in zz[:6]] == [(0, 0), (0, 1), (1, 0), (2, 0), (1, 1), (0, 2)]
    assert len({tuple(p) for p in zz}) == 64 and tuple(zz[-1]) == (7, 7)


def test_quantize_dequantize(rng):
    coefs = rng.standard_normal((4, 4, 8, 8)) * 100
    for q in (10, 50, 90):
        step = F.scaled_table(F.JPEG_LUMA_TABLE, q)
        err = np.abs(F.dequantize(F.quantize(coefs, quality=q), quality=q) - coefs)
        assert (err <= step / 2 + 1e-9).all()
    err100 = np.abs(F.dequantize(F.quantize(coefs, quality=100), quality=100) - coefs)
    assert err100.max() <= 0.5 + 1e-9


def test_psnr():
    a = np.zeros((8, 8))
    assert F.psnr(a, a) == float("inf")
    assert abs(F.psnr(a, a + 1) - 10 * np.log10(255 ** 2)) < 1e-9


def test_compression_ratio_constant_and_noise(rng):
    const = np.full((64, 64), 128.0) - 128
    q = F.quantize(F.dct2_blocks(const))
    assert F.compression_ratio(q) == q.size
    noise = rng.uniform(-128, 127, (64, 64))
    qn = F.quantize(F.dct2_blocks(noise), quality=100)
    assert F.compression_ratio(qn) < 1.2


def test_huffman_known_distribution():
    q = np.array([0, 0, 0, 0, 1, 1, 2, 3])  # p = 1/2, 1/4, 1/8, 1/8
    assert F.huffman_bits(q) == 14  # 1,75 bit por simbolo = entropia
    lengths = F.huffman_code_lengths({0: 4, 1: 2, 2: 1, 3: 1})
    assert sorted(lengths.values()) == [1, 2, 3, 3]
    assert F.huffman_bits(np.zeros(10, int)) == 10  # um simbolo: 1 bit por simbolo


def test_huffman_bounds(rng):
    q = rng.geometric(0.3, size=2000)
    _, counts = np.unique(q, return_counts=True)
    h = sp_entropy(counts, base=2)
    avg = F.huffman_bits(q) / q.size
    assert h <= avg < h + 1


def test_huffman_bpp_ordering(rng):
    const = F.quantize(F.dct2_blocks(np.zeros((64, 64))))
    yy, xx = np.mgrid[0:64, 0:64]
    smooth = F.quantize(F.dct2_blocks(100 * np.sin(xx / 20.0)))
    noise = F.quantize(F.dct2_blocks(rng.uniform(-128, 127, (64, 64))))
    b_const, b_smooth, b_noise = (F.huffman_bpp(q, 4096) for q in (const, smooth, noise))
    assert b_const <= b_smooth < b_noise


def test_band_energy(gray):
    coefs = F.dct2_blocks(gray * 255 - 128)
    e = F.band_energy(coefs)
    assert abs(e.sum() - 1) < 1e-12
    e2 = F.band_energy(F.dct2_blocks((gray * 255 - 128) * 3.0))  # ganho global
    np.testing.assert_allclose(e, e2, atol=1e-12)
    np.testing.assert_allclose(F.band_energy(np.zeros((2, 2, 8, 8))).sum(), 1.0)


def test_compression_stats_keys(gray):
    st = F.compression_stats(gray)
    assert set(st) == {f"{k}_q{q}" for k in ("psnr", "cr", "crh") for q in (10, 50, 90)}
    assert st["psnr_q90"] > st["psnr_q10"]
    assert all(np.isfinite(v) for v in st.values())


def test_phash_stable_across_sizes(rng):
    from src.preprocessing import resize_area
    yy, xx = np.mgrid[0:227, 0:227] / 227
    img = 0.5 + 0.25 * np.sin(6 * xx) * np.cos(4 * yy) + 0.2 * xx
    h1 = F.phash_bits(img)
    h2 = F.phash_bits(resize_area(img, (200, 200)))
    assert (h1 != h2).sum() <= 4
    assert len(F.phash_hex(img)) == 16
    np.testing.assert_array_equal(F.hex_to_bits(F.phash_hex(img)), h1)
