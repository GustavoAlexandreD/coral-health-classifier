"""Testes de features.py (RF-10): dimensao, nomes, ordem dos grupos, flags e ausencia de NaN."""
import numpy as np
import pytest

from src import features as FT


def test_feature_spec_dimensions(cfg):
    assert FT.FEATURE_SPEC["total"] == 115
    assert FT.FEATURE_SPEC["dims"] == {"color": 55, "stats": 6, "entropy": 6, "texture": 36,
                                       "frequency": 9, "edges": 3}
    names = FT.feature_names(cfg)
    assert len(names) == len(set(names)) == 115
    sizes = {e: len(FT.columns_for(g, cfg)) for e, g in FT.EXPERIMENT_GROUPS.items()}
    assert sizes == {"E1": 55, "E2": 67, "E3": 103, "E4": 112, "E5a": 115}


@pytest.mark.parametrize("flags", [{}, {"use_mask": True}, {"use_wb": False},
                                   {"denoise": "gaussian"}, {"denoise": "median"}, {"equalize": True}])
def test_extract_features_finite(rgb, cfg, flags):
    v = FT.extract_features(rgb, cfg, **flags)
    assert v.shape == (115,) and np.isfinite(v).all()


def test_flags_change_features(rgb, cfg):
    base = FT.extract_features(rgb, cfg)
    for flags in ({"use_wb": False}, {"denoise": "median"}, {"equalize": True}):
        assert not np.allclose(base, FT.extract_features(rgb, cfg, **flags))


def test_constant_image_no_nan(cfg):
    v = FT.extract_features(np.full((70, 90, 3), 0.5), cfg, use_mask=True)
    assert np.isfinite(v).all()


def test_histograms_sum_to_one(rgb, cfg):
    v = FT.extract_features(rgb, cfg)
    names = FT.feature_names(cfg)
    for prefix in ("h_hist", "s_hist", "v_hist", "lbp8r1", "lbp16r2"):
        idx = [i for i, n in enumerate(names) if n.startswith(prefix)]
        assert abs(v[idx].sum() - 1) < 1e-9
    bands = [names.index(n) for n in ("dct_low", "dct_mid", "dct_high")]
    assert abs(v[bands].sum() - 1) < 1e-9


def test_raw_pixels(rgb):
    v = FT.extract_raw_pixels(rgb, 32)
    assert v.shape == (3072,) and v.min() >= 0 and v.max() <= 1


def test_preprocess_stages(rgb, cfg):
    st = FT.preprocess(rgb, cfg, use_mask=True, denoise="gaussian", equalize=True)
    size = cfg["image_size"]
    assert st["rgb"].shape == (size, size, 3) and st["mask"].shape == (size, size)
    assert st["cropped"].shape[0] == st["cropped"].shape[1] == 40
