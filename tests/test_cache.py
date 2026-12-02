"""Teste do cache de caracteristicas (RF-11): reutiliza e invalida por configuracao."""
import numpy as np
import pandas as pd
import pytest

from src import evaluation as EV
from src import features as FT
from src import models as MD
from src.io_utils import read_image, resolve_path


def test_cache_reuse_and_invalidation(synthetic_manifest, cfg, tmp_path):
    m = synthetic_manifest.head(6)
    cache = tmp_path / "cache"
    X1 = FT.extract_dataset(m, cfg, cache, verbose=False)
    files = sorted(cache.glob("*.npy"))
    mtime = files[0].stat().st_mtime_ns
    X2 = FT.extract_dataset(m, cfg, cache, verbose=False)
    assert np.array_equal(X1, X2) and files[0].stat().st_mtime_ns == mtime
    assert len(list(cache.glob("*.npy"))) == 1
    FT.extract_dataset(m, cfg, cache, verbose=False, use_wb=False)
    FT.extract_dataset(m, dict(cfg, image_size=32), cache, verbose=False)
    assert len(list(cache.glob("*.npy"))) == 3
