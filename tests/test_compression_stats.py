"""Indicadores de compressao em lote (RF-07): cobrem todas as imagens, sem NaN."""
import numpy as np
import pandas as pd
import pytest

from src import evaluation as EV
from src import features as FT
from src import models as MD
from src.io_utils import read_image, resolve_path


def test_compression_stats_batch(synthetic_manifest, cfg):
    import sys
    sys.path.insert(0, str(resolve_path("scripts")))
    from compute_compression_stats import compute
    m = synthetic_manifest.assign(split="train")
    df = compute(m, cfg)
    assert len(df) == len(m) and not df.isna().any().any()


def test_compression_stats_csv_covers_manifest():
    p, mp = resolve_path("experiments/compression_stats.csv"), resolve_path("data/manifest.csv")
    if not p.exists() or not mp.exists():
        pytest.skip("compression_stats.csv ainda nao gerado")
    df, m = pd.read_csv(p), pd.read_csv(mp)
    assert set(df["image_id"]) == set(m["image_id"])
    assert not df.isna().any().any()
