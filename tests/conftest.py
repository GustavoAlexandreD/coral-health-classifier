"""Fixtures comuns: imagens sinteticas pequenas (ruido, gradientes, padroes), sem depender do dataset."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def rgb(rng):
    """Imagem RGB 'subaquatica' sintetica 48x40 em [0, 1]."""
    h, w = 48, 40
    yy, xx = np.mgrid[0:h, 0:w] / max(h, w)
    base = np.stack([0.2 + 0.3 * xx, 0.5 + 0.3 * yy, 0.6 + 0.2 * xx * yy], axis=-1)
    return np.clip(base + 0.08 * rng.standard_normal((h, w, 3)), 0, 1)


@pytest.fixture
def gray(rng):
    """Cinza 64x64 em [0, 1] com gradiente, textura e ruido."""
    yy, xx = np.mgrid[0:64, 0:64]
    g = 0.5 + 0.3 * np.sin(xx / 5.0) * np.cos(yy / 7.0) + 0.1 * rng.standard_normal((64, 64))
    return np.clip(g, 0, 1)


@pytest.fixture
def cfg():
    from src.io_utils import load_config
    return load_config()


@pytest.fixture
def synthetic_manifest(tmp_path, rng):
    """30 imagens sinteticas (3 classes) gravadas em disco e seu manifest."""
    from src.io_utils import write_image
    rows = []
    for i in range(30):
        cls = i % 3
        h, w = (60, 80) if i % 2 else (64, 64)
        base = {0: [0.1, 0.5, 0.4], 1: [0.85, 0.85, 0.8], 2: [0.4, 0.35, 0.3]}[cls]
        yy, xx = np.mgrid[0:h, 0:w]
        tex = (0.15 if cls == 0 else 0.03) * np.sin(xx / (2 + cls)) * np.cos(yy / 3)
        img = np.clip(np.array(base) + tex[..., None] + 0.03 * rng.standard_normal((h, w, 3)), 0, 1)
        p = tmp_path / f"img_{i}.png"
        write_image(p, img)
        rows.append({"image_id": f"img_{i}", "path": str(p), "label": ["healthy", "bleached", "dead"][cls],
                     "source_dataset": "BHD", "width": w, "height": h, "mean_brightness": float(img.mean()),
                     "source_group": i})
    return pd.DataFrame(rows)
