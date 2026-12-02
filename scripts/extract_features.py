"""Extracao em lote de todas as configuracoes usadas nos experimentos (RF-11, T-15).

Uso:  python scripts/extract_features.py [--n-jobs N]

Configuracoes: pixels crus 32x32 (E0); vetor completo com Gray World (E1-E5a, E5c, E7);
com mascara (E5b); sem Gray World com e sem mascara (E6, H2); pre-filtros (E8).
Cada configuracao vira um .npy em experiments/cache, nomeado pelo hash da configuracao.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features import extract_dataset  # noqa: E402
from src.io_utils import load_config  # noqa: E402

FEATURE_CONFIGS = {
    "base": {},
    "mask": {"use_mask": True},
    "nowb": {"use_wb": False},
    "nowb_mask": {"use_wb": False, "use_mask": True},
    "gaussian": {"denoise": "gaussian"},
    "median": {"denoise": "median"},
    "equalize": {"equalize": True},
    "norot": {"derotate": False},  # E10: sem desfazer a rotacao (D-018)
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=1)
    args = ap.parse_args()
    cfg = load_config()
    m = pd.read_csv(ROOT / cfg["dataset"]["manifest"])
    cache = cfg["paths"]["cache"]
    t0 = time.time()
    X = extract_dataset(m, cfg, cache, kind="raw", n_jobs=args.n_jobs, size=cfg["baseline_size"])
    print(f"  raw: {X.shape}")
    for name, flags in FEATURE_CONFIGS.items():
        X = extract_dataset(m, cfg, cache, n_jobs=args.n_jobs, **flags)
        print(f"  {name}: {X.shape}")
    print(f"tempo total: {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
