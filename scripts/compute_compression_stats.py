"""Indicadores de compressao de todas as imagens (RF-07, T-15).

Uso:  python scripts/compute_compression_stats.py

Para cada imagem do manifest: corte central + resize_image (D-015) -> cinza -> DCT 8x8,
quantizacao JPEG em q = 10, 50, 90 -> PSNR, razao de compressao e razao por Huffman.
Grava experiments/compression_stats.csv e a tabela por classe (media e desvio).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.frequency import compression_stats  # noqa: E402
from src.io_utils import load_config, read_image  # noqa: E402
from src.preprocessing import center_crop_square, derotate, resize_image, rgb_to_gray  # noqa: E402


def compute(manifest: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Uma linha por imagem com os indicadores de compressao."""
    size = int(cfg["image_size"])
    quals = tuple(cfg["dct"]["stats_qualities"])
    rows = []
    for r in manifest.itertuples():
        img = resize_image(derotate(center_crop_square(read_image(r.path)))[0], (size, size))  # D-018
        rows.append({"image_id": r.image_id, "label": r.label, "source_dataset": r.source_dataset,
                     "split": r.split, **compression_stats(rgb_to_gray(img), quals)})
    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_config()
    m = pd.read_csv(ROOT / cfg["dataset"]["manifest"])
    df = compute(m, cfg)
    df.to_csv(ROOT / "experiments/compression_stats.csv", index=False)
    num = [c for c in df.columns if c.startswith(("psnr", "cr"))]
    by_class = df.groupby("label")[num].agg(["mean", "std"])
    by_class.to_csv(ROOT / "experiments/compression_stats_by_class.csv")
    df.groupby(["label", "source_dataset"])[num].mean().to_csv(ROOT / "experiments/compression_stats_by_class_source.csv")
    print(f"{len(df)} imagens; NaN = {int(df[num].isna().sum().sum())}")
    print(by_class.round(2).T)


if __name__ == "__main__":
    main()
