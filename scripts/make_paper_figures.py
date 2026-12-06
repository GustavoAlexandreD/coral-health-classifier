"""Gera a grade de tecnicas e copia as figuras usadas no artigo e nos slides para paper/figures.

Uso:  python scripts/make_paper_figures.py
Pre-requisito: run_eda.py, run_experiments.py e oof_by_source.py ja executados.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import visualize as V  # noqa: E402
from src.io_utils import load_config, load_json, read_image  # noqa: E402

TECHNIQUES = ["original (corte central)", "desrotacao (D-018)", "media por area (D-015)", "Gray World",
              "saturacao S", "Sobel |grad|", "mascara do coral", "LBP P=8 R=1", "log |DCT| 8x8", "JPEG q=10"]


def main() -> None:
    cfg = load_config()
    out = ROOT / "paper" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(ROOT / cfg["dataset"]["manifest"])
    # uma imagem por classe da BHD com aumento (para mostrar a desrotacao) e um morto do EILAT
    pick = pd.concat([m[(m.label == "healthy") & (m.augmentation == "rotation")].sample(1, random_state=3),
                      m[(m.label == "bleached") & (m.augmentation == "shear")].sample(1, random_state=3),
                      m[(m.label == "dead") & (m.source_dataset == "BHD")].sample(1, random_state=3),
                      m[(m.label == "dead") & (m.source_dataset == "EILAT")].sample(1, random_state=3)])
    V.plot_technique_grid([read_image(p) for p in pick.path], pick.label.tolist(), TECHNIQUES,
                          size=cfg["image_size"], path=out / "technique_grid.png")
    best = load_json(ROOT / cfg["paths"]["results"] / "summary.json")["best_input"]
    eda, fig = ROOT / cfg["paths"]["eda"], ROOT / cfg["paths"]["figures"]
    files = [eda / "derotation_examples.png", eda / "pair_distance_hist.png", eda / "residual_leak_pairs.png",
             eda / "resolution_by_source.png", eda / "examples_by_class.png",
             fig / "experiments_f1.png", fig / "e9iv_recall_by_source.png", fig / "ablation_e5c.png",
             fig / "e7_models.png", fig / f"sensitivity_rf_trees_{best}.png", fig / f"sensitivity_rf_depth_{best}.png",
             fig / f"confusion_by_source_{best}.png", fig / f"confusion_by_source_E0.png",
             fig / f"error_gallery_{best}.png", fig / "h1_band_energy.png", fig / "mask_gallery.png"]
    for f in files:
        name = f.name.replace(f"_{best}.", "_best.")
        shutil.copy2(f, out / name)
        print("copiado", name)


if __name__ == "__main__":
    main()
