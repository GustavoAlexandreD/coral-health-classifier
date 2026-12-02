"""EDA (RF-03, T-04): tabelas e figuras em experiments/eda e decisao do D-001.

Uso:  python scripts/run_eda.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import eda  # noqa: E402
from src.io_utils import load_config, load_json, read_image, save_json  # noqa: E402
from src.preprocessing import center_crop_square, derotate, resize_image, rgb_to_gray  # noqa: E402


def main() -> None:
    cfg = load_config()
    out = ROOT / cfg["paths"]["eda"]
    out.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(ROOT / cfg["dataset"]["manifest"])
    full = pd.read_csv(ROOT / cfg["dataset"]["manifest_all"])

    counts = eda.crosstab_class_source(m)
    counts.to_csv(out / "counts_class_source.csv")
    print("classes encontradas:", sorted(full["label"].unique()), "| fontes:", sorted(full["source_dataset"].unique()))
    print(counts)

    res = eda.resolution_table(m)
    res.to_csv(out / "resolution_by_class_source.csv", index=False)
    eda.crosstab_resolution(m).to_csv(out / "crosstab_class_source_resolution.csv")
    fmt = pd.crosstab(m["source_dataset"], m["format"])
    fmt.to_csv(out / "formats_by_source.csv")
    print(res[["label", "source_dataset", "n", "side_min", "side_median", "side_max", "non_square"]])

    decision = eda.decide_image_size(m, default=128, fallback=64)
    save_json(out / "d001_decision.json", decision)
    eda.resize_direction_table(m, decision["chosen_size"]).to_csv(out / "resize_direction.csv", index=False)
    print(f"D-001: tamanho escolhido = {decision['chosen_size']} (pior grupo {decision['worst_group']}: "
          f"{decision['worst_frac_upscaled']:.1%} seriam ampliadas em 128)")

    print("calculando blocagem 8x8 nas imagens nativas...")
    m["blockiness"] = [eda.blockiness(rgb_to_gray(read_image(p)) * 255.0) for p in m["path"]]
    block = m.groupby("source_dataset")["blockiness"].describe()
    block.to_csv(out / "blockiness_by_source.csv")
    eda.plot_blockiness(m, out / "blockiness_by_source.png")
    print(block[["mean", "50%", "std"]])

    bright = m.groupby(["label", "source_dataset"])["mean_brightness"].describe()
    bright.to_csv(out / "brightness_by_class_source.csv")
    eda.plot_by_class_hist(m, "mean_brightness", "brilho medio (cinza, [0,1])", out / "brightness_by_class.png")
    eda.plot_resolution_by_source(m, out / "resolution_by_source.png")

    rng = np.random.default_rng(cfg["seed"])
    examples = {}
    for cls in eda.CLASSES:
        ids = m.index[m["label"] == cls].to_numpy()
        pick = rng.choice(ids, size=8, replace=False)
        examples[cls] = [read_image(m.loc[i, "path"]) for i in pick]
    eda.plot_examples(examples, out / "examples_by_class.png")

    # D-018: aumentos com cantos pretos, copias e auditoria de vazamento residual
    aug = pd.crosstab([m["source_dataset"], m["label"]], m["augmentation"])
    aug.to_csv(out / "augmentation_by_source_class.csv")
    print(aug)
    items = []
    for kind in ("rotation", "shear"):
        ids = m.index[m["augmentation"] == kind].to_numpy()
        for i in rng.choice(ids, size=min(4, len(ids)), replace=False):
            img = center_crop_square(read_image(m.loc[i, "path"]))
            can, ang = derotate(img)
            items.append((img, can, f"{'rotacao' if kind == 'rotation' else 'cisalhamento'}"
                                    + (f" {ang:.0f} graus" if kind == "rotation" else "")))
    eda.plot_augmentation_examples(items, out / "derotation_examples.png")
    hist = pd.read_csv(out / "pair_distance_hist.csv")["pares"].to_numpy()
    rep = load_json(ROOT / "experiments/leakage_report.json")
    eda.plot_pair_distance_hist(hist, rep["tau"], out / "pair_distance_hist.png")

    print("auditoria de vazamento residual (assinatura de cor)...")
    thumbs, sigs = [], []
    for p in m["path"]:
        can = np.clip(resize_image(derotate(center_crop_square(read_image(p)))[0], (48, 48)), 0, 1)
        thumbs.append(can)
        sigs.append(eda.color_signature(can))
    audit = eda.residual_leak_audit(np.array(sigs), m["split"].to_numpy(), m["source_group"].to_numpy())
    eda.plot_residual_pairs(thumbs, m, audit, k=24, path=out / "residual_leak_pairs.png")
    pd.DataFrame({"image_id": m["image_id"].to_numpy()[audit["eval_idx"]],
                  "split": m["split"].to_numpy()[audit["eval_idx"]],
                  "nearest_train": m["image_id"].to_numpy()[audit["nn_idx"]],
                  "l1": audit["nn_dist"]}).sort_values("l1").to_csv(out / "residual_leak_audit.csv", index=False)
    print({k: v for k, v in audit.items() if not isinstance(v, np.ndarray)})

    near = pd.read_csv(out / "near_duplicates.csv") if (out / "near_duplicates.csv").stat().st_size > 1 else pd.DataFrame()
    summary = {
        "augmentation_counts": m["augmentation"].value_counts().to_dict(),
        "augmented_frac_bhd": float((m.loc[m["source_dataset"] == "BHD", "augmentation"] != "none").mean()),
        "images_in_multi_groups": rep.get("images_in_multi_groups"),
        "removed_by_reason": rep.get("removed_by_reason"),
        "residual_audit": {k: v for k, v in audit.items() if not isinstance(v, np.ndarray)},
        "n_images_raw": int(len(full)), "n_images_final": int(len(m)),
        "n_non_square": int((m["width"] != m["height"]).sum()),
        "near_duplicate_pairs": int(len(near)),
        "near_duplicate_cross_source": int((near["source_a"] != near["source_b"]).sum()) if len(near) else 0,
        "near_duplicate_conflicting_labels": int((near["label_a"] != near["label_b"]).sum()) if len(near) else 0,
        "tau": rep["tau"], "largest_group": rep["largest_group"], "n_groups": rep["n_groups"],
        "test_frac_within_10_bits": rep["test_frac_within_10_bits"],
        "blockiness_mean_by_source": m.groupby("source_dataset")["blockiness"].mean().to_dict(),
        "image_size": decision["chosen_size"],
    }
    save_json(out / "eda_summary.json", summary)
    m[["image_id", "blockiness"]].to_csv(out / "blockiness_per_image.csv", index=False)
    print(summary)


if __name__ == "__main__":
    main()
