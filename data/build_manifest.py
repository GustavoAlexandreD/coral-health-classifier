"""Gera data/manifest.csv, os grupos de similaridade, a divisao e o relatorio de vazamento (T-05).

Uso:  python data/build_manifest.py

Etapas: le cada imagem de data/raw, calcula largura, altura, formato, sha256 (hashlib),
phash (DCT manual de src/frequency.py) e brilho medio; remove duplicatas exatas e
rotulos conflitantes; agrupa por phash com tau (D-017); divide com StratifiedGroupKFold
de 20 dobras (D-003) e grava experiments/splits.json e experiments/leakage_report.json.

D-018: o dataset traz copias aumentadas (rotacao e cisalhamento com cantos pretos). O phash
e calculado na imagem canonica (src.preprocessing.derotate) e a distancia e o minimo sobre as
8 versoes diedrais (rotacoes de 90 graus e espelhos), para que as copias caiam no mesmo grupo.
Quase-duplicatas (<= near_duplicate bits) com rotulos diferentes tambem sao removidas.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import eda  # noqa: E402
from src.frequency import phash_dihedral_hex  # noqa: E402
from src.io_utils import load_config, read_image, save_json  # noqa: E402
from src.preprocessing import center_crop_square, derotate, rgb_to_gray  # noqa: E402
from src.splits import (choose_tau, dihedral_hamming, leakage_report,  # noqa: E402
                        make_splits, min_cross_split_distance)

sys.path.insert(0, str(ROOT / "data"))
from download_dataset import parse_name  # noqa: E402


def scan_images(raw_dir: Path, labels_cfg: dict) -> pd.DataFrame:
    """Uma linha por arquivo de imagem com metadados, hashes, aumento detectado e brilho."""
    rows, corrupt = [], []
    files = sorted(p for p in raw_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    for i, p in enumerate(files):
        try:
            img = read_image(p)
        except IOError:
            corrupt.append(p.name)
            continue
        label, source, ident = parse_name(p.name, labels_cfg)
        gray = rgb_to_gray(img)
        canon, angle = derotate(center_crop_square(img))
        d8 = phash_dihedral_hex(rgb_to_gray(canon))
        aug = "shear" if np.isnan(angle) else ("rotation" if angle != 0.0 else "none")
        rows.append({
            "image_id": p.stem, "path": str(p.relative_to(ROOT)).replace("\\", "/"), "label": label,
            "source_dataset": source, "source_id": ident, "width": img.shape[1], "height": img.shape[0],
            "format": p.suffix.lower().lstrip("."), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "pixel_sha256": hashlib.sha256(np.round(img * 255).astype(np.uint8).tobytes()
                                           + str(img.shape).encode()).hexdigest(),
            "phash": d8[0], "phash_d8": ";".join(d8), "augmentation": aug,
            "rotation_deg": 0.0 if np.isnan(angle) else round(float(angle), 2),
            "mean_brightness": float(gray.mean()),
        })
        if (i + 1) % 400 == 0:
            print(f"  {i + 1}/{len(files)}")
    df = pd.DataFrame(rows)

    duplicated_ids = df.loc[df["image_id"].duplicated(keep=False), "image_id"].unique()
    if len(duplicated_ids) > 0:
        raise ValueError(f"Identificadores duplicados: {duplicated_ids.tolist()}")

    df.attrs["corrupt"] = corrupt
    return df


def d8_distance(df: pd.DataFrame) -> np.ndarray:
    """Matriz de distancias invariantes (D-018) a partir da coluna phash_d8."""
    return dihedral_hamming([h.split(";") for h in df["phash_d8"]])


def deduplicate(df: pd.DataFrame, near_bits: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove duplicatas exatas (mesmos pixels) e todos os membros de grupos com rotulos conflitantes.

    Com near_bits, remove tambem os dois lados de quase-duplicatas (distancia D-018 <= near_bits)
    com rotulos diferentes: e a mesma cena com dois rotulos, ruido que nao da para resolver.
    """
    removed = []
    keep = np.ones(len(df), dtype=bool)
    for _, sub in df.groupby("pixel_sha256"):
        if len(sub) < 2:
            continue
        if sub["label"].nunique() > 1:
            keep[df.index.get_indexer(sub.index)] = False
            removed += [{"image_id": r.image_id, "reason": "rotulo_conflitante", "dup_of": ";".join(sub.image_id)}
                        for r in sub.itertuples()]
        else:
            drop = sub.iloc[1:]
            keep[df.index.get_indexer(drop.index)] = False
            removed += [{"image_id": r.image_id, "reason": "duplicata_exata", "dup_of": sub.iloc[0].image_id}
                        for r in drop.itertuples()]
    if near_bits is not None and "phash_d8" in df.columns:
        idx = np.flatnonzero(keep)
        sub = df.iloc[idx]
        lab = sub["label"].to_numpy()
        conflict = np.triu(d8_distance(sub) <= near_bits, k=1) & (lab[:, None] != lab[None, :])
        partners: dict[int, set] = {}
        for i, j in zip(*np.nonzero(conflict)):
            partners.setdefault(int(i), set()).add(int(j))
            partners.setdefault(int(j), set()).add(int(i))
        for i, js in sorted(partners.items()):
            keep[idx[i]] = False
            removed.append({"image_id": sub.image_id.iloc[i], "reason": "quase_duplicata_rotulo_conflitante",
                            "dup_of": ";".join(sub.image_id.iloc[sorted(js)])})
    return df[keep].reset_index(drop=True), pd.DataFrame(removed, columns=["image_id", "reason", "dup_of"])


def main() -> None:
    cfg = load_config()
    ds, gcfg, scfg = cfg["dataset"], cfg["grouping"], cfg["splits"]
    eda_dir = ROOT / cfg["paths"]["eda"]
    eda_dir.mkdir(parents=True, exist_ok=True)

    print("lendo imagens...")
    full = scan_images(ROOT / ds["raw_dir"], cfg["labels"])
    full.to_csv(ROOT / ds["manifest_all"], index=False)
    pd.DataFrame({"filename": full.attrs["corrupt"]}).to_csv(eda_dir / "corrupted_images.csv", index=False)

    df, removed = deduplicate(full, gcfg["near_duplicate"])
    removed.to_csv(eda_dir / "removed_duplicates.csv", index=False)
    print(f"imagens lidas={len(full)} corrompidas={len(full.attrs['corrupt'])} removidas={len(removed)} "
          f"finais={len(df)}")

    dist = d8_distance(df)
    np.fill_diagonal(dist, 99)
    min_dist = dist.min(axis=1)
    near = np.argwhere(np.triu(dist <= gcfg["near_duplicate"], k=1))
    pd.DataFrame([{"a": df.image_id[i], "b": df.image_id[j], "label_a": df.label[i], "label_b": df.label[j],
                   "source_a": df.source_dataset[i], "source_b": df.source_dataset[j], "hamming": int(dist[i, j])}
                  for i, j in near]).to_csv(eda_dir / "near_duplicates.csv", index=False)
    np.fill_diagonal(dist, 0)
    iu = np.triu_indices(len(df), 1)
    pd.Series(np.bincount(dist[iu].astype(int), minlength=65), name="pares").rename_axis("hamming") \
        .to_csv(eda_dir / "pair_distance_hist.csv")

    tau, groups = choose_tau(dist, gcfg["tau"], gcfg["max_group_frac"])
    df["source_group"] = groups
    y = df["label"].map({c: i for i, c in enumerate(cfg["labels"]["classes"])}).to_numpy()
    df["split"] = make_splits(y, groups, seed=cfg["seed"], n_splits=scfg["n_splits"],
                              train_folds=scfg["train_folds"], val_folds=scfg["val_folds"],
                              test_folds=scfg["test_folds"])

    # Validacoes: nenhum grupo em mais de um conjunto e todas as classes em cada conjunto.
    splits_per_group = df.groupby("source_group")["split"].nunique()
    if (splits_per_group > 1).any():
        raise ValueError("Vazamento de dados: existem grupos presentes em mais de um conjunto.")

    expected_classes = set(cfg["labels"]["classes"])
    for split in ("train", "val", "test"):
        classes = set(df.loc[df["split"] == split, "label"])
        if classes != expected_classes:
            raise ValueError(f"Distribuição inválida de classes em {split}")

    cols = ["image_id", "path", "label", "source_dataset", "source_group", "split", "width", "height",
            "format", "sha256", "phash", "phash_d8", "augmentation", "rotation_deg", "mean_brightness", "source_id"]
    df[cols].to_csv(ROOT / ds["manifest"], index=False)

    sizes = np.bincount(groups)
    rep = leakage_report(dist, df["split"].to_numpy(), groups, gcfg["leak_report_bits"])
    rep.update({"tau": tau, "tau_default": gcfg["tau"], "n_images": len(df), "n_removed": len(removed),
                "n_corrupt": len(full.attrs["corrupt"]), "n_near_duplicate_pairs": int(len(near)),
                "removed_by_reason": removed["reason"].value_counts().to_dict(),
                "augmentation_counts": {s: g["augmentation"].value_counts().to_dict()
                                        for s, g in df.groupby("source_dataset")},
                "images_in_multi_groups": int((sizes[groups] > 1).sum()),
                "distance": "phash da imagem canonica, minimo sobre 8 versoes diedrais (D-018)",
                "min_cross_split_hamming": min_cross_split_distance(dist, df["split"].to_numpy()),
                "split_counts": df.groupby(["split", "label"]).size().unstack(fill_value=0).to_dict()})
    save_json(ROOT / "experiments/leakage_report.json", rep)
    save_json(ROOT / scfg["file"], {
        "seed": cfg["seed"], "tau": tau, "n_splits": scfg["n_splits"],
        **{s: df.loc[df["split"] == s, "image_id"].tolist() for s in ("train", "val", "test")}})

    eda.plot_min_distance_hist(min_dist, tau, gcfg["near_duplicate"], eda_dir / "phash_min_distance.png")
    eda.plot_group_sizes(groups, eda_dir / "group_sizes.png")
    eda.plot_distance_to_train(rep, gcfg["leak_report_bits"], eda_dir / "leakage_distance_to_train.png")
    
    print(f"tau={tau} grupos={rep['n_groups']} maior grupo={rep['largest_group']} "
          f"imagens em grupos >1={rep['images_in_multi_groups']} "
          f"menor Hamming entre conjuntos={rep['min_cross_split_hamming']}")
    print(df.groupby(["split", "label"]).size().unstack())
    print(df.groupby(["source_dataset", "augmentation"]).size().unstack(fill_value=0))
    print(f"teste com vizinho no treino a <= {gcfg['leak_report_bits']} bits: "
          f"{rep['test_frac_within_10_bits']:.1%}")


if __name__ == "__main__":
    main()