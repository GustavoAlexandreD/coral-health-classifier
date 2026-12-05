"""Baixa o dataset do Hugging Face na revisao fixada e extrai os arquivos originais (RF-01, T-02).

Uso:  python data/download_dataset.py [--backup DIR]

O repositorio kuwaak/coral-health-classification guarda um unico arquivo
total_dataset.zip com as imagens originais (label_dataset_ID.png/.jpg). O script baixa
esse zip na revisao (commit) de configs/pipeline.yaml, extrai em data/raw/ e confere
as contagens por classe e fonte contra o cartao do dataset (gate G0).
"""
from __future__ import annotations

import argparse
import collections
import shutil
import sys
import zipfile
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.io_utils import load_config, save_json  # noqa: E402

EXPECTED = {
    ("healthy", "BU"): 124,
    ("healthy", "BHD"): 537,
    ("bleached", "BU"): 134,
    ("bleached", "BHD"): 374,
    ("dead", "BHD"): 150,
    ("dead", "EILAT"): 280,
}


def parse_name(name: str, labels_cfg: dict) -> tuple[str, str, str]:
    """label_dataset_ID.ext -> (classe canonica, fonte canonica, ID)."""
    stem = Path(name).stem
    parts = stem.split("_")
    if len(parts) < 3:
        raise ValueError(f"nome fora do formato label_dataset_ID: {name}")
    label = labels_cfg["label_map"][parts[0].lower()]
    source = labels_cfg["source_map"][parts[1].lower()]
    return label, source, "_".join(parts[2:])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backup", type=str, default=None, help="pasta para copia de seguranca do zip")
    args = ap.parse_args()

    cfg = load_config()
    ds = cfg["dataset"]
    api = HfApi()
    info = api.dataset_info(ds["repo_id"], revision=ds["revision"])
    print(f"repo={ds['repo_id']} revisao={info.sha} licenca={getattr(info.card_data, 'license', None)}")

    zpath = hf_hub_download(
        ds["repo_id"],
        ds["archive"],
        repo_type="dataset",
        revision=ds["revision"],
        local_dir=str(ROOT / ds["download_dir"]),
    )
    raw = ROOT / ds["raw_dir"]
    raw.mkdir(parents=True, exist_ok=True)
    counts: collections.Counter = collections.Counter()
    exts: collections.Counter = collections.Counter()
    seen_names = set()

    with zipfile.ZipFile(zpath) as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            name = Path(member.filename).name
            if Path(name).suffix.lower() not in (".png", ".jpg", ".jpeg"):
                continue

            # Verifica se o nome da imagem ja foi encontrado
            if name in seen_names:
                raise ValueError(f"Nome de imagem duplicado: {name}")
            seen_names.add(name)

            label, source, _ = parse_name(name, cfg["labels"])
            counts[(label, source)] += 1
            exts[Path(name).suffix.lower()] += 1
            target = raw / name
            if not target.exists() or target.stat().st_size != member.file_size:
                with zf.open(member) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)

    print("contagens por (classe, fonte):")
    ok = dict(counts) == EXPECTED
    for key, n in sorted(EXPECTED.items()):
        got = counts.get(key, 0)
        flag = "ok" if got == n else "DIVERGE"
        ok &= got == n
        print(f"  {key[0]:9s} {key[1]:6s} esperado={n:4d} obtido={got:4d} {flag}")
    print(f"extensoes: {dict(exts)}  total={sum(counts.values())}")
    save_json(
        ROOT / "experiments/eda/download_report.json",
        {
            "repo_id": ds["repo_id"],
            "revision": info.sha,
            "license": getattr(info.card_data, "license", None),
            "archive": ds["archive"],
            "counts": {f"{k[0]}_{k[1]}": v for k, v in counts.items()},
            "extensions": dict(exts),
            "matches_card": ok,
        },
    )

    if args.backup:
        dst = Path(args.backup)
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(zpath, dst / Path(zpath).name)
        print(f"copia de seguranca em {dst}")
    if not ok:
        sys.exit("contagens divergem do cartao do dataset; revise configs/labels.yaml")


if __name__ == "__main__":
    main()