"""E9(iv): recall por fonte e classe nas predicoes fora da dobra da VC do treino.

Uso:  python scripts/oof_by_source.py [--n-jobs 12]

O conjunto de teste tem so 7 cenas de corais mortos da BHD; a VC agrupada no treino (32 cenas) mede
com menos variancia se a classe "morto" e reconhecida fora do EILAT. Para cada entrada, repete a
busca em grade do run_experiments.py e calcula as predicoes fora da dobra com os hiperparametros
escolhidos (sem tocar validacao ou teste, C5).
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import evaluation as EV  # noqa: E402
from src import features as FT  # noqa: E402
from src import models as MD  # noqa: E402
from src.io_utils import load_config, load_json, save_json  # noqa: E402

warnings.filterwarnings("ignore", message="The `probability` parameter was deprecated", category=FutureWarning)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()
    cfg = load_config()
    m = pd.read_csv(ROOT / cfg["dataset"]["manifest"])
    classes = cfg["labels"]["classes"]
    y = m["label"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    groups = m["source_group"].to_numpy()
    tr = np.flatnonzero(m["split"] == "train")
    best = load_json(ROOT / cfg["paths"]["results"] / "summary.json")["best_input"]
    cache = cfg["paths"]["cache"]
    Xf = FT.extract_dataset(m, cfg, cache, verbose=False)
    inputs = {
        "E0": (FT.extract_dataset(m, cfg, cache, kind="raw", verbose=False, size=cfg["baseline_size"]), False),
        best: (Xf[:, FT.columns_for(FT.EXPERIMENT_GROUPS.get(best, list(FT.GROUP_ORDER)), cfg)], True),
    }
    rows, summary = [], {}
    for name, (X, selection) in inputs.items():
        searches = {f: MD.grid_search(X[tr], y[tr], groups[tr], f, seed=cfg["seed"], n_folds=cfg["cv"]["n_splits"],
                                      selection=selection, cfg=cfg, n_jobs=args.n_jobs) for f in ("knn", "svm")}
        _, gs = MD.select_best(searches)
        oof = MD.oof_predict(gs.best_estimator_, X[tr], y[tr], groups[tr], cfg["cv"]["n_splits"], cfg["seed"])
        mt = m.iloc[tr]
        for s in ("BU", "BHD", "EILAT"):
            for ci, c in enumerate(classes):
                sel = ((mt["source_dataset"] == s).to_numpy() & (y[tr] == ci))
                if sel.any():
                    rows.append({"experiment": name, "source": s, "label": c, "n": int(sel.sum()),
                                 "n_groups": int(len(np.unique(groups[tr][sel]))),
                                 "recall": float(np.mean(oof[sel] == ci))})
        summary[name] = {"params": MD.describe_params(gs.best_estimator_),
                         "oof_f1": EV.f1_macro(y[tr], oof, list(range(len(classes))))}
        print(name, summary[name])
    df = pd.DataFrame(rows)
    out = ROOT / cfg["paths"]["results"]
    df.to_csv(out / "e9iv_oof_recall_by_source.csv", index=False)
    save_json(out / "e9iv_summary.json", summary)
    EV.plot_recall_by_source(df, ROOT / cfg["paths"]["figures"] / "e9iv_recall_by_source.png",
                             title="Recall por fonte e classe (VC agrupada no treino)")
    print(df.pivot_table(index=["source", "label"], columns="experiment", values="recall").round(2))


if __name__ == "__main__":
    main()
