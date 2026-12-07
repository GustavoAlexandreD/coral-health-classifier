"""Teste so com imagens da fonte BHD (sem o atalho de fonte EILAT/BU).

Treina, escolhe hiperparametros e testa apenas com imagens BHD, onde as tres classes existem e
todas as imagens tem o mesmo tamanho e formato. Mantem a divisao em grupos do projeto
(treino, validacao e teste de `manifest.csv`), entao nenhum grupo de cena cruza conjuntos.

Compara, no MESMO subconjunto de teste BHD:
  - modelos treinados so com BHD (este script);
  - modelos do projeto treinados com as tres fontes (predicoes ja salvas em experiments/results).

Uso:  python scripts/bhd_only.py [--n-jobs 8]
Saidas: experiments/results/bhd_only.csv e bhd_only.json
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src import evaluation as EV  # noqa: E402
from src import features as FT  # noqa: E402
from src import models as MD  # noqa: E402
from src.io_utils import load_config  # noqa: E402
from run_experiments import Runner  # noqa: E402

E3 = FT.EXPERIMENT_GROUPS["E3"]


def metrics_row(name, y, pred, groups, labels, classes, n_boot, seed, extra=None):
    f1, lo, hi = EV.bootstrap_ci(y, pred, groups, labels, n_boot, seed)
    met = EV.compute_metrics(y, pred, labels, classes)
    row = {"experimento": name, "test_f1": f1, "ic_lo": lo, "ic_hi": hi, "acc": met["accuracy"],
           **{f"f1_{c}": met[f"f1_{c}"] for c in classes},
           **{f"recall_{c}": met[f"recall_{c}"] for c in classes}}
    row.update(extra or {})
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()
    cfg = load_config()
    R = Runner(cfg, args.n_jobs)
    classes, labels, seed, n_boot = R.classes, R.labels, R.seed, R.n_boot

    bhd = R.sources == "BHD"
    tr, va, te = (np.intersect1d(s, np.flatnonzero(bhd)) for s in (R.tr, R.va, R.te))
    trva = np.concatenate([tr, va])
    print(f"BHD: treino {len(tr)}, validacao {len(va)}, teste {len(te)}")
    for nome, idx in (("treino", tr), ("validacao", va), ("teste", te)):
        cont = {c: int((R.y[idx] == i).sum()) for i, c in enumerate(classes)}
        print(f"  {nome:9s} classes {cont}  grupos {len(np.unique(R.groups[idx]))}")
    assert not set(R.groups[trva]) & set(R.groups[te]), "grupo em treino e teste"

    inputs = {
        "E0 pixels crus": (R.X_raw(), False),
        "E3 caracteristicas": (R.X(E3), True),
        "E8b caracteristicas + mediana": (R.X(E3, denoise="median"), True),
        "Trivial (so brilho)": (R.m[["mean_brightness"]].to_numpy(float), False),
    }
    full_preds = {"E0 pixels crus": "E0", "E3 caracteristicas": "E3", "E8b caracteristicas + mediana": "E8b"}

    rows, cms = [], {}
    for name, (X, selection) in inputs.items():
        t0 = time.time()
        searches = {f: MD.grid_search(X[tr], R.y[tr], R.groups[tr], f, seed=seed, n_folds=cfg["cv"]["n_splits"],
                                      selection=selection, cfg=cfg, n_jobs=args.n_jobs)
                    for f in ("knn", "svm")}
        fam, gs = MD.select_best(searches)
        best = gs.best_estimator_
        final = MD.fit_final(best, X[trva], R.y[trva], seed=seed)
        pred = final.predict(X[te])
        p = MD.describe_params(best)
        rows.append(metrics_row(f"BHD-only: {name}", R.y[te], pred, R.groups[te], labels, classes, n_boot, seed,
                                {"modelo": p["model"], "params": json.dumps({k: v for k, v in p.items() if k != "model"}, default=str),
                                 "vc_f1": float(gs.best_score_), "treino_com": "so BHD"}))
        cms[f"BHD-only: {name}"] = EV.confusion(R.y[te], pred, labels)[0].tolist()
        print(f"{name:32s} {p['model']:9s} VC={gs.best_score_:.3f} teste BHD={rows[-1]['test_f1']:.3f} "
              f"[{rows[-1]['ic_lo']:.3f}, {rows[-1]['ic_hi']:.3f}] ({time.time() - t0:.0f} s)")

    # Referencia: mesmos modelos treinados com as 3 fontes (protocolo do projeto), avaliados so nas
    # imagens BHD do mesmo teste. O F1 no teste inteiro deve reproduzir experiments/results/results.csv.
    ref = pd.read_csv(ROOT / cfg["paths"]["results"] / "results.csv").set_index("experiment")
    for name, exp in full_preds.items():
        X, selection = inputs[name]
        searches = {f: MD.grid_search(X[R.tr], R.y[R.tr], R.groups[R.tr], f, seed=seed,
                                      n_folds=cfg["cv"]["n_splits"], selection=selection, cfg=cfg,
                                      n_jobs=args.n_jobs) for f in ("knn", "svm")}
        _, gs = MD.select_best(searches)
        final = MD.fit_final(gs.best_estimator_, X[R.trva], R.y[R.trva], seed=seed)
        pred_all = final.predict(X[R.te])
        f1_all = EV.f1_macro(R.y[R.te], pred_all, labels)
        print(f"[conferencia] {exp} 3 fontes: F1 teste inteiro {f1_all:.3f} (results.csv: {ref.loc[exp, 'test_f1']:.3f})")
        pred = pred_all[np.isin(R.te, te)]
        rows.append(metrics_row(f"3 fontes: {name}", R.y[te], pred, R.groups[te], labels, classes, n_boot, seed,
                                {"treino_com": "BHD + BU + EILAT", "f1_teste_inteiro": f1_all}))
        cms[f"3 fontes: {name}"] = EV.confusion(R.y[te], pred, labels)[0].tolist()

    df = pd.DataFrame(rows)
    out = ROOT / cfg["paths"]["results"]
    df.to_csv(out / "bhd_only.csv", index=False)
    (out / "bhd_only.json").write_text(json.dumps({
        "n_teste_bhd": int(len(te)), "n_grupos_teste": int(len(np.unique(R.groups[te]))),
        "classes_teste": {c: int((R.y[te] == i).sum()) for i, c in enumerate(classes)},
        "confusoes": cms}, indent=2), encoding="utf-8")
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print(df.drop(columns=["params"], errors="ignore").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
