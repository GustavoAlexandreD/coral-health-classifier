"""Comparacao limpa KNN x SVM x Random Forest (mesmas entradas, dobras, pipeline e criterio).

Uso:  python scripts/compare_models.py [--n-jobs 14] [--skip-nested]

Dois protocolos, ambos agrupados e estratificados:
  A) Treino/validacao/teste do projeto: grade com VC de 5 dobras no treino, reajuste em treino + validacao,
     teste usado uma vez; IC 95% e diferencas pareadas por bootstrap por grupo.
  B) CV aninhada agrupada sobre treino + validacao (5 dobras externas x 3 repeticoes, 3 internas). As mesmas
     dobras externas valem para os tres modelos, entao as diferencas sao pareadas por dobra. O teste nao entra.

Grades de tamanho parecido (KNN 42, SVM 40, RF 48 configuracoes); todas as demais etapas sao identicas.
Saidas em experiments/comparison/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import evaluation as EV  # noqa: E402
from src import features as FT  # noqa: E402
from src import models as MD  # noqa: E402
from src.io_utils import load_config, save_json  # noqa: E402

warnings.filterwarnings("ignore")

SEED = 42
MODELS = ("knn", "svm", "rf")


def grids() -> dict[str, list[dict]]:
    return {
        "knn": [{"clf": [KNeighborsClassifier(algorithm="brute")], "clf__n_neighbors": [1, 3, 5, 7, 9, 11, 15],
                 "clf__metric": ["euclidean", "manhattan", "cosine"], "clf__weights": ["uniform", "distance"]}],
        "svm": [{"clf": [SVC(kernel="linear", random_state=SEED)], "clf__C": [0.1, 1, 10, 100],
                 "clf__class_weight": [None, "balanced"]},
                {"clf": [SVC(kernel="rbf", random_state=SEED)], "clf__C": [0.1, 1, 10, 100],
                 "clf__gamma": ["scale", 0.001, 0.01, 0.1], "clf__class_weight": [None, "balanced"]}],
        "rf": [{"clf": [RandomForestClassifier(random_state=SEED, n_jobs=1)], "clf__n_estimators": [200, 500],
                "clf__max_depth": [None, 10, 20], "clf__max_features": ["sqrt", "log2"],
                "clf__min_samples_leaf": [1, 3], "clf__class_weight": [None, "balanced"]}],
    }


def search(model: str, X, y, groups, folds: int, selection: bool, cfg: dict, n_jobs: int, seed: int) -> GridSearchCV:
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    gs = GridSearchCV(MD.make_pipeline(selection, False, cfg), grids()[model], scoring="f1_macro", cv=cv,
                      n_jobs=n_jobs, refit=True, error_score="raise")
    return gs.fit(X, y, groups=groups)


def describe(est) -> dict:
    clf = est.named_steps["clf"]
    keys = {"KNeighborsClassifier": ("n_neighbors", "metric", "weights"),
            "SVC": ("kernel", "C", "gamma", "class_weight"),
            "RandomForestClassifier": ("n_estimators", "max_depth", "max_features", "min_samples_leaf",
                                       "class_weight")}[type(clf).__name__]
    return {k: getattr(clf, k) for k in keys}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--skip-nested", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    out = ROOT / "experiments" / "comparison"
    out.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(ROOT / cfg["dataset"]["manifest"])
    classes = cfg["labels"]["classes"]
    labels = list(range(len(classes)))
    y = m["label"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    groups = m["source_group"].to_numpy()
    split = m["split"].to_numpy()
    tr, va, te = (np.flatnonzero(split == s) for s in ("train", "val", "test"))
    trva = np.concatenate([tr, va])
    cache = cfg["paths"]["cache"]
    Xf = FT.extract_dataset(m, cfg, cache, verbose=False)
    inputs = {  # nome -> (matriz, selecao de caracteristicas)
        "E0": (FT.extract_dataset(m, cfg, cache, kind="raw", verbose=False, size=cfg["baseline_size"]), False),
        "E1": (Xf[:, FT.columns_for(FT.EXPERIMENT_GROUPS["E1"], cfg)], True),
        "E4": (Xf[:, FT.columns_for(FT.EXPERIMENT_GROUPS["E4"], cfg)], True),
        "E5a": (Xf[:, FT.columns_for(FT.EXPERIMENT_GROUPS["E5a"], cfg)], True),
    }
    n_boot = cfg["bootstrap"]["n"]

    # ---------------------------------------------------------------- A) protocolo do projeto
    rows, preds, summary = [], {}, {"A": {}, "B": {}}
    for name, (X, sel) in inputs.items():
        for mod in MODELS:
            t0 = time.time()
            gs = search(mod, X[tr], y[tr], groups[tr], cfg["cv"]["n_splits"], sel, cfg, args.n_jobs, SEED)
            best = gs.best_estimator_
            val = EV.f1_macro(y[va], best.predict(X[va]), labels)
            final = clone(best).fit(X[trva], y[trva])
            p = final.predict(X[te])
            f1, lo, hi = EV.bootstrap_ci(y[te], p, groups[te], labels, n_boot, SEED)
            preds[(name, mod)] = p
            rows.append({"input": name, "model": mod, "n_features": X.shape[1], "cv_f1": float(gs.best_score_),
                         "cv_std": float(gs.cv_results_["std_test_score"][gs.best_index_]), "val_f1": val,
                         "test_f1": f1, "test_ci_lo": lo, "test_ci_hi": hi,
                         "params": json.dumps(describe(best), default=str), "seconds": round(time.time() - t0, 1)})
            print(f"A {name:4s} {mod:4s} CV={gs.best_score_:.3f} val={val:.3f} teste={f1:.3f} "
                  f"[{lo:.3f}, {hi:.3f}] ({rows[-1]['seconds']} s)", flush=True)
            pd.DataFrame(rows).to_csv(out / "protocol_A.csv", index=False)
    diffs = []
    for name in inputs:
        for a, b in (("svm", "knn"), ("rf", "knn"), ("rf", "svm")):
            d, lo, hi = EV.paired_bootstrap_diff(y[te], preds[(name, a)], preds[(name, b)], groups[te], labels,
                                                 n_boot, SEED)
            diffs.append({"input": name, "a": a, "b": b, "diff_test_f1": d, "ci_lo": lo, "ci_hi": hi})
    pd.DataFrame(diffs).to_csv(out / "protocol_A_paired_test.csv", index=False)

    # ---------------------------------------------------------------- B) CV aninhada em treino + validacao
    if not args.skip_nested:
        nc = cfg["cv"]
        folds_scores: dict[tuple[str, str], list[float]] = {}
        chosen = []
        for name, (X, sel) in inputs.items():
            Xp, yp, gp = X[trva], y[trva], groups[trva]
            for rep in range(nc["nested_repeats"]):
                sgkf = StratifiedGroupKFold(n_splits=nc["nested_outer"], shuffle=True, random_state=SEED + rep)
                for k, (a, b) in enumerate(sgkf.split(Xp, yp, gp)):
                    for mod in MODELS:
                        t0 = time.time()
                        gs = search(mod, Xp[a], yp[a], gp[a], nc["nested_inner"], sel, cfg, args.n_jobs, SEED + rep)
                        s = EV.f1_macro(yp[b], gs.best_estimator_.predict(Xp[b]), labels)
                        folds_scores.setdefault((name, mod), []).append(s)
                        chosen.append({"input": name, "model": mod, "repeat": rep, "fold": k, "f1": s,
                                       "params": json.dumps(describe(gs.best_estimator_), default=str)})
                    print(f"B {name} rep{rep} fold{k}: " + "  ".join(
                        f"{mod}={folds_scores[(name, mod)][-1]:.3f}" for mod in MODELS), flush=True)
                    pd.DataFrame(chosen).to_csv(out / "nested_B_folds.csv", index=False)
        rng = np.random.default_rng(SEED)
        nrows = []
        for name in inputs:
            for mod in MODELS:
                v = np.array(folds_scores[(name, mod)])
                nrows.append({"input": name, "model": mod, "mean": v.mean(), "std": v.std(), "n_folds": len(v)})
        pd.DataFrame(nrows).to_csv(out / "nested_B_summary.csv", index=False)
        nd = []
        for name in inputs:
            for a, b in (("svm", "knn"), ("rf", "knn"), ("rf", "svm")):
                d = np.array(folds_scores[(name, a)]) - np.array(folds_scores[(name, b)])
                boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
                lo, hi = np.percentile(boots, [2.5, 97.5])
                nd.append({"input": name, "a": a, "b": b, "mean_diff": float(d.mean()), "ci_lo": float(lo),
                           "ci_hi": float(hi), "a_wins": int((d > 0).sum()), "n_folds": len(d)})
        pd.DataFrame(nd).to_csv(out / "nested_B_paired.csv", index=False)
    save_json(out / "done.json", {"ok": True})
    print("concluido")


if __name__ == "__main__":
    main()
