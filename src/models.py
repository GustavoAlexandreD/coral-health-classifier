"""Modelos (RF-12 a RF-14, RF-23): pos-features, Random Forest, busca em grade e serializacao.

Todo o pos-processamento (variancia, correlacao, z-score, PCA) fica dentro de um
Pipeline do scikit-learn, ajustado so nos dados de treino de cada dobra (C4).
"""
from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

DEFAULT_GRIDS = {
    "rf": {"n_estimators": [200, 500], "max_depth": [None, 10, 20], "max_features": ["sqrt", "log2"],
           "min_samples_leaf": [1, 3], "class_weight": [None, "balanced"]},
}

# D-010: com uma unica familia (Random Forest) nao ha empate entre modelos a resolver.
SIMPLICITY_RANK = {"rf": 0}


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Remove caracteristicas redundantes: mantem a primeira de cada par com |corr| > limiar."""

    def __init__(self, threshold: float = 0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        self.n_features_in_ = X.shape[1]
        if X.shape[1] < 2:
            self.support_ = np.arange(X.shape[1])
            return self
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.abs(np.nan_to_num(np.corrcoef(X, rowvar=False)))
        keep: list[int] = []
        for j in range(X.shape[1]):
            if not keep or corr[j, keep].max() <= self.threshold:
                keep.append(j)
        self.support_ = np.array(keep)
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.support_]


def _grid(cfg: dict | None, name: str) -> dict:
    if cfg and "grids" in cfg and name in cfg["grids"]:
        return cfg["grids"][name]
    return DEFAULT_GRIDS[name]


def make_pipeline(selection: bool = True, use_pca: bool = False, cfg: dict | None = None,
                  clf=None) -> Pipeline:
    """Pipeline de pos-features + classificador.

    selection=True: variancia quase nula e correlacao > 0,95 (features manuais);
    selection=False: so z-score (baseline de pixels crus, D-002).
    """
    post = (cfg or {}).get("post", {})
    steps = []
    if selection:
        steps += [("var", VarianceThreshold(post.get("var_threshold", 1e-10))),
                  ("corr", CorrelationFilter(post.get("corr_threshold", 0.95)))]
    steps.append(("scaler", StandardScaler()))
    steps.append(("pca", PCA(n_components=post.get("pca_variance", 0.95), svd_solver="full")
                  if use_pca else "passthrough"))
    steps.append(("clf", clf if clf is not None else RandomForestClassifier(random_state=42, n_jobs=1)))
    return Pipeline(steps)


def param_grid(family: str = "rf", cfg: dict | None = None, seed: int = 42) -> list[dict]:
    """Grade de hiperparametros do Random Forest, secao 9.2."""
    if family == "rf":
        g = _grid(cfg, "rf")
        # n_jobs=1 na floresta: o paralelismo fica na busca em grade (uma configuracao por processo)
        return [{"clf": [RandomForestClassifier(random_state=seed, n_jobs=1)],
                 "clf__n_estimators": list(g["n_estimators"]), "clf__max_depth": list(g["max_depth"]),
                 "clf__max_features": list(g["max_features"]),
                 "clf__min_samples_leaf": list(g["min_samples_leaf"]),
                 "clf__class_weight": list(g["class_weight"])}]
    raise ValueError(family)


def model_kind(estimator) -> str:
    """'rf' (unica familia de modelos)."""
    return "rf"


def grid_search(X: np.ndarray, y: np.ndarray, groups: np.ndarray, family: str, seed: int = 42,
                n_folds: int = 5, selection: bool = True, use_pca: bool = False, cfg: dict | None = None,
                n_jobs: int = -1, pipeline: Pipeline | None = None) -> GridSearchCV:
    """Busca em grade com validacao cruzada estratificada e agrupada, selecao por F1 macro."""
    pipe = pipeline if pipeline is not None else make_pipeline(selection, use_pca, cfg)
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    gs = GridSearchCV(pipe, param_grid(family, cfg, seed), scoring="f1_macro", cv=cv,
                      n_jobs=n_jobs, refit=True, error_score="raise")
    gs.fit(X, y, groups=groups)
    return gs


def select_best(searches: dict[str, GridSearchCV], tol: float = 1e-9) -> tuple[str, GridSearchCV]:
    """Escolhe a melhor familia pela media da validacao cruzada (D-010, empate -> mais simples)."""
    def key(item):
        fam, gs = item
        return (-round(gs.best_score_ / tol) * tol, SIMPLICITY_RANK[model_kind(gs.best_estimator_)])
    fam, gs = sorted(searches.items(), key=key)[0]
    return fam, gs


def fit_final(estimator, X: np.ndarray, y: np.ndarray):
    """Reajusta uma configuracao escolhida (clone) em todo o conjunto dado (treino + validacao)."""
    return clone(estimator).fit(X, y)


def with_params(estimator, **params):
    """Copia nao ajustada do pipeline com hiperparametros trocados (sem alterar o original)."""
    return clone(estimator).set_params(**params)


def describe_params(estimator) -> dict:
    """Hiperparametros relevantes do classificador de um pipeline."""
    clf = estimator.named_steps["clf"]
    keys = ("n_estimators", "max_depth", "max_features", "min_samples_leaf", "class_weight")
    out = {"model": model_kind(estimator)}
    out.update({k: getattr(clf, k) for k in keys})
    out["pca"] = estimator.named_steps["pca"] != "passthrough"
    return out


def nested_cv(X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int = 42, outer: int = 5,
              repeats: int = 3, inner: int = 3, families=("rf",), selection: bool = True,
              cfg: dict | None = None, n_jobs: int = -1, pipeline: Pipeline | None = None,
              fixed_estimator=None) -> dict:
    """Validacao cruzada aninhada agrupada (D-016): outer x repeats dobras externas.

    Em cada dobra externa a grade completa e escolhida por CV interna agrupada (so com
    os indices de treino da dobra externa). Com fixed_estimator, usa hiperparametros fixos
    (fallback do D-016). Devolve o F1 macro de cada dobra externa e os indices usados.
    """
    scores, folds, chosen = [], [], []
    for rep in range(repeats):
        sgkf = StratifiedGroupKFold(n_splits=outer, shuffle=True, random_state=seed + rep)
        for k, (tr, te) in enumerate(sgkf.split(X, y, groups)):
            if fixed_estimator is not None:
                est = clone(fixed_estimator).fit(X[tr], y[tr])
            else:
                searches = {f: grid_search(X[tr], y[tr], groups[tr], f, seed=seed + rep, n_folds=inner,
                                           selection=selection, cfg=cfg, n_jobs=n_jobs, pipeline=pipeline)
                            for f in families}
                _, best = select_best(searches)
                est = best.best_estimator_
                chosen.append(describe_params(est))
            pred = est.predict(X[te])
            scores.append(float(f1_score(y[te], pred, average="macro")))
            folds.append({"repeat": rep, "fold": k, "train": tr.tolist(), "test": te.tolist()})
    return {"scores": np.array(scores), "folds": folds, "chosen": chosen}


def oof_predict(estimator, X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_folds: int = 5,
                seed: int = 42) -> np.ndarray:
    """Predicoes fora da dobra (CV agrupada e estratificada) com hiperparametros fixos."""
    pred = np.full(len(y), -1)
    for tr, te in StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed).split(X, y, groups):
        pred[te] = clone(estimator).fit(X[tr], y[tr]).predict(X[te])
    return pred


def save_model(path: str | Path, model, meta: dict) -> None:
    """Serializa o pipeline final com metadados (configuracao, classes, versao do sklearn)."""
    meta = dict(meta, sklearn_version=sklearn.__version__, saved_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "meta": meta}, path)


def load_model(path: str | Path) -> tuple[object, dict]:
    """Carrega o pipeline serializado e seus metadados."""
    obj = joblib.load(path)
    return obj["model"], obj["meta"]
