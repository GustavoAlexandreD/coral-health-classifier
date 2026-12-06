"""Modelos (RF-12 a RF-14, RF-23): pos-features, KNN e SVM, busca em grade e serializacao.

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
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.validation import check_array, check_is_fitted

DEFAULT_GRIDS = {
    "knn": {"n_neighbors": [1, 3, 5, 7, 9, 11, 15], "metric": ["euclidean", "manhattan", "cosine"],
            "weights": ["uniform", "distance"]},
    "svm_linear": {"C": [0.1, 1, 10, 100], "class_weight": [None, "balanced"]},
    "svm_rbf": {"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.001, 0.01, 0.1],
                "class_weight": [None, "balanced"]},
}

# D-010: em empate de F1, o modelo mais simples (menor posto).
SIMPLICITY_RANK = {"svm_linear": 0, "knn": 1, "svm_rbf": 2}


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Remove caracteristicas redundantes: mantem a primeira de cada par com |corr| > limiar."""

    def __init__(self, threshold: float = 0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        if not 0 <= self.threshold <= 1:
            raise ValueError("O limiar deve estar entre 0 e 1")
        X = check_array(X, dtype=np.float64)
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
        check_is_fitted(self, ["support_", "n_features_in_"])
        X = check_array(X, dtype=np.float64)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Quantidade de características incompatível")
        return X[:, self.support_]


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
    steps.append(("clf", clf if clf is not None else KNeighborsClassifier()))
    return Pipeline(steps)


def param_grid(family: str, cfg: dict | None = None, seed: int = 42) -> list[dict]:
    """Grade de hiperparametros da familia 'knn' ou 'svm' (linear + RBF), secao 9.2."""
    if family == "knn":
        g = _grid(cfg, "knn")
        return [{"clf": [KNeighborsClassifier(algorithm="brute")],
                 "clf__n_neighbors": list(g["n_neighbors"]), "clf__metric": list(g["metric"]),
                 "clf__weights": list(g["weights"])}]
    if family == "svm":
        gl, gr = _grid(cfg, "svm_linear"), _grid(cfg, "svm_rbf")
        return [{"clf": [SVC(kernel="linear", random_state=seed)], "clf__C": list(gl["C"]),
                 "clf__class_weight": list(gl["class_weight"])},
                {"clf": [SVC(kernel="rbf", random_state=seed)], "clf__C": list(gr["C"]),
                 "clf__gamma": list(gr["gamma"]), "clf__class_weight": list(gr["class_weight"])}]
    raise ValueError(family)


def model_kind(estimator) -> str:
    clf = estimator.named_steps["clf"] if isinstance(estimator, Pipeline) else estimator
    if isinstance(clf, KNeighborsClassifier):
        return "knn"
    if isinstance(clf, SVC):
        if clf.kernel == "linear":
            return "svm_linear"
        if clf.kernel == "rbf":
            return "svm_rbf"
    raise ValueError(f"Classificador não suportado: {clf}")


def grid_search(X: np.ndarray, y: np.ndarray, groups: np.ndarray, family: str, seed: int = 42,
                n_folds: int = 5, selection: bool = True, use_pca: bool = False, cfg: dict | None = None,
                n_jobs: int = -1, pipeline: Pipeline | None = None) -> GridSearchCV:
    """Busca em grade com validacao cruzada estratificada e agrupada, selecao por F1 macro."""
    pipe = pipeline if pipeline is not None else make_pipeline(selection, use_pca, cfg)
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    labels = np.unique(y)
    scorer = make_scorer(f1_score, average="macro", labels=labels, zero_division=0)
    gs = GridSearchCV(pipe, param_grid(family, cfg, seed), scoring=scorer, cv=cv,
                      n_jobs=n_jobs, refit=True, error_score="raise")
    gs.fit(X, y, groups=groups)
    return gs


def select_best(searches: dict[str, GridSearchCV], tol: float = 1e-9) -> tuple[str, GridSearchCV]:
    if not searches:
        raise ValueError("Nenhum modelo disponível")
    if tol < 0:
        raise ValueError("Tolerância inválida")
    best_score = max(gs.best_score_ for gs in searches.values())
    candidates = [(fam, gs) for fam, gs in searches.items() if best_score - gs.best_score_ <= tol]
    return min(candidates, key=lambda item: SIMPLICITY_RANK[model_kind(item[1].best_estimator_)])


def fit_final(estimator, X: np.ndarray, y: np.ndarray, probability: bool = True, seed: int = 42):
    """Reajusta uma configuracao escolhida (clone) em todo o conjunto dado (treino + validacao)."""
    est = clone(estimator)
    if probability and isinstance(est.named_steps["clf"], SVC):
        est.set_params(clf__probability=True, clf__random_state=seed)
    return est.fit(X, y)


def with_params(estimator, **params):
    """Copia nao ajustada do pipeline com hiperparametros trocados (sem alterar o original)."""
    return clone(estimator).set_params(**params)


def describe_params(estimator) -> dict:
    """Hiperparametros relevantes do classificador de um pipeline."""
    clf = estimator.named_steps["clf"]
    kind = model_kind(estimator)
    if kind == "knn":
        keys = ("n_neighbors", "metric", "weights")
    elif kind == "svm_linear":
        keys = ("C", "class_weight")
    else:
        keys = ("C", "gamma", "class_weight")
    out = {"model": kind}
    out.update({k: getattr(clf, k) for k in keys})
    out["pca"] = estimator.named_steps["pca"] != "passthrough"
    return out


def nested_cv(X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int = 42, outer: int = 5,
              repeats: int = 3, inner: int = 3, families=("knn", "svm"), selection: bool = True,
              cfg: dict | None = None, n_jobs: int = -1, pipeline: Pipeline | None = None,
              fixed_estimator=None) -> dict:
    """Validacao cruzada aninhada agrupada (D-016): outer x repeats dobras externas.

    Em cada dobra externa a grade completa e escolhida por CV interna agrupada (so com
    os indices de treino da dobra externa). Com fixed_estimator, usa hiperparametros fixos
    (fallback do D-016). Devolve o F1 macro de cada dobra externa e os indices usados.
    """
    labels = np.unique(y)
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
            scores.append(float(f1_score(y[te], pred, labels=labels, average="macro", zero_division=0)))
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