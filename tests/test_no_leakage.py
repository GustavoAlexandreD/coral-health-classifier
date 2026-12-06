"""Testes de vazamento (C4, RF-12): fit so ve linhas de treino, inclusive na CV aninhada."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from src import models as MD

SEEN: list[set] = []
SMALL = {"grids": {"rf": {"n_estimators": [10], "max_depth": [None, 3], "max_features": ["sqrt"],
                          "min_samples_leaf": [1], "class_weight": [None]}}}


class Recorder(BaseEstimator, TransformerMixin):
    """Registra os ids (coluna 0) vistos em cada fit e remove a coluna de id."""

    def fit(self, X, y=None):
        SEEN.append(set(np.asarray(X)[:, 0].astype(int).tolist()))
        return self

    def transform(self, X):
        return np.asarray(X)[:, 1:]


def _data(rng, n=120):
    y = np.repeat([0, 1, 2], n // 3)
    X = rng.standard_normal((n, 6)) + y[:, None]
    groups = np.arange(n) // 2
    return np.column_stack([np.arange(n), X]), y, groups


def _pipe():
    base = MD.make_pipeline(selection=True)
    return Pipeline([("rec", Recorder())] + base.steps)


def test_grid_search_fits_only_on_fold_train(rng):
    X, y, groups = _data(rng)
    train = np.arange(0, 90)
    SEEN.clear()
    MD.grid_search(X[train], y[train], groups[train], "rf", n_folds=3, n_jobs=1, pipeline=_pipe(), cfg=SMALL)
    assert SEEN and all(s <= set(train.tolist()) for s in SEEN)
    assert max(len(s) for s in SEEN) == len(train)  # refit final so no treino
    assert all(len(s) < len(train) for s in SEEN[:-1])  # dobras: subconjuntos proprios


def test_scaler_fitted_on_train_only(rng):
    X, y, groups = _data(rng)
    tr = np.arange(0, 60)
    pipe = MD.make_pipeline(selection=False).fit(X[tr, 1:], y[tr])
    np.testing.assert_allclose(pipe.named_steps["scaler"].mean_, X[tr, 1:].mean(axis=0))


def test_nested_cv_inner_never_sees_outer_test(rng):
    X, y, groups = _data(rng, 90)
    SEEN.clear()
    res = MD.nested_cv(X, y, groups, outer=3, repeats=1, inner=2, families=("rf",), n_jobs=1, pipeline=_pipe(), cfg=SMALL)
    # Cada dobra externa gera 2 fits internos + 1 refit; nenhum pode conter indices de teste externo.
    per_fold = len(SEEN) // len(res["folds"])
    for k, fold in enumerate(res["folds"]):
        test = set(fold["test"])
        for s in SEEN[k * per_fold:(k + 1) * per_fold]:
            assert not (s & test)
