"""Serializacao do modelo final (RF-23): recarga e predicao."""
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from src import evaluation as EV
from src import features as FT
from src import models as MD
from src.io_utils import read_image, resolve_path


def test_final_model_reload():
    p = resolve_path("experiments/final_model.joblib")
    if not p.exists():
        pytest.skip("modelo final ainda nao treinado")
    model, meta = MD.load_model(p)
    cfg = dict(meta["cfg"])
    rng = np.random.default_rng(0)
    img = rng.random((90, 90, 3))
    v = FT.extract_features(img, cfg, **meta["flags"])[FT.columns_for(meta["groups"], cfg)][None, :]
    assert model.predict(v)[0] in range(len(meta["classes"]))
    assert abs(model.predict_proba(v).sum() - 1) < 1e-9


def test_oof_predict_covers_all(rng):
    X = rng.standard_normal((60, 4))
    y = np.repeat([0, 1, 2], 20)
    X[:, 0] += y * 10.0
    groups = np.arange(60) // 3
    est = MD.make_pipeline(selection=False, clf=RandomForestClassifier(n_estimators=20, random_state=0))
    pred = MD.oof_predict(est, X, y, groups, n_folds=5, seed=0)
    assert (pred >= 0).all() and len(pred) == 60
    assert EV.f1_macro(y, pred, [0, 1, 2]) > 0.8
