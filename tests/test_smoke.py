"""Teste de fumaca: pipeline completo de ponta a ponta em 30 imagens sinteticas."""
import numpy as np
import pandas as pd
import pytest

from src import evaluation as EV
from src import features as FT
from src import models as MD
from src.io_utils import read_image, resolve_path


def test_smoke_pipeline(synthetic_manifest, cfg, tmp_path):
    m = synthetic_manifest
    X = FT.extract_dataset(m, cfg, tmp_path / "cache", verbose=False)
    assert X.shape == (30, 115) and np.isfinite(X).all()
    y = m["label"].map({"healthy": 0, "bleached": 1, "dead": 2}).to_numpy()
    groups = m["source_group"].to_numpy()
    tr, te = np.arange(21), np.arange(21, 30)
    small = dict(cfg, grids=dict(cfg["grids"], rf=dict(cfg["grids"]["rf"], n_estimators=[20], max_depth=[None, 5],
                                                       max_features=["sqrt"], min_samples_leaf=[1],
                                                       class_weight=[None])))
    searches = {f: MD.grid_search(X[tr], y[tr], groups[tr], f, n_folds=3, cfg=small, n_jobs=1)
                for f in ("rf",)}
    _, best = MD.select_best(searches)
    final = MD.fit_final(best.best_estimator_, X[tr], y[tr])
    pred = final.predict(X[te])
    f1, lo, hi = EV.bootstrap_ci(y[te], pred, groups[te], [0, 1, 2], 100)
    assert 0 <= lo <= f1 <= hi <= 1
    # serializacao (RF-23): recarregar e prever igual
    path = tmp_path / "final_model.joblib"
    MD.save_model(path, final, {"classes": ["healthy", "bleached", "dead"], "groups": list(FT.GROUP_ORDER)})
    loaded, meta = MD.load_model(path)
    img = read_image(m.loc[0, "path"])
    v = FT.extract_features(img, cfg)[None, :]
    assert (loaded.predict(v) == final.predict(v)).all()
    np.testing.assert_allclose(loaded.predict_proba(v), final.predict_proba(v))
    assert "sklearn_version" in meta
