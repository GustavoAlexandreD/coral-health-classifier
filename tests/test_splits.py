"""Testes de dados (RF-04): divisao sem intersecao, proporcoes, grupos e limiar tau."""
import json

import numpy as np
import pandas as pd
import pytest

from src import splits as SPL
from src.io_utils import resolve_path


def test_hamming_and_groups():
    bits = np.zeros((4, 64), bool)
    bits[1, :3] = True    # distancia 3 de 0
    bits[2, :20] = True   # longe
    bits[3, :22] = True   # distancia 2 de 2
    d = SPL.hamming_matrix(bits)
    assert d[0, 1] == 3 and d[2, 3] == 2 and d[0, 2] == 20
    g = SPL.similarity_groups(d, 4)
    assert g[0] == g[1] and g[2] == g[3] and g[0] != g[2]
    assert SPL.hashes_to_bits(["8000000000000001"])[0, [0, 63]].all()


def test_choose_tau_limits_group_size(rng):
    bits = rng.random((200, 64)) > 0.5
    bits[:30] = bits[0]  # 30 copias: grupo grande demais em qualquer tau
    d = SPL.hamming_matrix(bits)
    tau, groups = SPL.choose_tau(d, 8, max_group_frac=0.5)
    assert np.bincount(groups).max() <= 100


def test_make_splits_synthetic(rng):
    n = 600
    y = rng.integers(0, 3, n)
    groups = np.repeat(np.arange(n // 2), 2)
    split = SPL.make_splits(y, groups, seed=42)
    assert set(split) == {"train", "val", "test"}
    for g in np.unique(groups):
        assert len(set(split[groups == g])) == 1
    frac = pd.Series(split).value_counts(normalize=True)
    assert abs(frac["train"] - 0.70) < 0.03 and abs(frac["test"] - 0.15) < 0.03


@pytest.fixture
def manifest():
    p = resolve_path("data/manifest.csv")
    if not p.exists():
        pytest.skip("manifest ainda nao gerado (rode data/build_manifest.py)")
    return pd.read_csv(p)


def test_real_splits_disjoint_and_stratified(manifest):
    sp = json.loads(resolve_path("experiments/splits.json").read_text(encoding="utf-8"))
    tr, va, te = map(set, (sp["train"], sp["val"], sp["test"]))
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert len(tr | va | te) == len(manifest)
    overall = manifest["label"].value_counts(normalize=True)
    for s in ("train", "val", "test"):
        part = manifest.loc[manifest["split"] == s, "label"].value_counts(normalize=True)
        assert (part - overall).abs().max() <= 0.02


def test_real_groups_do_not_cross_and_tau(manifest):
    assert (manifest.groupby("source_group")["split"].nunique() == 1).all()
    sp = json.loads(resolve_path("experiments/splits.json").read_text(encoding="utf-8"))
    d = SPL.dihedral_hamming([h.split(";") for h in manifest["phash_d8"]])  # D-018
    assert SPL.min_cross_split_distance(d, manifest["split"].to_numpy()) > sp["tau"]


def test_dihedral_hamming_invariant(rng):
    from src.frequency import phash_dihedral_hex
    yy, xx = np.mgrid[0:64, 0:64] / 64
    a = 0.5 + 0.3 * np.sin(5 * xx + 1) * np.cos(3 * yy) + 0.2 * xx * yy
    b = rng.random((64, 64))
    imgs = [a, np.rot90(a), a[:, ::-1], np.rot90(a[::-1], 3), b]
    d = SPL.dihedral_hamming([phash_dihedral_hex(i) for i in imgs])
    np.testing.assert_array_equal(d, d.T)
    assert d[:4, :4].max() == 0  # rotacoes de 90 graus e espelhos da mesma imagem
    assert d[4, :4].min() > 12
