"""Divisao estratificada e agrupada por similaridade (RF-04, D-003, D-017).

Grupos = componentes conexas do grafo com aresta quando a distancia de Hamming entre
phashes e <= tau. A divisao usa StratifiedGroupKFold(20): dobras 0-13 treino,
14-16 validacao e 17-19 teste.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def hashes_to_bits(hashes: list[str]) -> np.ndarray:
    """Converte phashes hexadecimais (16 digitos) em matriz booleana (N, 64)."""
    ints = np.array([int(h, 16) for h in hashes], dtype=np.uint64)
    shifts = np.arange(63, -1, -1, dtype=np.uint64)
    return ((ints[:, None] >> shifts[None, :]) & np.uint64(1)).astype(bool)


def hamming_matrix(bits_a: np.ndarray, bits_b: np.ndarray | None = None) -> np.ndarray:
    """Distancias de Hamming entre todas as linhas de A e de B."""
    a = bits_a.astype(np.int32)
    b = a if bits_b is None else bits_b.astype(np.int32)
    return a @ (1 - b).T + (1 - a) @ b.T


def dihedral_hamming(variant_hashes: list[list[str]]) -> np.ndarray:
    """Distancia invariante a rotacoes de 90 graus e espelhos (D-018).

    variant_hashes[i] = 8 phashes da imagem i (indice 0 = original). d(i, j) = menor distancia
    entre uma versao de i e o original de j, simetrizada pelo minimo de d(i, j) e d(j, i).
    """
    base = hashes_to_bits([v[0] for v in variant_hashes])
    dist = None
    for k in range(len(variant_hashes[0])):
        dk = hamming_matrix(hashes_to_bits([v[k] for v in variant_hashes]), base)
        dist = dk if dist is None else np.minimum(dist, dk)
    return np.minimum(dist, dist.T)


def connected_components(adj: np.ndarray) -> np.ndarray:
    """Rotulo da componente conexa de cada no (union-find sobre a matriz de adjacencia)."""
    n = adj.shape[0]
    parent = np.arange(n)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    ii, jj = np.nonzero(np.triu(adj, k=1))
    for i, j in zip(ii, jj):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    roots = np.array([find(i) for i in range(n)])
    _, labels = np.unique(roots, return_inverse=True)
    return labels


def similarity_groups(dist: np.ndarray, tau: int) -> np.ndarray:
    """Grupos por similaridade: componentes do grafo dist <= tau."""
    return connected_components(dist <= tau)


def choose_tau(dist: np.ndarray, tau: int = 8, max_group_frac: float = 0.03) -> tuple[int, np.ndarray]:
    """Reduz tau ate o maior grupo ter no maximo max_group_frac das imagens (D-017)."""
    n = dist.shape[0]
    for t in range(tau, -1, -1):
        groups = similarity_groups(dist, t)
        if np.bincount(groups).max() <= max_group_frac * n:
            return t, groups
    return 0, similarity_groups(dist, 0)


def make_splits(y: np.ndarray, groups: np.ndarray, seed: int = 42, n_splits: int = 20, 
                train_folds=range(0, 14), val_folds=range(14, 17), test_folds=range(17, 20)) -> np.ndarray:
    """Divisão estratificada e agrupada com validação."""

    y = np.asarray(y)
    groups = np.asarray(groups)

    if y.ndim != 1 or groups.ndim != 1:
        raise ValueError("Vetores de entrada inválidos.")
    if len(y) != len(groups) or len(y) == 0:
        raise ValueError("Labels e grupos incompatíveis.")

    partitions = {"train": list(train_folds), "val": list(val_folds), "test": list(test_folds)}
    all_folds = [f for folds in partitions.values() for f in folds]

    if sorted(all_folds) != list(range(n_splits)):
        raise ValueError("As dobras devem ser atribuídas exatamente uma vez.")
    if len(np.unique(groups)) < n_splits:
        raise ValueError("Quantidade insuficiente de grupos.")

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold = np.full(len(y), -1)

    for k, (_, test_idx) in enumerate(sgkf.split(np.zeros(len(y)), y, groups)):
        fold[test_idx] = k

    out = np.full(len(y), "", dtype=object)

    for name, folds in partitions.items():
        out[np.isin(fold, folds)] = name
    if np.any(out == ""):
        raise RuntimeError("Existem imagens sem partição.")

    classes = set(np.unique(y))

    for name in partitions:
        idx = out == name

        if not idx.any():
            raise RuntimeError(f"Partição vazia: {name}")
        if set(np.unique(y[idx])) != classes:
            raise RuntimeError(f"Classes ausentes na partição {name}.")

    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = np.intersect1d(groups[out == a], groups[out == b])
        if overlap.size:
            raise RuntimeError(f"Grupos compartilhados entre {a} e {b}.")
    return out


def cv_splitter(n_splits: int = 5, seed: int = 42) -> StratifiedGroupKFold:
    """Validacao cruzada estratificada e agrupada usada na busca em grade."""
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def leakage_report(dist: np.ndarray, split: np.ndarray, groups: np.ndarray, bits: int = 10, tau: int | None = None) -> dict:
    """Auditoria de similaridade e vazamento entre partições."""

    split = np.asarray(split)
    groups = np.asarray(groups)
    dist = np.asarray(dist)

    n = len(split)

    if n == 0 or dist.shape != (n, n) or len(groups) != n:
        raise ValueError("Dimensões incompatíveis.")

    out = {}
    pairs = (("test", "train"), ("val", "train"), ("test", "val"))

    for a, b in pairs:

        ia = np.flatnonzero(split == a)
        ib = np.flatnonzero(split == b)

        if not len(ia) or not len(ib):
            raise ValueError(f"Partição vazia: {a} ou {b}")

        cross = dist[np.ix_(ia, ib)]
        mind = cross.min(axis=1)

        out[f"{a}_min_dist_to_{b}"] = mind.tolist()
        out[f"{a}_min_hamming_to_{b}"] = int(mind.min())
        out[f"{a}_median_hamming_to_{b}"] = float( np.median(mind))
        out[f"{a}_frac_within_{bits}_bits_to_{b}"] = float((mind <= bits).mean())
        out[f"{a}_{b}_identical_hash_pairs"] = int(np.count_nonzero(cross == 0))

        # Compatibilidade com relatórios anteriores
        if b == "train":
            out[f"{a}_frac_within_{bits}_bits"] = float((mind <= bits).mean()
                                                        )
        shared = np.intersect1d(groups[ia], groups[ib])

        out[f"{a}_{b}_shared_groups"] = shared.tolist()

        if tau is not None:
            out[f"{a}_{b}_pairs_within_tau"] = int(np.count_nonzero(cross <= tau))

    _, sizes = np.unique(groups, return_counts=True)

    values, counts = np.unique(sizes, return_counts=True)

    out["group_sizes_hist"] = {int(k): int(v) for k, v in zip(values, counts)}
    out["n_groups"] = int(len(sizes))
    out["largest_group"] = int(sizes.max())
    out["largest_group_frac"] = float(sizes.max() / n)
    out["min_cross_split_distance"] = (min_cross_split_distance(dist, split))
    out["group_leakage_detected"] = any(len(out[f"{a}_{b}_shared_groups"]) > 0 for a, b in pairs)

    if tau is not None:
        out["tau"] = int(tau)
        out["similarity_violation_detected"] = any(out[f"{a}_{b}_pairs_within_tau"] > 0 for a, b in pairs)

    return out


def min_cross_split_distance(dist: np.ndarray, split: np.ndarray) -> int:
    """Menor distancia de Hamming entre imagens de conjuntos diferentes."""
    split = np.asarray(split)
    best = 64
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        ia, ib = np.flatnonzero(split == a), np.flatnonzero(split == b)
        if len(ia) and len(ib):
            best = min(best, int(dist[np.ix_(ia, ib)].min()))
    return best