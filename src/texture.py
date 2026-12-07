"""Textura (RF-09): GLCM (Haralick) e LBP uniforme com vizinhos interpolados (Ojala)."""
from __future__ import annotations

import numpy as np


def glcm(gray_q: np.ndarray, levels: int, distance: int, angle: float, mask: np.ndarray | None = None) -> np.ndarray:
    """Matriz de coocorrência simétrica e normalizada."""
    q = np.asarray(gray_q)
    q = q.astype(np.int64, copy=False)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != q.shape:
            raise ValueError("Dimensões da máscara incompatíveis")

    h, w = q.shape
    dr = int(round(np.sin(angle) * distance))
    dc = int(round(np.cos(angle) * distance))
    if abs(dr) >= h or abs(dc) >= w:
        return np.zeros((levels, levels), dtype=np.float64)

    r0, r1 = max(0, -dr), min(h, h - dr)
    c0, c1 = max(0, -dc), min(w, w - dc)
    a = q[r0:r1, c0:c1]
    b = q[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
    if mask is not None:
        m = mask[r0:r1, c0:c1] & mask[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
        a, b = a[m], b[m]

    p = np.bincount((a * levels + b).ravel(), minlength=levels * levels).reshape(levels, levels)
    p = (p + p.T).astype(np.float64)
    s = p.sum()
    return p / s if s > 0 else p


def glcm_props(P: np.ndarray) -> dict[str, float]:
    """Calcula as propriedades de uma GLCM."""

    P = np.asarray(P, dtype=np.float64)

    if (P.ndim != 2 or P.shape[0] != P.shape[1] or P.size == 0):
        raise ValueError("Matriz GLCM inválida.")
    if not np.isfinite(P).all() or np.any(P < 0):
        raise ValueError("GLCM contém valores inválidos.")

    total = P.sum()

    # Ausência de pares válidos
    if total == 0:
        return {"contrast": 0.0, "homogeneity": 0.0, "energy": 0.0, "correlation": 0.0}

    P = P / total
    n = P.shape[0]

    i, j = np.indices((n, n), dtype=np.float64)

    diff2 = (i - j) ** 2

    mu_i = (i * P).sum()
    mu_j = (j * P).sum()

    std_i = np.sqrt((P * (i - mu_i) ** 2).sum())
    std_j = np.sqrt((P * (j - mu_j) ** 2).sum())

    if std_i < 1e-15 or std_j < 1e-15:
        corr = 1.0
    else:
        corr = float((P * (i - mu_i) * (j - mu_j)).sum() / (std_i * std_j))

    return {
        "contrast": float((P * diff2).sum()),
        "homogeneity": float((P / (1.0 + diff2)).sum()),
        "energy": float(np.sqrt((P ** 2).sum())),
        "correlation": float(np.clip(corr, -1, 1))
    }


def lbp(gray: np.ndarray, P: int, R: float) -> np.ndarray:
    """LBP uniforme rotacao-invariante (valores 0..P+1), vizinhos interpolados bilinearmente.

    Vizinho p na posicao (-R sen(2 pi p / P), R cos(2 pi p / P)), arredondada em 5 casas;
    fora da imagem o valor e 0. Padroes com ate 2 transicoes recebem o numero de bits 1;
    os demais recebem P + 1.
    """
    img = np.asarray(gray, dtype=np.float64)
    h, w = img.shape
    k = np.arange(P, dtype=np.float64)
    rp = np.round(-R * np.sin(2 * np.pi * k / P), 5)
    cp = np.round(R * np.cos(2 * np.pi * k / P), 5)
    pad = int(np.ceil(R)) + 1
    padded = np.pad(img, pad, mode="constant", constant_values=0.0)
    rows = np.arange(h, dtype=np.float64)[:, None]
    cols = np.arange(w, dtype=np.float64)[None, :]
    bits = np.empty((P, h, w), dtype=bool)
    for p in range(P):
        r = rows + rp[p]
        c = cols + cp[p]
        minr, maxr = np.floor(r), np.ceil(r)
        minc, maxc = np.floor(c), np.ceil(c)
        dr, dc = r - minr, c - minc
        r_lo, r_hi = (minr + pad).astype(int), (maxr + pad).astype(int)
        c_lo, c_hi = (minc + pad).astype(int), (maxc + pad).astype(int)
        top = (1 - dc) * padded[r_lo, c_lo] + dc * padded[r_lo, c_hi]
        bottom = (1 - dc) * padded[r_hi, c_lo] + dc * padded[r_hi, c_hi]
        bits[p] = ((1 - dr) * top + dr * bottom) - img >= 0
    changes = (bits != np.roll(bits, -1, axis=0)).sum(axis=0)
    ones = bits.sum(axis=0)
    return np.where(changes <= 2, ones, P + 1).astype(np.float64)


def lbp_histogram(lbp_img: np.ndarray, P: int, compact: bool = False, mask: np.ndarray | None = None) -> np.ndarray:
    """Histograma normalizado do LBP uniforme."""
    vals = np.asarray(lbp_img)
    vals = vals.astype(np.int64)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != vals.shape:
            raise ValueError("Dimensões da máscara incompatíveis")
        vals = vals[mask]

    h = np.bincount(vals.ravel(), minlength=P + 2).astype(np.float64)
    s = h.sum()
    h = h / s if s > 0 else h
    if not compact or P + 2 <= 10:
        return h

    if P % 2 != 0:
        raise ValueError("A compactação exige um número par de vizinhos")
    pairs = h[:P].reshape(-1, 2).sum(axis=1)
    return np.concatenate([pairs, h[P:P + 2]])