"""Textura (RF-09): GLCM (Haralick) e LBP uniforme com vizinhos interpolados (Ojala)."""
from __future__ import annotations

import numpy as np


def glcm(gray_q: np.ndarray, levels: int, distance: int, angle: float,
         mask: np.ndarray | None = None) -> np.ndarray:
    """Matriz de co-ocorrencia simetrica e normalizada.

    `gray_q` tem inteiros em [0, levels); `angle` em radianos; deslocamento
    (round(sin a * d), round(cos a * d)). Com mascara, so pares com os dois pixels dentro.
    """
    q = np.asarray(gray_q, dtype=np.int64)
    h, w = q.shape
    dr = int(round(np.sin(angle) * distance))
    dc = int(round(np.cos(angle) * distance))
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
    """Contraste, homogeneidade, energia (raiz da ASM) e correlacao de uma GLCM."""
    n = P.shape[0]
    i, j = np.indices((n, n), dtype=np.float64)
    diff2 = (i - j) ** 2
    mu_i, mu_j = (i * P).sum(), (j * P).sum()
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
        "correlation": corr,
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
    changes = (bits[:-1] != bits[1:]).sum(axis=0)
    ones = bits.sum(axis=0)
    return np.where(changes <= 2, ones, P + 1).astype(np.float64)


def lbp_histogram(lbp_img: np.ndarray, P: int, compact: bool = False,
                  mask: np.ndarray | None = None) -> np.ndarray:
    """Histograma normalizado do LBP uniforme (P + 2 bins).

    compact=True aplica D-014: para P = 16, agrupa as contagens de bits 1 em pares
    ({0,1}, ..., {14,15}) e mantem {16} e o bin nao uniforme (10 bins); P = 8 fica com 10.
    """
    vals = np.asarray(lbp_img).astype(np.int64)
    if mask is not None:
        vals = vals[np.asarray(mask, bool)]
    h = np.bincount(vals.ravel(), minlength=P + 2).astype(np.float64)
    s = h.sum()
    h = h / s if s > 0 else h
    if not compact or P + 2 <= 10:
        return h
    pairs = h[:P].reshape(-1, 2).sum(axis=1)
    return np.concatenate([pairs, h[P:P + 2]])
