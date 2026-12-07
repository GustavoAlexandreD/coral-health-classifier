"""Estatistica e informacao (RF-08): histogramas, entropia, momentos e momentos circulares."""
from __future__ import annotations

import numpy as np


def histogram(channel: np.ndarray, bins: int, value_range: tuple[float, float],
              weights: np.ndarray | None = None) -> np.ndarray:
    """Histograma normalizado (soma 1); o limite superior cai no ultimo bin.

    Com pesos todos nulos devolve um vetor de zeros.
    """
    lo, hi = value_range
    x = np.asarray(channel, dtype=np.float64).ravel()
    idx = np.clip(np.floor((x - lo) / (hi - lo) * bins).astype(np.int64), 0, bins - 1)
    w = None if weights is None else np.asarray(weights, dtype=np.float64).ravel()
    h = np.bincount(idx, weights=w, minlength=bins).astype(np.float64)
    s = h.sum()
    return h / s if s > 0 else h


def entropy_from_probs(p: np.ndarray) -> float:
    """Entropia de Shannon em bits de uma distribuicao (ignora zeros)."""
    p = np.asarray(p, dtype=np.float64)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def shannon_entropy(channel: np.ndarray, bins: int = 256,
                    value_range: tuple[float, float] = (0.0, 1.0)) -> float:
    """Entropia de Shannon (base 2) do histograma do canal."""
    return entropy_from_probs(histogram(channel, bins, value_range))


def block_view(x: np.ndarray, block: int) -> np.ndarray:
    """Reorganiza um array 2D em blocos nao sobrepostos (nby, nbx, block*block)."""
    h, w = x.shape
    x = x[: h - h % block, : w - w % block]
    nby, nbx = x.shape[0] // block, x.shape[1] // block
    return x.reshape(nby, block, nbx, block).transpose(0, 2, 1, 3).reshape(nby, nbx, block * block)


def block_coverage(mask: np.ndarray, block: int) -> np.ndarray:
    """Fracao de pixels da mascara em cada bloco (nby, nbx)."""
    return block_view(np.asarray(mask, dtype=np.float64), block).mean(axis=-1)


def local_entropy(gray: np.ndarray, block: int = 16) -> np.ndarray:
    """Entropia (bits) de cada bloco nao sobreposto do cinza quantizado em 256 niveis."""
    q = np.clip(np.floor(np.asarray(gray, float) * 255.0), 0, 255).astype(np.int64)
    blocks = block_view(q, block)
    nby, nbx, n = blocks.shape
    flat = blocks.reshape(nby * nbx, n) + (np.arange(nby * nbx) * 256)[:, None]
    counts = np.bincount(flat.ravel(), minlength=nby * nbx * 256).reshape(nby * nbx, 256)
    p = counts / n
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.where(p > 0, p * np.log2(p), 0.0).sum(axis=1)
    return ent.reshape(nby, nbx)


def moments(channel: np.ndarray) -> tuple[float, float, float, float]:
    """Media, desvio, assimetria e curtose (excesso), todos populacionais.

    Canal constante: assimetria e curtose valem 0 (sem NaN).
    """
    x = np.asarray(channel, dtype=np.float64).ravel()
    mean = x.mean()
    d = x - mean
    var = (d ** 2).mean()
    std = np.sqrt(var)
    if std < 1e-12:
        return float(mean), float(std), 0.0, 0.0
    skew = (d ** 3).mean() / std ** 3
    kurt = (d ** 4).mean() / var ** 2 - 3.0
    return float(mean), float(std), float(skew), float(kurt)

def percentiles(channel: np.ndarray, quantiles: tuple[float, ...] = (10, 25, 50, 75, 90)) -> np.ndarray:
    """Calcula os percentis da distribuição de um canal."""
    x = np.asarray(channel, dtype=np.float64).ravel()

    if x.size == 0:
        return np.zeros(len(quantiles), dtype=np.float64)

    return np.percentile(x, quantiles)


def circular_moments(h_deg: np.ndarray, weights: np.ndarray | None = None) -> tuple[float, float, float]:
    """Componentes C e S da media circular do matiz e desvio circular sqrt(-2 ln R).

    Pesos (por exemplo a saturacao) ponderam cada angulo; soma de pesos nula devolve zeros.
    """
    theta = np.deg2rad(np.asarray(h_deg, dtype=np.float64).ravel())
    w = np.ones_like(theta) if weights is None else np.asarray(weights, dtype=np.float64).ravel()
    sw = w.sum()
    if sw <= 0:
        return 0.0, 0.0, 0.0
    c = float((w * np.cos(theta)).sum() / sw)
    s = float((w * np.sin(theta)).sum() / sw)
    r = max(np.hypot(c, s), 1e-8)
    return c, s, float(np.sqrt(-2.0 * np.log(min(r, 1.0))))


def bleaching_ratio(saturation: np.ndarray, value: np.ndarray, s_threshold: float = 0.25, v_threshold: float = 0.75) -> float:
    """Proporção de pixels com baixa saturação e alto brilho."""
    s = np.asarray(saturation, dtype=np.float64)
    v = np.asarray(value, dtype=np.float64)

    if s.shape != v.shape:
        raise ValueError("Os canais devem possuir as mesmas dimensões.")

    if s.size == 0:
        return 0.0

    if not (0 <= s_threshold <= 1 and 0 <= v_threshold <= 1):
        raise ValueError("Os limiares devem estar entre 0 e 1.")

    mask = (s <= s_threshold) & (v >= v_threshold)

    return float(mask.mean())
