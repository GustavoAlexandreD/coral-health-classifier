"""Segmentacao (RF-18): limiar de Otsu, morfologia binaria e mascara do coral."""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def otsu_threshold(channel: np.ndarray, bins: int = 256) -> float:
    """Calcula o limiar de Otsu."""

    x = np.asarray(channel, dtype=np.float64).ravel()

    if x.size == 0:
        raise ValueError("Canal vazio.")

    if not np.isfinite(x).all():
        raise ValueError("Canal contém valores não finitos.")

    if bins < 2:
        raise ValueError("São necessários pelo menos dois bins.")

    lo, hi = x.min(), x.max()

    if hi - lo < 1e-12:
        return float(lo)

    counts, edges = np.histogram(x, bins=bins, range=(lo, hi))
    centers = (edges[:-1] + edges[1:]) / 2.0

    w1 = np.cumsum(counts)
    w2 = np.cumsum(counts[::-1])[::-1]

    with np.errstate(divide="ignore", invalid="ignore"):
        m1 = np.cumsum(counts * centers) / w1
        m2 = (np.cumsum((counts * centers)[::-1]) / w2[::-1])[::-1]

    between = (w1[:-1] * w2[1:] * (m1[:-1] - m2[1:]) ** 2)

    return float(edges[np.nanargmax(between) + 1])


def disk(radius: int) -> np.ndarray:
    """Elemento estruturante em forma de disco."""
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    return (x ** 2 + y ** 2) <= radius ** 2


def _morph(mask: np.ndarray, se: np.ndarray, erode_op: bool) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    se = np.asarray(se, dtype=bool)
    if mask.ndim != 2 or mask.size == 0:
        raise ValueError("Máscara inválida")
    if se.ndim != 2 or not se.any():
        raise ValueError("Elemento estruturante inválido")
    kh, kw = se.shape
    if kh % 2 == 0 or kw % 2 == 0:
        raise ValueError("O elemento estruturante deve possuir dimensões ímpares")
    padded = np.pad(mask, ((kh // 2, kh // 2), (kw // 2, kw // 2)), constant_values=erode_op)
    win = sliding_window_view(padded, (kh, kw))[:, :, se]
    return win.all(axis=-1) if erode_op else win.any(axis=-1)


def erode(mask: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Erosao binaria: pixel fica 1 se todo o elemento estruturante cabe no objeto."""
    return _morph(mask, se, True)


def dilate(mask: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Dilatacao binaria: pixel fica 1 se o elemento estruturante toca o objeto."""
    return _morph(mask, se, False)


def open_close(mask: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Abertura (remove ruido pequeno) seguida de fechamento (fecha furos pequenos)."""
    opened = dilate(erode(mask, se), se)
    return erode(dilate(opened, se), se)


def coral_mask(hsv: np.ndarray, channel: str = "V", se_size: int = 5, min_cover: float = 0.05, 
               max_cover: float = 0.95, return_info: bool = False, min_center_cover: float = 0.5):
    """Mascara do coral: Otsu no canal V ou S, lado que domina o centro, abertura e fechamento.
    
        As imagens do dataset sao recortes centrados no coral; por isso o lado do limiar
        que cobre a maior parte do quadrado central e tomado como coral. Se a mascara
        cobrir menos de `min_cover` ou mais de `max_cover`, usa a imagem inteira (fallback).
        """

    hsv = np.asarray(hsv)

    if hsv.ndim != 3 or hsv.shape[2] != 3 or hsv.size == 0:
        raise ValueError("Imagem HSV inválida.")

    channel = channel.upper()

    if channel not in ("V", "S"):
        raise ValueError("O canal deve ser V ou S.")

    if se_size < 1 or se_size % 2 == 0:
        raise ValueError("se_size deve ser positivo e ímpar.")

    if not 0 <= min_cover < max_cover <= 1:
        raise ValueError("Limites de cobertura inválidos.")

    if not 0 <= min_center_cover <= 1:
        raise ValueError("Cobertura central inválida.")

    ch = hsv[..., 2] if channel == "V" else hsv[..., 1]

    threshold = otsu_threshold(ch)
    fg = ch >= threshold
    h, w = fg.shape

    center_slice = (slice(h // 4, h - h // 4), slice(w // 4, w - w // 4))

    # Seleciona a classe predominante no centro
    if fg[center_slice].mean() < 0.5:
        fg = ~fg

    # Abertura e fechamento
    m = open_close(fg, disk(se_size // 2))

    # Avaliação da máscara
    cover = float(m.mean())
    center_cover = float(m[center_slice].mean())
    fallback = (cover < min_cover or cover > max_cover or center_cover < min_center_cover)

    if fallback:
        m = np.ones_like(m, dtype=bool)

    return (m, fallback, cover) if return_info else m