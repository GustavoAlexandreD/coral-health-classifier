"""Transformacoes no dominio espacial (RF-06): convolucao, filtros, Sobel, equalizacao."""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

_PAD_MODES = {"zero": "constant", "reflect": "reflect", "edge": "edge"}


def _pad(img: np.ndarray, ph: int, pw: int, padding: str) -> np.ndarray:
    """Preenche bordas: zero, reflect (espelho sem repetir a borda) ou edge (replica)."""
    if padding not in _PAD_MODES:
        raise ValueError(f"padding invalido: {padding}")
    return np.pad(img, ((ph, ph), (pw, pw)), mode=_PAD_MODES[padding])


def convolve2d(img: np.ndarray, kernel: np.ndarray, padding: str = "reflect") -> np.ndarray:
    """Convolucao 2D verdadeira (kernel invertido), vetorizada por janelas deslizantes.

    Aceita imagem 2D ou 3D (convolui cada canal). Kernel de lados impares.
    """
    k = np.asarray(kernel, dtype=np.float64)
    if k.ndim != 2 or k.shape[0] % 2 == 0 or k.shape[1] % 2 == 0:
        raise ValueError("kernel deve ser 2D com lados impares")
    img = np.asarray(img, dtype=np.float64)
    if img.ndim == 3:
        return np.stack([convolve2d(img[..., c], k, padding) for c in range(img.shape[2])], axis=-1)
    kh, kw = k.shape
    padded = _pad(img, kh // 2, kw // 2, padding)
    windows = sliding_window_view(padded, (kh, kw))
    return np.tensordot(windows, k[::-1, ::-1], axes=((2, 3), (0, 1)))


def gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    if size <= 0 or size % 2 == 0:
        raise ValueError("O tamanho deve ser positivo e ímpar")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Sigma deve ser finito e positivo")
    x = np.arange(size, dtype=np.float64) - (size - 1) / 2.0
    g = np.exp(-0.5 * (x / sigma) ** 2)
    g /= g.sum()
    return np.outer(g, g)


def gaussian_filter(img: np.ndarray, size: int = 5, sigma: float = 1.0) -> np.ndarray:
    """Suavização gaussiana por convoluções separáveis."""

    if size < 1 or size % 2 == 0:
        raise ValueError("size deve ser positivo e ímpar.")

    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma deve ser positivo e finito.")

    x = np.arange(size, dtype=np.float64) - size // 2

    g = np.exp(-0.5 * (x / sigma) ** 2)
    g /= g.sum()

    # Convolução horizontal
    result = convolve2d(img, g.reshape(1, -1), padding="reflect")

    # Convolução vertical
    return convolve2d(result, g.reshape(-1, 1), padding="reflect")


def median_filter(img: np.ndarray, size: int = 3) -> np.ndarray:
    """Filtro da mediana com borda replicada."""

    if size < 1 or size % 2 == 0:
        raise ValueError("size deve ser positivo e ímpar.")
    arr = np.asarray(img)

    if arr.ndim not in (2, 3) or arr.size == 0:
        raise ValueError("Imagem inválida.")
    if arr.ndim == 3:
        return np.stack([median_filter(arr[..., c], size) for c in range(arr.shape[2])], axis=-1)
    r = size // 2

    padded = np.pad(arr, r, mode="edge")

    windows = sliding_window_view(padded, (size, size))
    med = np.median(windows, axis=(-2, -1))

    return med.astype(arr.dtype)


SOBEL_X = np.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
SOBEL_Y = SOBEL_X.T


def sobel_gradients(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gradientes (gx, gy) por correlacao com os kernels de Sobel.

    gx > 0 quando a intensidade cresce para a direita; gy > 0 quando cresce para baixo.
    """
    gx = convolve2d(gray, SOBEL_X[::-1, ::-1], padding="reflect")
    gy = convolve2d(gray, SOBEL_Y[::-1, ::-1], padding="reflect")
    return gx, gy


def sobel(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Magnitude e direcao (radianos, atan2(gy, gx)) do gradiente de Sobel."""
    gx, gy = sobel_gradients(gray)
    return np.hypot(gx, gy), np.arctan2(gy, gx)


def equalize_hist(channel: np.ndarray, levels: int = 256) -> np.ndarray:
    """Equalizacao de histograma por CDF (mesma regra do OpenCV).

    Canal float em [0, 1] e quantizado em `levels` niveis e devolvido em [0, 1];
    canal inteiro e devolvido no mesmo dtype.
    """
    arr = np.asarray(channel)
    is_float = arr.dtype.kind == "f"
    q = np.clip(np.round(arr * (levels - 1)), 0, levels - 1).astype(np.int64) if is_float else arr.astype(np.int64)
    hist = np.bincount(q.ravel(), minlength=levels)
    total = q.size
    i0 = int(np.flatnonzero(hist)[0])
    if hist[i0] == total:
        lut = np.arange(levels, dtype=np.float64)
    else:
        cdf = np.cumsum(hist)
        scale = (levels - 1) / (total - hist[i0])
        lut = np.clip(np.round((cdf - hist[i0]) * scale), 0, levels - 1)
    out = lut[q]
    return out / (levels - 1) if is_float else out.astype(arr.dtype)