"""Galerias antes/depois e figuras das transformacoes (G3, notebook 02 e dashboard)."""
from __future__ import annotations

import sys

import matplotlib

if "ipykernel" not in sys.modules:  # graficos inline nos notebooks; Agg em scripts
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import frequency as F  # noqa: E402
from . import preprocessing as P  # noqa: E402
from . import segmentation as S  # noqa: E402
from . import spatial as SP  # noqa: E402
from . import texture as T  # noqa: E402
from .evaluation import CLASS_NAMES_PT, SERIES, TEXT, _save  # noqa: E402


def naive_resize(img: np.ndarray, size: int) -> np.ndarray:
    """Reducao por amostragem simples (sem antialiasing), so para mostrar o aliasing."""
    h, w = img.shape[:2]
    rows = (np.arange(size) * h / size).astype(int)
    cols = (np.arange(size) * w / size).astype(int)
    return img[rows][:, cols]


def technique_outputs(img_rgb: np.ndarray, size: int = 64) -> dict[str, np.ndarray]:
    """Aplica cada tecnica manual a uma imagem e devolve as saidas para visualizacao."""
    crop = P.center_crop_square(img_rgb)
    sq, _ = P.derotate(crop)  # D-018
    area = np.clip(P.resize_image(sq, (size, size)), 0, 1)
    wb = P.gray_world(area)
    hsv = P.rgb_to_hsv(wb)
    gray = P.rgb_to_gray(wb)
    mag, _ = SP.sobel(gray)
    eq = hsv.copy()
    eq[..., 2] = SP.equalize_hist(hsv[..., 2])
    coefs = F.dct2_blocks(gray * 255 - 128)
    rec = {}
    for q in (10, 50):
        qq = F.quantize(coefs, F.JPEG_LUMA_TABLE, q)
        rec[q] = np.clip(F.idct2_blocks(F.dequantize(qq, F.JPEG_LUMA_TABLE, q)) + 128, 0, 255) / 255
    return {
        "original (corte central)": crop,
        "desrotacao (D-018)": np.clip(sq, 0, 1),
        "amostragem simples": np.clip(naive_resize(sq, size), 0, 1),
        "media por area (D-015)": area,
        "Gray World": wb,
        "saturacao S": hsv[..., 1],
        "valor V": hsv[..., 2],
        "gaussiano 5x5": np.clip(SP.gaussian_filter(wb, 5, 1.0), 0, 1),
        "mediana 3x3": SP.median_filter(wb, 3),
        "V equalizado": np.clip(P.hsv_to_rgb(eq), 0, 1),
        "Sobel |grad|": P.normalize01(mag),
        "bordas (Otsu)": mag >= S.otsu_threshold(mag),
        "mascara do coral": S.coral_mask(hsv, "V"),
        "LBP P=8 R=1": T.lbp(np.round(gray * 255), 8, 1) / 9.0,
        "log |DCT| 8x8": P.normalize01(np.log1p(np.abs(coefs)).transpose(0, 2, 1, 3).reshape(gray.shape)),
        "JPEG q=50": rec[50],
        "JPEG q=10": rec[10],
    }


def plot_technique_grid(images: list[np.ndarray], labels: list[str], techniques: list[str],
                        size: int = 64, path=None):
    """Linhas = imagens, colunas = tecnicas."""
    outs = [technique_outputs(im, size) for im in images]
    fig, axes = plt.subplots(len(images), len(techniques),
                             figsize=(1.25 * len(techniques), 1.35 * len(images)), squeeze=False)
    for r, (o, lab) in enumerate(zip(outs, labels)):
        for c, t in enumerate(techniques):
            ax = axes[r, c]
            img = o[t]
            ax.imshow(img, cmap=None if img.ndim == 3 else "gray", vmin=0, vmax=1)
            ax.axis("off")
            if r == 0:
                ax.set_title(t.replace(" (", "\n("), fontsize=6.5)
        axes[r, 0].text(-0.1, 0.5, CLASS_NAMES_PT.get(lab, lab), transform=axes[r, 0].transAxes,
                        rotation=90, va="center", ha="right", fontsize=7)
    _save(fig, path)
    return fig


def plot_before_after(images: list[np.ndarray], technique: str, size: int = 64, ncols: int = 10,
                      path=None, before: str = "media por area (D-015)"):
    """Galeria de 20 imagens: linha de cima antes (media por area), linha de baixo depois."""
    n = len(images)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(2 * nrows, ncols, figsize=(1.2 * ncols, 2.5 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for k, im in enumerate(images):
        o = technique_outputs(im, size)
        r, c = 2 * (k // ncols), k % ncols
        before_img = o[before]
        axes[r, c].imshow(before_img, cmap=None if before_img.ndim == 3 else "gray", vmin=0, vmax=1)
        after = o[technique]
        axes[r + 1, c].imshow(after, cmap=None if after.ndim == 3 else "gray", vmin=0, vmax=1)
    fig.suptitle(f"Antes (linhas impares) e depois (linhas pares): {technique}", fontsize=9)
    _save(fig, path)
    return fig


def plot_mean_dct_spectrum(grays_by_class: dict[str, list[np.ndarray]], path=None):
    """Espectro DCT médio por classe com escala compartilhada."""
    if not grays_by_class:
        raise ValueError("Nenhuma classe fornecida")

    spectra = {}
    for cls, grays in grays_by_class.items():
        if len(grays) == 0:
            raise ValueError(f"Classe sem imagens: {cls}")
        energy = np.mean([(F.dct2_blocks(g * 255 - 128) ** 2).mean(axis=(0, 1)) for g in grays], axis=0)
        spectra[cls] = np.log10(energy + 1e-9)

    vmin = min(float(s.min()) for s in spectra.values())
    vmax = max(float(s.max()) for s in spectra.values())

    fig, axes = plt.subplots(1, len(spectra), figsize=(3.0 * len(spectra), 2.8), squeeze=False)
    axes = axes.ravel()
    for ax, (cls, spectrum) in zip(axes, spectra.items()):
        im = ax.imshow(spectrum, cmap="Blues", vmin=vmin, vmax=vmax)
        ax.grid(False)
        ax.set_title(f"{CLASS_NAMES_PT.get(cls, cls)} (n={len(grays_by_class[cls])})")
        ax.set_xticks([])
        ax.set_yticks([])

    fig.colorbar(im, ax=axes.tolist(), fraction=0.046, label="log10 energia")
    fig.suptitle("Espectro DCT 8x8 médio por classe (canto superior esquerdo = DC)")
    _save(fig, path)
    return fig


def plot_class_histograms(channels_by_class: dict[str, np.ndarray], xlabel: str, bins: int = 32, path=None,
                          value_range=(0, 1)):
    """Histograma medio de um canal por classe (linhas finas, uma cor fixa por classe)."""
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    for i, (cls, vals) in enumerate(channels_by_class.items()):
        h, edges = np.histogram(vals, bins=bins, range=value_range, density=True)
        ax.plot((edges[:-1] + edges[1:]) / 2, h, color=SERIES[i], label=CLASS_NAMES_PT.get(cls, cls))
    ax.set_xlabel(xlabel)
    ax.set_ylabel("densidade")
    ax.legend()
    _save(fig, path)
    return fig


def plot_feature_boxplots(X: np.ndarray, y: np.ndarray, names: list[str], selected: list[str],
                          classes: list[str], path=None):
    """Boxplots de caracteristicas selecionadas por classe."""
    n = len(selected)
    ncols = min(4, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.4 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[n:]:
        ax.axis("off")
    for ax, feat in zip(axes, selected):
        j = names.index(feat)
        bp = ax.boxplot([X[y == c, j] for c in range(len(classes))], patch_artist=True, widths=0.55,
                        showfliers=False)
        for patch, col in zip(bp["boxes"], SERIES):
            patch.set_facecolor(col)
            patch.set_alpha(0.75)
        for med in bp["medians"]:
            med.set_color(TEXT)
        ax.set_xticks(range(1, len(classes) + 1), [CLASS_NAMES_PT.get(c, c)[:5] for c in classes], fontsize=7)
        ax.set_title(feat, fontsize=8)
    _save(fig, path)
    return fig