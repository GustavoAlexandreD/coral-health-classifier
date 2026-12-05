"""Analise exploratoria (RF-03, T-04): resolucao, atalhos, blocagem JPEG e decisao do D-001.

Funcoes chamadas pelo notebook 01 e por scripts/run_eda.py (so NumPy, Pandas e Matplotlib).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

if "ipykernel" not in sys.modules:  # graficos inline nos notebooks; Agg em scripts
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .evaluation import CLASS_NAMES_PT, SERIES, TEXT2, _save  # noqa: E402
from .preprocessing import rgb_to_hsv  # noqa: E402

CLASSES = ["healthy", "bleached", "dead"]
SOURCES = ["BU", "BHD", "EILAT"]


def add_side(manifest: pd.DataFrame) -> pd.DataFrame:
    """Acrescenta s = min(largura, altura) (lado do quadrado apos o corte) e se e quadrada."""
    df = manifest.copy()
    df["side"] = np.minimum(df["width"], df["height"])
    df["is_square"] = df["width"] == df["height"]
    return df


def resolution_table(manifest: pd.DataFrame) -> pd.DataFrame:
    """Resumo de largura, altura e lado do quadrado por classe e fonte."""
    df = add_side(manifest)
    agg = df.groupby(["label", "source_dataset"]).agg(
        n=("image_id", "size"), width_min=("width", "min"), width_median=("width", "median"),
        width_max=("width", "max"), height_min=("height", "min"), height_median=("height", "median"),
        height_max=("height", "max"), side_min=("side", "min"), side_median=("side", "median"),
        side_max=("side", "max"), non_square=("is_square", lambda s: int((~s).sum())))
    return agg.reset_index()


def resize_direction_table(manifest: pd.DataFrame, size: int) -> pd.DataFrame:
    """Fracao de imagens ampliadas (s < size), mantidas e reduzidas por classe e por fonte."""
    df = add_side(manifest)
    rows = []
    for key in ("label", "source_dataset"):
        for val, sub in df.groupby(key):
            rows.append({"by": key, "value": val, "n": len(sub), "size": size,
                         "frac_upscaled": float((sub["side"] < size).mean()),
                         "frac_same": float((sub["side"] == size).mean()),
                         "frac_downscaled": float((sub["side"] > size).mean())})
    return pd.DataFrame(rows)


def decide_image_size(manifest: pd.DataFrame, default: int = 128, fallback: int = 64,
                      max_upscale_frac: float = 0.25) -> dict:
    """Regra do D-001: usa `fallback` se mais de 25% de alguma classe ou fonte seria ampliada."""
    tab = resize_direction_table(manifest, default)
    worst = tab.loc[tab["frac_upscaled"].idxmax()]
    size = fallback if worst["frac_upscaled"] > max_upscale_frac else default
    up_final = float((add_side(manifest)["side"] < size).mean())
    return {"chosen_size": int(size), "default": default, "fallback": fallback,
            "rule": f"> {max_upscale_frac:.0%} de alguma classe ou fonte com s < {default} -> {fallback}",
            "worst_group": f"{worst['by']}={worst['value']}", "worst_frac_upscaled": float(worst["frac_upscaled"]),
            "frac_upscaled_at_chosen": up_final, "table": tab.to_dict(orient="records")}


def blockiness(gray255: np.ndarray, block: int = 8) -> float:
    """Razao entre o gradiente medio nas fronteiras de bloco de 8 px e fora delas (JPEG)."""
    g = np.asarray(gray255, dtype=np.float64)
    dx = np.abs(np.diff(g, axis=1))
    dy = np.abs(np.diff(g, axis=0))
    bx = (np.arange(dx.shape[1]) + 1) % block == 0
    by = (np.arange(dy.shape[0]) + 1) % block == 0
    on = np.concatenate([dx[:, bx].ravel(), dy[by, :].ravel()])
    off = np.concatenate([dx[:, ~bx].ravel(), dy[~by, :].ravel()])
    if on.size == 0 or off.size == 0 or off.mean() < 1e-12:
        return 1.0
    return float(on.mean() / off.mean())


def crosstab_class_source(manifest: pd.DataFrame) -> pd.DataFrame:
    """Tabela cruzada classe x fonte."""
    return pd.crosstab(manifest["label"], manifest["source_dataset"], margins=True)


def crosstab_resolution(manifest: pd.DataFrame, bins=(0, 64, 96, 128, 160, 192, 256, np.inf)) -> pd.DataFrame:
    """Tabela cruzada classe x fonte x faixa do lado do quadrado."""
    df = add_side(manifest)
    df["side_bin"] = pd.cut(df["side"], bins=list(bins), right=False)
    return pd.crosstab([df["label"], df["source_dataset"]], df["side_bin"])


def plot_examples(images_by_class: dict[str, list[np.ndarray]], path=None, title: str = ""):
    """Grade de exemplos por classe (linhas = classes)."""
    ncols = max(len(v) for v in images_by_class.values())
    fig, axes = plt.subplots(len(images_by_class), ncols, figsize=(1.5 * ncols, 1.6 * len(images_by_class)))
    axes = np.atleast_2d(axes)
    for r, (cls, imgs) in enumerate(images_by_class.items()):
        for c in range(ncols):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(imgs):
                ax.imshow(imgs[c])
        axes[r, 0].set_title(CLASS_NAMES_PT.get(cls, cls), loc="left", fontsize=9)
    if title:
        fig.suptitle(title)
    _save(fig, path)
    return fig


def plot_by_class_hist(manifest: pd.DataFrame, column: str, xlabel: str, path=None, bins: int = 30):
    """Histogramas sobrepostos de uma coluna por classe, utilizando os mesmos intervalos."""
    fig, ax = plt.subplots(figsize=(4.6, 3.0))

    # ALTERAÇÃO 2.3: intervalos compartilhados
    edges = np.histogram_bin_edges(manifest[column].dropna(), bins=bins)

    for i, cls in enumerate(CLASSES):
        vals = manifest.loc[manifest["label"] == cls, column].dropna()
        ax.hist(vals, bins=edges, histtype="step", linewidth=2, color=SERIES[i], label=CLASS_NAMES_PT[cls])

    ax.set_xlabel(xlabel)
    ax.set_ylabel("imagens")
    ax.legend()
    _save(fig, path)
    return fig


def plot_resolution_by_source(manifest: pd.DataFrame, path=None):
    """Dispersao largura x altura nativas, cor por fonte."""
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    for i, src in enumerate(SOURCES):
        sub = manifest[manifest["source_dataset"] == src]
        ax.scatter(sub["width"], sub["height"], s=10, color=SERIES[i], alpha=0.6, label=f"{src} (n={len(sub)})",
                   edgecolor="none")
    ax.set_xlabel("largura nativa (px)")
    ax.set_ylabel("altura nativa (px)")
    ax.legend()
    _save(fig, path)
    return fig


def plot_blockiness(df: pd.DataFrame, path=None):
    """Distribuicao da razao de blocagem 8x8 por fonte (boxplot)."""
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    data = [df.loc[df["source_dataset"] == s, "blockiness"].to_numpy() for s in SOURCES]
    bp = ax.boxplot(data, patch_artist=True, widths=0.5, showfliers=False)
    ax.set_xticks(range(1, len(SOURCES) + 1), SOURCES)
    for patch, col in zip(bp["boxes"], SERIES):
        patch.set_facecolor(col)
        patch.set_alpha(0.7)
    for med in bp["medians"]:
        med.set_color("#191919")
    ax.axhline(1.0, color=TEXT2, lw=1, ls="--")
    ax.set_ylabel("gradiente na fronteira / fora (8 px)")
    ax.set_title("Blocagem JPEG por fonte")
    _save(fig, path)
    return fig


def plot_min_distance_hist(min_dist: np.ndarray, tau: int, near: int, path=None):
    """Histograma da menor distancia de phash de cada imagem a qualquer outra."""
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.hist(min_dist, bins=np.arange(0, min_dist.max() + 2) - 0.5, color=SERIES[0])
    ax.axvline(tau + 0.5, color=SERIES[1], lw=2, label=f"tau = {tau}")
    ax.axvline(near + 0.5, color=SERIES[2], lw=2, ls="--", label=f"quase-duplicata <= {near}")
    ax.set_xlabel("menor distancia de Hamming (phash)")
    ax.set_ylabel("imagens")
    ax.legend()
    _save(fig, path)
    return fig


def plot_group_sizes(groups: np.ndarray, path=None):
    """Distribuicao do tamanho dos grupos de similaridade."""
    sizes = np.bincount(groups)
    vals, counts = np.unique(sizes, return_counts=True)
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.bar(vals, counts, color=SERIES[0], width=0.7)
    ax.set_yscale("log")
    ax.set_xlabel("tamanho do grupo (imagens)")
    ax.set_ylabel("numero de grupos (log)")
    _save(fig, path)
    return fig


def plot_distance_to_train(report: dict, bits: int, path=None):
    """Histograma da menor distancia de phash do teste e da validacao ao treino."""
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    all_v = report["test_min_dist_to_train"] + report["val_min_dist_to_train"]
    edges = np.arange(0, max(all_v) + 2) - 0.5
    ax.hist(report["test_min_dist_to_train"], bins=edges, histtype="step", lw=2, color=SERIES[0], label="teste")
    ax.hist(report["val_min_dist_to_train"], bins=edges, histtype="step", lw=2, color=SERIES[1], label="validacao")
    ax.axvline(bits + 0.5, color=TEXT2, ls="--", lw=1, label=f"{bits} bits")
    ax.set_xlabel("menor distancia de phash ao treino")
    ax.set_ylabel("imagens")
    ax.legend()
    _save(fig, path)
    return fig


def plot_pair_distance_hist(counts: np.ndarray, tau: int, path=None, max_bits: int = 24):
    """Numero de pares de imagens por distancia D-018 (escala log): o vale separa copias de cenas distintas."""
    counts = np.asarray(counts)[:max_bits + 1]
    x = np.arange(len(counts))
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    ax.bar(x[counts > 0], counts[counts > 0], color=SERIES[0], width=1.4)
    ax.axvline(tau + 1, color=SERIES[1], lw=2, label=f"tau = {tau}")
    ax.set_yscale("log")
    ax.set_xlabel("distancia de Hamming (imagem canonica, min. diedral)")
    ax.set_ylabel("pares de imagens (log)")
    ax.legend()
    _save(fig, path)
    return fig


def plot_augmentation_examples(items: list[tuple[np.ndarray, np.ndarray, str]], path=None):
    """Pares antes/depois da desrotacao (D-018): linha de cima original, de baixo canonica."""
    n = len(items)
    fig, axes = plt.subplots(2, n, figsize=(1.55 * n, 3.4))
    axes = np.atleast_2d(axes).reshape(2, n)
    for c, (before, after, title) in enumerate(items):
        axes[0, c].imshow(np.clip(before, 0, 1))
        axes[1, c].imshow(np.clip(after, 0, 1))
        axes[0, c].set_title(title, fontsize=6.5)
        axes[0, c].axis("off")
        axes[1, c].axis("off")
    axes[0, 0].text(-0.08, 0.5, "original", transform=axes[0, 0].transAxes, rotation=90, va="center",
                    ha="right", fontsize=7)
    axes[1, 0].text(-0.08, 0.5, "canonica", transform=axes[1, 0].transAxes, rotation=90, va="center",
                    ha="right", fontsize=7)
    _save(fig, path)
    return fig


def color_signature(rgb: np.ndarray) -> np.ndarray:
    """Assinatura de cor invariante a rotacao: histograma conjunto H x V (12 x 8) + S (8), normalizado."""
    hsv = rgb_to_hsv(np.clip(rgb, 0, 1))
    hi = np.minimum((hsv[..., 0] / 360.0 * 12).astype(int), 11)
    vi = np.minimum((hsv[..., 2] * 8).astype(int), 7)
    si = np.minimum((hsv[..., 1] * 8).astype(int), 7)
    v = np.concatenate([np.bincount((hi * 8 + vi).ravel(), minlength=96), np.bincount(si.ravel(), minlength=8)])
    return v / v.sum()


def residual_leak_audit(signatures: np.ndarray, split: np.ndarray, groups: np.ndarray) -> dict:
    """Auditoria de vazamento utilizando a distância L1 entre assinaturas de cor."""
    split = np.asarray(split)
    groups = np.asarray(groups)

    tr = np.flatnonzero(split == "train")
    ev = np.flatnonzero(split != "train")

    # ALTERAÇÃO 2.1: redução do consumo de memória
    nn = np.empty(len(ev), dtype=np.int64)
    nd = np.empty(len(ev), dtype=np.float64)
    train_signatures = signatures[tr]

    for i, idx in enumerate(ev):
        distances = np.abs(train_signatures - signatures[idx]).sum(axis=1)
        nearest = distances.argmin()
        nn[i] = tr[nearest]
        nd[i] = distances[nearest]

    # Distâncias entre imagens do mesmo grupo
    within = []
    for k in np.unique(groups):
        idx = np.flatnonzero(groups == k)
        if len(idx) > 1:
            within.append(float(np.abs(signatures[idx[0]] - signatures[idx[1]]).sum()))

    # ALTERAÇÃO 2.2: tratamento de grupos vazios
    if within:
        thr = float(np.percentile(within, 90))
        median = float(np.median(within))
        n_below = int((nd <= thr).sum())
    else:
        thr = None
        median = None
        n_below = None

    return {
        "eval_idx": ev,
        "nn_idx": nn,
        "nn_dist": nd,
        "within_group_p50": median,
        "within_group_p90": thr,
        "n_eval_below_p90": n_below,
        "n_eval": int(len(ev)),
    }


def plot_residual_pairs(thumbs: list[np.ndarray], manifest: pd.DataFrame, audit: dict, k: int = 16, path=None):
    """Os k pares avaliacao -> treino mais proximos pela assinatura de cor (inspecao visual)."""
    order = np.argsort(audit["nn_dist"])[:k]
    ncols = 8
    nrows = int(np.ceil(2 * len(order) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(1.5 * ncols, 1.7 * nrows))
    axes = np.atleast_2d(axes)
    for ax in axes.ravel():
        ax.axis("off")
    for r, o in enumerate(order):
        i, j = audit["eval_idx"][o], audit["nn_idx"][o]
        a, b = axes.ravel()[2 * r], axes.ravel()[2 * r + 1]
        a.imshow(thumbs[i])
        b.imshow(thumbs[j])
        a.set_title(f"{manifest['split'].iat[i]} {CLASS_NAMES_PT.get(manifest['label'].iat[i], '')[:5]} "
                    f"{manifest['source_dataset'].iat[i]}", fontsize=6)
        b.set_title(f"treino {CLASS_NAMES_PT.get(manifest['label'].iat[j], '')[:5]} "
                    f"{manifest['source_dataset'].iat[j]} L1={audit['nn_dist'][o]:.2f}", fontsize=6)
    _save(fig, path)
    return fig


def save_table(df: pd.DataFrame, path: str | Path) -> None:
    """Grava tabela CSV."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=True if df.index.name or isinstance(df.index, pd.MultiIndex) else False)