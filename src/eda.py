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
from .descriptors import percentiles, bleaching_ratio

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


def group_distribution_table(manifest: pd.DataFrame, group_col: str = "group_id") -> pd.DataFrame:
    """Compara a quantidade de imagens e grupos por classe e fonte."""

    required = {"label", "source_dataset", group_col}

    if not required.issubset(manifest.columns):
        missing = required - set(manifest.columns)
        raise ValueError(f"Colunas ausentes: {missing}")

    if manifest[group_col].isna().any():
        raise ValueError("Existem imagens sem grupo de similaridade.")

    table = (manifest.groupby(["label", "source_dataset"]).agg(n_images=(group_col, "size"), 
                                                               n_groups=(group_col, "nunique")).reset_index())

    table["images_per_group"] = (table["n_images"] / table["n_groups"])
    table["group_image_ratio"] = (table["n_groups"] / table["n_images"])

    return table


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


def plot_by_class_hist(manifest: pd.DataFrame, column: str, xlabel: str, path=None, bins: int = 30, 
                       source: str | None = None, normalize: bool = True):
    """Histogramas comparáveis por classe, com filtro opcional por fonte."""

    df = manifest.copy()

    if source is not None:
        df = df[df["source_dataset"] == source]

    df = df[np.isfinite(df[column])]

    if df.empty:
        raise ValueError("Não existem dados válidos para o histograma.")

    edges = np.histogram_bin_edges(df[column], bins=bins)

    fig, ax = plt.subplots(figsize=(4.6, 3.0))

    for i, cls in enumerate(CLASSES):
        vals = df.loc[df["label"] == cls, column].to_numpy()

        if vals.size == 0:
            continue

        weights = (np.full(vals.size, 1.0 / vals.size) if normalize else None)

        ax.hist(vals, bins=edges, weights=weights, histtype="step", linewidth=2, color=SERIES[i], 
                label=f"{CLASS_NAMES_PT[cls]} (n={len(vals)})"
    )

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Frequência relativa" if normalize else "Imagens")

    if source is not None:
        ax.set_title(f"Fonte: {source}")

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


def residual_leak_audit(signatures: np.ndarray, split: np.ndarray, groups: np.ndarray, batch_size: int = 64) -> dict:
    """Auditoria de vazamento residual com processamento em lotes."""

    signatures = np.asarray(signatures, dtype=np.float32)
    split = np.asarray(split)
    groups = np.asarray(groups)

    if not (len(signatures) == len(split) == len(groups)):
        raise ValueError("Entradas com dimensões incompatíveis.")

    if batch_size <= 0:
        raise ValueError("batch_size deve ser positivo.")

    tr = np.flatnonzero(split == "train")
    ev = np.flatnonzero(np.isin(split, ["val", "test"]))

    if tr.size == 0 or ev.size == 0:
        raise ValueError("Conjuntos de treino ou avaliação vazios.")

    train_signatures = signatures[tr]

    nn = np.empty(len(ev), dtype=np.int64)
    nd = np.empty(len(ev), dtype=np.float64)

    # Processamento das distâncias em lotes
    for start in range(0, len(ev), batch_size):
        end = min(start + batch_size, len(ev))

        batch = signatures[ev[start:end]]

        d = np.abs(
            batch[:, None, :] -
            train_signatures[None, :, :]
        ).sum(axis=-1)

        nearest = d.argmin(axis=1)

        nn[start:end] = tr[nearest]
        nd[start:end] = d.min(axis=1)

    # Distâncias internas dos grupos de treinamento
    within = []

    for k in np.unique(groups[tr]):
        idx = tr[groups[tr] == k]

        if len(idx) < 2:
            continue

        distances = []

        for i in range(len(idx) - 1):
            d = np.abs(
                signatures[idx[i]] -
                signatures[idx[i + 1:]]
            ).sum(axis=1)

            distances.extend(d.tolist())

        within.append(float(np.median(distances)))

    if within:
        p50 = float(np.median(within))
        p90 = float(np.percentile(within, 90))
        n_below = int((nd <= p90).sum())
    else:
        p50 = None
        p90 = None
        n_below = None

    return {
        "eval_idx": ev,
        "nn_idx": nn,
        "nn_dist": nd,
        "within_group_p50": p50,
        "within_group_p90": p90,
        "n_eval_below_p90": n_below,
        "n_eval": int(len(ev))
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


def color_correction_metrics(before: np.ndarray, after: np.ndarray) -> dict:
    """Compara descritores de cor antes e depois da correção."""

    result = {}

    for stage, rgb in (("before", before), ("after", after)):
        hsv = rgb_to_hsv(np.clip(rgb, 0, 1))

        s = hsv[..., 1]
        v = hsv[..., 2]

        result[f"mean_s_{stage}"] = float(s.mean())
        result[f"mean_v_{stage}"] = float(v.mean())

        result[f"bleaching_ratio_{stage}"] = bleaching_ratio(s, v)

        for name, channel in (("s", s), ("v", v)):
            values = percentiles(channel)

            for q, value in zip((10, 25, 50, 75, 90), values):
                result[f"{name}_p{q}_{stage}"] = float(value)

    result["delta_mean_s"] = (result["mean_s_after"] - result["mean_s_before"])
    result["delta_mean_v"] = (result["mean_v_after"] - result["mean_v_before"])

    result["delta_bleaching_ratio"] = (result["bleaching_ratio_after"] - result["bleaching_ratio_before"])

    return result


def save_table(df: pd.DataFrame, path: str | Path) -> None:
    """Grava tabela CSV."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=True if df.index.name or isinstance(df.index, pd.MultiIndex) else False)