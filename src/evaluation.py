"""Avaliacao (RF-15, RF-16): metricas, bootstrap por grupo, matrizes de confusao e graficos."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

if "ipykernel" not in sys.modules:  # graficos inline nos notebooks; Agg em scripts
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

# Paleta categorica validada (slots 1-3 passam todos os pares em CVD) e tintas de texto.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e3e3e3"
CLASS_NAMES_PT = {"healthy": "saudavel", "bleached": "branqueado", "dead": "morto"}


def apply_style() -> None:
    """Estilo comum: marcas finas, eixos e grade recessivos, texto em tintas neutras."""
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "text.color": TEXT,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "axes.prop_cycle": matplotlib.cycler(color=SERIES), "lines.linewidth": 2,
        "legend.frameon": False,
    })


apply_style()


# ---------------------------------------------------------------- metricas


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: list[int],
                    class_names: list[str], groups: np.ndarray | None = None) -> dict:
    """Calcula métricas com ponderação opcional por grupo."""

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if len(y_true) != len(y_pred):
        raise ValueError("Dimensões incompatíveis.")

    if len(labels) != len(class_names):
        raise ValueError("Labels e nomes incompatíveis.")

    if len(y_true) == 0:
        raise ValueError("Conjunto de avaliação vazio.")

    weights = None

    if groups is not None:
        groups = np.asarray(groups)

        if len(groups) != len(y_true):
            raise ValueError("Quantidade de grupos incompatível.")

        _, inverse, counts = np.unique(
            groups,
            return_inverse=True,
            return_counts=True
        )

        weights = 1.0 / counts[inverse]

    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, sample_weight=weights, zero_division=0)

    out = {
        "accuracy": float(accuracy_score(y_true, y_pred, sample_weight=weights)),
        "precision_macro": float(p.mean()),
        "recall_macro": float(r.mean()),
        "f1_macro": float(f.mean())
    }

    for i, name in enumerate(class_names):
        out[f"precision_{name}"] = float(p[i])
        out[f"recall_{name}"] = float(r[i])
        out[f"f1_{name}"] = float(f[i])

        out[f"support_{name}"] = int((y_true == labels[i]).sum())

        if weights is not None:
            out[f"weighted_support_{name}"] = float(s[i])

    return out


def f1_macro(y_true: np.ndarray, y_pred: np.ndarray, labels: list[int]) -> float:
    """F1 macro (classes ausentes contam como 0)."""
    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


def group_bootstrap_indices(groups: np.ndarray, n_boot: int = 1000, seed: int = 42) -> list[np.ndarray]:
    """Reamostragens por grupo: sorteia grupos com reposicao e inclui todas as suas imagens."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(np.asarray(groups), return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.concatenate([[0], np.cumsum(np.bincount(inv, minlength=len(uniq)))])
    members = [order[bounds[g]:bounds[g + 1]] for g in range(len(uniq))]
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        out.append(np.concatenate([members[g] for g in pick]))
    return out


def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray, labels: list[int],
                 n_boot: int = 1000, seed: int = 42, alpha: float = 0.05) -> tuple[float, float, float]:
    """F1 macro com IC 95% por bootstrap por grupo."""
    point = f1_macro(y_true, y_pred, labels)
    vals = [f1_macro(y_true[i], y_pred[i], labels) for i in group_bootstrap_indices(groups, n_boot, seed)]
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi)


def paired_bootstrap_diff(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, groups: np.ndarray,
                          labels: list[int], n_boot: int = 1000, seed: int = 42,
                          alpha: float = 0.05) -> tuple[float, float, float]:
    """Diferenca F1(A) - F1(B) com IC 95% por bootstrap pareado por grupo (mesmos grupos)."""
    point = f1_macro(y_true, pred_a, labels) - f1_macro(y_true, pred_b, labels)
    diffs = [f1_macro(y_true[i], pred_a[i], labels) - f1_macro(y_true[i], pred_b[i], labels)
             for i in group_bootstrap_indices(groups, n_boot, seed)]
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(point), float(lo), float(hi)


def bootstrap_mean_ci(values: np.ndarray, groups: np.ndarray, n_boot: int = 1000, seed: int = 42,
                      alpha: float = 0.05) -> tuple[float, float, float]:
    """Media de um descritor com IC 95% por bootstrap por grupo (usada em H1 e H2)."""
    values = np.asarray(values, float)
    boots = [values[i].mean() for i in group_bootstrap_indices(groups, n_boot, seed)]
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(values.mean()), float(lo), float(hi)


def h3_outcome(lo: float, hi: float, margin: float = 0.05) -> str:
    """Desfecho de H3 pelo IC da diferenca (E4 - trivial): 'basta', 'nao basta' ou 'inconclusivo'."""
    if hi < margin:
        return "basta"
    if lo > 0:
        return "nao basta"
    return "inconclusivo"


def confusion(y_true: np.ndarray, y_pred: np.ndarray, labels: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Matriz de confusao absoluta e normalizada por linha."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    with np.errstate(invalid="ignore", divide="ignore"):
        cmn = np.nan_to_num(cm / cm.sum(axis=1, keepdims=True))
    return cm, cmn


def per_source_report(y_true: np.ndarray, y_pred: np.ndarray, sources: np.ndarray, labels: list[int],
                      class_names: list[str]) -> pd.DataFrame:
    """Recall por classe e acuracia em cada fonte (E9 iii)."""
    rows = []
    for src in sorted(set(sources)):
        m = sources == src
        row = {"source": src, "n": int(m.sum()), "accuracy": float((y_true[m] == y_pred[m]).mean())}
        for lab, name in zip(labels, class_names):
            mm = m & (y_true == lab)
            row[f"recall_{name}"] = float((y_pred[mm] == lab).mean()) if mm.any() else np.nan
            row[f"n_{name}"] = int(mm.sum())
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- graficos

def _save(fig, path: str | Path | None) -> None:
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        plt.close(fig)


def plot_confusion(cm: np.ndarray, class_names: list[str], title: str = "", normalized: bool = False,
                   path=None, ax=None):
    """Matriz de confusao em escala sequencial de um so matiz, com valores anotados."""
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(3.4, 3.0))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1 if normalized else max(cm.max(), 1))
    ax.grid(False)
    names = [CLASS_NAMES_PT.get(c, c) for c in class_names]
    ax.set_xticks(range(len(names)), names, rotation=30)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("previsto")
    ax.set_ylabel("real")
    thr = (1 if normalized else cm.max()) * 0.55
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            txt = f"{cm[i, j]:.2f}" if normalized else str(int(cm[i, j]))
            ax.text(j, i, txt, ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > thr else TEXT)
    ax.set_title(title)
    if own:
        _save(fig, path)
    return ax


def plot_experiment_bars(df: pd.DataFrame, path=None, title: str = "F1 macro por experimento"):
    """Barras de F1 macro no teste com IC 95% e a media da validacao cruzada como marcador."""
    fig, ax = plt.subplots(figsize=(max(5.5, 0.55 * len(df)), 3.2))
    x = np.arange(len(df))
    err = np.vstack([df["test_f1"] - df["test_ci_lo"], df["test_ci_hi"] - df["test_f1"]])
    ax.bar(x, df["test_f1"], width=0.6, color=SERIES[0], label="teste (IC 95%)", zorder=2)
    ax.errorbar(x, df["test_f1"], yerr=err, fmt="none", ecolor=TEXT, elinewidth=1, capsize=3, zorder=3)
    ax.scatter(x, df["cv_f1"], color=SERIES[1], s=36, zorder=4, label="validacao cruzada (media)",
               edgecolor="white", linewidth=1.5)
    ax.set_xticks(x, df["experiment"], rotation=45, ha="right")
    ax.set_ylim(0, 1.15)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_ylabel("F1 macro")
    ax.set_title(title)
    ax.legend(loc="upper left", ncol=2, frameon=False)
    _save(fig, path)
    return fig


def plot_k_curve(cv_results: pd.DataFrame, path=None, val_curve: pd.DataFrame | None = None, title: str = ""):
    """Curva F1 x k do KNN: uma linha por metrica (melhor ponderacao), validacao cruzada e validacao."""
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    for i, metric in enumerate(["euclidean", "manhattan", "cosine"]):
        sub = cv_results[cv_results["param_clf__metric"] == metric]
        if sub.empty:
            continue
        best = sub.groupby("param_clf__n_neighbors")["mean_test_score"].max()
        ax.plot(best.index.astype(int), best.values, marker="o", markersize=4, color=SERIES[i],
                label=f"{metric} (VC)")
    if val_curve is not None:
        ax.plot(val_curve["k"], val_curve["val_f1"], ls="--", color=TEXT2, marker="s", markersize=4,
                label="validacao (melhor config.)")
    ax.set_xlabel("k (vizinhos)")
    ax.set_ylabel("F1 macro")
    ax.set_title(title or "KNN: sensibilidade a k")
    ax.legend(loc="lower right", fontsize=8)
    _save(fig, path)
    return fig


def plot_c_gamma_heatmap(
    cv_results: pd.DataFrame,
    path=None,
    title: str = ""
):
    """Mapa de calor C x gamma (SVM RBF)."""

    required = {
        "param_clf__gamma",
        "param_clf__C",
        "mean_test_score"
    }

    # Verifica se as colunas necessárias existem
    missing = required - set(cv_results.columns)

    if missing:
        print(f"[AVISO] Heatmap SVM: colunas ausentes: {missing}")
        return None

    # Seleciona apenas as configurações com gamma
    sub = cv_results[
        cv_results["param_clf__gamma"].notna()
    ].copy()

    # Converte os hiperparâmetros
    sub["gamma"] = sub["param_clf__gamma"].astype(str)

    sub["C"] = pd.to_numeric(
        sub["param_clf__C"],
        errors="coerce"
    )

    sub["mean_test_score"] = pd.to_numeric(
        sub["mean_test_score"],
        errors="coerce"
    )

    # Remove resultados inválidos
    sub = sub.dropna(
        subset=["C", "mean_test_score"]
    )

    sub = sub[
        np.isfinite(sub["C"]) &
        np.isfinite(sub["mean_test_score"])
    ]

    if sub.empty:
        print("[AVISO] Heatmap SVM: nenhum resultado RBF válido.")
        return None

    # Melhor resultado para cada combinação C x gamma
    tab = (
        sub.groupby(["gamma", "C"])["mean_test_score"]
        .max()
        .unstack("C")
    )

    # Ordenação dinâmica dos valores de gamma
    def gamma_order(g):
        if g == "scale":
            return (0, 0)

        if g == "auto":
            return (1, 0)

        try:
            return (2, float(g))
        except ValueError:
            return (3, g)

    order = sorted(tab.index, key=gamma_order)

    tab = tab.loc[order]
    tab = tab.sort_index(axis=1)

    values = tab.to_numpy(dtype=float)

    # Evita operações sobre arrays vazios
    if values.size == 0 or not np.isfinite(values).any():
        print("[AVISO] Heatmap SVM: tabela vazia ou inválida.")
        return None

    vmin = np.nanmin(values)
    vmax = np.nanmax(values)

    fig, ax = plt.subplots(figsize=(4.2, 3.0))

    im = ax.imshow(
        values,
        cmap="Blues",
        vmin=vmin,
        vmax=vmax,
        aspect="auto"
    )

    ax.grid(False)

    ax.set_xticks(
        range(tab.shape[1]),
        [f"{c:g}" for c in tab.columns]
    )

    ax.set_yticks(
        range(tab.shape[0]),
        tab.index
    )

    ax.set_xlabel("C")
    ax.set_ylabel("gamma")

    vmid = (vmin + vmax) / 2

    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):

            v = values[i, j]

            if not np.isfinite(v):
                continue

            ax.text(
                j,
                i,
                f"{v:.3f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if v > vmid else TEXT
            )

    fig.colorbar(im, ax=ax, label="F1 macro (VC)")

    ax.set_title(title or "SVM RBF: C x gamma")

    _save(fig, path)

    return fig


def error_gallery(images: list[np.ndarray], true_names: list[str], pred_names: list[str],
                  confidences: list[float], path=None, ncols: int = 6, title: str = ""):
    """Galeria de imagens mal classificadas com classe real, prevista e confianca."""
    n = len(images)
    nrows = max(1, int(np.ceil(n / ncols)))
    fig, axes = plt.subplots(nrows, ncols, figsize=(1.7 * ncols, 1.95 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, img, t, p, c in zip(axes, images, true_names, pred_names, confidences):
        ax.imshow(np.clip(img, 0, 1))
        ax.set_title(f"real: {CLASS_NAMES_PT.get(t, t)}\nprev: {CLASS_NAMES_PT.get(p, p)} ({c:.2f})", fontsize=7)
    if title:
        fig.suptitle(title)
    _save(fig, path)
    return fig


def plot_recall_by_source(df: pd.DataFrame, path=None, title: str = ""):
    """Recall por fonte e classe (barras agrupadas, uma cor fixa por experimento)."""
    cells = df[["source", "label"]].drop_duplicates().to_numpy().tolist()
    exps = list(dict.fromkeys(df["experiment"]))
    x = np.arange(len(cells))
    w = 0.8 / len(exps)
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for i, e in enumerate(exps):
        sub = df[df["experiment"] == e].set_index(["source", "label"])
        vals = [sub.loc[tuple(c), "recall"] for c in cells]
        ax.bar(x + (i - (len(exps) - 1) / 2) * w, vals, width=w * 0.92, color=SERIES[i], label=e, zorder=2)
    ax.set_xticks(x, [s + "\n" + CLASS_NAMES_PT.get(c, c) for s, c in cells], fontsize=8)
    ax.set_ylim(0, 1.2)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_ylabel("recall (VC fora da dobra)")
    ax.legend(loc="upper left", ncol=len(exps), frameon=False)
    if title:
        ax.set_title(title)
    _save(fig, path)
    return fig


def plot_group_ablation(df: pd.DataFrame, path=None, title: str = "Ablacao por grupo (E5c)"):
    """Queda de F1 macro ao remover cada grupo (teste, com IC pareado)."""
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    y = np.arange(len(df))
    err = np.vstack([df["drop"] - df["drop_lo"], df["drop_hi"] - df["drop"]])
    ax.barh(y, df["drop"], height=0.55, color=SERIES[0], zorder=2, label="teste (IC 95% pareado)")
    ax.errorbar(df["drop"], y, xerr=err, fmt="none", ecolor=TEXT, elinewidth=1, capsize=3, zorder=3)
    ax.scatter(df["cv_drop"], y, color=SERIES[1], s=36, zorder=4, edgecolor="white", linewidth=1.5,
               label="validacao cruzada")
    ax.axvline(0, color=TEXT2, lw=1)
    ax.set_yticks(y, df["group"])
    ax.set_xlabel("queda de F1 macro em relacao ao vetor completo")
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    _save(fig, path)
    return fig