"""Comando unico dos experimentos (RF-17, RF-22, secao 10): E0-E9, E5c, hipoteses H1-H4.

Uso:
    python scripts/run_experiments.py              # execucao completa
    python scripts/run_experiments.py --minimal    # minimo viavel (secao 13)
    python scripts/run_experiments.py --n-jobs 4

Protocolo (secao 9.3): grade com validacao cruzada estratificada e agrupada (5 dobras)
no treino, selecao por F1 macro; validacao (15%) so para conferencia e curvas; teste
uma unica vez por configuracao final, treinando em treino + validacao; IC 95% por
bootstrap por grupo. Saidas em experiments/results, experiments/figures e
experiments/final_model.joblib.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import warnings  # noqa: E402

# SVC(probability=True) esta depreciado no sklearn 1.9 mas segue valido ate 1.11 (versao fixada em requirements)
warnings.filterwarnings("ignore", message="The `probability` parameter was deprecated", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import evaluation as EV  # noqa: E402
from src import features as FT  # noqa: E402
from src import models as MD  # noqa: E402
from src.io_utils import load_config, read_image, save_json  # noqa: E402
from src.preprocessing import center_crop_square  # noqa: E402

DESCRIPTIONS = {
    "E0": "Pixels crus RGB 32x32 (sem Gray World)",
    "E1": "Cor (HSV)", "E2": "Cor + estatistica + entropia", "E3": "E2 + textura",
    "E4": "E3 + frequencia", "E5a": "E4 + bordas (todas, sem mascara)", "E5b": "E5a + mascara do coral",
    "E6": "Melhor entre E5a/E5b sem Gray World", "E8a": "Melhor entrada + gaussiano",
    "E8b": "Melhor entrada + mediana", "E8c": "Melhor entrada + equalizacao de V",
    "E9i": "Trivial: fonte, largura, altura, brilho",
    "E10": "Melhor entrada sem desrotacao (D-018)", "E10-E0": "Pixels crus sem desrotacao (D-018)",
}


class Runner:
    """Executa experimentos com o mesmo protocolo e acumula resultados."""

    def __init__(self, cfg: dict, n_jobs: int):
        self.cfg, self.n_jobs = cfg, n_jobs
        self.seed = cfg["seed"]
        self.classes = cfg["labels"]["classes"]
        self.labels = list(range(len(self.classes)))
        self.m = pd.read_csv(ROOT / cfg["dataset"]["manifest"])
        self.y = self.m["label"].map({c: i for i, c in enumerate(self.classes)}).to_numpy()
        self.groups = self.m["source_group"].to_numpy()
        self.sources = self.m["source_dataset"].to_numpy()
        split = self.m["split"].to_numpy()
        self.tr, self.va, self.te = (np.flatnonzero(split == s) for s in ("train", "val", "test"))
        self.trva = np.concatenate([self.tr, self.va])
        self.res_dir = ROOT / cfg["paths"]["results"]
        self.fig_dir = ROOT / cfg["paths"]["figures"]
        self.res_dir.mkdir(parents=True, exist_ok=True)
        self.fig_dir.mkdir(parents=True, exist_ok=True)
        self.rows: list[dict] = []
        self.preds: dict[str, np.ndarray] = {}
        self.probas: dict[str, np.ndarray] = {}
        self.models: dict = {}
        self.searches: dict = {}
        self.specs: dict = {}
        self.n_boot = cfg["bootstrap"]["n"]

    # ------------------------------------------------------------ dados
    def X(self, groups: list[str] | None = None, **flags) -> np.ndarray:
        """Matriz de caracteristicas (cache) restrita aos grupos pedidos."""
        X = FT.extract_dataset(self.m, self.cfg, self.cfg["paths"]["cache"], n_jobs=1, verbose=False, **flags)
        return X if groups is None else X[:, FT.columns_for(groups, self.cfg)]

    def X_raw(self) -> np.ndarray:
        return FT.extract_dataset(self.m, self.cfg, self.cfg["paths"]["cache"], kind="raw", verbose=False,
                                  size=self.cfg["baseline_size"])

    # ------------------------------------------------------------ protocolo
    def run(self, exp: str, X: np.ndarray, description: str = "", selection: bool = True,
            use_pca: bool = False, families=("knn", "svm"), spec: dict | None = None) -> dict:
        t0 = time.time()
        tr, va, te = self.tr, self.va, self.te
        searches = {f: MD.grid_search(X[tr], self.y[tr], self.groups[tr], f, seed=self.seed,
                                      n_folds=self.cfg["cv"]["n_splits"], selection=selection,
                                      use_pca=use_pca, cfg=self.cfg, n_jobs=self.n_jobs) for f in families}
        fam, gs = MD.select_best(searches)
        best = gs.best_estimator_
        val_pred = best.predict(X[va])
        final = MD.fit_final(best, X[self.trva], self.y[self.trva], seed=self.seed)
        pred = final.predict(X[te])
        proba = final.predict_proba(X[te])
        f1, lo, hi = EV.bootstrap_ci(self.y[te], pred, self.groups[te], self.labels, self.n_boot, self.seed)
        met = EV.compute_metrics(self.y[te], pred, self.labels, self.classes)
        params = MD.describe_params(best)
        cv_std = float(gs.cv_results_["std_test_score"][gs.best_index_])
        for f, s in searches.items():
            df = pd.DataFrame(s.cv_results_)
            df["param_clf"] = df["param_clf"].astype(str)
            df.drop(columns=[c for c in df.columns if c == "params"]).to_csv(
                self.res_dir / f"cv_{exp}_{f}.csv", index=False)
        np.savez(self.res_dir / f"preds_{exp}_{params['model']}.npz", y_true=self.y[te], y_pred=pred, proba=proba,
                 index=te, source_group=self.groups[te], image_id=self.m["image_id"].to_numpy()[te])
        row = {"experiment": exp, "description": description or DESCRIPTIONS.get(exp, ""),
               "n_features": int(X.shape[1]), "best_model": params["model"],
               "params": json.dumps({k: v for k, v in params.items() if k != "model"}, default=str),
               "cv_f1": float(gs.best_score_), "cv_std": cv_std,
               **{f"cv_{f}": float(s.best_score_) for f, s in searches.items()},
               "val_f1": EV.f1_macro(self.y[va], val_pred, self.labels),
               "test_f1": f1, "test_ci_lo": lo, "test_ci_hi": hi, "test_acc": met["accuracy"],
               **{f"test_f1_{c}": met[f"f1_{c}"] for c in self.classes},
               **{f"test_recall_{c}": met[f"recall_{c}"] for c in self.classes},
               "seconds": round(time.time() - t0, 1)}
        self.rows.append(row)
        self.preds[exp], self.probas[exp], self.models[exp], self.searches[exp] = pred, proba, final, searches
        self.specs[exp] = spec or {}
        self.save_table()
        print(f"{exp:10s} {row['best_model']:10s} CV={row['cv_f1']:.3f} val={row['val_f1']:.3f} "
              f"teste={f1:.3f} [{lo:.3f}, {hi:.3f}] ({row['seconds']} s)")
        return row

    def row(self, exp: str) -> dict:
        return next(r for r in self.rows if r["experiment"] == exp)

    def diff(self, a: str, b: str) -> tuple[float, float, float]:
        """F1(a) - F1(b) no teste, IC 95% por bootstrap pareado por grupo."""
        return EV.paired_bootstrap_diff(self.y[self.te], self.preds[a], self.preds[b], self.groups[self.te],
                                        self.labels, self.n_boot, self.seed)

    def save_table(self) -> None:
        pd.DataFrame(self.rows).to_csv(self.res_dir / "results.csv", index=False)


# ---------------------------------------------------------------- hipoteses

def group_boot_diff(values: np.ndarray, is_a: np.ndarray, is_b: np.ndarray, groups: np.ndarray,
                    n_boot: int, seed: int) -> tuple[float, float, float]:
    """media(A) - media(B) com IC 95% por bootstrap por grupo."""
    point = values[is_a].mean() - values[is_b].mean()
    diffs = []
    for idx in EV.group_bootstrap_indices(groups, n_boot, seed):
        a, b = values[idx][is_a[idx]], values[idx][is_b[idx]]
        if len(a) and len(b):
            diffs.append(a.mean() - b.mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def class_means_table(R: Runner, X: np.ndarray, names: list[str], idx: np.ndarray) -> pd.DataFrame:
    """Media e IC 95% (bootstrap por grupo) de descritores por classe em um subconjunto."""
    rows = []
    for j, n in enumerate(names):
        for ci, c in enumerate(R.classes):
            sel = idx[R.y[idx] == ci]
            mean, lo, hi = EV.bootstrap_mean_ci(X[sel, j], R.groups[sel], R.n_boot, R.seed)
            rows.append({"feature": n, "class": c, "n": len(sel), "mean": mean, "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


def hypothesis_h1(R: Runner) -> dict:
    """H1: mortos tem mais energia relativa na banda baixa (treino; todas as fontes e so BHD)."""
    names = ["dct_low", "dct_mid", "dct_high"]
    allnames = FT.feature_names(R.cfg)
    X = R.X()[:, [allnames.index(n) for n in names]]
    out = {}
    for scope, idx in (("treino", R.tr), ("treino_BHD", R.tr[R.sources[R.tr] == "BHD"])):
        tab = class_means_table(R, X, names, idx)
        tab.to_csv(R.res_dir / f"h1_band_energy_{scope}.csv", index=False)
        low = X[idx, 0]
        yy, gg = R.y[idx], R.groups[idx]
        d = {c: group_boot_diff(low, yy == 2, yy == ci, gg, R.n_boot, R.seed)
             for ci, c in enumerate(R.classes) if c != "dead"}
        confirmed = all(v[1] > 0 for v in d.values())
        refuted = all(v[2] < 0 for v in d.values())
        out[scope] = {"dead_minus": {k: {"diff": v[0], "ci_lo": v[1], "ci_hi": v[2]} for k, v in d.items()},
                      "outcome": "confirmada" if confirmed else ("refutada (sentido oposto)" if refuted
                                                                  else "nao confirmada / inconclusiva")}
    plot_band_energy(R, X, names)
    return out


def plot_band_energy(R: Runner, X: np.ndarray, names: list[str]) -> None:
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.8), sharey=False)
    for j, (ax, n) in enumerate(zip(axes, ["baixa", "media", "alta"])):
        data = [X[R.tr[R.y[R.tr] == ci], j] for ci in range(3)]
        bp = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=False)
        for patch, col in zip(bp["boxes"], EV.SERIES):
            patch.set_facecolor(col)
            patch.set_alpha(0.75)
        for med in bp["medians"]:
            med.set_color(EV.TEXT)
        ax.set_xticks([1, 2, 3], [EV.CLASS_NAMES_PT[c] for c in R.classes])
        ax.set_title(f"banda {n}")
    axes[0].set_ylabel("fracao da energia AC")
    fig.suptitle("H1: energia relativa por banda do DCT (treino)")
    EV._save(fig, R.fig_dir / "h1_band_energy.png")


def hypothesis_h2(R: Runner) -> dict:
    """H2: branqueados tem S media menor e V media maior que saudaveis (com e sem Gray World)."""
    allnames = FT.feature_names(R.cfg)
    cols = [allnames.index("s_mean"), allnames.index("v_mean")]
    out = {}
    for tag, flags in (("com_gray_world", {}), ("sem_gray_world", {"use_wb": False})):
        X = R.X(**flags)[:, cols]
        idx = R.tr
        tab = class_means_table(R, X, ["s_mean", "v_mean"], idx)
        tab.to_csv(R.res_dir / f"h2_sv_{tag}.csv", index=False)
        yy, gg = R.y[idx], R.groups[idx]
        ds = group_boot_diff(X[idx, 0], yy == 1, yy == 0, gg, R.n_boot, R.seed)  # S: branq - saud
        dv = group_boot_diff(X[idx, 1], yy == 1, yy == 0, gg, R.n_boot, R.seed)  # V: branq - saud
        s_ok, v_ok = ds[2] < 0, dv[1] > 0
        out[tag] = {"S_bleached_minus_healthy": dict(zip(("diff", "ci_lo", "ci_hi"), ds)),
                    "V_bleached_minus_healthy": dict(zip(("diff", "ci_lo", "ci_hi"), dv)),
                    "S_menor": bool(s_ok), "V_maior": bool(v_ok),
                    "outcome": "confirmada" if s_ok and v_ok else ("parcial" if s_ok or v_ok else "refutada")}
    return out


def bootstrap_values_ci(values: np.ndarray, n_boot: int, seed: int) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    boots = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(values.mean()), float(lo), float(hi)


def experiment_e9ii(R: Runner, inputs: dict) -> dict:
    """E9(ii) e H4: E0, E4 e E5b so com imagens da BHD, CV agrupada aninhada 5x3 (D-016)."""
    idx = np.flatnonzero(R.sources == "BHD")
    cv = R.cfg["cv"]
    scores = {}
    for name, (X, selection) in inputs.items():
        t0 = time.time()
        res = MD.nested_cv(X[idx], R.y[idx], R.groups[idx], seed=R.seed, outer=cv["nested_outer"],
                           repeats=cv["nested_repeats"], inner=cv["nested_inner"], selection=selection,
                           cfg=R.cfg, n_jobs=R.n_jobs)
        scores[name] = res["scores"]
        pd.DataFrame(res["chosen"]).assign(score=res["scores"]).to_csv(
            R.res_dir / f"e9ii_{name}_folds.csv", index=False)
        print(f"E9ii {name}: F1 medio {res['scores'].mean():.3f} +- {res['scores'].std():.3f} "
              f"({time.time() - t0:.0f} s)")
    out = {"n_bhd": int(len(idx)), "per_input": {k: {"mean": float(v.mean()), "std": float(v.std()),
                                                     "scores": v.tolist()} for k, v in scores.items()}}
    h4 = {}
    for k in [k for k in scores if k != "E0"]:
        d = scores[k] - scores["E0"]
        mean, lo, hi = bootstrap_values_ci(d, R.n_boot, R.seed)
        h4[f"{k}_minus_E0"] = {"mean": mean, "ci_lo": lo, "ci_hi": hi, "positive_folds": int((d > 0).sum()),
                               "n_folds": int(len(d))}
    out["H4"] = h4
    out["H4_outcome"] = "confirmada" if all(v["mean"] > 0 for v in h4.values()) else "refutada"
    return out


# ---------------------------------------------------------------- figuras

def sensitivity_figures(R: Runner, exp: str) -> None:
    """Curva F1 x k (VC e validacao) e mapa C x gamma (VC) do experimento escolhido (secao 9.4)."""
    searches = R.searches[exp]
    X = R.specs[exp]["X"]
    if "knn" in searches:
        cvr = pd.DataFrame(searches["knn"].cv_results_)
        best = searches["knn"].best_estimator_
        rows = []
        for k in R.cfg["grids"]["knn"]["n_neighbors"]:
            est = MD.with_params(best, clf__n_neighbors=k).fit(X[R.tr], R.y[R.tr])
            rows.append({"k": k, "val_f1": EV.f1_macro(R.y[R.va], est.predict(X[R.va]), R.labels)})
        val = pd.DataFrame(rows)
        val.to_csv(R.res_dir / f"sensitivity_k_val_{exp}.csv", index=False)
        EV.plot_k_curve(cvr, R.fig_dir / f"sensitivity_knn_k_{exp}.png", val_curve=val,
                        title=f"KNN ({exp}): F1 macro x k")
    if "svm" in searches:
        cvr = pd.DataFrame(searches["svm"].cv_results_)
        cvr["param_clf"] = cvr["param_clf"].astype(str)
        EV.plot_c_gamma_heatmap(cvr, R.fig_dir / f"sensitivity_svm_c_gamma_{exp}.png",
                                title=f"SVM RBF ({exp}): F1 macro (VC)")


def error_figures(R: Runner, exp: str) -> None:
    """Matrizes de confusao (geral e por fonte) e galeria de erros do modelo escolhido."""
    te, pred, proba = R.te, R.preds[exp], R.probas[exp]
    yt = R.y[te]
    cm, cmn = EV.confusion(yt, pred, R.labels)
    EV.plot_confusion(cm, R.classes, f"{exp}: teste (absoluta)", path=R.fig_dir / f"confusion_{exp}.png")
    EV.plot_confusion(cmn, R.classes, f"{exp}: teste (normalizada)", normalized=True,
                      path=R.fig_dir / f"confusion_{exp}_norm.png")
    import matplotlib.pyplot as plt
    srcs = ["BU", "BHD", "EILAT"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.1))
    for ax, s in zip(axes, srcs):
        msk = R.sources[te] == s
        c, _ = EV.confusion(yt[msk], pred[msk], R.labels)
        EV.plot_confusion(c, R.classes, f"{s} (n={msk.sum()})", ax=ax)
    for ax in axes[1:]:
        ax.set_ylabel("")
        ax.tick_params(axis="y", labelleft=False)
    fig.subplots_adjust(wspace=0.08)
    fig.suptitle(f"{exp}: matriz de confusao por fonte (teste)", y=1.04)
    EV._save(fig, R.fig_dir / f"confusion_by_source_{exp}.png")
    wrong = np.flatnonzero(pred != yt)
    conf = proba[wrong, pred[wrong]]
    order = wrong[np.argsort(-conf)][:18]
    imgs = [center_crop_square(read_image(R.m.loc[te[i], "path"])) for i in order]
    EV.error_gallery(imgs, [R.classes[yt[i]] for i in order], [R.classes[pred[i]] for i in order],
                     [float(proba[i, pred[i]]) for i in order], path=R.fig_dir / f"error_gallery_{exp}.png",
                     title=f"{exp}: erros no teste ({len(wrong)} de {len(te)}), maior confianca primeiro")
    pd.DataFrame({"image_id": R.m["image_id"].to_numpy()[te[wrong]], "source": R.sources[te[wrong]],
                  "true": [R.classes[i] for i in yt[wrong]], "pred": [R.classes[i] for i in pred[wrong]],
                  "confidence": proba[wrong, pred[wrong]]}).to_csv(R.res_dir / f"errors_{exp}.csv", index=False)


def mask_gallery(R: Runner, n: int = 20) -> float:
    """Galeria de 20 mascaras (validacao visual, RF-18) e fracao de fallbacks no dataset."""
    import matplotlib.pyplot as plt
    stats = FT.mask_fallback_stats(R.m, R.cfg)
    stats.to_csv(R.res_dir / "mask_fallbacks.csv", index=False)
    rng = np.random.default_rng(R.seed)
    pick = rng.choice(len(R.m), n, replace=False)
    fig, axes = plt.subplots(4, 10, figsize=(13, 5.6))
    for k, i in enumerate(pick):
        st = FT.preprocess(read_image(R.m.loc[i, "path"]), R.cfg, use_mask=True)
        a, b = axes[2 * (k // 10), k % 10], axes[2 * (k // 10) + 1, k % 10]
        a.imshow(st["rgb"])
        b.imshow(st["mask"], cmap="gray", vmin=0, vmax=1)
        a.set_title(f"{EV.CLASS_NAMES_PT[R.m.loc[i, 'label']]}" + (" (fb)" if st["mask_fallback"] else ""),
                    fontsize=7)
        a.axis("off")
        b.axis("off")
    fig.suptitle("Mascara do coral (Otsu em V + abertura/fechamento); fb = fallback para imagem inteira")
    EV._save(fig, R.fig_dir / "mask_gallery.png")
    return float(stats["fallback"].mean())


# ---------------------------------------------------------------- principal

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minimal", action="store_true", help="executa apenas o minimo viavel")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--skip-nested", action="store_true", help="pula E9(ii)/H4")
    args = ap.parse_args()
    cfg = load_config()
    R = Runner(cfg, args.n_jobs)
    t_start = time.time()
    summary: dict = {"minimal": args.minimal}

    # E0: pixels crus (D-002), so z-score.
    Xraw = R.X_raw()
    R.run("E0", Xraw, selection=False, spec={"X": Xraw, "kind": "raw"})

    # E1-E5a: adicao incremental de grupos.
    incremental = ["E1", "E2", "E3", "E4"] + ([] if args.minimal else ["E5a"])
    for e in incremental:
        Xe = R.X(FT.EXPERIMENT_GROUPS[e])
        R.run(e, Xe, spec={"X": Xe, "groups": FT.EXPERIMENT_GROUPS[e], "flags": {}})
    if not args.minimal:
        Xb = R.X(list(FT.GROUP_ORDER), use_mask=True)
        R.run("E5b", Xb, spec={"X": Xb, "groups": list(FT.GROUP_ORDER), "flags": {"use_mask": True}})
        summary["mask_fallback_fraction"] = mask_gallery(R)

    main_inputs = [e for e in ["E1", "E2", "E3", "E4", "E5a", "E5b"] if e in R.specs]
    best_input = max(main_inputs, key=lambda e: (R.row(e)["cv_f1"], -main_inputs.index(e)))
    summary["best_input"] = best_input

    # G2: melhor entre E1 e E5b (pela VC) contra E0 no teste.
    d = R.diff(best_input, "E0")
    summary["G2"] = {"best": best_input, "diff_vs_E0": d[0], "ci_lo": d[1], "ci_hi": d[2],
                     "outcome": "comprovado" if d[1] > 0 else ("E0 melhor" if d[2] < 0 else "nao comprovado")}

    # E5c: ablacao leave-one-group-out (vetor completo; no minimo viavel parte de E4).
    base = "E4" if args.minimal else "E5a"
    base_groups = FT.EXPERIMENT_GROUPS[base]
    abl = []
    for g in base_groups:
        gs = [x for x in base_groups if x != g]
        name = f"E5c-{g}"
        Xg = R.X(gs)
        R.run(name, Xg, description=f"{base} sem {FT.GROUP_LABELS_PT[g]}", spec={"X": Xg, "groups": gs, "flags": {}})
        dd = R.diff(base, name)
        abl.append({"group": FT.GROUP_LABELS_PT[g], "drop": dd[0], "drop_lo": dd[1], "drop_hi": dd[2],
                    "cv_drop": R.row(base)["cv_f1"] - R.row(name)["cv_f1"]})
    abl_df = pd.DataFrame(abl)
    abl_df.to_csv(R.res_dir / "ablation_e5c.csv", index=False)
    EV.plot_group_ablation(abl_df, R.fig_dir / "ablation_e5c.png", title=f"Ablacao por grupo (E5c, base {base})")

    # E6: sem Gray World, partindo da melhor entrada entre E5a/E5b (ou da melhor executada).
    cands = [e for e in ["E4", "E5a", "E5b"] if e in R.specs] if args.minimal else ["E5a", "E5b"]
    e6_from = max(cands, key=lambda e: R.row(e)["cv_f1"])
    sp = R.specs[e6_from]
    X6 = R.X(sp["groups"], **dict(sp["flags"], use_wb=False))
    R.run("E6", X6, description=f"{e6_from} sem Gray World",
          spec={"X": X6, "groups": sp["groups"], "flags": dict(sp["flags"], use_wb=False)})
    d6 = R.diff(e6_from, "E6")
    summary["E6"] = {"from": e6_from, "gray_world_gain": d6[0], "ci_lo": d6[1], "ci_hi": d6[2]}

    if not args.minimal:
        # E7: KNN x SVM, com e sem PCA, sobre a melhor entrada.
        sp = R.specs[best_input]
        for pca in (False, True):
            for fam in ("knn", "svm"):
                R.run(f"E7-{fam}{'-pca' if pca else ''}", sp["X"], families=(fam,), use_pca=pca,
                      description=f"{best_input}, {fam.upper()}{' + PCA 95%' if pca else ''}",
                      spec={"X": sp["X"], "groups": sp["groups"], "flags": sp["flags"]})
        # E8: pre-filtros espaciais sobre a melhor entrada.
        for tag, extra in (("E8a", {"denoise": "gaussian"}), ("E8b", {"denoise": "median"}),
                           ("E8c", {"equalize": True})):
            flags = dict(sp["flags"], **extra)
            X8 = R.X(sp["groups"], **flags)
            R.run(tag, X8, description=f"{best_input} + {DESCRIPTIONS[tag].split('+ ')[1]}",
                  spec={"X": X8, "groups": sp["groups"], "flags": flags})
            d8 = R.diff(tag, best_input)
            summary[tag] = {"diff_vs_best_input": d8[0], "ci_lo": d8[1], "ci_hi": d8[2]}

        # E10 (D-018): sem desfazer rotacao/cisalhamento. Os cantos pretos aparecem em 85% das imagens
        # BHD com proporcao diferente por classe; a diferenca mede quanto o atalho geometrico inflaria F1.
        flags = dict(sp["flags"], derotate=False)
        X10 = R.X(sp["groups"], **flags)
        R.run("E10", X10, description=f"{best_input} sem desrotacao", spec={"X": X10, "groups": sp["groups"],
                                                                         "flags": flags})
        X10r = FT.extract_dataset(R.m, cfg, cfg["paths"]["cache"], kind="raw", verbose=False,
                                  size=cfg["baseline_size"], derotate=False)
        R.run("E10-E0", X10r, selection=False, spec={"X": X10r, "kind": "raw"})
        summary["E10"] = {k: dict(zip(("diff", "ci_lo", "ci_hi"), R.diff(a, b)))
                          for k, (a, b) in {"features": ("E10", best_input), "raw": ("E10-E0", "E0")}.items()}

    # E9(i) / H3: classificador trivial.
    Xt = FT.trivial_features(R.m)
    R.run("E9i", Xt, selection=False, spec={"X": Xt, "kind": "trivial"})
    d3 = R.diff("E4", "E9i")
    summary["H3"] = {"E4_minus_trivial": d3[0], "ci_lo": d3[1], "ci_hi": d3[2], "outcome": EV.h3_outcome(d3[1], d3[2])}

    # E9(iii): erro por fonte no teste principal.
    per_src = []
    for e in ["E0", "E4", best_input, "E9i"]:
        rep = EV.per_source_report(R.y[R.te], R.preds[e], R.sources[R.te], R.labels, R.classes)
        rep.insert(0, "experiment", e)
        per_src.append(rep)
    per_src_df = pd.concat(per_src).drop_duplicates(subset=["experiment", "source"])
    per_src_df.to_csv(R.res_dir / "e9iii_per_source.csv", index=False)

    # E9(ii) / H4: so BHD com CV aninhada.
    if not args.minimal and not args.skip_nested:
        summary["E9ii"] = experiment_e9ii(R, {"E0": (Xraw, False), "E4": (R.X(FT.EXPERIMENT_GROUPS["E4"]), True),
                                              "E5b": (R.X(list(FT.GROUP_ORDER), use_mask=True), True)})

    # H1 e H2 (no treino, C5).
    summary["H1"] = hypothesis_h1(R)
    summary["H2"] = hypothesis_h2(R)

    # Graficos principais.
    main_exps = [r["experiment"] for r in R.rows if not r["experiment"].startswith(("E5c", "E7"))]
    tab = pd.DataFrame(R.rows).set_index("experiment").loc[main_exps].reset_index()
    EV.plot_experiment_bars(tab, R.fig_dir / "experiments_f1.png")
    e7 = [r["experiment"] for r in R.rows if r["experiment"].startswith("E7")]
    if e7:
        EV.plot_experiment_bars(pd.DataFrame(R.rows).set_index("experiment").loc[e7].reset_index(),
                                R.fig_dir / "e7_models.png", title=f"E7: modelo e PCA sobre {best_input}")
    sensitivity_figures(R, best_input)
    for e in dict.fromkeys([best_input, "E0"]):
        error_figures(R, e)

    # Modelo final serializado (RF-23): melhor pela VC entre as entradas principais e variacoes.
    cand_final = [e for e in main_inputs + ["E6", "E8a", "E8b", "E8c"] if e in R.specs]
    final_exp = max(cand_final, key=lambda e: R.row(e)["cv_f1"])
    sp = R.specs[final_exp]
    MD.save_model(ROOT / cfg["paths"]["final_model"], R.models[final_exp], {
        "experiment": final_exp, "groups": sp["groups"], "flags": sp["flags"], "classes": R.classes,
        "feature_names": list(np.array(FT.feature_names(cfg))[FT.columns_for(sp["groups"], cfg)]),
        "cfg": {k: cfg[k] for k in ("image_size", "color", "entropy", "glcm", "lbp", "dct", "mask")},
        "params": R.row(final_exp)["params"], "cv_f1": R.row(final_exp)["cv_f1"],
        "test_f1": R.row(final_exp)["test_f1"], "trained_on": "treino + validacao"})
    summary["final_model"] = {"experiment": final_exp, "cv_f1": R.row(final_exp)["cv_f1"],
                              "test_f1": R.row(final_exp)["test_f1"]}
    summary["seconds"] = round(time.time() - t_start, 1)
    save_json(R.res_dir / "summary.json", summary)
    write_markdown(R, summary, per_src_df, abl_df)
    print(json.dumps({k: v for k, v in summary.items() if k in ("G2", "H3", "E6", "final_model", "best_input")},
                     indent=1, default=str))
    print(f"tempo total: {summary['seconds']} s")


def df_to_md(df: pd.DataFrame) -> str:
    """Tabela Markdown simples (sem dependencias externas)."""
    def fmt(v):
        return f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v)
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def write_markdown(R: Runner, summary: dict, per_src: pd.DataFrame, abl: pd.DataFrame) -> None:
    """Resumo legivel dos resultados em experiments/results/summary.md."""
    df = pd.DataFrame(R.rows)
    cols = ["experiment", "description", "n_features", "best_model", "cv_f1", "cv_std", "val_f1", "test_f1",
            "test_ci_lo", "test_ci_hi", "test_acc"]
    lines = ["# Resultados dos experimentos", "",
             "F1 macro: media da validacao cruzada agrupada no treino (cv), validacao (val) e teste com IC 95% "
             "por bootstrap por grupo.", "", df_to_md(df[cols]), "",
             "## Ablacao por grupo (E5c)", "", df_to_md(abl), "",
             "## Erro por fonte (E9 iii)", "", df_to_md(per_src), "",
             "## Hipoteses e controles", "", "```json", json.dumps(summary, indent=2, default=str), "```"]
    (R.res_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
