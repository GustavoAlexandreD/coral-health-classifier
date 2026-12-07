"""Vetor de caracteristicas (RF-10) e extracao em lote com cache (RF-11).

Ordem das operacoes (secao 7.7): corte central -> resize_image (D-015) -> pre-filtro
(denoise) -> Gray World (use_wb) -> HSV -> equalizacao de V (equalize, reconstruindo
o RGB) -> mascara (use_mask) -> descritores. O vetor sempre tem todos os grupos
(secao 8); os experimentos escolhem as colunas de cada grupo.
"""
from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import descriptors as D
from . import frequency as F
from . import preprocessing as P
from . import segmentation as S
from . import spatial as SP
from . import texture as T
from .io_utils import read_image, resolve_path

FEATURE_CODE_VERSION = "1.2"  # muda quando o calculo das caracteristicas muda (invalida o cache)

GROUP_ORDER = ("color", "stats", "entropy", "texture", "frequency", "edges")

GROUP_LABELS_PT = {
    "color": "Cor", "stats": "Estatistica", "entropy": "Entropia",
    "texture": "Textura", "frequency": "Frequencia", "edges": "Bordas",
}

# Subconjuntos dos experimentos incrementais (secao 10).
EXPERIMENT_GROUPS = {
    "E1": ["color"],
    "E2": ["color", "stats", "entropy"],
    "E3": ["color", "stats", "entropy", "texture"],
    "E4": ["color", "stats", "entropy", "texture", "frequency"],
    "E5a": list(GROUP_ORDER),
}

DEFAULT_CFG = {
    "image_size": 64,
    "color": {"bins": 16, "extended": False, "include_pre_wb": False, "s_threshold": 0.25, "v_threshold": 0.75},
    "entropy": {"bins": 256, "local_block": 16},
    "glcm": {"levels": 32, "distance": 1, "angles_deg": [0, 45, 90, 135]},
    "lbp": {"scales": [[8, 1], [16, 2]], "compact": True},
    "dct": {"block": 8, "feature_quality": 50, "energy_fraction": 0.9},
    "mask": {"channel": "V", "se_size": 5, "min_cover": 0.05, "max_cover": 0.95, "min_block_cover": 0.5},
    "gaussian": {"kernel_size": 5, "sigma": 1.0},
    "median": {"kernel_size": 3},
}


def _get(cfg: dict, section: str) -> dict:
    out = dict(DEFAULT_CFG[section])
    out.update(cfg.get(section, {}) or {})
    return out


def _lbp_bins(P_: int, compact: bool) -> int:
    return 10 if compact else P_ + 2


def group_feature_names(cfg: dict | None = None) -> dict[str, list[str]]:
    """Nomes das caracteristicas de cada grupo, na ordem do vetor."""
    cfg = cfg or {}
    bins = _get(cfg, "color")["bins"]
    glcm_cfg, lbp_cfg = _get(cfg, "glcm"), _get(cfg, "lbp")
    color = ([f"h_hist_{i:02d}" for i in range(bins)] + [f"s_hist_{i:02d}" for i in range(bins)]
             + [f"v_hist_{i:02d}" for i in range(bins)]
             + ["h_circ_c", "h_circ_s", "h_circ_std", "s_mean", "s_std", "v_mean", "v_std"])
    
    ccfg = _get(cfg, "color")
    extended_names = ([f"s_p{q}" for q in (10, 25, 50, 75, 90)] + [f"v_p{q}" for q in (10, 25, 50, 75, 90)] + ["bleaching_ratio"])
    if ccfg["extended"]:
        color += extended_names

    if ccfg["include_pre_wb"]:
        color += [f"pre_wb_{name}" for name in extended_names]

    stats = ["s_skew", "s_kurt", "v_skew", "v_kurt", "gray_skew", "gray_kurt"]
    entropy = ["ent_gray", "ent_h", "ent_s", "ent_v", "ent_local_mean", "ent_local_std"]
    texture = [f"glcm_{p}_{a}" for p in ("contrast", "homogeneity", "energy", "correlation")
               for a in glcm_cfg["angles_deg"]]
    for P_, R_ in lbp_cfg["scales"]:
        texture += [f"lbp{P_}r{R_}_{i:02d}" for i in range(_lbp_bins(P_, lbp_cfg["compact"]))]
    frequency = ["dct_low", "dct_mid", "dct_high", "dct_ratio_high_low", "dct_ratio_mid_low",
                 "dct_frac90", "dct_ac_mean", "dct_ac_std", "huffman_bpp_q50"]
    edges = ["edge_density", "grad_mean", "grad_std"]
    return {"color": color, "stats": stats, "entropy": entropy, "texture": texture,
            "frequency": frequency, "edges": edges}


def feature_names(cfg: dict | None = None) -> list[str]:
    """Lista plana de nomes, na ordem dos grupos (secao 8)."""
    g = group_feature_names(cfg)
    return [n for grp in GROUP_ORDER for n in g[grp]]


def group_indices(cfg: dict | None = None) -> dict[str, np.ndarray]:
    """Indices das colunas de cada grupo no vetor completo."""
    g = group_feature_names(cfg)
    out, start = {}, 0
    for grp in GROUP_ORDER:
        out[grp] = np.arange(start, start + len(g[grp]))
        start += len(g[grp])
    return out


def columns_for(groups: list[str], cfg: dict | None = None) -> np.ndarray:
    """Colunas do vetor completo correspondentes a uma lista de grupos."""
    gi = group_indices(cfg)
    return np.concatenate([gi[g] for g in GROUP_ORDER if g in groups])


FEATURE_SPEC = {
    "groups": list(GROUP_ORDER),
    "dims": {g: len(v) for g, v in group_feature_names(DEFAULT_CFG).items()},
    "names": group_feature_names(DEFAULT_CFG),
    "total": len(feature_names(DEFAULT_CFG)),
}


# ---------------------------------------------------------------- pre-processamento

def preprocess(img_rgb: np.ndarray, cfg: dict, use_mask: bool = False, use_wb: bool = True,
               denoise: str = "none", equalize: bool = False, derotate: bool = True) -> dict:
    """Executa o pre-processamento e devolve as imagens intermediarias (para galerias e app).

    derotate (D-018): desfaz rotacao/cisalhamento com cantos pretos antes de tudo.
    """
    size = int(cfg.get("image_size", DEFAULT_CFG["image_size"]))
    stages = {}
    img = P.center_crop_square(np.asarray(img_rgb, dtype=np.float64))
    stages["cropped"] = img
    angle = 0.0
    if derotate:
        img, angle = P.derotate(img)
    stages["derotated"] = img
    stages["rotation_deg"] = angle
    img = np.clip(P.resize_image(img, (size, size)), 0.0, 1.0)
    stages["resized"] = img
    if denoise == "gaussian":
        gc = _get(cfg, "gaussian")
        img = np.clip(SP.gaussian_filter(img, gc["kernel_size"], gc["sigma"]), 0.0, 1.0)
    elif denoise == "median":
        mc = _get(cfg, "median")
        img = SP.median_filter(img, mc["kernel_size"])
    elif denoise != "none":
        raise ValueError(f"denoise invalido: {denoise}")
    stages["filtered"] = img
    if use_wb:
        img = P.gray_world(img)
    stages["white_balanced"] = img
    hsv = P.rgb_to_hsv(img)
    if equalize:
        hsv = hsv.copy()
        hsv[..., 2] = SP.equalize_hist(hsv[..., 2])
        img = np.clip(P.hsv_to_rgb(hsv), 0.0, 1.0)
    stages["rgb"] = img
    stages["hsv"] = hsv
    stages["gray"] = P.rgb_to_gray(img)
    mask, fallback, cover = None, False, 1.0
    if use_mask:
        mc = _get(cfg, "mask")
        mask, fallback, cover = S.coral_mask(hsv, mc["channel"], mc["se_size"], mc["min_cover"],
                                             mc["max_cover"], return_info=True)
    stages["mask"] = mask
    stages["mask_fallback"] = fallback
    stages["mask_cover"] = cover
    return stages


# ---------------------------------------------------------------- grupos
def _extended_color(hsv: np.ndarray, m: np.ndarray | None, ccfg: dict) -> list[float]:
    """Descritores complementares de saturação e brilho."""

    s = hsv[..., 1]
    v = hsv[..., 2]

    if m is not None:
        s, v = s[m], v[m]

    return (D.percentiles(s).tolist() + D.percentiles(v).tolist() 
            + [D.bleaching_ratio(s, v, s_threshold=ccfg["s_threshold"], v_threshold=ccfg["v_threshold"])])



def _color(hsv: np.ndarray, m: np.ndarray | None, bins: int) -> list[float]:
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    if m is not None:
        h, s, v = h[m], s[m], v[m]
    feats = list(D.histogram(h, bins, (0.0, 360.0), weights=s))
    feats += list(D.histogram(s, bins, (0.0, 1.0)))
    feats += list(D.histogram(v, bins, (0.0, 1.0)))
    feats += list(D.circular_moments(h, weights=s))
    s_mean, s_std, _, _ = D.moments(s)
    v_mean, v_std, _, _ = D.moments(v)
    return feats + [s_mean, s_std, v_mean, v_std]


def _stats(hsv: np.ndarray, gray: np.ndarray, m: np.ndarray | None) -> list[float]:
    out = []
    for ch in (hsv[..., 1], hsv[..., 2], gray):
        x = ch[m] if m is not None else ch
        _, _, sk, ku = D.moments(x)
        out += [sk, ku]
    return out


def _entropy(hsv: np.ndarray, gray: np.ndarray, m: np.ndarray | None, ecfg: dict,
             min_block_cover: float) -> list[float]:
    sel = (lambda x: x[m]) if m is not None else (lambda x: x)
    b = ecfg["bins"]
    out = [D.shannon_entropy(sel(gray), b), D.shannon_entropy(sel(hsv[..., 0]) / 360.0, b),
           D.shannon_entropy(sel(hsv[..., 1]), b), D.shannon_entropy(sel(hsv[..., 2]), b)]
    le = D.local_entropy(gray, ecfg["local_block"])
    if m is not None:
        cov = D.block_coverage(m, ecfg["local_block"]) >= min_block_cover
        if cov.any():
            le = le[cov]
    return out + [float(le.mean()), float(le.std())]


def _texture(gray: np.ndarray, m: np.ndarray | None, gcfg: dict, lcfg: dict) -> list[float]:
    levels = gcfg["levels"]
    gq = np.clip(np.round(gray * 255.0), 0, 255).astype(np.int64) * levels // 256
    props = {k: [] for k in ("contrast", "homogeneity", "energy", "correlation")}
    for a in gcfg["angles_deg"]:
        pr = T.glcm_props(T.glcm(gq, levels, gcfg["distance"], np.deg2rad(a), mask=m))
        for k in props:
            props[k].append(pr[k])
    out = [v for k in ("contrast", "homogeneity", "energy", "correlation") for v in props[k]]
    g255 = np.round(gray * 255.0)
    for P_, R_ in lcfg["scales"]:
        out += list(T.lbp_histogram(T.lbp(g255, P_, R_), P_, compact=lcfg["compact"], mask=m))
    return out


def _frequency(gray: np.ndarray, m: np.ndarray | None, dcfg: dict, min_block_cover: float) -> list[float]:
    b = dcfg["block"]
    g255 = gray * 255.0
    coefs = F.dct2_blocks(g255 - 128.0, b)
    block_mask = None
    if m is not None:
        cov = D.block_coverage(m, b) >= min_block_cover
        block_mask = cov if cov.any() else None
    low, mid, high = F.band_energy(coefs, block_mask)
    eps = 1e-8
    c = coefs.reshape(-1, b, b)
    if block_mask is not None:
        c = c[block_mask.ravel()]
    ac = c.reshape(c.shape[0], -1)[:, 1:].ravel()
    e = np.sort(ac ** 2)[::-1]
    tot = e.sum()
    if tot > 0:
        k = int(np.searchsorted(np.cumsum(e), dcfg["energy_fraction"] * tot) + 1)
        frac90 = k / e.size
    else:
        frac90 = 0.0
    px = g255[m] if m is not None else g255
    sd = float(px.std()) + eps
    q = F.quantize(c, F.JPEG_LUMA_TABLE, dcfg["feature_quality"])
    bpp = F.huffman_bpp(q, c.shape[0] * b * b)
    absac = np.abs(ac)
    return [low, mid, high, high / (low + eps), mid / (low + eps), frac90,
            float(absac.mean()) / sd, float(absac.std()) / sd, bpp]


def _edges(gray: np.ndarray, m: np.ndarray | None) -> list[float]:
    mag, _ = SP.sobel(gray)
    vals = mag[m] if m is not None else mag.ravel()
    t = S.otsu_threshold(vals)
    return [float((vals > t).mean()), float(vals.mean()), float(vals.std())]


def features_from_stages(stages: dict, cfg: dict) -> np.ndarray:
    """Calcula o vetor completo a partir das imagens pre-processadas."""
    hsv, gray, m = stages["hsv"], stages["gray"], stages["mask"]
    mbc = _get(cfg, "mask")["min_block_cover"]
    vec = (_color(hsv, m, _get(cfg, "color")["bins"])
           + _stats(hsv, gray, m)
           + _entropy(hsv, gray, m, _get(cfg, "entropy"), mbc)
           + _texture(gray, m, _get(cfg, "glcm"), _get(cfg, "lbp"))
           + _frequency(gray, m, _get(cfg, "dct"), mbc)
           + _edges(gray, m))
    out = np.asarray(vec, dtype=np.float64)

    names = feature_names(cfg)
    if out.size != len(names):
        raise ValueError("Dimensão incorreta do vetor de características")

    invalid = ~np.isfinite(out)
    if invalid.any():
        invalid_names = np.asarray(names)[invalid]
        raise ValueError(f"Descritores inválidos: {invalid_names.tolist()}")

    return out


def features_from_stages(stages: dict, cfg: dict) -> np.ndarray:
    """Calcula e valida o vetor completo de características."""

    hsv = stages["hsv"]
    gray = stages["gray"]
    m = stages["mask"]

    ccfg = _get(cfg, "color")
    mbc = _get(cfg, "mask")["min_block_cover"]

    # Descritores de cor existentes
    color = _color(hsv, m, ccfg["bins"])

    # Descritores complementares
    if ccfg["extended"]:
        color += _extended_color(hsv, m, ccfg)

    # Descritores anteriores ao Gray World
    if ccfg["include_pre_wb"]:
        pre_wb_hsv = P.rgb_to_hsv(stages["filtered"])
        color += _extended_color(pre_wb_hsv, m, ccfg)

    # Extração por grupo
    groups = {
        "color": color,
        "stats": _stats(hsv, gray, m),
        "entropy": _entropy(hsv, gray, m,  _get(cfg, "entropy"), mbc),
        "texture": _texture(gray, m, _get(cfg, "glcm"), _get(cfg, "lbp")),
        "frequency": _frequency(gray, m, _get(cfg, "dct"), mbc),
        "edges": _edges(gray, m)
    }

    expected = group_feature_names(cfg)
    vectors = []

    # Validação individual dos grupos
    for group in GROUP_ORDER:
        values = np.asarray(groups[group], dtype=np.float64)

        if values.shape != (len(expected[group]),):
            raise ValueError(
                f"Dimensão incorreta no grupo '{group}': "
                f"esperado {len(expected[group])}, "
                f"recebido {values.shape}"
            )

        invalid = ~np.isfinite(values)

        if invalid.any():
            names = np.asarray(expected[group])[invalid]
            raise ValueError(f"Características inválidas em '{group}': " f"{names.tolist()}")
        vectors.append(values)

    return np.concatenate(vectors)


def extract_features(img_rgb: np.ndarray, cfg: dict, use_mask: bool = False, use_wb: bool = True,
                     denoise: str = "none", equalize: bool = False, derotate: bool = True) -> np.ndarray:
    """Vetor de caracteristicas completo (115 dimensoes na configuracao padrao)."""
    stages = preprocess(img_rgb, cfg, use_mask=use_mask, use_wb=use_wb, denoise=denoise, equalize=equalize,
                        derotate=derotate)
    return features_from_stages(stages, cfg)


def extract_raw_pixels(img_rgb: np.ndarray, size: int = 32, derotate: bool = True) -> np.ndarray:
    """Baseline E0 (D-002): RGB size x size achatado, mesmo corte, desrotacao e reducao do pipeline."""
    img = P.center_crop_square(np.asarray(img_rgb, float))
    if derotate:
        img = P.derotate(img)[0]
    img = P.resize_image(img, (size, size))
    return np.clip(img, 0.0, 1.0).ravel()


def trivial_features(manifest: pd.DataFrame, sources=("BU", "BHD", "EILAT")) -> np.ndarray:
    """Classificador trivial (E9 i, H3): fonte (one-hot), largura, altura e brilho medio."""
    onehot = np.stack([(manifest["source_dataset"] == s).to_numpy(float) for s in sources], axis=1)
    rest = manifest[["width", "height", "mean_brightness"]].to_numpy(float)
    return np.hstack([onehot, rest])


TRIVIAL_NAMES = ["src_BU", "src_BHD", "src_EILAT", "width", "height", "mean_brightness"]


# ---------------------------------------------------------------- lote e cache

_FEATURE_SECTIONS = ("image_size", "color", "entropy", "glcm", "lbp", "dct", "mask")


def cache_key(cfg: dict, ids: list[str], kind: str = "features", **flags) -> str:
    """sha256 da configuracao relevante + flags + versao do codigo + lista de imagens."""
    payload = {
        "kind": kind,
        "cfg": {k: cfg.get(k) for k in _FEATURE_SECTIONS} if kind == "features" else {"size": flags.get("size")},
        "flags": {k: v for k, v in sorted(flags.items())},
        "code": FEATURE_CODE_VERSION,
        "ids": hashlib.sha256("|".join(ids).encode()).hexdigest(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _worker(args: tuple) -> np.ndarray:
    path, cfg, kind, flags = args
    img = read_image(path)
    if kind == "raw":
        return extract_raw_pixels(img, flags.get("size", 32), flags.get("derotate", True))
    return extract_features(img, cfg, **flags)


def _mask_worker(args: tuple) -> tuple[bool, float]:
    path, cfg, flags = args
    st = preprocess(read_image(path), cfg, **flags)
    return bool(st["mask_fallback"]), float(st["mask_cover"])


def extract_dataset(manifest: pd.DataFrame, cfg: dict, out_dir: str | Path, kind: str = "features",
                    n_jobs: int = 1, verbose: bool = True, **flags) -> np.ndarray:
    """Extrai caracteristicas de todas as imagens do manifest, com cache .npy por hash.

    kind = "features" (vetor completo; flags use_mask, use_wb, denoise, equalize, derotate) ou
    "raw" (pixels crus; flags size, derotate). Mesma configuracao reutiliza o arquivo.
    """
    out_dir = resolve_path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = manifest["image_id"].astype(str)

    if "sha256" in manifest.columns:
        ids = ids + ":" + manifest["sha256"].astype(str)

    ids = ids.tolist()

    key = cache_key(cfg, ids, kind=kind, **flags)

    key = cache_key(cfg, ids, kind=kind, **flags)
    path = out_dir / f"{kind}_{key}.npy"
    if path.exists():
        if verbose:
            print(f"[cache] reutilizando {path.name} {flags}")
        return np.load(path)
    if verbose:
        print(f"[extract] {kind} {flags} -> {path.name} ({len(ids)} imagens)")
    jobs = [(str(resolve_path(p)), cfg, kind, flags) for p in manifest["path"]]
    if n_jobs == 1:
        rows = [_worker(j) for j in jobs]
    else:
        workers = os.cpu_count() if n_jobs in (-1, None) else n_jobs
        with ProcessPoolExecutor(max_workers=workers) as ex:
            rows = list(ex.map(_worker, jobs, chunksize=16))
    X = np.vstack(rows)
    if not np.isfinite(X).all():
        raise ValueError("caracteristicas com NaN ou infinito")
    np.save(path, X)
    meta = {"kind": kind, "flags": flags, "n": len(ids), "dim": int(X.shape[1]), "code": FEATURE_CODE_VERSION}
    with open(path.with_suffix(".json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    return X


def mask_fallback_stats(manifest: pd.DataFrame, cfg: dict, n_jobs: int = 1, **flags) -> pd.DataFrame:
    """Fallback e cobertura da mascara de cada imagem (reportados no E5b)."""
    flags = dict(flags, use_mask=True)
    jobs = [(str(resolve_path(p)), cfg, flags) for p in manifest["path"]]
    if n_jobs == 1:
        res = [_mask_worker(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=os.cpu_count() if n_jobs == -1 else n_jobs) as ex:
            res = list(ex.map(_mask_worker, jobs, chunksize=16))
    return pd.DataFrame({"image_id": manifest["image_id"].to_numpy(),
                         "fallback": [r[0] for r in res], "cover": [r[1] for r in res]})