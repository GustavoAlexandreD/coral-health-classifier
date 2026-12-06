"""Dashboard (bonus, RF-19): envia uma imagem, mostra as etapas do pipeline e a classe prevista.

Local:  streamlit run app/app.py
Hospedagem: Streamlit Community Cloud com app/app.py como arquivo principal
(dependencias em app/requirements.txt). Carrega experiments/final_model.joblib (RF-23).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import features as FT  # noqa: E402
from src import frequency as F  # noqa: E402
from src import spatial as SP  # noqa: E402
from src.io_utils import decode_image_bytes  # noqa: E402
from src.models import load_model  # noqa: E402
from src.preprocessing import normalize01  # noqa: E402

CLASS_PT = {"healthy": "Saudavel", "bleached": "Branqueado", "dead": "Morto"}
EXAMPLES = ROOT / "app" / "examples"


@st.cache_resource
def get_model():
    return load_model(ROOT / "experiments" / "final_model.joblib")


def top_features(model, x: np.ndarray, names: list[str], k: int = 8) -> pd.DataFrame:
    """Caracteristicas mais afastadas da media do treino (|z-score|), apos a selecao do pipeline."""
    steps = model.named_steps
    z = x[None, :]
    kept = np.array(names)
    for key in ("var", "corr"):
        if key in steps:
            z = steps[key].transform(z)
            sup = steps[key].get_support() if key == "var" else steps[key].support_
            kept = kept[sup]
    z = steps["scaler"].transform(z)[0]
    order = np.argsort(-np.abs(z))[:k]
    return pd.DataFrame({"caracteristica": kept[order], "z-score": z[order].round(2)})


def main() -> None:
    st.set_page_config(page_title="Saude de corais", layout="wide")
    st.title("Classificacao de saude de corais")
    st.caption("Pipeline classico de Processamento de Imagens (tecnicas manuais em NumPy) + Random Forest. "
               "Trabalho Final de PI, UECE, tema Ambientes Aquaticos.")
    model, meta = get_model()
    cfg = dict(meta["cfg"])

    with st.sidebar:
        st.subheader("Modelo carregado")
        st.write(f"Experimento **{meta['experiment']}**, F1 macro na VC = {meta['cv_f1']:.3f}, "
                 f"no teste = {meta['test_f1']:.3f}")
        st.json({"grupos": meta["groups"], "flags": meta["flags"], "parametros": meta["params"],
                 "sklearn": meta["sklearn_version"]}, expanded=False)
        st.warning("Atencao: no dataset de treino todas as imagens de 64x64 (fonte EILAT) sao de corais mortos. "
                   "O modelo pode ter aprendido parte desse atalho (ver H3/E9 no README).")

    up = st.file_uploader("Envie uma imagem de coral (PNG ou JPG)", type=["png", "jpg", "jpeg"])
    ex = sorted(EXAMPLES.glob("*.*")) if EXAMPLES.exists() else []
    choice = st.selectbox("...ou escolha um exemplo", ["(nenhum)"] + [p.name for p in ex])
    data = up.getvalue() if up is not None else (
        (EXAMPLES / choice).read_bytes() if choice != "(nenhum)" else None)
    if data is None:
        st.info("Envie uma imagem para classificar.")
        return

    img = decode_image_bytes(data).astype(np.float64) / 255.0
    stages = FT.preprocess(img, cfg, **meta["flags"])
    x = FT.features_from_stages(stages, cfg)[FT.columns_for(meta["groups"], cfg)]
    proba = model.predict_proba(x[None, :])[0]
    pred = meta["classes"][int(np.argmax(proba))]

    c1, c2 = st.columns([1, 2])
    with c1:
        st.image(np.clip(stages["cropped"], 0, 1), caption=f"entrada (corte central, {img.shape[1]}x{img.shape[0]} px)",
                 width="stretch")
        st.metric("Classe prevista", CLASS_PT[pred])
        st.caption(f"probabilidade estimada da classe prevista: {proba.max():.0%}")
        st.dataframe(pd.DataFrame({"classe": [CLASS_PT[c] for c in meta["classes"]],
                                   "probabilidade": proba.round(3)}), hide_index=True)
    with c2:
        st.subheader("Etapas do pipeline")
        gray = stages["gray"]
        mag, _ = SP.sobel(gray)
        coefs = F.dct2_blocks(gray * 255 - 128)
        ang = stages.get("rotation_deg", 0.0)
        panels = [] if ang == 0.0 else [(
            "cisalhamento desfeito" if np.isnan(ang) else f"rotacao desfeita ({ang:.0f} graus)", stages["derotated"])]
        panels += [("redimensionada (media por area)", stages["resized"]),
                  ("Gray World" if meta["flags"].get("use_wb", True) else "sem balanco de branco", stages["rgb"]),
                  ("saturacao S", stages["hsv"][..., 1]), ("cinza", gray),
                  ("Sobel |gradiente|", normalize01(mag)),
                  ("log |DCT| 8x8", normalize01(np.log1p(np.abs(coefs)).transpose(0, 2, 1, 3).reshape(gray.shape)))]
        if stages["mask"] is not None:
            panels.append(("mascara do coral", stages["mask"].astype(float)))
        cols = st.columns(4)
        for i, (name, im) in enumerate(panels):
            cols[i % 4].image(np.clip(im, 0, 1), caption=name, width="stretch")
        st.subheader("Caracteristicas mais atipicas desta imagem")
        st.dataframe(top_features(model, x, meta["feature_names"]), hide_index=True)


if __name__ == "__main__":
    main()
