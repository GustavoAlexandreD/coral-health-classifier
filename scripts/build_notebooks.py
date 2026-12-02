"""Gera (e executa) os notebooks 01-04 (RNF-06: so chamam funcoes de src/).

Uso:  python scripts/build_notebooks.py [--no-execute]
Pre-requisito: manifest, EDA, compressao, caracteristicas e experimentos ja gerados.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]

SETUP = """import sys, json
from pathlib import Path
ROOT = Path.cwd() if (Path.cwd() / 'src').exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT))
import os; os.chdir(ROOT)
%matplotlib inline
import numpy as np, pandas as pd
pd.set_option('display.width', 160); pd.set_option('display.max_columns', 30)
from src.io_utils import load_config, read_image, load_json
cfg = load_config()
m = pd.read_csv(cfg['dataset']['manifest'])
CLASSES = cfg['labels']['classes']"""

NB01 = [
    ("md", "# 01 - Analise exploratoria do dataset (RF-02, RF-03, RF-07)\n\n"
           "Dataset `kuwaak/coral-health-classification` (revisao fixada em `configs/pipeline.yaml`). "
           "Rotulo e fonte vem do nome `label_dataset_ID.ext`."),
    ("code", SETUP),
    ("md", "## Gate G0: classes e fontes encontradas"),
    ("code", "from src import eda\nfull = pd.read_csv(cfg['dataset']['manifest_all'])\n"
             "print('classes:', sorted(full.label.unique()), '| fontes:', sorted(full.source_dataset.unique()))\n"
             "print('mapeamento:', cfg['labels']['label_map'])\neda.crosstab_class_source(m)"),
    ("md", "## Resolucao nativa, formato e decisao do D-001"),
    ("code", "display(eda.resolution_table(m)[['label','source_dataset','n','width_min','width_max','side_min','side_max','non_square']])\n"
             "display(pd.crosstab(m.source_dataset, m.format))\n"
             "d = load_json('experiments/eda/d001_decision.json')\n"
             "print('D-001 ->', d['chosen_size'], '| pior grupo:', d['worst_group'], f\"({d['worst_frac_upscaled']:.0%} seriam ampliadas em 128)\")\n"
             "eda.resize_direction_table(m, d['chosen_size'])"),
    ("code", "eda.plot_resolution_by_source(m);"),
    ("md", "**Leitura.** Todas as imagens BU e BHD tem 227x227 e todas as do EILAT tem 64x64 (e sao JPEG). "
           "A resolucao nativa identifica o EILAT, e o EILAT so tem corais mortos: e o atalho que H3 e E9 medem. "
           "Com 64x64 (D-001) nenhuma imagem e ampliada; as de 227 sao reduzidas por media de area (D-015)."),
    ("md", "## Brilho medio e exemplos por classe"),
    ("code", "display(m.groupby(['label','source_dataset']).mean_brightness.describe().round(3))\n"
             "eda.plot_by_class_hist(m, 'mean_brightness', 'brilho medio (cinza)');"),
    ("code", "rng = np.random.default_rng(cfg['seed'])\n"
             "ex = {c: [read_image(p) for p in m[m.label == c].sample(8, random_state=1).path] for c in CLASSES}\n"
             "eda.plot_examples(ex);"),
    ("md", "## Historico de compressao: blocagem 8x8 por fonte"),
    ("code", "b = pd.read_csv('experiments/eda/blockiness_per_image.csv').merge(m[['image_id','source_dataset']])\n"
             "display(b.groupby('source_dataset').blockiness.describe().round(4))\neda.plot_blockiness(b);"),
    ("md", "Razao proxima de 1 em todas as fontes: nao ha blocagem JPEG alinhada a 8 px visivel nas imagens nativas, "
           "apesar de o EILAT estar em JPEG (recortes 64x64 nao alinhados ao grid original)."),
    ("md", "## Aumentos geometricos embutidos no dataset (D-018)\n\n"
           "Boa parte das imagens BHD sao copias rotacionadas ou cisalhadas de outras imagens, com cantos pretos. "
           "`src.preprocessing.derotate` estima a geometria pelos cantos pretos e reamostra so o conteudo valido."),
    ("code", "display(pd.crosstab([m.source_dataset, m.label], m.augmentation))\n"
             "from IPython.display import Image\nImage('experiments/eda/derotation_examples.png')"),
    ("md", "O tipo de aumento depende da classe: cisalhamento so aparece em branqueados e mortos do BHD, e a "
           "rotacao domina os saudaveis. Sem desrotacao, os cantos pretos seriam um atalho geometrico; o E10 mede "
           "esse efeito."),
    ("md", "## Duplicatas, quase-duplicatas, grupos e vazamento"),
    ("code", "rep = load_json('experiments/leakage_report.json')\n"
             "near = pd.read_csv('experiments/eda/near_duplicates.csv')\n"
             "print('removidas:', rep['n_removed'], rep['removed_by_reason'], '| corrompidas:', rep['n_corrupt'])\n"
             "print('pares quase-duplicados (<=', cfg['grouping']['near_duplicate'], 'bits):', len(near), "
             "'| entre fontes diferentes:', int((near.source_a != near.source_b).sum()))\n"
             "print('tau =', rep['tau'], '| grupos =', rep['n_groups'], '| maior grupo =', rep['largest_group'], "
             "'| imagens em grupos com mais de uma imagem =', rep['images_in_multi_groups'])\n"
             "print('menor distancia entre conjuntos =', rep['min_cross_split_hamming'])\n"
             "pd.DataFrame(rep['split_counts'])"),
    ("code", "Image('experiments/eda/pair_distance_hist.png')"),
    ("md", "A distancia e a de Hamming entre phashes da imagem canonica, minima sobre as 8 versoes diedrais. O "
           "histograma de pares tem um vale em 10-12 bits que separa copias (a esquerda) de cenas diferentes; "
           "tau = 12 fica no vale. Com o phash simples da imagem original, a maioria das copias rotacionadas "
           "ficava a mais de 20 bits e cruzava treino e teste."),
    ("code", "from src.splits import dihedral_hamming\n"
             "dist = dihedral_hamming([h.split(';') for h in m.phash_d8]); np.fill_diagonal(dist, 99)\n"
             "eda.plot_min_distance_hist(dist.min(axis=1), rep['tau'], cfg['grouping']['near_duplicate'])\n"
             "eda.plot_distance_to_train(rep, 10);"),
    ("md", "### Auditoria independente do phash\n\nPara cada imagem de validacao/teste, o vizinho mais proximo no "
           "treino pela assinatura de cor (histograma H x V + S, invariante a rotacao), comparado com a distancia "
           "entre copias conhecidas do mesmo grupo."),
    ("code", "s = load_json('experiments/eda/eda_summary.json')['residual_audit']; print(s)\n"
             "display(pd.read_csv('experiments/eda/residual_leak_audit.csv').head(10))\n"
             "Image('experiments/eda/residual_leak_pairs.png')"),
    ("md", "Os pares mais proximos sao, na maioria, recortes diferentes do EILAT (texturas parecidas, todos mortos). "
           "Restam poucas copias com zoom ou deslocamento entre fontes que o phash nao liga; esse vazamento residual "
           "e pequeno e e citado como limitacao."),
    ("md", "## Indicadores de compressao por classe (RF-07)\n\nDCT 8x8 + quantizacao JPEG em q = 10, 50, 90 sobre "
           "todas as imagens (corte + reducao para 64x64)."),
    ("code", "cs = pd.read_csv('experiments/compression_stats.csv')\nprint(len(cs), 'imagens')\n"
             "cs.groupby('label')[[c for c in cs.columns if c.startswith(('psnr','cr'))]].agg(['mean','std']).round(2).T"),
    ("code", "cs.groupby(['label','source_dataset'])[['psnr_q50','cr_q50','crh_q50']].mean().round(2)"),
]

NB02 = [
    ("md", "# 02 - Transformacoes manuais: galerias antes/depois (G3, inspecao visual)\n\n"
           "Todas as tecnicas sao as funcoes de `src/` (NumPy puro)."),
    ("code", SETUP + "\nfrom src import visualize as V"),
    ("md", "## Uma imagem por linha, uma tecnica por coluna"),
    ("code", "pick = pd.concat([m[m.label == c].sample(2, random_state=3) for c in CLASSES])\n"
             "imgs = [read_image(p) for p in pick.path]\n"
             "tech = ['original (corte central)','desrotacao (D-018)','amostragem simples','media por area (D-015)','Gray World','saturacao S',"
             "'valor V','gaussiano 5x5','mediana 3x3','V equalizado','Sobel |grad|','bordas (Otsu)','mascara do coral',"
             "'LBP P=8 R=1','log |DCT| 8x8','JPEG q=50','JPEG q=10']\n"
             "V.plot_technique_grid(imgs, pick.label.tolist(), tech, size=cfg['image_size']);"),
    ("md", "**Reducao por area x amostragem simples.** A amostragem simples de 227 para 64 gera aliasing "
           "(serrilhado e textura falsa) que nao existe nas imagens EILAT, ja nativas em 64. A media por area evita "
           "fabricar diferenca de textura entre fontes (D-015)."),
    ("md", "## Galerias de 20 imagens por tecnica"),
    ("code", "sample20 = [read_image(p) for p in m.sample(20, random_state=7).path]\n"
             "for t in ['Gray World', 'gaussiano 5x5', 'mediana 3x3', 'V equalizado', 'Sobel |grad|', 'mascara do coral', 'JPEG q=10']:\n"
             "    V.plot_before_after(sample20, t, size=cfg['image_size'])"),
    ("md", "**Inspecao manual (registro, amostra de 20 imagens com semente 7).** Gray World remove a dominante "
           "azul-esverdeada, mas corrige demais quando a agua domina a cena: corais brancos ou branqueados ficam "
           "rosados/salmao, o que apaga parte da pista de 'branco' que separa branqueados; cenas ja coloridas (corais "
           "vermelhos, roxos) quase nao mudam. E o efeito que o E6/H2 mede. O gaussiano e a mediana suavizam a "
           "textura fina, que carrega parte do sinal de textura. A equalizacao realca contraste e ruido. A mascara de "
           "Otsu em V segue as regioes mais claras: separa bem corais claros de fundo escuro, mas em closes sem fundo "
           "de agua ela fragmenta a propria textura do coral (a fracao de fallback no dataset todo esta no "
           "notebook 04, `mask_fallback_fraction`)."),
    ("md", "## Histogramas de S e V por classe e espectro DCT medio"),
    ("code", "from src.preprocessing import center_crop_square, derotate, resize_image, gray_world, rgb_to_hsv, rgb_to_gray\n"
             "sub = pd.concat([m[m.label == c].sample(60, random_state=0) for c in CLASSES])\n"
             "proc = {r.image_id: gray_world(resize_image(derotate(center_crop_square(read_image(r.path)))[0], (cfg['image_size'],)*2)) for r in sub.itertuples()}\n"
             "hsv = {k: rgb_to_hsv(v) for k, v in proc.items()}\n"
             "for ch, name in ((1, 'saturacao S'), (2, 'valor V')):\n"
             "    V.plot_class_histograms({c: np.concatenate([hsv[i][..., ch].ravel() for i in sub[sub.label == c].image_id]) for c in CLASSES}, name)\n"
             "V.plot_mean_dct_spectrum({c: [rgb_to_gray(proc[i]) for i in sub[sub.label == c].image_id] for c in CLASSES});"),
]

NB03 = [
    ("md", "# 03 - Caracteristicas e ablacao (RF-10, E1-E5c)\n\nVetor de 115 dimensoes (secao 8), extraido em lote com cache."),
    ("code", SETUP + "\nfrom src import features as FT, visualize as V"),
    ("code", "pd.DataFrame({'grupo': FT.FEATURE_SPEC['groups'], 'dimensao': [FT.FEATURE_SPEC['dims'][g] for g in FT.FEATURE_SPEC['groups']]})"),
    ("code", "X = FT.extract_dataset(m, cfg, cfg['paths']['cache'])\nnames = FT.feature_names(cfg)\n"
             "y = m.label.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()\ntr = (m.split == 'train').to_numpy()\n"
             "print(X.shape, 'NaN:', np.isnan(X).sum())"),
    ("md", "## Distribuicao de caracteristicas-chave por classe (treino)"),
    ("code", "sel = ['s_mean','v_mean','h_circ_std','ent_gray','glcm_contrast_0','glcm_homogeneity_0','dct_low','dct_high',"
             "'huffman_bpp_q50','edge_density','grad_mean','gray_kurt']\n"
             "V.plot_feature_boxplots(X[tr], y[tr], names, sel, CLASSES);"),
    ("md", "## Adicao incremental (E1 a E5a) e ablacao por grupo (E5c)"),
    ("code", "res = pd.read_csv('experiments/results/results.csv')\n"
             "res[res.experiment.isin(['E0','E1','E2','E3','E4','E5a','E5b'])][['experiment','description','n_features','best_model','cv_f1','val_f1','test_f1','test_ci_lo','test_ci_hi']].round(3)"),
    ("code", "abl = pd.read_csv('experiments/results/ablation_e5c.csv')\ndisplay(abl.round(3))\n"
             "from IPython.display import Image\nImage('experiments/figures/ablation_e5c.png')"),
    ("md", "A adicao incremental depende da ordem dos grupos; por isso as conclusoes de importancia usam o E5c "
           "(queda ao remover cada grupo do vetor completo). Grupos correlacionados (por exemplo textura e "
           "frequencia) podem se compensar, e quedas pequenas nao significam que o grupo e inutil isoladamente."),
]

NB04 = [
    ("md", "# 04 - Modelos e resultados (RF-13 a RF-17, RF-22, H1-H4)"),
    ("code", SETUP + "\nfrom IPython.display import Image, Markdown"),
    ("code", "res = pd.read_csv('experiments/results/results.csv')\nsummary = load_json('experiments/results/summary.json')\n"
             "res[['experiment','description','n_features','best_model','params','cv_f1','cv_std','val_f1','test_f1','test_ci_lo','test_ci_hi','test_acc']].round(3)"),
    ("code", "Image('experiments/figures/experiments_f1.png')"),
    ("md", "## G2: melhor entrada contra o baseline de pixels crus"),
    ("code", "summary['G2']"),
    ("md", "## Estudo de hiperparametros"),
    ("code", "b = summary['best_input']\ndisplay(Image(f'experiments/figures/sensitivity_knn_k_{b}.png'))\n"
             "display(Image(f'experiments/figures/sensitivity_svm_c_gamma_{b}.png'))\n"
             "display(Image('experiments/figures/e7_models.png'))"),
    ("md", "## Matrizes de confusao, erro por fonte e galeria de erros"),
    ("code", "display(Image(f'experiments/figures/confusion_{b}_norm.png'))\n"
             "display(Image(f'experiments/figures/confusion_by_source_{b}.png'))\n"
             "pd.read_csv('experiments/results/e9iii_per_source.csv').round(3)"),
    ("code", "Image(f'experiments/figures/error_gallery_{b}.png')"),
    ("md", "## Por que VC e teste divergem: recall por fonte e classe (E9 iv)\n\n"
           "Predicoes fora da dobra da VC agrupada no treino (`scripts/oof_by_source.py`)."),
    ("code", "display(pd.read_csv('experiments/results/e9iv_oof_recall_by_source.csv').pivot_table("
             "index=['source','label'], columns='experiment', values='recall').round(2))\n"
             "Image('experiments/figures/e9iv_recall_by_source.png')"),
    ("code", "from src.evaluation import f1_macro\n"
             "pb = np.load(f'experiments/results/preds_{b}_svm_rbf.npz'); p0 = np.load('experiments/results/preds_E0_svm_rbf.npz')\n"
             "cell = (m.source_dataset.to_numpy()[pb['index']] == 'BHD') & (pb['y_true'] == CLASSES.index('dead'))\n"
             "swap = pb['y_pred'].copy(); swap[cell] = p0['y_pred'][cell]\n"
             "lab = list(range(len(CLASSES)))\n"
             "print('mortos BHD no teste:', int(cell.sum()), 'imagens em', len(set(pb['source_group'][cell])), 'cenas')\n"
             "print(f\"{b}: {f1_macro(pb['y_true'], pb['y_pred'], lab):.3f} | {b} com as predicoes do E0 nessas imagens: \"\n"
             "      f\"{f1_macro(pb['y_true'], swap, lab):.3f} | E0: {f1_macro(p0['y_true'], p0['y_pred'], lab):.3f}\")"),
    ("md", "As caracteristicas manuais acertam mais saudaveis e branqueados; os mortos do BHD quase nao sao "
           "reconhecidos por nenhum modelo, e os do EILAT sim. No teste, os mortos do BHD sao poucas cenas, e essa "
           "unica celula explica a diferenca entre o melhor modelo e o E0."),
    ("md", "## Controle de atalhos e hipoteses"),
    ("code", "for k in ['H3', 'E6', 'E9ii', 'H1', 'H2', 'E8a', 'E8b', 'E8c', 'E10', 'mask_fallback_fraction', 'final_model']:\n"
             "    if k in summary:\n        print(k, '->', json.dumps(summary[k], indent=1, default=str)[:1500])"),
    ("code", "Image('experiments/figures/h1_band_energy.png')"),
]


def build(cells: list[tuple[str, str]]) -> nbformat.NotebookNode:
    nb = new_notebook()
    nb.cells = [new_markdown_cell(src) if kind == "md" else new_code_cell(src) for kind, src in cells]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-execute", action="store_true")
    args = ap.parse_args()
    out = ROOT / "notebooks"
    out.mkdir(exist_ok=True)
    for name, cells in (("01_eda_dataset", NB01), ("02_transformacoes_visuais", NB02),
                        ("03_features_e_ablacao", NB03), ("04_modelos_e_resultados", NB04)):
        nb = build(cells)
        if not args.no_execute:
            NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
        nbformat.write(nb, out / f"{name}.ipynb")
        print(f"ok {name}")


if __name__ == "__main__":
    main()
