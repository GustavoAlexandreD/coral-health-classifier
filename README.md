# Classificador de Saude de Corais

Trabalho Final de Processamento de Imagens (UECE, Prof. Matheus Araujo), tema **Ambientes Aquaticos**.

Classificacao de imagens subaquaticas de corais em **saudavel**, **branqueado** e **morto** com um pipeline
classico: pre-processamento, transformacoes espaciais e em frequencia, compressao e descritores implementados a
mao em NumPy, seguidos de Random Forest (scikit-learn). O foco e medir com honestidade o que cada etapa acrescenta,
controlando vazamento entre treino e teste e atalhos do dataset (fonte e resolucao).

## Resultados em resumo

F1 macro (detalhes em `experiments/results/summary.md` e no notebook 04):

| Experimento | VC agrupada (treino) | Teste [IC 95%] |
|---|---|---|
| E0: pixels crus RGB 32x32 | 0,762 | 0,727 [0,62; 0,83] |
| E1: so cor (**modelo final**, melhor pela VC) | 0,844 | 0,742 [0,63; 0,84] |
| E4: cor + estatistica + entropia + textura + frequencia | 0,837 | 0,736 [0,63; 0,84] |
| E5a: vetor completo (115 dimensoes) | 0,834 | 0,712 [0,60; 0,82] |
| E9i: trivial (fonte, tamanho, brilho) | 0,622 | 0,599 [0,51; 0,69] |

- **O dataset tem copias aumentadas de si mesmo.** 85% das imagens BHD sao copias rotacionadas ou cisalhadas
  de outras. Sem tratar isso, o teste chegava a F1 de 0,97 por vazamento. A desrotacao e o phash invariante
  (D-018) corrigem o problema.
- **As caracteristicas manuais superam os pixels crus na VC** (0,844 contra 0,762), e a cor sozinha ja atinge o
  melhor valor: os demais grupos nao acrescentam nada mensuravel. O ganho se concentra em saudavel x branqueado:
  o recall fora da dobra sobe de 0,08 a 0,15 nessas classes. Na CV aninhada so com BHD, o ganho e pequeno mas
  consistente (+0,043, IC [0,003; 0,080]).
- **O teste (239 imagens) nao decide E1 contra E0.** A diferenca e +0,015 com IC [-0,11; 0,15]. Os 24 mortos do
  BHD no teste (7 cenas) pesam muito: o E0 acerta 12 e o E1 7; trocando so essas 24 predicoes, o E1 vai de 0,742
  para 0,766.
- **A classe "morto" depende da fonte.** Os mortos do EILAT sao reconhecidos (recall de 0,97 a 0,99); os do BHD
  quase nunca (0,24 no E0 e 0,46 no E1).

## Requisitos do trabalho e onde estao

| Requisito | Onde |
|---|---|
| Dataset | `kuwaak/coral-health-classification` no Hugging Face, revisao fixada em `configs/pipeline.yaml`; `data/download_dataset.py` |
| Transformacao espacial | redimensionamento por media de area, desrotacao (rotacao/cisalhamento), Gray World, HSV, gaussiano, mediana, Sobel, equalizacao, LBP, morfologia (`src/preprocessing.py`, `src/spatial.py`, `src/texture.py`, `src/segmentation.py`) |
| Transformacao em frequencia | DCT 8x8 por matriz, energia por bandas em zigue-zague, phash (`src/frequency.py`) |
| Compressao | quantizacao JPEG (q = 10, 50, 90), PSNR, taxa de compressao e codificacao de Huffman (`src/frequency.py`, `scripts/compute_compression_stats.py`) |
| Analise descritiva | histogramas, entropia global e local, momentos, momentos circulares do matiz, GLCM (`src/descriptors.py`, `src/texture.py`) |
| Aprendizado visual | Random Forest com busca em grade e validacao cruzada agrupada (`src/models.py`) |
| Todas as imagens | todas as etapas rodam sobre as 1594 imagens do manifest (`src/features.py::extract_dataset`) |
| Imagens pre-processadas no modelo | o vetor de 115 caracteristicas sai das imagens desrotacionadas, reduzidas e balanceadas |
| Resultados visuais e quantitativos | `experiments/eda`, `experiments/figures`, `experiments/results`, notebooks 01-04, dashboard |
| Hiperparametros | grades em `configs/pipeline.yaml`; curva de arvores e mapa max_depth x max_features em `experiments/figures/sensitivity_rf_*`; E7 (Random Forest com e sem PCA) |

## Bibliotecas e implementacao manual

As tecnicas principais estao em NumPy, sem chamar funcoes prontas de processamento de imagens:

- **OpenCV** so le e grava imagens (`src/io_utils.py`).
- **scikit-learn** fica restrito a `src/models.py`, `src/evaluation.py` e `src/splits.py`, e **joblib** a `src/models.py`.
- **scipy**, **scikit-image** e **cv2** aparecem apenas nos testes, como referencia de equivalencia: as
  implementacoes manuais sao comparadas com `cv2.resize`, `cv2.cvtColor`, `scipy.fft.dctn`,
  `skimage.feature.graycomatrix` e `local_binary_pattern`, `skimage.filters.threshold_otsu` etc.

`python tools/check_imports.py` confere essas regras por analise sintatica (AST); o CI roda a verificacao a cada push.

| Tecnica | Funcao | Referencia no teste |
|---|---|---|
| Reducao por media de area / bilinear | `preprocessing.resize_area`, `resize_bilinear` | `cv2.resize` (INTER_AREA / INTER_LINEAR) |
| Desrotacao e desfazer cisalhamento (D-018) | `preprocessing.derotate` | rotacao e cisalhamento sinteticos com `cv2.warpAffine` |
| RGB -> HSV, cinza | `preprocessing.rgb_to_hsv`, `rgb_to_gray` | `cv2.cvtColor` |
| Gray World, compensacao de vermelho | `preprocessing.gray_world`, `red_compensation` | propriedades (medias iguais) |
| Convolucao, gaussiano, mediana, Sobel | `spatial.*` | `scipy.ndimage.convolve`, `cv2.GaussianBlur`, `cv2.medianBlur`, `cv2.Sobel` |
| Equalizacao de histograma | `spatial.equalize_hist` | `cv2.equalizeHist` |
| DCT 2D (blocos 8x8 e inteira) | `frequency.dct2_blocks`, `dct2_full` | `scipy.fft.dctn` |
| Quantizacao JPEG, PSNR, Huffman | `frequency.*` | propriedades e casos conhecidos |
| Histograma, entropia, momentos | `descriptors.*` | `numpy.histogram`, `scipy.stats` (entropy, skew, kurtosis, circmean, circstd) |
| GLCM e propriedades | `texture.glcm`, `glcm_props` | `skimage.feature.graycomatrix` / `graycoprops` |
| LBP uniforme | `texture.lbp` | `skimage.feature.local_binary_pattern` |
| Otsu, erosao, dilatacao | `segmentation.*` | `skimage.filters.threshold_otsu`, `cv2.erode` / `cv2.dilate` |

## Estrutura

```
configs/            pipeline.yaml (toda a configuracao e as decisoes D-001..D-018), labels.yaml
data/               download_dataset.py, build_manifest.py, manifest.csv (as imagens nao sao versionadas)
src/                biblioteca: io_utils, preprocessing, spatial, frequency, descriptors, texture,
                    segmentation, features, splits, models, evaluation, eda, visualize
scripts/            run_eda, compute_compression_stats, extract_features, run_experiments, build_notebooks
notebooks/          01 EDA, 02 transformacoes (galerias), 03 caracteristicas e ablacao, 04 modelos e resultados
experiments/        splits.json, leakage_report.json, eda/, results/, figures/, final_model.joblib
tests/              testes de unidade, equivalencia, vazamento, smoke e reprodutibilidade
app/                dashboard Streamlit (bonus)
paper/              artigo no modelo SBC (LaTeX)
slides/             apresentacao (Beamer)
tools/              check_imports.py
```

## Como executar

Requer Python 3.12. As versoes estao fixadas em `requirements.txt`.

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows; no Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python data/download_dataset.py        # baixa a revisao fixada e extrai em data/raw
python data/build_manifest.py          # manifest, aumentos, grupos de similaridade, divisao, relatorio de vazamento
python scripts/run_eda.py              # tabelas e figuras da EDA, decisao D-001
python scripts/compute_compression_stats.py
python scripts/extract_features.py --n-jobs 8     # todas as configuracoes, com cache em experiments/cache
python scripts/run_experiments.py --n-jobs 12     # E0-E10, hipoteses, figuras e modelo final
python scripts/oof_by_source.py --n-jobs 12       # E9(iv): recall por fonte e classe na VC
python scripts/make_paper_figures.py   # grade de tecnicas + copia figuras para paper/figures
python scripts/build_notebooks.py      # gera e executa os notebooks 01-04

pytest -q                              # testes
python tools/check_imports.py          # regras de bibliotecas
streamlit run app/app.py               # dashboard (pip install streamlit)
```

`run_experiments.py --minimal` roda so o minimo viavel (E0-E4, E5c, E6, E9) e `--skip-nested` pula a CV
aninhada do E9(ii). Com 16 nucleos, extracao e experimentos completos levam da ordem de dezenas de minutos.

## Protocolo

1. **Manifest e limpeza.** Rotulo e fonte vem do nome do arquivo. Duplicatas exatas sao removidas; quando os
   rotulos conflitam, todas as copias saem.
2. **Aumentos embutidos (D-018).** 85% das imagens BHD sao copias rotacionadas ou cisalhadas de outras imagens,
   com cantos pretos. `derotate` estima a geometria pelos cantos pretos (vertices do quadrado girado; para
   cisalhamento, as bordas do paralelogramo) e reamostra so o conteudo valido. Isso evita o atalho dos cantos
   pretos, cuja proporcao varia por classe, e permite reconhecer as copias.
3. **Grupos de similaridade.** O phash e calculado na imagem canonica, e a distancia e o minimo sobre as 8
   versoes diedrais (rotacoes de 90 graus e espelhos). Os grupos sao as componentes conexas com distancia
   <= tau = 12, valor tirado do vale do histograma de pares. Quase-duplicatas (<= 6 bits) com rotulos diferentes
   sao removidas.
4. **Divisao.** StratifiedGroupKFold(20) por grupo: 14 dobras para treino, 3 para validacao e 3 para teste. Nenhum
   grupo aparece em dois conjuntos.
5. **Modelo.** Pipeline sklearn com VarianceThreshold, filtro de correlacao (|r| > 0,95), padronizacao, PCA
   opcional e Random Forest. A busca em grade usa CV agrupada de 5 dobras no treino, com F1 macro como criterio.
   Depois o modelo e reajustado em treino + validacao e avaliado uma unica
   vez no teste.
6. **Incerteza.** O IC 95% do F1 macro no teste vem de bootstrap por grupo (1000 reamostragens); as diferencas
   entre experimentos usam bootstrap pareado.

## Experimentos

| Id | O que mede |
|---|---|
| E0 | Baseline: pixels crus RGB 32x32 |
| E1-E5a | Adicao incremental: cor, + estatistica e entropia, + textura, + frequencia, + bordas |
| E5b | Vetor completo calculado so dentro da mascara do coral (Otsu em V + morfologia) |
| E5c | Ablacao leave-one-group-out sobre o vetor completo |
| E6 | Sem Gray World |
| E7 | Random Forest com e sem PCA |
| E8a/b/c | Pre-filtros: gaussiano, mediana, equalizacao de V |
| E9 | Atalhos: (i) classificador trivial (fonte, tamanho, brilho), (ii) so BHD com CV aninhada, (iii) erro por fonte no teste, (iv) recall por fonte e classe na VC |
| E10 | Sem desrotacao (D-018): quanto os cantos pretos inflariam o resultado |
| H1-H4 | Hipoteses: energia DCT baixa em mortos, efeito do Gray World, atalho de fonte, desempenho intra-fonte |

## Decisoes de projeto

| Id | Decisao |
|---|---|
| D-001 | Imagens em 64x64: o EILAT tem 100% das imagens em 64x64, e nenhuma imagem e ampliada |
| D-002 | Baseline E0 em RGB 32x32 |
| D-003 | Divisao agrupada e estratificada em 20 dobras (70/15/15) |
| D-004 | Semente 42 em todo o pipeline |
| D-005/D-006 | HSV com H em graus; cinza com pesos BT.601, quantizado em 8 bits |
| D-007/D-008/D-014 | GLCM com 32 niveis, d = 1 e 4 angulos; LBP uniforme (8,1) e (16,2), este compactado em 10 bins |
| D-009 | DCT 8x8 com quantizacao JPEG q = 50 para as caracteristicas e q = 10/50/90 para a analise de compressao |
| D-010 | Com uma unica familia de modelos (Random Forest), nao ha desempate entre modelos; na branch `main` valia "SVM linear < KNN < SVM RBF" |
| D-013/D-015 | Corte central quadrado; reducao por media de area (sem aliasing) |
| D-016 | CV aninhada para o E9(ii) |
| D-017/D-018 | Grupos por phash com tau limitado a 3% das imagens por grupo; phash da imagem canonica, invariante a rotacoes de 90 graus e espelhos |

## Desvios em relacao a spec

- **D-018 e nova.** A EDA revelou copias aumentadas (rotacao e cisalhamento com cantos pretos) que o phash simples
  nao ligava: 86% dos pares de copias ficavam a mais de 20 bits. Uma primeira rodada de experimentos teve vazamento
  entre treino e teste e foi descartada. A D-018 inclui a desrotacao, o phash canonico com minimo diedral, tau = 12
  (antes 8), a remocao de quase-duplicatas com rotulos conflitantes e o experimento E10.
- **Vazamento residual.** Copias com zoom ou deslocamento entre fontes nao sao ligadas pelo phash. A auditoria
  independente por assinatura de cor (`experiments/eda/residual_leak_audit.csv` e `residual_leak_pairs.png`)
  encontra poucos casos.
- **Codigo extra.** `scripts/` concentra os pontos de entrada, e `src/eda.py` e `src/visualize.py` foram
  separados dos notebooks para que estes so chamem funcoes de `src/`.
- **Formato do dataset.** O dataset vem em um `.zip` com PNG (BU/BHD) e JPEG (EILAT).
- **Testes separados.** `test_cache.py`, `test_compression_stats.py` e `test_model_io.py` estao em arquivos proprios.

## Artigo e slides

- `paper/main.tex` usa o modelo da SBC. Para compilar, coloque `sbc-template.sty` e `sbc.bst` (pacote oficial
  da SBC) em `paper/`, ou use o modelo "SBC Conferences Template" no Overleaf com `main.tex`, `refs.bib` e a pasta
  `figures/`. As figuras sao geradas por `scripts/make_paper_figures.py`.
- `slides/slides.tex` (Beamer) usa as mesmas figuras de `paper/figures`.
- Antes de entregar, preencha os nomes dos autores no artigo e nos slides.

## Dashboard (bonus)

`streamlit run app/app.py` (depois de `pip install -r app/requirements.txt`). O app recebe uma imagem, mostra
cada etapa do pipeline (desrotacao, reducao, Gray World, HSV, Sobel, DCT, mascara) e exibe a classe prevista com
as probabilidades e as caracteristicas mais atipicas da imagem. Para hospedar no Streamlit Community Cloud,
aponte para `app/app.py`; o modelo `experiments/final_model.joblib` e versionado.

## Limitacoes

- Fonte e classe se confundem: todo EILAT e morto e todo BU e saudavel ou branqueado. O E9 e o H3 medem esse atalho.
- O conjunto efetivo e pequeno: 1594 imagens, mas so 623 grupos de cenas distintas.
- Os rotulos vem do nome do arquivo e tem ruido: ha copias da mesma cena com rotulos diferentes, removidas
  quando a distancia e pequena.

## Equipe e contribuicoes

<!-- Preencher: nomes e o que cada integrante fez. -->
