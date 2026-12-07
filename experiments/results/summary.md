# Resultados dos experimentos

F1 macro: media da validacao cruzada agrupada no treino (cv), validacao (val) e teste com IC 95% por bootstrap por grupo.

| experiment | description | n_features | best_model | cv_f1 | cv_std | val_f1 | test_f1 | test_ci_lo | test_ci_hi | test_acc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E0 | Pixels crus RGB 32x32 (sem Gray World) | 3072 | svm_rbf | 0.773 | 0.048 | 0.864 | 0.789 | 0.684 | 0.882 | 0.791 |
| E1 | Cor (HSV) | 55 | svm_rbf | 0.843 | 0.028 | 0.840 | 0.693 | 0.582 | 0.797 | 0.703 |
| E2 | Cor + estatistica + entropia | 67 | svm_rbf | 0.850 | 0.037 | 0.837 | 0.754 | 0.636 | 0.862 | 0.766 |
| E3 | E2 + textura | 103 | svm_rbf | 0.854 | 0.019 | 0.808 | 0.718 | 0.601 | 0.823 | 0.728 |
| E4 | E3 + frequencia | 112 | svm_rbf | 0.847 | 0.024 | 0.823 | 0.720 | 0.601 | 0.828 | 0.732 |
| E5c-color | E4 sem Cor | 57 | svm_rbf | 0.812 | 0.053 | 0.866 | 0.701 | 0.583 | 0.808 | 0.711 |
| E5c-stats | E4 sem Estatistica | 106 | svm_rbf | 0.842 | 0.028 | 0.871 | 0.758 | 0.638 | 0.865 | 0.770 |
| E5c-entropy | E4 sem Entropia | 106 | svm_rbf | 0.840 | 0.046 | 0.844 | 0.743 | 0.637 | 0.839 | 0.762 |
| E5c-texture | E4 sem Textura | 76 | svm_rbf | 0.860 | 0.027 | 0.863 | 0.804 | 0.704 | 0.896 | 0.816 |
| E5c-frequency | E4 sem Frequencia | 103 | svm_rbf | 0.854 | 0.019 | 0.808 | 0.718 | 0.601 | 0.823 | 0.728 |
| E6 | E4 sem Gray World | 112 | svm_rbf | 0.827 | 0.041 | 0.850 | 0.804 | 0.694 | 0.898 | 0.816 |
| E9i | Trivial: fonte, largura, altura, brilho | 6 | svm_linear | 0.656 | 0.040 | 0.715 | 0.632 | 0.535 | 0.730 | 0.615 |

## Ablacao por grupo (E5c)

| group | drop | drop_lo | drop_hi | cv_drop |
| --- | --- | --- | --- | --- |
| Cor | 0.019 | -0.060 | 0.101 | 0.035 |
| Estatistica | -0.038 | -0.121 | 0.038 | 0.005 |
| Entropia | -0.023 | -0.116 | 0.051 | 0.007 |
| Textura | -0.084 | -0.182 | -0.004 | -0.013 |
| Frequencia | 0.002 | -0.011 | 0.014 | -0.007 |

## Erro por fonte (E9 iii)

| experiment | source | n | accuracy | recall_healthy | n_healthy | recall_bleached | n_bleached | recall_dead | n_dead |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E0 | BHD | 160 | 0.762 | 0.850 | 80 | 0.696 | 56 | 0.625 | 24 |
| E0 | BU | 39 | 0.718 | 0.789 | 19 | 0.650 | 20 | nan | 0 |
| E0 | EILAT | 40 | 0.975 | nan | 0 | nan | 0 | 0.975 | 40 |
| E4 | BHD | 160 | 0.669 | 0.925 | 80 | 0.589 | 56 | 0.000 | 24 |
| E4 | BU | 39 | 0.718 | 0.842 | 19 | 0.600 | 20 | nan | 0 |
| E4 | EILAT | 40 | 1.000 | nan | 0 | nan | 0 | 1.000 | 40 |
| E3 | BHD | 160 | 0.662 | 0.900 | 80 | 0.607 | 56 | 0.000 | 24 |
| E3 | BU | 39 | 0.718 | 0.842 | 19 | 0.600 | 20 | nan | 0 |
| E3 | EILAT | 40 | 1.000 | nan | 0 | nan | 0 | 1.000 | 40 |
| E9i | BHD | 160 | 0.519 | 0.700 | 80 | 0.482 | 56 | 0.000 | 24 |
| E9i | BU | 39 | 0.615 | 0.579 | 19 | 0.650 | 20 | nan | 0 |
| E9i | EILAT | 40 | 1.000 | nan | 0 | nan | 0 | 1.000 | 40 |

## Hipoteses e controles

```json
{
  "minimal": true,
  "best_input": "E3",
  "G2": {
    "best": "E3",
    "diff_vs_E0": -0.07117361852688209,
    "ci_lo": -0.18185874590514506,
    "ci_hi": 0.038582742343289435,
    "outcome": "nao comprovado"
  },
  "E6": {
    "from": "E4",
    "gray_world_gain": -0.08471936125159196,
    "ci_lo": -0.1975803016920399,
    "ci_hi": 0.028973069287574697
  },
  "H3": {
    "E4_minus_trivial": 0.08800468799935313,
    "ci_lo": -0.00046006591612399953,
    "ci_hi": 0.16408905130923473,
    "outcome": "inconclusivo"
  },
  "H1": {
    "treino": {
      "dead_minus": {
        "healthy": {
          "diff": -0.0028140236660826323,
          "ci_lo": -0.02546326446193526,
          "ci_hi": 0.018436720013590344
        },
        "bleached": {
          "diff": -0.00692564254752992,
          "ci_lo": -0.034772339094312425,
          "ci_hi": 0.016680606525579622
        }
      },
      "outcome": "nao confirmada / inconclusiva"
    },
    "treino_BHD": {
      "dead_minus": {
        "healthy": {
          "diff": 0.013410369109816744,
          "ci_lo": -0.021469785195523904,
          "ci_hi": 0.048760258506487165
        },
        "bleached": {
          "diff": 0.0036276917496784744,
          "ci_lo": -0.03490776563970415,
          "ci_hi": 0.040392421217332095
        }
      },
      "outcome": "nao confirmada / inconclusiva"
    }
  },
  "H2": {
    "com_gray_world": {
      "S_bleached_minus_healthy": {
        "diff": -0.20060183641165524,
        "ci_lo": -0.23673950462801954,
        "ci_hi": -0.16406414667247482
      },
      "V_bleached_minus_healthy": {
        "diff": 0.020905485553762926,
        "ci_lo": -0.007926641660813574,
        "ci_hi": 0.04844550375461046
      },
      "S_menor": true,
      "V_maior": false,
      "outcome": "parcial"
    },
    "sem_gray_world": {
      "S_bleached_minus_healthy": {
        "diff": -0.21145213239765737,
        "ci_lo": -0.24681092999216991,
        "ci_hi": -0.1756040248157812
      },
      "V_bleached_minus_healthy": {
        "diff": -0.0004094088262098783,
        "ci_lo": -0.026439846595791835,
        "ci_hi": 0.025593750101565685
      },
      "S_menor": true,
      "V_maior": false,
      "outcome": "parcial"
    }
  },
  "final_model": {
    "experiment": "E3",
    "cv_f1": 0.8537858921338755,
    "test_f1": 0.7177811160589206
  },
  "seconds": 620.2
}
```