# Estudos Complementares para o TCC — RotaSegura

- **Tempo total dos 6 estudos**: `556.4s`

## 1. Estudo de Ablação (k=0 limpo vs. k=2 vibração real)
| configuracao | k_vibracao | AP | AP_so_quedas | f1 | precisao | recall_evento | FA_por_hora | brier | ece |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A) Baseline (sem Sub-5Hz, Sel., Aug., Calib.) | 0.0000 | 0.9907 | 0.9972 | 0.9785 | 1.0000 | 0.9634 | 0.0000 | 0.0006 | 0.0014 |
| A) Baseline (sem Sub-5Hz, Sel., Aug., Calib.) | 2.0000 | 0.9737 | 0.9913 | 0.9625 | 1.0000 | 0.9512 | 0.0000 | 0.0015 | 0.0030 |
| B) + Sub-5Hz + Seleção Anti-Viés | 0.0000 | 0.9900 | 0.9963 | 0.9632 | 0.9812 | 0.9756 | 0.4856 | 0.0008 | 0.0031 |
| B) + Sub-5Hz + Seleção Anti-Viés | 2.0000 | 0.9658 | 0.9959 | 0.8687 | 0.9847 | 0.8659 | 0.4856 | 0.0022 | 0.0046 |
| C) + Augmentation de Vibração (treino) | 0.0000 | 0.9904 | 0.9981 | 0.9755 | 0.9938 | 0.9756 | 0.2428 | 0.0007 | 0.0046 |
| C) + Augmentation de Vibração (treino) | 2.0000 | 0.9828 | 0.9956 | 0.9723 | 0.9937 | 0.9756 | 0.2428 | 0.0008 | 0.0046 |
| D) Pipeline Completo (+ Calibração & Limiar) | 0.0000 | 0.9903 | 0.9975 | 0.9755 | 0.9938 | 0.9756 | 0.2428 | 0.0005 | 0.0004 |
| D) Pipeline Completo (+ Calibração & Limiar) | 2.0000 | 0.9833 | 0.9953 | 0.9723 | 0.9937 | 0.9756 | 0.2428 | 0.0005 | 0.0004 |

## 2 & 3. Passo de Janela (`1.0s` vs `0.5s`) e Pós-Processamento Temporal (Debounce / Histerese)
| cenario | passo_s | debounce_consec | histerese_baixo | n_janelas | pct_ambiguas | AP | f1 | precisao | recall_evento | eventos_detectados | latencia_mediana_s | FA_por_hora | fp | fn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| passo=1.0s | sem debounce | 1.0000 | 1 | NaN | 15281 | 0.8600 | 0.9903 | 0.9755 | 0.9938 | 0.9756 | 80 | 1.0068 | 0.2428 | 1 | 7 |
| passo=0.5s | sem debounce | 0.5000 | 1 | NaN | 30462 | 0.7100 | 0.9918 | 0.9765 | 0.9968 | 0.9878 | 81 | 0.5088 | 0.2432 | 1 | 14 |
| passo=0.5s | debounce=2 janelas | 0.5000 | 2 | NaN | 30462 | 0.7100 | 0.9918 | 0.9079 | 1.0000 | 0.9634 | 79 | 1.0088 | 0.0000 | 0 | 55 |
| passo=0.5s | debounce=2 + histerese(0.25) | 0.5000 | 2 | 0.2500 | 30462 | 0.7100 | 0.9918 | 0.9097 | 1.0000 | 0.9634 | 79 | 1.0088 | 0.0000 | 0 | 54 |
| passo=0.5s | debounce=3 janelas | 0.5000 | 3 | NaN | 30462 | 0.7100 | 0.9918 | 0.7437 | 1.0000 | 0.9146 | 75 | 1.5087 | 0.0000 | 0 | 133 |

## 4. Holdout Externo (80/20) e Generalização Cross-Device (`motorola one` -> `23129RA5FL`)
| experimento | n_sessoes_teste | n_janelas_teste | limiar | AP | f1 | precisao | recall_evento | eventos_detectados | n_eventos | FA_por_hora | fp | fn | brier | ece |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Holdout Externo 80/20 (22 sessões intocadas) | 22 | 3208 | 0.3500 | 0.9844 | 0.9706 | 0.9706 | 1.0000 | 16 | 16 | 1.1461 | 1 | 1 | 0.0006 | 0.0009 |
| Cross-Device Normal (motorola one -> 23129RA5FL, 5 sessões) | 5 | 272 | 0.5000 | NaN | 0.0000 | NaN | NaN | 0 | 0 | 0.0000 | 0 | 0 | 0.0000 | 0.0005 |

## 5. Benchmark de Inferência Embarcada (single-thread, janela de 2,0 s)
| estagio | media_ms | p50_ms | p95_ms | p99_ms | pct_orcamento_500ms | tamanho_modelo_kb | pico_ram_inferencia_kb |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1. Filtragem causal + canais | 4.512 | 4.462 | 4.770 | 5.342 | 0.900 | 773.600 | 752.800 |
| 2. Extração de features (29 sel.) | 29.880 | 29.711 | 31.552 | 34.548 | 5.980 | 773.600 | 752.800 |
| 3. Inferência RF + Platt (1 thread) | 30.537 | 30.230 | 32.337 | 35.846 | 6.110 | 773.600 | 752.800 |
| TOTAL por janela de 2,0s | 64.930 | 64.355 | 68.606 | 72.612 | 12.990 | 773.600 | 752.800 |

## 6. Avaliação Separada e Sem Vazamento de `Sinteticos/`
| cenario | n_sinteticos_total_anotados | n_sinteticos_avaliados_sem_vazamento | n_sinteticos_com_mae_mapeada | n_janelas_avaliadas | AP | f1 | precisao | recall_janela | recall_evento | eventos_detectados | n_eventos | brier | ece |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Sinteticos/ isolados (0% sessões-mãe no treino) | 42 | 42 | 1 | 568 | 0.9447 | 0.9630 | 0.9750 | 0.9512 | 0.9524 | 40 | 42 | 0.0112 | 0.0096 |

## Figuras Geradas (300 DPI)
- `outputs\figures\11_estudo_ablacao.png`
- `outputs\figures\12_passo_e_debounce.png`
- `outputs\figures\13_benchmark_embarcado.png`