# Relatório de Melhorias de Produção e Robustez — RotaSegura

- **Tempo de execução**: `65.6s`
- **Modelo final (`passo_s = 0,5s`)**: `outputs\models\modelo_final_05s.joblib`
- **Exportação portátil (max|diff| vs. scikit-learn)**: `4.69e-11`
  - JSON: `outputs\models\rotasegura_model_portable.json` (779.4 KB)
  - Kotlin (Android): `outputs\models\RotaSeguraFallDetector.kt` (377.0 KB)
  - C99 (Embarcado/JNI): `outputs\models\rotasegura_model.h` (363.1 KB)

## 1. Benchmark de Inferência Otimizada (Extrator NumPy + Motor Portátil)
| estagio | media_ms | p50_ms | p95_ms | p99_ms | pct_orcamento_500ms | pico_ram_kb |
| --- | --- | --- | --- | --- | --- | --- |
| 1. Filtragem causal + canais | 4.303 | 4.274 | 4.523 | 4.855 | 0.860 | 118.800 |
| 2. Extrator rápido (29 features NumPy) | 3.240 | 3.209 | 3.370 | 3.867 | 0.650 | 118.800 |
| 3. Inferência portátil (Python puro, 200 árvores) | 1.306 | 1.293 | 1.375 | 1.476 | 0.260 | 118.800 |
| TOTAL OTIMIZADO por janela de 2,0s | 8.849 | 8.785 | 9.256 | 9.968 | 1.770 | 118.800 |

## 2. Teste de Estresse em Hard Negatives (Reais + Adversariais + Watchdog)
| cenario | n_janelas | p_max | p_mediana | fp_debounce_1 | fp_debounce_2 | status_watchdog |
| --- | --- | --- | --- | --- | --- | --- |
| Reais Normal — Top 50 picos de |Acc| (lombadas/buracos reais, OOF) | 50 | 0.0741 | 0.0005 | 0 | 0 | OK |
| Reais Normal — Top 50 picos de |Jerk| (impactos bruscos reais, OOF) | 50 | 0.0741 | 0.0005 | 0 | 0 | OK |
| Adversarial — Lombada vertical forte (12 m/s², sem tombamento) | 1 | 0.0093 | 0.0093 | 0 | 0 | OK |
| Adversarial — Buraco seco + vibração 15 Hz (16 m/s²) | 1 | 0.0004 | 0.0004 | 0 | 0 | OK |
| Adversarial — Frenagem brusca (-8 m/s² longitudinal) | 1 | 0.0062 | 0.0062 | 0 | 0 | OK |
| Adversarial — Curva inclinada 25° com retorno | 1 | 0.0007 | 0.0007 | 0 | 0 | OK |
| Adversarial — Retirar celular do suporte (40° lento, sem impacto) | 1 | 0.4939 | 0.4939 | 1 | 0 | PRE_ALERTA_IMU |
| Watchdog — Dropout de 500 ms no sensor | 1 | NaN | NaN | 0 | 0 | SENSOR_DROPOUT |

## 3. Resumo dos Dropouts `Q(30)` e `Q(77)`
| session_id | sensor | evento_ini_s | evento_fim_s | evento_dur_s | gap_ini_s | gap_fim_s | gap_dur_s | sobreposicao_gap_evento_s | pct_evento_coberto_pelo_gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q(30) | Accelerometer | 6.310 | 7.229 | 0.919 | 7.194 | 7.333 | 0.138 | 0.035 | 3.800 |
| Q(77) | Accelerometer | 5.923 | 7.065 | 1.142 | 6.873 | 6.981 | 0.107 | 0.107 | 9.400 |