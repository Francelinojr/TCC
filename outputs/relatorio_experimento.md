# Relatório de Experimento — RotaSegura

- **Versão do pacote**: `0.2.0`
- **Dataset**: `C:\Users\junio\OneDrive\Área de Trabalho\rotasegura_revisao\Dataset`
- **Taxa de amostragem alvo**: `100.0 Hz` | **Janela**: `2.0s` | **Passo**: `1.0s`
- **Alinhamento**: `max_gap_s=0.05s`, `align_tol_s=0.05s`, `anti_aliasing=True`
- **Sintéticos**: `ignorar` | **Calibração**: `platt` | **Sementes CV**: `[0, 1, 2]` | **Folds**: `5`

## 1. Resumo dos Dados e Anotações
- **Gravações carregadas**: 110 (Normal=28, Quedas=82, Sinteticos=0)
- **Fontes de anotação**: `{'sessao': 82, 'nao_aplicavel': 28}`
- **Janelas totais**: 15281 (Positivas=166, Negativas=14984, Ambíguas=131, Excluídas=0)

## 2. Comparação de Modelos (StratifiedGroupKFold sem vazamento)
| modelo | score_composto | AP_mean | AP_so_quedas_mean | f1_mean | recall_evento_mean | FA_por_hora_mean | brier_mean | ece_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RF_Rasa_Regularizada | 0.9724 | 0.9898 | 0.9973 | 0.9724 | 0.9756 | 0.3238 | 0.0005 | 0.0003 |
| LogReg_L2 | 0.9618 | 0.9805 | 0.9954 | 0.9664 | 0.9797 | 0.4856 | 0.0006 | 0.0003 |
| HistGB_Regularizado | 0.9377 | 0.9815 | 0.9960 | 0.9605 | 0.9756 | 1.0522 | 0.0006 | 0.0006 |

### Modelo Vencedor: `RF_Rasa_Regularizada`
- **Limiar de consenso (mediana dos folds)**: `0.4500`
- **Features de consenso (29)**: `acc_mag__band_low_ratio, acc_mag__crest, acc_mag__min, acc_mag__range, acc_mag__spec_entropy, acc_mag_low__skew, corr__acc_mag__gyr_mag, corr__acc_mag_low__gyr_mag_low, delta_gra_angle__max, delta_gra_angle__mean, gra_rate__kurt, gra_rate__skew, gyr_mag__iqr, gyr_mag__median, gyr_mag__min, gyr_mag__skew, gyr_mag__spec_centroid, gyr_mag__spec_entropy, gyr_mag__std, gyr_mag_low__kurt, gyr_mag_low__skew, jerk_mag__crest, jerk_mag__min, jerk_mag__var, jerk_mag_low__crest, jerk_mag_low__kurt, jerk_mag_low__median, jerk_mag_low__min, jerk_mag_low__std`

## 3. Matriz de Confusão OOF (Modelo Vencedor)
| Classe Real | Pred_NaoQueda (0) | Pred_Queda (1) |
| --- | --- | --- |
| Real_NaoQueda (0) | 14982 | 2 |
| Real_Queda (1) | 9 | 157 |

## 4. Análise de Erros OOF (sem descarte de amostras)
- **Janelas com erro OOF**: FP=2, FN=9
- **Eventos de queda não detectados**: 2 de 82

## 5. Stress-Test de Robustez à Vibração
| modelo | k | AP | f1 | recall_evento | FA_por_hora | brier | ece |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RF_Rasa_Regularizada | 0.0000 | 0.9903 | 0.9755 | 0.9756 | 0.2428 | 0.0005 | 0.0004 |
| RF_Rasa_Regularizada | 0.5000 | 0.9824 | 0.9723 | 0.9756 | 0.2428 | 0.0005 | 0.0003 |
| RF_Rasa_Regularizada | 1.0000 | 0.9821 | 0.9723 | 0.9756 | 0.2428 | 0.0005 | 0.0005 |
| RF_Rasa_Regularizada | 2.0000 | 0.9887 | 0.9723 | 0.9756 | 0.2428 | 0.0006 | 0.0003 |
| RF_Rasa_Regularizada | 3.0000 | 0.9852 | 0.9723 | 0.9756 | 0.2428 | 0.0005 | 0.0005 |
