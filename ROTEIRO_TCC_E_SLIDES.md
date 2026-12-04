# Roteiro de Capítulos, Slides e Figuras para o TCC — RotaSegura

Este guia organiza **onde inserir cada uma das 14 figuras** (todas em `outputs/figures/`, 300 DPI) e os **números reais validados** (versão `0.2.0`, zero vazamento) tanto na monografia quanto nos slides da defesa.

> **Regra de ouro para o texto**: utilize **apenas** os resultados gerados em `outputs/` (nunca misture métricas antigas do notebook `Untitled59.ipynb`).

---

## Parte 1 — Estrutura Recomendada da Monografia (Capítulos e Figuras)

### Capítulo 1 — Introdução
- **Contexto e motivação**: acidentes motociclísticos e tempo de resposta ao socorro.
- **Objetivo geral**: detectar quedas simuladas de smartphones em contexto de pilotagem de motocicletas a partir de sinais inerciais (`Accelerometer`, `Gyroscope`, `Gravity`), superando gaps temporais, viés de contexto (*shortcut learning*), redundância extrema entre atributos e colapso sob vibração.
- **Contribuições principais**:
  1. Pipeline modular, auditável e reproduzível sem vazamento de dados;
  2. Seleção anti-viés + filtragem sub-5 Hz + augmentation de vibração real exclusivo do treino;
  3. Validação rigorosa (CV agrupado 5×3, ablação, stress-test até `k=3,0`, holdout externo 80/20, cross-device, hard negatives e sintéticos isolados);
  4. Motor em tempo real com Watchdog de dropout (`8,85 ms/janela`, `118,8 KB` RAM) e exportação nativa em **Kotlin (Android)** e **C99**.

### Capítulo 2 — Fundamentação Teórica e Trabalhos Relacionados
- Sensores inerciais (MEMS: acelerômetro, giroscópio, vetor gravidade) e características físicas de quedas vs. vibração de motocicletas (`> 5 Hz`).
- Janelamento deslizante, reamostragem com anti-aliasing (`resample_poly`) e filtragem Butterworth causal.
- Validação cruzada agrupada (`StratifiedGroupKFold`), calibração de probabilidades (Platt scaling, Brier, ECE) e métricas orientadas a eventos (`Recall Evento`, `FA/h`).

### Capítulo 3 — Materiais e Métodos (Arquitetura RotaSegura)
- **Dataset real utilizado**: `110` gravações reais (`28` `Normal` em 2 aparelhos — `motorola one` [23] e `23129RA5FL` [5] — e `82` `Quedas`, 100% associadas às anotações locais `Q(k)/anotacoes.csv`), gerando `15.281` janelas (`passo=1,0s`) / `30.462` janelas (`passo=0,5s`). As `43` gravações em `Sinteticos/` (`42` anotadas) são mantidas separadas para avaliação isolada sem vazamento.
- **Correções metodológicas da auditoria**: tabela resumindo os 12 pontos de `REVISAO_TECNICA.md` (associação local de anotações, rotulagem temporal por sobreposição, alinhamento com tolerância `50 ms`, quebra em `68` gaps sem apagar amostras congeladas, eliminação de undersampling global e remoção da filtragem de erros OOF).
- **Engenharia de atributos e anti-viés**: 7 canais invariantes (incluindo banda sub-5 Hz), `delta_gra_angle` com deadzone física de 15°, características espectrais (FFT) e `AntiBiasDeduplicatingSelector` (`AUC_contexto <= 0,75`, clusters `|r| >= 0,90`) reduzindo `98 → 29` features.
- **Augmentation exclusivo do treino e calibração**: `BancoVibracao` (vibração `> 5 Hz` das corridas `Normal` do próprio fold de treino com rotação 3D aleatória) + calibração Platt e otimização de limiar no CV interno.

### Capítulo 4 — Resultados Experimentais e Discussão

| Subseção do Capítulo 4 | Figura(s) em `outputs/figures/` | Tabela de Apoio | Mensagem Principal |
| :--- | :--- | :--- | :--- |
| **4.1 Comparação de Modelos (CV 5×3)** | `04_comparacao_modelos.png`<br>`05_estabilidade_folds.png` | `outputs/metrics/02_comparacao_modelos.csv` | `RF_Rasa_Regularizada` vence (`AP=0,9898`, `AP_so_quedas=0,9973`, `F1=0,9724`, `Recall Evento=97,56%`, `FA/h=0,32`, `ECE=0,0003`) com baixa variância nos 15 folds. |
| **4.2 Matriz de Confusão, PR e Calibração** | `matriz_confusao.png`<br>`curva_pr.png`<br>`curva_calibracao.png` | `outputs/metrics/05_matriz_confusao.csv` | `14.982 TN`, `2 FP`, `9 FN`, `157 TP` em `15.150` janelas válidas; excelente calibração (`Brier=0,0005`, `ECE=0,0003`). |
| **4.3 Separação de Probabilidades e Limiar** | `08_distribuicao_probabilidades_oof.png`<br>`09_tradeoff_limiar.png` | `outputs/predictions/predicoes_oof_vencedor.csv` | Clara separação entre `Normal`, `Quedas Pré/Pós` e `Quedas Evento`; justificativa do ponto de operação (`limiar ≈ 0,45`). |
| **4.4 Interpretabilidade Física e Caso Temporal** | `07_importancia_features.png`<br>`10_exemplo_temporal_queda.png` | `outputs/models/manifesto_experimento.json` | Dominância de atributos físicos coerentes (gravidade, sub-5 Hz, espectral e jerk) e detecção precisa sobre a gravação real `Q(1)`. |
| **4.5 Estudo de Ablação e Robustez à Vibração** | `11_estudo_ablacao.png`<br>`06_stress_test_vibracao.png` | `outputs/tcc_estudos/01_ablacao.csv`<br>`outputs/metrics/07_stress_test_vibracao.csv` | Sem augmentation, `F1 (k=2)` cai para `0,8687`; com augmentation sobe para `0,9723` (+10,4 p.p.) e resiste até `k=3,0` (`AP=0,9852`, `0,24 FA/h`). Calibração reduz ECE em 11×. |
| **4.6 Passo de Janela (`0,5s`) e Debounce** | `12_passo_e_debounce.png` | `outputs/tcc_estudos/02_passo_e_debounce.csv` | `passo=0,5s` reduz latência pela metade (`1,01s → 0,51s`) e sobe Recall Evento para **98,78% (81/82)**; `debounce=2` zera falsos alarmes (`FA/h=0,00`, `FP=0`). |
| **4.7 Análise de Erros e Dropouts (`Q(30)` e `Q(77)`)** | `14_analise_dropouts_Q30_Q77.png` | `outputs/tcc_estudos/06_analise_dropouts_Q30_Q77.md` | Os únicos 2 eventos perdidos com `passo=1,0s` sofreram dropouts de `138 ms` e `107 ms` nos 3 sensores durante a queda. Nas 80 quedas sem truncamento por gap: **80/80 (100%)**. |
| **4.8 Generalização Externa, Hard Negatives e Sintéticos** | *(tabelas diretas)* | `outputs/tcc_estudos/03_holdout_e_dispositivos.csv`<br>`outputs/tcc_estudos/08_teste_hard_negatives.csv`<br>`outputs/tcc_estudos/05_avaliacao_sinteticos.csv` | Holdout 80/20: **16/16 quedas (100%)**, `F1=0,9706`; Cross-Device (`23129RA5FL`): **0 FP**; Hard Negatives (Top 50 picos reais + lombada/buraco/frenagem): **0 FP**; `Sinteticos/` isolados: **40/42 (95,24%)**, `F1=0,9630`. |
| **4.9 Viabilidade Embarcada e Exportação Mobile** | `13_benchmark_embarcado.png` | `outputs/tcc_estudos/04_benchmark_embarcado.csv`<br>`outputs/tcc_estudos/07_benchmark_otimizado.csv` | Pipeline otimizado roda em **`8,85 ms/janela`** (`1,77%` de `500 ms`), `118,8 KB` RAM, com exportação nativa em Kotlin (`377 KB`) e C99 (`363 KB`) com `max|diff|=4,69e-11`. |

### Capítulo 5 — Conclusão, Limitações e Trabalhos Futuros
- **Limitações transparentes**: quedas simuladas; `Metadata.csv` presente apenas em `Normal/` (2 aparelhos).
- **Trabalhos futuros**: coleta multi-piloto/multi-moto com `Metadata.csv` em todas as sessões, validação em campo do Estágio 2 (GPS + contagem regressiva cancelável no app) e comparação com redes 1D-CNN/TCN quantizadas (INT8/TFLite) quando houver maior volume de dados.

---

## Parte 2 — Roteiro de Apresentação (13 Slides — 15 a 20 min)

| Slide | Título | Tempo | Conteúdo / Figura |
| :---: | :--- | :---: | :--- |
| **1** | Capa — RotaSegura | 0:30 | Título, autor, orientador, instituição e objetivo em 1 frase. |
| **2** | Problema e Motivação | 1:30 | Risco em acidentes de moto + os 4 desafios técnicos (gaps, viés de contexto suporte vs. mão, redundância, colapso sob vibração). |
| **3** | Auditoria Inicial e Correções | 1:30 | Como a auditoria salvou a validade científica do TCC (anotações locais `Q(k)`, rotulagem temporal real, zero vazamento, remoção da filtragem de erros OOF). |
| **4** | Arquitetura do Pipeline | 1:30 | Fluxo completo: Sensores (`100 Hz`, anti-aliasing, anti-gap) → Filtros causais (20 Hz e 5 Hz) → Janelas (`2,0s`, passo `0,5s`) → Seleção Anti-Viés (`98 → 29`) → Augment só no treino → `RF_Rasa` + Platt. |
| **5** | Comparação de Modelos & Estabilidade | 1:30 | Figuras `04_comparacao_modelos.png` e `05_estabilidade_folds.png` (`RF_Rasa_Regularizada`: `AP=0,9898`, `F1=0,9724`, `97,56%` Recall Evento, `0,32 FA/h`). |
| **6** | Matriz de Confusão, PR e Calibração | 1:30 | Figuras `matriz_confusao.png` e `curva_calibracao.png` (`14.982 TN`, `2 FP`, `9 FN`, `157 TP`, `ECE=0,0003`). |
| **7** | Interpretabilidade Física e Caso Real | 1:30 | Figuras `07_importancia_features.png` e `10_exemplo_temporal_queda.png` (por que o modelo entende a física da queda na gravação `Q(1)`). |
| **8** | Estudo de Ablação (Prova do Método) | 1:30 | Figura `11_estudo_ablacao.png` (+10,4 p.p. em `F1` sob vibração `k=2` com augmentation; redução de 11× no `ECE` com Platt). |
| **9** | Stress-Test de Vibração (`k=0..3`) | 1:00 | Figura `06_stress_test_vibracao.png` (desempenho estável até 3× a vibração real de pilotagem, `0,24 FA/h`). |
| **10** | Passo `0,5s`, Debounce e Hard Negatives | 1:30 | Figura `12_passo_e_debounce.png` (`0,51s` latência, `81/82 = 98,78%`; `debounce=2` zera `FA/h`; **0 FP** em lombadas, buracos e frenagens). |
| **11** | Análise de Erros (`Q(30)` e `Q(77)`) | 1:30 | Figura `14_analise_dropouts_Q30_Q77.png` (dropouts de `138 ms` e `107 ms` explicam os 2 erros; **80/80 = 100%** nas quedas sem truncamento; Watchdog `SENSOR_DROPOUT`). |
| **12** | Generalização e Viabilidade Embarcada | 1:30 | Holdout 80/20 (**16/16**), Cross-Device (**0 FP**), `Sinteticos/` isolados (**40/42**) + Figura `13_benchmark_embarcado.png` (`8,85 ms/janela`, `118,8 KB` RAM, **Kotlin/C99** pronto). |
| **13** | Conclusões e Trabalhos Futuros | 1:00 | Síntese dos resultados, limitações honestas (quedas simuladas) e próximos passos (coleta multi-piloto + integração GPS/app). |
