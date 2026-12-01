# RotaSegura — Pipeline Modular para Detecção de Quedas com Sensores de Smartphones

## 1. Objetivo
Detectar quedas simuladas de smartphones em contexto de pilotagem de motocicletas a partir de sinais inerciais (acelerômetro, giroscópio e gravidade), eliminando problemas clássicos identificados na auditoria inicial:
- **Gaps temporais** nos registros dos sensores (interpolação sobre buracos > 50 ms).
- **Viés de contexto (*shortcut learning*)** entre gravações de pilotagem normal (celular fixo no suporte) e recortes de queda (celular solto/na mão).
- **Redundância extrema** entre atributos (redução de 191 features originais para 27 features invariantes e desduplicadas).
- **Overfitting e colapso sob vibração**, validado por injeção de vibração real de pilotagem (`k = 0.0` a `3.0`) e validação cruzada agrupada por gravação (`StratifiedGroupKFold`).

> **Limitação declarada:** os eventos positivos são quedas simuladas do aparelho e não representam acidentes reais. A injeção de vibração (> 5 Hz) atua sobre acelerômetro e giroscópio, não perturbando o sensor virtual `Gravity`.

---

## 2. Dados Utilizados
O dataset é organizado em duas pastas principais (`Dataset/` ou `Datasetog/`), totalizando **161 gravações** (~99,5 Hz nativos, reamostrados para 100 Hz):

| Pasta | Gravações | Duração Total Útil | Duração Mediana | Arquivos Utilizados |
| :--- | :---: | :---: | :---: | :--- |
| `Normal/` | 36 | 146,4 min | 163,1 s | `Accelerometer.csv`, `Gravity.csv`, `Gyroscope.csv` |
| `Quedas/` | 125 | 15,0 min | 7,3 s | `Accelerometer.csv`, `Gravity.csv`, `Gyroscope.csv` + `anotacoes.csv` e `exclusoes.csv` |

- **Colunas por sensor:** `seconds_elapsed` (float64) e eixos `x, y, z` (float64).
- **Anotações (`Quedas/anotacoes.csv`):** intervalos `[start_time, end_time]` de cada queda.
- **Exclusões (`Quedas/exclusoes.csv`):** trechos descartados antes da modelagem.
- **Massa pós-segmentação anti-gap (> 50 ms):** 208 gaps isolados, resultando em **7.979 janelas utilizáveis** (janelas de 2,0 s com passo de 1,0 s).

---

## 3. Arquitetura do Pacote

```text
rotasegura_pipeline_v3/
├── requirements.txt
├── run_pipeline.py          # Orquestrador CLI (benchmark, robustez e exportação)
└── src/
    ├── __init__.py
    ├── config.py            # Hiperparâmetros, constantes físicas e listas de canais
    ├── io_data.py           # Leitura de CSVs e segmentação anti-gap (> 50 ms)
    ├── preprocessing.py     # Filtros causais (20 Hz e sub-5 Hz) e canais invariantes
    ├── features.py          # Janelamento, estatísticas, delta_gra_angle (deadzone 15°) e FFT
    ├── selection.py         # Seletor anti-viés (AUC contexto) + desduplicação por clusters
    ├── augmentation.py      # Banco de vibração (> 5 Hz), rotação 3D e pesos suaves
    ├── metrics.py           # Métricas por janela, por evento, FA/h e score composto
    └── train.py             # CV agrupado, calibração Platt, busca de limiar e treino final
```

---

## 4. Entrada, Processamento e Saída por Módulo/Algoritmo

| Módulo / Algoritmo | Entrada | Processamento | Saída |
| :--- | :--- | :--- | :--- |
| **`src/io_data.py`** | Diretório `Dataset/` (`Normal/`, `Quedas/`, `anotacoes.csv`, `exclusoes.csv`) e `Config`. | Lê e ordena `Accelerometer`, `Gravity` e `Gyroscope`; identifica gaps `> 50 ms` em qualquer sensor; quebra cada gravação em blocos contínuos `>= 2,0 s` e reamostra a 100 Hz. | Lista de objetos `Gravacao` contendo `BlocoContinuo(t, acc, gyr, gra)`, `evento` e `exclusoes`. |
| **`src/preprocessing.py`** | Matrizes brutas `(n, 3)` de `acc`, `gyr`, `gra` por bloco contínuo. | Aplica filtro Butterworth passa-baixa causal (`sosfilt`) em **20 Hz** e em **5 Hz** (sub-5 Hz, atenuando vibração de pilotagem). Calcula magnitudes (`acc_mag`, `gyr_mag`, `acc_mag_low`, `gyr_mag_low`), derivadas (`jerk_mag`, `jerk_mag_low`), taxa angular da gravidade (`gra_rate`) e vetor gravidade unitário (`u_gra`). | Matriz `M` `(n, 7)` de canais invariantes à orientação + matriz `u_gra` `(n, 3)`. |
| **`src/features.py`** | `Gravacao`, `Config` (e opcionalmente `blocos_override` com vibração injetada). | Aplica janelas deslizantes de 2,0 s (passo 1,0 s) por bloco contínuo; extrai 12 estatísticas por canal, correlações cruzadas, **variação angular da gravidade com *deadzone* de 15°** (`delta_gra_angle__*`) e **features espectrais via FFT** (`band_low_ratio`, `band_logratio`, `spec_centroid`, `spec_entropy`). Rotula `y`, `ambigua` e `excluida`. | `DataFrame` de janelas com 98 features candidatas invariantes e metadados temporais. |
| **`src/augmentation.py`** | Lista de `Gravacao` e conjunto de `session_id` do fold de treino. | Extrai vibração `> 5 Hz` (`sosfiltfilt` passa-alta) das corridas `Normal` do fold de treino; injeta em gravações `Quedas` do treino com fator `k ~ U(0.5, 3.0)` e rotação 3D aleatória. Calcula pesos suaves (`Normal=1.0`, `Quedas Pré/Pós=2.5`, `Quedas Evento=4.0`). | `DataFrame` de janelas sintéticas vibradas (treino e `k=1.0` interno) e vetor `sample_weight`. |
| **`src/selection.py`** (`AntiBiasDeduplicatingSelector`) | `DataFrame` de treino (real + vibrado) e lista de features candidatas. | 1) Calcula `AUC` entre negativos `Normal` vs `Quedas Pré/Pós` e descarta features com `AUC_contexto > 0.75`. 2) Agrupa features restantes com `|Pearson| >= 0.90` via Union-Find. 3) Seleciona 1 representante por cluster (maior `AUC_so_quedas`, menor `AUC_contexto`). | Lista enxuta de features selecionadas no fold (sem *leakage* do teste). |
| **`src/train.py`** (`LogReg_L2`, `RF_Rasa_Regularizada`, `HistGB_Regularizado` + Calibração Platt) | `DataFrame` de janelas, features selecionadas, `BancoVibracao` e `Config`. | Executa `StratifiedGroupKFold` externo (5 dobras × 3 sementes). Dentro de cada fold, roda CV interno (3 dobras) para ajustar **calibração Platt (1D)** e escolher o **limiar ótimo** otimizando simultaneamente `k=0` e `k=1.0` sujeito a `FA/h <= 2.0`. | Métricas *out-of-fold*, tabela de robustez (`k = 0..3`) e artefato `rotasegura_modelo_final.joblib`. |
| **`src/metrics.py`** | Predições *out-of-fold* (`p`), `eventos` e limiar `thr`. | Calcula `F1`, `AP_global`, `AP_so_quedas`, `recall_evento` (tolerância ±0,5 s), `FA_por_hora` em `Normal` (agrupando janelas consecutivas em 1 alarme) e `score_composto`. | Dicionário de métricas e escalar `score_composto` para eleição do modelo. |
| **`run_pipeline.py`** | Argumentos CLI (`--data-dir`, `--out-dir`, `--fast`). | Orquestra o benchmark incremental (Etapa 1 → Etapa 1+2 → Etapa 1+2+3), avalia robustez à vibração dos 3 modelos regularizados, elege o vencedor e exporta resultados. | `01_benchmark_incremental.csv`, `02_robustez_vibracao_todos_modelos.csv`, `03_features_selecionadas_consenso.json` e `rotasegura_modelo_final.joblib`. |

---

## 5. Resultados Finais (CV Agrupado — 5 dobras × 3 sementes)

### Benchmark Incremental
| Etapa / Modelo | Features | Limiar | F1 | Recall Evento | AP Global | AP Só-Quedas | FA/h | Score Composto |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Etapa 1: Anti-gap + Sub-5Hz + Deadzone (RF padrão) | 17 | 0.500 | 0.975 ± 0.007 | 0.968 ± 0.000 | 0.994 ± 0.001 | 0.997 ± 0.000 | 0.66 | 0.9594 |
| Etapa 1+2: + Seleção Pós-Aug + Calibração k0/k1 (RF) | 27 | 0.525 | 0.975 ± 0.001 | 0.968 ± 0.000 | 0.994 ± 0.002 | 0.999 ± 0.000 | 0.82 | 0.9534 |
| Etapa 1+2+3: `LogReg_L2` | 27 | 0.450 | 0.975 ± 0.005 | 0.968 ± 0.000 | 0.989 ± 0.003 | 0.997 ± 0.001 | 1.32 | 0.9313 |
| **Etapa 1+2+3: `RF_Rasa_Regularizada` (Vencedor)** | **27** | **0.600** | **0.972 ± 0.004** | **0.968 ± 0.000** | **0.993 ± 0.001** | **0.999 ± 0.000** | **1.15** | **0.9394** |
| Etapa 1+2+3: `HistGB_Regularizado` | 27 | 0.725 | 0.976 ± 0.003 | 0.968 ± 0.000 | 0.990 ± 0.003 | 0.998 ± 0.001 | 1.15 | 0.9384 |

### Robustez à Vibração (`RF_Rasa_Regularizada`, limiar `0.575`)
- **Recall por evento:** `0.968` constante de `k = 0.0` até `k = 3.0`.
- **F1 por janela:** `0.973` (`k=0.0`) → `0.977` (`k=3.0`).
- **Falsos alarmes/hora em `Normal` (`k=0.0`):** `0.494 FA/h`.

---

## 6. Como Rodar

### Instalação
```bash
pip install -r requirements.txt
```

### 1) Análise Exploratória e Auditoria de Qualidade (opcional)
```bash
python eda_rotasegura.py --data-dir /caminho/para/Dataset --out-dir ./eda_outputs
```

### 2) Pipeline Completo de Treinamento e Avaliação
```bash
# Execução rápida (1 semente de CV, para validação de ambiente)
python run_pipeline.py --data-dir /caminho/para/Dataset --out-dir ./pipeline_outputs --fast

# Execução oficial (3 sementes de CV — números finais)
python run_pipeline.py --data-dir /caminho/para/Dataset --out-dir ./pipeline_outputs_final
```

### 3) Uso do Modelo Exportado (`rotasegura_modelo_final.joblib`)
O arquivo `.joblib` contém um dicionário com as chaves:
- `model`: classificador treinado (`RF_Rasa_Regularizada`)
- `calibrator`: calibrador Platt (`LogisticRegression` 1D)
- `threshold`: limiar ótimo calibrado (`0.525`)
- `features`: lista ordenada das 27 features de entrada
- `config`: instância `Config` utilizada no treino

Analisando
