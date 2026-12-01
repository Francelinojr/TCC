# Relatório de Análise Exploratória e Qualidade de Dados — RotaSegura

## 1. Massa de Dados e Estrutura
- **Normal**: 36 gravações | duração total útil: **146.4 min** (mediana: 163.1s)
- **Quedas**: 125 gravações | duração total útil: **15.0 min** (mediana: 7.3s)
- Gravações < 2.0s (descartáveis no janelamento): **0**
- Gravações que NÃO começam perto de t=0s (recortes): Normal=2, Quedas=125

## 2. Alertas de Qualidade nos Sinais Brutos
- Arquivos ausentes entre os 4 sensores principais: **0**
- Total de valores nulos: **0** | Infinitos: **0**
- Timestamps duplicados: **0** | Timestamps regressivos (dt<0): **0**
- Gaps temporais (>50ms): **16727**
- Taxa de amostragem efetiva (mediana global): **99.53 Hz** (min=49.87 Hz, max=99.55 Hz)
- Norma física da Gravidade: média=**9.807 m/s²** (min=9.807, max=9.807)

## 3. Top 5 Canais com Maior Viés de Contexto (Normal vs Quedas Pré/Pós, ambos y=0)
- `gra_y`: KS(contexto)=**0.883** | KS(sinal real)=**0.067** | Razão viés/sinal=13.15x
- `ori_pitch`: KS(contexto)=**0.880** | KS(sinal real)=**0.067** | Razão viés/sinal=13.13x
- `acc_mag`: KS(contexto)=**0.763** | KS(sinal real)=**0.599** | Razão viés/sinal=1.27x
- `gyr_mag`: KS(contexto)=**0.652** | KS(sinal real)=**0.720** | Razão viés/sinal=0.91x
- `gra_z`: KS(contexto)=**0.470** | KS(sinal real)=**0.066** | Razão viés/sinal=7.07x

## 4. Colinearidade com Target e Redundância entre Features
- Features com |Pearson| >= 0.70 com o target (global): **15** de 191
- Features que sozinhas separam Normal vs Quedas Pré/Pós com AUC >= 0.90 (atalho de contexto): **99**
- Pares de features com multicolinearidade |r| >= 0.90: **266** (dos quais **85** com |r| >= 0.95)
- Clusters de features altamente redundantes (|r| >= 0.95): **28**

## 5. Artefatos Gerados
- Tabelas detalhadas em `tables/`
- Gráficos em `figures/`