# RotaSegura — Detecção de Quedas em Motocicletas com Edge AI

> Motor embarcado de detecção de quedas e acionamento inteligente de emergência a partir de sensores IMU nativos do smartphone (`Accelerometer`, `Gyroscope` e `Gravity`), reduzindo o tempo de resposta pós-acidente sem hardware dedicado nem rastreamento contínuo em nuvem.

[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-0ea5e9?style=for-the-badge&logo=googlechrome&logoColor=white)](https://francelinojr.github.io/TCC/)
[![CI Tests](https://img.shields.io/github/actions/workflow/status/Francelinojr/TCC/ci.yml?branch=main&style=for-the-badge&label=Tests)](https://github.com/Francelinojr/TCC/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](requirements.txt)
[![Edge Targets](https://img.shields.io/badge/Edge%20Export-Kotlin%20%7C%20C99%20%7C%20JSON-22c55e?style=for-the-badge)](outputs/models/)
[![License: MIT](https://img.shields.io/badge/License-MIT-f59e0b?style=for-the-badge)](LICENSE)

---

## Demonstração Interativa no Navegador

Teste agora sem instalar nada: **[https://francelinojr.github.io/TCC/](https://francelinojr.github.io/TCC/)**

[![Preview do Simulador Interativo RotaSegura](docs/assets/demo_preview.png)](https://francelinojr.github.io/TCC/)

### O que você consegue testar em 30 segundos na demo
- **Replay de dados reais (`100 Hz`)**: alterne entre pilotagem urbana normal (`N (1)`), queda real simulada (`Q(1)`) e *hard negative* adversarial (retirada lenta do suporte a 40°).
- **Motor real embarcado no cliente**: os gráficos de aceleração (`|Acc|`), giroscópio (`|Gyr|`), probabilidade calibrada `P(Queda)` e os **3 principais atributos físicos** rodam sobre o modelo exportado (`rotasegura_model_portable.json`).
- **Compromisso operacional ao vivo (`Debounce 1× / 2×`)**: comprove na prática como o perfil `2×` bloqueia o falso pré-alerta ao retirar o celular do suporte (`0,00 FA/h`).
- **Watchdog de falha física (`Simular Dropout 500 ms`)**: injeta uma lacuna de amostragem e mostra o sistema sinalizando `SENSOR_DROPOUT` em vez de assumir falsamente "tudo normal".
- **Fluxo ponta a ponta no smartphone**: Estágio 2 por parada no GPS (`v ≤ 0,8 m/s`), contagem regressiva cancelável de 60 s (`Estou bem` / `Preciso de ajuda`), envio simulado de coordenadas GPS para contatos de confiança e síntese de voz para o SAMU (`192`) com ficha médica e consentimento **LGPD**.

---

## O Problema Resolvido

No trânsito urbano, especialmente entre motoboys e entregadores por aplicativo, o intervalo entre a queda e o pedido de socorro é decisivo para o desfecho clínico. Detectar quedas usando apenas o celular do próprio motociclista exige resolver quatro gargalos reais de engenharia:

1. **Vibração contínua do motor e irregularidades da via** (lombadas, buracos, frenagens bruscas) que disparam falsos alarmes em detectores simples por limiar.
2. **Variação de posição e orientação do smartphone** no suporte, impedindo modelos dependentes de um único eixo.
3. **Falhas físicas de amostragem (*dropouts*)** nos sensores Android durante impactos severos.
4. **Orçamento restrito de CPU/memória** para rodar localmente em tempo real sem depender de internet ou drenar bateria.

O **RotaSegura** resolve esses pontos com um pipeline causal a `100 Hz`, filtragem Butterworth sub-5 Hz, atributos invariantes à rotação, aumento artificial por vibração real restrito ao treino, calibração probabilística de Platt, *Watchdog* de lacunas e exportação nativa **sem dependências externas** para **Kotlin (Android)** e **C99**.

---

## Resultados em Destaque

Avaliação conduzida sobre **110 gravações reais** (28 sessões urbanas de pilotagem normal em dois smartphones + 82 quedas simuladas controladas) com validação cruzada agrupada por gravação (`StratifiedGroupKFold 5×3`, **zero vazamento entre treino e teste**):

| Indicador | Resultado Medido | Configuração / Escopo |
| :--- | :---: | :--- |
| **Recall por Evento** | **98,78%** (`81/82`) | Janela `2,0 s`, passo `0,5 s`, sem debounce no Estágio 1 |
| **Latência de Detecção** | **0,51 s** (mediana) | Redução de 50% frente ao passo de `1,0 s` (`1,01 s`) |
| **Precisão & F1 (CV)** | **99,68%** / **0,9765** | `AP = 0,9918` (passo `0,5 s`) • `ECE = 0,0003` (Platt) |
| **Falsos Alarmes (FA/h)** | **0,24 FA/h** (`0,00 FA/h` c/ `debounce=2`) | `0,00 FA/h` elimina falsos positivos (recall `96,34%`) |
| **Latência Embarcada** | **8,85 ms / janela** (`1,77%` de `500 ms`) | Extrator NumPy vetorizado (`29` features) • `118,8 KB` RAM |
| **Holdout Externo (80/20)** | **100%** (`16/16` eventos) | `22` sessões nunca vistas • `AP = 0,9844`, `F1 = 0,9706` |
| **Cross-Device & Hard Negatives** | **0 Falsos Positivos** | Motorola One → Xiaomi `23129RA5FL` + Top 50 picos reais |
| **Portabilidade Nativa** | **Kotlin / C99 / JSON** | Equivalência numérica `max\|diff\| = 4,69 × 10⁻¹¹` |

<p align="center">
  <img src="outputs/figures/15_arquitetura_modulos_rotasegura.png" alt="Arquitetura modular do ecossistema RotaSegura" width="92%">
</p>

<p align="center">
  <img src="outputs/figures/13_benchmark_embarcado.png" alt="Benchmark de latência e memória embarcada" width="92%">
</p>

---

## Estrutura do Projeto

```text
.
├── rotasegura/                      # Pacote principal (núcleo de ML e inferência em tempo real)
│   ├── config.py                    # Parâmetros validados do pipeline (100 Hz, filtros, janelamento)
│   ├── annotations.py               # Associação local de anotações e exclusões por sessão
│   ├── data_loader.py               # Ingestão IMU, alinhamento por tolerância, anti-gap e anti-aliasing
│   ├── preprocessing.py             # Filtros Butterworth causais (20 Hz / 5 Hz) e canais invariantes
│   ├── windowing.py                 # Janelamento deslizante e rotulagem por sobreposição temporal
│   ├── features.py                  # Extração completa e extrator rápido vetorizado (29 features)
│   ├── augmentation.py              # Banco de vibração real (> 5 Hz) restrito ao fold de treino
│   ├── selection.py                 # Seleção anti-viés de contexto e desduplicação por correlação
│   ├── modeling.py                  # StratifiedGroupKFold, calibração Platt e persistência
│   ├── evaluation.py & metrics.py   # Métricas por janela/evento, ECE, FA/h e auditoria OOF
│   ├── realtime.py                  # Motor em streaming: Watchdog, debounce, histerese e Estágio 2
│   └── export_embedded.py           # Exportação autocontida para Kotlin, C99 e JSON portátil
├── run_experiment.py                # CLI principal do pipeline completo ou demonstração sintética
├── scripts/                         # Scripts auxiliares de análise, estudos, figuras e build da demo
│   ├── eda.py                       # Auditoria exploratória e qualidade dos sinais brutos
│   ├── run_studies.py               # Ablação, passo/debounce, holdout 80/20, cross-device e sintéticos
│   ├── run_production_eval.py       # Benchmark otimizado, análise de dropouts e hard negatives
│   ├── build_figures.py             # Geração dos gráficos técnicos em 300 DPI
│   ├── build_demo.py                # Empacota sinais + modelo portátil em docs/index.html
│   ├── build_architecture.py        # Gera o diagrama modular de arquitetura
│   └── build_flowchart.py           # Gera o fluxograma ponta a ponta do pipeline
├── docs/                            # GitHub Pages (demo interativa) e documentação técnica
│   ├── index.html                   # Aplicação web estática autocontida
│   ├── assets/demo_preview.png      # Preview exibido no README
│   └── TECHNICAL_AUDIT.md           # Registro completo da auditoria de vazamento e correções
├── outputs/                         # Métricas CSV, gráficos 300 DPI e modelos portáteis exportados
│   └── models/                      # RotaSeguraFallDetector.kt, rotasegura_model.h, JSON e manifesto
├── tests/test_pipeline.py           # Suíte automatizada com 9 testes (unitários + E2E)
├── .github/workflows/ci.yml         # CI executando todos os testes a cada push/PR
└── requirements.txt
```

---

## Como Executar

### 1. Instalar dependências e validar a suíte de testes

```bash
git clone https://github.com/Francelinojr/TCC.git
cd TCC
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

### 2. Executar demonstração rápida (sem precisar baixar dataset)

Gera um conjunto sintético temporário, treina, avalia e exporta relatório, métricas e modelo:

```bash
python run_experiment.py --demo-synthetic --out-dir ./outputs_demo
```

### 3. Executar sobre gravações reais (Sensor Logger)

Organize suas gravações em `Dataset/Normal/`, `Dataset/Quedas/` (com `anotacoes.csv` por sessão) e execute:

```bash
python run_experiment.py --data-dir ./Dataset --out-dir ./outputs
```

Para rodar os estudos complementares e o benchmark de inferência embarcada:

```bash
python scripts/run_studies.py
python scripts/run_production_eval.py
```

### 4. Abrir ou regerar a interface web localmente

Basta abrir [`docs/index.html`](docs/index.html) no navegador ou regerá-la após novos treinos:

```bash
python scripts/build_demo.py
```

---

## Privacidade & LGPD by Design

- **100% de processamento local no smartphone**: os sinais do acelerômetro e giroscópio são inferidos em tempo real no dispositivo (`8,85 ms`), sem telemetria contínua ou rastreamento em nuvem.
- **Compartilhamento restrito a emergência**: coordenadas GPS e ficha médica são transmitidas apenas após confirmação em dois estágios e término da contagem cancelável de 60 s — exclusivamente para contatos de confiança e serviços de resgate (como o SAMU 192), **nunca** para plataformas de entrega ou empregadores.

---

## Limites e Próximos Passos

- O núcleo atual foi validado sobre **quedas simuladas controladas do smartphone** combinadas com pilotagem urbana real; a generalização para sinistros reais requer coleta multi-condutor/multi-motocicleta e integração do aplicativo Android piloto com [`RotaSeguraFallDetector.kt`](outputs/models/RotaSeguraFallDetector.kt).
- Detalhes da auditoria metodológica e da eliminação de vazamentos estão documentados em [`docs/TECHNICAL_AUDIT.md`](docs/TECHNICAL_AUDIT.md).

## Licença

Distribuído sob a licença MIT. Consulte [`LICENSE`](LICENSE) para mais informações.
