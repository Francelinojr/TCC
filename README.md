# RotaSegura — Pipeline de Detecção Temporal de Quedas

Pipeline modular, auditável e reproduzível para detecção temporal de quedas a partir de sensores inerciais (`Accelerometer`, `Gyroscope`, `Gravity`).

## Estrutura do Projeto

```text
rotasegura_revisao/
├── rotasegura/
│   ├── config.py          # Configuração centralizada com validação de parâmetros
│   ├── annotations.py     # Associação de anotações e exclusões por sessão (ou globais)
│   ├── data_loader.py     # Leitura de sensores, alinhamento com tolerância e anti-aliasing
│   ├── preprocessing.py   # Filtros Butterworth causais (20 Hz e 5 Hz) e canais derivados
│   ├── windowing.py       # Janelamento e rotulagem temporal por sobreposição e exclusões
│   ├── features.py        # Extração de características estatísticas, espectrais e gravidade
│   ├── augmentation.py    # Augmentation de vibração exclusivo do treino de cada fold
│   ├── selection.py       # Seleção anti-viés e desduplicação ajustada só no treino
│   ├── evaluation.py      # Métricas (janela, evento, calibração), matriz de confusão e gráficos
│   ├── metrics.py         # Implementação base das métricas e análise de erros OOF
│   ├── modeling.py        # StratifiedGroupKFold sem vazamento, calibração e persistência
│   └── io_data.py         # Alias de compatibilidade para data_loader + annotations
├── run_experiment.py      # Orquestrador CLI executável e reproduzível
├── eda_rotasegura.py      # Análise exploratória (CLI e função run_eda() para notebooks)
├── tests/
│   └── test_pipeline.py   # Testes automatizados (anotações, rotulagem, anti-aliasing, vazamento, E2E)
├── requirements.txt
└── outputs/
    ├── metrics/           # Tabelas de qualidade, comparação de modelos, folds, matriz de confusão
    ├── figures/           # matriz_confusao.png, curva_pr.png, curva_calibracao.png
    ├── predictions/       # Predições OOF e análise de erros (FP/FN e eventos perdidos)
    ├── models/            # modelo_final.joblib e manifesto_experimento.json
    └── relatorio_experimento.md
```

## Estrutura Esperada do Dataset

```text
Dataset/
├── Normal/
│   └── N (1)/
│       ├── Accelerometer.csv
│       ├── Gyroscope.csv
│       └── Gravity.csv
├── Quedas/
│   └── Q(1)/
│       ├── Accelerometer.csv
│       ├── Gyroscope.csv
│       ├── Gravity.csv
│       ├── anotacoes.csv
│       └── exclusoes.csv
└── Sinteticos/            # Opcional (--incluir-sinteticos ignorar|apenas_treino|incluir)
    └── S(1)/
        ├── Accelerometer.csv
        ├── Gyroscope.csv
        ├── Gravity.csv
        └── anotacoes.csv
```

## Instalação

```bash
pip install -r requirements.txt
```

## Execução

### Pipeline completo com o dataset real

```bash
python run_experiment.py --data-dir ./Dataset --out-dir ./outputs
```

Para usar a pasta opcional `Sinteticos/` **exclusivamente no treino** (nunca contaminando o teste real):

```bash
python run_experiment.py --data-dir ./Dataset --out-dir ./outputs --incluir-sinteticos apenas_treino
```

### Demonstração rápida e reproduzível (dataset sintético)

```bash
python run_experiment.py --demo-synthetic --out-dir ./outputs_demo
```

### Análise Exploratória (EDA)

```bash
python eda_rotasegura.py --data-dir ./Dataset --out-dir ./eda_outputs
```

Em Jupyter Notebook:

```python
from eda_rotasegura import run_eda
run_eda(data_dir="./Dataset", out_dir="./eda_outputs")
```

## Testes Automatizados

```bash
python -m unittest discover -s tests -v
```

> **Nota metodológica**: os resultados antigos do notebook não são reutilizados como resultados da versão corrigida. Toda avaliação deve ser gerada executando o novo pipeline sobre o dataset real.
