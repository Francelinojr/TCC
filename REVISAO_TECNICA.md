# Revisão técnica — RotaSegura

> **Status Atual (Versão `0.2.0` — Concluída e Validada):** Todos os **12 itens** diagnosticados nesta revisão (P0, P1 e P2) foram **resolvidos**, cobertos por **9 testes automatizados** (`tests/test_pipeline.py`) e validados integralmente sobre o dataset real (`110` gravações reais: `28` `Normal` + `82` `Quedas`, mais `42` gravações `Sinteticos/` avaliadas isoladamente sem vazamento).

## Quadro de Resolução dos Itens da Auditoria

| Item | Prioridade | Status | Solução Implementada |
| :--- | :---: | :---: | :--- |
| 1. Associação das anotações por sessão | P0 | **Resolvido** | `rotasegura/annotations.py` associa `Q(k)/anotacoes.csv`, `exclusoes.csv` e `labels.csv` por sessão (com fallback global), sem regex de data. 82/82 quedas reais associadas. |
| 2. Rotulagem temporal de eventos | P0 | **Resolvido** | `rotasegura/windowing.py` rotula janelas `[t0, t1]` por sobreposição com `[start_time, end_time]`, marca fronteiras ambíguas e bloqueia gravações sem anotação. |
| 3. Remoção de erros OOF da avaliação | P0 | **Resolvido** | Removida integralmente; substituída por `analisar_erros_oof()` em `rotasegura/metrics.py` (erros auditados, nunca excluídos). |
| 4. Undersampling global antes do CV | P1 | **Resolvido** | Eliminado; `StratifiedGroupKFold` por `session_id` em `rotasegura/modeling.py` preserva todos os grupos de teste intactos. |
| 5. Decimação sem anti-aliasing | P1 | **Resolvido** | `rotasegura/data_loader.py` aplica `scipy.signal.resample_poly` com filtro passa-baixa anti-aliasing antes de downsampling. |
| 6. Remoção de linhas congeladas | P1 | **Resolvido** | `rotasegura/data_loader.py` preserva a grade temporal e apenas registra `n_trechos_congelados` no diagnóstico de qualidade. |
| 7. Alinhamento sem tolerância temporal | P1 | **Resolvido** | `rotasegura/data_loader.py` valida monotonicidade, duplicatas, gaps (`max_gap_s`), tolerância (`align_tol_s`) e cobertura por sensor. |
| 8. `orient_delta` com nome impreciso | P1 | **Resolvido** | Substituído por `delta_gra_angle__*` em `rotasegura/features.py` (variação angular real da gravidade com deadzone física de 15°). |
| 9. `post_stillness` com limiar fixo | P1 | **Resolvido** | Removido do conjunto de features; confirmação pós-queda movida para o Estágio 2 opcional com GPS em `rotasegura/realtime.py`. |
| 10. Células duplicadas / `StandardScaler` em RF | P2 | **Resolvido** | Fluxo único em `run_experiment.py`; `StandardScaler` aplicado somente em `LogReg_L2`. |
| 11. Mistura notebook/pacote sem CLI | P2 | **Resolvido** | Pacote modular `rotasegura/`, orquestrador `run_experiment.py`, estudos em `run_tcc_estudos.py` e exportação embarcada (`Kotlin`/`C99`/`JSON`). |
| 12. `eda_rotasegura.py` falhando no Jupyter | P2 | **Resolvido** | Exposta função `run_eda(data_dir, out_dir, skip_window_eda)` compatível com notebooks e CLI. |

---

## Histórico do Diagnóstico Inicial (Preservado para Rastreabilidade)

## Escopo analisado

- Notebook `Untitled59.ipynb` (38 células).
- Arquivo `Dataset.zip` (1.308 entradas; aproximadamente 1,04 GB descompactado).
- Foram inspecionados os códigos das células, os resultados já armazenados no notebook, a estrutura interna do ZIP e exemplos reais dos CSVs de sensores/anotações.

## Diagnóstico prioritário

### P0 — Corrigir antes de confiar nos resultados

1. **As anotações reais não são lidas pelo código de auditoria atual.**
   - O EDA da célula 29 procura `Dataset/Quedas/anotacoes.csv` e `Dataset/Quedas/exclusoes.csv`.
   - No ZIP fornecido, esses arquivos estão dentro de cada sessão, por exemplo `Dataset/Quedas/Q(1)/anotacoes.csv`.
   - O mesmo código tenta extrair uma data do nome da pasta por regex, mas as pastas reais são `Q(1)`, `Q(2)` etc. A regex não encontra a chave.
   - Consequência: os eventos e exclusões ficam sem associação; a auditoria pode reportar ausência de anotações ou não reconhecer os eventos verdadeiros.
   - Exemplo real inspecionado: a anotação de `Q(1)` contém `start_time=7.608` e `end_time=9.155`; o CSV de janelas de 250 ms também existe dentro da mesma pasta.

2. **O rótulo de classe por pasta não equivale ao rótulo temporal de evento.**
   - A célula 3 atribui `fall_crash` a todo o arquivo da pasta `Quedas`.
   - Mas cada gravação de queda possui um intervalo anotado. As amostras antes e depois desse intervalo não são necessariamente amostras de queda.
   - Para detecção temporal, as janelas devem ser rotuladas pela sobreposição com `start_time/end_time`, respeitando exclusões e a regra de sobreposição escolhida. Não se deve rotular a gravação inteira como evento.
   - Se o objetivo for classificação de gravações completas, isso deve ser explicitado como outra tarefa, distinta da detecção de evento.

3. **A etapa que remove erros do conjunto de avaliação invalida a comparação posterior.**
   - A célula 26 elimina janelas `synthetic_fall` que o modelo anterior errou no OOF.
   - As células 27–28 treinam e avaliam novamente usando esse conjunto filtrado.
   - A seleção foi guiada pelos resultados do próprio modelo; portanto, o novo resultado não representa uma avaliação independente. Essa etapa deve ser removida do fluxo de avaliação. Erros devem ser analisados, não excluídos do conjunto de teste.

### P1 — Corrigir para uma avaliação confiável

4. **Undersampling global antes do GroupKFold.**
   - A célula 13 reduz as classes antes da validação cruzada.
   - Isso altera a distribuição dos conjuntos de teste e descarta observações que deveriam permanecer na avaliação.
   - Preferir `class_weight` ou aplicar reamostragem somente dentro de cada fold de treino, nunca no fold de teste. Para janelas, manter todos os grupos de teste intactos.

5. **Decimação sem filtro anti-aliasing.**
   - `decimate_to_target` seleciona linhas com `iloc[::factor]`.
   - Reduzir a frequência por simples descarte de amostras pode introduzir aliasing e distorcer as características espectrais/temporais.
   - Usar reamostragem com filtro passa-baixa apropriado (`scipy.signal.resample_poly` ou `decimate`) e validar a taxa efetiva e os timestamps.

6. **Remoção de linhas consecutivas idênticas altera a série temporal.**
   - `remove_frozen_consecutive_rows` apaga amostras sem preservar a grade temporal.
   - Isso pode comprimir o tempo e alterar a interpretação da frequência e do jerk. Leituras repetidas podem ser legítimas.
   - Melhor sinalizar trechos congelados como problema de qualidade; se houver remoção, preservar timestamps e reamostrar explicitamente.

7. **Alinhamento dos sensores sem tolerância temporal.**
   - A célula 3 usa `merge_asof(..., direction='nearest')` sem `tolerance`.
   - Em caso de falha/gap de um sensor, pode associar uma leitura distante e criar pares artificiais.
   - Definir tolerância baseada na frequência dos sensores, validar cobertura e registrar amostras sem correspondência. Também validar monotonicidade e duplicatas antes do merge.

8. **Métrica `orient_delta` tem nome mais forte que sua definição.**
   - A função soma a norma do giroscópio integrada no tempo. Isso mede deslocamento angular acumulado aproximado, não a variação líquida de orientação.
   - Renomear para refletir a definição ou calcular a orientação relativa com integração/quatérnios e validar deriva/unidades.

9. **`post_stillness` usa limiar fixo e janela muito curta.**
   - A regra avalia a variância da magnitude da aceleração nos últimos 10 pontos, com limiar fixo `0.5`.
   - O comentário já reconhece que o limiar é uma hipótese operacional. Deve ser validado por unidade, taxa de amostragem e distribuição por sessão; caso contrário, remover ou tratar como feature experimental.

### P2 — Organização e manutenção

10. **Células duplicadas e experimentos sobrepostos.**
    - As células 5 e 6 repetem validação do manifesto.
    - As células 12–16 e 21–24 repetem experimentos de validação/relatórios; para Random Forest, `StandardScaler` não é necessário.
    - As células 26–28 implementam uma variante contaminada pela seleção de erros.
    - Recomenda-se manter um único pipeline de treino/avaliação e separar EDA, preparação, treino e relatório.

11. **Mistura de notebook com código de pacote.**
    - As células 30–37 usam imports relativos como `from .config import Config`. Esses trechos não são executáveis como células isoladas de um notebook comum.
    - Foram separados em módulos Python na pasta `rotasegura/`. Todos passaram em compilação sintática e importação no ambiente da revisão.
    - Ainda falta um orquestrador/CLI que conecte os módulos em um fluxo completo.

12. **A célula 29 falha quando executada diretamente no Jupyter.**
    - `argparse.parse_args()` recebe argumentos internos do kernel (`-f ...`) e termina com erro.
    - Como script `.py` independente, o uso normal de `parse_args()` é adequado. No notebook, deve-se chamar uma função `run(data_dir, out_dir, ...)` sem parsear argumentos do kernel.

## O que os resultados salvos no notebook mostram — com ressalvas

O notebook registra 153 ensaios e 16.219 janelas antes do balanceamento. O relatório OOF original mostra:
- acurácia aproximada de 96,63%;
- F1 macro aproximado de 0,7775;
- recall de `synthetic_fall` aproximado de 0,3218 no relatório global não balanceado.

Esses valores são resultados armazenados no notebook, não foram reproduzidos nesta revisão. A acurácia elevada é influenciada pela predominância de `normal_riding`; o recall baixo de `synthetic_fall` indica que o modelo deixa passar muitas dessas janelas. O resultado filtrado posterior não deve ser usado como evidência de melhora.

## Próxima arquitetura recomendada

1. `config.py`: configuração e validação de parâmetros.
2. `data/`: leitura de sensores e associação de anotações por sessão.
3. `preprocessing.py`: limpeza que preserve o tempo, alinhamento com tolerância, reamostragem anti-aliasing e filtros.
4. `windowing.py`: janelamento e rotulagem por intervalo de evento/exclusão.
5. `features.py`: extração de características com unidades documentadas.
6. `augmentation.py`: aumento somente no treino de cada fold.
7. `selection.py`: seleção de atributos ajustada somente no treino.
8. `modeling.py`: treino/calibração dentro do fold de treino.
9. `evaluation.py`: OOF agrupado por sessão, métricas por evento e falsos alarmes por hora.
10. `run_experiment.py`: orquestração, logs, sementes e exportação do artefato final.

## Limitação desta entrega

A separação dos módulos 30–37 e a exportação do EDA foram feitas sem alterar silenciosamente a lógica científica do projeto. As correções metodológicas prioritárias exigem definir e implementar corretamente a associação das anotações por sessão e a regra de rotulagem temporal. Não seria responsável declarar um modelo “corrigido” ou publicar novas métricas sem executar essa etapa e refazer a validação agrupada.
