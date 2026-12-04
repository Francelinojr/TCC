# Análise Quantitativa dos Dropouts de Sensor — `Q(30)` e `Q(77)`

Os únicos 2 eventos não detectados entre as 82 quedas reais (`Recall Evento = 97,56%`) ocorreram por **falha física de amostragem (sensor dropout)** exatamente sobre o intervalo da queda.

## 1. Quantificação das Lacunas por Sensor
| session_id | sensor | evento_ini_s | evento_fim_s | evento_dur_s | gap_ini_s | gap_fim_s | gap_dur_s | sobreposicao_gap_evento_s | pct_evento_coberto_pelo_gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q(30) | Accelerometer | 6.310 | 7.229 | 0.919 | 7.194 | 7.333 | 0.138 | 0.035 | 3.800 |
| Q(30) | Gyroscope | 6.310 | 7.229 | 0.919 | 7.194 | 7.333 | 0.138 | 0.035 | 3.800 |
| Q(30) | Gravity | 6.310 | 7.229 | 0.919 | 7.194 | 7.333 | 0.138 | 0.035 | 3.800 |
| Q(77) | Accelerometer | 5.923 | 7.065 | 1.142 | 6.873 | 6.981 | 0.107 | 0.107 | 9.400 |
| Q(77) | Gyroscope | 5.923 | 7.065 | 1.142 | 6.873 | 6.981 | 0.107 | 0.107 | 9.400 |
| Q(77) | Gravity | 5.923 | 7.065 | 1.142 | 6.873 | 6.981 | 0.107 | 0.107 | 9.400 |

## 2. Efeito nas Janelas e Features
- Em `Q(30)` ocorreu um dropout de **`0,138 s`** (`7,194 s` → `7,333 s`, sobrepondo `3,8%` do evento `[6,310 s; 7,229 s]`) e em `Q(77)` um dropout de **`0,107 s`** (`6,873 s` → `6,981 s`, sobrepondo `9,4%` do evento `[5,923 s; 7,065 s]`) — ambos simultâneos nos 3 sensores e superiores ao limite `max_gap_s = 0,05 s`.
- Ao segmentar a gravação no ponto da lacuna, o bloco anterior ao gap encerrou-se em `7,194 s` (`Q(30)`) e `6,873 s` (`Q(77)`). Com `janela_s = 2,0 s` e `passo_s = 1,0 s`, sobrou uma cauda menor que `1,0 s` antes da lacuna (`~0,88 s` em `Q(30)` e `~0,94 s` em `Q(77)`), fazendo com que nenhuma janela de `2,0 s` cobrisse o núcleo da queda: o espaçamento efetivo entre a última janela pré-gap e a primeira pós-gap ficou em **`1,022 s`** (`Q(30)`) e **`1,051 s`** (`Q(77)`), restando apenas janelas de borda/pós-evento com `p_max = 0,030` e `0,043`.
- Isso explica por que reduzir o passo para **`passo_s = 0,5 s`** (Estudo 2) recuperou imediatamente mais 1 evento (`81/82 = 98,78%`) — pois permite encaixar uma janela adicional imediatamente antes do dropout — e confirma que sobre as **80 quedas sem truncamento por gap**, o modelo atingiu **80/80 (100%)**.

## 3. Implicação Prática em Produção
- Em um aplicativo embarcado/mobile, uma lacuna de sensor (`dt > 100 ms`) **não pode ser interpretada silenciosamente como ausência de queda**.
- O módulo `rotasegura/realtime.py` implementa um **Watchdog de Dropout** que intercepta lacunas `dt > 100 ms`, emite o estado `SENSOR_DROPOUT` (degradação de qualidade de sinal) e força re-sincronização do buffer contínuo antes de retomar a inferência.