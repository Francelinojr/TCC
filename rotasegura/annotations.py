from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def chave_queda(nome_pasta: str) -> Optional[str]:
    """Extrai chave YYYY-MM-DD_HH-MM-SS quando o nome da pasta segue formato de timestamp."""
    m = re.search(r"(\d{4})[_-](\d{2})[_-](\d{2})[_-](\d{2})[_-](\d{2})[_-](\d{2})", nome_pasta)
    if not m:
        return None
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}_{m.group(4)}-{m.group(5)}-{m.group(6)}"


def _chaves_candidatas_pasta(nome_pasta: str, origem: str = "Quedas") -> List[str]:
    """Gera chaves candidatas ordenadas por prioridade para associar anotações à pasta."""
    bruto = nome_pasta.strip()
    sem_espacos = re.sub(r"\s+", "", bruto)
    chaves = [
        bruto,
        f"{origem}/{bruto}",
        bruto.lower(),
        f"{origem.lower()}/{bruto.lower()}",
        sem_espacos,
        sem_espacos.lower(),
    ]
    ck = chave_queda(bruto)
    if ck:
        chaves.extend([ck, ck.lower()])
    visto = set()
    saida = []
    for k in chaves:
        if k not in visto:
            visto.add(k)
            saida.append(k)
    return saida


def _normalizar_session_id_csv(valor: object) -> List[str]:
    """Extrai chaves normalizadas de uma célula session_id do CSV de anotações/exclusões."""
    s = str(valor).strip().replace("\\", "/")
    if not s or s.lower() == "nan":
        return []
    tail = s.split("/")[-1].strip()
    tail_no_ws = re.sub(r"\s+", "", tail)
    chaves = [s, s.lower(), tail, tail.lower(), tail_no_ws, tail_no_ws.lower()]
    ck = chave_queda(tail)
    if ck:
        chaves.extend([ck, ck.lower()])
    visto = set()
    saida = []
    for k in chaves:
        if k not in visto:
            visto.add(k)
            saida.append(k)
    return saida


def _extrair_intervalos_df(
    df: pd.DataFrame,
    chaves_alvo: Optional[Sequence[str]] = None,
    aceitar_todos_se_local: bool = False,
) -> List[Tuple[float, float]]:
    """
    Lê intervalos válidos (start_time, end_time) de um DataFrame de anotações ou exclusões.
    Para arquivos locais dentro da pasta da sessão (`aceitar_todos_se_local=True`), se não
    houver coluna `session_id` ou se todas as linhas pertencerem a uma única sessão local,
    associa-as diretamente àquela sessão.
    """
    if df is None or df.empty:
        return []

    cols_lower = {c.strip().lower(): c for c in df.columns}
    col_ini = cols_lower.get("start_time") or cols_lower.get("inicio") or cols_lower.get("t_start")
    col_fim = cols_lower.get("end_time") or cols_lower.get("fim") or cols_lower.get("t_end")
    if col_ini is None or col_fim is None:
        return []

    col_sid = cols_lower.get("session_id") or cols_lower.get("sessao") or cols_lower.get("recording_id")
    sub = df
    if col_sid is not None and chaves_alvo is not None:
        alvo_set = {k.lower() for k in chaves_alvo}
        mask = df[col_sid].apply(
            lambda v: any(k.lower() in alvo_set for k in _normalizar_session_id_csv(v))
        )
        if mask.any():
            sub = df[mask]
        elif aceitar_todos_se_local:
            sids_unicos = df[col_sid].dropna().astype(str).str.strip().unique()
            if len(sids_unicos) <= 1:
                sub = df
            else:
                return []
        else:
            return []

    intervalos: List[Tuple[float, float]] = []
    starts = pd.to_numeric(sub[col_ini], errors="coerce")
    ends = pd.to_numeric(sub[col_fim], errors="coerce")
    for s, e in zip(starts, ends):
        if np.isfinite(s) and np.isfinite(e) and float(e) > float(s):
            intervalos.append((float(s), float(e)))
    return sorted(intervalos)


def _carregar_tabela_global_intervalos(path: Path) -> Dict[str, List[Tuple[float, float]]]:
    """Indexa um CSV global (ex.: Quedas/anotacoes.csv) por todas as variantes de chave."""
    mapa: Dict[str, List[Tuple[float, float]]] = {}
    if not path.exists():
        return mapa
    df = pd.read_csv(path)
    cols_lower = {c.strip().lower(): c for c in df.columns}
    col_ini = cols_lower.get("start_time") or cols_lower.get("inicio") or cols_lower.get("t_start")
    col_fim = cols_lower.get("end_time") or cols_lower.get("fim") or cols_lower.get("t_end")
    col_sid = cols_lower.get("session_id") or cols_lower.get("sessao") or cols_lower.get("recording_id")
    if col_ini is None or col_fim is None or col_sid is None:
        return mapa

    for _, row in df.iterrows():
        s = pd.to_numeric(row[col_ini], errors="coerce")
        e = pd.to_numeric(row[col_fim], errors="coerce")
        if not (np.isfinite(s) and np.isfinite(e) and float(e) > float(s)):
            continue
        iv = (float(s), float(e))
        for k in _normalizar_session_id_csv(row[col_sid]):
            lista = mapa.setdefault(k, [])
            if iv not in lista:
                lista.append(iv)
    for k in mapa:
        mapa[k].sort()
    return mapa


def resolver_anotacoes_sessao(
    pasta: Path,
    origem: str,
    eventos_globais: Optional[Dict[str, List[Tuple[float, float]]]] = None,
    exclusoes_globais: Optional[Dict[str, List[Tuple[float, float]]]] = None,
) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]], str]:
    """
    Resolve anotações de eventos e exclusões para uma pasta de sessão (`Normal`, `Quedas` ou `Sinteticos`).

    Prioridade:
      1. Arquivos dentro da própria pasta da sessão (`pasta/anotacoes.csv`, `pasta/exclusoes.csv`).
      2. Tabelas globais (`<origem>/anotacoes.csv`, `<origem>/exclusoes.csv`), associadas por
         nome exato da pasta (ex.: `Q(1)`), caminho relativo (`Quedas/Q(1)`) ou timestamp regex.

    Retorna: (eventos, exclusoes, fonte_anotacao)
    """
    chaves = _chaves_candidatas_pasta(pasta.name, origem=origem)
    eventos: List[Tuple[float, float]] = []
    exclusoes: List[Tuple[float, float]] = []
    espera_evento = origem in {"Quedas", "Sinteticos"}
    fonte = "ausente" if espera_evento else "nao_aplicavel"

    # 1. Exclusões locais (suportadas em Normal, Quedas e Sinteticos)
    local_excl_path = pasta / "exclusoes.csv"
    if local_excl_path.exists():
        try:
            df_ex = pd.read_csv(local_excl_path)
            exclusoes = _extrair_intervalos_df(df_ex, chaves_alvo=chaves, aceitar_todos_se_local=True)
        except Exception as exc:
            logger.warning("Falha ao ler %s: %s", local_excl_path, exc)
    elif exclusoes_globais:
        for k in chaves:
            if k in exclusoes_globais:
                exclusoes = list(exclusoes_globais[k])
                break

    if not espera_evento:
        return [], exclusoes, "nao_aplicavel"

    # 2. Eventos locais (ex.: Dataset/Quedas/Q(1)/anotacoes.csv ou Sinteticos/S(1)/anotacoes.csv)
    local_anot_path = pasta / "anotacoes.csv"
    if local_anot_path.exists():
        try:
            df_an = pd.read_csv(local_anot_path)
            eventos = _extrair_intervalos_df(df_an, chaves_alvo=chaves, aceitar_todos_se_local=True)
            if eventos:
                fonte = "sessao"
        except Exception as exc:
            logger.warning("Falha ao ler %s: %s", local_anot_path, exc)

    # 2b. Fallback local para labels.csv (série temporal seconds_elapsed,label em Sinteticos/)
    local_labels_path = pasta / "labels.csv"
    if not eventos and local_labels_path.exists():
        try:
            df_lbl = pd.read_csv(local_labels_path)
            cols_l = {c.strip().lower(): c for c in df_lbl.columns}
            c_t = cols_l.get("seconds_elapsed")
            c_y = cols_l.get("label") or cols_l.get("y")
            if c_t and c_y:
                t_arr = pd.to_numeric(df_lbl[c_t], errors="coerce").to_numpy(dtype=float)
                y_arr = pd.to_numeric(df_lbl[c_y], errors="coerce").fillna(0).to_numpy(dtype=int)
                valid = np.isfinite(t_arr)
                t_arr, y_arr = t_arr[valid], y_arr[valid]
                pos = y_arr > 0
                if pos.any():
                    padded = np.concatenate(([False], pos, [False]))
                    diff = np.diff(padded.astype(int))
                    starts = np.where(diff == 1)[0]
                    ends = np.where(diff == -1)[0] - 1
                    for s_i, e_i in zip(starts, ends):
                        if t_arr[e_i] > t_arr[s_i]:
                            eventos.append((float(t_arr[s_i]), float(t_arr[e_i])))
                    if eventos:
                        fonte = "labels_csv"
        except Exception as exc:
            logger.warning("Falha ao ler %s: %s", local_labels_path, exc)

    # 3. Fallback para tabela global
    if not eventos and eventos_globais:
        for k in chaves:
            if k in eventos_globais:
                eventos = list(eventos_globais[k])
                fonte = "global"
                break

    return eventos, exclusoes, fonte


def mapear_anotacoes_dataset(
    data_dir: Path,
    origens: Sequence[str] = ("Normal", "Quedas", "Sinteticos"),
) -> Tuple[Dict[str, List[Tuple[float, float]]], Dict[str, List[Tuple[float, float]]], Dict[str, str]]:
    """
    Mapeia eventos e exclusões de todas as gravações do dataset por `session_id` (nome da pasta),
    suportando tanto anotações por sessão (`Quedas/Q(1)/anotacoes.csv`) quanto globais
    (`Quedas/anotacoes.csv`), incluindo a pasta opcional `Sinteticos/`.
    """
    eventos_por_sid: Dict[str, List[Tuple[float, float]]] = {}
    exclusoes_por_sid: Dict[str, List[Tuple[float, float]]] = {}
    fontes_por_sid: Dict[str, str] = {}

    for origem in origens:
        sub = data_dir / origem
        if not sub.exists():
            continue
        eventos_globais = _carregar_tabela_global_intervalos(sub / "anotacoes.csv")
        exclusoes_globais = _carregar_tabela_global_intervalos(sub / "exclusoes.csv")

        for pasta in sorted(sub.iterdir()):
            if not pasta.is_dir():
                continue
            evs, exs, fonte = resolver_anotacoes_sessao(
                pasta, origem, eventos_globais=eventos_globais, exclusoes_globais=exclusoes_globais
            )
            if evs:
                eventos_por_sid[pasta.name] = evs
            if exs:
                exclusoes_por_sid[pasta.name] = exs
            fontes_por_sid[pasta.name] = fonte

    return eventos_por_sid, exclusoes_por_sid, fontes_por_sid
