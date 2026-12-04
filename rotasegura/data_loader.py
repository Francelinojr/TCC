from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import signal

from .annotations import (
    chave_queda,
    mapear_anotacoes_dataset,
    resolver_anotacoes_sessao,
)
from .config import Config

logger = logging.getLogger(__name__)


@dataclass
class BlocoContinuo:
    """Segmento contínuo de uma gravação sem gaps > max_gap_s e dentro de align_tol_s."""
    t: np.ndarray
    acc: np.ndarray      # (n, 3) m/s²
    gyr: np.ndarray      # (n, 3) rad/s
    gra: np.ndarray      # (n, 3) m/s²


@dataclass
class QualidadeSensor:
    n_amostras_brutas: int = 0
    n_nulos_tempo: int = 0
    n_nulos_xyz: int = 0
    n_inf_xyz: int = 0
    n_duplicatas_t: int = 0
    n_dt_negativo: int = 0
    n_trechos_congelados: int = 0
    fs_efetiva_hz: float = float("nan")
    anti_aliasing_aplicado: bool = False
    max_erro_alinhamento_s: float = float("nan")
    pct_cobertura_alinhada: float = 0.0


@dataclass
class Gravacao:
    sid: str
    origem: str                                              # 'Normal', 'Quedas' ou 'Sinteticos'
    blocos: List[BlocoContinuo]                              # Blocos contínuos (anti-gap e alinhados)
    eventos: List[Tuple[float, float]] = field(default_factory=list)
    exclusoes: List[Tuple[float, float]] = field(default_factory=list)
    n_gaps_removidos: int = 0
    fonte_anotacao: str = "nao_aplicavel"                    # 'sessao', 'global', 'ausente', 'nao_aplicavel'
    qualidade_sensores: Dict[str, QualidadeSensor] = field(default_factory=dict)

    @property
    def evento(self) -> Optional[Tuple[float, float]]:
        """Compatibilidade: retorna o primeiro evento anotado (ou None)."""
        return self.eventos[0] if self.eventos else None


def localizar_dataset(cli_path: Optional[str] = None) -> Path:
    candidatos = []
    if cli_path:
        candidatos.append(Path(cli_path))
    if os.environ.get("DATASET_DIR"):
        candidatos.append(Path(os.environ["DATASET_DIR"]))
    candidatos.extend([
        Path("Dataset"),
        Path("Datasetog"),
        Path("/content/Dataset"),
        Path("/content/Datasetog"),
    ])
    for c in candidatos:
        if c.exists() and (c / "Normal").exists() and (c / "Quedas").exists():
            return c
    raise FileNotFoundError("Pasta Dataset/Datasetog com subpastas Normal/ e Quedas/ não encontrada.")


def _contar_trechos_congelados(xyz: np.ndarray, min_run: int) -> int:
    """Conta trechos com >= min_run leituras consecutivas idênticas (sem apagar amostras)."""
    if len(xyz) < min_run:
        return 0
    iguais = np.all(np.diff(xyz, axis=0) == 0.0, axis=1)
    n_trechos = 0
    run = 1
    for flag in iguais:
        if flag:
            run += 1
        else:
            if run >= min_run:
                n_trechos += 1
            run = 1
    if run >= min_run:
        n_trechos += 1
    return n_trechos


def _ler_sensor(path: Path, frozen_run_min: int = 10) -> Tuple[pd.DataFrame, QualidadeSensor]:
    """
    Lê CSV de sensor, registra diagnóstico de qualidade (sem apagar amostras congeladas)
    e garante timestamps estritamente crescentes e finitos.
    """
    raw = pd.read_csv(path, usecols=lambda c: c in {"seconds_elapsed", "x", "y", "z"})
    q = QualidadeSensor(n_amostras_brutas=len(raw))

    df = raw.apply(pd.to_numeric, errors="coerce")
    q.n_nulos_tempo = int(df["seconds_elapsed"].isna().sum())
    xyz_cols = [c for c in ("x", "y", "z") if c in df.columns]
    if len(xyz_cols) < 3:
        raise ValueError(f"Arquivo {path} não contém colunas x, y, z.")

    xyz_raw = df[xyz_cols].to_numpy(dtype=float)
    q.n_nulos_xyz = int(np.isnan(xyz_raw).sum())
    q.n_inf_xyz = int(np.isinf(xyz_raw).sum())

    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["seconds_elapsed"]).copy()
    if len(df) >= 2:
        t_bruto = df["seconds_elapsed"].to_numpy(dtype=float)
        dt_bruto = np.diff(t_bruto)
        q.n_dt_negativo = int((dt_bruto < 0).sum())
        q.n_duplicatas_t = int((dt_bruto == 0).sum())

    # Ordena por tempo e agrega timestamps exatamente duplicados pela média (preservando a grade)
    df = df.sort_values("seconds_elapsed", kind="mergesort")
    if df["seconds_elapsed"].duplicated().any():
        df = df.groupby("seconds_elapsed", as_index=False)[["x", "y", "z"]].mean()
    df = df.reset_index(drop=True)

    # Diagnostica trechos congelados sem removê-los (preserva o tempo real)
    xyz_clean = df[["x", "y", "z"]].dropna().to_numpy(dtype=float)
    q.n_trechos_congelados = _contar_trechos_congelados(xyz_clean, min_run=frozen_run_min)

    if len(df) >= 2:
        dt = np.diff(df["seconds_elapsed"].to_numpy(dtype=float))
        dt_pos = dt[dt > 0]
        if len(dt_pos):
            q.fs_efetiva_hz = float(1.0 / np.median(dt_pos))

    return df, q


def _intervalos_continuos(
    sensores: Dict[str, pd.DataFrame],
    max_gap_s: float,
    min_dur_s: float,
) -> Tuple[List[Tuple[float, float]], int]:
    """Encontra sub-intervalos [t_ini, t_fim] livres de gaps > max_gap_s em TODOS os sensores."""
    for df in sensores.values():
        if len(df) < 2:
            return [], 0

    ini = max(float(df["seconds_elapsed"].min()) for df in sensores.values())
    fim = min(float(df["seconds_elapsed"].max()) for df in sensores.values())
    if fim - ini < min_dur_s:
        return [], 0

    gaps: List[Tuple[float, float]] = []
    for df in sensores.values():
        t = df["seconds_elapsed"].to_numpy(float)
        dt = np.diff(t)
        idx = np.where(dt > max_gap_s)[0]
        for i in idx:
            a, b = float(t[i]), float(t[i + 1])
            if b > ini and a < fim:
                gaps.append((max(a, ini), min(b, fim)))

    if not gaps:
        return [(ini, fim)], 0

    gaps.sort()
    merged = [gaps[0]]
    for a, b in gaps[1:]:
        la, lb = merged[-1]
        if a <= lb:
            merged[-1] = (la, max(lb, b))
        else:
            merged.append((a, b))

    intervalos = []
    cursor = ini
    for a, b in merged:
        if a - cursor >= min_dur_s:
            intervalos.append((cursor, a))
        cursor = max(cursor, b)
    if fim - cursor >= min_dur_s:
        intervalos.append((cursor, fim))

    return intervalos, len(merged)


def _distancia_amostra_mais_proxima(t_alvo: np.ndarray, ts_sensor: np.ndarray) -> np.ndarray:
    """Calcula a distância temporal mínima de cada ponto de `t_alvo` até `ts_sensor` ordenado."""
    idx_dir = np.searchsorted(ts_sensor, t_alvo, side="left")
    idx_esq = np.clip(idx_dir - 1, 0, len(ts_sensor) - 1)
    idx_dir = np.clip(idx_dir, 0, len(ts_sensor) - 1)
    dist_esq = np.abs(t_alvo - ts_sensor[idx_esq])
    dist_dir = np.abs(ts_sensor[idx_dir] - t_alvo)
    return np.minimum(dist_esq, dist_dir)


def _reamostrar_sensor_bloco(
    df_sensor: pd.DataFrame,
    t_alvo: np.ndarray,
    fs_alvo: float,
    usar_anti_aliasing: bool = True,
) -> Tuple[np.ndarray, bool]:
    """
    Reamostra um sensor (x, y, z) para a grade uniforme `t_alvo` em `fs_alvo` Hz.
    Quando a taxa efetiva do sensor no bloco é maior que `fs_alvo * 1.05` e
    `usar_anti_aliasing=True`, interpola para uma grade fina múltipla de `fs_alvo`
    e aplica `scipy.signal.resample_poly` (com filtro passa-baixa anti-aliasing).
    """
    ts = df_sensor["seconds_elapsed"].to_numpy(dtype=float)
    xyz = np.column_stack([
        df_sensor[c].interpolate(method="linear").bfill().ffill().to_numpy(dtype=float)
        for c in ("x", "y", "z")
    ])

    mask_blk = (ts >= t_alvo[0] - 0.1) & (ts <= t_alvo[-1] + 0.1)
    ts_blk = ts[mask_blk] if mask_blk.sum() >= 3 else ts
    dt_blk = np.diff(ts_blk)
    dt_pos = dt_blk[dt_blk > 0]
    fs_raw = float(1.0 / np.median(dt_pos)) if len(dt_pos) else fs_alvo

    if usar_anti_aliasing and fs_raw > fs_alvo * 1.05 and len(t_alvo) >= 16:
        fator = int(np.clip(np.ceil(fs_raw / fs_alvo), 2, 20))
        n_alvo = len(t_alvo)
        t_fine = t_alvo[0] + np.arange(n_alvo * fator, dtype=float) / (fs_alvo * fator)
        xyz_fine = np.column_stack([np.interp(t_fine, ts, xyz[:, j]) for j in range(3)])
        xyz_res = signal.resample_poly(xyz_fine, up=1, down=fator, axis=0, padtype="line")
        if len(xyz_res) > n_alvo:
            xyz_res = xyz_res[:n_alvo]
        elif len(xyz_res) < n_alvo:
            pad = np.repeat(xyz_res[-1:], n_alvo - len(xyz_res), axis=0)
            xyz_res = np.vstack([xyz_res, pad])
        return xyz_res, True

    xyz_interp = np.column_stack([np.interp(t_alvo, ts, xyz[:, j]) for j in range(3)])
    return xyz_interp, False


def _subsegmentos_validos(mask: np.ndarray, min_len: int) -> List[Tuple[int, int]]:
    """Retorna fatias [ini, fim) contíguas onde `mask` é True com comprimento >= min_len."""
    if len(mask) < min_len:
        return []
    if mask.all():
        return [(0, len(mask))]
    padded = np.concatenate(([False], mask, [False]))
    changes = np.diff(padded.astype(int))
    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]
    return [(int(s), int(e)) for s, e in zip(starts, ends) if (e - s) >= min_len]


def carregar_gravacao(
    pasta: Path,
    origem: str,
    cfg: Config,
    eventos: Optional[Sequence[Tuple[float, float]]] = None,
    exclusoes: Optional[Sequence[Tuple[float, float]]] = None,
    quebrar_em_gaps: bool = True,
    fonte_anotacao: str = "nao_aplicavel",
    evento: Optional[Tuple[float, float]] = None,
) -> Optional[Gravacao]:
    """
    Carrega os sensores principais (Accelerometer, Gravity, Gyroscope) de uma gravação,
    valida qualidade e tolerância de alinhamento temporal, e reamostra com anti-aliasing.
    """
    nomes = ("Accelerometer", "Gravity", "Gyroscope")
    if not all((pasta / f"{n}.csv").exists() for n in nomes):
        return None

    sensores: Dict[str, pd.DataFrame] = {}
    qualidade: Dict[str, QualidadeSensor] = {}
    for n in nomes:
        df_s, q_s = _ler_sensor(pasta / f"{n}.csv", frozen_run_min=cfg.frozen_run_min_amostras)
        sensores[n] = df_s
        qualidade[n] = q_s

    gap_efetivo = min(cfg.max_gap_s, 2.0 * cfg.align_tol_s) if quebrar_em_gaps else cfg.max_gap_s
    if quebrar_em_gaps:
        intervalos, n_gaps = _intervalos_continuos(sensores, gap_efetivo, cfg.janela_s)
    else:
        ini = max(float(df["seconds_elapsed"].min()) for df in sensores.values())
        fim = min(float(df["seconds_elapsed"].max()) for df in sensores.values())
        intervalos = [(ini, fim)] if (fim - ini) >= cfg.janela_s else []
        n_gaps = 0

    if not intervalos:
        return None

    min_amostras = int(round(cfg.janela_s * cfg.fs))
    blocos: List[BlocoContinuo] = []
    max_err_por_sensor = {n: 0.0 for n in nomes}
    total_pts_alvo = 0
    pts_ok_por_sensor = {n: 0 for n in nomes}

    for a, b in intervalos:
        t = np.arange(a, b + 1e-9, 1.0 / cfg.fs)
        if len(t) < min_amostras:
            continue

        total_pts_alvo += len(t)
        mask_alinhado = np.ones(len(t), dtype=bool)
        for n in nomes:
            ts = sensores[n]["seconds_elapsed"].to_numpy(dtype=float)
            dist = _distancia_amostra_mais_proxima(t, ts)
            ok = dist <= (cfg.align_tol_s + 1e-9)
            pts_ok_por_sensor[n] += int(ok.sum())
            if ok.any():
                max_err_por_sensor[n] = max(max_err_por_sensor[n], float(dist[ok].max()))
            mask_alinhado &= ok

        for s_idx, e_idx in _subsegmentos_validos(mask_alinhado, min_len=min_amostras):
            t_seg = t[s_idx:e_idx]
            acc_seg, aa_acc = _reamostrar_sensor_bloco(sensores["Accelerometer"], t_seg, cfg.fs, cfg.usar_anti_aliasing)
            gyr_seg, aa_gyr = _reamostrar_sensor_bloco(sensores["Gyroscope"], t_seg, cfg.fs, cfg.usar_anti_aliasing)
            gra_seg, aa_gra = _reamostrar_sensor_bloco(sensores["Gravity"], t_seg, cfg.fs, cfg.usar_anti_aliasing)

            qualidade["Accelerometer"].anti_aliasing_aplicado |= aa_acc
            qualidade["Gyroscope"].anti_aliasing_aplicado |= aa_gyr
            qualidade["Gravity"].anti_aliasing_aplicado |= aa_gra

            blocos.append(BlocoContinuo(t=t_seg, acc=acc_seg, gyr=gyr_seg, gra=gra_seg))

    for n in nomes:
        qualidade[n].max_erro_alinhamento_s = max_err_por_sensor[n] if total_pts_alvo > 0 else float("nan")
        qualidade[n].pct_cobertura_alinhada = (
            100.0 * pts_ok_por_sensor[n] / total_pts_alvo if total_pts_alvo > 0 else 0.0
        )

    if not blocos:
        return None

    lista_eventos = list(eventos) if eventos is not None else ([evento] if evento is not None else [])
    return Gravacao(
        sid=pasta.name,
        origem=origem,
        blocos=blocos,
        eventos=lista_eventos,
        exclusoes=list(exclusoes or []),
        n_gaps_removidos=n_gaps,
        fonte_anotacao=fonte_anotacao,
        qualidade_sensores=qualidade,
    )


def carregar_todas_gravacoes(
    data_dir: Path,
    cfg: Config,
    quebrar_em_gaps: bool = True,
) -> List[Gravacao]:
    """
    Carrega gravações de `Normal/`, `Quedas/` e opcionalmente `Sinteticos/`
    (conforme `cfg.incluir_sinteticos`), associando anotações e exclusões por sessão
    ou globais.
    """
    origens = ["Normal", "Quedas"]
    if cfg.incluir_sinteticos != "ignorar" and (data_dir / "Sinteticos").exists():
        origens.append("Sinteticos")

    eventos_por_sid, exclusoes_por_sid, fontes_por_sid = mapear_anotacoes_dataset(data_dir, origens=origens)

    gravacoes: List[Gravacao] = []
    n_sem_anot = 0
    for origem in origens:
        sub = data_dir / origem
        if not sub.exists():
            continue
        for pasta in sorted(sub.iterdir()):
            if not pasta.is_dir():
                continue
            espera_ev = origem in {"Quedas", "Sinteticos"}
            evs = eventos_por_sid.get(pasta.name, []) if espera_ev else []
            exs = exclusoes_por_sid.get(pasta.name, [])
            fonte = fontes_por_sid.get(pasta.name, "ausente" if espera_ev else "nao_aplicavel")

            if espera_ev and not evs:
                n_sem_anot += 1
                logger.warning(
                    "Gravação de %s '%s' sem anotação temporal válida (fonte=%s).",
                    origem,
                    pasta.name,
                    fonte,
                )

            g = carregar_gravacao(
                pasta=pasta,
                origem=origem,
                cfg=cfg,
                eventos=evs,
                exclusoes=exs,
                quebrar_em_gaps=quebrar_em_gaps,
                fonte_anotacao=fonte,
            )
            if g is not None:
                gravacoes.append(g)

    if n_sem_anot > 0:
        logger.warning("Total de %d gravações em Quedas/Sinteticos sem anotação temporal associada.", n_sem_anot)
    return gravacoes


def resumir_qualidade_gravacoes(gravacoes: Sequence[Gravacao]) -> pd.DataFrame:
    """Gera tabela de auditoria de qualidade e associação de anotações por gravação."""
    linhas = []
    for g in gravacoes:
        dur_s = sum(float(b.t[-1] - b.t[0]) for b in g.blocos if len(b.t) >= 2)
        row = {
            "session_id": g.sid,
            "origem": g.origem,
            "fonte_anotacao": g.fonte_anotacao,
            "n_eventos": len(g.eventos),
            "n_exclusoes": len(g.exclusoes),
            "n_blocos": len(g.blocos),
            "n_gaps_removidos": g.n_gaps_removidos,
            "duracao_util_s": round(dur_s, 3),
        }
        for s_nome, q in g.qualidade_sensores.items():
            pref = s_nome[:3].lower()
            row[f"{pref}_fs_hz"] = round(q.fs_efetiva_hz, 2) if np.isfinite(q.fs_efetiva_hz) else np.nan
            row[f"{pref}_anti_aliasing"] = q.anti_aliasing_aplicado
            row[f"{pref}_max_err_alin_ms"] = (
                round(q.max_erro_alinhamento_s * 1000.0, 3) if np.isfinite(q.max_erro_alinhamento_s) else np.nan
            )
            row[f"{pref}_cobertura_pct"] = round(q.pct_cobertura_alinhada, 2)
            row[f"{pref}_congelados"] = q.n_trechos_congelados
            row[f"{pref}_dup_t"] = q.n_duplicatas_t
            row[f"{pref}_dt_neg"] = q.n_dt_negativo
        linhas.append(row)
    return pd.DataFrame(linhas)


__all__ = [
    "BlocoContinuo",
    "QualidadeSensor",
    "Gravacao",
    "chave_queda",
    "localizar_dataset",
    "mapear_anotacoes_dataset",
    "resolver_anotacoes_sessao",
    "carregar_gravacao",
    "carregar_todas_gravacoes",
    "resumir_qualidade_gravacoes",
]
