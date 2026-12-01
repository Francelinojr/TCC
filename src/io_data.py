from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import Config


@dataclass
class BlocoContinuo:
    """Segmento contínuo de uma gravação sem gaps > max_gap_s."""
    t: np.ndarray
    acc: np.ndarray      # (n, 3) m/s²
    gyr: np.ndarray      # (n, 3) rad/s
    gra: np.ndarray      # (n, 3) m/s²


@dataclass
class Gravacao:
    sid: str
    origem: str                                      # 'Normal' ou 'Quedas'
    blocos: List[BlocoContinuo]                      # Blocos contínuos (anti-gap)
    evento: Optional[Tuple[float, float]] = None     # (start_time, end_time) em s
    exclusoes: List[Tuple[float, float]] = field(default_factory=list)
    n_gaps_removidos: int = 0


def chave_queda(nome_pasta: str) -> Optional[str]:
    m = re.search(r"(\d{4})_(\d{2})_(\d{2})_(\d{2})_(\d{2})_(\d{2})", nome_pasta)
    if not m:
        return None
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}_{m.group(4)}-{m.group(5)}-{m.group(6)}"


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


def _ler_sensor(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=lambda c: c in {"seconds_elapsed", "x", "y", "z"})
    df = df.apply(pd.to_numeric, errors="coerce").dropna(subset=["seconds_elapsed"])
    return df.sort_values("seconds_elapsed").drop_duplicates("seconds_elapsed").reset_index(drop=True)


def _intervalos_continuos(
    sensores: Dict[str, pd.DataFrame],
    max_gap_s: float,
    min_dur_s: float,
) -> Tuple[List[Tuple[float, float]], int]:
    """Encontra sub-intervalos [t_ini, t_fim] livres de gaps > max_gap_s em TODOS os sensores."""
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


def carregar_gravacao(
    pasta: Path,
    origem: str,
    cfg: Config,
    evento: Optional[Tuple[float, float]] = None,
    exclusoes: Optional[List[Tuple[float, float]]] = None,
    quebrar_em_gaps: bool = True,
) -> Optional[Gravacao]:
    nomes = ["Accelerometer", "Gravity", "Gyroscope"]
    if not all((pasta / f"{n}.csv").exists() for n in nomes):
        return None

    sensores = {n: _ler_sensor(pasta / f"{n}.csv") for n in nomes}
    if quebrar_em_gaps:
        intervalos, n_gaps = _intervalos_continuos(sensores, cfg.max_gap_s, cfg.janela_s)
    else:
        ini = max(float(df["seconds_elapsed"].min()) for df in sensores.values())
        fim = min(float(df["seconds_elapsed"].max()) for df in sensores.values())
        intervalos = [(ini, fim)] if (fim - ini) >= cfg.janela_s else []
        n_gaps = 0

    if not intervalos:
        return None

    blocos: List[BlocoContinuo] = []
    for a, b in intervalos:
        t = np.arange(a, b + 1e-9, 1.0 / cfg.fs)
        if len(t) < int(cfg.janela_s * cfg.fs):
            continue

        def interp_xyz(nome: str) -> np.ndarray:
            d = sensores[nome]
            ts = d["seconds_elapsed"].to_numpy(float)
            return np.column_stack([
                np.interp(t, ts, d[c].interpolate().bfill().ffill().to_numpy(float))
                for c in ("x", "y", "z")
            ])

        blocos.append(
            BlocoContinuo(
                t=t,
                acc=interp_xyz("Accelerometer"),
                gyr=interp_xyz("Gyroscope"),
                gra=interp_xyz("Gravity"),
            )
        )

    if not blocos:
        return None

    return Gravacao(
        sid=pasta.name,
        origem=origem,
        blocos=blocos,
        evento=evento,
        exclusoes=list(exclusoes or []),
        n_gaps_removidos=n_gaps,
    )


def carregar_todas_gravacoes(
    data_dir: Path,
    cfg: Config,
    quebrar_em_gaps: bool = True,
) -> List[Gravacao]:
    anot = pd.read_csv(data_dir / "Quedas" / "anotacoes.csv")
    excl = pd.read_csv(data_dir / "Quedas" / "exclusoes.csv")

    eventos = {
        str(r["session_id"]).split("/")[-1]: (float(r["start_time"]), float(r["end_time"]))
        for _, r in anot.iterrows()
    }
    exclusoes: Dict[str, List[Tuple[float, float]]] = {}
    for _, r in excl.iterrows():
        key = str(r["session_id"]).split("/")[-1]
        exclusoes.setdefault(key, []).append((float(r["start_time"]), float(r["end_time"])))

    gravacoes: List[Gravacao] = []
    for origem in ("Normal", "Quedas"):
        for pasta in sorted((data_dir / origem).iterdir()):
            if not pasta.is_dir():
                continue
            if origem == "Quedas":
                key = chave_queda(pasta.name)
                g = carregar_gravacao(pasta, origem, cfg, eventos.get(key), exclusoes.get(key, []), quebrar_em_gaps)
            else:
                g = carregar_gravacao(pasta, origem, cfg, None, None, quebrar_em_gaps)
            if g is not None:
                gravacoes.append(g)
    return gravacoes
