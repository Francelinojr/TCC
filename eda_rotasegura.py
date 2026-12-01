#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Análise Exploratória Completa e Auditoria de Qualidade de Dados — RotaSegura (TCC)

Objetivo:
    Inspecionar exaustivamente os dados brutos dos sensores (Accelerometer, Gravity,
    Gyroscope, Orientation, TotalAcceleration, Metadata, anotações e exclusões) e os
    atributos janelados, levantando:
      1. Inventário de pastas, arquivos, metadados e cobertura de anotações/exclusões.
      2. Qualidade dos dados brutos (tipos, nulos, infinitos, duplicatas, taxa de
         amostragem real, jitter, gaps temporais, alinhamento entre sensores e
         consistência física de gravidade e quaternions).
      3. Estatísticas descritivas completas (range, percentis, dispersão, assimetria,
         curtose, outliers) por classe e por sub-recorte (Normal, Pré/Pós-Queda, Evento).
      4. Auditoria de viés de contexto (domain shift) entre pastas Normal e Quedas
         usando testes estatísticos (KS, Mann-Whitney, Wasserstein, Cohen's d).
      5. Auditoria de janelamento, balanço de classes, colinearidade com o target
         (Pearson, Spearman, AUC univariada) e multicolinearidade/redundância entre
         features (pares |r| >= 0.90 e clusters de redundância).
      6. Análise espectral (PSD/Welch) para validar frequência de vibração vs impacto.

Uso:
    python eda_rotasegura.py --data-dir ./Dataset --out-dir ./eda_outputs
    python eda_rotasegura.py --data-dir ./Datasetog --skip-window-eda  # só dados brutos
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal, stats
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({"figure.dpi": 130, "axes.titlesize": 11, "figure.figsize": (11, 5)})


# ==============================================================================
# CONFIGURAÇÕES PADRÃO
# ==============================================================================
CORE_SENSORS = {
    "Accelerometer": ["x", "y", "z"],
    "Gravity": ["x", "y", "z"],
    "Gyroscope": ["x", "y", "z"],
    "Orientation": ["qz", "qy", "qx", "qw", "roll", "pitch", "yaw"],
}
EXTRA_SENSORS = [
    "AccelerometerUncalibrated",
    "GyroscopeUncalibrated",
    "TotalAcceleration",
    "Location",
    "Annotation",
    "Metadata",
]

FS = 100.0
JANELA_S = 2.0
PASSO_S = 1.0
CORTE_HZ = 20.0
ORDEM_FILTRO = 4
SOBREPOSICAO_MIN = 0.5
LAG_GRA = 5

CANAIS = [
    "acc_x", "acc_y", "acc_z", "acc_mag",
    "gyr_x", "gyr_y", "gyr_z", "gyr_mag",
    "gra_x", "gra_y", "gra_z",
    "ori_roll", "ori_pitch",
    "jerk_mag", "gra_rate",
]

PARES_CORR = [
    ("acc_x", "acc_y"), ("acc_x", "acc_z"), ("acc_y", "acc_z"),
    ("gyr_x", "gyr_y"), ("gyr_x", "gyr_z"), ("gyr_y", "gyr_z"),
    ("gra_x", "gra_y"), ("gra_x", "gra_z"), ("gra_y", "gra_z"),
    ("ori_roll", "ori_pitch"), ("acc_mag", "gyr_mag"),
]


# ==============================================================================
# UTILITÁRIOS
# ==============================================================================
def chave_queda(nome_pasta: str) -> Optional[str]:
    """Extrai chave YYYY-MM-DD_HH-MM-SS do nome da pasta de queda."""
    m = re.search(r"(\d{4})_(\d{2})_(\d{2})_(\d{2})_(\d{2})_(\d{2})", nome_pasta)
    if not m:
        return None
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}_{m.group(4)}-{m.group(5)}-{m.group(6)}"


def localizar_dataset(cli_path: Optional[str]) -> Path:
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
        Path("/content/drive/MyDrive/Dataset"),
        Path("/content/drive/MyDrive/Datasetog"),
    ])
    for c in candidatos:
        if c.exists() and (c / "Normal").exists() and (c / "Quedas").exists():
            return c
    raise FileNotFoundError(
        "Diretório do dataset não encontrado com subpastas 'Normal' e 'Quedas'. "
        "Informe via --data-dir /caminho/para/Dataset"
    )


def salvar_csv(df: pd.DataFrame, out_dir: Path, nome: str, index: bool = False) -> Path:
    path = out_dir / "tables" / f"{nome}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index, encoding="utf-8-sig")
    return path


def salvar_fig(out_dir: Path, nome: str) -> Path:
    path = out_dir / "figures" / f"{nome}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.gcf().savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    pooled = np.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / max(len(a) + len(b) - 2, 1))
    if pooled < 1e-12:
        return 0.0
    return float((np.mean(a) - np.mean(b)) / pooled)


def resumo_estatistico_serie(x: np.ndarray) -> Dict[str, float]:
    x = np.asarray(x, dtype=float)
    total = len(x)
    n_nan = int(np.isnan(x).sum())
    n_inf = int(np.isinf(x).sum())
    valid = x[np.isfinite(x)]
    if len(valid) == 0:
        return {
            "count": 0, "n_nan": n_nan, "n_inf": n_inf,
            "mean": np.nan, "std": np.nan, "min": np.nan,
            "p01": np.nan, "p05": np.nan, "p25": np.nan, "median": np.nan,
            "p75": np.nan, "p95": np.nan, "p99": np.nan, "max": np.nan,
            "range": np.nan, "iqr": np.nan, "skew": np.nan, "kurt": np.nan,
            "pct_zeros": np.nan, "pct_outliers_iqr": np.nan, "pct_outliers_z3": np.nan,
        }
    p01, p05, p25, p50, p75, p95, p99 = np.percentile(valid, [1, 5, 25, 50, 75, 95, 99])
    mean = float(np.mean(valid))
    std = float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0
    iqr = float(p75 - p25)
    low, high = p25 - 1.5 * iqr, p75 + 1.5 * iqr
    pct_out_iqr = float(((valid < low) | (valid > high)).mean() * 100.0)
    pct_out_z3 = float((np.abs(valid - mean) > 3 * std).mean() * 100.0) if std > 1e-12 else 0.0
    pct_zeros = float((valid == 0.0).mean() * 100.0)
    sk = float(stats.skew(valid)) if std > 1e-12 else 0.0
    ku = float(stats.kurtosis(valid)) if std > 1e-12 else 0.0
    return {
        "count": int(len(valid)),
        "n_total": int(total),
        "n_nan": n_nan,
        "n_inf": n_inf,
        "mean": mean,
        "std": std,
        "min": float(np.min(valid)),
        "p01": float(p01),
        "p05": float(p05),
        "p25": float(p25),
        "median": float(p50),
        "p75": float(p75),
        "p95": float(p95),
        "p99": float(p99),
        "max": float(np.max(valid)),
        "range": float(np.max(valid) - np.min(valid)),
        "iqr": iqr,
        "skew": sk,
        "kurt": ku,
        "pct_zeros": pct_zeros,
        "pct_outliers_iqr": pct_out_iqr,
        "pct_outliers_z3": pct_out_z3,
    }


# ==============================================================================
# BLOCO 1: INVENTÁRIO, METADADOS E ANOTAÇÕES
# ==============================================================================
def auditar_inventario_e_anotacoes(data_dir: Path, out_dir: Path) -> Tuple[pd.DataFrame, Dict, Dict, pd.DataFrame]:
    print("\n[1/6] Auditando inventário de pastas, arquivos, metadados e anotações...")

    anot_path = data_dir / "Quedas" / "anotacoes.csv"
    excl_path = data_dir / "Quedas" / "exclusoes.csv"
    jan250_path = data_dir / "Quedas" / "janelas_250ms.csv"

    eventos: Dict[str, Tuple[float, float]] = {}
    exclusoes: Dict[str, List[Tuple[float, float]]] = defaultdict(list)

    anot_info = {}
    if anot_path.exists():
        anot_df = pd.read_csv(anot_path)
        anot_info["anotacoes_shape"] = anot_df.shape
        anot_info["anotacoes_cols"] = list(anot_df.columns)
        anot_info["anotacoes_nulls"] = anot_df.isnull().sum().to_dict()
        for _, r in anot_df.iterrows():
            key = str(r["session_id"]).split("/")[-1]
            eventos[key] = (float(r["start_time"]), float(r["end_time"]))
        anot_df["duracao_evento_s"] = anot_df["end_time"] - anot_df["start_time"]
        salvar_csv(anot_df, out_dir, "01a_anotacoes_auditadas")
    else:
        print("  [AVISO] Quedas/anotacoes.csv não encontrado.")

    if excl_path.exists():
        excl_df = pd.read_csv(excl_path)
        anot_info["exclusoes_shape"] = excl_df.shape
        anot_info["exclusoes_cols"] = list(excl_df.columns)
        anot_info["exclusoes_nulls"] = excl_df.isnull().sum().to_dict()
        for _, r in excl_df.iterrows():
            key = str(r["session_id"]).split("/")[-1]
            exclusoes[key].append((float(r["start_time"]), float(r["end_time"])))
        excl_df["duracao_exclusao_s"] = excl_df["end_time"] - excl_df["start_time"]
        salvar_csv(excl_df, out_dir, "01b_exclusoes_auditadas")
    else:
        print("  [AVISO] Quedas/exclusoes.csv não encontrado.")

    if jan250_path.exists():
        j250 = pd.read_csv(jan250_path)
        anot_info["janelas_250ms_shape"] = j250.shape
        anot_info["janelas_250ms_cols"] = list(j250.columns)

    linhas_inv = []
    metadados = []
    chaves_pastas_quedas = set()

    for origem in ["Normal", "Quedas"]:
        base = data_dir / origem
        for pasta in sorted(base.iterdir()):
            if not pasta.is_dir():
                continue
            csvs = sorted(p.stem for p in pasta.glob("*.csv"))
            key = chave_queda(pasta.name) if origem == "Quedas" else None
            if key:
                chaves_pastas_quedas.add(key)

            ev = eventos.get(key) if key else None
            ex = exclusoes.get(key, []) if key else []

            row = {
                "origem": origem,
                "session_id": pasta.name,
                "chave_queda": key,
                "n_csvs": len(csvs),
                "tem_evento": ev is not None,
                "evento_inicio_s": ev[0] if ev else np.nan,
                "evento_fim_s": ev[1] if ev else np.nan,
                "evento_duracao_s": (ev[1] - ev[0]) if ev else np.nan,
                "n_exclusoes_csv": len(ex),
                "tamanho_total_kb": round(sum(p.stat().st_size for p in pasta.glob("*.csv")) / 1024.0, 2),
            }
            for s in list(CORE_SENSORS.keys()) + EXTRA_SENSORS:
                row[f"has_{s}"] = s in csvs
            linhas_inv.append(row)

            meta_file = pasta / "Metadata.csv"
            if meta_file.exists():
                try:
                    m = pd.read_csv(meta_file)
                    m.insert(0, "session_id", pasta.name)
                    m.insert(0, "origem", origem)
                    metadados.append(m)
                except Exception as e:
                    print(f"  [ERRO] Falha ao ler Metadata.csv em {pasta.name}: {e}")

    inv_df = pd.DataFrame(linhas_inv)
    salvar_csv(inv_df, out_dir, "01_inventario_gravacoes")

    meta_df = pd.concat(metadados, ignore_index=True) if metadados else pd.DataFrame()
    if not meta_df.empty:
        salvar_csv(meta_df, out_dir, "01c_metadados_consolidados")

    # Anotações/exclusões órfãs (presentes no CSV mas sem pasta correspondente)
    anot_orfas = sorted(set(eventos.keys()) - chaves_pastas_quedas)
    excl_orfas = sorted(set(exclusoes.keys()) - chaves_pastas_quedas)
    anot_info["anotacoes_orfas"] = anot_orfas
    anot_info["exclusoes_orfas"] = excl_orfas
    with open(out_dir / "tables" / "01d_resumo_anotacoes.json", "w", encoding="utf-8") as f:
        json.dump(anot_info, f, indent=2, ensure_ascii=False, default=str)

    print(f"  Gravações encontradas: {len(inv_df)} "
          f"(Normal={int((inv_df.origem == 'Normal').sum())}, Quedas={int((inv_df.origem == 'Quedas').sum())})")
    print(f"  Anotações órfãs: {len(anot_orfas)} | Exclusões órfãs: {len(excl_orfas)}")
    return inv_df, eventos, exclusoes, meta_df


# ==============================================================================
# BLOCO 2 & 3: QUALIDADE DOS DADOS BRUTOS + ESTATÍSTICAS E RANGES
# ==============================================================================
def auditar_sinais_brutos(
    data_dir: Path,
    inv_df: pd.DataFrame,
    eventos: Dict[str, Tuple[float, float]],
    exclusoes: Dict[str, List[Tuple[float, float]]],
    out_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Dict[str, np.ndarray]]]:
    print("\n[2/6] Auditando qualidade dos sinais brutos (schema, taxas, gaps, física, alinhamento)...")

    qualidade_rows = []
    alinhamento_rows = []
    schema_tracker = defaultdict(set)
    dtype_tracker = defaultdict(lambda: defaultdict(set))

    # Acumuladores por grupo para estatísticas globais e testes de contexto
    # Grupos: 'Normal', 'Quedas_PrePos', 'Quedas_Evento'
    canais_brutos_nomes = [
        "acc_x", "acc_y", "acc_z", "acc_mag",
        "gyr_x", "gyr_y", "gyr_z", "gyr_mag",
        "gra_x", "gra_y", "gra_z", "gra_mag",
        "ori_roll", "ori_pitch", "ori_yaw", "ori_qnorm",
    ]
    pools: Dict[str, Dict[str, List[np.ndarray]]] = {
        grp: {c: [] for c in canais_brutos_nomes}
        for grp in ["Normal", "Quedas_PrePos", "Quedas_Evento"]
    }

    # Para PSD (amostras reamostradas a 100 Hz)
    psd_pools = {
        "Normal": {"acc_mag": [], "gyr_mag": []},
        "Quedas_PrePos": {"acc_mag": [], "gyr_mag": []},
        "Quedas_Evento": {"acc_mag": [], "gyr_mag": []},
    }

    for _, inv_row in inv_df.iterrows():
        origem = inv_row["origem"]
        sid = inv_row["session_id"]
        key = inv_row["chave_queda"]
        pasta = data_dir / origem / sid
        ev = eventos.get(key) if origem == "Quedas" else None
        ex_list = exclusoes.get(key, []) if origem == "Quedas" else []

        sensores_lidos: Dict[str, pd.DataFrame] = {}

        for sensor_name, expected_cols in CORE_SENSORS.items():
            fpath = pasta / f"{sensor_name}.csv"
            if not fpath.exists():
                qualidade_rows.append({
                    "origem": origem, "session_id": sid, "sensor": sensor_name,
                    "arquivo_existe": False,
                })
                continue

            df = pd.read_csv(fpath)
            schema_tracker[sensor_name].add(tuple(df.columns))
            for col, dt in df.dtypes.items():
                dtype_tracker[sensor_name][col].add(str(dt))

            n_rows = len(df)
            cols_num = [c for c in ["seconds_elapsed", *expected_cols] if c in df.columns]
            df_num = df[cols_num].apply(pd.to_numeric, errors="coerce")

            n_nulls_total = int(df_num.isnull().sum().sum())
            n_inf_total = int(np.isinf(df_num.to_numpy(dtype=float)).sum())

            t_sec = df_num["seconds_elapsed"].dropna().to_numpy(dtype=float)
            if len(t_sec) >= 2:
                dt_raw = np.diff(t_sec)
                n_dup_t = int((dt_raw == 0).sum())
                n_neg_dt = int((dt_raw < 0).sum())
                dt_pos = dt_raw[dt_raw > 0]
                med_dt = float(np.median(dt_pos)) if len(dt_pos) else np.nan
                fs_est = float(1.0 / med_dt) if med_dt and med_dt > 0 else np.nan
                std_dt = float(np.std(dt_pos)) if len(dt_pos) else np.nan
                max_dt = float(np.max(dt_pos)) if len(dt_pos) else np.nan
                min_dt = float(np.min(dt_pos)) if len(dt_pos) else np.nan
                n_gaps_3x = int((dt_pos > 3.0 * med_dt).sum()) if med_dt and med_dt > 0 else 0
                n_gaps_50ms = int((dt_pos > 0.05).sum())
                t_ini, t_fim = float(t_sec.min()), float(t_sec.max())
                duracao = t_fim - t_ini
            else:
                n_dup_t = n_neg_dt = n_gaps_3x = n_gaps_50ms = 0
                med_dt = fs_est = std_dt = max_dt = min_dt = t_ini = t_fim = duracao = np.nan

            # Checagem de sinal travado (constante)
            n_const_cols = 0
            for c in expected_cols:
                if c in df_num.columns:
                    v = df_num[c].dropna().to_numpy(dtype=float)
                    if len(v) > 5 and np.std(v) < 1e-9:
                        n_const_cols += 1

            # Checagens físicas
            phys_mean = phys_std = phys_min = phys_max = np.nan
            if sensor_name == "Gravity" and all(c in df_num.columns for c in ["x", "y", "z"]):
                norm = np.linalg.norm(df_num[["x", "y", "z"]].dropna().to_numpy(float), axis=1)
                if len(norm):
                    phys_mean, phys_std, phys_min, phys_max = (
                        float(norm.mean()), float(norm.std()), float(norm.min()), float(norm.max())
                    )
            elif sensor_name == "Orientation" and all(c in df_num.columns for c in ["qx", "qy", "qz", "qw"]):
                qnorm = np.linalg.norm(df_num[["qx", "qy", "qz", "qw"]].dropna().to_numpy(float), axis=1)
                if len(qnorm):
                    phys_mean, phys_std, phys_min, phys_max = (
                        float(qnorm.mean()), float(qnorm.std()), float(qnorm.min()), float(qnorm.max())
                    )

            qualidade_rows.append({
                "origem": origem,
                "session_id": sid,
                "sensor": sensor_name,
                "arquivo_existe": True,
                "n_linhas": n_rows,
                "t_ini_s": round(t_ini, 4) if np.isfinite(t_ini) else np.nan,
                "t_fim_s": round(t_fim, 4) if np.isfinite(t_fim) else np.nan,
                "duracao_s": round(duracao, 4) if np.isfinite(duracao) else np.nan,
                "fs_mediana_hz": round(fs_est, 2) if np.isfinite(fs_est) else np.nan,
                "dt_mediana_ms": round(med_dt * 1000, 3) if np.isfinite(med_dt) else np.nan,
                "dt_std_ms": round(std_dt * 1000, 3) if np.isfinite(std_dt) else np.nan,
                "dt_min_ms": round(min_dt * 1000, 3) if np.isfinite(min_dt) else np.nan,
                "dt_max_ms": round(max_dt * 1000, 3) if np.isfinite(max_dt) else np.nan,
                "n_duplicatas_t": n_dup_t,
                "n_dt_negativo": n_neg_dt,
                "n_gaps_3x_mediana": n_gaps_3x,
                "n_gaps_gt_50ms": n_gaps_50ms,
                "n_nulos": n_nulls_total,
                "n_infinitos": n_inf_total,
                "n_colunas_constantes": n_const_cols,
                "norma_fisica_media": round(phys_mean, 4) if np.isfinite(phys_mean) else np.nan,
                "norma_fisica_std": round(phys_std, 4) if np.isfinite(phys_std) else np.nan,
                "norma_fisica_min": round(phys_min, 4) if np.isfinite(phys_min) else np.nan,
                "norma_fisica_max": round(phys_max, 4) if np.isfinite(phys_max) else np.nan,
            })

            sensores_lidos[sensor_name] = df_num.dropna(subset=["seconds_elapsed"]).sort_values("seconds_elapsed").drop_duplicates("seconds_elapsed")

        # Alinhamento temporal entre os sensores da gravação
        if all(s in sensores_lidos and len(sensores_lidos[s]) > 1 for s in ["Accelerometer", "Gravity", "Gyroscope"]):
            t_inis = {s: float(sensores_lidos[s]["seconds_elapsed"].min()) for s in sensores_lidos}
            t_fims = {s: float(sensores_lidos[s]["seconds_elapsed"].max()) for s in sensores_lidos}
            comum_ini = max(t_inis[s] for s in ["Accelerometer", "Gravity", "Gyroscope"])
            comum_fim = min(t_fims[s] for s in ["Accelerometer", "Gravity", "Gyroscope"])
            dur_comum = max(0.0, comum_fim - comum_ini)
            desalinhamento_ini = max(t_inis.values()) - min(t_inis.values())
            desalinhamento_fim = max(t_fims.values()) - min(t_fims.values())

            ev_dentro = False
            if ev is not None:
                ev_dentro = (ev[1] > comum_ini) and (ev[0] < comum_fim)
            n_excl_dentro = sum(1 for a, b in ex_list if (b > comum_ini and a < comum_fim))

            alinhamento_rows.append({
                "origem": origem,
                "session_id": sid,
                "comum_ini_s": round(comum_ini, 4),
                "comum_fim_s": round(comum_fim, 4),
                "duracao_comum_s": round(dur_comum, 4),
                "comeca_em_zero": comum_ini < 0.5,
                "desalinhamento_ini_s": round(desalinhamento_ini, 4),
                "desalinhamento_fim_s": round(desalinhamento_fim, 4),
                "menor_que_janela_2s": dur_comum < JANELA_S,
                "evento_dentro_gravacao": ev_dentro if ev is not None else np.nan,
                "n_exclusoes_dentro_gravacao": n_excl_dentro,
            })

            # Acumula amostras brutas (subamostrando Normal se gigantesco? Não, ~880k amostras cabe fácil em RAM)
            def split_and_store(sensor_df: pd.DataFrame, col_map: Dict[str, np.ndarray]):
                t_arr = sensor_df["seconds_elapsed"].to_numpy(float)
                if origem == "Normal":
                    for k, vals in col_map.items():
                        pools["Normal"][k].append(vals)
                else:
                    if ev is not None:
                        mask_ev = (t_arr >= ev[0]) & (t_arr <= ev[1])
                    else:
                        mask_ev = np.zeros(len(t_arr), dtype=bool)
                    for k, vals in col_map.items():
                        if mask_ev.any():
                            pools["Quedas_Evento"][k].append(vals[mask_ev])
                        if (~mask_ev).any():
                            pools["Quedas_PrePos"][k].append(vals[~mask_ev])

            acc_df = sensores_lidos["Accelerometer"]
            acc_xyz = acc_df[["x", "y", "z"]].to_numpy(float)
            split_and_store(acc_df, {
                "acc_x": acc_xyz[:, 0], "acc_y": acc_xyz[:, 1], "acc_z": acc_xyz[:, 2],
                "acc_mag": np.linalg.norm(acc_xyz, axis=1),
            })

            gyr_df = sensores_lidos["Gyroscope"]
            gyr_xyz = gyr_df[["x", "y", "z"]].to_numpy(float)
            split_and_store(gyr_df, {
                "gyr_x": gyr_xyz[:, 0], "gyr_y": gyr_xyz[:, 1], "gyr_z": gyr_xyz[:, 2],
                "gyr_mag": np.linalg.norm(gyr_xyz, axis=1),
            })

            gra_df = sensores_lidos["Gravity"]
            gra_xyz = gra_df[["x", "y", "z"]].to_numpy(float)
            split_and_store(gra_df, {
                "gra_x": gra_xyz[:, 0], "gra_y": gra_xyz[:, 1], "gra_z": gra_xyz[:, 2],
                "gra_mag": np.linalg.norm(gra_xyz, axis=1),
            })

            if "Orientation" in sensores_lidos:
                ori_df = sensores_lidos["Orientation"]
                omap = {}
                for c in ["roll", "pitch", "yaw"]:
                    if c in ori_df.columns:
                        omap[f"ori_{c}"] = ori_df[c].to_numpy(float)
                if all(c in ori_df.columns for c in ["qx", "qy", "qz", "qw"]):
                    omap["ori_qnorm"] = np.linalg.norm(ori_df[["qx", "qy", "qz", "qw"]].to_numpy(float), axis=1)
                if omap:
                    split_and_store(ori_df, omap)

            # Reamostragem rápida a 100 Hz para PSD
            if dur_comum >= 2.0:
                t_grid = np.arange(comum_ini, comum_fim, 1.0 / FS)
                acc_i = np.column_stack([
                    np.interp(t_grid, acc_df["seconds_elapsed"], acc_df[c].interpolate().bfill().ffill())
                    for c in ["x", "y", "z"]
                ])
                gyr_i = np.column_stack([
                    np.interp(t_grid, gyr_df["seconds_elapsed"], gyr_df[c].interpolate().bfill().ffill())
                    for c in ["x", "y", "z"]
                ])
                am = np.linalg.norm(acc_i, axis=1)
                gm = np.linalg.norm(gyr_i, axis=1)
                if origem == "Normal":
                    psd_pools["Normal"]["acc_mag"].append(am)
                    psd_pools["Normal"]["gyr_mag"].append(gm)
                elif ev is not None:
                    m_ev = (t_grid >= ev[0]) & (t_grid <= ev[1])
                    if m_ev.sum() >= 64:
                        psd_pools["Quedas_Evento"]["acc_mag"].append(am[m_ev])
                        psd_pools["Quedas_Evento"]["gyr_mag"].append(gm[m_ev])
                    if (~m_ev).sum() >= 64:
                        psd_pools["Quedas_PrePos"]["acc_mag"].append(am[~m_ev])
                        psd_pools["Quedas_PrePos"]["gyr_mag"].append(gm[~m_ev])

    qual_df = pd.DataFrame(qualidade_rows)
    alin_df = pd.DataFrame(alinhamento_rows)
    salvar_csv(qual_df, out_dir, "02a_qualidade_sensores_por_gravacao")
    salvar_csv(alin_df, out_dir, "02b_alinhamento_temporal_por_gravacao")

    # Resumo de schemas e tipos encontrados
    schema_report = {
        s: {
            "schemas_distintos": [list(t) for t in sorted(schema_tracker[s])],
            "dtypes_por_coluna": {col: sorted(list(dts)) for col, dts in dtype_tracker[s].items()},
        }
        for s in CORE_SENSORS
    }
    with open(out_dir / "tables" / "02c_schemas_e_tipos.json", "w", encoding="utf-8") as f:
        json.dump(schema_report, f, indent=2, ensure_ascii=False)

    # Concatenar pools de sinais brutos
    print("\n[3/6] Calculando estatísticas descritivas, ranges e dispersão dos sinais brutos...")
    concat_pools: Dict[str, Dict[str, np.ndarray]] = {}
    stats_rows = []
    for grp, dic in pools.items():
        concat_pools[grp] = {}
        for canal, lista in dic.items():
            arr = np.concatenate(lista) if lista else np.array([], dtype=float)
            concat_pools[grp][canal] = arr
            st = resumo_estatistico_serie(arr)
            stats_rows.append({"grupo": grp, "canal": canal, **st})

    # Também calcula para Quedas (unificado) e Geral
    for canal in canais_brutos_nomes:
        arr_q = np.concatenate([concat_pools["Quedas_PrePos"][canal], concat_pools["Quedas_Evento"][canal]])
        stats_rows.append({"grupo": "Quedas_Total", "canal": canal, **resumo_estatistico_serie(arr_q)})
        arr_all = np.concatenate([concat_pools["Normal"][canal], arr_q])
        stats_rows.append({"grupo": "Geral_Total", "canal": canal, **resumo_estatistico_serie(arr_all)})

    stats_df = pd.DataFrame(stats_rows)
    salvar_csv(stats_df, out_dir, "03_estatisticas_descritivas_sinais_brutos")

    # Gráficos de duração e distribuições dos sinais brutos
    _plotar_duracao_e_taxa(alin_df, qual_df, out_dir)
    _plotar_distribuicoes_brutas(concat_pools, out_dir)
    _plotar_psd(psd_pools, out_dir)

    return qual_df, alin_df, stats_df, concat_pools


def _plotar_duracao_e_taxa(alin_df: pd.DataFrame, qual_df: pd.DataFrame, out_dir: Path):
    if alin_df.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    sns.boxplot(data=alin_df, x="origem", y="duracao_comum_s", ax=axes[0])
    axes[0].set_yscale("log")
    axes[0].set_title("Duração das gravações (escala log, s)")
    axes[0].set_ylabel("Duração (s)")

    sns.histplot(data=alin_df, x="comum_ini_s", hue="origem", bins=35, ax=axes[1], stat="density", common_norm=False)
    axes[1].set_title("Timestamp inicial (seconds_elapsed)")
    axes[1].set_xlabel("Início da gravação (s)")

    q_valid = qual_df[qual_df["arquivo_existe"] == True]
    sns.boxplot(data=q_valid, x="sensor", y="fs_mediana_hz", hue="origem", ax=axes[2])
    axes[2].set_title("Frequência de amostragem efetiva (Hz)")
    axes[2].tick_params(axis="x", rotation=20)
    plt.tight_layout()
    salvar_fig(out_dir, "02_duracao_inicio_frequencia")


def _plotar_distribuicoes_brutas(concat_pools: Dict[str, Dict[str, np.ndarray]], out_dir: Path):
    rng = np.random.default_rng(42)
    canais_plot = ["acc_mag", "gyr_mag", "gra_x", "gra_y", "gra_z", "ori_roll", "ori_pitch", "gra_mag"]
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    axes = axes.ravel()
    cores = {"Normal": "#1f77b4", "Quedas_PrePos": "#ff7f0e", "Quedas_Evento": "#d62728"}

    for ax, canal in zip(axes, canais_plot):
        for grp in ["Normal", "Quedas_PrePos", "Quedas_Evento"]:
            arr = concat_pools[grp].get(canal, np.array([]))
            arr = arr[np.isfinite(arr)]
            if len(arr) == 0:
                continue
            if len(arr) > 40000:
                arr = rng.choice(arr, size=40000, replace=False)
            p01, p99 = np.percentile(arr, [0.5, 99.5])
            arr_clip = arr[(arr >= p01) & (arr <= p99)]
            ax.hist(arr_clip, bins=50, density=True, alpha=0.45, label=grp, color=cores[grp])
        ax.set_title(canal)
        ax.legend(fontsize=7)

    plt.suptitle("Distribuição dos Sinais Brutos (0.5% a 99.5%): Normal × Quedas Pré/Pós × Quedas Evento", y=1.01)
    plt.tight_layout()
    salvar_fig(out_dir, "03_distribuicoes_sinais_brutos")


def _plotar_psd(psd_pools: Dict[str, Dict[str, List[np.ndarray]]], out_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    cores = {"Normal": "#1f77b4", "Quedas_PrePos": "#ff7f0e", "Quedas_Evento": "#d62728"}
    for ax, canal, titulo in zip(axes, ["acc_mag", "gyr_mag"], ["PSD Acelerômetro (magnitude)", "PSD Giroscópio (magnitude)"]):
        for grp in ["Normal", "Quedas_PrePos", "Quedas_Evento"]:
            segs = psd_pools[grp][canal]
            if not segs:
                continue
            psds = []
            freqs_ref = None
            for seg in segs:
                nperseg = min(256, len(seg))
                if nperseg < 64:
                    continue
                f, pxx = signal.welch(seg - np.mean(seg), fs=FS, nperseg=nperseg)
                if freqs_ref is None:
                    freqs_ref = np.linspace(0, FS / 2, 129)
                psds.append(np.interp(freqs_ref, f, pxx))
            if psds:
                med_psd = np.median(psds, axis=0)
                ax.semilogy(freqs_ref, med_psd + 1e-12, label=f"{grp} (n={len(psds)})", color=cores[grp], lw=1.8)
        ax.axvline(5.0, color="gray", ls="--", lw=1, label="5 Hz (HP vibração)")
        ax.axvline(20.0, color="black", ls=":", lw=1, label="20 Hz (LP corte)")
        ax.set_title(titulo)
        ax.set_xlabel("Frequência (Hz)")
        ax.set_ylabel("PSD (mediana)")
        ax.legend(fontsize=8)
    plt.tight_layout()
    salvar_fig(out_dir, "06_espectro_psd_vibracao_vs_queda")


# ==============================================================================
# BLOCO 4: AUDITORIA DE VIÉS DE CONTEXTO (DOMAIN SHIFT)
# ==============================================================================
def auditar_vies_contexto(concat_pools: Dict[str, Dict[str, np.ndarray]], out_dir: Path) -> pd.DataFrame:
    print("\n[4/6] Quantificando viés de contexto (Normal vs Quedas Pré/Pós vs Quedas Evento)...")
    rng = np.random.default_rng(42)
    rows = []

    def sample(arr: np.ndarray, n: int = 30000) -> np.ndarray:
        arr = arr[np.isfinite(arr)]
        if len(arr) > n:
            return rng.choice(arr, size=n, replace=False)
        return arr

    for canal in concat_pools["Normal"].keys():
        a_norm = sample(concat_pools["Normal"][canal])
        a_pre = sample(concat_pools["Quedas_PrePos"][canal])
        a_ev = sample(concat_pools["Quedas_Evento"][canal])
        if len(a_norm) < 10 or len(a_pre) < 10 or len(a_ev) < 10:
            continue

        # 1) Viés de contexto puro: Normal (y=0) vs Quedas Pré/Pós (y=0)
        ks_ctx = stats.ks_2samp(a_norm, a_pre).statistic
        w_ctx = stats.wasserstein_distance(a_norm, a_pre)
        d_ctx = abs(cohens_d(a_norm, a_pre))

        # 2) Sinal real da queda: Quedas Pré/Pós (y=0) vs Quedas Evento (y=1)
        ks_sig = stats.ks_2samp(a_pre, a_ev).statistic
        w_sig = stats.wasserstein_distance(a_pre, a_ev)
        d_sig = abs(cohens_d(a_pre, a_ev))

        # 3) Separação aparente global: Normal (y=0) vs Quedas Evento (y=1)
        ks_tot = stats.ks_2samp(a_norm, a_ev).statistic
        d_tot = abs(cohens_d(a_norm, a_ev))

        rows.append({
            "canal": canal,
            "KS_contexto_Norm_vs_PrePos": round(float(ks_ctx), 4),
            "CohensD_contexto_Norm_vs_PrePos": round(float(d_ctx), 4),
            "Wasserstein_contexto": round(float(w_ctx), 4),
            "KS_sinal_PrePos_vs_Evento": round(float(ks_sig), 4),
            "CohensD_sinal_PrePos_vs_Evento": round(float(d_sig), 4),
            "Wasserstein_sinal": round(float(w_sig), 4),
            "KS_global_Norm_vs_Evento": round(float(ks_tot), 4),
            "CohensD_global_Norm_vs_Evento": round(float(d_tot), 4),
            "razao_vies_sobre_sinal_KS": round(float(ks_ctx / max(ks_sig, 1e-6)), 3),
        })

    ctx_df = pd.DataFrame(rows).sort_values("KS_contexto_Norm_vs_PrePos", ascending=False)
    salvar_csv(ctx_df, out_dir, "04_auditoria_vies_contexto")

    # Gráfico comparando KS de Contexto vs KS de Sinal Real
    if not ctx_df.empty:
        fig, ax = plt.subplots(figsize=(11, 6))
        plot_df = ctx_df.set_index("canal")[["KS_contexto_Norm_vs_PrePos", "KS_sinal_PrePos_vs_Evento"]]
        plot_df.plot(kind="barh", ax=ax, color=["#d62728", "#2ca02c"])
        ax.set_xlabel("Estatística KS (0 = idênticas, 1 = totalmente separadas)")
        ax.set_title("Viés de Contexto (Normal vs Pré/Pós) × Sinal Real da Queda (Pré/Pós vs Evento)")
        ax.legend(["Viés de Contexto (ambos y=0)", "Sinal Real da Queda (dentro de Quedas)"])
        plt.tight_layout()
        salvar_fig(out_dir, "04_vies_contexto_vs_sinal_real")

    return ctx_df


# ==============================================================================
# BLOCO 5: JANELAMENTO, COLINEARIDADE COM TARGET E REDUNDÂNCIA DE FEATURES
# ==============================================================================
def _inclinacao_pela_gravidade(gx, gy, gz):
    g = np.sqrt(gx**2 + gy**2 + gz**2)
    return np.arctan2(-gx, gz), np.arcsin(np.clip(-gy / np.maximum(g, 1e-8), -1, 1))


def _extrair_janelas_dataset(
    data_dir: Path,
    inv_df: pd.DataFrame,
    eventos: Dict[str, Tuple[float, float]],
    exclusoes: Dict[str, List[Tuple[float, float]]],
) -> Tuple[pd.DataFrame, List[str]]:
    sos = signal.butter(ORDEM_FILTRO, CORTE_HZ, btype="low", fs=FS, output="sos")
    partes = []
    tam, passo = int(JANELA_S * FS), int(PASSO_S * FS)

    for _, r in inv_df.iterrows():
        origem, sid, key = r["origem"], r["session_id"], r["chave_queda"]
        pasta = data_dir / origem / sid
        if not all((pasta / f"{s}.csv").exists() for s in ["Accelerometer", "Gravity", "Gyroscope"]):
            continue
        q = {}
        for s in ["Accelerometer", "Gravity", "Gyroscope"]:
            d = pd.read_csv(pasta / f"{s}.csv", usecols=lambda c: c in {"seconds_elapsed", "x", "y", "z"})
            d = d.apply(pd.to_numeric, errors="coerce").dropna(subset=["seconds_elapsed"])
            q[s] = d.sort_values("seconds_elapsed").drop_duplicates("seconds_elapsed")

        ini = max(float(d.seconds_elapsed.min()) for d in q.values())
        fim = min(float(d.seconds_elapsed.max()) for d in q.values())
        if fim - ini < JANELA_S:
            continue

        t = np.arange(ini, fim + 1e-9, 1.0 / FS)
        if len(t) < tam:
            continue

        def eixos(nome):
            d = q[nome]
            return np.column_stack([
                np.interp(t, d.seconds_elapsed, d[c].interpolate().bfill().ffill().to_numpy(float))
                for c in "xyz"
            ])

        acc, gyr, gra = eixos("Accelerometer"), eixos("Gyroscope"), eixos("Gravity")
        a = signal.sosfilt(sos, acc, axis=0)
        w = signal.sosfilt(sos, gyr, axis=0)
        jerk = np.linalg.norm(np.diff(a, axis=0, prepend=a[:1]) * FS, axis=1)
        u = gra / np.maximum(np.linalg.norm(gra, axis=1, keepdims=True), 1e-8)
        cosang = np.clip((u[LAG_GRA:] * u[:-LAG_GRA]).sum(1), -1, 1)
        gra_rate = np.concatenate([np.zeros(LAG_GRA), np.arccos(cosang) / (LAG_GRA / FS)])
        roll, pitch = _inclinacao_pela_gravidade(gra[:, 0], gra[:, 1], gra[:, 2])

        M = np.column_stack([
            a, np.linalg.norm(a, axis=1),
            w, np.linalg.norm(w, axis=1),
            gra, roll, pitch, jerk, gra_rate,
        ])
        W = np.swapaxes(sliding_window_view(M, tam, axis=0)[::passo], 1, 2)
        t0 = t[np.arange(len(W)) * passo]
        t1 = t0 + JANELA_S

        ev = eventos.get(key) if origem == "Quedas" else None
        ex_list = exclusoes.get(key, []) if origem == "Quedas" else []

        y = np.zeros(len(t0), int)
        amb = np.zeros(len(t0), bool)
        exc = np.zeros(len(t0), bool)
        if ev:
            e0, e1 = ev
            sobre = np.clip(np.minimum(t1, e1) - np.maximum(t0, e0), 0, None)
            lim = SOBREPOSICAO_MIN * min(JANELA_S, e1 - e0)
            pos = (sobre > 0) & (sobre >= lim)
            amb = (sobre > 0) & ~pos
            y[pos] = 1
        for x0, x1 in ex_list:
            exc |= (np.minimum(t1, x1) - np.maximum(t0, x0)) > 0

        out = {}
        for j, canal in enumerate(CANAIS):
            x = np.ascontiguousarray(W[:, :, j])
            sd = x.std(1, ddof=1)
            q75, q25 = np.percentile(x, [75, 25], axis=1)
            with np.errstate(all="ignore"):
                sk, ku = stats.skew(x, axis=1), stats.kurtosis(x, axis=1)
                rms = np.sqrt((x**2).mean(1))
                crest = np.abs(x).max(1) / np.maximum(rms, 1e-8)
            sk = np.where((sd < 1e-8) | ~np.isfinite(sk), 0.0, sk)
            ku = np.where((sd < 1e-8) | ~np.isfinite(ku), 0.0, ku)
            vals = {
                "mean": x.mean(1), "median": np.median(x, 1), "std": sd, "var": sd**2,
                "iqr": q75 - q25, "skew": sk, "kurt": ku, "max": x.max(1),
                "min": x.min(1), "range": np.ptp(x, axis=1), "rms": rms, "crest": crest,
            }
            for nome_stat, v in vals.items():
                out[f"{canal}__{nome_stat}"] = v

        idx_c = {c: i for i, c in enumerate(CANAIS)}
        for ca, cb in PARES_CORR:
            xa = W[:, :, idx_c[ca]] - W[:, :, idx_c[ca]].mean(1, keepdims=True)
            xb = W[:, :, idx_c[cb]] - W[:, :, idx_c[cb]].mean(1, keepdims=True)
            den = np.sqrt((xa * xa).sum(1) * (xb * xb).sum(1))
            with np.errstate(divide="ignore", invalid="ignore"):
                corr = (xa * xb).sum(1) / den
            out[f"corr__{ca}__{cb}"] = np.where(np.isfinite(corr), corr, 0.0)

        f = pd.DataFrame(out)
        f["session_id"] = sid
        f["origem"] = origem
        f["t0"] = t0
        f["t1"] = t1
        f["y"] = y
        f["ambigua"] = amb
        f["excluida"] = exc
        partes.append(f)

    data = pd.concat(partes, ignore_index=True)
    feats = [c for c in data.columns if "__" in c]
    data[feats] = data[feats].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return data, feats


def auditar_janelas_e_colinearidade(
    data_dir: Path,
    inv_df: pd.DataFrame,
    eventos: Dict[str, Tuple[float, float]],
    exclusoes: Dict[str, List[Tuple[float, float]]],
    out_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    print("\n[5/6] Auditando janelas, colinearidade com o target e redundância entre features...")
    data, feats = _extrair_janelas_dataset(data_dir, inv_df, eventos, exclusoes)

    # Balanço de classes e densidade de janelas por gravação
    balanco = pd.DataFrame([
        {"recorte": "Total bruto de janelas", "n": len(data)},
        {"recorte": "Excluídas (exclusoes.csv)", "n": int(data.excluida.sum())},
        {"recorte": "Ambíguas (sobreposição parcial)", "n": int((~data.excluida & data.ambigua).sum())},
        {"recorte": "Utilizáveis - Normal (y=0)", "n": int((~data.excluida & ~data.ambigua & (data.origem == "Normal")).sum())},
        {"recorte": "Utilizáveis - Quedas Pré/Pós (y=0)", "n": int((~data.excluida & ~data.ambigua & (data.origem == "Quedas") & (data.y == 0)).sum())},
        {"recorte": "Utilizáveis - Quedas Evento (y=1)", "n": int((~data.excluida & ~data.ambigua & (data.origem == "Quedas") & (data.y == 1)).sum())},
    ])
    salvar_csv(balanco, out_dir, "05a_balanco_janelas")

    base = data[(~data.excluida) & (~data.ambigua)].reset_index(drop=True)
    quedas_only = base[base.origem == "Quedas"].reset_index(drop=True)
    neg_only = base[base.y == 0].reset_index(drop=True)
    y_ctx = (neg_only.origem == "Quedas").astype(int).to_numpy()

    # Estatísticas descritivas das 191 features + colinearidade com o target
    feat_rows = []
    y_all = base["y"].to_numpy()
    y_q = quedas_only["y"].to_numpy()

    for c in feats:
        x_all = base[c].to_numpy(float)
        x_q = quedas_only[c].to_numpy(float)
        x_neg = neg_only[c].to_numpy(float)

        sd_all = float(np.std(x_all))
        two_all = len(np.unique(y_all)) == 2
        r_pearson = float(np.corrcoef(x_all, y_all)[0, 1]) if (sd_all > 1e-12 and two_all) else 0.0
        r_spearman = float(stats.spearmanr(x_all, y_all).statistic) if (sd_all > 1e-12 and two_all) else 0.0
        auc_global = float(roc_auc_score(y_all, x_all)) if (sd_all > 1e-12 and two_all) else 0.5
        auc_global = max(auc_global, 1.0 - auc_global)

        sd_q = float(np.std(x_q))
        two_q = len(np.unique(y_q)) == 2
        r_pearson_q = float(np.corrcoef(x_q, y_q)[0, 1]) if (sd_q > 1e-12 and two_q) else 0.0
        auc_quedas = float(roc_auc_score(y_q, x_q)) if (sd_q > 1e-12 and two_q) else 0.5
        auc_quedas = max(auc_quedas, 1.0 - auc_quedas)

        sd_neg = float(np.std(x_neg))
        two_ctx = len(np.unique(y_ctx)) == 2
        auc_contexto = float(roc_auc_score(y_ctx, x_neg)) if (sd_neg > 1e-12 and two_ctx) else 0.5
        auc_contexto = max(auc_contexto, 1.0 - auc_contexto)

        feat_rows.append({
            "feature": c,
            "min": float(np.min(x_all)),
            "p25": float(np.percentile(x_all, 25)),
            "median": float(np.median(x_all)),
            "p75": float(np.percentile(x_all, 75)),
            "max": float(np.max(x_all)),
            "mean": float(np.mean(x_all)),
            "std": sd_all,
            "abs_pearson_global": abs(r_pearson),
            "pearson_global": r_pearson,
            "abs_spearman_global": abs(r_spearman),
            "auc_univariada_global": auc_global,
            "abs_pearson_so_quedas": abs(r_pearson_q),
            "auc_univariada_so_quedas": auc_quedas,
            "auc_vies_contexto_negativos": auc_contexto,
        })

    target_df = pd.DataFrame(feat_rows).sort_values("abs_pearson_global", ascending=False)
    salvar_csv(target_df, out_dir, "05b_features_range_e_colinearidade_target")

    # Multicolinearidade entre features (pares com |r| >= 0.90)
    corr_mat = base[feats].corr(method="pearson").abs().fillna(0.0)
    pares_redundantes = []
    # Union-Find para montar clusters de redundância (|r| >= 0.95)
    parent = {f: f for f in feats}

    def find(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    def union(u, v):
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[rv] = ru

    n_f = len(feats)
    corr_vals = corr_mat.to_numpy()
    for i in range(n_f):
        for j in range(i + 1, n_f):
            r_ij = float(corr_vals[i, j])
            if r_ij >= 0.90:
                pares_redundantes.append({
                    "feature_1": feats[i],
                    "feature_2": feats[j],
                    "abs_pearson": round(r_ij, 4),
                    "redundancia_extrema_gt95": r_ij >= 0.95,
                })
            if r_ij >= 0.95:
                union(feats[i], feats[j])

    red_df = pd.DataFrame(pares_redundantes).sort_values("abs_pearson", ascending=False) if pares_redundantes else pd.DataFrame(
        columns=["feature_1", "feature_2", "abs_pearson", "redundancia_extrema_gt95"]
    )
    salvar_csv(red_df, out_dir, "05c_pares_features_redundantes_gt90")

    # Clusters de features com |r| >= 0.95
    grupos = defaultdict(list)
    for f in feats:
        grupos[find(f)].append(f)
    clusters = [
        {"cluster_id": idx + 1, "tamanho": len(membros), "features": " | ".join(sorted(membros))}
        for idx, membros in enumerate(sorted([g for g in grupos.values() if len(g) > 1], key=len, reverse=True))
    ]
    clusters_df = pd.DataFrame(clusters)
    salvar_csv(clusters_df, out_dir, "05d_clusters_redundancia_gt95")

    # Visualizações: Top 25 correlações com target + Heatmap de multicolinearidade
    top25 = target_df.head(25)
    fig, ax = plt.subplots(figsize=(11, 7.5))
    y_pos = np.arange(len(top25))
    ax.barh(y_pos - 0.18, top25["abs_pearson_global"], height=0.35, label="|Pearson| Global (Normal+Quedas)", color="#1f77b4")
    ax.barh(y_pos + 0.18, top25["abs_pearson_so_quedas"], height=0.35, label="|Pearson| Só dentro de Quedas", color="#ff7f0e")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top25["feature"], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("|Correlação de Pearson com y|")
    ax.set_title("Top 25 Features Mais Correlacionadas com o Target (Global × Dentro de Quedas)")
    ax.legend()
    plt.tight_layout()
    salvar_fig(out_dir, "05a_top25_colinearidade_target")

    top30_cols = target_df.head(30)["feature"].tolist()
    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(corr_mat.loc[top30_cols, top30_cols], cmap="rocket_r", vmin=0, vmax=1, ax=ax, square=True)
    ax.set_title("Matriz de Multicolinearidade (|Pearson|) — Top 30 Features")
    plt.tight_layout()
    salvar_fig(out_dir, "05b_heatmap_multicolinearidade_top30")

    return target_df, red_df, clusters_df


# ==============================================================================
# BLOCO 6: RELATÓRIO CONSOLIDADO EM MARKDOWN
# ==============================================================================
def gerar_relatorio_md(
    inv_df: pd.DataFrame,
    qual_df: pd.DataFrame,
    alin_df: pd.DataFrame,
    ctx_df: pd.DataFrame,
    target_df: Optional[pd.DataFrame],
    red_df: Optional[pd.DataFrame],
    clusters_df: Optional[pd.DataFrame],
    out_dir: Path,
):
    print("\n[6/6] Gerando relatório consolidado (relatorio_eda.md)...")
    linhas = ["# Relatório de Análise Exploratória e Qualidade de Dados — RotaSegura\n"]

    # 1. Massa de dados
    n_norm = int((inv_df.origem == "Normal").sum())
    n_qued = int((inv_df.origem == "Quedas").sum())
    dur_norm = float(alin_df.loc[alin_df.origem == "Normal", "duracao_comum_s"].sum() / 60.0) if not alin_df.empty else 0.0
    dur_qued = float(alin_df.loc[alin_df.origem == "Quedas", "duracao_comum_s"].sum() / 60.0) if not alin_df.empty else 0.0
    linhas.append("## 1. Massa de Dados e Estrutura")
    linhas.append(f"- **Normal**: {n_norm} gravações | duração total útil: **{dur_norm:.1f} min** "
                  f"(mediana: {alin_df.loc[alin_df.origem == 'Normal', 'duracao_comum_s'].median():.1f}s)")
    linhas.append(f"- **Quedas**: {n_qued} gravações | duração total útil: **{dur_qued:.1f} min** "
                  f"(mediana: {alin_df.loc[alin_df.origem == 'Quedas', 'duracao_comum_s'].median():.1f}s)")
    linhas.append(f"- Gravações < {JANELA_S}s (descartáveis no janelamento): **{int(alin_df.menor_que_janela_2s.sum())}**")
    linhas.append(f"- Gravações que NÃO começam perto de t=0s (recortes): "
                  f"Normal={int((~alin_df.loc[alin_df.origem=='Normal', 'comeca_em_zero']).sum())}, "
                  f"Quedas={int((~alin_df.loc[alin_df.origem=='Quedas', 'comeca_em_zero']).sum())}\n")

    # 2. Qualidade dos sensores
    qv = qual_df[qual_df["arquivo_existe"] == True]
    linhas.append("## 2. Alertas de Qualidade nos Sinais Brutos")
    linhas.append(f"- Arquivos ausentes entre os 4 sensores principais: **{int((qual_df.arquivo_existe == False).sum())}**")
    linhas.append(f"- Total de valores nulos: **{int(qv.n_nulos.sum())}** | Infinitos: **{int(qv.n_infinitos.sum())}**")
    linhas.append(f"- Timestamps duplicados: **{int(qv.n_duplicatas_t.sum())}** | Timestamps regressivos (dt<0): **{int(qv.n_dt_negativo.sum())}**")
    linhas.append(f"- Gaps temporais (>50ms): **{int(qv.n_gaps_gt_50ms.sum())}**")
    linhas.append(f"- Taxa de amostragem efetiva (mediana global): **{qv.fs_mediana_hz.median():.2f} Hz** "
                  f"(min={qv.fs_mediana_hz.min():.2f} Hz, max={qv.fs_mediana_hz.max():.2f} Hz)")
    gra_q = qv[qv.sensor == "Gravity"]
    if not gra_q.empty:
        linhas.append(f"- Norma física da Gravidade: média=**{gra_q.norma_fisica_media.mean():.3f} m/s²** "
                      f"(min={gra_q.norma_fisica_min.min():.3f}, max={gra_q.norma_fisica_max.max():.3f})\n")

    # 3. Viés de contexto
    if not ctx_df.empty:
        linhas.append("## 3. Top 5 Canais com Maior Viés de Contexto (Normal vs Quedas Pré/Pós, ambos y=0)")
        for _, r in ctx_df.head(5).iterrows():
            linhas.append(
                f"- `{r['canal']}`: KS(contexto)=**{r['KS_contexto_Norm_vs_PrePos']:.3f}** | "
                f"KS(sinal real)=**{r['KS_sinal_PrePos_vs_Evento']:.3f}** | "
                f"Razão viés/sinal={r['razao_vies_sobre_sinal_KS']:.2f}x"
            )
        linhas.append("")

    # 4. Colinearidade e redundância
    if target_df is not None and red_df is not None and clusters_df is not None:
        n_high_t = int((target_df.abs_pearson_global >= 0.70).sum())
        n_high_ctx = int((target_df.auc_vies_contexto_negativos >= 0.90).sum())
        n_pairs_90 = len(red_df)
        n_pairs_95 = int(red_df.redundancia_extrema_gt95.sum()) if len(red_df) else 0
        linhas.append("## 4. Colinearidade com Target e Redundância entre Features")
        linhas.append(f"- Features com |Pearson| >= 0.70 com o target (global): **{n_high_t}** de {len(target_df)}")
        linhas.append(f"- Features que sozinhas separam Normal vs Quedas Pré/Pós com AUC >= 0.90 (atalho de contexto): **{n_high_ctx}**")
        linhas.append(f"- Pares de features com multicolinearidade |r| >= 0.90: **{n_pairs_90}** (dos quais **{n_pairs_95}** com |r| >= 0.95)")
        linhas.append(f"- Clusters de features altamente redundantes (|r| >= 0.95): **{len(clusters_df)}**\n")

    linhas.append("## 5. Artefatos Gerados")
    linhas.append("- Tabelas detalhadas em `tables/`")
    linhas.append("- Gráficos em `figures/`")

    report_path = out_dir / "relatorio_eda.md"
    report_path.write_text("\n".join(linhas), encoding="utf-8")
    print(f"  Relatório salvo em: {report_path}")


# ==============================================================================
# MAIN
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="EDA completa e auditoria de qualidade — RotaSegura")
    parser.add_argument("--data-dir", type=str, default=None, help="Caminho para a pasta Dataset/Datasetog")
    parser.add_argument("--out-dir", type=str, default="eda_outputs", help="Pasta de saída dos relatórios e gráficos")
    parser.add_argument("--skip-window-eda", action="store_true", help="Pula a etapa de janelamento e colinearidade de features")
    args = parser.parse_args()

    t0 = time.time()
    data_dir = localizar_dataset(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Dataset localizado em: {data_dir.resolve()}")
    print(f"Saídas serão salvas em: {out_dir.resolve()}")

    inv_df, eventos, exclusoes, _ = auditar_inventario_e_anotacoes(data_dir, out_dir)
    qual_df, alin_df, _, concat_pools = auditar_sinais_brutos(data_dir, inv_df, eventos, exclusoes, out_dir)
    ctx_df = auditar_vies_contexto(concat_pools, out_dir)

    target_df = red_df = clusters_df = None
    if not args.skip_window_eda:
        target_df, red_df, clusters_df = auditar_janelas_e_colinearidade(data_dir, inv_df, eventos, exclusoes, out_dir)

    gerar_relatorio_md(inv_df, qual_df, alin_df, ctx_df, target_df, red_df, clusters_df, out_dir)
    print(f"\nEDA concluída com sucesso em {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
