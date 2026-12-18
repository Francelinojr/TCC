#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Estudos Complementares para o TCC — RotaSegura.

Executa os 6 estudos sobre o dataset real e salva tabelas, gráficos (300 DPI)
e relatório consolidado em `outputs/tcc_estudos/`:
  1. Estudo de ablação (Baseline vs Seleção+Sub5Hz vs +Augment vs Completo, em k=0 e k=2).
  2. Comparação de passo de janela (`passo_s=1.0s` vs `0.5s`) + 3. Debounce/Histerese.
  4. Holdout externo 80/20 estratificado por sessão + Teste Cross-Device (`motorola one` -> `23129RA5FL`).
  5. Benchmark de inferência embarcada (latência por estágio em ms, memória e tamanho em disco).
  6. Avaliação separada e sem vazamento de `Sinteticos/` (garantindo disjunção de sessões-mãe).
"""

from __future__ import annotations

import json
import logging
import re
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Dict, List, Set, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit

from rotasegura.augmentation import BancoVibracao
from rotasegura.config import CANAIS_INVARIANTES, PARES_CORR_INVARIANTES, Config
from rotasegura.data_loader import Gravacao, carregar_todas_gravacoes
from rotasegura.evaluation import (
    avaliar_predicoes,
    avaliar_predicoes_com_debounce,
    calcular_matriz_confusao,
)
from rotasegura.features import _calcular_estatisticas_janelas, montar_dataset
from rotasegura.modeling import (
    ModeloCalibrado,
    avaliar_robustez_vibracao,
    construir_modelos,
    treinar_modelo_com_calibracao,
    validar_configuracao,
)
from rotasegura.preprocessing import extrair_canais_bloco
from rotasegura.selection import AntiBiasDeduplicatingSelector
from run_experiment import _df_para_markdown

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("rotasegura.tcc_estudos")

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})
PALETA = ["#1f4e79", "#2e8b57", "#d95f02", "#7570b3", "#c0392b"]


# ==============================================================================
# ESTUDO 1: ABLAÇÃO (k=0 e k=2)
# ==============================================================================
def executar_estudo_ablacao(
    gravacoes: List[Gravacao],
    base_df: pd.DataFrame,
    all_cols: List[str],
    eventos: Dict[str, List[Tuple[float, float]]],
    cfg_base: Config,
) -> pd.DataFrame:
    logger.info("[1/6] Executando estudo de ablação (4 configurações × k=0 e k=2)...")
    cols_sem_sub5 = [c for c in all_cols if "_low__" not in c and not c.endswith("_low")]
    cfg_ab = Config(
        n_splits=5,
        n_splits_interno=3,
        sementes_cv=(0,),
        ks_teste_vibracao=(0.0, 2.0),
        random_state=cfg_base.random_state,
    )
    rf_fn = construir_modelos(cfg_ab)["RF_Rasa_Regularizada"]

    configs = [
        ("A) Baseline (sem Sub-5Hz, Sel., Aug., Calib.)", cols_sem_sub5, False, False, False, False),
        ("B) + Sub-5Hz + Seleção Anti-Viés", all_cols, True, True, False, False),
        ("C) + Augmentation de Vibração (treino)", all_cols, True, True, True, False),
        ("D) Pipeline Completo (+ Calibração & Limiar)", all_cols, True, True, True, True),
    ]

    linhas = []
    for nome, cols_cand, usar_sel, usar_pesos, usar_aug, usar_cal in configs:
        logger.info("  Ablação: %s", nome)
        df_rob = avaliar_robustez_vibracao(
            base_df=base_df,
            candidate_cols=cols_cand,
            gravacoes=gravacoes,
            eventos=eventos,
            cfg=cfg_ab,
            modelo_fn=rf_fn,
            nome_modelo=nome,
            usar_selecao_anti_vies=usar_sel,
            usar_pesos_contexto=usar_pesos,
            usar_augment=usar_aug,
            apenas_invariantes=True,
            calibrar_e_otimizar=usar_cal,
        )
        for _, r in df_rob.iterrows():
            linhas.append({
                "configuracao": nome,
                "k_vibracao": float(r["k"]),
                "AP": float(r["AP"]),
                "AP_so_quedas": float(r["AP_so_quedas"]),
                "f1": float(r["f1"]),
                "precisao": float(r["precisao"]),
                "recall_evento": float(r["recall_evento"]),
                "FA_por_hora": float(r["FA_por_hora"]),
                "brier": float(r["brier"]),
                "ece": float(r["ece"]),
            })
    return pd.DataFrame(linhas)


# ==============================================================================
# ESTUDOS 2 & 3: PASSO DE JANELA (1.0s vs 0.5s) + DEBOUNCE / HISTERESE
# ==============================================================================
def executar_estudo_passo_e_debounce(
    gravacoes: List[Gravacao],
    eventos: Dict[str, List[Tuple[float, float]]],
    cfg_base: Config,
) -> pd.DataFrame:
    logger.info("[2-3/6] Executando comparação de passo (1.0s vs 0.5s) e debounce/histerese...")
    linhas = []

    for passo_s in (1.0, 0.5):
        cfg_p = Config(
            passo_s=passo_s,
            n_splits=5,
            n_splits_interno=3,
            sementes_cv=(0,),
            random_state=cfg_base.random_state,
        )
        df_p, cols_p = montar_dataset(gravacoes, cfg_p, apenas_invariantes=True)
        pct_amb = 100.0 * float(df_p["ambigua"].mean())
        banco_p = BancoVibracao(gravacoes, cfg_p)
        rf_fn = construir_modelos(cfg_p)["RF_Rasa_Regularizada"]

        res = validar_configuracao(
            base_df=df_p,
            candidate_cols=cols_p,
            eventos=eventos,
            cfg=cfg_p,
            modelo_fn=rf_fn,
            usar_selecao_anti_vies=True,
            usar_pesos_contexto=True,
            banco_vib=banco_p,
            apenas_invariantes=True,
            calibrar_e_otimizar=True,
        )
        oof = res.oof_predicoes
        m_raw = avaliar_predicoes(oof, eventos, cfg_p, thr=None)
        linhas.append({
            "cenario": f"passo={passo_s:.1f}s | sem debounce",
            "passo_s": passo_s,
            "debounce_consec": 1,
            "histerese_baixo": None,
            "n_janelas": len(df_p),
            "pct_ambiguas": round(pct_amb, 2),
            "AP": m_raw["AP"],
            "f1": m_raw["f1"],
            "precisao": m_raw["precisao"],
            "recall_evento": m_raw["recall_evento"],
            "eventos_detectados": m_raw["eventos_detectados"],
            "latencia_mediana_s": m_raw["latencia_deteccao_mediana_s"],
            "FA_por_hora": m_raw["FA_por_hora"],
            "fp": m_raw["fp"],
            "fn": m_raw["fn"],
        })

        if passo_s == 0.5:
            for min_c, hist_b, rotulo in [
                (2, None, "passo=0.5s | debounce=2 janelas"),
                (2, 0.25, "passo=0.5s | debounce=2 + histerese(0.25)"),
                (3, None, "passo=0.5s | debounce=3 janelas"),
            ]:
                md = avaliar_predicoes_com_debounce(
                    oof, eventos, cfg_p, min_consecutivas=min_c, thr=None, thr_histerese_baixo=hist_b
                )
                linhas.append({
                    "cenario": rotulo,
                    "passo_s": passo_s,
                    "debounce_consec": min_c,
                    "histerese_baixo": hist_b,
                    "n_janelas": len(df_p),
                    "pct_ambiguas": round(pct_amb, 2),
                    "AP": m_raw["AP"],
                    "f1": md["f1"],
                    "precisao": md["precisao"],
                    "recall_evento": md["recall_evento"],
                    "eventos_detectados": md["eventos_detectados"],
                    "latencia_mediana_s": md["latencia_deteccao_mediana_s"],
                    "FA_por_hora": md["FA_por_hora"],
                    "fp": md["fp"],
                    "fn": md["fn"],
                })

    return pd.DataFrame(linhas)


# ==============================================================================
# ESTUDO 4: HOLDOUT EXTERNO 80/20 + CROSS-DEVICE (Metadata.csv)
# ==============================================================================
def executar_estudo_holdout_e_dispositivos(
    data_dir: Path,
    gravacoes: List[Gravacao],
    base_df: pd.DataFrame,
    all_cols: List[str],
    eventos: Dict[str, List[Tuple[float, float]]],
    cfg_base: Config,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    logger.info("[4/6] Executando Holdout Externo 80/20 e Validação Cross-Device...")
    rf_fn = construir_modelos(cfg_base)["RF_Rasa_Regularizada"]
    banco = BancoVibracao(gravacoes, cfg_base)

    # 4A. Holdout Externo 80/20 estratificado por sessão (Normal vs Quedas)
    sessoes = base_df.groupby("session_id", as_index=False)["origem"].first()
    y_sess = (sessoes["origem"] == "Quedas").astype(int).to_numpy()
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=cfg_base.random_state)
    tr_idx, te_idx = next(sss.split(sessoes, y_sess))
    dev_sids = set(sessoes.iloc[tr_idx]["session_id"])
    ext_sids = set(sessoes.iloc[te_idx]["session_id"])
    assert dev_sids.isdisjoint(ext_sids)

    dev_df = base_df[base_df["session_id"].isin(dev_sids)].reset_index(drop=True)
    ext_df = base_df[base_df["session_id"].isin(ext_sids)].reset_index(drop=True)

    extra_dev = banco.gerar_augment_treino(dev_sids, semente=cfg_base.random_state, sids_proibidos=ext_sids)
    dev_clean = dev_df[(~dev_df["excluida"]) & (~dev_df["ambigua"])]
    df_sel = pd.concat([dev_clean, extra_dev], ignore_index=True) if extra_dev is not None else dev_clean
    sel = AntiBiasDeduplicatingSelector(cfg_base.max_auc_contexto, cfg_base.corr_cluster_thr).fit(df_sel, all_cols)
    cols_dev = sel.selected_features_

    mc_holdout = treinar_modelo_com_calibracao(
        trd_real=dev_df,
        cols=cols_dev,
        eventos=eventos,
        cfg=cfg_base,
        modelo_fn=rf_fn,
        semente=cfg_base.random_state,
        usar_pesos_contexto=True,
        banco_vib=banco,
        apenas_invariantes=True,
        calibrar_e_otimizar=True,
        extra_fold_precalc=extra_dev,
        sids_proibidos=ext_sids,
    )
    ext_eval = ext_df[["session_id", "origem", "t0", "t1", "y", "ambigua", "excluida"]].copy()
    ext_eval["p"] = mc_holdout.predict_proba_positiva(ext_df[cols_dev].to_numpy(float))
    m_hold = avaliar_predicoes(ext_eval, eventos, cfg_base, thr=mc_holdout.threshold)
    cm_hold = calcular_matriz_confusao(ext_eval, thr=mc_holdout.threshold)

    linhas = [{
        "experimento": f"Holdout Externo 80/20 ({len(ext_sids)} sessões intocadas)",
        "n_sessoes_teste": len(ext_sids),
        "n_janelas_teste": m_hold["n_janelas_avaliadas"],
        "limiar": mc_holdout.threshold,
        "AP": m_hold["AP"],
        "f1": m_hold["f1"],
        "precisao": m_hold["precisao"],
        "recall_evento": m_hold["recall_evento"],
        "eventos_detectados": m_hold["eventos_detectados"],
        "n_eventos": m_hold["n_eventos"],
        "FA_por_hora": m_hold["FA_por_hora"],
        "fp": m_hold["fp"],
        "fn": m_hold["fn"],
        "brier": m_hold["brier"],
        "ece": m_hold["ece"],
    }]

    # 4B. Cross-Device: treina apenas com Normal de `motorola one` (+ Quedas) e testa FA/h em `23129RA5FL`
    dev_map: Dict[str, str] = {}
    for p in sorted((data_dir / "Normal").iterdir()):
        mf = p / "Metadata.csv"
        if mf.exists():
            dm = pd.read_csv(mf)
            if "device name" in dm.columns and len(dm):
                dev_map[p.name] = str(dm["device name"].iloc[0])

    sids_xiaomi = {sid for sid, dname in dev_map.items() if dname == "23129RA5FL"}
    if sids_xiaomi:
        tr_cd_df = base_df[~base_df["session_id"].isin(sids_xiaomi)].reset_index(drop=True)
        te_cd_df = base_df[base_df["session_id"].isin(sids_xiaomi)].reset_index(drop=True)
        tr_cd_sids = set(tr_cd_df["session_id"].unique())

        extra_cd = banco.gerar_augment_treino(tr_cd_sids, semente=cfg_base.random_state + 7, sids_proibidos=sids_xiaomi)
        tr_cd_clean = tr_cd_df[(~tr_cd_df["excluida"]) & (~tr_cd_df["ambigua"])]
        df_sel_cd = pd.concat([tr_cd_clean, extra_cd], ignore_index=True) if extra_cd is not None else tr_cd_clean
        sel_cd = AntiBiasDeduplicatingSelector(cfg_base.max_auc_contexto, cfg_base.corr_cluster_thr).fit(df_sel_cd, all_cols)
        cols_cd = sel_cd.selected_features_

        mc_cd = treinar_modelo_com_calibracao(
            trd_real=tr_cd_df,
            cols=cols_cd,
            eventos=eventos,
            cfg=cfg_base,
            modelo_fn=rf_fn,
            semente=cfg_base.random_state + 7,
            usar_pesos_contexto=True,
            banco_vib=banco,
            apenas_invariantes=True,
            calibrar_e_otimizar=True,
            extra_fold_precalc=extra_cd,
            sids_proibidos=sids_xiaomi,
        )
        te_cd_eval = te_cd_df[["session_id", "origem", "t0", "t1", "y", "ambigua", "excluida"]].copy()
        te_cd_eval["p"] = mc_cd.predict_proba_positiva(te_cd_df[cols_cd].to_numpy(float))
        m_cd = avaliar_predicoes(te_cd_eval, eventos, cfg_base, thr=mc_cd.threshold)
        linhas.append({
            "experimento": f"Cross-Device Normal (motorola one -> 23129RA5FL, {len(sids_xiaomi)} sessões)",
            "n_sessoes_teste": len(sids_xiaomi),
            "n_janelas_teste": m_cd["n_janelas_avaliadas"],
            "limiar": mc_cd.threshold,
            "AP": m_cd["AP"],
            "f1": m_cd["f1"],
            "precisao": m_cd["precisao"],
            "recall_evento": m_cd["recall_evento"],
            "eventos_detectados": m_cd["eventos_detectados"],
            "n_eventos": m_cd["n_eventos"],
            "FA_por_hora": m_cd["FA_por_hora"],
            "fp": m_cd["fp"],
            "fn": m_cd["fn"],
            "brier": m_cd["brier"],
            "ece": m_cd["ece"],
        })

    return pd.DataFrame(linhas), cm_hold


# ==============================================================================
# ESTUDO 5: BENCHMARK DE INFERÊNCIA EMBARCADA
# ==============================================================================
def executar_benchmark_embarcado(
    gravacoes: List[Gravacao],
    modelo_path: Path,
    cfg: Config,
    n_janelas_bench: int = 300,
) -> pd.DataFrame:
    logger.info("[5/6] Executando benchmark de inferência embarcada (%d janelas de 2s)...", n_janelas_bench)
    artefato = joblib.load(modelo_path)
    modelo = artefato["model"]
    # Força n_jobs=1 para simular inferência single-thread em dispositivo embarcado/mobile
    if hasattr(modelo, "n_jobs"):
        modelo.n_jobs = 1
    mc = ModeloCalibrado(
        base_model=modelo,
        calibrator=artefato["calibrator"],
        threshold=float(artefato["threshold"]),
        calibracao_metodo=artefato.get("calibracao_metodo", "platt"),
    )
    feats_sel = list(artefato["features"])
    tam = int(round(cfg.janela_s * cfg.fs))

    # Coleta janelas brutas reais de 200 amostras (2s @ 100 Hz)
    janelas_raw = []
    for g in gravacoes:
        for blk in g.blocos:
            for start in range(0, len(blk.t) - tam + 1, tam):
                janelas_raw.append((
                    blk.acc[start : start + tam],
                    blk.gyr[start : start + tam],
                    blk.gra[start : start + tam],
                ))
                if len(janelas_raw) >= n_janelas_bench:
                    break
            if len(janelas_raw) >= n_janelas_bench:
                break
        if len(janelas_raw) >= n_janelas_bench:
            break

    # Aquecimento
    for acc_w, gyr_w, gra_w in janelas_raw[:5]:
        M, u_gra = extrair_canais_bloco(acc_w, gyr_w, gra_w, cfg, apenas_invariantes=True)
        st = _calcular_estatisticas_janelas(M[None, :, :], u_gra[None, :, :], CANAIS_INVARIANTES, PARES_CORR_INVARIANTES, cfg)
        x_vec = np.array([[st[f][0] for f in feats_sel]], dtype=float)
        _ = mc.predict_proba_positiva(x_vec)

    t_filt, t_feat, t_inf, t_tot = [], [], [], []
    tracemalloc.start()
    for acc_w, gyr_w, gra_w in janelas_raw:
        t0 = time.perf_counter()
        M, u_gra = extrair_canais_bloco(acc_w, gyr_w, gra_w, cfg, apenas_invariantes=True)
        t1 = time.perf_counter()
        st = _calcular_estatisticas_janelas(M[None, :, :], u_gra[None, :, :], CANAIS_INVARIANTES, PARES_CORR_INVARIANTES, cfg)
        x_vec = np.array([[st[f][0] for f in feats_sel]], dtype=float)
        t2 = time.perf_counter()
        _ = mc.predict_proba_positiva(x_vec)
        t3 = time.perf_counter()

        t_filt.append((t1 - t0) * 1000.0)
        t_feat.append((t2 - t1) * 1000.0)
        t_inf.append((t3 - t2) * 1000.0)
        t_tot.append((t3 - t0) * 1000.0)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tamanho_kb = modelo_path.stat().st_size / 1024.0
    linhas = []
    for estagio, arr in [
        ("1. Filtragem causal + canais", np.array(t_filt)),
        ("2. Extração de features (29 sel.)", np.array(t_feat)),
        ("3. Inferência RF + Platt (1 thread)", np.array(t_inf)),
        ("TOTAL por janela de 2,0s", np.array(t_tot)),
    ]:
        linhas.append({
            "estagio": estagio,
            "media_ms": round(float(arr.mean()), 3),
            "p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "p99_ms": round(float(np.percentile(arr, 99)), 3),
            "pct_orcamento_500ms": round(100.0 * float(arr.mean()) / 500.0, 2),
            "tamanho_modelo_kb": round(tamanho_kb, 1),
            "pico_ram_inferencia_kb": round(peak_bytes / 1024.0, 1),
        })
    return pd.DataFrame(linhas)


# ==============================================================================
# ESTUDO 6: AVALIAÇÃO SEPARADA E SEM VAZAMENTO DE SINTETICOS/
# ==============================================================================
def _mapear_parentesco_sinteticos(data_dir: Path) -> Dict[str, Set[str]]:
    """
    Mapeia cada sessão em `Sinteticos/S(k)` às sessões-mãe em `Normal/` e `Quedas/`
    usando `meta.json` e o `session_id` timestamp presente em `anotacoes.csv`.
    """
    # Índice de timestamp -> sid real de Quedas
    ts_para_queda: Dict[str, str] = {}
    for p in sorted((data_dir / "Quedas").iterdir()):
        af = p / "anotacoes.csv"
        if af.exists():
            df = pd.read_csv(af)
            if "session_id" in df.columns and len(df):
                raw_sid = str(df["session_id"].iloc[0])
                m = re.search(r"(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})", raw_sid)
                if m:
                    ts_para_queda[m.group(1)] = p.name

    # Índice normalizado de Normal (ex: 'N(20)' -> 'N (20)')
    norm_lookup = {re.sub(r"\s+", "", p.name).lower(): p.name for p in (data_dir / "Normal").iterdir() if p.is_dir()}

    parentesco: Dict[str, Set[str]] = {}
    for p in sorted((data_dir / "Sinteticos").iterdir()):
        if not p.is_dir():
            continue
        pais: Set[str] = set()
        af = p / "anotacoes.csv"
        if af.exists():
            df = pd.read_csv(af)
            if "session_id" in df.columns and len(df):
                raw_sid = str(df["session_id"].iloc[0])
                m = re.search(r"(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})", raw_sid)
                if m and m.group(1) in ts_para_queda:
                    pais.add(ts_para_queda[m.group(1)])
        mf = p / "meta.json"
        if mf.exists():
            meta = json.loads(mf.read_text(encoding="utf-8"))
            if "normal" in meta:
                chave_n = re.sub(r"\s+", "", str(meta["normal"])).lower()
                if chave_n in norm_lookup:
                    pais.add(norm_lookup[chave_n])
            if "queda" in meta:
                m2 = re.search(r"(\d{4})_(\d{2})_(\d{2})_(\d{2})_(\d{2})_(\d{2})", str(meta["queda"]))
                if m2:
                    ts2 = f"{m2.group(1)}-{m2.group(2)}-{m2.group(3)}_{m2.group(4)}-{m2.group(5)}-{m2.group(6)}"
                    if ts2 in ts_para_queda:
                        pais.add(ts_para_queda[ts2])
        parentesco[p.name] = pais
    return parentesco


def executar_estudo_sinteticos_isolado(
    data_dir: Path,
    cfg_base: Config,
) -> pd.DataFrame:
    logger.info("[6/6] Executando avaliação separada e sem vazamento de Sinteticos/...")
    cfg_s = Config(
        incluir_sinteticos="incluir",
        n_splits=5,
        n_splits_interno=3,
        sementes_cv=(0,),
        random_state=cfg_base.random_state,
    )
    gravs_all = carregar_todas_gravacoes(data_dir, cfg_s)
    gravs_reais = [g for g in gravs_all if g.origem != "Sinteticos"]
    gravs_sint = [g for g in gravs_all if g.origem == "Sinteticos" and g.eventos]

    real_df, cols = montar_dataset(gravs_reais, cfg_s, apenas_invariantes=True)
    sint_df, _ = montar_dataset(gravs_sint, cfg_s, apenas_invariantes=True)
    eventos_reais = {g.sid: g.eventos for g in gravs_reais if g.origem == "Quedas" and g.eventos}
    eventos_sint = {g.sid: g.eventos for g in gravs_sint if g.eventos}

    parentesco = _mapear_parentesco_sinteticos(data_dir)
    n_com_pais = sum(1 for sid in eventos_sint if parentesco.get(sid))
    logger.info("  Sinteticos carregados com anotação: %d (dos quais %d têm sessão-mãe mapeada em Normal/Quedas)", len(eventos_sint), n_com_pais)

    # Em cada fold do CV real, avalia apenas os Sinteticos cujas sessões-mãe NÃO estão no treino daquele fold
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    banco = BancoVibracao(gravs_reais, cfg_s)
    rf_fn = construir_modelos(cfg_s)["RF_Rasa_Regularizada"]

    preds_sint_partes = []
    avaliados_sids: Set[str] = set()

    for fold_idx, (tr, te) in enumerate(cv.split(real_df, real_df["y"], real_df["session_id"])):
        trd = real_df.iloc[tr].copy()
        tr_sids = set(trd["session_id"].unique())
        te_sids = set(real_df.iloc[te]["session_id"].unique())

        # Quais Sinteticos são 100% disjuntos de tr_sids (nem Normal-mãe nem Queda-mãe no treino)
        elegiveis = [
            sid for sid in sorted(eventos_sint.keys())
            if sid not in avaliados_sids and parentesco.get(sid, set()).isdisjoint(tr_sids)
        ]
        if not elegiveis:
            continue

        extra_fold = banco.gerar_augment_treino(tr_sids, semente=fold_idx, sids_proibidos=te_sids)
        trd_clean = trd[(~trd["excluida"]) & (~trd["ambigua"])]
        df_sel = pd.concat([trd_clean, extra_fold], ignore_index=True) if extra_fold is not None else trd_clean
        sel = AntiBiasDeduplicatingSelector(cfg_s.max_auc_contexto, cfg_s.corr_cluster_thr).fit(df_sel, cols)
        cols_fold = sel.selected_features_

        mc = treinar_modelo_com_calibracao(
            trd_real=trd,
            cols=cols_fold,
            eventos=eventos_reais,
            cfg=cfg_s,
            modelo_fn=rf_fn,
            semente=fold_idx,
            usar_pesos_contexto=True,
            banco_vib=banco,
            apenas_invariantes=True,
            calibrar_e_otimizar=True,
            extra_fold_precalc=extra_fold,
            sids_proibidos=te_sids,
        )

        sub_s = sint_df[sint_df["session_id"].isin(elegiveis)].copy()
        sub_s["p"] = mc.predict_proba_positiva(sub_s[cols_fold].to_numpy(float))
        sub_s["thr"] = mc.threshold
        preds_sint_partes.append(sub_s[["session_id", "origem", "t0", "t1", "y", "ambigua", "excluida", "p", "thr"]])
        avaliados_sids.update(elegiveis)

    if not preds_sint_partes:
        return pd.DataFrame([{"n_sinteticos_avaliados": 0}])

    sint_eval = pd.concat(preds_sint_partes, ignore_index=True)
    # Normaliza origem para 'Quedas' apenas para reutilizar o avaliador de eventos
    sint_eval_ev = sint_eval.copy()
    sint_eval_ev["origem"] = "Quedas"
    m_s = avaliar_predicoes(sint_eval_ev, eventos_sint, cfg_s, thr=None)
    return pd.DataFrame([{
        "cenario": "Sinteticos/ isolados (0% sessões-mãe no treino)",
        "n_sinteticos_total_anotados": len(eventos_sint),
        "n_sinteticos_avaliados_sem_vazamento": len(avaliados_sids),
        "n_sinteticos_com_mae_mapeada": n_com_pais,
        "n_janelas_avaliadas": m_s["n_janelas_avaliadas"],
        "AP": m_s["AP"],
        "f1": m_s["f1"],
        "precisao": m_s["precisao"],
        "recall_janela": m_s["recall_janela"],
        "recall_evento": m_s["recall_evento"],
        "eventos_detectados": m_s["eventos_detectados"],
        "n_eventos": m_s["n_eventos"],
        "brier": m_s["brier"],
        "ece": m_s["ece"],
    }])


# ==============================================================================
# GRÁFICOS DOS ESTUDOS (300 DPI)
# ==============================================================================
def gerar_graficos_estudos(
    ab_df: pd.DataFrame,
    pd_df: pd.DataFrame,
    bench_df: pd.DataFrame,
    fig_dir: Path,
) -> List[Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    geradas = []

    # Fig 1: Ablação (k=0 vs k=2)
    cfgs = ab_df["configuracao"].unique().tolist()
    labels_curtos = ["A) Baseline", "B) +Sub-5Hz\n+Anti-Viés", "C) +Augment\nVibração", "D) Completo\n(+Calibração)"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    x = np.arange(len(cfgs))
    w = 0.35

    f1_k0 = [float(ab_df[(ab_df.configuracao == c) & (ab_df.k_vibracao == 0.0)]["f1"].iloc[0]) for c in cfgs]
    f1_k2 = [float(ab_df[(ab_df.configuracao == c) & (ab_df.k_vibracao == 2.0)]["f1"].iloc[0]) for c in cfgs]
    b1 = ax1.bar(x - w / 2, f1_k0, width=w, color=PALETA[0], label="Limpo (k=0)")
    b2 = ax1.bar(x + w / 2, f1_k2, width=w, color=PALETA[2], label="Com Vibração (k=2)")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_curtos, fontsize=9)
    ax1.set_ylim(max(0.0, min(f1_k0 + f1_k2) - 0.12), 1.05)
    ax1.set_ylabel("F1-Score (OOF)")
    ax1.set_title("Estudo de Ablação — F1 em Cenário Limpo vs. Vibração")
    ax1.legend(loc="lower right", frameon=True)

    fa_k0 = [float(ab_df[(ab_df.configuracao == c) & (ab_df.k_vibracao == 0.0)]["FA_por_hora"].iloc[0]) for c in cfgs]
    b3 = ax2.bar(x, fa_k0, width=0.5, color=PALETA[1], alpha=0.9)
    ax2.axhline(2.0, color="#c0392b", linestyle="--", lw=1.4, label="Teto alvo (2,0 FA/h)")
    for b, v in zip(b3, fa_k0):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels_curtos, fontsize=9)
    ax2.set_ylabel("Falsos Alarmes / hora (k=0)")
    ax2.set_title("Estudo de Ablação — Redução de Falsos Alarmes")
    ax2.set_ylim(0.0, max(2.4, max(fa_k0) * 1.25 + 0.2))
    ax2.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    p1 = fig_dir / "11_estudo_ablacao.png"
    fig.savefig(p1)
    plt.close(fig)
    geradas.append(p1)

    # Fig 2: Passo de janela & Debounce
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))
    y_pos = np.arange(len(pd_df))
    lbls = pd_df["cenario"].tolist()

    ax1.barh(y_pos - 0.18, pd_df["f1"], height=0.34, color=PALETA[0], label="F1-Score")
    ax1.barh(y_pos + 0.18, pd_df["recall_evento"], height=0.34, color=PALETA[2], label="Recall Evento")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(lbls, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlim(0.75, 1.02)
    ax1.set_xlabel("Pontuação")
    ax1.set_title("Passo de Janela & Pós-Processamento (Debounce)")
    ax1.legend(loc="lower left", frameon=True)

    ax2.barh(y_pos - 0.18, pd_df["FA_por_hora"], height=0.34, color="#c0392b", alpha=0.85, label="FA / hora")
    ax2.barh(y_pos + 0.18, pd_df["latencia_mediana_s"], height=0.34, color=PALETA[1], alpha=0.85, label="Latência mediana (s)")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(["" for _ in lbls])
    ax2.invert_yaxis()
    ax2.set_xlabel("FA/h e Latência (s)")
    ax2.set_title("Trade-off: Falsos Alarmes vs. Latência")
    ax2.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    p2 = fig_dir / "12_passo_e_debounce.png"
    fig.savefig(p2)
    plt.close(fig)
    geradas.append(p2)

    # Fig 3: Benchmark Embarcado
    b_sub = bench_df.iloc[:-1]
    fig, ax = plt.subplots(figsize=(8.8, 4.2))
    bars = ax.barh(b_sub["estagio"], b_sub["media_ms"], color=PALETA[: len(b_sub)], alpha=0.9)
    for b, m, p95 in zip(bars, b_sub["media_ms"], b_sub["p95_ms"]):
        ax.text(m + 0.08, b.get_y() + b.get_height() / 2, f"{m:.2f} ms (P95: {p95:.2f} ms)", va="center", fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Tempo por janela de 2,0 s (ms — single-thread)")
    tot_ms = float(bench_df.iloc[-1]["media_ms"])
    ax.set_title(f"Benchmark de Inferência Embarcada — Total: {tot_ms:.2f} ms ({tot_ms/5.0:.2f}% de 500 ms)")
    ax.set_xlim(0.0, float(b_sub["p95_ms"].max()) * 1.45 + 0.5)

    fig.tight_layout()
    p3 = fig_dir / "13_benchmark_embarcado.png"
    fig.savefig(p3)
    plt.close(fig)
    geradas.append(p3)

    return geradas


def main() -> None:
    t0 = time.time()
    data_dir = Path("Dataset")
    out_dir = Path("outputs") / "tcc_estudos"
    fig_dir = Path("outputs") / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    cfg = Config()
    gravacoes = carregar_todas_gravacoes(data_dir, cfg)
    base_df, all_cols = montar_dataset(gravacoes, cfg, apenas_invariantes=True)
    eventos = {g.sid: g.eventos for g in gravacoes if g.origem == "Quedas" and g.eventos}

    ab_df = executar_estudo_ablacao(gravacoes, base_df, all_cols, eventos, cfg)
    ab_df.to_csv(out_dir / "01_ablacao.csv", index=False, encoding="utf-8-sig")

    pd_df = executar_estudo_passo_e_debounce(gravacoes, eventos, cfg)
    pd_df.to_csv(out_dir / "02_passo_e_debounce.csv", index=False, encoding="utf-8-sig")

    hc_df, cm_hold = executar_estudo_holdout_e_dispositivos(data_dir, gravacoes, base_df, all_cols, eventos, cfg)
    hc_df.to_csv(out_dir / "03_holdout_e_dispositivos.csv", index=False, encoding="utf-8-sig")
    cm_hold.to_csv(out_dir / "03b_matriz_confusao_holdout.csv", encoding="utf-8-sig")

    bench_df = executar_benchmark_embarcado(gravacoes, Path("outputs/models/modelo_final.joblib"), cfg)
    bench_df.to_csv(out_dir / "04_benchmark_embarcado.csv", index=False, encoding="utf-8-sig")

    sint_df = executar_estudo_sinteticos_isolado(data_dir, cfg)
    sint_df.to_csv(out_dir / "05_avaliacao_sinteticos.csv", index=False, encoding="utf-8-sig")

    figs = gerar_graficos_estudos(ab_df, pd_df, bench_df, fig_dir)

    md = [
        "# Estudos Complementares para o TCC — RotaSegura\n",
        f"- **Tempo total dos 6 estudos**: `{time.time() - t0:.1f}s`\n",
        "## 1. Estudo de Ablação (k=0 limpo vs. k=2 vibração real)",
        _df_para_markdown(ab_df, floatfmt=".4f"),
        "",
        "## 2 & 3. Passo de Janela (`1.0s` vs `0.5s`) e Pós-Processamento Temporal (Debounce / Histerese)",
        _df_para_markdown(pd_df, floatfmt=".4f"),
        "",
        "## 4. Holdout Externo (80/20) e Generalização Cross-Device (`motorola one` -> `23129RA5FL`)",
        _df_para_markdown(hc_df, floatfmt=".4f"),
        "",
        "## 5. Benchmark de Inferência Embarcada (single-thread, janela de 2,0 s)",
        _df_para_markdown(bench_df, floatfmt=".3f"),
        "",
        "## 6. Avaliação Separada e Sem Vazamento de `Sinteticos/`",
        _df_para_markdown(sint_df, floatfmt=".4f"),
        "",
        "## Figuras Geradas (300 DPI)",
        *[f"- `{p}`" for p in figs],
    ]
    (out_dir / "relatorio_estudos_tcc.md").write_text("\n".join(md), encoding="utf-8")
    logger.info("Todos os 6 estudos concluídos em %.1fs! Relatório em %s", time.time() - t0, out_dir / "relatorio_estudos_tcc.md")


if __name__ == "__main__":
    main()
