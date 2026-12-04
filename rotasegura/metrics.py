from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from .config import Config

EventoSpec = Union[Tuple[float, float], Sequence[Tuple[float, float]]]


def _normalizar_lista_eventos(ev: Optional[EventoSpec]) -> List[Tuple[float, float]]:
    if ev is None:
        return []
    if (
        isinstance(ev, tuple)
        and len(ev) == 2
        and isinstance(ev[0], (int, float, np.floating))
        and isinstance(ev[1], (int, float, np.floating))
    ):
        return [(float(ev[0]), float(ev[1]))]
    saida: List[Tuple[float, float]] = []
    for item in ev:
        if len(item) == 2:
            saida.append((float(item[0]), float(item[1])))
    return saida


def _contar_alarmes(t0s: np.ndarray, passo_s: float) -> int:
    if len(t0s) == 0:
        return 0
    t0s = np.sort(t0s)
    return 1 + int((np.diff(t0s) > passo_s + 1e-6).sum())


def calcular_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) com bins uniformes em [0, 1]."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    if len(y_true) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            acc = float(y_true[mask].mean())
            conf = float(y_prob[mask].mean())
            ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def _resolver_limiares(df: pd.DataFrame, thr: Optional[float]) -> Tuple[np.ndarray, float]:
    """
    Resolve o limiar de decisão por janela:
      - Se `thr` for fornecido (escalar), aplica-o a todas as linhas.
      - Se `thr is None` e `df` tiver coluna `'thr'` (limiar específico de cada fold
        calculado estritamente no treino do fold), usa `df['thr']` evitando vazamento.
      - Caso contrário, usa 0.5.
    """
    if thr is not None:
        return np.full(len(df), float(thr), dtype=float), float(thr)
    if "thr" in df.columns and df["thr"].notna().all():
        arr = df["thr"].to_numpy(dtype=float)
        return arr, float(np.median(arr)) if len(arr) else 0.5
    return np.full(len(df), 0.5, dtype=float), 0.5


def avaliar_predicoes(
    df: pd.DataFrame,
    eventos: Dict[str, EventoSpec],
    cfg: Config,
    thr: Optional[float] = None,
) -> Dict[str, float]:
    """
    Avalia predições OOF ou de teste nos níveis de janela, calibração e evento.
    Nunca descarta erros do conjunto avaliado; apenas ignora janelas marcadas como
    `excluida` (anotadas em exclusoes.csv) e, nas métricas binárias por janela,
    janelas `ambigua` (sobreposição parcial abaixo do limiar).
    """
    d = df[~df["excluida"]].copy()
    thrs_d, thr_ref = _resolver_limiares(d, thr)
    d["_thr_usado"] = thrs_d

    w = d[~d["ambigua"]]
    y = w["y"].to_numpy(dtype=int)
    p = w["p"].to_numpy(dtype=float)
    pred = (p >= w["_thr_usado"].to_numpy(dtype=float)).astype(int)

    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())

    two_classes = len(np.unique(y)) == 2
    ap = float(average_precision_score(y, p)) if two_classes else np.nan
    auc = float(roc_auc_score(y, p)) if two_classes else np.nan
    brier = float(brier_score_loss(y, np.clip(p, 0.0, 1.0))) if len(y) > 0 else np.nan
    ece = calcular_ece(y, p, n_bins=cfg.ece_n_bins) if len(y) > 0 else np.nan

    wq = w[w["origem"] == "Quedas"]
    yq, pq = wq["y"].to_numpy(dtype=int), wq["p"].to_numpy(dtype=float)
    ap_quedas = float(average_precision_score(yq, pq)) if len(np.unique(yq)) == 2 else np.nan

    det = n_ev = fa_q = 0
    latencias: List[float] = []

    for sid, gdf in d.groupby("session_id"):
        if gdf["origem"].iloc[0] == "Normal":
            continue
        evs_sid = _normalizar_lista_eventos(eventos.get(str(sid).split("#")[0]))
        if not evs_sid:
            continue
        pos = gdf[gdf["p"] >= gdf["_thr_usado"]]

        perto_de_algum = np.zeros(len(pos), dtype=bool)
        for e0, e1 in evs_sid:
            n_ev += 1
            hit_mask = (pos["t1"] > e0 - cfg.tol_evento_s) & (pos["t0"] < e1 + cfg.tol_evento_s)
            if hit_mask.any():
                det += 1
                t_primeira_det = float(pos.loc[hit_mask, "t1"].min())
                latencias.append(max(0.0, t_primeira_det - e0))
            perto_de_algum |= (
                (pos["t1"] > e0 - cfg.margem_fa_s) & (pos["t0"] < e1 + cfg.margem_fa_s)
            ).to_numpy()

        longe = pos[~perto_de_algum]
        fa_q += _contar_alarmes(longe["t0"].to_numpy(), cfg.passo_s)

    d_ride = d[d["origem"] == "Normal"]
    fa_r = sum(
        _contar_alarmes(g[g["p"] >= g["_thr_usado"]]["t0"].to_numpy(), cfg.passo_s)
        for _, g in d_ride.groupby("session_id")
    )
    horas = len(d_ride) * cfg.passo_s / 3600.0
    fa_h = fa_r / horas if horas > 0 else np.nan

    recall_ev = det / n_ev if n_ev else np.nan
    f1 = (2 * tp) / (2 * tp + fp + fn) if tp else 0.0
    prec = tp / (tp + fp) if (tp + fp) else np.nan
    rec_jan = tp / (tp + fn) if (tp + fn) else np.nan

    return {
        "limiar": float(thr_ref),
        "n_janelas_avaliadas": int(len(w)),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precisao": float(prec) if np.isfinite(prec) else np.nan,
        "recall_janela": float(rec_jan) if np.isfinite(rec_jan) else np.nan,
        "f1": float(f1),
        "AP": ap,
        "AUC": auc,
        "AP_so_quedas": ap_quedas,
        "brier": brier,
        "ece": ece,
        "n_eventos": int(n_ev),
        "eventos_detectados": int(det),
        "recall_evento": float(recall_ev) if np.isfinite(recall_ev) else np.nan,
        "latencia_deteccao_mediana_s": float(np.median(latencias)) if latencias else np.nan,
        "FA_por_hora": float(fa_h) if np.isfinite(fa_h) else np.nan,
        "alarmes_falsos_corrida": float(fa_r),
        "alarmes_falsos_quedas": float(fa_q),
    }


def analisar_erros_oof(
    df: pd.DataFrame,
    eventos: Dict[str, EventoSpec],
    cfg: Config,
    thr: Optional[float] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Gera tabelas de análise de erros OOF (falsos positivos, falsos negativos e eventos
    perdidos) para diagnóstico científico, sem jamais remover essas amostras da avaliação.
    """
    d = df[(~df["excluida"]) & (~df["ambigua"])].copy()
    thrs_d, _ = _resolver_limiares(d, thr)
    d["thr_usado"] = thrs_d
    d["pred"] = (d["p"] >= d["thr_usado"]).astype(int)

    erros = d[d["pred"] != d["y"]].copy()
    erros["tipo_erro"] = np.where((erros["pred"] == 1) & (erros["y"] == 0), "FP", "FN")
    cols_keep = [c for c in ["session_id", "origem", "t0", "t1", "y", "pred", "p", "thr_usado", "tipo_erro"] if c in erros.columns]
    erros_janelas = erros[cols_keep].sort_values(["tipo_erro", "p"], ascending=[True, False]).reset_index(drop=True)

    # Eventos não detectados
    d_full = df[~df["excluida"]].copy()
    thrs_full, _ = _resolver_limiares(d_full, thr)
    d_full["thr_usado"] = thrs_full
    ev_rows = []
    for sid, gdf in d_full.groupby("session_id"):
        if gdf["origem"].iloc[0] == "Normal":
            continue
        evs_sid = _normalizar_lista_eventos(eventos.get(str(sid).split("#")[0]))
        pos = gdf[gdf["p"] >= gdf["thr_usado"]]
        for idx_ev, (e0, e1) in enumerate(evs_sid):
            hit = ((pos["t1"] > e0 - cfg.tol_evento_s) & (pos["t0"] < e1 + cfg.tol_evento_s)).any()
            sobre = gdf[(gdf["t1"] > e0 - cfg.tol_evento_s) & (gdf["t0"] < e1 + cfg.tol_evento_s)]
            p_max = float(sobre["p"].max()) if len(sobre) else np.nan
            thr_ev = float(sobre["thr_usado"].median()) if len(sobre) else np.nan
            ev_rows.append({
                "session_id": sid,
                "evento_idx": idx_ev,
                "start_time": e0,
                "end_time": e1,
                "detectado": bool(hit),
                "p_max_no_evento": p_max,
                "thr_usado": thr_ev,
            })
    erros_eventos = pd.DataFrame(ev_rows)
    return erros_janelas, erros_eventos


def score_composto(df_res: pd.DataFrame) -> float:
    """
    Critério multi-métrica para eleger o modelo vencedor.
    Combina AP_global (35%), AP_so_quedas (25%), F1 (20%) e recall_evento (20%),
    com penalidade direta para FA_por_hora excessivo.
    """
    ap_g = float(df_res["AP"].mean()) if df_res["AP"].notna().any() else 0.0
    ap_q = float(df_res["AP_so_quedas"].mean()) if df_res["AP_so_quedas"].notna().any() else 0.0
    f1 = float(df_res["f1"].mean())
    rec_ev = float(df_res["recall_evento"].mean()) if df_res["recall_evento"].notna().any() else 0.0
    fa_h = float(df_res["FA_por_hora"].mean()) if df_res["FA_por_hora"].notna().any() else 0.0
    penalidade_fa = 0.04 * min(fa_h, 15.0)
    return float(0.35 * ap_g + 0.25 * ap_q + 0.20 * f1 + 0.20 * rec_ev - penalidade_fa)
