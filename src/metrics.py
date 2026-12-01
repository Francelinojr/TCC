from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import Config


def _contar_alarmes(t0s: np.ndarray, passo_s: float) -> int:
    if len(t0s) == 0:
        return 0
    t0s = np.sort(t0s)
    return 1 + int((np.diff(t0s) > passo_s + 1e-6).sum())


def avaliar_predicoes(
    df: pd.DataFrame,
    eventos: Dict[str, Tuple[float, float]],
    cfg: Config,
    thr: float = 0.5,
) -> Dict[str, float]:
    d = df[~df["excluida"]]
    w = d[~d["ambigua"]]
    y = w["y"].to_numpy()
    p = w["p"].to_numpy()
    pred = (p >= thr).astype(int)

    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())

    two_classes = len(np.unique(y)) == 2
    ap = float(average_precision_score(y, p)) if two_classes else np.nan
    auc = float(roc_auc_score(y, p)) if two_classes else np.nan

    wq = w[w["origem"] == "Quedas"]
    yq, pq = wq["y"].to_numpy(), wq["p"].to_numpy()
    ap_quedas = float(average_precision_score(yq, pq)) if len(np.unique(yq)) == 2 else np.nan

    det = n_ev = fa_q = 0
    for sid, gdf in d.groupby("session_id"):
        ev = None if gdf["origem"].iloc[0] == "Normal" else eventos.get(str(sid).split("#")[0])
        pos = gdf[gdf["p"] >= thr]
        if ev is not None:
            n_ev += 1
            ok = ((pos["t1"] > ev[0] - cfg.tol_evento_s) & (pos["t0"] < ev[1] + cfg.tol_evento_s)).any()
            det += int(ok)
            longe = pos[~((pos["t1"] > ev[0] - cfg.margem_fa_s) & (pos["t0"] < ev[1] + cfg.margem_fa_s))]
            fa_q += _contar_alarmes(longe["t0"].to_numpy(), cfg.passo_s)

    d_ride = d[d["origem"] == "Normal"]
    fa_r = sum(_contar_alarmes(g[g["p"] >= thr]["t0"].to_numpy(), cfg.passo_s) for _, g in d_ride.groupby("session_id"))
    horas = len(d_ride) * cfg.passo_s / 3600.0
    fa_h = fa_r / horas if horas > 0 else np.nan

    recall_ev = det / n_ev if n_ev else np.nan
    f1 = (2 * tp) / (2 * tp + fp + fn) if tp else 0.0

    return {
        "limiar": float(thr),
        "precisao": tp / (tp + fp) if (tp + fp) else np.nan,
        "recall_janela": tp / (tp + fn) if (tp + fn) else np.nan,
        "f1": f1,
        "AP": ap,
        "AUC": auc,
        "AP_so_quedas": ap_quedas,
        "recall_evento": recall_ev,
        "FA_por_hora": fa_h,
        "alarmes_falsos_corrida": float(fa_r),
        "alarmes_falsos_quedas": float(fa_q),
    }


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
