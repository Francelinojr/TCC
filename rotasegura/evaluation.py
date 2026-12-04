from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from .config import Config
from .metrics import (
    EventoSpec,
    _resolver_limiares,
    analisar_erros_oof,
    avaliar_predicoes,
    calcular_ece,
    score_composto,
)

logger = logging.getLogger(__name__)


def calcular_matriz_confusao(df: pd.DataFrame, thr: Optional[float] = None) -> pd.DataFrame:
    """Retorna a matriz de confusão 2x2 (janelas não excluídas e não ambíguas)."""
    w = df[(~df["excluida"]) & (~df["ambigua"])].copy()
    thrs, _ = _resolver_limiares(w, thr)
    y = w["y"].to_numpy(dtype=int)
    pred = (w["p"].to_numpy(dtype=float) >= thrs).astype(int)

    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tp = int(((pred == 1) & (y == 1)).sum())

    return pd.DataFrame(
        [[tn, fp], [fn, tp]],
        index=["Real_NaoQueda (0)", "Real_Queda (1)"],
        columns=["Pred_NaoQueda (0)", "Pred_Queda (1)"],
    )


def aplicar_debounce_temporal(
    df: pd.DataFrame,
    passo_s: float,
    min_consecutivas: int = 2,
    thr: Optional[float] = None,
    thr_histerese_baixo: Optional[float] = None,
) -> pd.DataFrame:
    """
    Aplica pós-processamento temporal por sessão (confirmação por N janelas consecutivas
    e/ou histerese) para reduzir falsos alarmes em produção sem alterar `p`.

    Retorna cópia de `df` com coluna `pred_pos` (0/1).
    """
    out = df.copy()
    thrs, _ = _resolver_limiares(out, thr)
    out["_thr_deb"] = thrs
    pred_pos = np.zeros(len(out), dtype=int)

    for _, g in out.groupby("session_id", sort=False):
        ord_idx = g["t0"].argsort().to_numpy()
        idxs = g.index.to_numpy()[ord_idx]
        t0s = g["t0"].to_numpy(dtype=float)[ord_idx]
        ps = g["p"].to_numpy(dtype=float)[ord_idx]
        ts_lim = g["_thr_deb"].to_numpy(dtype=float)[ord_idx]

        # 1. Histerese opcional (liga em >= thr, mantém ligado enquanto >= thr_histerese_baixo)
        raw_flags = np.zeros(len(ps), dtype=bool)
        ativo = False
        for i in range(len(ps)):
            if i > 0 and (t0s[i] - t0s[i - 1]) > (passo_s + 1e-4):
                ativo = False
            lim_alto = ts_lim[i]
            lim_baixo = lim_alto if thr_histerese_baixo is None else min(lim_alto, float(thr_histerese_baixo))
            if not ativo:
                if ps[i] >= lim_alto:
                    ativo = True
            else:
                if ps[i] < lim_baixo:
                    ativo = False
            raw_flags[i] = ativo

        # 2. Confirmação por `min_consecutivas` janelas contíguas (dt <= passo_s)
        if min_consecutivas <= 1:
            conf = raw_flags
        else:
            conf = np.zeros(len(ps), dtype=bool)
            run = 0
            for i in range(len(ps)):
                if i > 0 and (t0s[i] - t0s[i - 1]) > (passo_s + 1e-4):
                    run = 0
                if raw_flags[i]:
                    run += 1
                    if run >= min_consecutivas:
                        conf[i] = True
                else:
                    run = 0

        pred_pos[idxs] = conf.astype(int)

    out["pred_pos"] = pred_pos
    out.drop(columns=["_thr_deb"], inplace=True)
    return out


def avaliar_predicoes_com_debounce(
    df: pd.DataFrame,
    eventos: dict,
    cfg: Config,
    min_consecutivas: int = 2,
    thr: Optional[float] = None,
    thr_histerese_baixo: Optional[float] = None,
) -> dict:
    """Avalia métricas por janela e por evento após pós-processamento temporal (debounce/histerese)."""
    from .metrics import _contar_alarmes, _normalizar_lista_eventos

    deb = aplicar_debounce_temporal(
        df,
        passo_s=cfg.passo_s,
        min_consecutivas=min_consecutivas,
        thr=thr,
        thr_histerese_baixo=thr_histerese_baixo,
    )
    d = deb[~deb["excluida"]]
    w = d[~d["ambigua"]]
    y = w["y"].to_numpy(dtype=int)
    pred = w["pred_pos"].to_numpy(dtype=int)

    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())

    det = n_ev = fa_q = 0
    latencias: List[float] = []
    for sid, gdf in d.groupby("session_id"):
        if gdf["origem"].iloc[0] == "Normal":
            continue
        evs_sid = _normalizar_lista_eventos(eventos.get(str(sid).split("#")[0]))
        if not evs_sid:
            continue
        pos = gdf[gdf["pred_pos"] == 1]
        perto = np.zeros(len(pos), dtype=bool)
        for e0, e1 in evs_sid:
            n_ev += 1
            hit = (pos["t1"] > e0 - cfg.tol_evento_s) & (pos["t0"] < e1 + cfg.tol_evento_s)
            if hit.any():
                det += 1
                latencias.append(max(0.0, float(pos.loc[hit, "t1"].min()) - e0))
            perto |= ((pos["t1"] > e0 - cfg.margem_fa_s) & (pos["t0"] < e1 + cfg.margem_fa_s)).to_numpy()
        longe = pos[~perto]
        fa_q += _contar_alarmes(longe["t0"].to_numpy(), cfg.passo_s)

    d_ride = d[d["origem"] == "Normal"]
    fa_r = sum(
        _contar_alarmes(g[g["pred_pos"] == 1]["t0"].to_numpy(), cfg.passo_s)
        for _, g in d_ride.groupby("session_id")
    )
    horas = len(d_ride) * cfg.passo_s / 3600.0
    fa_h = fa_r / horas if horas > 0 else float("nan")
    f1 = (2 * tp) / (2 * tp + fp + fn) if tp else 0.0
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    rec_jan = tp / (tp + fn) if (tp + fn) else float("nan")

    return {
        "min_consecutivas": int(min_consecutivas),
        "thr_histerese_baixo": thr_histerese_baixo,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precisao": float(prec),
        "recall_janela": float(rec_jan),
        "f1": float(f1),
        "recall_evento": float(det / n_ev) if n_ev else float("nan"),
        "eventos_detectados": int(det),
        "n_eventos": int(n_ev),
        "latencia_deteccao_mediana_s": float(np.median(latencias)) if latencias else float("nan"),
        "FA_por_hora": float(fa_h),
        "alarmes_falsos_corrida": float(fa_r),
        "alarmes_falsos_quedas": float(fa_q),
    }


def gerar_figuras_avaliacao(
    oof_df: pd.DataFrame,
    figures_dir: Path,
    nome_modelo: str,
    cfg: Config,
    thr: Optional[float] = None,
) -> List[Path]:
    """
    Gera gráficos de avaliação OOF em `figures_dir`:
      - matriz_confusao.png
      - curva_pr.png
      - curva_calibracao.png
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib não está instalado; pulando geração de figuras em %s.", figures_dir)
        return []

    figures_dir.mkdir(parents=True, exist_ok=True)
    geradas: List[Path] = []

    w = oof_df[(~oof_df["excluida"]) & (~oof_df["ambigua"])].copy()
    if w.empty:
        return geradas

    y = w["y"].to_numpy(dtype=int)
    p = np.clip(w["p"].to_numpy(dtype=float), 0.0, 1.0)
    cm_df = calcular_matriz_confusao(w, thr=thr)
    cm = cm_df.to_numpy()

    # 1. Matriz de confusão
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred: Não Queda", "Pred: Queda"])
    ax.set_yticklabels(["Real: Não Queda", "Real: Queda"])
    ax.set_title(f"Matriz de Confusão OOF — {nome_modelo}", pad=10)
    vmax = cm.max() if cm.size else 1
    for i in range(2):
        for j in range(2):
            cor = "white" if cm[i, j] > vmax * 0.5 else "black"
            ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center", color=cor, fontsize=12, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    p_cm = figures_dir / "matriz_confusao.png"
    fig.savefig(p_cm, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    geradas.append(p_cm)

    # 2. Curva Precision-Recall
    if len(np.unique(y)) == 2:
        prec, rec, _ = precision_recall_curve(y, p)
        ap = float(average_precision_score(y, p))
        fig, ax = plt.subplots(figsize=(6.0, 4.5))
        ax.plot(rec, prec, lw=2, label=f"{nome_modelo} (AP = {ap:.4f})")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precisão")
        ax.set_title("Curva Precision-Recall (OOF)")
        ax.set_xlim(0.0, 1.02)
        ax.set_ylim(0.0, 1.02)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower left")
        fig.tight_layout()
        p_pr = figures_dir / "curva_pr.png"
        fig.savefig(p_pr, dpi=150)
        plt.close(fig)
        geradas.append(p_pr)

    # 3. Diagrama de confiabilidade (Calibração)
    edges = np.linspace(0.0, 1.0, cfg.ece_n_bins + 1)
    xs, ys = [], []
    for i in range(cfg.ece_n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi) if i == cfg.ece_n_bins - 1 else (p >= lo) & (p < hi)
        if mask.any():
            xs.append(float(p[mask].mean()))
            ys.append(float(y[mask].mean()))
    ece = calcular_ece(y, p, n_bins=cfg.ece_n_bins)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Calibração ideal")
    if xs:
        ax.plot(xs, ys, "o-", lw=2, label=f"{nome_modelo} (ECE = {ece:.4f})")
    ax.set_xlabel("Probabilidade prevista média")
    ax.set_ylabel("Fração observada de quedas")
    ax.set_title("Curva de Calibração (OOF)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    p_cal = figures_dir / "curva_calibracao.png"
    fig.savefig(p_cal, dpi=150)
    plt.close(fig)
    geradas.append(p_cal)

    return geradas


__all__ = [
    "EventoSpec",
    "avaliar_predicoes",
    "avaliar_predicoes_com_debounce",
    "aplicar_debounce_temporal",
    "analisar_erros_oof",
    "calcular_ece",
    "calcular_matriz_confusao",
    "gerar_figuras_avaliacao",
    "score_composto",
]
