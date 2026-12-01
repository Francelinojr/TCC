from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy import stats

from .config import (
    CANAIS_COMPLETOS,
    CANAIS_ESPECTRAIS,
    CANAIS_INVARIANTES,
    PARES_CORR_COMPLETOS,
    PARES_CORR_INVARIANTES,
    Config,
)
from .io_data import BlocoContinuo, Gravacao
from .preprocessing import extrair_canais_bloco


def _calcular_features_delta_gravidade(
    W_ugra: np.ndarray,
    borda: int,
    deadzone_deg: float,
) -> Dict[str, np.ndarray]:
    """
    Solução B: variação angular do vetor gravidade dentro da janela de 2s com
    deadzone física (padrão 15°). Micro-movimentos na mão (< 15°) são zerados,
    eliminando o viés de contexto (suporte vs mão) enquanto tombamentos reais
    (> 45°) permanecem intactos e 100% imunes à vibração (> 5 Hz).
    """
    b = max(1, min(borda, W_ugra.shape[1] // 4))
    deadzone_rad = float(np.deg2rad(deadzone_deg))

    u_ini = W_ugra[:, :b, :].mean(axis=1)
    u_ini = u_ini / np.maximum(np.linalg.norm(u_ini, axis=1, keepdims=True), 1e-8)

    u_fim = W_ugra[:, -b:, :].mean(axis=1)
    u_fim = u_fim / np.maximum(np.linalg.norm(u_fim, axis=1, keepdims=True), 1e-8)

    cos_net = np.clip((u_ini * u_fim).sum(axis=1), -1.0, 1.0)
    ang_net = np.maximum(0.0, np.arccos(cos_net) - deadzone_rad)

    cos_traj = np.clip((W_ugra * u_ini[:, None, :]).sum(axis=2), -1.0, 1.0)
    ang_traj = np.maximum(0.0, np.arccos(cos_traj) - deadzone_rad)

    return {
        "delta_gra_angle__net": ang_net,
        "delta_gra_angle__max": ang_traj.max(axis=1),
        "delta_gra_angle__mean": ang_traj.mean(axis=1),
        "delta_gra_angle__std": ang_traj.std(axis=1, ddof=1),
    }


def _calcular_features_espectrais(
    W: np.ndarray,
    canais: List[str],
    cfg: Config,
) -> Dict[str, np.ndarray]:
    """
    Razão de energia entre baixa frequência (< 5 Hz, queda/giro) e alta
    frequência (5–20 Hz, vibração de pilotagem), centroide e entropia espectral.
    """
    out: Dict[str, np.ndarray] = {}
    tam = W.shape[1]
    hann = np.hanning(tam)[None, :]
    freqs = np.fft.rfftfreq(tam, d=1.0 / cfg.fs)

    mask_low = (freqs > 0.0) & (freqs < cfg.corte_hp_vib_hz)
    mask_high = (freqs >= cfg.corte_hp_vib_hz) & (freqs <= cfg.corte_lp_hz)
    mask_band = (freqs > 0.0) & (freqs <= cfg.corte_lp_hz)
    n_bins_band = int(mask_band.sum())
    log_n_bins = np.log(max(n_bins_band, 2))

    idx = {c: i for i, c in enumerate(canais)}
    for canal in CANAIS_ESPECTRAIS:
        if canal not in idx:
            continue
        x = np.ascontiguousarray(W[:, :, idx[canal]])
        xc = x - x.mean(axis=1, keepdims=True)
        spec = np.abs(np.fft.rfft(xc * hann, axis=1)) ** 2

        e_low = spec[:, mask_low].sum(axis=1)
        e_high = spec[:, mask_high].sum(axis=1)
        e_band = spec[:, mask_band].sum(axis=1) + 1e-12

        p_band = spec[:, mask_band] / e_band[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            ent = -np.where(p_band > 1e-12, p_band * np.log(p_band), 0.0).sum(axis=1) / log_n_bins
            centroid = (spec[:, mask_band] * freqs[mask_band][None, :]).sum(axis=1) / e_band
            logratio = np.log((e_low + 1e-8) / (e_high + 1e-8))

        out[f"{canal}__band_low_ratio"] = e_low / (e_low + e_high + 1e-12)
        out[f"{canal}__band_logratio"] = np.where(np.isfinite(logratio), logratio, 0.0)
        out[f"{canal}__spec_centroid"] = np.where(np.isfinite(centroid), centroid, 0.0)
        out[f"{canal}__spec_entropy"] = np.where(np.isfinite(ent), ent, 0.0)

    return out


def _calcular_estatisticas_janelas(
    W: np.ndarray,
    W_ugra: np.ndarray,
    canais: List[str],
    pares_corr: List[Tuple[str, str]],
    cfg: Config,
) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for j, canal in enumerate(canais):
        x = np.ascontiguousarray(W[:, :, j])
        sd = x.std(axis=1, ddof=1)
        q75, q25 = np.percentile(x, [75, 25], axis=1)
        with np.errstate(all="ignore"):
            sk = stats.skew(x, axis=1)
            ku = stats.kurtosis(x, axis=1)
            rms = np.sqrt((x**2).mean(axis=1))
            crest = np.abs(x).max(axis=1) / np.maximum(rms, 1e-8)
        sk = np.where((sd < 1e-8) | ~np.isfinite(sk), 0.0, sk)
        ku = np.where((sd < 1e-8) | ~np.isfinite(ku), 0.0, ku)
        vals = {
            "mean": x.mean(axis=1),
            "median": np.median(x, axis=1),
            "std": sd,
            "var": sd**2,
            "iqr": q75 - q25,
            "skew": sk,
            "kurt": ku,
            "max": x.max(axis=1),
            "min": x.min(axis=1),
            "range": np.ptp(x, axis=1),
            "rms": rms,
            "crest": crest,
        }
        for nome_stat, v in vals.items():
            out[f"{canal}__{nome_stat}"] = v

    idx = {c: i for i, c in enumerate(canais)}
    for ca, cb in pares_corr:
        xa = W[:, :, idx[ca]] - W[:, :, idx[ca]].mean(axis=1, keepdims=True)
        xb = W[:, :, idx[cb]] - W[:, :, idx[cb]].mean(axis=1, keepdims=True)
        den = np.sqrt((xa * xa).sum(axis=1) * (xb * xb).sum(axis=1))
        with np.errstate(divide="ignore", invalid="ignore"):
            r = (xa * xb).sum(axis=1) / den
        out[f"corr__{ca}__{cb}"] = np.where(np.isfinite(r), r, 0.0)

    out.update(_calcular_features_delta_gravidade(W_ugra, cfg.borda_gra_amostras, cfg.deadzone_gra_deg))
    out.update(_calcular_features_espectrais(W, canais, cfg))
    return out


def _rotular_janelas(
    t0: np.ndarray,
    cfg: Config,
    evento: Optional[Tuple[float, float]],
    exclusoes: List[Tuple[float, float]],
):
    t1 = t0 + cfg.janela_s
    y = np.zeros(len(t0), dtype=int)
    amb = np.zeros(len(t0), dtype=bool)
    exc = np.zeros(len(t0), dtype=bool)
    if evento is not None:
        e0, e1 = evento
        sobre = np.clip(np.minimum(t1, e1) - np.maximum(t0, e0), 0.0, None)
        lim = cfg.sobreposicao_min * min(cfg.janela_s, e1 - e0)
        pos = (sobre > 0) & (sobre >= lim)
        amb = (sobre > 0) & ~pos
        y[pos] = 1
    for x0, x1 in exclusoes:
        exc |= (np.minimum(t1, x1) - np.maximum(t0, x0)) > 0
    return y, exc, amb


def extrair_features_gravacao(
    g: Gravacao,
    cfg: Config,
    apenas_invariantes: bool = True,
    blocos_override: Optional[List[BlocoContinuo]] = None,
) -> Optional[pd.DataFrame]:
    canais = CANAIS_INVARIANTES if apenas_invariantes else CANAIS_COMPLETOS
    pares = PARES_CORR_INVARIANTES if apenas_invariantes else PARES_CORR_COMPLETOS
    tam, passo = int(cfg.janela_s * cfg.fs), int(cfg.passo_s * cfg.fs)

    blocos = g.blocos if blocos_override is None else blocos_override
    partes = []
    for blk in blocos:
        if len(blk.t) < tam:
            continue
        M, u_gra = extrair_canais_bloco(blk.acc, blk.gyr, blk.gra, cfg, apenas_invariantes=apenas_invariantes)
        W = np.swapaxes(sliding_window_view(M, tam, axis=0)[::passo], 1, 2)
        W_ugra = np.swapaxes(sliding_window_view(u_gra, tam, axis=0)[::passo], 1, 2)
        if len(W) == 0:
            continue
        t0 = blk.t[np.arange(len(W)) * passo]
        y, exc, amb = _rotular_janelas(t0, cfg, g.evento, g.exclusoes)
        df = pd.DataFrame(_calcular_estatisticas_janelas(W, W_ugra, canais, pares, cfg))
        df["session_id"] = g.sid
        df["origem"] = g.origem
        df["t0"] = t0
        df["t1"] = t0 + cfg.janela_s
        df["y"] = y
        df["ambigua"] = amb
        df["excluida"] = exc
        partes.append(df)

    if not partes:
        return None
    out = pd.concat(partes, ignore_index=True)
    feats = [c for c in out.columns if "__" in c]
    out[feats] = out[feats].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return out


def montar_dataset(
    gravacoes: List[Gravacao],
    cfg: Config,
    apenas_invariantes: bool = True,
) -> Tuple[pd.DataFrame, List[str]]:
    partes = [extrair_features_gravacao(g, cfg, apenas_invariantes=apenas_invariantes) for g in gravacoes]
    data = pd.concat([p for p in partes if p is not None], ignore_index=True)
    feats = [c for c in data.columns if "__" in c]
    return data, feats
