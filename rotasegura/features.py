from __future__ import annotations

import logging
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
from .windowing import rotular_janelas_temporais

logger = logging.getLogger(__name__)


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
    evento: Optional[Tuple[float, float]] = None,
    exclusoes: Optional[List[Tuple[float, float]]] = None,
    eventos: Optional[List[Tuple[float, float]]] = None,
):
    return rotular_janelas_temporais(
        t0=t0,
        cfg=cfg,
        eventos=eventos or (),
        exclusoes=exclusoes or (),
        evento=evento,
    )


def extrair_features_gravacao(
    g: Gravacao,
    cfg: Config,
    apenas_invariantes: bool = True,
    blocos_override: Optional[List[BlocoContinuo]] = None,
) -> Optional[pd.DataFrame]:
    if cfg.exigir_anotacao_em_quedas and g.origem in {"Quedas", "Sinteticos"} and not g.eventos:
        logger.warning(
            "Ignorando gravação de %s '%s' no janelamento supervisionado por ausência de anotação temporal.",
            g.origem,
            g.sid,
        )
        return None

    canais = CANAIS_INVARIANTES if apenas_invariantes else CANAIS_COMPLETOS
    pares = PARES_CORR_INVARIANTES if apenas_invariantes else PARES_CORR_COMPLETOS
    tam, passo = int(round(cfg.janela_s * cfg.fs)), int(round(cfg.passo_s * cfg.fs))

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
        y, exc, amb = rotular_janelas_temporais(t0, cfg, eventos=g.eventos, exclusoes=g.exclusoes)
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
    validas = [p for p in partes if p is not None]
    if not validas:
        raise ValueError("Nenhuma janela válida pôde ser extraída das gravações fornecidas.")
    data = pd.concat(validas, ignore_index=True)
    feats = [c for c in data.columns if "__" in c]
    return data, feats


def _skew_numpy_1d(x: np.ndarray, mean: float, std_ddof0: float) -> float:
    if std_ddof0 < 1e-8:
        return 0.0
    z = (x - mean) / std_ddof0
    val = float(np.mean(z * z * z))
    return val if np.isfinite(val) else 0.0


def _kurt_numpy_1d(x: np.ndarray, mean: float, std_ddof0: float) -> float:
    if std_ddof0 < 1e-8:
        return 0.0
    z = (x - mean) / std_ddof0
    val = float(np.mean(z * z * z * z) - 3.0)
    return val if np.isfinite(val) else 0.0


def extrair_features_selecionadas_janela(
    M_win: np.ndarray,
    u_gra_win: np.ndarray,
    selected_features: List[str],
    cfg: Config,
    canais: Optional[List[str]] = None,
) -> np.ndarray:
    """
    Extrator otimizado para inferência em tempo real (1 janela de tamanho `tam`):
    calcula EXCLUSIVAMENTE as features presentes em `selected_features` usando
    operações puras em NumPy (sem overhead do scipy.stats).
    Retorna vetor 1D float64 na ordem exata de `selected_features`.
    """
    canais_use = CANAIS_INVARIANTES if canais is None else canais
    idx_c = {c: i for i, c in enumerate(canais_use)}
    tam = M_win.shape[0]

    # Agrupa o que realmente precisa ser calculado
    stats_por_canal: Dict[str, set] = {}
    spec_canais: set = set()
    pares_corr_req: List[Tuple[str, str]] = []
    precisa_dgra = False

    for f in selected_features:
        if f.startswith("delta_gra_angle__"):
            precisa_dgra = True
        elif f.startswith("corr__"):
            _, ca, cb = f.split("__")
            pares_corr_req.append((ca, cb))
        else:
            canal, stat = f.split("__", 1)
            if stat in {"band_low_ratio", "band_logratio", "spec_centroid", "spec_entropy"}:
                spec_canais.add(canal)
            else:
                stats_por_canal.setdefault(canal, set()).add(stat)

    valores: Dict[str, float] = {}

    # 1. Estatísticas temporais apenas dos canais/métricas necessários
    for canal, req in stats_por_canal.items():
        x = M_win[:, idx_c[canal]]
        need_mean = bool(req & {"mean", "skew", "kurt", "std", "var"})
        mean_v = float(x.mean()) if need_mean else 0.0
        sd1 = float(x.std(ddof=1)) if (req & {"std", "var", "skew", "kurt"}) else 0.0
        sd0 = float(x.std(ddof=0)) if (req & {"skew", "kurt"}) else 0.0

        if "mean" in req:
            valores[f"{canal}__mean"] = mean_v
        if "median" in req:
            valores[f"{canal}__median"] = float(np.median(x))
        if "std" in req:
            valores[f"{canal}__std"] = sd1
        if "var" in req:
            valores[f"{canal}__var"] = sd1 * sd1
        if "iqr" in req:
            q75, q25 = np.percentile(x, [75, 25])
            valores[f"{canal}__iqr"] = float(q75 - q25)
        if "skew" in req:
            valores[f"{canal}__skew"] = 0.0 if sd1 < 1e-8 else _skew_numpy_1d(x, mean_v, sd0)
        if "kurt" in req:
            valores[f"{canal}__kurt"] = 0.0 if sd1 < 1e-8 else _kurt_numpy_1d(x, mean_v, sd0)
        if "max" in req or "range" in req:
            x_max = float(x.max())
            if "max" in req:
                valores[f"{canal}__max"] = x_max
        if "min" in req or "range" in req:
            x_min = float(x.min())
            if "min" in req:
                valores[f"{canal}__min"] = x_min
        if "range" in req:
            valores[f"{canal}__range"] = x_max - x_min
        if "rms" in req or "crest" in req:
            rms_v = float(np.sqrt(np.mean(x * x)))
            if "rms" in req:
                valores[f"{canal}__rms"] = rms_v
            if "crest" in req:
                valores[f"{canal}__crest"] = float(np.abs(x).max() / max(rms_v, 1e-8))

    # 2. Correlações solicitadas
    for ca, cb in pares_corr_req:
        xa = M_win[:, idx_c[ca]]
        xb = M_win[:, idx_c[cb]]
        xa = xa - xa.mean()
        xb = xb - xb.mean()
        den = float(np.sqrt((xa * xa).sum() * (xb * xb).sum()))
        r = float((xa * xb).sum() / den) if den > 1e-12 else 0.0
        valores[f"corr__{ca}__{cb}"] = r if np.isfinite(r) else 0.0

    # 3. Delta gravidade com deadzone física
    if precisa_dgra:
        b = max(1, min(cfg.borda_gra_amostras, tam // 4))
        deadzone_rad = float(np.deg2rad(cfg.deadzone_gra_deg))
        u_ini = u_gra_win[:b].mean(axis=0)
        u_ini = u_ini / max(float(np.linalg.norm(u_ini)), 1e-8)
        u_fim = u_gra_win[-b:].mean(axis=0)
        u_fim = u_fim / max(float(np.linalg.norm(u_fim)), 1e-8)
        ang_net = max(0.0, float(np.arccos(np.clip(np.dot(u_ini, u_fim), -1.0, 1.0))) - deadzone_rad)
        cos_traj = np.clip(u_gra_win @ u_ini, -1.0, 1.0)
        ang_traj = np.maximum(0.0, np.arccos(cos_traj) - deadzone_rad)
        valores["delta_gra_angle__net"] = ang_net
        valores["delta_gra_angle__max"] = float(ang_traj.max())
        valores["delta_gra_angle__mean"] = float(ang_traj.mean())
        valores["delta_gra_angle__std"] = float(ang_traj.std(ddof=1))

    # 4. Espectrais (FFT) apenas dos canais solicitados
    if spec_canais:
        hann = np.hanning(tam)
        freqs = np.fft.rfftfreq(tam, d=1.0 / cfg.fs)
        mask_low = (freqs > 0.0) & (freqs < cfg.corte_hp_vib_hz)
        mask_high = (freqs >= cfg.corte_hp_vib_hz) & (freqs <= cfg.corte_lp_hz)
        mask_band = (freqs > 0.0) & (freqs <= cfg.corte_lp_hz)
        log_n_bins = float(np.log(max(int(mask_band.sum()), 2)))
        freqs_band = freqs[mask_band]

        for canal in spec_canais:
            x = M_win[:, idx_c[canal]]
            xc = x - x.mean()
            spec = np.abs(np.fft.rfft(xc * hann)) ** 2
            e_low = float(spec[mask_low].sum())
            e_high = float(spec[mask_high].sum())
            spec_b = spec[mask_band]
            e_band = float(spec_b.sum()) + 1e-12
            p_band = spec_b / e_band
            nz = p_band > 1e-12
            ent = float(-np.sum(p_band[nz] * np.log(p_band[nz])) / log_n_bins) if nz.any() else 0.0
            centroid = float(np.sum(spec_b * freqs_band) / e_band)
            logratio = float(np.log((e_low + 1e-8) / (e_high + 1e-8)))

            valores[f"{canal}__band_low_ratio"] = e_low / (e_low + e_high + 1e-12)
            valores[f"{canal}__band_logratio"] = logratio if np.isfinite(logratio) else 0.0
            valores[f"{canal}__spec_centroid"] = centroid if np.isfinite(centroid) else 0.0
            valores[f"{canal}__spec_entropy"] = ent if np.isfinite(ent) else 0.0

    out = np.array([valores[f] for f in selected_features], dtype=float)
    out[~np.isfinite(out)] = 0.0
    return out