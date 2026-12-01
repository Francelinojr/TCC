from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy import signal

from .config import Config


def _criar_filtro_lp(corte_hz: float, ordem: int, fs: float):
    return signal.butter(ordem, corte_hz, btype="low", fs=fs, output="sos")


def inclinacao_pela_gravidade(gx: np.ndarray, gy: np.ndarray, gz: np.ndarray):
    g = np.sqrt(gx**2 + gy**2 + gz**2)
    roll = np.arctan2(-gx, gz)
    pitch = np.arcsin(np.clip(-gy / np.maximum(g, 1e-8), -1.0, 1.0))
    return roll, pitch


def extrair_canais_bloco(
    acc: np.ndarray,
    gyr: np.ndarray,
    gra: np.ndarray,
    cfg: Config,
    apenas_invariantes: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Aplica filtros Butterworth causais:
      - LP 20 Hz -> canais padrão (acc_mag, gyr_mag, jerk_mag, gra_rate)
      - LP 5 Hz (Solução A) -> canais sub-5 Hz (acc_mag_low, gyr_mag_low, jerk_mag_low),
        que atenuam fisicamente a vibração de pilotagem (> 5 Hz) antes das features.
    Retorna (M, u_gra).
    """
    sos_20 = _criar_filtro_lp(cfg.corte_lp_hz, cfg.ordem_lp, cfg.fs)
    sos_5 = _criar_filtro_lp(cfg.corte_lp_sub5_hz, cfg.ordem_lp_sub5, cfg.fs)

    a = signal.sosfilt(sos_20, acc, axis=0)
    w = signal.sosfilt(sos_20, gyr, axis=0)

    a_low = signal.sosfilt(sos_5, acc, axis=0)
    w_low = signal.sosfilt(sos_5, gyr, axis=0)

    acc_mag = np.linalg.norm(a, axis=1)
    gyr_mag = np.linalg.norm(w, axis=1)
    jerk_mag = np.linalg.norm(np.diff(a, axis=0, prepend=a[:1]) * cfg.fs, axis=1)

    acc_mag_low = np.linalg.norm(a_low, axis=1)
    gyr_mag_low = np.linalg.norm(w_low, axis=1)
    jerk_mag_low = np.linalg.norm(np.diff(a_low, axis=0, prepend=a_low[:1]) * cfg.fs, axis=1)

    u_gra = gra / np.maximum(np.linalg.norm(gra, axis=1, keepdims=True), 1e-8)
    lag = cfg.lag_gra
    if len(u_gra) > lag:
        cosang = np.clip((u_gra[lag:] * u_gra[:-lag]).sum(axis=1), -1.0, 1.0)
        gra_rate = np.concatenate([np.zeros(lag), np.arccos(cosang) / (lag / cfg.fs)])
    else:
        gra_rate = np.zeros(len(u_gra))

    if apenas_invariantes:
        M = np.column_stack([
            acc_mag, gyr_mag, jerk_mag, gra_rate,
            acc_mag_low, gyr_mag_low, jerk_mag_low,
        ])
        return M, u_gra

    roll, pitch = inclinacao_pela_gravidade(gra[:, 0], gra[:, 1], gra[:, 2])
    M = np.column_stack([
        a, acc_mag,
        w, gyr_mag,
        gra, roll, pitch,
        jerk_mag, gra_rate,
        acc_mag_low, gyr_mag_low, jerk_mag_low,
    ])
    return M, u_gra
