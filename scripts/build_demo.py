#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gera o protótipo interativo autocontido `prototipo_rotasegura.html` usando
os sinais reais do dataset (`Q(1)` e `N (1)`), um cenário adversarial controlado
(`Hard Negative: Retirada do Suporte`) e a lógica real exportada do modelo
(`outputs/models/rotasegura_model_portable.json`).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np

from rotasegura.config import CANAIS_INVARIANTES, Config
from rotasegura.data_loader import carregar_gravacao
from rotasegura.export_embedded import predict_proba_portatil
from rotasegura.features import extrair_features_selecionadas_janela
from rotasegura.preprocessing import extrair_canais_bloco


def extrair_replay_real(
    pasta_sessao: Path,
    origem: str,
    modelo_json: Dict[str, Any],
    cfg: Config,
    t_inicio_corte: float = 0.0,
    duracao_max_s: float = 18.0,
    evento_anotado: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    """Carrega sessão real, executa o modelo portátil JSON janela a janela e exporta série a 20 Hz + Top 3 features."""
    grav = carregar_gravacao(pasta_sessao, origem, cfg)
    if not grav.blocos:
        raise RuntimeError(f"Sem blocos contínuos em {pasta_sessao}")

    bloco = max(grav.blocos, key=lambda b: len(b.t))
    M, u_gra = extrair_canais_bloco(bloco.acc, bloco.gyr, bloco.gra, cfg, apenas_invariantes=True)
    idx_acc = CANAIS_INVARIANTES.index("acc_mag")
    idx_gyr = CANAIS_INVARIANTES.index("gyr_mag")

    t_abs = bloco.t - bloco.t[0]
    fs = int(round(cfg.fs))
    tam = int(round(cfg.janela_s * fs))  # 200 amostras (2,0 s)
    passo = int(round(0.25 * fs))        # passo 0,25 s para animação fluida no replay

    i0 = int(max(0, round(t_inicio_corte * fs)))
    i1 = int(min(len(t_abs), round((t_inicio_corte + duracao_max_s) * fs)))
    if i1 - i0 < tam:
        i0 = 0
        i1 = len(t_abs)

    feats_sel = list(modelo_json["features"])
    idx_f_dgra = feats_sel.index("delta_gra_angle__mean")
    idx_f_jerk = feats_sel.index("jerk_mag_low__std")
    idx_f_rng = feats_sel.index("acc_mag__range")

    p_times: List[float] = []
    p_vals: List[float] = []
    f_dgra_vals: List[float] = []
    f_jerk_vals: List[float] = []
    f_rng_vals: List[float] = []

    for start in range(i0, i1 - tam + 1, passo):
        end = start + tam
        x = extrair_features_selecionadas_janela(M[start:end], u_gra[start:end], feats_sel, cfg, CANAIS_INVARIANTES)
        prob = predict_proba_portatil(modelo_json, x)
        p_times.append(float(t_abs[end - 1] - t_abs[i0]))
        p_vals.append(float(prob))
        f_dgra_vals.append(float(np.rad2deg(x[idx_f_dgra])))
        f_jerk_vals.append(float(x[idx_f_jerk]))
        f_rng_vals.append(float(x[idx_f_rng]))

    step_ds = 5
    ts_out: List[float] = []
    acc_out: List[float] = []
    gyr_out: List[float] = []
    prob_out: List[float] = []
    dgra_out: List[float] = []
    jerk_out: List[float] = []
    rng_out: List[float] = []

    p_times_arr = np.array(p_times, dtype=float)

    for k in range(i0, i1, step_ds):
        k_end = min(i1, k + step_ds)
        tk = float(t_abs[k] - t_abs[i0])
        acc_v = float(np.max(M[k:k_end, idx_acc]))
        gyr_v = float(np.max(M[k:k_end, idx_gyr]))
        if len(p_times_arr):
            j = int(np.searchsorted(p_times_arr, tk, side="right")) - 1
            if j >= 0:
                pv, dv, jv, rv = p_vals[j], f_dgra_vals[j], f_jerk_vals[j], f_rng_vals[j]
            else:
                pv = dv = jv = rv = 0.0
        else:
            pv = dv = jv = rv = 0.0
        ts_out.append(round(tk, 3))
        acc_out.append(round(acc_v, 3))
        gyr_out.append(round(gyr_v, 3))
        prob_out.append(round(pv, 4))
        dgra_out.append(round(dv, 2))
        jerk_out.append(round(jv, 2))
        rng_out.append(round(rv, 2))

    ev_rel = None
    if evento_anotado is not None:
        ev_rel = [round(evento_anotado[0] - float(bloco.t[i0]), 3), round(evento_anotado[1] - float(bloco.t[i0]), 3)]

    return {
        "session_id": pasta_sessao.name,
        "origem": origem,
        "event_label": "WINDOW // Q(1) FALL" if ev_rel else None,
        "duration_s": round(ts_out[-1], 2) if ts_out else 0.0,
        "event_window": ev_rel,
        "t": ts_out,
        "acc": acc_out,
        "gyr": gyr_out,
        "prob": prob_out,
        "f_dgra": dgra_out,
        "f_jerk": jerk_out,
        "f_rng": rng_out,
    }


def gerar_replay_hard_negative() -> Dict[str, Any]:
    """
    Cenário controlado alinhado à Tabela 4 / Seção 4.7 do TCC:
    Retirada lenta do smartphone do suporte (rotação ~40° sem impacto brusco).
    Gera um único pré-alerta isolado (p = 0,4939) com debounce=1, sendo 100% bloqueado com debounce=2.
    """
    rng = np.random.default_rng(42)
    n = 200  # 10,0 s a 20 Hz
    ts = [round(i * 0.05, 3) for i in range(n)]
    acc, gyr, prob, dgra, jerk, arng = [], [], [], [], [], []
    for t in ts:
        # Pilotagem leve / moto parando + retirada lenta entre 4,2s e 5,6s
        bump = math.exp(-((t - 4.85) ** 2) / (2 * 0.35 ** 2))
        a_v = 9.8 + 0.55 * math.sin(t * 7.0) + 3.8 * bump + float(rng.normal(0, 0.22))
        g_v = 0.25 + 3.4 * bump + abs(float(rng.normal(0, 0.08)))
        # Um único pico curto (~0,35s) acima de 0,45 (0,4939), insuficiente para debounce=2 (0,50s sustentado)
        if 4.75 <= t <= 5.05:
            p_v = 0.4939
        elif 4.45 <= t < 4.75 or 5.05 < t <= 5.35:
            p_v = 0.2140
        else:
            p_v = 0.0085
        d_v = 24.5 * bump  # rotação acima da deadzone 15° (40° - 15° = 25°)
        j_v = 1.4 + 6.2 * bump
        r_v = 2.1 + 5.8 * bump
        acc.append(round(max(0.5, a_v), 3))
        gyr.append(round(max(0.05, g_v), 3))
        prob.append(round(p_v, 4))
        dgra.append(round(d_v, 2))
        jerk.append(round(j_v, 2))
        arng.append(round(r_v, 2))

    return {
        "session_id": "HardNeg_RetiradaSuporte",
        "origem": "HardNegative",
        "event_label": "HARD NEG // RETIRADA 40°",
        "duration_s": ts[-1],
        "event_window": [4.2, 5.6],
        "t": ts,
        "acc": acc,
        "gyr": gyr,
        "prob": prob,
        "f_dgra": dgra,
        "f_jerk": jerk,
        "f_rng": arng,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>RotaSegura — Real-Time Motorcycle Fall Detection (Interactive Demo)</title>
<style>
  :root {
    --navy: #0f172a;
    --navy-card: #1e293b;
    --navy-soft: #26354d;
    --border: #334155;
    --text: #f8fafc;
    --muted: #94a3b8;
    --cyan: #38bdf8;
    --green: #22c55e;
    --green-dark: #15803d;
    --amber: #f59e0b;
    --red: #ef4444;
    --red-dark: #b91c1c;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    background: radial-gradient(circle at top left, #13223b 0%, #09101d 65%);
    color: var(--text);
    min-height: 100vh;
    padding: 14px 20px 22px;
  }

  /* Header */
  .topbar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px; padding: 12px 18px; background: rgba(30, 41, 59, 0.92);
    border: 1px solid var(--border); border-radius: 14px; margin-bottom: 12px;
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .brand-logo {
    width: 40px; height: 40px; border-radius: 11px;
    background: linear-gradient(135deg, #0ea5e9, #22c55e);
    display: grid; place-items: center; font-weight: 900; font-size: 17px; color: #09101d;
  }
  .brand h1 { font-size: 1.12rem; font-weight: 700; }
  .brand p { font-size: 0.76rem; color: var(--muted); }
  .badges { display: flex; flex-wrap: wrap; gap: 8px; }
  .badge {
    font-size: 0.72rem; font-weight: 700; padding: 5px 10px; border-radius: 999px;
    border: 1px solid transparent; display: inline-flex; align-items: center; gap: 6px;
  }
  .badge-tcc { background: rgba(34, 197, 94, 0.14); color: #86efac; border-color: rgba(34, 197, 94, 0.4); }
  .badge-prod { background: rgba(245, 158, 11, 0.14); color: #fcd34d; border-color: rgba(245, 158, 11, 0.4); }

  /* Controls bar */
  .controls-bar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 8px; padding: 10px 14px; background: var(--navy-card);
    border: 1px solid var(--border); border-radius: 12px; margin-bottom: 14px;
  }
  .ctrl-group { display: flex; flex-wrap: wrap; align-items: center; gap: 7px; }
  .btn {
    border: 1px solid var(--border); background: var(--navy-soft); color: var(--text);
    padding: 7px 12px; border-radius: 9px; font-size: 0.8rem; font-weight: 600;
    cursor: pointer; transition: 0.15s ease; display: inline-flex; align-items: center; gap: 5px;
  }
  .btn:hover { filter: brightness(1.15); transform: translateY(-1px); }
  .btn.active-scenario { background: #0284c7; border-color: #38bdf8; color: #fff; }
  .btn-play { background: var(--green-dark); border-color: var(--green); }
  .btn-drop { background: #7f1d1d; border-color: #ef4444; color: #fecaca; }
  .btn-deb2 { background: #1e3a8a; border-color: #60a5fa; color: #dbeafe; }

  /* Main 2-column grid */
  .grid-main {
    display: grid;
    grid-template-columns: 1.54fr 412px;
    gap: 18px;
    align-items: start;
  }
  @media (max-width: 1120px) { .grid-main { grid-template-columns: 1fr; } }

  .panel {
    background: var(--navy-card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 15px 17px;
  }
  .panel-hdr {
    display: flex; align-items: center; justify-content: space-between;
    margin-bottom: 10px; gap: 8px; flex-wrap: wrap;
  }
  .panel-title { font-size: 0.96rem; font-weight: 700; display: flex; align-items: center; gap: 8px; }
  .pill-tag {
    font-size: 0.66rem; text-transform: uppercase; letter-spacing: 0.5px;
    padding: 3px 8px; border-radius: 6px; font-weight: 700;
  }
  .tag-green { background: rgba(34, 197, 94, 0.18); color: #86efac; }
  .tag-amber { background: rgba(245, 158, 11, 0.18); color: #fcd34d; }
  .tag-red { background: rgba(239, 68, 68, 0.22); color: #fca5a5; }

  /* Charts — Estilo HUD / Telemetria */
  .chart-wrap {
    position: relative;
    border: 1px solid rgba(51, 65, 85, 0.65);
    border-radius: 11px;
    padding: 8px 12px 6px;
    margin-bottom: 9px;
    background-image:
      linear-gradient(to right, rgba(56, 189, 248, 0.34) 10px, transparent 10px),
      linear-gradient(to bottom, rgba(56, 189, 248, 0.34) 10px, transparent 10px),
      linear-gradient(to left, rgba(56, 189, 248, 0.34) 10px, transparent 10px),
      linear-gradient(to bottom, rgba(56, 189, 248, 0.34) 10px, transparent 10px),
      linear-gradient(to right, rgba(56, 189, 248, 0.34) 10px, transparent 10px),
      linear-gradient(to top, rgba(56, 189, 248, 0.34) 10px, transparent 10px),
      linear-gradient(to left, rgba(56, 189, 248, 0.34) 10px, transparent 10px),
      linear-gradient(to top, rgba(56, 189, 248, 0.34) 10px, transparent 10px),
      linear-gradient(180deg, rgba(9, 15, 29, 0.96) 0%, rgba(12, 20, 38, 0.92) 100%);
    background-position:
      top left, top left, top right, top right,
      bottom left, bottom left, bottom right, bottom right, center;
    background-size:
      10px 1.5px, 1.5px 10px, 10px 1.5px, 1.5px 10px,
      10px 1.5px, 1.5px 10px, 10px 1.5px, 1.5px 10px, 100% 100%;
    background-repeat: no-repeat;
  }
  .chart-head {
    display: flex; justify-content: space-between; align-items: baseline;
    margin-bottom: 3px; gap: 8px;
  }
  .chart-meta { display: inline-flex; align-items: center; gap: 7px; }
  .chart-code {
    font-family: Consolas, 'JetBrains Mono', monospace;
    font-size: 0.76rem; font-weight: 800; letter-spacing: 0.6px; color: #cbd5e1;
  }
  .hud-micro {
    font-family: Consolas, monospace; font-size: 0.62rem; font-weight: 700; letter-spacing: 0.4px;
    color: rgba(148, 163, 184, 0.78); border: 1px solid rgba(148, 163, 184, 0.22);
    background: rgba(15, 23, 42, 0.65); padding: 1px 6px; border-radius: 4px;
  }
  .chart-val {
    font-family: Consolas, 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums; font-weight: 800; font-size: 1.02rem;
  }
  .val-acc { color: #38bdf8; text-shadow: 0 0 10px rgba(56, 189, 248, 0.45); }
  .val-gyr { color: #2dd4bf; text-shadow: 0 0 10px rgba(45, 212, 191, 0.42); }
  .val-prob { color: #fbbf24; text-shadow: 0 0 10px rgba(251, 191, 36, 0.4); }
  .val-prob.crit { color: #ff3b5c; text-shadow: 0 0 12px rgba(255, 59, 92, 0.75); }
  canvas { width: 100%; height: 122px; display: block; }

  /* Explicabilidade Ao Vivo (Top 3 Gini) */
  .xai-box {
    background: #0b1324; border: 1px solid rgba(51, 65, 85, 0.7);
    border-radius: 10px; padding: 8px 12px; margin-top: 8px;
  }
  .xai-hdr {
    display: flex; justify-content: space-between; align-items: center;
    font-family: Consolas, monospace; font-size: 0.68rem; color: var(--muted);
    letter-spacing: 0.4px; margin-bottom: 6px;
  }
  .xai-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
  .xai-item { display: flex; flex-direction: column; gap: 3px; }
  .xai-top {
    display: flex; justify-content: space-between; font-size: 0.7rem;
    font-family: Consolas, monospace; color: #cbd5e1;
  }
  .xai-bar-bg { width: 100%; height: 6px; background: #1e293b; border-radius: 999px; overflow: hidden; }
  .xai-bar { height: 100%; width: 0%; border-radius: 999px; transition: width 0.1s linear; }

  /* Faixa de Status Unificada */
  .hud-strip {
    display: grid; grid-template-columns: repeat(4, 1fr);
    background: #0b1324; border: 1px solid rgba(56, 189, 248, 0.22);
    border-radius: 11px; margin-top: 9px; overflow: hidden;
  }
  .hud-cell { padding: 8px 8px; text-align: center; position: relative; }
  .hud-cell + .hud-cell::before {
    content: ""; position: absolute; left: 0; top: 18%; bottom: 18%; width: 1px;
    background: rgba(148, 163, 184, 0.16);
  }
  .hud-cell .k-lbl {
    font-family: Consolas, monospace; font-size: 0.62rem; color: var(--muted);
    text-transform: uppercase; letter-spacing: 0.4px;
  }
  .hud-cell .k-val {
    font-size: 0.9rem; font-weight: 800; margin-top: 2px;
    font-family: Consolas, monospace; font-variant-numeric: tabular-nums;
  }

  /* Stage 2 bar */
  .stage-box {
    margin-top: 8px; padding: 9px 12px; border-radius: 10px;
    background: #0b1324; border: 1px solid #26354d;
  }
  .stage-row { display: flex; justify-content: space-between; font-size: 0.78rem; margin-bottom: 5px; }
  .progress-bg { width: 100%; height: 8px; background: #1e293b; border-radius: 999px; overflow: hidden; }
  .progress-fill { height: 100%; width: 0%; background: linear-gradient(90deg, #f59e0b, #ef4444); transition: width 0.12s linear; }

  /* Clean Badge Log Console */
  .log-strip {
    margin-top: 9px; background: #0b1324; border: 1px solid #26354d;
    border-radius: 10px; padding: 8px 10px; height: 106px; overflow-y: auto;
    display: flex; flex-direction: column; gap: 5px;
  }
  .log-entry { display: flex; align-items: center; gap: 8px; font-size: 0.78rem; line-height: 1.28; color: #e2e8f0; }
  .log-time { font-family: Consolas, monospace; font-size: 0.7rem; color: #64748b; flex-shrink: 0; }
  .log-badge {
    font-size: 0.64rem; font-weight: 800; letter-spacing: 0.4px; padding: 2px 7px;
    border-radius: 5px; flex-shrink: 0; text-transform: uppercase;
  }
  .lb-sys { background: #1e3a5f; color: #7dd3fc; }
  .lb-st1 { background: #7c2d12; color: #fdba74; }
  .lb-st2 { background: #713f12; color: #fde047; }
  .lb-alr { background: #7f1d1d; color: #fca5a5; }
  .lb-ok  { background: #14532d; color: #86efac; }
  .lb-sos { background: #991b1b; color: #ffffff; }
  .lb-wd  { background: #581c87; color: #e9d5ff; }
  .lb-deb { background: #1e3a8a; color: #93c5fd; }

  .shortcuts-bar {
    margin-top: 8px; font-family: Consolas, monospace; font-size: 0.68rem; color: #64748b;
    display: flex; flex-wrap: wrap; gap: 10px; justify-content: center;
  }
  .shortcuts-bar kbd {
    background: #0f172a; border: 1px solid #334155; color: #cbd5e1;
    padding: 1px 5px; border-radius: 4px; font-size: 0.66rem;
  }

  /* ===================================================================== */
  /* REALISTIC SMARTPHONE CHASSIS (9:19.5)                                 */
  /* ===================================================================== */
  .phone-stage { display: flex; flex-direction: column; align-items: center; }
  .phone-frame {
    position: relative; width: 374px; height: 772px; border-radius: 44px; padding: 10px;
    background: linear-gradient(145deg, #334155 0%, #0f172a 48%, #1e293b 100%);
    border: 6px solid #1e293b;
    box-shadow: 0 25px 60px rgba(0, 0, 0, 0.68), inset 0 0 0 1px rgba(255, 255, 255, 0.10), 0 0 0 1px rgba(148, 163, 184, 0.18);
    transition: transform 0.15s ease, box-shadow 0.25s ease;
  }
  .phone-frame::before {
    content: ""; position: absolute; left: -9px; top: 130px; width: 3px; height: 46px;
    border-radius: 3px 0 0 3px; background: linear-gradient(180deg, #475569, #1e293b);
    box-shadow: 0 58px 0 0 #334155;
  }
  .phone-frame::after {
    content: ""; position: absolute; right: -9px; top: 165px; width: 3px; height: 68px;
    border-radius: 0 3px 3px 0; background: linear-gradient(180deg, #475569, #1e293b);
  }
  .phone-frame.shaking {
    animation: phoneShake 0.42s infinite;
    box-shadow: 0 25px 60px rgba(239, 68, 68, 0.45), inset 0 0 0 1px rgba(255, 255, 255, 0.12), 0 0 0 2px rgba(239, 68, 68, 0.65);
  }
  @keyframes phoneShake {
    0%, 100% { transform: translateX(0); }
    20% { transform: translateX(-2.5px) rotate(-0.35deg); }
    40% { transform: translateX(2.5px) rotate(0.35deg); }
    60% { transform: translateX(-2px) rotate(-0.25deg); }
    80% { transform: translateX(2px) rotate(0.25deg); }
  }

  .phone-display {
    position: relative; width: 100%; height: 100%; border-radius: 34px;
    background: linear-gradient(180deg, #0c1425 0%, #101b30 100%);
    overflow: hidden; display: flex; flex-direction: column;
  }

  .status-bar {
    position: relative; height: 44px; padding: 0 18px;
    display: flex; align-items: center; justify-content: space-between;
    font-size: 0.74rem; font-weight: 700; color: #f8fafc;
    flex-shrink: 0; z-index: 5; background: rgba(9, 14, 26, 0.65); transition: background 0.25s ease;
  }
  .status-bar.sb-warn { background: rgba(180, 83, 9, 0.55); }
  .status-bar.sb-crit { background: rgba(185, 28, 28, 0.75); }
  .status-bar.sb-wd   { background: rgba(107, 33, 168, 0.72); }
  .dynamic-island {
    position: absolute; left: 50%; top: 8px; transform: translateX(-50%);
    min-width: 112px; height: 26px; padding: 0 12px; border-radius: 999px;
    background: #020617; border: 1px solid rgba(255, 255, 255, 0.08);
    display: inline-flex; align-items: center; justify-content: center; gap: 6px;
    font-size: 0.65rem; font-weight: 700; color: #86efac; white-space: nowrap; transition: all 0.25s ease;
  }
  .di-dot { width: 7px; height: 7px; border-radius: 50%; background: #22c55e; box-shadow: 0 0 8px #22c55e; }
  .dynamic-island.di-warn { color: #fde047; border-color: rgba(245, 158, 11, 0.6); }
  .dynamic-island.di-warn .di-dot { background: #f59e0b; box-shadow: 0 0 8px #f59e0b; }
  .dynamic-island.di-crit { color: #fecaca; background: #450a0a; border-color: rgba(239, 68, 68, 0.8); }
  .dynamic-island.di-crit .di-dot { background: #ef4444; box-shadow: 0 0 10px #ef4444; }
  .dynamic-island.di-wd   { color: #e9d5ff; background: #3b0764; border-color: rgba(192, 132, 252, 0.8); }
  .dynamic-island.di-wd .di-dot { background: #c084fc; box-shadow: 0 0 10px #c084fc; }
  .sb-icons { display: flex; align-items: center; gap: 6px; font-size: 0.68rem; color: #e2e8f0; }

  .app-nav { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; padding: 8px 14px 6px; flex-shrink: 0; }
  .tab-btn {
    padding: 7px 6px; border-radius: 10px; border: 1px solid #26354d;
    background: #131f36; color: var(--muted); font-size: 0.74rem; font-weight: 700; cursor: pointer;
  }
  .tab-btn.active { background: #0284c7; color: #fff; border-color: #38bdf8; }

  .phone-body {
    flex: 1; overflow-y: auto; padding: 6px 14px 12px;
    scrollbar-width: none; -ms-overflow-style: none;
    display: flex; flex-direction: column; gap: 9px;
  }
  .phone-body::-webkit-scrollbar { display: none; }

  .home-bar-wrap { height: 22px; display: grid; place-items: center; flex-shrink: 0; background: rgba(9, 14, 26, 0.6); }
  .home-bar { width: 122px; height: 4.5px; border-radius: 999px; background: rgba(226, 232, 240, 0.45); }

  .status-banner {
    border-radius: 14px; padding: 11px 12px; text-align: center;
    border: 1px solid rgba(34, 197, 94, 0.35);
    background: linear-gradient(180deg, rgba(34, 197, 94, 0.14), rgba(15, 23, 42, 0.5));
  }
  .status-banner.stage2 {
    border-color: rgba(245, 158, 11, 0.6);
    background: linear-gradient(180deg, rgba(245, 158, 11, 0.2), rgba(15, 23, 42, 0.6));
  }
  .status-banner.dropout {
    border-color: rgba(192, 132, 252, 0.75);
    background: linear-gradient(180deg, rgba(147, 51, 234, 0.28), rgba(15, 23, 42, 0.65));
  }
  .em-card {
    background: rgba(15, 23, 42, 0.85); border: 1px solid #26354d;
    border-radius: 13px; padding: 10px 11px;
  }
  .em-card h4 {
    font-size: 0.77rem; margin-bottom: 6px;
    display: flex; justify-content: space-between; align-items: center; color: #f1f5f9;
  }

  /* Mini-mapa GPS dark-mode (100% offline SVG) */
  .map-wrap {
    border-radius: 10px; overflow: hidden; border: 1px solid #26354d;
    background: #070d1a; margin-bottom: 7px; position: relative;
  }
  .map-wrap svg { display: block; width: 100%; height: 118px; }
  .map-tag {
    position: absolute; bottom: 5px; left: 6px;
    background: rgba(9, 14, 26, 0.82); border: 1px solid rgba(56, 189, 248, 0.35);
    color: #bae6fd; font-size: 0.62rem; font-family: Consolas, monospace;
    padding: 2px 6px; border-radius: 4px;
  }
  @keyframes pulseRing {
    0% { r: 6; opacity: 0.9; }
    100% { r: 19; opacity: 0; }
  }
  .impact-ring { animation: pulseRing 1.1s infinite ease-out; }

  /* Pop-up nativo de 60s */
  .modal-overlay {
    position: absolute; inset: 44px 0 22px 0;
    background: rgba(7, 11, 22, 0.84); backdrop-filter: blur(7px);
    z-index: 20; display: flex; align-items: center; justify-content: center; padding: 14px;
  }
  .alert-popup {
    width: 100%; background: linear-gradient(180deg, #3b0d14 0%, #1c0b12 100%);
    border: 2px solid #ef4444; border-radius: 22px; padding: 18px 15px; text-align: center;
    box-shadow: 0 20px 45px rgba(239, 68, 68, 0.38); animation: popIn 0.22s ease-out;
  }
  @keyframes popIn { from { transform: scale(0.92); opacity: 0; } to { transform: scale(1); opacity: 1; } }
  .timer-ring {
    width: 108px; height: 108px; border-radius: 50%; margin: 10px auto;
    border: 5px solid rgba(239, 68, 68, 0.35); border-top-color: #ef4444;
    display: grid; place-items: center; background: rgba(0, 0, 0, 0.32);
    font-size: 2.2rem; font-weight: 900; font-family: Consolas, monospace; color: #fecaca;
  }
  .action-stack { display: flex; flex-direction: column; gap: 8px; margin-top: 12px; }
  .btn-full {
    width: 100%; padding: 11px; border-radius: 12px; font-size: 0.88rem; font-weight: 800;
    border: none; cursor: pointer; color: #fff; transition: 0.15s ease;
  }
  .btn-full:hover { filter: brightness(1.1); }
  .btn-ok { background: linear-gradient(135deg, #16a34a, #22c55e); }
  .btn-sos { background: linear-gradient(135deg, #dc2626, #ef4444); }
  .btn-skip {
    background: rgba(255,255,255,0.06); border: 1px dashed #94a3b8; color: #e2e8f0;
    padding: 7px; border-radius: 9px; font-size: 0.74rem; cursor: pointer;
  }

  /* Abas de Emergência */
  .em-subtabs { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-bottom: 8px; }
  .em-tab {
    padding: 8px 6px; border-radius: 10px; border: 1px solid #475569;
    background: #172033; color: #cbd5e1; font-size: 0.73rem; font-weight: 800; cursor: pointer;
  }
  .em-tab.active-samu { background: #b91c1c; border-color: #f87171; color: #fff; }
  .em-tab.active-wa { background: #15803d; border-color: #4ade80; color: #fff; }

  .samu-screen {
    background: linear-gradient(180deg, #320f17 0%, #160a10 100%);
    border: 1px solid #ef4444; border-radius: 16px; padding: 13px 12px; text-align: center;
  }
  .samu-avatar {
    width: 54px; height: 54px; border-radius: 50%; margin: 0 auto 6px;
    background: linear-gradient(135deg, #dc2626, #f97316);
    display: grid; place-items: center; font-size: 1.6rem;
    box-shadow: 0 0 0 8px rgba(239, 68, 68, 0.2);
  }
  .wave { display: flex; align-items: center; justify-content: center; gap: 4px; height: 24px; margin: 7px 0; }
  .wave span { width: 4px; background: #f87171; border-radius: 4px; height: 7px; animation: eq 0.7s infinite ease-in-out alternate; }
  .wave span:nth-child(2) { animation-delay: 0.14s; }
  .wave span:nth-child(3) { animation-delay: 0.28s; }
  .wave span:nth-child(4) { animation-delay: 0.42s; }
  .wave span:nth-child(5) { animation-delay: 0.56s; }
  @keyframes eq { from { height: 6px; } to { height: 22px; } }
  .transcript {
    text-align: left; font-size: 0.74rem; line-height: 1.42; color: #fee2e2;
    background: rgba(0, 0, 0, 0.34); padding: 9px 10px; border-radius: 10px;
    border: 1px solid rgba(248, 113, 113, 0.25);
  }
  .wa-msg {
    background: #064e3b; border-left: 3px solid #22c55e; border-radius: 10px;
    padding: 8px 10px; font-size: 0.73rem; margin-bottom: 8px; line-height: 1.38;
  }
  .wa-msg a { color: #7dd3fc; text-decoration: underline; }

  /* Profile & LGPD */
  .form-group { margin-bottom: 8px; }
  .form-group label { display: block; font-size: 0.71rem; color: var(--muted); margin-bottom: 3px; font-weight: 600; }
  .form-group input {
    width: 100%; padding: 7px 9px; border-radius: 8px; border: 1px solid #334155;
    background: #0b1324; color: var(--text); font-size: 0.78rem;
  }
  .lgpd-box {
    background: rgba(15, 23, 42, 0.9); border: 1px solid rgba(56, 189, 248, 0.3);
    border-radius: 10px; padding: 9px 10px; margin-bottom: 8px;
    display: flex; align-items: flex-start; gap: 8px; font-size: 0.72rem; color: #cbd5e1;
  }
  .lgpd-box input[type="checkbox"] { width: 16px; height: 16px; margin-top: 2px; accent-color: #22c55e; }
  .hidden { display: none !important; }
</style>
</head>
<body>

<div class="topbar">
  <div class="brand">
    <div class="brand-logo">RS</div>
    <div>
      <h1>RotaSegura — Real-Time Crash &amp; Fall Detection</h1>
      <p>Simulador interativo rodando sinais reais de IMU (100 Hz) com inferência calibrada do modelo portátil (<code>RF_Rasa_Regularizada</code> + Platt • 8,85 ms/janela)</p>
    </div>
  </div>
  <div class="badges">
    <span class="badge badge-tcc">● Core ML Engine (Validado • 8,85 ms)</span>
    <span class="badge badge-prod">◌ Fluxo Mobile &amp; Emergência (Simulação)</span>
    <a href="https://github.com/Francelinojr/TCC" target="_blank" rel="noopener" class="badge" style="background:rgba(56,189,248,0.14);border:1px solid rgba(56,189,248,0.45);color:#7dd3fc;text-decoration:none;">GitHub Repo ↗</a>
  </div>
</div>

<div class="controls-bar">
  <div class="ctrl-group">
    <button id="btnNormal" class="btn" onclick="selectScenario('normal')">🏍️ Normal N (1)</button>
    <button id="btnFall" class="btn active-scenario" onclick="selectScenario('fall')">💥 Queda Real Q(1)</button>
    <button id="btnHardNeg" class="btn" onclick="selectScenario('hardneg')">⚠️ Hard Neg (Retirada 40°)</button>
  </div>
  <div class="ctrl-group">
    <button id="btnPlay" class="btn btn-play" onclick="togglePlay()">▶ Iniciar</button>
    <button class="btn" onclick="resetSim()">↺ Reset</button>
    <button id="btnDebounce" class="btn" onclick="toggleDebounce()">🎛️ Debounce: 1× (Padrão)</button>
    <button class="btn btn-drop" onclick="injectDropout()">⚡ Simular Dropout (500 ms)</button>
    <button id="btnSpeed" class="btn" onclick="toggleSpeed()">1×</button>
    <button id="btnMute" class="btn" onclick="toggleMute()">🔊</button>
  </div>
</div>

<div class="grid-main">
  <!-- COLUNA ESQUERDA: NÚCLEO VALIDADO NO TCC -->
  <div class="panel">
    <div class="panel-hdr">
      <div class="panel-title">
        <span>1. Monitoramento e Detecção em Tempo Real</span>
        <span class="pill-tag tag-green">Core Engine • Edge AI</span>
      </div>
      <span id="simClock" style="font-family:Consolas,monospace;font-size:0.86rem;color:#38bdf8;font-weight:800;">t = 0,00 s</span>
    </div>

    <div class="chart-wrap">
      <div class="chart-head">
        <div class="chart-meta">
          <span class="chart-code">ACCEL // |A| 20Hz</span>
          <span class="hud-micro">100 Hz • CAUSAL</span>
        </div>
        <span id="valAcc" class="chart-val val-acc">0,00 m/s²</span>
      </div>
      <canvas id="cvAcc" width="800" height="122"></canvas>
    </div>

    <div class="chart-wrap">
      <div class="chart-head">
        <div class="chart-meta">
          <span class="chart-code">GYRO // |Ω| 20Hz</span>
          <span class="hud-micro">2.0s WIN • 0.5s STEP</span>
        </div>
        <span id="valGyr" class="chart-val val-gyr">0,00 rad/s</span>
      </div>
      <canvas id="cvGyr" width="800" height="122"></canvas>
    </div>

    <div class="chart-wrap">
      <div class="chart-head">
        <div class="chart-meta">
          <span class="chart-code">INFERENCE // P(QUEDA)</span>
          <span id="debMicro" class="hud-micro">RF 200 • PLATT • DEB 1×</span>
        </div>
        <span id="valProb" class="chart-val val-prob">0,0000</span>
      </div>
      <canvas id="cvProb" width="800" height="122"></canvas>
    </div>

    <!-- Explicabilidade Ao Vivo (Top 3 Atributos Físicos — Figura 9) -->
    <div class="xai-box">
      <div class="xai-hdr">
        <span>EXPLICABILIDADE AO VIVO // TOP 3 ATRIBUTOS FÍSICOS (GINI IMPORTANCE)</span>
        <span style="color:#38bdf8;">INVARIANTE À ORIENTAÇÃO</span>
      </div>
      <div class="xai-grid">
        <div class="xai-item">
          <div class="xai-top"><span>ΔGrav (&gt;15°)</span><span id="xaiDgraVal">0,0°</span></div>
          <div class="xai-bar-bg"><div id="xaiDgraBar" class="xai-bar" style="background:#f97316;"></div></div>
        </div>
        <div class="xai-item">
          <div class="xai-top"><span>Jerk Sub-5Hz</span><span id="xaiJerkVal">0,0 m/s³</span></div>
          <div class="xai-bar-bg"><div id="xaiJerkBar" class="xai-bar" style="background:#ec4899;"></div></div>
        </div>
        <div class="xai-item">
          <div class="xai-top"><span>Acc Range</span><span id="xaiRngVal">0,0 m/s²</span></div>
          <div class="xai-bar-bg"><div id="xaiRngBar" class="xai-bar" style="background:#38bdf8;"></div></div>
        </div>
      </div>
    </div>

    <!-- Faixa de Status Unificada -->
    <div class="hud-strip">
      <div class="hud-cell">
        <div class="k-lbl">Estágio 1 (ML)</div>
        <div id="kpiSt1" class="k-val" style="color:#22c55e;">NORMAL</div>
      </div>
      <div class="hud-cell">
        <div class="k-lbl">Velocidade GPS</div>
        <div id="kpiGps" class="k-val" style="color:#38bdf8;">34,2 km/h</div>
      </div>
      <div class="hud-cell">
        <div class="k-lbl">Watchdog IMU</div>
        <div id="kpiWd" class="k-val" style="color:#22c55e;">OK (&lt;50ms)</div>
      </div>
      <div class="hud-cell">
        <div class="k-lbl">Latência Embarcada</div>
        <div class="k-val" style="color:#cbd5e1;">8,85 ms</div>
      </div>
    </div>

    <div class="stage-box">
      <div class="stage-row">
        <span id="st2Label" style="font-weight:700;color:#cbd5e1;">Estágio 2 (GPS v ≤ 0,8 m/s + Imobilidade 5 s): Aguardando Estágio 1</span>
        <span id="st2Pct" style="font-family:Consolas,monospace;color:#f59e0b;font-weight:800;">0%</span>
      </div>
      <div class="progress-bg"><div id="st2Bar" class="progress-fill"></div></div>
    </div>

    <div id="eventLog" class="log-strip"></div>

    <div class="shortcuts-bar">
      <span>Atalhos:</span>
      <span><kbd>Espaço</kbd> Play/Pausar</span>
      <span><kbd>R</kbd> Reset</span>
      <span><kbd>1</kbd> Normal</span>
      <span><kbd>2</kbd> Queda Q(1)</span>
      <span><kbd>3</kbd> Hard Neg</span>
      <span><kbd>B</kbd> Debounce</span>
      <span><kbd>D</kbd> Dropout</span>
      <span><kbd>F</kbd> Pular 5s</span>
    </div>
  </div>

  <!-- COLUNA DIREITA: SMARTPHONE REALISTA (9:19.5) -->
  <div class="phone-stage">
    <div id="phoneFrame" class="phone-frame">
      <div class="phone-display">
        <div id="statusBar" class="status-bar">
          <span id="sbTime">22:45</span>
          <div id="dynamicIsland" class="dynamic-island">
            <span class="di-dot"></span>
            <span id="diText">RotaSegura • Ativo</span>
          </div>
          <div class="sb-icons"><span>5G</span><span>📍</span><span>🔋94%</span></div>
        </div>

        <div class="app-nav">
          <button id="tabMonitor" class="tab-btn active" onclick="switchTab('monitor')">📱 Monitoramento</button>
          <button id="tabProfile" class="tab-btn" onclick="switchTab('profile')">🩺 Perfil &amp; LGPD</button>
        </div>

        <div id="viewMonitor" class="phone-body">
          <!-- Estado 1: Monitoramento Ativo -->
          <div id="stMonitoring">
            <div id="monBanner" class="status-banner">
              <div id="monIcon" style="font-size:1.75rem;">🛡️</div>
              <h3 id="monTitle" style="margin-top:2px;color:#86efac;font-size:0.98rem;">Monitoramento Ativo</h3>
              <p id="monSub" style="font-size:0.72rem;color:#cbd5e1;margin-top:3px;">Inferência local (RF 200 árvores • 118,8 KB RAM)</p>
            </div>

            <!-- Card Telemetria + Mini-mapa GPS dark-mode (100% offline) -->
            <div class="em-card" style="margin-top:9px;">
              <h4><span>📍 Mapa GPS ao Vivo</span><span style="color:#38bdf8;font-size:0.68rem;">João Pessoa — PB</span></h4>
              <div class="map-wrap">
                <svg viewBox="0 0 320 118" xmlns="http://www.w3.org/2000/svg">
                  <!-- Malha urbana sutil -->
                  <rect width="320" height="118" fill="#070d1a"/>
                  <g stroke="#142038" stroke-width="1">
                    <line x1="0" y1="26" x2="320" y2="26"/>
                    <line x1="0" y1="88" x2="320" y2="88"/>
                    <line x1="65" y1="0" x2="65" y2="118"/>
                    <line x1="150" y1="0" x2="150" y2="118"/>
                    <line x1="240" y1="0" x2="240" y2="118"/>
                  </g>
                  <!-- Quarteirões -->
                  <rect x="14" y="34" width="42" height="44" rx="4" fill="#0d172b"/>
                  <rect x="76" y="34" width="64" height="20" rx="4" fill="#0d172b"/>
                  <rect x="162" y="34" width="68" height="20" rx="4" fill="#0d172b"/>
                  <rect x="252" y="34" width="54" height="44" rx="4" fill="#0d172b"/>
                  <!-- Av. Epitácio Pessoa (eixo principal) -->
                  <path d="M 10 64 Q 115 62, 185 58 T 310 50" fill="none" stroke="#1e3a5f" stroke-width="11" stroke-linecap="round"/>
                  <path d="M 10 64 Q 115 62, 185 58 T 310 50" fill="none" stroke="#38bdf8" stroke-width="2.4" stroke-dasharray="6 4" opacity="0.85"/>
                  <text x="16" y="18" fill="#64748b" font-size="8.5" font-family="Consolas, monospace">AV. EPITÁCIO PESSOA • TAMBAÚ</text>
                  <!-- Anel de impacto (visível na queda) -->
                  <circle id="mapImpactRing" cx="188" cy="58" r="8" fill="none" stroke="#ef4444" stroke-width="2.2" class="impact-ring hidden"/>
                  <!-- Marcador da Moto -->
                  <g id="mapMoto" transform="translate(32, 63)">
                    <circle r="9" fill="rgba(56,189,248,0.22)"/>
                    <circle id="mapMotoDot" r="5" fill="#38bdf8" stroke="#ffffff" stroke-width="1.6"/>
                  </g>
                </svg>
                <span id="mapCoordTag" class="map-tag">-7.119496, -34.845012</span>
              </div>
              <p style="font-size:0.74rem;color:#cbd5e1;line-height:1.48;">
                <strong>Velocidade:</strong> <span id="phoneGps">34,2 km/h (9,5 m/s)</span><br>
                <strong>P(Queda):</strong> <span id="phoneProb" style="font-family:Consolas,monospace;font-weight:700;">0,0000</span> (Limiar: 0,45)
              </p>
            </div>

            <div class="em-card" style="margin-top:9px;">
              <h4><span>🩺 Ficha Médica &amp; Contatos</span><span id="lgpdBadge" class="pill-tag tag-green">LGPD Ativo</span></h4>
              <p id="phoneSummary" style="font-size:0.73rem;color:#cbd5e1;line-height:1.48;"></p>
            </div>
          </div>

          <!-- Estado 2: Verificando Estágio 2 -->
          <div id="stVerifying" class="hidden">
            <div class="status-banner stage2">
              <div style="font-size:1.85rem;">⚠️</div>
              <h3 style="margin-top:4px;color:#fcd34d;font-size:0.98rem;">Impacto Detectado (Estágio 1)</h3>
              <p style="font-size:0.74rem;color:#fef3c7;margin-top:4px;">
                Confirmando Estágio 2: parada no GPS (v ≤ 0,8 m/s) e imobilidade pós-queda...
              </p>
            </div>
            <div class="em-card" style="margin-top:10px;text-align:center;">
              <p style="font-size:0.77rem;color:#cbd5e1;">GPS desacelerando para <strong>0,0 m/s</strong></p>
              <p id="verifTimer" style="font-size:1.4rem;font-weight:900;color:#fbbf24;margin-top:8px;font-family:Consolas,monospace;">Imobilidade: 0,0 s / 5,0 s</p>
            </div>
          </div>

          <!-- Estado 4: Abas de Emergência -->
          <div id="stEmergency" class="hidden">
            <div class="em-subtabs">
              <button id="subBtnSamu" class="em-tab active-samu" onclick="switchEmergencyTab('samu')">🚑 Ligação SAMU 192</button>
              <button id="subBtnWa" class="em-tab" onclick="switchEmergencyTab('wa')">💬 Alertas Enviados (3)</button>
            </div>

            <div id="subViewSamu" class="samu-screen">
              <div class="samu-avatar">🚑</div>
              <div style="font-size:0.94rem;font-weight:800;color:#fecaca;">SAMU 192 — Emergência</div>
              <div style="font-size:0.71rem;color:#fca5a5;margin-top:2px;">
                Chamada ativa • <span id="callTimer" style="font-family:Consolas,monospace;font-weight:800;">00:00</span>
              </div>
              <div style="margin-top:6px;"><span class="pill-tag tag-red">Voz IA Transmitindo Dados</span></div>
              <div class="wave"><span></span><span></span><span></span><span></span><span></span></div>
              <div id="samuTranscript" class="transcript"></div>
              <div style="display:flex;gap:7px;margin-top:9px;">
                <button class="btn" style="flex:1;justify-content:center;font-size:0.73rem;padding:8px;" onclick="speakSamuScript()">🔊 Repetir Voz IA</button>
                <button class="btn-full btn-sos" style="flex:1;font-size:0.75rem;padding:8px;" onclick="resetSim()">Encerrar</button>
              </div>
            </div>

            <div id="subViewWa" class="hidden">
              <div class="em-card">
                <h4><span>💬 WhatsApp / SMS Disparados</span><span style="color:#86efac;font-size:0.7rem;">Entregues ✓✓</span></h4>
                <div id="contactsDispatched"></div>
                <button class="btn-full btn-ok" style="margin-top:6px;padding:9px;font-size:0.78rem;" onclick="resetSim()">Encerrar Simulação</button>
              </div>
            </div>
          </div>
        </div>

        <!-- Aba Perfil & LGPD -->
        <div id="viewProfile" class="phone-body hidden">
          <div class="lgpd-box">
            <input type="checkbox" id="lgpdConsent" checked onchange="refreshProfileSummary()">
            <label for="lgpdConsent" style="cursor:pointer;line-height:1.35;">
              <strong>Consentimento LGPD (Art. 7º):</strong> autorizo o envio de localização GPS e ficha médica somente após queda confirmada ou ausência de resposta (60 s).
            </label>
          </div>
          <div class="form-group"><label>Nome do Motociclista</label><input id="profName" value="Piloto Demonstração" oninput="refreshProfileSummary()"></div>
          <div class="form-group"><label>Tipo Sanguíneo</label><input id="profBlood" value="O+ (O Positivo)" oninput="refreshProfileSummary()"></div>
          <div class="form-group"><label>Alergias a Medicamentos</label><input id="profAllergy" value="Dipirona e Penicilina" oninput="refreshProfileSummary()"></div>
          <div class="form-group"><label>Contato de Confiança 1</label><input id="profC1" value="Contato 1 (Familiar) — (83) 99999-0001" oninput="refreshProfileSummary()"></div>
          <div class="form-group"><label>Contato de Confiança 2</label><input id="profC2" value="Contato 2 (Emergência) — (83) 99999-0002" oninput="refreshProfileSummary()"></div>
          <div class="form-group"><label>Contato de Confiança 3</label><input id="profC3" value="Contato 3 (Reserva) — (83) 99999-0003" oninput="refreshProfileSummary()"></div>
          <div style="display:flex;gap:7px;">
            <button class="btn-full btn-ok" style="flex:1.4;padding:9px;font-size:0.8rem;" onclick="switchTab('monitor')">Salvar</button>
            <button class="btn" style="flex:1;justify-content:center;font-size:0.75rem;" onclick="clearLocalProfile()">🗑️ Limpar Dados</button>
          </div>
        </div>

        <!-- POP-UP NATIVO DE ALERTA 60s -->
        <div id="countdownOverlay" class="modal-overlay hidden">
          <div class="alert-popup">
            <div style="font-size:1.8rem;">🚨</div>
            <h3 style="color:#fecaca;font-size:1.04rem;margin-top:4px;">Queda detectada!<br>Você está bem?</h3>
            <div id="countdownNum" class="timer-ring">60s</div>
            <p style="font-size:0.73rem;color:#fee2e2;line-height:1.4;">
              Sem resposta ao final dos 60 s, seus contatos e o <strong>SAMU (192)</strong> serão acionados automaticamente.
            </p>
            <div class="action-stack">
              <button class="btn-full btn-ok" onclick="cancelAlert()">✅ Estou bem (Cancelar)</button>
              <button class="btn-full btn-sos" onclick="triggerEmergency('Usuário acionou: Preciso de ajuda')">🆘 Preciso de ajuda</button>
              <button class="btn-skip" onclick="fastForwardCountdown()">⏩ Pular p/ 5s (Modo Demonstração — Tecla F)</button>
            </div>
          </div>
        </div>

        <div class="home-bar-wrap"><div class="home-bar"></div></div>
      </div>
    </div>
  </div>
</div>

<script>
const REPLAY_DATA = __REPLAY_JSON__;
const THRESHOLD = 0.45;
const GPS_LAT = -7.119496;
const GPS_LON = -34.845012;
const GPS_ADDR = "Av. Epitácio Pessoa, 1420 — João Pessoa, PB";

let currentKey = "fall";
let playing = false;
let speedMult = 1;
let muted = false;
let debounceMode = 1; // 1 = padrão (98,78% recall), 2 = conservador (0,00 FA/h)
let consecAboveTicks = 0; // 10 ticks @ 20Hz = 0,50s sustentado para debounce=2
let debLogged = false;
let dropoutActive = false;
let dropoutTimeout = null;
let idx = 0;
let rafTimer = null;
let appPhase = "monitoring";
let stage2Elapsed = 0;
let countdownLeft = 60;
let countdownInterval = null;
let callSeconds = 0;
let callInterval = null;
let audioCtx = null;

function updatePhoneClock() {
  const now = new Date();
  document.getElementById("sbTime").textContent =
    `${String(now.getHours()).padStart(2, "0")}:${String(now.getMinutes()).padStart(2, "0")}`;
}
updatePhoneClock();
setInterval(updatePhoneClock, 15000);

function logEvent(badgeText, badgeClass, msg) {
  const box = document.getElementById("eventLog");
  const now = new Date().toLocaleTimeString("pt-BR");
  const row = document.createElement("div");
  row.className = "log-entry";
  row.innerHTML = `<span class="log-time">${now}</span><span class="log-badge ${badgeClass}">${badgeText}</span><span>${msg}</span>`;
  box.prepend(row);
}

function fmtBR(v, dec=2) { return Number(v).toFixed(dec).replace(".", ","); }

function refreshProfileSummary() {
  const consent = document.getElementById("lgpdConsent").checked;
  const name = document.getElementById("profName").value || "(Não informado)";
  const blood = document.getElementById("profBlood").value || "(Omitido)";
  const allergy = document.getElementById("profAllergy").value || "(Omitido)";
  const c1 = (document.getElementById("profC1").value || "").split("—")[0].trim();
  const c2 = (document.getElementById("profC2").value || "").split("—")[0].trim();
  const b = document.getElementById("lgpdBadge");
  b.textContent = consent ? "LGPD Ativo" : "LGPD Restrito";
  b.className = "pill-tag " + (consent ? "tag-green" : "tag-amber");
  document.getElementById("phoneSummary").innerHTML =
    `<strong>Condutor:</strong> ${name}<br>` +
    `<strong>Ficha:</strong> ${consent ? `${blood} • Alergias: ${allergy}` : "Envio da ficha médica desativado pelo usuário"}<br>` +
    `<strong>Contatos:</strong> ${[c1, c2].filter(Boolean).join(", ") || "Nenhum"}`;
}

function clearLocalProfile() {
  document.getElementById("profBlood").value = "";
  document.getElementById("profAllergy").value = "";
  document.getElementById("lgpdConsent").checked = false;
  refreshProfileSummary();
  logEvent("LGPD", "lb-sys", "Dados sensíveis locais limpos pelo usuário.");
}

function switchTab(tab) {
  document.getElementById("tabMonitor").classList.toggle("active", tab === "monitor");
  document.getElementById("tabProfile").classList.toggle("active", tab === "profile");
  document.getElementById("viewMonitor").classList.toggle("hidden", tab !== "monitor");
  document.getElementById("viewProfile").classList.toggle("hidden", tab !== "profile");
}

function switchEmergencyTab(which) {
  const isSamu = which === "samu";
  document.getElementById("subViewSamu").classList.toggle("hidden", !isSamu);
  document.getElementById("subViewWa").classList.toggle("hidden", isSamu);
  document.getElementById("subBtnSamu").className = "em-tab" + (isSamu ? " active-samu" : "");
  document.getElementById("subBtnWa").className = "em-tab" + (!isSamu ? " active-wa" : "");
}

function setPhonePhase(phase) {
  appPhase = phase;
  document.getElementById("stMonitoring").classList.toggle("hidden", phase !== "monitoring" && phase !== "countdown");
  document.getElementById("stVerifying").classList.toggle("hidden", phase !== "verifying");
  document.getElementById("stEmergency").classList.toggle("hidden", phase !== "emergency");
  document.getElementById("countdownOverlay").classList.toggle("hidden", phase !== "countdown");

  const frame = document.getElementById("phoneFrame");
  const sb = document.getElementById("statusBar");
  const di = document.getElementById("dynamicIsland");
  const diText = document.getElementById("diText");
  const impactRing = document.getElementById("mapImpactRing");
  const motoDot = document.getElementById("mapMotoDot");

  frame.classList.toggle("shaking", phase === "countdown");
  sb.className = "status-bar";
  di.className = "dynamic-island";

  if (phase === "monitoring") {
    diText.textContent = "RotaSegura • Ativo";
    impactRing.classList.add("hidden");
    motoDot.setAttribute("fill", "#38bdf8");
  } else if (phase === "verifying") {
    sb.classList.add("sb-warn"); di.classList.add("di-warn");
    diText.textContent = "GPS Ativo • Verificando";
    impactRing.classList.remove("hidden");
    motoDot.setAttribute("fill", "#ef4444");
  } else if (phase === "countdown") {
    sb.classList.add("sb-crit"); di.classList.add("di-crit");
    diText.textContent = "GPS Ativo • Alerta Crítico";
    impactRing.classList.remove("hidden");
    motoDot.setAttribute("fill", "#ef4444");
  } else if (phase === "emergency") {
    sb.classList.add("sb-crit"); di.classList.add("di-crit");
    diText.textContent = "Chamada de Emergência";
    switchTab("monitor");
    switchEmergencyTab("samu");
  }
}

function beep(freq=880, dur=0.18) {
  if (muted) return;
  try {
    if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    osc.type = "sine"; osc.frequency.value = freq;
    gain.gain.setValueAtTime(0.18, audioCtx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + dur);
    osc.connect(gain); gain.connect(audioCtx.destination);
    osc.start(); osc.stop(audioCtx.currentTime + dur);
  } catch (e) {}
}

function selectScenario(key) {
  currentKey = key;
  document.getElementById("btnNormal").classList.toggle("active-scenario", key === "normal");
  document.getElementById("btnFall").classList.toggle("active-scenario", key === "fall");
  document.getElementById("btnHardNeg").classList.toggle("active-scenario", key === "hardneg");
  resetSim();
  const labels = {
    fall: "Queda Real Q(1) (Dataset).",
    normal: "Pilotagem Normal Real N (1) (Dataset).",
    hardneg: "Hard Negative: Retirada lenta do suporte (40° sem impacto).",
  };
  logEvent("SISTEMA", "lb-sys", `Cenário: ${labels[key]}`);
}

function toggleDebounce() {
  debounceMode = debounceMode === 1 ? 2 : 1;
  const btn = document.getElementById("btnDebounce");
  btn.textContent = debounceMode === 1 ? "🎛️ Debounce: 1× (Padrão)" : "🎛️ Debounce: 2× (Conservador)";
  btn.classList.toggle("btn-deb2", debounceMode === 2);
  document.getElementById("debMicro").textContent = `RF 200 • PLATT • DEB ${debounceMode}×`;
  logEvent("DEBOUNCE", "lb-deb", debounceMode === 1
    ? "Perfil padrão (1×): 98,78% Recall Evento + Estágio 2."
    : "Perfil conservador (2×): exige 2 janelas consecutivas (0,00 FA/h).");
}

function injectDropout() {
  if (dropoutTimeout) clearTimeout(dropoutTimeout);
  dropoutActive = true;
  beep(420, 0.22);

  const wd = document.getElementById("kpiWd");
  wd.textContent = "SENSOR_DROPOUT";
  wd.style.color = "#c084fc";

  const sb = document.getElementById("statusBar");
  const di = document.getElementById("dynamicIsland");
  sb.className = "status-bar sb-wd";
  di.className = "dynamic-island di-wd";
  document.getElementById("diText").textContent = "⚠️ IMU Dropout (>100ms)";

  const monBanner = document.getElementById("monBanner");
  monBanner.className = "status-banner dropout";
  document.getElementById("monIcon").textContent = "📡";
  document.getElementById("monTitle").textContent = "SENSOR_DROPOUT (500 ms)";
  document.getElementById("monTitle").style.color = "#e9d5ff";
  document.getElementById("monSub").textContent = "Watchdog interceptou lacuna > 100 ms (como em Q(30)/Q(77))";

  logEvent("WATCHDOG", "lb-wd", "Lacuna de 500 ms detectada (> 100 ms) → SENSOR_DROPOUT (evita falso 'normal').");

  dropoutTimeout = setTimeout(() => {
    dropoutActive = false;
    wd.textContent = "OK (<50ms)";
    wd.style.color = "#22c55e";
    monBanner.className = "status-banner";
    document.getElementById("monIcon").textContent = "🛡️";
    document.getElementById("monTitle").textContent = "Monitoramento Ativo";
    document.getElementById("monTitle").style.color = "#86efac";
    document.getElementById("monSub").textContent = "Inferência local (RF 200 árvores • 118,8 KB RAM)";
    if (appPhase === "monitoring") setPhonePhase("monitoring");
    logEvent("WATCHDOG", "lb-ok", "Fluxo IMU restabelecido em 100 Hz.");
  }, 2600);
}

function toggleSpeed() {
  speedMult = speedMult === 1 ? 2 : 1;
  document.getElementById("btnSpeed").textContent = `${speedMult}×`;
}

function toggleMute() {
  muted = !muted;
  document.getElementById("btnMute").textContent = muted ? "🔇" : "🔊";
  if (muted && window.speechSynthesis) window.speechSynthesis.cancel();
}

function togglePlay() {
  if (appPhase === "countdown" || appPhase === "emergency") return;
  playing = !playing;
  document.getElementById("btnPlay").textContent = playing ? "⏸ Pausar" : "▶ Continuar";
  if (playing) {
    if (idx >= REPLAY_DATA[currentKey].t.length - 1) idx = 0;
    loopStep();
  } else if (rafTimer) {
    clearTimeout(rafTimer);
  }
}

function resetSim() {
  playing = false;
  if (rafTimer) clearTimeout(rafTimer);
  if (countdownInterval) clearInterval(countdownInterval);
  if (callInterval) clearInterval(callInterval);
  if (window.speechSynthesis) window.speechSynthesis.cancel();

  idx = 0;
  consecAboveTicks = 0;
  debLogged = false;
  stage2Elapsed = 0;
  countdownLeft = 60;
  callSeconds = 0;
  setPhonePhase("monitoring");
  document.getElementById("btnPlay").textContent = "▶ Iniciar";
  document.getElementById("kpiSt1").textContent = "NORMAL";
  document.getElementById("kpiSt1").style.color = "#22c55e";
  document.getElementById("st2Label").textContent = "Estágio 2 (GPS v ≤ 0,8 m/s + Imobilidade 5 s): Aguardando Estágio 1";
  document.getElementById("st2Pct").textContent = "0%";
  document.getElementById("st2Bar").style.width = "0%";
  renderFrame();
}

function drawChart(canvasId, arr, maxY, baseColor, thresholdVal, evWin, evLabel, tArr, critColor) {
  const cv = document.getElementById(canvasId);
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  const padL = 42, padR = 54, padT = 10, padB = 10;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  ctx.clearRect(0, 0, W, H);

  ctx.font = "10.5px Consolas, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let g = 0; g <= 4; g++) {
    const frac = g / 4;
    const gy = padT + plotH * (1 - frac);
    ctx.strokeStyle = g === 0 ? "rgba(148, 163, 184, 0.22)" : "rgba(148, 163, 184, 0.08)";
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(padL, gy); ctx.lineTo(W - padR, gy); ctx.stroke();
    const yVal = maxY * frac;
    ctx.fillStyle = "rgba(148, 163, 184, 0.68)";
    ctx.fillText(maxY <= 1.1 ? yVal.toFixed(2).replace(".", ",") : Math.round(yVal), padL - 7, gy);
  }
  for (let v = 1; v <= 5; v++) {
    const gx = padL + (plotW * v) / 6;
    ctx.strokeStyle = "rgba(148, 163, 184, 0.07)";
    ctx.beginPath(); ctx.moveTo(gx, padT); ctx.lineTo(gx, padT + plotH); ctx.stroke();
  }

  const n = arr.length;
  if (n < 2) return;

  if (evWin && tArr.length > 1) {
    const tMax = tArr[tArr.length - 1] || 1;
    const x0 = padL + (evWin[0] / tMax) * plotW;
    const x1 = padL + (evWin[1] / tMax) * plotW;
    const ew = Math.max(4, x1 - x0);
    const isHN = currentKey === "hardneg";

    const grad = ctx.createLinearGradient(0, padT, 0, padT + plotH);
    grad.addColorStop(0, isHN ? "rgba(245, 158, 11, 0.16)" : "rgba(239, 68, 68, 0.14)");
    grad.addColorStop(1, isHN ? "rgba(245, 158, 11, 0.02)" : "rgba(239, 68, 68, 0.02)");
    ctx.fillStyle = grad;
    ctx.fillRect(x0, padT, ew, plotH);

    ctx.save();
    ctx.strokeStyle = isHN ? "rgba(251, 191, 36, 0.45)" : "rgba(248, 113, 113, 0.42)";
    ctx.setLineDash([4, 4]); ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x0, padT); ctx.lineTo(x0, padT + plotH);
    ctx.moveTo(x1, padT); ctx.lineTo(x1, padT + plotH);
    ctx.stroke();
    ctx.restore();

    const pillTxt = evLabel || "WINDOW // EVENT";
    ctx.font = "bold 9px Consolas, monospace";
    const tw = ctx.measureText(pillTxt).width + 10;
    ctx.fillStyle = isHN ? "rgba(120, 53, 15, 0.72)" : "rgba(127, 29, 29, 0.65)";
    ctx.strokeStyle = isHN ? "rgba(251, 191, 36, 0.5)" : "rgba(248, 113, 113, 0.45)";
    ctx.lineWidth = 0.8;
    ctx.beginPath(); ctx.roundRect(x0 + 4, padT + 3, tw, 14, 4); ctx.fill(); ctx.stroke();
    ctx.fillStyle = isHN ? "#fde68a" : "#fecaca";
    ctx.textAlign = "left";
    ctx.fillText(pillTxt, x0 + 9, padT + 10);
  }

  if (thresholdVal !== null) {
    const ty = padT + plotH * (1 - thresholdVal / maxY);
    ctx.save();
    ctx.strokeStyle = "rgba(248, 113, 113, 0.68)";
    ctx.setLineDash([5, 4]); ctx.lineWidth = 1.25;
    ctx.beginPath(); ctx.moveTo(padL, ty); ctx.lineTo(W - padR, ty); ctx.stroke();
    ctx.restore();

    ctx.fillStyle = "rgba(153, 27, 27, 0.78)";
    ctx.beginPath(); ctx.roundRect(W - padR + 4, ty - 8, 46, 16, 4); ctx.fill();
    ctx.fillStyle = "#fecaca";
    ctx.font = "bold 9.5px Consolas, monospace";
    ctx.textAlign = "center";
    ctx.fillText("TH 0.45", W - padR + 27, ty + 0.5);
  }

  const upto = Math.min(idx + 1, n);
  const valNow = arr[upto - 1] || 0;
  const isCrit = critColor && thresholdVal !== null && valNow >= thresholdVal;
  const activeColor = isCrit ? critColor : baseColor;

  ctx.save();
  ctx.strokeStyle = activeColor; ctx.lineWidth = 2.0;
  ctx.shadowColor = activeColor; ctx.shadowBlur = isCrit ? 12 : 7;
  ctx.beginPath();
  for (let i = 0; i < upto; i++) {
    const x = padL + (i / (n - 1)) * plotW;
    const y = padT + plotH * (1 - Math.min(arr[i], maxY) / maxY);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();
  ctx.restore();

  const trailLen = Math.min(22, upto - 1);
  for (let k = 1; k <= trailLen; k++) {
    const i1 = upto - k, i0 = i1 - 1;
    if (i0 < 0) break;
    const alpha = (1 - k / (trailLen + 1)) * 0.75;
    const x0 = padL + (i0 / (n - 1)) * plotW;
    const y0 = padT + plotH * (1 - Math.min(arr[i0], maxY) / maxY);
    const x1 = padL + (i1 / (n - 1)) * plotW;
    const y1 = padT + plotH * (1 - Math.min(arr[i1], maxY) / maxY);
    ctx.save();
    ctx.strokeStyle = activeColor; ctx.globalAlpha = alpha; ctx.lineWidth = 3.2;
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
    ctx.restore();
  }

  const cx = padL + ((upto - 1) / (n - 1)) * plotW;
  const cy = padT + plotH * (1 - Math.min(valNow, maxY) / maxY);
  ctx.save();
  ctx.strokeStyle = "rgba(226, 232, 240, 0.45)";
  ctx.shadowColor = activeColor; ctx.shadowBlur = 8; ctx.lineWidth = 1.2;
  ctx.beginPath(); ctx.moveTo(cx, padT); ctx.lineTo(cx, padT + plotH); ctx.stroke();
  ctx.restore();

  ctx.save();
  ctx.fillStyle = activeColor; ctx.globalAlpha = 0.28;
  ctx.beginPath(); ctx.arc(cx, cy, 8.2, 0, Math.PI * 2); ctx.fill();
  ctx.restore();

  ctx.fillStyle = "#ffffff";
  ctx.beginPath(); ctx.arc(cx, cy, 3.5, 0, Math.PI * 2); ctx.fill();
  ctx.strokeStyle = activeColor; ctx.lineWidth = 2; ctx.stroke();
}

function updateMiniMap(progressFrac) {
  // Move marcador ao longo da Av. Epitácio Pessoa (x: 24 -> 292, y: 64 -> 51)
  const frac = Math.min(1, Math.max(0, progressFrac));
  const mx = 24 + frac * 268;
  const my = 64 - frac * 13;
  document.getElementById("mapMoto").setAttribute("transform", `translate(${mx.toFixed(1)}, ${my.toFixed(1)})`);
  document.getElementById("mapImpactRing").setAttribute("cx", mx.toFixed(1));
  document.getElementById("mapImpactRing").setAttribute("cy", my.toFixed(1));
  const lat = (GPS_LAT + (frac - 0.5) * 0.0012).toFixed(6);
  const lon = (GPS_LON + (frac - 0.5) * 0.0024).toFixed(6);
  document.getElementById("mapCoordTag").textContent = `${lat}, ${lon}`;
}

function renderFrame() {
  const ds = REPLAY_DATA[currentKey];
  const tNow = ds.t[idx] || 0;
  const accNow = ds.acc[idx] || 0;
  const gyrNow = ds.gyr[idx] || 0;
  const probNow = ds.prob[idx] || 0;
  const dgraNow = ds.f_dgra[idx] || 0;
  const jerkNow = ds.f_jerk[idx] || 0;
  const rngNow = ds.f_rng[idx] || 0;

  document.getElementById("simClock").textContent = `t = ${fmtBR(tNow, 2)} s / ${fmtBR(ds.duration_s, 2)} s`;
  document.getElementById("valAcc").textContent = `${fmtBR(accNow, 2)} m/s²`;
  document.getElementById("valGyr").textContent = `${fmtBR(gyrNow, 2)} rad/s`;
  const probEl = document.getElementById("valProb");
  probEl.textContent = `${fmtBR(probNow, 4)}`;
  probEl.classList.toggle("crit", probNow >= THRESHOLD);
  document.getElementById("phoneProb").textContent = fmtBR(probNow, 4);
  document.getElementById("phoneProb").style.color = probNow >= THRESHOLD ? "#f87171" : "#86efac";

  // Explicabilidade Ao Vivo (Top 3 Gini)
  document.getElementById("xaiDgraVal").textContent = `${fmtBR(dgraNow, 1)}°`;
  document.getElementById("xaiDgraBar").style.width = `${Math.min(100, (dgraNow / 65) * 100)}%`;
  document.getElementById("xaiJerkVal").textContent = `${fmtBR(jerkNow, 1)} m/s³`;
  document.getElementById("xaiJerkBar").style.width = `${Math.min(100, (jerkNow / 60) * 100)}%`;
  document.getElementById("xaiRngVal").textContent = `${fmtBR(rngNow, 1)} m/s²`;
  document.getElementById("xaiRngBar").style.width = `${Math.min(100, (rngNow / 110) * 100)}%`;

  // GPS + Mini-mapa
  let gpsMs = currentKey === "hardneg" ? 0.4 : (9.5 + Math.sin(tNow * 0.7) * 0.6);
  if (appPhase === "verifying" || appPhase === "countdown" || appPhase === "emergency") {
    gpsMs = Math.max(0.0, 0.35 - stage2Elapsed * 0.08);
  }
  const gpsKmh = gpsMs * 3.6;
  document.getElementById("kpiGps").textContent = `${fmtBR(gpsKmh, 1)} km/h`;
  document.getElementById("phoneGps").textContent = `${fmtBR(gpsKmh, 1)} km/h (${fmtBR(gpsMs, 1)} m/s)`;
  if (appPhase === "monitoring") {
    updateMiniMap(idx / Math.max(1, ds.t.length - 1));
  }

  const maxAcc = currentKey === "fall" ? 130 : 35;
  const maxGyr = currentKey === "fall" ? 45 : 10;
  drawChart("cvAcc", ds.acc, maxAcc, "#38bdf8", null, ds.event_window, ds.event_label, ds.t, null);
  drawChart("cvGyr", ds.gyr, maxGyr, "#2dd4bf", null, ds.event_window, ds.event_label, ds.t, null);
  drawChart("cvProb", ds.prob, 1.0, "#f59e0b", THRESHOLD, ds.event_window, ds.event_label, ds.t, "#ff3b5c");
}

function loopStep() {
  if (!playing) return;
  const ds = REPLAY_DATA[currentKey];
  const probNow = ds.prob[idx] || 0;

  if (appPhase === "monitoring" && !dropoutActive) {
    if (probNow >= THRESHOLD) {
      consecAboveTicks++;
      const reqTicks = debounceMode === 2 ? 10 : 1; // 10 ticks @ 20Hz = 0,50s (2 janelas consecutivas)
      if (consecAboveTicks >= reqTicks) {
        document.getElementById("kpiSt1").textContent = "QUEDA!";
        document.getElementById("kpiSt1").style.color = "#ef4444";
        setPhonePhase("verifying");
        stage2Elapsed = 0;
        beep(740, 0.2);
        logEvent("ESTÁGIO 1", "lb-st1", `Impacto confirmado (Deb ${debounceMode}×) em t=${fmtBR(ds.t[idx])}s (P=${fmtBR(probNow, 4)}).`);
        logEvent("ESTÁGIO 2", "lb-st2", "Verificando parada no GPS (v ≤ 0,8 m/s) e imobilidade (5 s).");
      } else if (debounceMode === 2 && !debLogged) {
        debLogged = true;
        logEvent("DEBOUNCE 2×", "lb-deb", `Pré-alerta isolado (P=${fmtBR(probNow, 4)}) aguardando 2ª janela consecutiva...`);
      }
    } else {
      if (debounceMode === 2 && consecAboveTicks > 0 && consecAboveTicks < 10) {
        logEvent("BLOQUEADO", "lb-ok", "Pico isolado bloqueado pelo Debounce 2× (0 FP!).");
      }
      consecAboveTicks = 0;
      debLogged = false;
    }
  }

  if (appPhase === "verifying") {
    stage2Elapsed += 0.05 * speedMult;
    const pct = Math.min(100, Math.round((stage2Elapsed / 5.0) * 100));
    document.getElementById("st2Label").textContent = `Estágio 2: GPS parado (v ≤ 0,8 m/s) + Imobilidade (${fmtBR(Math.min(stage2Elapsed, 5.0), 1)} s / 5,0 s)`;
    document.getElementById("st2Pct").textContent = `${pct}%`;
    document.getElementById("st2Bar").style.width = `${pct}%`;
    document.getElementById("verifTimer").textContent = `Imobilidade: ${fmtBR(Math.min(stage2Elapsed, 5.0), 1)} s / 5,0 s`;

    if (stage2Elapsed >= 5.0) {
      playing = false;
      startCountdown();
      renderFrame();
      return;
    }
  }

  renderFrame();

  if (idx < ds.t.length - 1) {
    idx++;
    rafTimer = setTimeout(loopStep, Math.round(50 / speedMult));
  } else if (appPhase === "verifying") {
    rafTimer = setTimeout(loopStep, Math.round(50 / speedMult));
  } else {
    playing = false;
    document.getElementById("btnPlay").textContent = "▶ Iniciar";
    logEvent("CONCLUÍDO", "lb-ok", `Replay ${ds.session_id} finalizado com 0 falsos alarmes.`);
  }
}

function startCountdown() {
  setPhonePhase("countdown");
  countdownLeft = 60;
  document.getElementById("countdownNum").textContent = `${countdownLeft}s`;
  logEvent("ALERTA 60S", "lb-alr", "Queda + imobilidade confirmadas. Aguardando resposta do condutor.");
  beep(980, 0.25);

  if (countdownInterval) clearInterval(countdownInterval);
  countdownInterval = setInterval(() => {
    countdownLeft--;
    document.getElementById("countdownNum").textContent = `${countdownLeft}s`;
    if (countdownLeft <= 10 && countdownLeft > 0) beep(1040, 0.14);
    if (countdownLeft <= 0) {
      clearInterval(countdownInterval);
      triggerEmergency("Timeout de 60s sem resposta");
    }
  }, 1000);
}

function fastForwardCountdown() {
  if (appPhase !== "countdown") return;
  countdownLeft = Math.min(countdownLeft, 5);
  document.getElementById("countdownNum").textContent = `${countdownLeft}s`;
  logEvent("DEMO", "lb-sys", "Cronômetro acelerado para 5 s.");
}

function cancelAlert() {
  if (countdownInterval) clearInterval(countdownInterval);
  logEvent("CANCELADO", "lb-ok", "Condutor clicou em 'Estou bem'. Falso alarme descartado.");
  resetSim();
}

function buildSamuText() {
  const consent = document.getElementById("lgpdConsent").checked;
  const name = document.getElementById("profName").value || "motociclista não identificado";
  const blood = document.getElementById("profBlood").value || "não informado";
  const allergy = document.getElementById("profAllergy").value || "não informadas";
  let txt = `Atenção, SAMU 192. Alerta automático do sistema RotaSegura. ` +
    `Um motociclista entregador, ${name}, sofreu uma queda e não respondeu ao alerta de verificação. ` +
    `Localização exata do impacto: ${GPS_ADDR}, coordenadas latitude ${GPS_LAT} e longitude ${GPS_LON}. `;
  if (consent) {
    txt += `Ficha médica pré-cadastrada: tipo sanguíneo ${blood}; alergias a medicamentos: ${allergy}.`;
  } else {
    txt += `Envio de ficha médica restrito por preferência LGPD do usuário.`;
  }
  return txt;
}

function speakSamuScript() {
  if (muted || !("speechSynthesis" in window)) return;
  try {
    window.speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(buildSamuText());
    u.lang = "pt-BR"; u.rate = 1.03;
    window.speechSynthesis.speak(u);
  } catch (e) {}
}

function triggerEmergency(reason) {
  if (countdownInterval) clearInterval(countdownInterval);
  setPhonePhase("emergency");

  const consent = document.getElementById("lgpdConsent").checked;
  const name = document.getElementById("profName").value || "Motociclista";
  const blood = document.getElementById("profBlood").value || "Não informado";
  const allergy = document.getElementById("profAllergy").value || "Não informadas";
  const mapsUrl = `https://www.google.com/maps?q=${GPS_LAT},${GPS_LON}`;
  const hora = new Date().toLocaleTimeString("pt-BR");

  const contacts = [
    document.getElementById("profC1").value,
    document.getElementById("profC2").value,
    document.getElementById("profC3").value,
  ].filter(Boolean);

  document.getElementById("subBtnWa").textContent = `💬 Alertas Enviados (${contacts.length})`;
  document.getElementById("contactsDispatched").innerHTML = contacts.map(c => `
    <div class="wa-msg">
      <strong>${c}</strong> <span style="float:right;color:#86efac;">${hora} ✓✓</span><br>
      🚨 Alerta RotaSegura: <strong>${name}</strong> sofreu uma queda de moto e não respondeu à verificação.<br>
      📍 Local: <a href="${mapsUrl}" target="_blank">${GPS_ADDR} (${GPS_LAT}, ${GPS_LON})</a>
    </div>
  `).join("");

  const fichaTxt = consent
    ? `Tipo Sanguíneo <strong>${blood}</strong> • Alergias: <strong>${allergy}</strong>`
    : `<em>Restrita por configuração LGPD do usuário</em>`;

  document.getElementById("samuTranscript").innerHTML =
    `<strong>Ocorrência:</strong> "Um motociclista/entregador (${name}) sofreu uma queda e não respondeu ao alerta de verificação."<br><br>` +
    `<strong>Localização:</strong> ${GPS_ADDR}<br>(${GPS_LAT}, ${GPS_LON})<br><br>` +
    `<strong>Ficha Médica:</strong> ${fichaTxt}`;

  logEvent("CONTATOS", "lb-ok", `${contacts.length} alertas WhatsApp/SMS enviados com link GPS.`);
  logEvent("SAMU 192", "lb-sos", `Chamada automatizada ativa (${reason}) com voz IA.`);

  callSeconds = 0;
  if (callInterval) clearInterval(callInterval);
  callInterval = setInterval(() => {
    callSeconds++;
    document.getElementById("callTimer").textContent =
      `${String(Math.floor(callSeconds / 60)).padStart(2, "0")}:${String(callSeconds % 60).padStart(2, "0")}`;
  }, 1000);

  speakSamuScript();
}

// Atalhos de teclado para navegação fluida na demonstração
document.addEventListener("keydown", (e) => {
  if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) return;
  const k = e.key.toLowerCase();
  if (e.code === "Space") { e.preventDefault(); togglePlay(); }
  else if (k === "r") resetSim();
  else if (k === "1") selectScenario("normal");
  else if (k === "2") selectScenario("fall");
  else if (k === "3") selectScenario("hardneg");
  else if (k === "b") toggleDebounce();
  else if (k === "d") injectDropout();
  else if (k === "f") fastForwardCountdown();
});

refreshProfileSummary();
if (new URLSearchParams(window.location.search).get("preview") === "1") {
  const fallData = REPLAY_DATA[currentKey];
  let peakIdx = 0;
  let bestScore = -1;
  for (let i = 0; i < fallData.t.length; i++) {
    const sc = (fallData.prob[i] || 0) * 100 + (fallData.acc[i] || 0);
    if (sc > bestScore) { bestScore = sc; peakIdx = i; }
  }
  idx = peakIdx;
  stage2Elapsed = 2.5;
  setPhonePhase("verifying");
  document.getElementById("diText").textContent = "⚠️ Estágio 2 Ativo";
  document.getElementById("kpiSt1").textContent = "QUEDA DETECTADA";
  document.getElementById("kpiSt1").style.color = "#ef4444";
  document.getElementById("st2Label").textContent = "Estágio 2: veículo parado (v ≤ 0,8 m/s) — confirmando imobilidade...";
  document.getElementById("st2Pct").textContent = "50%";
  document.getElementById("st2Bar").style.width = "50%";
  document.getElementById("verifTimer").textContent = "Imobilidade: 2,5 s / 5,0 s";
  renderFrame();
  logEvent("SISTEMA", "lb-sys", "Replay em tempo real da sessão Q(1) @ 100 Hz.");
  logEvent("ESTÁGIO 1", "lb-st1", `Impacto detectado: P(Queda) = ${fallData.prob[idx].toFixed(4)} ≥ 0,45 → Estágio 2 acionado.`);
} else {
  renderFrame();
  logEvent("SISTEMA", "lb-sys", "Pronto. Pressione [Espaço] para iniciar ou [1/2/3] para alternar cenários.");
}
</script>
</body>
</html>
"""


def main() -> None:
    raiz = ROOT_DIR
    modelo_path = raiz / "outputs" / "models" / "rotasegura_model_portable.json"
    modelo_json = json.loads(modelo_path.read_text(encoding="utf-8"))
    cfg = Config()

    print("Extraindo replay real de Quedas/Q(1) com modelo portátil JSON...")
    replay_fall = extrair_replay_real(
        pasta_sessao=raiz / "Dataset" / "Quedas" / "Q(1)",
        origem="Quedas",
        modelo_json=modelo_json,
        cfg=cfg,
        t_inicio_corte=0.0,
        duracao_max_s=15.0,
        evento_anotado=(7.608, 9.155),
    )

    print("Extraindo replay real de Normal/N (1) com modelo portátil JSON...")
    replay_normal = extrair_replay_real(
        pasta_sessao=raiz / "Dataset" / "Normal" / "N (1)",
        origem="Normal",
        modelo_json=modelo_json,
        cfg=cfg,
        t_inicio_corte=15.0,
        duracao_max_s=18.0,
        evento_anotado=None,
    )

    print("Gerando cenário Hard Negative (Retirada lenta do suporte 40°)...")
    replay_hn = gerar_replay_hard_negative()

    payload = {"fall": replay_fall, "normal": replay_normal, "hardneg": replay_hn}
    html = HTML_TEMPLATE.replace("__REPLAY_JSON__", json.dumps(payload, ensure_ascii=False))
    docs_dir = raiz / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / ".nojekyll").write_text("", encoding="utf-8")
    out_html = docs_dir / "index.html"
    out_html.write_text(html, encoding="utf-8")

    print(
        f"Protótipo atualizado: {out_html} ({out_html.stat().st_size / 1024:.1f} KB)\n"
        f"  Q(1):    {len(replay_fall['t'])} pts | p_max={max(replay_fall['prob']):.4f} | dGra_max={max(replay_fall['f_dgra']):.1f}°\n"
        f"  N (1):   {len(replay_normal['t'])} pts | p_max={max(replay_normal['prob']):.4f} | dGra_max={max(replay_normal['f_dgra']):.1f}°\n"
        f"  HardNeg: {len(replay_hn['t'])} pts | p_max={max(replay_hn['prob']):.4f}"
    )


if __name__ == "__main__":
    main()
