#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gera gráficos adicionais em alta resolução (300 DPI) prontos para o TCC — RotaSegura.

Lê os artefatos produzidos por `run_experiment.py` em `outputs/` e gera:
  - 04_comparacao_modelos.png
  - 05_estabilidade_folds.png
  - 06_stress_test_vibracao.png
  - 07_importancia_features.png
  - 08_distribuicao_probabilidades_oof.png
  - 09_tradeoff_limiar.png
  - 10_exemplo_temporal_queda.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rotasegura.config import Config
from rotasegura.data_loader import carregar_gravacao
from rotasegura.evaluation import avaliar_predicoes
from rotasegura.preprocessing import extrair_canais_bloco

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "legend.fontsize": 9.5,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

PALETA = ["#1f4e79", "#2e8b57", "#d95f02", "#7570b3", "#e7298a"]


def _familia_feature(nome: str) -> str:
    if nome.startswith("delta_gra_angle") or nome.startswith("gra_rate"):
        return "Gravidade / Inclinação"
    if "spec_" in nome or "band_" in nome:
        return "Espectral (FFT)"
    if "_low__" in nome:
        return "Sub-5 Hz (Anti-vibração)"
    if nome.startswith("jerk_"):
        return "Jerk (Impacto)"
    if nome.startswith("corr__"):
        return "Correlação entre canais"
    return "Aceleração / Giroscópio"


def plot_comparacao_modelos(comp_df: pd.DataFrame, fig_dir: Path) -> Path:
    modelos = comp_df["modelo"].tolist()
    metricas = [
        ("AP_mean", "AP_std", "AP Global"),
        ("AP_so_quedas_mean", "AP_so_quedas_std", "AP (só Quedas)"),
        ("f1_mean", "f1_std", "F1-Score"),
        ("recall_evento_mean", "recall_evento_std", "Recall Evento"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), gridspec_kw={"width_ratios": [3.2, 1.3]})
    x = np.arange(len(metricas))
    largura = 0.24

    for i, m in enumerate(modelos):
        row = comp_df[comp_df["modelo"] == m].iloc[0]
        vals = [float(row[c_m]) for c_m, _, _ in metricas]
        errs = [float(row[c_s]) for _, c_s, _ in metricas]
        pos = x + (i - (len(modelos) - 1) / 2.0) * largura
        bars = ax1.bar(pos, vals, width=largura, yerr=errs, capsize=3, label=m, color=PALETA[i % len(PALETA)], alpha=0.9)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2.0, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, _, lbl in metricas])
    ax1.set_ylim(0.90, 1.015)
    ax1.set_ylabel("Pontuação (média ± DP)")
    ax1.set_title("Desempenho Comparativo (CV Agrupado 5×3)")
    ax1.legend(loc="lower right", frameon=True)

    # Painel direito: FA/h (menor é melhor)
    y_pos = np.arange(len(modelos))
    fa_m = comp_df["FA_por_hora_mean"].to_numpy(float)
    fa_s = comp_df["FA_por_hora_std"].to_numpy(float)
    bars2 = ax2.barh(y_pos, fa_m, xerr=fa_s, capsize=3, color=PALETA[: len(modelos)], alpha=0.9)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(modelos)
    ax2.invert_yaxis()
    ax2.set_xlabel("Falsos Alarmes / hora")
    ax2.set_title("FA/h (menor é melhor)")
    ax2.set_xlim(0, max(fa_m + fa_s) * 1.32 + 0.1)
    for b, v in zip(bars2, fa_m):
        ax2.text(v + 0.04, b.get_y() + b.get_height() / 2.0, f"{v:.2f}", va="center", fontsize=9)

    fig.tight_layout()
    out = fig_dir / "04_comparacao_modelos.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_estabilidade_folds(folds_df: pd.DataFrame, fig_dir: Path) -> Path:
    modelos = folds_df["modelo"].unique().tolist()
    metricas = [("AP", "Average Precision (AP)"), ("f1", "F1-Score"), ("recall_evento", "Recall por Evento")]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4))
    rng = np.random.default_rng(42)

    for ax, (col, titulo) in zip(axes, metricas):
        dados = [folds_df.loc[folds_df["modelo"] == m, col].dropna().to_numpy(float) for m in modelos]
        bp = ax.boxplot(dados, patch_artist=True, widths=0.5, medianprops={"color": "black", "linewidth": 1.6})
        for patch, cor in zip(bp["boxes"], PALETA):
            patch.set_facecolor(cor)
            patch.set_alpha(0.35)
        for idx, vals in enumerate(dados, start=1):
            jitter = rng.uniform(-0.12, 0.12, size=len(vals))
            ax.scatter(np.full_like(vals, idx) + jitter, vals, color=PALETA[(idx - 1) % len(PALETA)], s=26, alpha=0.85, zorder=3)
        ax.set_xticks(range(1, len(modelos) + 1))
        ax.set_xticklabels([m.replace("_", "\n") for m in modelos], fontsize=8.8)
        ax.set_title(titulo)
        ax.set_ylim(max(0.0, float(folds_df[col].min()) - 0.04), 1.015)

    fig.suptitle("Estabilidade Entre Folds (15 Folds = 5 Folds × 3 Sementes)", fontweight="bold", y=1.02)
    fig.tight_layout()
    out = fig_dir / "05_estabilidade_folds.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_stress_test_vibracao(stress_df: pd.DataFrame, fig_dir: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ks = stress_df["k"].to_numpy(float)

    ax1.plot(ks, stress_df["AP"], "o-", lw=2.2, color=PALETA[0], label="AP Global")
    ax1.plot(ks, stress_df["f1"], "s-", lw=2.2, color=PALETA[1], label="F1-Score")
    ax1.plot(ks, stress_df["recall_evento"], "^--", lw=2.2, color=PALETA[2], label="Recall Evento")
    ax1.set_xlabel("Fator de injeção de vibração real (k)")
    ax1.set_ylabel("Pontuação")
    ax1.set_ylim(0.90, 1.01)
    ax1.set_xticks(ks)
    ax1.set_title("Robustez sob Injeção de Vibração Real")
    ax1.legend(loc="lower left", frameon=True)

    ax2.bar(ks.astype(str), stress_df["FA_por_hora"], color=PALETA[0], alpha=0.85, width=0.5)
    ax2.axhline(2.0, color="#c0392b", linestyle="--", lw=1.5, label="Teto alvo (2,0 FA/h)")
    ax2.set_xlabel("Fator de injeção de vibração real (k)")
    ax2.set_ylabel("Falsos Alarmes / hora")
    ax2.set_ylim(0.0, max(2.3, float(stress_df["FA_por_hora"].max()) * 1.3))
    ax2.set_title("Taxa de Falsos Alarmes vs. Vibração")
    ax2.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    out = fig_dir / "06_stress_test_vibracao.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_importancia_features(artefato: Dict, fig_dir: Path, top_n: int = 15) -> Path:
    modelo = artefato["model"]
    feats = list(artefato["features"])
    if not hasattr(modelo, "feature_importances_"):
        raise ValueError("Modelo final não possui `feature_importances_`.")
    imp = np.asarray(modelo.feature_importances_, dtype=float)
    df_imp = pd.DataFrame({"feature": feats, "importancia": imp})
    df_imp["familia"] = df_imp["feature"].apply(_familia_feature)
    df_top = df_imp.sort_values("importancia", ascending=False).head(top_n).iloc[::-1]

    familias_unicas = sorted(df_top["familia"].unique())
    cor_fam = {fam: PALETA[i % len(PALETA)] for i, fam in enumerate(familias_unicas)}

    fig, ax = plt.subplots(figsize=(10.2, 6.2))
    cores = [cor_fam[f] for f in df_top["familia"]]
    bars = ax.barh(df_top["feature"], df_top["importancia"], color=cores, alpha=0.9)
    for b, v in zip(bars, df_top["importancia"]):
        ax.text(v + 0.002, b.get_y() + b.get_height() / 2.0, f"{v:.3f}", va="center", fontsize=8.5)

    handles = [plt.Rectangle((0, 0), 1, 1, color=cor_fam[f], alpha=0.9, label=f) for f in familias_unicas]
    ax.legend(handles=handles, title="Família Física", loc="lower right", frameon=True)
    ax.set_xlabel("Importância Relativa (Gini — Random Forest)")
    ax.set_title(f"Top {top_n} Atributos Mais Relevantes no Modelo Final")
    ax.set_xlim(0.0, float(df_top["importancia"].max()) * 1.16)

    fig.tight_layout()
    out = fig_dir / "07_importancia_features.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_distribuicao_probabilidades(oof_df: pd.DataFrame, thr_consenso: float, fig_dir: Path) -> Path:
    w = oof_df[(~oof_df["excluida"]) & (~oof_df["ambigua"])].copy()
    p_norm = w.loc[w["origem"] == "Normal", "p"].to_numpy(float)
    p_prepos = w.loc[(w["origem"] == "Quedas") & (w["y"] == 0), "p"].to_numpy(float)
    p_ev = w.loc[w["y"] == 1, "p"].to_numpy(float)

    bins = np.linspace(0.0, 1.0, 41)
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.hist(p_norm, bins=bins, alpha=0.55, color=PALETA[0], label=f"Normal (n={len(p_norm)})")
    ax.hist(p_prepos, bins=bins, alpha=0.65, color=PALETA[3], label=f"Quedas Pré/Pós (n={len(p_prepos)})")
    ax.hist(p_ev, bins=bins, alpha=0.75, color=PALETA[2], label=f"Quedas Evento (n={len(p_ev)})")
    ax.axvline(thr_consenso, color="#c0392b", linestyle="--", lw=2.0, label=f"Limiar de consenso ({thr_consenso:.2f})")
    ax.set_yscale("log")
    ax.set_xlabel("Probabilidade calibrada prevista P(Queda)")
    ax.set_ylabel("Número de janelas (escala log)")
    ax.set_title("Separação das Probabilidades Calibradas OOF por Contexto")
    ax.legend(loc="upper center", frameon=True, ncol=2)

    fig.tight_layout()
    out = fig_dir / "08_distribuicao_probabilidades_oof.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_tradeoff_limiar(
    oof_df: pd.DataFrame,
    eventos: Dict[str, List[Tuple[float, float]]],
    cfg: Config,
    thr_consenso: float,
    fig_dir: Path,
) -> Path:
    grade = np.linspace(0.05, 0.95, 37)
    linhas = [avaliar_predicoes(oof_df, eventos, cfg, thr=float(t)) for t in grade]
    df_t = pd.DataFrame(linhas)

    fig, ax1 = plt.subplots(figsize=(9.6, 4.8))
    ax1.plot(df_t["limiar"], df_t["f1"], "o-", ms=3.5, lw=2.0, color=PALETA[0], label="F1-Score")
    ax1.plot(df_t["limiar"], df_t["precisao"], "--", lw=1.8, color=PALETA[1], label="Precisão")
    ax1.plot(df_t["limiar"], df_t["recall_evento"], "^-", ms=3.5, lw=2.0, color=PALETA[2], label="Recall Evento")
    ax1.axvline(thr_consenso, color="black", linestyle=":", lw=1.8, label=f"Limiar consenso ({thr_consenso:.2f})")
    ax1.set_xlabel("Limiar de decisão (threshold)")
    ax1.set_ylabel("Métricas (F1 / Precisão / Recall Evento)")
    ax1.set_ylim(0.80, 1.02)

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(df_t["limiar"], df_t["FA_por_hora"], "s-", ms=3.5, lw=1.8, color="#c0392b", alpha=0.85, label="FA / hora")
    ax2.set_ylabel("Falsos Alarmes / hora", color="#c0392b")
    ax2.tick_params(axis="y", labelcolor="#c0392b")
    ax2.set_ylim(0.0, max(2.5, float(df_t["FA_por_hora"].max()) * 1.15))

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower left", frameon=True, ncol=2)
    ax1.set_title("Análise de Sensibilidade do Limiar de Decisão (OOF)")

    fig.tight_layout()
    out = fig_dir / "09_tradeoff_limiar.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_exemplo_temporal_queda(
    data_dir: Path,
    oof_df: pd.DataFrame,
    eventos: Dict[str, List[Tuple[float, float]]],
    cfg: Config,
    fig_dir: Path,
    sid: str = "Q(1)",
) -> Path:
    pasta = data_dir / "Quedas" / sid
    evs = eventos.get(sid, [])
    g = carregar_gravacao(pasta, "Quedas", cfg, eventos=evs)
    if g is None or not g.blocos:
        raise RuntimeError(f"Não foi possível carregar {sid} para o gráfico temporal.")

    blk = g.blocos[0]
    M, _ = extrair_canais_bloco(blk.acc, blk.gyr, blk.gra, cfg, apenas_invariantes=True)
    t = blk.t
    acc_mag, gyr_mag = M[:, 0], M[:, 1]
    oof_sid = oof_df[oof_df["session_id"] == sid].sort_values("t0")
    t_mid = 0.5 * (oof_sid["t0"].to_numpy(float) + oof_sid["t1"].to_numpy(float))
    p_sid = oof_sid["p"].to_numpy(float)
    thr_sid = float(oof_sid["thr"].median()) if "thr" in oof_sid.columns else 0.45

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10.5, 7.2), sharex=True)

    for ax in (ax1, ax2, ax3):
        for e0, e1 in evs:
            ax.axvspan(e0, e1, color="#e74c3c", alpha=0.18, label="Evento anotado (queda)" if ax is ax1 else None)

    ax1.plot(t, acc_mag, lw=1.3, color=PALETA[0], label="|Aceleração| filtrada (20 Hz)")
    ax1.set_ylabel("m/s²")
    ax1.set_title(f"Estudo de Caso Temporal — Gravação Real `{sid}`")
    ax1.legend(loc="upper right", frameon=True)

    ax2.plot(t, gyr_mag, lw=1.3, color=PALETA[1], label="|Giroscópio| filtrado (20 Hz)")
    ax2.set_ylabel("rad/s")
    ax2.legend(loc="upper right", frameon=True)

    ax3.step(t_mid, p_sid, where="mid", lw=2.2, color=PALETA[2], label="P(Queda) calibrada (OOF)")
    ax3.scatter(t_mid, p_sid, color=PALETA[2], s=32, zorder=4)
    ax3.axhline(thr_sid, color="black", linestyle="--", lw=1.5, label=f"Limiar do fold ({thr_sid:.2f})")
    ax3.set_ylim(-0.05, 1.08)
    ax3.set_ylabel("Probabilidade")
    ax3.set_xlabel("Tempo decorrido (s)")
    ax3.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    out = fig_dir / "10_exemplo_temporal_queda.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_benchmark_embarcado(
    bench_base_df: pd.DataFrame,
    bench_opt_df: pd.DataFrame,
    fig_dir: Path,
) -> Path:
    """Compara o benchmark inicial (sklearn) vs. otimizado (NumPy + motor portátil)."""
    base_stages = bench_base_df.iloc[:-1].reset_index(drop=True)
    opt_stages = bench_opt_df.iloc[:-1].reset_index(drop=True)
    base_tot = bench_base_df.iloc[-1]
    opt_tot = bench_opt_df.iloc[-1]

    stage_labels = [
        "1. Filtragem causal\n+ canais derivados",
        "2. Extração de features\n(29 selecionadas)",
        "3. Inferência RF\n+ calibração Platt",
    ]
    base_ms = base_stages["media_ms"].to_numpy(float)
    base_p95 = base_stages["p95_ms"].to_numpy(float)
    opt_ms = opt_stages["media_ms"].to_numpy(float)
    opt_p95 = opt_stages["p95_ms"].to_numpy(float)

    tot_base_ms = float(base_tot["media_ms"])
    tot_opt_ms = float(opt_tot["media_ms"])
    pct_base = float(base_tot["pct_orcamento_500ms"])
    pct_opt = float(opt_tot["pct_orcamento_500ms"])
    ram_base_kb = float(base_tot["pico_ram_inferencia_kb"])
    ram_opt_kb = float(opt_tot["pico_ram_kb"])
    speedup_tot = tot_base_ms / tot_opt_ms
    ram_factor = ram_base_kb / ram_opt_kb

    def _br(val: float, casas: int = 2) -> str:
        return f"{val:.{casas}f}".replace(".", ",")

    fig = plt.figure(figsize=(13.2, 5.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.85, 1.15], hspace=0.46, wspace=0.28)
    ax_left = fig.add_subplot(gs[:, 0])
    ax_lat = fig.add_subplot(gs[0, 1])
    ax_ram = fig.add_subplot(gs[1, 1])

    # Painel esquerdo: Latência por estágio (Inicial vs. Otimizado)
    y = np.arange(len(stage_labels))
    h = 0.35
    b_init = ax_left.barh(
        y - h / 2,
        base_ms,
        height=h,
        color=PALETA[0],
        alpha=0.92,
        label=f"Pipeline inicial — sklearn ({_br(tot_base_ms)} ms)",
    )
    b_opt = ax_left.barh(
        y + h / 2,
        opt_ms,
        height=h,
        color=PALETA[1],
        alpha=0.92,
        label=f"Pipeline otimizado — NumPy + portátil ({_br(tot_opt_ms)} ms)",
    )

    for b, m, p95 in zip(b_init, base_ms, base_p95):
        ax_left.text(
            m + 0.55,
            b.get_y() + b.get_height() / 2,
            f"{_br(m)} ms (P95: {_br(p95)})",
            va="center",
            ha="left",
            fontsize=8.8,
            color="#1f2d3d",
        )
    for idx, (b, m, p95) in enumerate(zip(b_opt, opt_ms, opt_p95)):
        ganho = base_ms[idx] / m
        sufixo = f"  ({_br(ganho, 1)}×)" if ganho >= 1.5 else ""
        ax_left.text(
            m + 0.55,
            b.get_y() + b.get_height() / 2,
            f"{_br(m)} ms (P95: {_br(p95)}){sufixo}",
            va="center",
            ha="left",
            fontsize=8.8,
            fontweight="bold" if ganho >= 1.5 else "normal",
            color="#1c5c39",
        )

    ax_left.set_yticks(y)
    ax_left.set_yticklabels(stage_labels, fontsize=9.8)
    ax_left.invert_yaxis()
    ax_left.set_xlabel("Tempo médio por janela de 2,0 s (ms — single-thread)")
    ax_left.set_title("Tempo de Execução por Estágio")
    ax_left.set_xlim(0.0, float(base_ms.max()) * 1.62)
    ax_left.legend(loc="upper right", frameon=True, fontsize=8.8)

    # Painel superior direito: Latência Total + % do orçamento de 500 ms
    cats = ["Inicial", "Otimizado"]
    bars_lat = ax_lat.barh(cats, [tot_base_ms, tot_opt_ms], height=0.52, color=[PALETA[0], PALETA[1]], alpha=0.92)
    ax_lat.invert_yaxis()
    ax_lat.set_xlim(0.0, tot_base_ms * 2.05)
    ax_lat.set_xlabel("Latência total por janela (ms)")
    ax_lat.set_title(f"Latência Total ({_br(speedup_tot, 1)}× mais rápido)")
    for b, m, pct in zip(bars_lat, [tot_base_ms, tot_opt_ms], [pct_base, pct_opt]):
        ax_lat.text(
            m + 1.5,
            b.get_y() + b.get_height() / 2,
            f"{_br(m)} ms ({_br(pct)}% de 500 ms)",
            va="center",
            ha="left",
            fontsize=8.8,
            fontweight="bold" if m == tot_opt_ms else "normal",
        )

    # Painel inferior direito: Pico de RAM
    bars_ram = ax_ram.barh(cats, [ram_base_kb, ram_opt_kb], height=0.52, color=[PALETA[0], PALETA[1]], alpha=0.92)
    ax_ram.invert_yaxis()
    ax_ram.set_xlim(0.0, ram_base_kb * 1.42)
    ax_ram.set_xlabel("Pico de RAM na inferência (KB)")
    ax_ram.set_title(f"Uso de Memória ({_br(ram_factor, 1)}× menor)")
    for b, kb in zip(bars_ram, [ram_base_kb, ram_opt_kb]):
        ax_ram.text(
            kb + 14.0,
            b.get_y() + b.get_height() / 2,
            f"{_br(kb, 1)} KB",
            va="center",
            ha="left",
            fontsize=9.0,
            fontweight="bold" if kb == ram_opt_kb else "normal",
        )

    fig.suptitle(
        "Benchmark de Inferência Embarcada — Pipeline Inicial vs. Otimizado (1 thread, janela de 2,0 s)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    out = fig_dir / "13_benchmark_embarcado.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Gera gráficos adicionais em 300 DPI para o TCC — RotaSegura")
    parser.add_argument("--data-dir", type=str, default="Dataset")
    parser.add_argument("--outputs-dir", type=str, default="outputs")
    parser.add_argument("--exemplo-sid", type=str, default="Q(1)")
    args = parser.parse_args()

    out_dir = Path(args.outputs_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    comp_df = pd.read_csv(out_dir / "metrics" / "02_comparacao_modelos.csv")
    folds_df = pd.read_csv(out_dir / "metrics" / "03_metricas_por_fold.csv")
    stress_df = pd.read_csv(out_dir / "metrics" / "07_stress_test_vibracao.csv")
    oof_df = pd.read_csv(out_dir / "predictions" / "predicoes_oof_vencedor.csv")
    ev_df = pd.read_csv(out_dir / "predictions" / "analise_erros_eventos.csv")
    manifesto = json.loads((out_dir / "models" / "manifesto_experimento.json").read_text(encoding="utf-8"))
    artefato = joblib.load(out_dir / "models" / "modelo_final.joblib")
    cfg = artefato.get("config") or Config()

    eventos: Dict[str, List[Tuple[float, float]]] = {}
    for _, r in ev_df.iterrows():
        eventos.setdefault(str(r["session_id"]), []).append((float(r["start_time"]), float(r["end_time"])))

    thr_consenso = float(manifesto["limiar_consenso"])

    gerados = [
        plot_comparacao_modelos(comp_df, fig_dir),
        plot_estabilidade_folds(folds_df, fig_dir),
        plot_stress_test_vibracao(stress_df, fig_dir),
        plot_importancia_features(artefato, fig_dir, top_n=15),
        plot_distribuicao_probabilidades(oof_df, thr_consenso, fig_dir),
        plot_tradeoff_limiar(oof_df, eventos, cfg, thr_consenso, fig_dir),
        plot_exemplo_temporal_queda(Path(args.data_dir), oof_df, eventos, cfg, fig_dir, sid=args.exemplo_sid),
    ]
    bench_base_path = out_dir / "tcc_estudos" / "04_benchmark_embarcado.csv"
    bench_opt_path = out_dir / "tcc_estudos" / "07_benchmark_otimizado.csv"
    if bench_base_path.exists() and bench_opt_path.exists():
        gerados.append(
            plot_benchmark_embarcado(
                pd.read_csv(bench_base_path),
                pd.read_csv(bench_opt_path),
                fig_dir,
            )
        )
    for p in gerados:
        print("Gerado:", p)


if __name__ == "__main__":
    main()
