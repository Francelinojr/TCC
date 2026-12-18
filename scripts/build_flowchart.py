#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gera o Fluxograma Metodológico do Pipeline RotaSegura (300 DPI)
para a Seção 3.1 (Natureza e desenho da pesquisa) do TCC.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def _stage_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    badge: str,
    title: str,
    lines: list[str],
    fc: str,
    ec: str,
    badge_fc: str,
    title_color: str = "#122B40",
    lw: float = 1.8,
) -> None:
    """Desenha um cartão de etapa com pílula de identificação, título e tópicos."""
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.004,rounding_size=0.016",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=2,
    )
    ax.add_patch(patch)

    # Pílula de identificação da etapa (canto superior esquerdo)
    pill_w = 0.082
    pill_h = 0.030
    pill_x = x + 0.014
    pill_y = y + h - 0.042
    pill = FancyBboxPatch(
        (pill_x, pill_y),
        pill_w,
        pill_h,
        boxstyle="round,pad=0.002,rounding_size=0.010",
        facecolor=badge_fc,
        edgecolor="none",
        zorder=3,
    )
    ax.add_patch(pill)
    ax.text(
        pill_x + pill_w / 2,
        pill_y + pill_h / 2,
        badge,
        ha="center",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color="#FFFFFF",
        zorder=4,
    )

    # Título da etapa alinhado ao cartão
    ax.text(
        x + 0.014,
        y + h - 0.060,
        title,
        ha="left",
        va="top",
        fontsize=10.6,
        fontweight="bold",
        color=title_color,
        zorder=3,
    )

    # Linha divisória sutil abaixo do título
    ax.plot(
        [x + 0.014, x + w - 0.014],
        [y + h - 0.095, y + h - 0.095],
        color=ec,
        linewidth=0.8,
        alpha=0.45,
        zorder=3,
    )

    # Lista de itens técnicos
    body = "\n".join(lines)
    ax.text(
        x + 0.015,
        y + h - 0.109,
        body,
        ha="left",
        va="top",
        fontsize=8.6,
        color="#1E293B",
        linespacing=1.42,
        zorder=3,
    )


def _arrow(
    ax,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = "#334155",
    lw: float = 1.9,
    ls: str = "-",
) -> None:
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=6.0,head_width=3.6",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=5,
    )
    ax.add_patch(arr)


def gerar_fluxograma(out_path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(15.0, 9.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#F8FAFC")

    # Cabeçalho principal
    ax.text(
        0.5,
        0.968,
        "Fluxograma Metodológico do Pipeline RotaSegura",
        ha="center",
        va="top",
        fontsize=17.0,
        fontweight="bold",
        color="#122B40",
    )
    ax.text(
        0.5,
        0.931,
        "Desenho experimental ponta a ponta — da coleta de sensores inerciais à inferência embarcada e geração de artefatos reprodutíveis",
        ha="center",
        va="top",
        fontsize=10.2,
        color="#475569",
    )

    # Faixa sutil de agrupamento — Fase 1 (Preparação e Representação)
    band1 = FancyBboxPatch(
        (0.018, 0.556),
        0.964,
        0.338,
        boxstyle="round,pad=0.004,rounding_size=0.018",
        facecolor="#EFF6FF",
        edgecolor="#BFDBFE",
        linewidth=1.1,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(band1)
    ax.text(
        0.50,
        0.884,
        "FASE 1 — AQUISIÇÃO, PRÉ-PROCESSAMENTO E REPRESENTAÇÃO DOS SINAIS",
        ha="center",
        va="top",
        fontsize=8.4,
        fontweight="bold",
        color="#1D4ED8",
        zorder=2,
    )

    # Faixa sutil de agrupamento — Fase 2 (Modelagem, Validação e Operação)
    band2 = FancyBboxPatch(
        (0.018, 0.174),
        0.964,
        0.326,
        boxstyle="round,pad=0.004,rounding_size=0.018",
        facecolor="#ECFDF5",
        edgecolor="#A7F3D0",
        linewidth=1.1,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(band2)
    ax.text(
        0.50,
        0.490,
        "FASE 2 — MODELAGEM, AUDITORIA EXPERIMENTAL E OPERAÇÃO EM TEMPO REAL",
        ha="center",
        va="top",
        fontsize=8.4,
        fontweight="bold",
        color="#047857",
        zorder=2,
    )

    # =========================================================================
    # LINHA 1: ETAPAS (a), (b) e (c)
    # =========================================================================
    w = 0.29
    h1 = 0.278
    y1 = 0.574

    _stage_box(
        ax,
        x=0.03,
        y=y1,
        w=w,
        h=h1,
        badge="ETAPA A",
        title="Coleta e Auditoria dos Dados",
        lines=[
            "• 110 gravações reais (28 normais + 82 quedas)",
            "• + gravações sintéticas e cross-device",
            "• Sensores: Acc, Gyro e Gravidade",
            "• Auditoria de integridade e rótulos",
            "• Unidade primária: gravação (session_id)",
        ],
        fc="#FFFFFF",
        ec="#2563EB",
        badge_fc="#1D4ED8",
    )

    _stage_box(
        ax,
        x=0.355,
        y=y1,
        w=w,
        h=h1,
        badge="ETAPA B",
        title="Pré-processamento Temporal",
        lines=[
            "• Alinhamento por tolerância temporal",
            "• Segmentação de lacunas (gaps > 50 ms)",
            "• Reamostragem 100 Hz (anti-aliasing)",
            "• Filtro Butterworth causal (20 Hz)",
            "• Janelas de 2,0 s (passo 1,0 s e 0,5 s)",
        ],
        fc="#FFFFFF",
        ec="#2563EB",
        badge_fc="#1D4ED8",
    )

    _stage_box(
        ax,
        x=0.68,
        y=y1,
        w=w,
        h=h1,
        badge="ETAPA C",
        title="Extração de Atributos",
        lines=[
            "• Magnitudes vetoriais e estatísticas",
            "• Energia espectral e jerk sub-5 Hz",
            "• Variação angular (delta_gra_angle)",
            "• Atributos invariantes à orientação",
            "• Unidade de classificação: janela",
        ],
        fc="#FFFFFF",
        ec="#2563EB",
        badge_fc="#1D4ED8",
    )

    # Setas horizontais Linha 1
    _arrow(ax, 0.324, y1 + h1 / 2, 0.351, y1 + h1 / 2, color="#1D4ED8")
    _arrow(ax, 0.649, y1 + h1 / 2, 0.676, y1 + h1 / 2, color="#1D4ED8")

    # =========================================================================
    # LINHA 2: ETAPAS (d), (e) e (f)
    # =========================================================================
    h2 = 0.272
    y2 = 0.190

    _stage_box(
        ax,
        x=0.03,
        y=y2,
        w=w,
        h=h2,
        badge="ETAPA D",
        title="Treinamento e Validação Agrupada",
        lines=[
            "• StratifiedGroupKFold (5 folds × 3 sementes)",
            "• Seleção anti-viés e vibração só no treino",
            "• LogReg_L2, RF_Rasa e HistGB_Reg",
            "• Calibração de Platt (probabilidades)",
            "• Limiar ajustado internamente (OOF)",
        ],
        fc="#FFFFFF",
        ec="#059669",
        badge_fc="#047857",
    )

    _stage_box(
        ax,
        x=0.355,
        y=y2,
        w=w,
        h=h2,
        badge="ETAPA E",
        title="Robustez e Validação Externa",
        lines=[
            "• Ablação de etapas e sensores",
            "• Auditoria de contexto e orientação",
            "• Injeção de vibração real (k = 0 a 3)",
            "• Holdout 80/20, cross-device e hard neg.",
            "• Sintéticos isolados e análise de dropouts",
        ],
        fc="#FFFFFF",
        ec="#059669",
        badge_fc="#047857",
    )

    _stage_box(
        ax,
        x=0.68,
        y=y2,
        w=w,
        h=h2,
        badge="ETAPA F",
        title="Inferência em Tempo Real",
        lines=[
            "• Motor causal em streaming (watchdog)",
            "• Debounce (1× / 2×) + Estágio 2 (GPS)",
            "• Contagem cancelável de segurança",
            "• Benchmark embarcado (latência e RAM)",
            "• Exportação: .joblib, JSON, Kotlin e C99",
        ],
        fc="#FFFFFF",
        ec="#0F766E",
        badge_fc="#0F766E",
    )

    # Setas horizontais Linha 2
    _arrow(ax, 0.324, y2 + h2 / 2, 0.351, y2 + h2 / 2, color="#047857")
    _arrow(ax, 0.649, y2 + h2 / 2, 0.676, y2 + h2 / 2, color="#047857")

    # =========================================================================
    # CONECTOR INTER-LINHAS: (c) -> (d) passando limpo pelo corredor central
    # =========================================================================
    c_mid_x = 0.68 + w / 2       # 0.825
    d_mid_x = 0.03 + w / 2       # 0.175
    corridor_y = 0.527

    ax.plot(
        [c_mid_x, c_mid_x, d_mid_x],
        [y1 - 0.004, corridor_y, corridor_y],
        color="#334155",
        linewidth=1.9,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=5,
    )
    _arrow(ax, d_mid_x, corridor_y, d_mid_x, y2 + h2 + 0.004, color="#334155", lw=1.9)

    # Etiqueta discreta no corredor central indicando a transição
    ax.text(
        0.50,
        corridor_y,
        "  Matriz de atributos e rótulos por janela (sem vazamento entre gravações)  ",
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="#334155",
        bbox=dict(
            boxstyle="round,pad=0.25",
            facecolor="#F8FAFC",
            edgecolor="#CBD5E1",
            linewidth=1.0,
        ),
        zorder=6,
    )

    # =========================================================================
    # BARRA INFERIOR: REPRODUTIBILIDADE E ARTEFATOS GERADOS
    # =========================================================================
    bar_x, bar_y, bar_w, bar_h = 0.03, 0.035, 0.94, 0.112
    bar = FancyBboxPatch(
        (bar_x, bar_y),
        bar_w,
        bar_h,
        boxstyle="round,pad=0.004,rounding_size=0.014",
        facecolor="#1E293B",
        edgecolor="#0F172A",
        linewidth=1.5,
        zorder=2,
    )
    ax.add_patch(bar)

    ax.text(
        0.50,
        bar_y + bar_h - 0.022,
        "Infraestrutura de Reprodutibilidade e Artefatos  (Pacote Python Modular  •  Testes Automatizados  •  random_state = 42)",
        ha="center",
        va="top",
        fontsize=10.0,
        fontweight="bold",
        color="#F8FAFC",
        zorder=3,
    )
    ax.text(
        0.50,
        bar_y + 0.038,
        "Saídas geradas automaticamente: tabelas CSV de métricas   |   inventário de qualidade   |   manifesto JSON   |   figuras 300 DPI   |   modelo (.joblib)   |   portáveis JSON, Kotlin e C99",
        ha="center",
        va="center",
        fontsize=8.5,
        color="#CBD5E1",
        zorder=3,
    )

    # Conectores tracejados ligando as etapas da Fase 2 à barra de artefatos
    for cx in (0.175, 0.500, 0.825):
        _arrow(ax, cx, y2 - 0.004, cx, bar_y + bar_h + 0.004, color="#64748B", lw=1.3, ls="--")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    destino = ROOT_DIR / "outputs" / "figures" / "16_fluxograma_metodologico_rotasegura.png"
    caminho = gerar_fluxograma(destino)
    print(f"Fluxograma salvo com sucesso em: {caminho.resolve()}")
