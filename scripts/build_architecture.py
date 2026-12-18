#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gera o diagrama visual da Arquitetura Completa de Módulos do RotaSegura (300 DPI),
separando claramente o Módulo 1 (Implementado e Validado no TCC) dos Módulos 2 a 5
(Visão de Produto / Continuidade para Trabalhos Futuros).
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


def _box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    lines: list[str],
    fc: str,
    ec: str,
    title_color: str = "#122B40",
    lw: float = 1.6,
    ls: str = "-",
    title_size: float = 9.5,
    body_size: float = 7.9,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.004,rounding_size=0.015",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=2,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h - 0.022,
        title,
        ha="center",
        va="top",
        fontsize=title_size,
        fontweight="bold",
        color=title_color,
        zorder=3,
    )
    if lines:
        body = "\n".join(lines)
        ax.text(
            x + w / 2,
            y + h - 0.060,
            body,
            ha="center",
            va="top",
            fontsize=body_size,
            color="#334155",
            linespacing=1.28,
            zorder=3,
        )


def _arrow(ax, x1: float, y1: float, x2: float, y2: float, color: str = "#475569", ls: str = "-") -> None:
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=color,
        linewidth=1.5,
        linestyle=ls,
        zorder=4,
    )
    ax.add_patch(arr)


def gerar_diagrama_arquitetura(out_path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(15.0, 8.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#F8FAFC")

    # Título principal
    ax.text(
        0.5,
        0.968,
        "Arquitetura Modular do Ecossistema RotaSegura",
        ha="center",
        va="top",
        fontsize=16.5,
        fontweight="bold",
        color="#122B40",
    )
    ax.text(
        0.5,
        0.933,
        "Fronteira entre o Núcleo Implementado e Validado neste TCC (Módulo 1) e os Módulos de Continuidade / Visão de Produto (Módulos 2 a 5)",
        ha="center",
        va="top",
        fontsize=10.2,
        color="#475569",
    )

    # =========================================================================
    # BLOCO SUPERIOR: MÓDULO 1 — IMPLEMENTADO E VALIDADO NO TCC (SÓLIDO VERDE)
    # =========================================================================
    m1_container = FancyBboxPatch(
        (0.02, 0.550),
        0.96,
        0.355,
        boxstyle="round,pad=0.006,rounding_size=0.016",
        facecolor="#ECFDF5",
        edgecolor="#2E8B57",
        linewidth=2.3,
        zorder=1,
    )
    ax.add_patch(m1_container)

    # Badge Módulo 1
    badge1 = FancyBboxPatch(
        (0.034, 0.858),
        0.395,
        0.036,
        boxstyle="round,pad=0.003,rounding_size=0.010",
        facecolor="#2E8B57",
        edgecolor="#2E8B57",
        zorder=3,
    )
    ax.add_patch(badge1)
    ax.text(
        0.2315,
        0.876,
        "MÓDULO 1 — NÚCLEO IMPLEMENTADO E VALIDADO NO TCC",
        ha="center",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color="white",
        zorder=4,
    )
    ax.text(
        0.966,
        0.876,
        "98,78% Recall Evento (0,5 s)  |  8,85 ms  |  118,8 KB RAM  |  9/9 testes unitários",
        ha="right",
        va="center",
        fontsize=8.5,
        fontweight="bold",
        color="#1C5C39",
        zorder=4,
    )

    # 5 submódulos do Módulo 1 (da esquerda para a direita)
    y_sub = 0.576
    h_sub = 0.260
    w_sub = 0.166
    xs = [0.036, 0.226, 0.416, 0.606, 0.796]

    _box(
        ax, xs[0], y_sub, w_sub, h_sub,
        "1A. Ingestão & Auditoria",
        [
            "annotations.py / data_loader.py",
            "• Acc, Gyr, Gravity (100 Hz)",
            "• Anti-gap (> 50 ms)",
            "• Anti-aliasing (resample_poly)",
            "• Watchdog dropout (> 100 ms)",
        ],
        fc="#FFFFFF", ec="#1F4E79", title_color="#1F4E79", title_size=9.2, body_size=7.6,
    )
    _box(
        ax, xs[1], y_sub, w_sub, h_sub,
        "1B. Pré-Processamento",
        [
            "preprocessing.py / features.py",
            "• Butterworth causal 20/5 Hz",
            "• 7 canais invariantes à rotação",
            "• delta_gra_angle (deadzone 15°)",
            "• Extrator NumPy (3,24 ms)",
        ],
        fc="#FFFFFF", ec="#1F4E79", title_color="#1F4E79", title_size=9.2, body_size=7.6,
    )
    _box(
        ax, xs[2], y_sub, w_sub, h_sub,
        "1C. Treino & Seleção",
        [
            "selection.py / augmentation.py",
            "• StratifiedGroupKFold (5×3)",
            "• Anti-viés (AUC_ctx ≤ 0,75)",
            "• 98 → 29 atributos consenso",
            "• Injeção de vibração no treino",
        ],
        fc="#FFFFFF", ec="#1F4E79", title_color="#1F4E79", title_size=9.2, body_size=7.6,
    )
    _box(
        ax, xs[3], y_sub, w_sub, h_sub,
        "1D. Classificador (Est. 1)",
        [
            "modeling.py / evaluation.py",
            "• RF_Rasa_Regularizada (200 árv.)",
            "• Calibração Platt (ECE=0,0003)",
            "• Limiar interno (0,45) + deb.",
            "• Inferência portátil (1,31 ms)",
        ],
        fc="#FFFFFF", ec="#1F4E79", title_color="#1F4E79", title_size=9.2, body_size=7.6,
    )
    _box(
        ax, xs[4], y_sub, w_sub, h_sub,
        "1E. Motor RT & Export.",
        [
            "realtime.py / export_embedded.py",
            "• Estágio 2: GPS (v ≤ 0,8 m/s)",
            "  + imobilidade pós-queda 5 s",
            "• Exportação sem sklearn:",
            "  Kotlin (.kt) | C99 (.h) | JSON",
        ],
        fc="#FFFFFF", ec="#2E8B57", title_color="#1C5C39", title_size=9.2, body_size=7.6,
    )

    for i in range(4):
        _arrow(ax, xs[i] + w_sub + 0.005, y_sub + h_sub / 2, xs[i + 1] - 0.005, y_sub + h_sub / 2, color="#1F4E79")

    # =========================================================================
    # BLOCO INFERIOR: MÓDULOS 2 A 5 — VISÃO DE PRODUTO / TRABALHOS FUTUROS
    # =========================================================================
    m2_container = FancyBboxPatch(
        (0.02, 0.055),
        0.96,
        0.400,
        boxstyle="round,pad=0.006,rounding_size=0.016",
        facecolor="#FFF7ED",
        edgecolor="#D95F02",
        linewidth=2.0,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(m2_container)

    badge2 = FancyBboxPatch(
        (0.034, 0.408),
        0.425,
        0.036,
        boxstyle="round,pad=0.003,rounding_size=0.010",
        facecolor="#D95F02",
        edgecolor="#D95F02",
        zorder=3,
    )
    ax.add_patch(badge2)
    ax.text(
        0.2465,
        0.426,
        "MÓDULOS 2 A 5 — VISÃO DE PRODUTO / TRABALHOS FUTUROS",
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color="white",
        zorder=4,
    )
    ax.text(
        0.966,
        0.426,
        "Simulados em protótipo interativo HTML — integração em campo para próximos TCCs",
        ha="right",
        va="center",
        fontsize=8.3,
        fontstyle="italic",
        color="#9A3412",
        zorder=4,
    )

    # 4 Módulos Futuros lado a lado
    y_fut = 0.080
    h_fut = 0.305
    w_fut = 0.214
    xf = [0.036, 0.274, 0.512, 0.750]

    _box(
        ax, xf[0], y_fut, w_fut, h_fut,
        "Módulo 2 — App Android & UX",
        [
            "(Continuidade — Engenharia Mobile)",
            "• ForegroundService (SensorManager)",
            "• Integração RotaSeguraFallDetector.kt",
            "• Alerta sonoro + cronômetro 60 s",
            "• Botões: 'Estou bem' / 'Preciso ajuda'",
            "• Avaliação de bateria e usabilidade",
        ],
        fc="#FFFFFF", ec="#D95F02", title_color="#9A3412", ls="--", title_size=9.2, body_size=7.7,
    )
    _box(
        ax, xf[1], y_fut, w_fut, h_fut,
        "Módulo 3 — Perfil, Ficha & LGPD",
        [
            "(Continuidade — Segurança & Dados)",
            "• Cadastro local criptografado",
            "• Tipo sanguíneo, alergias e meds.",
            "• Lista de contatos de confiança",
            "• Consentimento explícito (LGPD)",
            "• Retenção mínima e anonimização",
        ],
        fc="#FFFFFF", ec="#D95F02", title_color="#9A3412", ls="--", title_size=9.2, body_size=7.7,
    )
    _box(
        ax, xf[2], y_fut, w_fut, h_fut,
        "Módulo 4 — Contatos & SAMU 192",
        [
            "(Continuidade — Integração & Voz)",
            "• Disparo automático WhatsApp/SMS",
            "• Link com coordenadas GPS exatas",
            "• Chamada automatizada SAMU 192",
            "• Síntese de voz com ocorrência,",
            "  localização e ficha médica",
        ],
        fc="#FFFFFF", ec="#D95F02", title_color="#9A3412", ls="--", title_size=9.2, body_size=7.7,
    )
    _box(
        ax, xf[3], y_fut, w_fut, h_fut,
        "Módulo 5 — Campo & MLOps",
        [
            "(Continuidade — Ciência de Dados)",
            "• Coleta com múltiplos condutores",
            "  e motos (LORO / LODO completos)",
            "• Base de hard negatives reais",
            "• Comparação 1D-CNN / TCN (INT8)",
            "• Monitoramento de drift em campo",
        ],
        fc="#FFFFFF", ec="#D95F02", title_color="#9A3412", ls="--", title_size=9.2, body_size=7.7,
    )

    # Corredor limpo entre Módulo 1 (y=0.550) e Módulos 2-5 (y=0.455)
    y_conn = 0.502
    _arrow(ax, xs[4] + w_sub / 2, y_sub - 0.004, xs[4] + w_sub / 2, y_conn, color="#2E8B57", ls="-")
    ax.plot([xf[0] + w_fut / 2, xs[4] + w_sub / 2], [y_conn, y_conn], color="#2E8B57", lw=1.6, ls="--", zorder=3)
    _arrow(ax, xf[0] + w_fut / 2, y_conn, xf[0] + w_fut / 2, y_fut + h_fut + 0.006, color="#2E8B57", ls="--")
    ax.text(
        0.50,
        y_conn + 0.009,
        "Interface de integração entregue pelo TCC: RotaSeguraFallDetector.kt  |  rotasegura_model.h  |  rotasegura_model_portable.json",
        ha="center",
        va="bottom",
        fontsize=8.3,
        fontweight="bold",
        color="#1C5C39",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="none"),
        zorder=5,
    )

    # Setas entre Módulos 2 -> 3 -> 4 -> 5
    _arrow(ax, xf[0] + w_fut + 0.005, y_fut + h_fut / 2, xf[1] - 0.005, y_fut + h_fut / 2, color="#D95F02", ls="--")
    _arrow(ax, xf[1] + w_fut + 0.005, y_fut + h_fut / 2, xf[2] - 0.005, y_fut + h_fut / 2, color="#D95F02", ls="--")
    _arrow(ax, xf[2] + w_fut + 0.005, y_fut + h_fut / 2, xf[3] - 0.005, y_fut + h_fut / 2, color="#D95F02", ls="--")

    # Rodapé legenda
    ax.text(
        0.02,
        0.018,
        "Legenda:  [Linha contínua verde] = Implementado, testado e validado neste TCC     |     [Linha tracejada laranja] = Arquitetura especificada para evolução em trabalhos futuros / outros TCCs",
        ha="left",
        va="center",
        fontsize=8.4,
        color="#475569",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p = gerar_diagrama_arquitetura(ROOT_DIR / "outputs" / "figures" / "15_arquitetura_modulos_rotasegura.png")
    print("Diagrama gerado:", p)
