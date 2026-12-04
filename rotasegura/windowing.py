from __future__ import annotations

import logging
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .config import Config

logger = logging.getLogger(__name__)


def calcular_limiar_sobreposicao(
    janela_s: float,
    duracao_evento_s: float,
    sobreposicao_min: float,
    regra: str = "min_duracao",
) -> float:
    """
    Calcula o tempo mínimo (em segundos) de sobreposição entre uma janela e um
    evento anotado para considerá-la positiva (y=1).
    """
    if regra == "min_duracao":
        return sobreposicao_min * min(janela_s, duracao_evento_s)
    if regra == "frac_janela":
        return sobreposicao_min * janela_s
    if regra == "frac_evento":
        return sobreposicao_min * duracao_evento_s
    raise ValueError(f"Regra de sobreposição desconhecida: {regra}")


def rotular_janelas_temporais(
    t0: np.ndarray,
    cfg: Config,
    eventos: Sequence[Tuple[float, float]] = (),
    exclusoes: Sequence[Tuple[float, float]] = (),
    evento: Optional[Tuple[float, float]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Rotula janelas `[t0, t0 + cfg.janela_s]` com base na sobreposição temporal
    com intervalos anotados de queda (`eventos`) e de exclusão (`exclusoes`).

    Regras:
      - Janela que sobrepõe qualquer exclusão (`overlap > 0`) recebe `excluida=True`.
      - Janela que sobrepõe algum evento por `>= limiar` recebe `y=1`.
      - Janela que sobrepõe algum evento por `0 < overlap < limiar` (e não atingiu
        `y=1` em nenhum outro evento) recebe `ambigua=True` e `y=0`.
      - Demais janelas recebem `y=0, ambigua=False`.
    """
    t0 = np.asarray(t0, dtype=float)
    t1 = t0 + cfg.janela_s
    n = len(t0)

    y = np.zeros(n, dtype=int)
    pos_any = np.zeros(n, dtype=bool)
    touch_any = np.zeros(n, dtype=bool)
    exc = np.zeros(n, dtype=bool)

    lista_eventos: List[Tuple[float, float]] = list(eventos)
    if evento is not None and not lista_eventos:
        lista_eventos = [evento]

    for e0, e1 in lista_eventos:
        if not (np.isfinite(e0) and np.isfinite(e1) and e1 > e0):
            continue
        sobre = np.clip(np.minimum(t1, e1) - np.maximum(t0, e0), 0.0, None)
        lim = calcular_limiar_sobreposicao(
            janela_s=cfg.janela_s,
            duracao_evento_s=float(e1 - e0),
            sobreposicao_min=cfg.sobreposicao_min,
            regra=cfg.regra_sobreposicao,
        )
        touch = sobre > 0.0
        pos = touch & (sobre >= lim - 1e-12)
        touch_any |= touch
        pos_any |= pos

    y[pos_any] = 1
    amb = touch_any & (~pos_any)

    for x0, x1 in exclusoes:
        if not (np.isfinite(x0) and np.isfinite(x1) and x1 > x0):
            continue
        exc |= (np.minimum(t1, x1) - np.maximum(t0, x0)) > 0.0

    return y, exc, amb
