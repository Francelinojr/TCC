"""Componentes modulares do projeto RotaSegura."""

from .annotations import chave_queda, mapear_anotacoes_dataset, resolver_anotacoes_sessao
from .config import Config
from .data_loader import (
    BlocoContinuo,
    Gravacao,
    QualidadeSensor,
    carregar_gravacao,
    carregar_todas_gravacoes,
    localizar_dataset,
    resumir_qualidade_gravacoes,
)
from .evaluation import (
    analisar_erros_oof,
    aplicar_debounce_temporal,
    avaliar_predicoes,
    avaliar_predicoes_com_debounce,
    calcular_ece,
    calcular_matriz_confusao,
    gerar_figuras_avaliacao,
    score_composto,
)
from .export_embedded import exportar_modelo_embarcado, extrair_modelo_portatil, predict_proba_portatil
from .realtime import DetectorTempoReal, ResultadoJanelaTempoReal
from .windowing import rotular_janelas_temporais

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "Config",
    "BlocoContinuo",
    "Gravacao",
    "QualidadeSensor",
    "chave_queda",
    "carregar_gravacao",
    "carregar_todas_gravacoes",
    "localizar_dataset",
    "mapear_anotacoes_dataset",
    "resolver_anotacoes_sessao",
    "resumir_qualidade_gravacoes",
    "rotular_janelas_temporais",
    "avaliar_predicoes",
    "avaliar_predicoes_com_debounce",
    "aplicar_debounce_temporal",
    "analisar_erros_oof",
    "calcular_ece",
    "calcular_matriz_confusao",
    "gerar_figuras_avaliacao",
    "score_composto",
    "exportar_modelo_embarcado",
    "extrair_modelo_portatil",
    "predict_proba_portatil",
    "DetectorTempoReal",
    "ResultadoJanelaTempoReal",
]
