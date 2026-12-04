"""Alias de compatibilidade para `rotasegura.data_loader` e `rotasegura.annotations`."""

from .annotations import chave_queda, mapear_anotacoes_dataset, resolver_anotacoes_sessao
from .data_loader import (
    BlocoContinuo,
    Gravacao,
    QualidadeSensor,
    carregar_gravacao,
    carregar_todas_gravacoes,
    localizar_dataset,
    resumir_qualidade_gravacoes,
)

__all__ = [
    "BlocoContinuo",
    "QualidadeSensor",
    "Gravacao",
    "chave_queda",
    "localizar_dataset",
    "mapear_anotacoes_dataset",
    "resolver_anotacoes_sessao",
    "carregar_gravacao",
    "carregar_todas_gravacoes",
    "resumir_qualidade_gravacoes",
]
