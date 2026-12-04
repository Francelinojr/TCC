from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Tuple


@dataclass(frozen=True)
class Config:
    # Amostragem, alinhamento e qualidade temporal
    fs: float = 100.0
    max_gap_s: float = 0.05          # Gaps > 50 ms quebram a gravação em blocos contínuos
    align_tol_s: float = 0.05        # Tolerância máxima de alinhamento entre grade alvo e amostra real
    usar_anti_aliasing: bool = True  # Filtro anti-aliasing antes de downsampling (fs_raw > fs)
    frozen_run_min_amostras: int = 10  # Sinaliza trechos congelados sem apagar linhas da série temporal
    janela_s: float = 2.0
    passo_s: float = 0.5             # Passo de 0,5s: metade da latência (0,51s) e maior recall por evento

    # Filtragem causal (tempo real)
    corte_lp_hz: float = 20.0
    ordem_lp: int = 4
    corte_lp_sub5_hz: float = 5.0    # Filtro passa-baixa 5 Hz para isolar movimento da queda da vibração
    ordem_lp_sub5: int = 4
    corte_hp_vib_hz: float = 5.0
    ordem_hp_vib: int = 4
    lag_gra: int = 5                 # 50 ms a 100 Hz

    # Variação angular da gravidade com deadzone física
    borda_gra_amostras: int = 20     # 0.2s no início e 0.2s no fim da janela
    deadzone_gra_deg: float = 15.0   # Variações < 15° são zeradas (elimina viés suporte vs mão)

    # Rotulagem temporal e métricas de evento
    sobreposicao_min: float = 0.5
    regra_sobreposicao: str = "min_duracao"  # 'min_duracao', 'frac_janela' ou 'frac_evento'
    exigir_anotacao_em_quedas: bool = True   # Nunca rotular gravação Quedas sem anotação como evento ou negativo
    incluir_sinteticos: str = "ignorar"      # 'ignorar' (padrão seguro), 'apenas_treino' ou 'incluir'
    tol_evento_s: float = 0.5
    margem_fa_s: float = 1.0

    # Seleção anti-viés e desduplicação (ajustada exclusivamente no treino de cada fold)
    max_auc_contexto: float = 0.75   # Remove features que separam Normal vs Quedas Pré/Pós
    corr_cluster_thr: float = 0.90   # Agrupa features com |r| >= 0.90 e mantém 1 representante

    # Augmentation (exclusivo do treino) e balanceamento moderado de contexto
    aug_copias: int = 2
    aug_k_min: float = 0.5
    aug_k_max: float = 3.0
    aug_prob_rotacao: float = 1.0
    peso_normal: float = 1.0
    peso_quedas_prepos: float = 2.5
    peso_quedas_evento: float = 4.0

    # Calibração e otimização de limiar no treino (CV interno agrupado, sem vazamento)
    usar_calibracao_e_limiar: bool = True
    calibracao_metodo: str = "platt"  # 'platt', 'isotonic' ou 'none'
    n_splits_interno: int = 3
    max_fa_por_hora_alvo: float = 2.0
    k_otimizacao_limiar: float = 1.0
    ece_n_bins: int = 10

    # Validação cruzada agrupada por sessão
    n_splits: int = 5
    sementes_cv: Tuple[int, ...] = (0, 1, 2)
    random_state: int = 42
    ks_teste_vibracao: Tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 3.0)

    def __post_init__(self) -> None:
        if self.fs <= 0:
            raise ValueError(f"fs deve ser > 0, recebido {self.fs}")
        if self.max_gap_s <= 0:
            raise ValueError(f"max_gap_s deve ser > 0, recebido {self.max_gap_s}")
        if self.align_tol_s <= 0:
            raise ValueError(f"align_tol_s deve ser > 0, recebido {self.align_tol_s}")
        if self.janela_s <= 0 or self.passo_s <= 0:
            raise ValueError("janela_s e passo_s devem ser > 0")
        nyq = self.fs / 2.0
        if not (0 < self.corte_lp_hz < nyq):
            raise ValueError(f"corte_lp_hz ({self.corte_lp_hz}) deve estar em (0, {nyq})")
        if not (0 < self.corte_lp_sub5_hz < nyq):
            raise ValueError(f"corte_lp_sub5_hz ({self.corte_lp_sub5_hz}) deve estar em (0, {nyq})")
        if not (0 < self.corte_hp_vib_hz < nyq):
            raise ValueError(f"corte_hp_vib_hz ({self.corte_hp_vib_hz}) deve estar em (0, {nyq})")
        if not (0 < self.sobreposicao_min <= 1.0):
            raise ValueError(f"sobreposicao_min ({self.sobreposicao_min}) deve estar em (0, 1]")
        if self.regra_sobreposicao not in {"min_duracao", "frac_janela", "frac_evento"}:
            raise ValueError(f"regra_sobreposicao inválida: {self.regra_sobreposicao}")
        if self.incluir_sinteticos not in {"ignorar", "apenas_treino", "incluir"}:
            raise ValueError(f"incluir_sinteticos inválido: {self.incluir_sinteticos}")
        if self.calibracao_metodo not in {"platt", "isotonic", "none"}:
            raise ValueError(f"calibracao_metodo inválido: {self.calibracao_metodo}")
        if self.n_splits < 2:
            raise ValueError(f"n_splits deve ser >= 2, recebido {self.n_splits}")
        if self.n_splits_interno < 2:
            raise ValueError(f"n_splits_interno deve ser >= 2, recebido {self.n_splits_interno}")

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["sementes_cv"] = list(self.sementes_cv)
        d["ks_teste_vibracao"] = list(self.ks_teste_vibracao)
        return d


CANAIS_INVARIANTES = [
    "acc_mag",
    "gyr_mag",
    "jerk_mag",
    "gra_rate",
    "acc_mag_low",
    "gyr_mag_low",
    "jerk_mag_low",
]

CANAIS_ESPECTRAIS = [
    "acc_mag",
    "gyr_mag",
]

CANAIS_COMPLETOS = [
    "acc_x", "acc_y", "acc_z", "acc_mag",
    "gyr_x", "gyr_y", "gyr_z", "gyr_mag",
    "gra_x", "gra_y", "gra_z",
    "ori_roll", "ori_pitch",
    "jerk_mag", "gra_rate",
    "acc_mag_low", "gyr_mag_low", "jerk_mag_low",
]

PARES_CORR_INVARIANTES = [
    ("acc_mag", "gyr_mag"),
    ("acc_mag_low", "gyr_mag_low"),
]

PARES_CORR_COMPLETOS = [
    ("acc_x", "acc_y"), ("acc_x", "acc_z"), ("acc_y", "acc_z"),
    ("gyr_x", "gyr_y"), ("gyr_x", "gyr_z"), ("gyr_y", "gyr_z"),
    ("gra_x", "gra_y"), ("gra_x", "gra_z"), ("gra_y", "gra_z"),
    ("ori_roll", "ori_pitch"), ("acc_mag", "gyr_mag"),
    ("acc_mag_low", "gyr_mag_low"),
]
