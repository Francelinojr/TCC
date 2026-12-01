from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class Config:
    # Amostragem e qualidade temporal (Etapa 1)
    fs: float = 100.0
    max_gap_s: float = 0.05          # Gaps > 50 ms quebram a gravação em blocos contínuos
    janela_s: float = 2.0
    passo_s: float = 1.0

    # Filtragem causal (tempo real)
    corte_lp_hz: float = 20.0
    ordem_lp: int = 4
    corte_lp_sub5_hz: float = 5.0    # Solução A: filtro passa-baixa 5 Hz para isolar movimento da queda da vibração
    ordem_lp_sub5: int = 4
    corte_hp_vib_hz: float = 5.0
    ordem_hp_vib: int = 4
    lag_gra: int = 5                 # 50 ms a 100 Hz

    # Solução B: delta_gra_angle com deadzone física para eliminar micro-movimentos na mão
    borda_gra_amostras: int = 20     # 0.2s no início e 0.2s no fim da janela
    deadzone_gra_deg: float = 15.0   # Variações < 15° são zeradas (elimina viés suporte vs mão)

    # Rotulagem e métricas de evento
    sobreposicao_min: float = 0.5
    tol_evento_s: float = 0.5
    margem_fa_s: float = 1.0

    # Seleção anti-viés e desduplicação (Etapa 1 + Solução B: ajustada pós-augment no treino)
    max_auc_contexto: float = 0.75   # Remove features que separam Normal vs Quedas Pré/Pós
    corr_cluster_thr: float = 0.90   # Agrupa features com |r| >= 0.90 e mantém 1 representante

    # Augmentation e balanceamento moderado de contexto (Etapa 2)
    aug_copias: int = 2
    aug_k_min: float = 0.5
    aug_k_max: float = 3.0
    aug_prob_rotacao: float = 1.0
    peso_normal: float = 1.0
    peso_quedas_prepos: float = 2.5
    peso_quedas_evento: float = 4.0

    # Calibração e otimização de limiar no treino (Solução 1 + Solução C: k=0 e k=1 juntos)
    usar_calibracao_e_limiar: bool = True
    n_splits_interno: int = 3
    max_fa_por_hora_alvo: float = 2.0
    k_otimizacao_limiar: float = 1.0

    # Validação cruzada agrupada (Etapa 3)
    n_splits: int = 5
    sementes_cv: Tuple[int, ...] = (0, 1, 2)
    random_state: int = 42
    ks_teste_vibracao: Tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 3.0)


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
