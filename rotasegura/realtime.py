from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from .config import CANAIS_INVARIANTES, Config
from .export_embedded import extrair_modelo_portatil, predict_proba_portatil
from .features import extrair_features_selecionadas_janela
from .preprocessing import extrair_canais_bloco


@dataclass
class ResultadoJanelaTempoReal:
    t_inicio: float
    t_fim: float
    status: str                           # 'OK', 'SENSOR_DROPOUT', 'PRE_ALERTA_IMU', 'EMERGENCIA_CONFIRMADA'
    probabilidade: float
    alerta_imu: bool
    gap_detectado_s: float = 0.0
    n_consecutivas: int = 0
    detalhe: str = ""


@dataclass
class EstadoConfirmacaoGPS:
    ativo: bool = False
    t_disparo_imu: float = float("nan")
    tempo_imovel_s: float = 0.0
    confirmado: bool = False
    cancelado_usuario: bool = False


class DetectorTempoReal:
    """
    Motor de inferência em tempo real do RotaSegura:
      - Watchdog de dropout: detecta lacunas `dt > watchdog_gap_s` (padrão 100 ms) e
        sinaliza `SENSOR_DROPOUT` em vez de concluir silenciosamente ausência de queda.
      - Extração otimizada: calcula exclusivamente as features selecionadas (NumPy puro).
      - Estágio 1 (IMU): probabilidade calibrada + debounce + histerese opcional.
      - Estágio 2 (App/GPS): confirmação por parada no GPS (`v <= v_parado_ms`) e
        imobilidade pós-queda por `duracao_confirmacao_s` (cancelável pelo piloto).
    """

    def __init__(
        self,
        artefato_ou_json: Dict[str, Any],
        cfg: Optional[Config] = None,
        watchdog_gap_s: float = 0.10,
        min_consecutivas: int = 1,
        thr_histerese_baixo: Optional[float] = None,
        v_parado_ms: float = 0.8,
        std_imobilidade_ms2: float = 0.6,
        duracao_confirmacao_s: float = 5.0,
    ):
        if artefato_ou_json.get("format") == "rotasegura_rf_platt_v1":
            self.modelo_json = artefato_ou_json
            self.cfg = cfg or Config()
        else:
            self.modelo_json = extrair_modelo_portatil(artefato_ou_json)
            self.cfg = cfg or artefato_ou_json.get("config") or Config()

        self.features: List[str] = list(self.modelo_json["features"])
        self.threshold: float = float(self.modelo_json["decision_threshold"])
        self.watchdog_gap_s = float(watchdog_gap_s)
        self.min_consecutivas = int(min_consecutivas)
        self.thr_histerese_baixo = thr_histerese_baixo
        self.v_parado_ms = float(v_parado_ms)
        self.std_imobilidade_ms2 = float(std_imobilidade_ms2)
        self.duracao_confirmacao_s = float(duracao_confirmacao_s)

        self._run_consecutivas: int = 0
        self._histerese_ativa: bool = False
        self.estado_gps = EstadoConfirmacaoGPS()
        self.historico_dropouts: List[Dict[str, float]] = []

    def reset(self) -> None:
        self._run_consecutivas = 0
        self._histerese_ativa = False
        self.estado_gps = EstadoConfirmacaoGPS()
        self.historico_dropouts.clear()

    def cancelar_alerta_usuario(self) -> None:
        """Permite ao motociclista cancelar a contagem regressiva do Estágio 2 no app."""
        self.estado_gps.cancelado_usuario = True
        self.estado_gps.ativo = False
        self.estado_gps.confirmado = False

    def avaliar_janela(
        self,
        t: np.ndarray,
        acc: np.ndarray,
        gyr: np.ndarray,
        gra: np.ndarray,
        velocidade_gps_ms: Optional[float] = None,
    ) -> ResultadoJanelaTempoReal:
        """
        Avalia uma janela de 2,0s (200 amostras @ 100 Hz) com verificação de watchdog,
        extração rápida das features selecionadas, inferência portátil e debounce.
        """
        t = np.asarray(t, dtype=float)
        t_ini, t_fim = float(t[0]), float(t[-1])

        # 1. Watchdog de saúde do sensor (detecta dropout / lacuna temporal)
        if len(t) >= 2:
            max_dt = float(np.max(np.diff(t)))
            if max_dt > self.watchdog_gap_s:
                self._run_consecutivas = 0
                self._histerese_ativa = False
                self.historico_dropouts.append({"t_ini": t_ini, "t_fim": t_fim, "max_dt_s": max_dt})
                return ResultadoJanelaTempoReal(
                    t_inicio=t_ini,
                    t_fim=t_fim,
                    status="SENSOR_DROPOUT",
                    probabilidade=float("nan"),
                    alerta_imu=False,
                    gap_detectado_s=max_dt,
                    n_consecutivas=0,
                    detalhe=f"Lacuna de sensor detectada ({max_dt*1000:.1f} ms > {self.watchdog_gap_s*1000:.0f} ms); janela não confiável.",
                )

        # 2. Filtragem causal + extração otimizada apenas das features selecionadas
        M, u_gra = extrair_canais_bloco(acc, gyr, gra, self.cfg, apenas_invariantes=True)
        x_vec = extrair_features_selecionadas_janela(
            M, u_gra, self.features, self.cfg, canais=CANAIS_INVARIANTES
        )

        # 3. Inferência portátil (sem scikit-learn)
        prob = predict_proba_portatil(self.modelo_json, x_vec)

        # 4. Histerese + debounce
        lim_baixo = (
            self.threshold
            if self.thr_histerese_baixo is None
            else min(self.threshold, float(self.thr_histerese_baixo))
        )
        if not self._histerese_ativa:
            if prob >= self.threshold:
                self._histerese_ativa = True
        else:
            if prob < lim_baixo:
                self._histerese_ativa = False

        if self._histerese_ativa:
            self._run_consecutivas += 1
        else:
            self._run_consecutivas = 0

        alerta_imu = self._run_consecutivas >= self.min_consecutivas
        status = "PRE_ALERTA_IMU" if alerta_imu else "OK"

        # 5. Estágio 2 opcional: confirmação por GPS + imobilidade pós-queda
        if alerta_imu and not self.estado_gps.ativo and not self.estado_gps.cancelado_usuario:
            self.estado_gps = EstadoConfirmacaoGPS(ativo=True, t_disparo_imu=t_fim, tempo_imovel_s=0.0)

        if self.estado_gps.ativo and not self.estado_gps.cancelado_usuario:
            acc_mag_std = float(np.std(M[:, 0]))
            gps_parado = True if velocidade_gps_ms is None else (float(velocidade_gps_ms) <= self.v_parado_ms)
            imovel = acc_mag_std <= self.std_imobilidade_ms2
            if gps_parado and imovel:
                self.estado_gps.tempo_imovel_s += self.cfg.passo_s
            else:
                self.estado_gps.tempo_imovel_s = max(0.0, self.estado_gps.tempo_imovel_s - self.cfg.passo_s)

            if self.estado_gps.tempo_imovel_s >= self.duracao_confirmacao_s:
                self.estado_gps.confirmado = True
                status = "EMERGENCIA_CONFIRMADA"

        return ResultadoJanelaTempoReal(
            t_inicio=t_ini,
            t_fim=t_fim,
            status=status,
            probabilidade=prob,
            alerta_imu=alerta_imu,
            gap_detectado_s=0.0,
            n_consecutivas=self._run_consecutivas,
        )
