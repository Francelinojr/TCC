from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from scipy import signal
from scipy.spatial.transform import Rotation

from .config import Config
from .features import extrair_features_gravacao
from .io_data import BlocoContinuo, Gravacao


class BancoVibracao:
    """
    Extrai e armazena em cache a vibração (> corte_hp_vib_hz) das gravações Normal.
    Deve ser usado EXCLUSIVAMENTE com `session_id`s do conjunto de treino do fold
    corrente durante o treinamento (ou estritamente do conjunto de teste no stress-test).
    """

    def __init__(self, gravacoes: List[Gravacao], cfg: Config):
        self.cfg = cfg
        self.grav_por_sid: Dict[str, Gravacao] = {g.sid: g for g in gravacoes}
        self._sos_hp = signal.butter(cfg.ordem_hp_vib, cfg.corte_hp_vib_hz, btype="high", fs=cfg.fs, output="sos")
        self._cache: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {}
        self._cache_aug: Dict[Tuple, Optional[pd.DataFrame]] = {}
        self._cache_kfix: Dict[Tuple, Optional[pd.DataFrame]] = {}

    def _vib_da_gravacao(self, sid: str) -> List[Tuple[np.ndarray, np.ndarray]]:
        if sid not in self._cache:
            g = self.grav_por_sid[sid]
            segs = []
            min_len = int(round(self.cfg.janela_s * self.cfg.fs))
            for blk in g.blocos:
                if len(blk.t) < min_len:
                    continue
                va = signal.sosfiltfilt(self._sos_hp, blk.acc, axis=0)
                vw = signal.sosfiltfilt(self._sos_hp, blk.gyr, axis=0)
                segs.append((va, vw))
            self._cache[sid] = segs
        return self._cache[sid]

    def obter_banco(
        self,
        sids: Set[str],
        sids_proibidos: Optional[Set[str]] = None,
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        if sids_proibidos:
            inter = set(sids) & set(sids_proibidos)
            if inter:
                raise ValueError(
                    f"Vazamento detectado no BancoVibracao: sessões proibidas presentes no banco: {sorted(inter)}"
                )
        banco = []
        for sid in sorted(sids):
            g = self.grav_por_sid.get(sid)
            if g is not None and g.origem == "Normal":
                banco.extend(self._vib_da_gravacao(sid))
        return banco

    def injetar_em_gravacao(
        self,
        g: Gravacao,
        banco: List[Tuple[np.ndarray, np.ndarray]],
        k: float,
        rng: np.random.Generator,
        girar: bool = True,
    ) -> List[BlocoContinuo]:
        novos_blocos: List[BlocoContinuo] = []
        for blk in g.blocos:
            n = len(blk.t)
            va, vw = banco[int(rng.integers(len(banco)))]
            if len(va) < n:
                rep = int(np.ceil(n / len(va)))
                va, vw = np.tile(va, (rep, 1)), np.tile(vw, (rep, 1))
            i = int(rng.integers(0, len(va) - n + 1))
            sa, sw = va[i : i + n], vw[i : i + n]
            if girar:
                R = Rotation.random(random_state=int(rng.integers(1_000_000_000))).as_matrix()
                sa, sw = sa @ R.T, sw @ R.T
            novos_blocos.append(
                BlocoContinuo(
                    t=blk.t,
                    acc=blk.acc + k * sa,
                    gyr=blk.gyr + k * sw,
                    gra=blk.gra,
                )
            )
        return novos_blocos

    def gerar_augment_treino(
        self,
        tr_sids: Set[str],
        semente: int,
        apenas_invariantes: bool = True,
        sids_proibidos: Optional[Set[str]] = None,
    ) -> Optional[pd.DataFrame]:
        """
        Gera cópias das gravações de Quedas do treino com injeção de vibração real
        extraída EXCLUSIVAMENTE das corridas Normal pertencentes a `tr_sids`.
        """
        if sids_proibidos:
            inter = set(tr_sids) & set(sids_proibidos)
            if inter:
                raise ValueError(
                    f"Vazamento detectado em gerar_augment_treino: sessões de teste em tr_sids: {sorted(inter)}"
                )

        cache_key = (tuple(sorted(tr_sids)), semente, apenas_invariantes)
        if cache_key in self._cache_aug:
            cached = self._cache_aug[cache_key]
            return None if cached is None else cached.copy()

        rng = np.random.default_rng(1000 + semente)
        banco = self.obter_banco(tr_sids, sids_proibidos=sids_proibidos)
        if not banco:
            self._cache_aug[cache_key] = None
            return None

        partes = []
        for sid in sorted(tr_sids):
            g = self.grav_por_sid.get(sid)
            if g is None or g.origem != "Quedas":
                continue
            for _ in range(self.cfg.aug_copias):
                k = float(rng.uniform(self.cfg.aug_k_min, self.cfg.aug_k_max))
                girar = float(rng.random()) < self.cfg.aug_prob_rotacao
                blocos_inj = self.injetar_em_gravacao(g, banco, k=k, rng=rng, girar=girar)
                df = extrair_features_gravacao(
                    g, self.cfg, apenas_invariantes=apenas_invariantes, blocos_override=blocos_inj
                )
                if df is not None:
                    partes.append(df)

        if not partes:
            self._cache_aug[cache_key] = None
            return None
        out = pd.concat(partes, ignore_index=True)
        out = out[(~out["excluida"]) & (~out["ambigua"])].reset_index(drop=True)
        self._cache_aug[cache_key] = out
        return out.copy()

    def gerar_quedas_k_fixo(
        self,
        alvo_sids: Set[str],
        k: float,
        semente: int,
        apenas_invariantes: bool = True,
        banco_sids: Optional[Set[str]] = None,
        sids_proibidos: Optional[Set[str]] = None,
    ) -> Optional[pd.DataFrame]:
        """
        Gera 1 cópia das gravações de Quedas em `alvo_sids` com vibração fixa `k`
        extraída de `banco_sids` (padrão: `alvo_sids`), garantindo ausência de
        interseção com `sids_proibidos`.
        """
        sids_banco = set(alvo_sids) if banco_sids is None else set(banco_sids)
        if sids_proibidos:
            inter = (set(alvo_sids) | sids_banco) & set(sids_proibidos)
            if inter:
                raise ValueError(
                    f"Vazamento detectado em gerar_quedas_k_fixo: sessões proibidas presentes: {sorted(inter)}"
                )

        cache_key = (tuple(sorted(alvo_sids)), tuple(sorted(sids_banco)), round(k, 3), semente, apenas_invariantes)
        if cache_key in self._cache_kfix:
            cached = self._cache_kfix[cache_key]
            return None if cached is None else cached.copy()

        rng = np.random.default_rng(5000 + semente)
        banco = self.obter_banco(sids_banco, sids_proibidos=sids_proibidos)
        if not banco:
            self._cache_kfix[cache_key] = None
            return None

        partes = []
        for sid in sorted(alvo_sids):
            g = self.grav_por_sid.get(sid)
            if g is None or g.origem != "Quedas":
                continue
            blocos_inj = self.injetar_em_gravacao(g, banco, k=k, rng=rng, girar=True)
            df = extrair_features_gravacao(
                g, self.cfg, apenas_invariantes=apenas_invariantes, blocos_override=blocos_inj
            )
            if df is not None:
                partes.append(df)

        if not partes:
            self._cache_kfix[cache_key] = None
            return None
        out = pd.concat(partes, ignore_index=True)
        out = out[~out["excluida"]].reset_index(drop=True)
        self._cache_kfix[cache_key] = out
        return out.copy()


def calcular_pesos_contexto_suaves(df: pd.DataFrame, cfg: Config) -> np.ndarray:
    """
    Pesos moderados que valorizam negativos difíceis (Quedas Pré/Pós) e positivos
    sem distorcer drasticamente a prevalência real de Normal.
    """
    y = df["y"].to_numpy()
    ori = df["origem"].to_numpy()
    w = np.full(len(df), cfg.peso_normal, dtype=float)
    w[(y == 0) & (ori == "Quedas")] = cfg.peso_quedas_prepos
    w[y == 1] = cfg.peso_quedas_evento
    return w
