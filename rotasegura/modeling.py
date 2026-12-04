from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple, Union

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import __version__ as PKG_VERSION
from .augmentation import BancoVibracao, calcular_pesos_contexto_suaves
from .config import Config
from .features import extrair_features_gravacao
from .io_data import Gravacao
from .metrics import EventoSpec, avaliar_predicoes
from .selection import AntiBiasDeduplicatingSelector

logger = logging.getLogger(__name__)


@dataclass
class ModeloCalibrado:
    """Encapsula modelo base + calibrador (Platt ou Isotônico) + limiar ótimo."""
    base_model: object
    calibrator: Optional[object]
    threshold: float
    calibracao_metodo: str = "platt"

    def predict_proba_positiva(self, X: np.ndarray) -> np.ndarray:
        raw = np.clip(self.base_model.predict_proba(X)[:, 1], 1e-6, 1.0 - 1e-6)
        if self.calibrator is None or self.calibracao_metodo == "none":
            return raw
        if self.calibracao_metodo == "isotonic":
            return np.clip(self.calibrator.predict(raw), 1e-6, 1.0 - 1e-6)
        logits = np.log(raw / (1.0 - raw)).reshape(-1, 1)
        return self.calibrator.predict_proba(logits)[:, 1]


@dataclass
class ResultadoValidacao:
    """Resultado completo e auditável da validação cruzada agrupada."""
    metricas_por_semente: pd.DataFrame
    metricas_por_fold: pd.DataFrame
    features_consenso: List[str]
    limiar_consenso: float
    oof_predicoes: pd.DataFrame
    frequencia_features: Dict[str, int] = field(default_factory=dict)


def construir_modelos(cfg: Config) -> Dict[str, Callable]:
    """Modelos de complexidade controlada + baseline linear (sem StandardScaler em árvores)."""
    return {
        "LogReg_L2": lambda: make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.5, max_iter=1000, random_state=cfg.random_state),
        ),
        "RF_Rasa_Regularizada": lambda: RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            min_samples_leaf=5,
            max_features="sqrt",
            n_jobs=-1,
            random_state=cfg.random_state,
        ),
        "HistGB_Regularizado": lambda: HistGradientBoostingClassifier(
            max_iter=150,
            max_depth=4,
            min_samples_leaf=10,
            learning_rate=0.05,
            l2_regularization=1.0,
            random_state=cfg.random_state,
        ),
    }


def _fit_com_pesos(modelo, X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray]):
    if sample_weight is None:
        return modelo.fit(X, y)
    if hasattr(modelo, "steps"):
        last_name = modelo.steps[-1][0]
        return modelo.fit(X, y, **{f"{last_name}__sample_weight": sample_weight})
    return modelo.fit(X, y, sample_weight=sample_weight)


def _ajustar_calibrador(
    p_raw: np.ndarray,
    y: np.ndarray,
    metodo: str,
) -> Tuple[Optional[object], np.ndarray]:
    if metodo == "none" or len(np.unique(y)) < 2:
        return None, p_raw
    p_clip = np.clip(p_raw, 1e-6, 1.0 - 1e-6)
    if metodo == "isotonic":
        cal = IsotonicRegression(y_min=1e-6, y_max=1.0 - 1e-6, out_of_bounds="clip")
        cal.fit(p_clip, y)
        return cal, np.clip(cal.predict(p_clip), 1e-6, 1.0 - 1e-6)
    # Platt scaling (padrão)
    logits = np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)
    cal = LogisticRegression(C=1.0, max_iter=500)
    cal.fit(logits, y)
    return cal, cal.predict_proba(logits)[:, 1]


def _aplicar_calibrador(p_raw: np.ndarray, calibrator: Optional[object], metodo: str) -> np.ndarray:
    p_clip = np.clip(p_raw, 1e-6, 1.0 - 1e-6)
    if calibrator is None or metodo == "none":
        return p_clip
    if metodo == "isotonic":
        return np.clip(calibrator.predict(p_clip), 1e-6, 1.0 - 1e-6)
    logits = np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)
    return calibrator.predict_proba(logits)[:, 1]


def _escolher_melhor_limiar_oof(
    oof_k0: pd.DataFrame,
    oof_k1: Optional[pd.DataFrame],
    eventos: Dict[str, EventoSpec],
    cfg: Config,
) -> float:
    """
    Escolhe o limiar ótimo sobre o OOF interno de k=0 (limpo) e k=1 (vibração real).
    Sujeito a FA_por_hora(k=0) <= max_fa_por_hora_alvo, maximiza:
      0.40 * F1(k=0) + 0.30 * recall_evento(k=0) + 0.30 * recall_evento(k=1)
    """
    grade = np.linspace(0.15, 0.90, 31)
    candidatos = []
    for thr in grade:
        m0 = avaliar_predicoes(oof_k0, eventos, cfg, thr=float(thr))
        fa_h = m0["FA_por_hora"] if np.isfinite(m0["FA_por_hora"]) else 0.0
        rec0 = m0["recall_evento"] if np.isfinite(m0["recall_evento"]) else 0.0
        f1_0 = m0["f1"]

        if oof_k1 is not None and len(oof_k1):
            m1 = avaliar_predicoes(oof_k1, eventos, cfg, thr=float(thr))
            rec1 = m1["recall_evento"] if np.isfinite(m1["recall_evento"]) else rec0
        else:
            rec1 = rec0

        obj = 0.40 * f1_0 + 0.30 * rec0 + 0.30 * rec1
        candidatos.append((float(thr), fa_h, obj, f1_0, rec1))

    dentro_teto = [c for c in candidatos if c[1] <= cfg.max_fa_por_hora_alvo]
    if dentro_teto:
        melhor = max(
            dentro_teto,
            key=lambda c: (round(c[2], 4), -round(c[1], 4), -abs(c[0] - 0.50)),
        )
        return melhor[0]

    melhor = max(candidatos, key=lambda c: (c[2] - 0.05 * c[1], c[4]))
    return melhor[0]


def treinar_modelo_com_calibracao(
    trd_real: pd.DataFrame,
    cols: List[str],
    eventos: Dict[str, EventoSpec],
    cfg: Config,
    modelo_fn: Callable,
    semente: int,
    usar_pesos_contexto: bool = True,
    banco_vib: Optional[BancoVibracao] = None,
    apenas_invariantes: bool = True,
    calibrar_e_otimizar: bool = True,
    extra_fold_precalc: Optional[pd.DataFrame] = None,
    sids_proibidos: Optional[Set[str]] = None,
) -> ModeloCalibrado:
    """
    Treina modelo base com pesos/augment EXCLUSIVAMENTE no treino e, quando
    `calibrar_e_otimizar=True`, ajusta calibrador + limiar ótimo via
    StratifiedGroupKFold interno com isolamento completo entre sub-treino e
    sub-validação (zero vazamento no CV interno e externo).
    """
    proibidos_ext = set(sids_proibidos or set())
    trd_clean = trd_real[(~trd_real["excluida"]) & (~trd_real["ambigua"])].reset_index(drop=True)
    tr_sids = set(trd_clean["session_id"].unique())
    if proibidos_ext & tr_sids:
        raise ValueError(
            f"Vazamento detectado: sessões de teste presentes em trd_real: {sorted(proibidos_ext & tr_sids)}"
        )

    calibrator: Optional[object] = None
    best_thr = 0.5

    n_groups_pos = trd_clean.loc[trd_clean["y"] == 1, "session_id"].nunique()
    n_groups_neg = trd_clean.loc[trd_clean["y"] == 0, "session_id"].nunique()
    n_in = min(cfg.n_splits_interno, n_groups_pos, n_groups_neg)

    if calibrar_e_otimizar and n_in >= 2:
        cv_in = StratifiedGroupKFold(n_splits=n_in, shuffle=True, random_state=semente + 100)
        p_raw_in = np.full(len(trd_clean), np.nan)
        k1_oof_partes: List[pd.DataFrame] = []

        for fold_in_idx, (itr, iva) in enumerate(cv_in.split(trd_clean, trd_clean["y"], trd_clean["session_id"])):
            sub_tr = trd_clean.iloc[itr].copy()
            sub_va = trd_clean.iloc[iva]

            sub_tr_sids = set(sub_tr["session_id"].unique())
            sub_va_sids = set(sub_va["session_id"].unique())
            assert sub_tr_sids.isdisjoint(sub_va_sids), "Vazamento de sessão no CV interno!"

            # Augmentation do sub-treino usa ESTRITAMENTE sub_tr_sids (nunca sub_va_sids)
            if banco_vib is not None:
                extra_in = banco_vib.gerar_augment_treino(
                    tr_sids=sub_tr_sids,
                    semente=semente * 31 + fold_in_idx,
                    apenas_invariantes=apenas_invariantes,
                    sids_proibidos=sub_va_sids | proibidos_ext,
                )
                if extra_in is not None and len(extra_in):
                    sub_tr = pd.concat([sub_tr, extra_in], ignore_index=True)

            w_in = calcular_pesos_contexto_suaves(sub_tr, cfg) if usar_pesos_contexto else None
            m_in = modelo_fn()
            _fit_com_pesos(m_in, sub_tr[cols].to_numpy(float), sub_tr["y"].to_numpy(), w_in)
            p_raw_in[iva] = np.clip(m_in.predict_proba(sub_va[cols].to_numpy(float))[:, 1], 1e-6, 1.0 - 1e-6)

            # Cópia k=1 para otimização de limiar usa vibração estritamente de sub_va_sids
            if banco_vib is not None:
                q_va = banco_vib.gerar_quedas_k_fixo(
                    alvo_sids=sub_va_sids,
                    k=cfg.k_otimizacao_limiar,
                    semente=semente * 31 + fold_in_idx,
                    apenas_invariantes=apenas_invariantes,
                    banco_sids=sub_va_sids,
                    sids_proibidos=sub_tr_sids | proibidos_ext,
                )
                if q_va is not None and len(q_va):
                    q_va = q_va.copy()
                    q_va["p_raw"] = np.clip(m_in.predict_proba(q_va[cols].to_numpy(float))[:, 1], 1e-6, 1.0 - 1e-6)
                    k1_oof_partes.append(q_va[["session_id", "origem", "t0", "t1", "y", "ambigua", "excluida", "p_raw"]])

        valid_mask = np.isfinite(p_raw_in)
        y_in = trd_clean.loc[valid_mask, "y"].to_numpy(dtype=int)
        calibrator, p_cal_in = _ajustar_calibrador(p_raw_in[valid_mask], y_in, cfg.calibracao_metodo)

        oof_k0 = trd_clean.loc[valid_mask, ["session_id", "origem", "t0", "t1", "y", "ambigua", "excluida"]].copy()
        oof_k0["p"] = p_cal_in

        oof_k1 = None
        if k1_oof_partes:
            k1_df = pd.concat(k1_oof_partes, ignore_index=True)
            k1_df["p"] = _aplicar_calibrador(k1_df["p_raw"].to_numpy(), calibrator, cfg.calibracao_metodo)
            rides_k0 = oof_k0[oof_k0["origem"] == "Normal"]
            oof_k1 = pd.concat([rides_k0, k1_df[rides_k0.columns]], ignore_index=True)

        best_thr = _escolher_melhor_limiar_oof(oof_k0, oof_k1, eventos, cfg)

    # Ajuste do modelo final do fold sobre trd_clean + augment gerado ESTRITAMENTE de tr_sids
    extra_fold = extra_fold_precalc
    if extra_fold is None and banco_vib is not None:
        extra_fold = banco_vib.gerar_augment_treino(
            tr_sids=tr_sids,
            semente=semente,
            apenas_invariantes=apenas_invariantes,
            sids_proibidos=proibidos_ext,
        )

    trd_full = trd_clean.copy()
    if extra_fold is not None and len(extra_fold):
        trd_full = pd.concat([trd_full, extra_fold], ignore_index=True)

    w_full = calcular_pesos_contexto_suaves(trd_full, cfg) if usar_pesos_contexto else None
    modelo_final = modelo_fn()
    _fit_com_pesos(modelo_final, trd_full[cols].to_numpy(float), trd_full["y"].to_numpy(), w_full)

    return ModeloCalibrado(
        base_model=modelo_final,
        calibrator=calibrator,
        threshold=best_thr,
        calibracao_metodo=cfg.calibracao_metodo,
    )


def validar_configuracao(
    base_df: pd.DataFrame,
    candidate_cols: List[str],
    eventos: Dict[str, EventoSpec],
    cfg: Config,
    modelo_fn: Callable,
    usar_selecao_anti_vies: bool = True,
    usar_pesos_contexto: bool = True,
    banco_vib: Optional[BancoVibracao] = None,
    apenas_invariantes: bool = True,
    calibrar_e_otimizar: bool = True,
) -> ResultadoValidacao:
    """
    Executa StratifiedGroupKFold repetido por `session_id` com garantia de zero vazamento:
      - Nenhuma sessão aparece simultaneamente em treino e teste.
      - Augmentation, seleção de features, escalonamento, calibração e escolha de limiar
        ocorrem EXCLUSIVAMENTE dentro do conjunto de treino de cada fold.
      - Nenhum erro de predição OOF é removido da avaliação.
      - Cada janela de teste é avaliada com o limiar aprendido no seu respectivo fold de treino.
    """
    # Se incluir_sinteticos == 'apenas_treino', separa sintéticos para injetar SOMENTE no treino
    if cfg.incluir_sinteticos == "apenas_treino" and (base_df["origem"] == "Sinteticos").any():
        sint_df = base_df[base_df["origem"] == "Sinteticos"].reset_index(drop=True)
        eval_df = base_df[base_df["origem"] != "Sinteticos"].reset_index(drop=True)
    else:
        sint_df = pd.DataFrame(columns=base_df.columns)
        eval_df = base_df.reset_index(drop=True)

    n_groups_pos = eval_df.loc[(~eval_df["excluida"]) & (~eval_df["ambigua"]) & (eval_df["y"] == 1), "session_id"].nunique()
    n_groups_neg = eval_df.loc[(~eval_df["excluida"]) & (~eval_df["ambigua"]) & (eval_df["y"] == 0), "session_id"].nunique()
    n_splits_efetivo = min(cfg.n_splits, n_groups_pos, n_groups_neg)
    if n_splits_efetivo < 2:
        raise ValueError(
            f"Grupos insuficientes para StratifiedGroupKFold: positivos={n_groups_pos}, negativos={n_groups_neg}."
        )
    if n_splits_efetivo < cfg.n_splits:
        logger.warning(
            "Ajustando n_splits de %d para %d devido ao número de sessões com eventos positivos (%d).",
            cfg.n_splits,
            n_splits_efetivo,
            n_groups_pos,
        )

    metricas_por_semente = []
    metricas_por_fold = []
    feats_finais_freq: Dict[str, int] = {}
    limiares_todos: List[float] = []
    oof_ultimo: Optional[pd.DataFrame] = None

    for s in cfg.sementes_cv:
        cv = StratifiedGroupKFold(n_splits=n_splits_efetivo, shuffle=True, random_state=s)
        p_oof = np.full(len(eval_df), np.nan)
        thr_oof = np.full(len(eval_df), np.nan)
        fold_oof = np.full(len(eval_df), -1, dtype=int)

        for fold_idx, (tr, te) in enumerate(cv.split(eval_df, eval_df["y"], eval_df["session_id"])):
            trd = eval_df.iloc[tr].copy()
            if len(sint_df):
                trd = pd.concat([trd, sint_df], ignore_index=True)
            ted = eval_df.iloc[te]

            tr_sids = set(trd["session_id"].unique())
            te_sids = set(ted["session_id"].unique())
            assert tr_sids.isdisjoint(te_sids), f"Vazamento de sessão entre treino e teste: {tr_sids & te_sids}"

            trd_clean = trd[(~trd["excluida"]) & (~trd["ambigua"])]

            extra_fold = None
            if banco_vib is not None:
                extra_fold = banco_vib.gerar_augment_treino(
                    tr_sids=tr_sids,
                    semente=s * 100 + fold_idx,
                    apenas_invariantes=apenas_invariantes,
                    sids_proibidos=te_sids,
                )

            if usar_selecao_anti_vies:
                df_sel = (
                    pd.concat([trd_clean, extra_fold], ignore_index=True)
                    if (extra_fold is not None and len(extra_fold))
                    else trd_clean
                )
                sel = AntiBiasDeduplicatingSelector(
                    max_auc_contexto=cfg.max_auc_contexto,
                    corr_cluster_thr=cfg.corr_cluster_thr,
                ).fit(df_sel, candidate_cols)
                cols_fold = sel.selected_features_
            else:
                cols_fold = list(candidate_cols)

            for c in cols_fold:
                feats_finais_freq[c] = feats_finais_freq.get(c, 0) + 1

            mc = treinar_modelo_com_calibracao(
                trd_real=trd,
                cols=cols_fold,
                eventos=eventos,
                cfg=cfg,
                modelo_fn=modelo_fn,
                semente=s * 100 + fold_idx,
                usar_pesos_contexto=usar_pesos_contexto,
                banco_vib=banco_vib,
                apenas_invariantes=apenas_invariantes,
                calibrar_e_otimizar=calibrar_e_otimizar,
                extra_fold_precalc=extra_fold,
                sids_proibidos=te_sids,
            )

            p_te = mc.predict_proba_positiva(ted[cols_fold].to_numpy(float))
            p_oof[te] = p_te
            thr_oof[te] = mc.threshold
            fold_oof[te] = fold_idx
            limiares_todos.append(mc.threshold)

            fold_df = ted[["session_id", "origem", "t0", "t1", "y", "ambigua", "excluida"]].copy()
            fold_df["p"] = p_te
            fold_df["thr"] = mc.threshold
            m_fold = avaliar_predicoes(fold_df, eventos, cfg, thr=mc.threshold)
            metricas_por_fold.append({"semente": s, "fold": fold_idx, "n_features": len(cols_fold), **m_fold})

        oof_df = eval_df[["session_id", "origem", "t0", "t1", "y", "ambigua", "excluida"]].copy()
        oof_df["p"] = p_oof
        oof_df["thr"] = thr_oof
        oof_df["fold"] = fold_oof
        oof_df["semente"] = s

        # Avaliação OOF usando o limiar específico de cada fold (thr=None -> coluna 'thr')
        m_sem = avaliar_predicoes(oof_df, eventos, cfg, thr=None)
        metricas_por_semente.append({"semente": s, **m_sem})
        oof_ultimo = oof_df

    res_df = pd.DataFrame(metricas_por_semente)
    folds_df = pd.DataFrame(metricas_por_fold)
    n_total_folds = n_splits_efetivo * len(cfg.sementes_cv)
    feats_consenso = sorted([f for f, cnt in feats_finais_freq.items() if cnt >= (n_total_folds / 2)])
    if not feats_consenso:
        feats_consenso = sorted(candidate_cols)
    thr_consenso = float(np.median(limiares_todos)) if limiares_todos else 0.5

    return ResultadoValidacao(
        metricas_por_semente=res_df,
        metricas_por_fold=folds_df,
        features_consenso=feats_consenso,
        limiar_consenso=thr_consenso,
        oof_predicoes=oof_ultimo if oof_ultimo is not None else pd.DataFrame(),
        frequencia_features=feats_finais_freq,
    )


def avaliar_robustez_vibracao(
    base_df: pd.DataFrame,
    candidate_cols: List[str],
    gravacoes: List[Gravacao],
    eventos: Dict[str, EventoSpec],
    cfg: Config,
    modelo_fn: Callable,
    nome_modelo: str,
    usar_selecao_anti_vies: bool = True,
    usar_pesos_contexto: bool = True,
    usar_augment: bool = True,
    apenas_invariantes: bool = True,
    calibrar_e_otimizar: bool = True,
) -> pd.DataFrame:
    """
    Stress-test de robustez sob injeção de vibração real (k=0..3) nas quedas de teste.
    Mantém isolamento estrito por fold:
      - Seleção de features, augment de treino, calibração e limiar ajustados só em `tr`.
      - Vibração injetada no teste vem ESTRITAMENTE de gravações Normal de `te_sids`.
      - Cada fold de teste é avaliado com o seu próprio limiar `mc.threshold`.
    """
    n_groups_pos = base_df.loc[(~base_df["excluida"]) & (~base_df["ambigua"]) & (base_df["y"] == 1), "session_id"].nunique()
    n_groups_neg = base_df.loc[(~base_df["excluida"]) & (~base_df["ambigua"]) & (base_df["y"] == 0), "session_id"].nunique()
    n_splits_efetivo = min(cfg.n_splits, n_groups_pos, n_groups_neg)
    if n_splits_efetivo < 2:
        raise ValueError("Grupos insuficientes para stress-test de vibração.")

    banco_vib = BancoVibracao(gravacoes, cfg)
    cv = StratifiedGroupKFold(n_splits=n_splits_efetivo, shuffle=True, random_state=0)
    rng = np.random.default_rng(cfg.random_state)

    p_limpo = np.full(len(base_df), np.nan)
    thr_limpo = np.full(len(base_df), np.nan)
    inj_preds: Dict[float, List[pd.DataFrame]] = {k: [] for k in cfg.ks_teste_vibracao if k > 0}

    for fold_idx, (tr, te) in enumerate(cv.split(base_df, base_df["y"], base_df["session_id"])):
        trd = base_df.iloc[tr].copy()
        ted = base_df.iloc[te]
        tr_sids = set(trd["session_id"].unique())
        te_sids = set(ted["session_id"].unique())
        assert tr_sids.isdisjoint(te_sids), "Vazamento de sessão no stress-test!"

        trd_clean = trd[(~trd["excluida"]) & (~trd["ambigua"])]

        extra_fold = None
        if usar_augment:
            extra_fold = banco_vib.gerar_augment_treino(
                tr_sids=tr_sids,
                semente=fold_idx,
                apenas_invariantes=apenas_invariantes,
                sids_proibidos=te_sids,
            )

        if usar_selecao_anti_vies:
            df_sel = (
                pd.concat([trd_clean, extra_fold], ignore_index=True)
                if (extra_fold is not None and len(extra_fold))
                else trd_clean
            )
            sel = AntiBiasDeduplicatingSelector(
                max_auc_contexto=cfg.max_auc_contexto,
                corr_cluster_thr=cfg.corr_cluster_thr,
            ).fit(df_sel, candidate_cols)
            cols_fold = sel.selected_features_
        else:
            cols_fold = list(candidate_cols)

        mc = treinar_modelo_com_calibracao(
            trd_real=trd,
            cols=cols_fold,
            eventos=eventos,
            cfg=cfg,
            modelo_fn=modelo_fn,
            semente=fold_idx,
            usar_pesos_contexto=usar_pesos_contexto,
            banco_vib=banco_vib if usar_augment else None,
            apenas_invariantes=apenas_invariantes,
            calibrar_e_otimizar=calibrar_e_otimizar,
            extra_fold_precalc=extra_fold,
            sids_proibidos=te_sids,
        )

        p_limpo[te] = mc.predict_proba_positiva(ted[cols_fold].to_numpy(float))
        thr_limpo[te] = mc.threshold

        # Banco de vibração de teste usa ESTRITAMENTE sessões Normal do fold de teste
        banco_te = banco_vib.obter_banco(te_sids, sids_proibidos=tr_sids)
        if not banco_te:
            logger.warning(
                "Fold %d do stress-test não possui gravações Normal em te_sids; pulando injeção k>0 neste fold.",
                fold_idx,
            )
            continue

        for k in inj_preds:
            partes = []
            for sid in sorted(te_sids):
                g = banco_vib.grav_por_sid.get(sid)
                if g is None or g.origem != "Quedas":
                    continue
                blocos_inj = banco_vib.injetar_em_gravacao(g, banco_te, k=k, rng=rng, girar=True)
                f = extrair_features_gravacao(g, cfg, apenas_invariantes=apenas_invariantes, blocos_override=blocos_inj)
                if f is not None:
                    f = f[~f["excluida"]].copy()
                    f["p"] = mc.predict_proba_positiva(f[cols_fold].to_numpy(float))
                    f["thr"] = mc.threshold
                    partes.append(f)
            if partes:
                inj_preds[k].append(pd.concat(partes, ignore_index=True))

    o_limpo = base_df[["session_id", "origem", "t0", "t1", "y", "ambigua", "excluida"]].copy()
    o_limpo["p"] = p_limpo
    o_limpo["thr"] = thr_limpo
    linhas = [{"modelo": nome_modelo, "k": 0.0, **avaliar_predicoes(o_limpo, eventos, cfg, thr=None)}]
    rides = o_limpo[o_limpo["origem"] == "Normal"]

    for k, lista in inj_preds.items():
        if not lista:
            continue
        f_all = pd.concat(lista, ignore_index=True)
        comb = pd.concat([rides, f_all[rides.columns]], ignore_index=True)
        linhas.append({"modelo": nome_modelo, "k": k, **avaliar_predicoes(comb, eventos, cfg, thr=None)})

    return pd.DataFrame(linhas)


def treinar_e_salvar_modelo_final(
    base_df: pd.DataFrame,
    cols_consenso: List[str],
    gravacoes: List[Gravacao],
    eventos: Dict[str, EventoSpec],
    cfg: Config,
    modelo_fn: Callable,
    caminho_saida: Union[str, Path],
    nome_modelo: str = "modelo",
    usar_augment: bool = True,
    usar_pesos_contexto: bool = True,
    apenas_invariantes: bool = True,
) -> Dict[str, object]:
    """
    Treina o artefato final sobre todo o conjunto de treino disponível (com CV interno
    para calibração e limiar) e persiste o modelo com metadados de reprodutibilidade.
    """
    banco_vib = BancoVibracao(gravacoes, cfg) if usar_augment else None
    mc = treinar_modelo_com_calibracao(
        trd_real=base_df,
        cols=cols_consenso,
        eventos=eventos,
        cfg=cfg,
        modelo_fn=modelo_fn,
        semente=cfg.random_state,
        usar_pesos_contexto=usar_pesos_contexto,
        banco_vib=banco_vib,
        apenas_invariantes=apenas_invariantes,
        calibrar_e_otimizar=cfg.usar_calibracao_e_limiar,
    )

    caminho_saida = Path(caminho_saida)
    caminho_saida.parent.mkdir(parents=True, exist_ok=True)
    artefato = {
        "nome_modelo": nome_modelo,
        "model": mc.base_model,
        "calibrator": mc.calibrator,
        "calibracao_metodo": mc.calibracao_metodo,
        "threshold": mc.threshold,
        "features": list(cols_consenso),
        "config": cfg,
        "config_dict": cfg.to_dict(),
        "metadata": {
            "rotasegura_version": PKG_VERSION,
            "sklearn_version": sklearn.__version__,
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "random_state": cfg.random_state,
            "n_janelas_treino": int(len(base_df[(~base_df["excluida"]) & (~base_df["ambigua"])])),
            "n_sessoes_treino": int(base_df["session_id"].nunique()),
        },
    }
    joblib.dump(artefato, caminho_saida)
    return artefato
