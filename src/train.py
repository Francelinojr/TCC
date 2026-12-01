from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .augmentation import BancoVibracao, calcular_pesos_contexto_suaves
from .config import Config
from .features import extrair_features_gravacao
from .io_data import Gravacao
from .metrics import avaliar_predicoes
from .selection import AntiBiasDeduplicatingSelector


@dataclass
class ModeloCalibrado:
    """Encapsula modelo base + calibrador Platt (1D sobre logit/proba) + limiar ótimo."""
    base_model: object
    calibrator: Optional[LogisticRegression]
    threshold: float

    def predict_proba_positiva(self, X: np.ndarray) -> np.ndarray:
        raw = np.clip(self.base_model.predict_proba(X)[:, 1], 1e-6, 1.0 - 1e-6)
        if self.calibrator is None:
            return raw
        logits = np.log(raw / (1.0 - raw)).reshape(-1, 1)
        return self.calibrator.predict_proba(logits)[:, 1]


def construir_modelos(cfg: Config) -> Dict[str, Callable]:
    """Etapa 3: modelos de complexidade controlada + baseline linear."""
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


def _escolher_melhor_limiar_oof(
    oof_k0: pd.DataFrame,
    oof_k1: Optional[pd.DataFrame],
    eventos: Dict[str, Tuple[float, float]],
    cfg: Config,
) -> float:
    """
    Solução C: escolhe o limiar ótimo olhando o OOF interno de k=0 (limpo) e k=1 (vibração real) juntos.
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
    eventos: Dict[str, Tuple[float, float]],
    cfg: Config,
    modelo_fn: Callable,
    semente: int,
    usar_pesos_contexto: bool = True,
    banco_vib: Optional[BancoVibracao] = None,
    apenas_invariantes: bool = True,
    calibrar_e_otimizar: bool = True,
    extra_fold_precalc: Optional[pd.DataFrame] = None,
) -> ModeloCalibrado:
    """
    Treina modelo base com pesos/augment no treino e, se calibrar_e_otimizar=True,
    ajusta calibrador Platt + limiar ótimo via StratifiedGroupKFold interno sobre
    janelas reais (k=0) + cópia vibrada (k=1.0) do treino (zero leakage do teste).
    """
    trd_clean = trd_real[~trd_real["ambigua"]].reset_index(drop=True)
    tr_sids = set(trd_clean["session_id"].unique())

    extra_fold = extra_fold_precalc
    if extra_fold is None and banco_vib is not None:
        extra_fold = banco_vib.gerar_augment_treino(
            tr_sids,
            semente=semente,
            apenas_invariantes=apenas_invariantes,
        )

    # Solução C: cópia k=1.0 das quedas do treino para otimização de limiar no CV interno
    quedas_k1_fold = None
    if calibrar_e_otimizar and banco_vib is not None:
        quedas_k1_fold = banco_vib.gerar_quedas_k_fixo(
            tr_sids,
            k=cfg.k_otimizacao_limiar,
            semente=semente,
            apenas_invariantes=apenas_invariantes,
        )

    calibrator: Optional[LogisticRegression] = None
    best_thr = 0.5

    n_groups_pos = trd_clean.loc[trd_clean["y"] == 1, "session_id"].nunique()
    n_groups_neg = trd_clean.loc[trd_clean["y"] == 0, "session_id"].nunique()
    n_in = min(cfg.n_splits_interno, n_groups_pos, n_groups_neg)

    if calibrar_e_otimizar and n_in >= 2:
        cv_in = StratifiedGroupKFold(n_splits=n_in, shuffle=True, random_state=semente + 100)
        p_raw_in = np.full(len(trd_clean), np.nan)
        k1_oof_partes: List[pd.DataFrame] = []

        for itr, iva in cv_in.split(trd_clean, trd_clean["y"], trd_clean["session_id"]):
            sub_tr = trd_clean.iloc[itr].copy()
            sub_va = trd_clean.iloc[iva]

            if extra_fold is not None and len(extra_fold):
                sub_tr_sids = set(sub_tr["session_id"].unique())
                extra_in = extra_fold[extra_fold["session_id"].isin(sub_tr_sids)]
                if len(extra_in):
                    sub_tr = pd.concat([sub_tr, extra_in], ignore_index=True)

            w_in = calcular_pesos_contexto_suaves(sub_tr, cfg) if usar_pesos_contexto else None
            m_in = modelo_fn()
            _fit_com_pesos(m_in, sub_tr[cols].to_numpy(float), sub_tr["y"].to_numpy(), w_in)
            p_raw_in[iva] = np.clip(m_in.predict_proba(sub_va[cols].to_numpy(float))[:, 1], 1e-6, 1.0 - 1e-6)

            if quedas_k1_fold is not None and len(quedas_k1_fold):
                va_sids = set(sub_va["session_id"].unique())
                q_va = quedas_k1_fold[quedas_k1_fold["session_id"].isin(va_sids)].copy()
                if len(q_va):
                    q_va["p_raw"] = np.clip(m_in.predict_proba(q_va[cols].to_numpy(float))[:, 1], 1e-6, 1.0 - 1e-6)
                    k1_oof_partes.append(q_va[["session_id", "origem", "t0", "t1", "y", "ambigua", "excluida", "p_raw"]])

        valid_mask = np.isfinite(p_raw_in)
        y_in = trd_clean.loc[valid_mask, "y"].to_numpy()
        if len(np.unique(y_in)) == 2:
            logits_in = np.log(p_raw_in[valid_mask] / (1.0 - p_raw_in[valid_mask])).reshape(-1, 1)
            calibrator = LogisticRegression(C=1.0, max_iter=500)
            calibrator.fit(logits_in, y_in)
            p_cal_in = calibrator.predict_proba(logits_in)[:, 1]
        else:
            p_cal_in = p_raw_in[valid_mask]

        oof_k0 = trd_clean.loc[valid_mask, ["session_id", "origem", "t0", "t1", "y", "ambigua", "excluida"]].copy()
        oof_k0["p"] = p_cal_in

        oof_k1 = None
        if k1_oof_partes:
            k1_df = pd.concat(k1_oof_partes, ignore_index=True)
            if calibrator is not None:
                lg1 = np.log(k1_df["p_raw"].to_numpy() / (1.0 - k1_df["p_raw"].to_numpy())).reshape(-1, 1)
                k1_df["p"] = calibrator.predict_proba(lg1)[:, 1]
            else:
                k1_df["p"] = k1_df["p_raw"].to_numpy()
            rides_k0 = oof_k0[oof_k0["origem"] == "Normal"]
            oof_k1 = pd.concat([rides_k0, k1_df[rides_k0.columns]], ignore_index=True)

        best_thr = _escolher_melhor_limiar_oof(oof_k0, oof_k1, eventos, cfg)

    trd_full = trd_clean.copy()
    if extra_fold is not None and len(extra_fold):
        trd_full = pd.concat([trd_full, extra_fold], ignore_index=True)

    w_full = calcular_pesos_contexto_suaves(trd_full, cfg) if usar_pesos_contexto else None
    modelo_final = modelo_fn()
    _fit_com_pesos(modelo_final, trd_full[cols].to_numpy(float), trd_full["y"].to_numpy(), w_full)

    return ModeloCalibrado(base_model=modelo_final, calibrator=calibrator, threshold=best_thr)


def validar_configuracao(
    base_df: pd.DataFrame,
    candidate_cols: List[str],
    eventos: Dict[str, Tuple[float, float]],
    cfg: Config,
    modelo_fn: Callable,
    usar_selecao_anti_vies: bool = False,
    usar_pesos_contexto: bool = False,
    banco_vib: Optional[BancoVibracao] = None,
    apenas_invariantes: bool = True,
    calibrar_e_otimizar: bool = False,
) -> Tuple[pd.DataFrame, List[str], float]:
    """
    Executa StratifiedGroupKFold repetido.
    Solução B: quando banco_vib está ativo, o AntiBiasDeduplicatingSelector roda
    PÓS-AUGMENT (no treino real + vibrado) para priorizar features imunes à vibração.
    """
    metricas_por_semente = []
    feats_finais_freq: Dict[str, int] = {}
    limiares_todos: List[float] = []

    for s in cfg.sementes_cv:
        cv = StratifiedGroupKFold(n_splits=cfg.n_splits, shuffle=True, random_state=s)
        p_oof = np.full(len(base_df), np.nan)
        thr_folds: List[float] = []

        for tr, te in cv.split(base_df, base_df["y"], base_df["session_id"]):
            trd = base_df.iloc[tr].copy()
            trd_clean = trd[~trd["ambigua"]]
            ted = base_df.iloc[te]

            extra_fold = None
            if banco_vib is not None:
                extra_fold = banco_vib.gerar_augment_treino(
                    set(trd_clean["session_id"].unique()),
                    semente=s,
                    apenas_invariantes=apenas_invariantes,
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
                cols_fold = candidate_cols

            for c in cols_fold:
                feats_finais_freq[c] = feats_finais_freq.get(c, 0) + 1

            mc = treinar_modelo_com_calibracao(
                trd_real=trd,
                cols=cols_fold,
                eventos=eventos,
                cfg=cfg,
                modelo_fn=modelo_fn,
                semente=s,
                usar_pesos_contexto=usar_pesos_contexto,
                banco_vib=banco_vib,
                apenas_invariantes=apenas_invariantes,
                calibrar_e_otimizar=calibrar_e_otimizar,
                extra_fold_precalc=extra_fold,
            )
            p_oof[te] = mc.predict_proba_positiva(ted[cols_fold].to_numpy(float))
            thr_folds.append(mc.threshold)
            limiares_todos.append(mc.threshold)

        oof_df = base_df[["session_id", "origem", "t0", "t1", "y", "ambigua", "excluida"]].copy()
        oof_df["p"] = p_oof
        thr_semente = float(np.median(thr_folds)) if thr_folds else 0.5
        metricas_por_semente.append(avaliar_predicoes(oof_df, eventos, cfg, thr=thr_semente))

    res_df = pd.DataFrame(metricas_por_semente)
    n_total_folds = cfg.n_splits * len(cfg.sementes_cv)
    feats_consenso = sorted([f for f, cnt in feats_finais_freq.items() if cnt >= (n_total_folds / 2)])
    thr_consenso = float(np.median(limiares_todos)) if limiares_todos else 0.5
    return res_df, feats_consenso, thr_consenso


def avaliar_robustez_vibracao(
    base_df: pd.DataFrame,
    cols: List[str],
    gravacoes: List[Gravacao],
    eventos: Dict[str, Tuple[float, float]],
    cfg: Config,
    modelo_fn: Callable,
    nome_modelo: str,
    usar_pesos_contexto: bool = True,
    usar_augment: bool = True,
    apenas_invariantes: bool = True,
    calibrar_e_otimizar: bool = True,
) -> pd.DataFrame:
    """Avalia recall_evento, F1, AP e FA/h sob injeção de vibração real (k=0..3) com limiar calibrado."""
    banco_vib = BancoVibracao(gravacoes, cfg)
    cv = StratifiedGroupKFold(n_splits=cfg.n_splits, shuffle=True, random_state=0)
    rng = np.random.default_rng(cfg.random_state)

    p_limpo = np.full(len(base_df), np.nan)
    inj_preds: Dict[float, List[pd.DataFrame]] = {k: [] for k in cfg.ks_teste_vibracao if k > 0}
    thr_folds: List[float] = []

    for tr, te in cv.split(base_df, base_df["y"], base_df["session_id"]):
        trd = base_df.iloc[tr].copy()
        ted = base_df.iloc[te]
        tr_sids = set(trd["session_id"].unique())
        te_sids = sorted(ted["session_id"].unique())

        mc = treinar_modelo_com_calibracao(
            trd_real=trd,
            cols=cols,
            eventos=eventos,
            cfg=cfg,
            modelo_fn=modelo_fn,
            semente=0,
            usar_pesos_contexto=usar_pesos_contexto,
            banco_vib=banco_vib if usar_augment else None,
            apenas_invariantes=apenas_invariantes,
            calibrar_e_otimizar=calibrar_e_otimizar,
        )
        thr_folds.append(mc.threshold)
        p_limpo[te] = mc.predict_proba_positiva(ted[cols].to_numpy(float))

        banco_te = banco_vib.obter_banco(set(te_sids)) or banco_vib.obter_banco(tr_sids)
        for k in inj_preds:
            partes = []
            for sid in te_sids:
                g = banco_vib.grav_por_sid[sid]
                if g.origem != "Quedas":
                    continue
                blocos_inj = banco_vib.injetar_em_gravacao(g, banco_te, k=k, rng=rng, girar=True)
                f = extrair_features_gravacao(g, cfg, apenas_invariantes=apenas_invariantes, blocos_override=blocos_inj)
                if f is not None:
                    f = f[~f["excluida"]].copy()
                    f["p"] = mc.predict_proba_positiva(f[cols].to_numpy(float))
                    partes.append(f)
            if partes:
                inj_preds[k].append(pd.concat(partes, ignore_index=True))

    thr_med = float(np.median(thr_folds)) if thr_folds else 0.5
    o_limpo = base_df[["session_id", "origem", "t0", "t1", "y", "ambigua", "excluida"]].copy()
    o_limpo["p"] = p_limpo
    linhas = [{"modelo": nome_modelo, "k": 0.0, **avaliar_predicoes(o_limpo, eventos, cfg, thr=thr_med)}]
    rides = o_limpo[o_limpo["origem"] == "Normal"]

    for k, lista in inj_preds.items():
        if not lista:
            continue
        f_all = pd.concat(lista, ignore_index=True)
        comb = pd.concat([rides, f_all[rides.columns]], ignore_index=True)
        linhas.append({"modelo": nome_modelo, "k": k, **avaliar_predicoes(comb, eventos, cfg, thr=thr_med)})

    return pd.DataFrame(linhas)


def treinar_e_salvar_modelo_final(
    base_df: pd.DataFrame,
    cols_consenso: List[str],
    gravacoes: List[Gravacao],
    eventos: Dict[str, Tuple[float, float]],
    cfg: Config,
    modelo_fn: Callable,
    caminho_saida,
):
    banco_vib = BancoVibracao(gravacoes, cfg)
    mc = treinar_modelo_com_calibracao(
        trd_real=base_df,
        cols=cols_consenso,
        eventos=eventos,
        cfg=cfg,
        modelo_fn=modelo_fn,
        semente=cfg.random_state,
        usar_pesos_contexto=True,
        banco_vib=banco_vib,
        apenas_invariantes=True,
        calibrar_e_otimizar=cfg.usar_calibracao_e_limiar,
    )

    artefato = {
        "model": mc.base_model,
        "calibrator": mc.calibrator,
        "threshold": mc.threshold,
        "features": cols_consenso,
        "config": cfg,
    }
    joblib.dump(artefato, caminho_saida)
    return artefato
