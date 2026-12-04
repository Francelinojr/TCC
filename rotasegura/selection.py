from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


class AntiBiasDeduplicatingSelector:
    """
    Etapa 1 + Solução B (anti-leakage): ajustado EXCLUSIVAMENTE sobre os dados de treino
    (já incluindo o augment de vibração quando ativo).
      1. Calcula AUC de viés de contexto em janelas negativas (Normal vs Quedas Pré/Pós).
         Descarta features com AUC_contexto > max_auc_contexto.
      2. Agrupa features restantes com |Pearson| >= corr_cluster_thr em clusters.
      3. Mantém 1 representante por cluster: o de maior AUC dentro da pasta Quedas
         (incluindo quedas com vibração), desempatando pelo menor viés de contexto.
    """

    def __init__(self, max_auc_contexto: float = 0.75, corr_cluster_thr: float = 0.90):
        self.max_auc_contexto = max_auc_contexto
        self.corr_cluster_thr = corr_cluster_thr
        self.selected_features_: List[str] = []
        self.audit_table_: pd.DataFrame = pd.DataFrame()

    def fit(self, train_df: pd.DataFrame, candidate_cols: List[str]) -> "AntiBiasDeduplicatingSelector":
        neg = train_df[train_df["y"] == 0]
        y_ctx = (neg["origem"] == "Quedas").astype(int).to_numpy()
        two_ctx = len(np.unique(y_ctx)) == 2

        quedas = train_df[train_df["origem"] == "Quedas"]
        y_q = quedas["y"].to_numpy()
        two_q = len(np.unique(y_q)) == 2

        rows = []
        for c in candidate_cols:
            xn = neg[c].to_numpy(float)
            if two_ctx and np.std(xn) > 1e-12:
                auc_ctx = roc_auc_score(y_ctx, xn)
                auc_ctx = max(auc_ctx, 1.0 - auc_ctx)
            else:
                auc_ctx = 0.5

            xq = quedas[c].to_numpy(float)
            if two_q and np.std(xq) > 1e-12:
                auc_q = roc_auc_score(y_q, xq)
                auc_q = max(auc_q, 1.0 - auc_q)
            else:
                auc_q = 0.5

            rows.append({
                "feature": c,
                "auc_contexto": float(auc_ctx),
                "auc_so_quedas": float(auc_q),
                "passou_anti_vies": auc_ctx <= self.max_auc_contexto,
            })

        audit = pd.DataFrame(rows)
        aprovadas = audit[audit["passou_anti_vies"]]["feature"].tolist()

        if len(aprovadas) < 5:
            aprovadas = audit.sort_values("auc_contexto").head(max(5, len(candidate_cols) // 4))["feature"].tolist()

        corr_mat = train_df[aprovadas].corr(method="pearson").abs().fillna(0.0).to_numpy()
        parent = {f: f for f in aprovadas}

        def find(u: str) -> str:
            while parent[u] != u:
                parent[u] = parent[parent[u]]
                u = parent[u]
            return u

        def union(u: str, v: str) -> None:
            ru, rv = find(u), find(v)
            if ru != rv:
                parent[rv] = ru

        n = len(aprovadas)
        for i in range(n):
            for j in range(i + 1, n):
                if corr_mat[i, j] >= self.corr_cluster_thr:
                    union(aprovadas[i], aprovadas[j])

        grupos: Dict[str, List[str]] = defaultdict(list)
        for f in aprovadas:
            grupos[find(f)].append(f)

        score_map = audit.set_index("feature")[["auc_so_quedas", "auc_contexto"]].to_dict("index")
        selecionadas = []
        for membros in grupos.values():
            melhor = max(
                membros,
                key=lambda f: (score_map[f]["auc_so_quedas"], -score_map[f]["auc_contexto"]),
            )
            selecionadas.append(melhor)

        self.selected_features_ = sorted(selecionadas)
        audit["selecionada_final"] = audit["feature"].isin(self.selected_features_)
        self.audit_table_ = audit.sort_values(["selecionada_final", "auc_so_quedas"], ascending=[False, False])
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.selected_features_:
            raise RuntimeError("AntiBiasDeduplicatingSelector precisa ser ajustado com fit() antes de transform().")
        return df[self.selected_features_].copy()