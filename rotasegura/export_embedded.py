from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np


def _extrair_arvore(estimator) -> Dict[str, Any]:
    tree = estimator.tree_
    values = tree.value[:, 0, :]
    totals = np.maximum(values.sum(axis=1), 1e-12)
    leaf_proba = (values[:, 1] / totals).astype(float)
    return {
        "children_left": tree.children_left.astype(int).tolist(),
        "children_right": tree.children_right.astype(int).tolist(),
        "feature": tree.feature.astype(int).tolist(),
        "threshold": [round(float(v), 7) for v in tree.threshold],
        "leaf_proba": [round(float(v), 7) for v in leaf_proba],
    }


def extrair_modelo_portatil(artefato: Dict[str, Any]) -> Dict[str, Any]:
    """Converte o artefato treinado (RandomForest + Platt) em dicionário JSON portátil."""
    rf = artefato["model"]
    if not hasattr(rf, "estimators_"):
        raise ValueError("Exportação portátil suporta modelos de floresta (RandomForestClassifier).")

    cal = artefato.get("calibrator")
    platt_a = 1.0
    platt_b = 0.0
    has_platt = False
    if cal is not None and hasattr(cal, "coef_") and hasattr(cal, "intercept_"):
        platt_a = float(cal.coef_[0, 0])
        platt_b = float(cal.intercept_[0])
        has_platt = True

    arvores = [_extrair_arvore(est) for est in rf.estimators_]
    return {
        "format": "rotasegura_rf_platt_v1",
        "nome_modelo": str(artefato.get("nome_modelo", "RF_Rasa_Regularizada")),
        "n_trees": len(arvores),
        "n_features": len(artefato["features"]),
        "features": list(artefato["features"]),
        "decision_threshold": float(artefato["threshold"]),
        "platt": {"enabled": has_platt, "coef": platt_a, "intercept": platt_b},
        "trees": arvores,
    }


def predict_proba_portatil(modelo_json: Dict[str, Any], x: np.ndarray) -> float:
    """Avalia uma amostra 1D usando apenas a representação JSON portátil (sem scikit-learn)."""
    acc = 0.0
    for tr in modelo_json["trees"]:
        node = 0
        cl = tr["children_left"]
        cr = tr["children_right"]
        feat = tr["feature"]
        thr = tr["threshold"]
        while cl[node] != -1:
            if float(x[feat[node]]) <= thr[node]:
                node = cl[node]
            else:
                node = cr[node]
        acc += tr["leaf_proba"][node]
    raw = acc / max(modelo_json["n_trees"], 1)
    raw = min(max(raw, 1e-6), 1.0 - 1e-6)
    platt = modelo_json["platt"]
    if not platt["enabled"]:
        return raw
    logit = math.log(raw / (1.0 - raw))
    z = platt["coef"] * logit + platt["intercept"]
    return 1.0 / (1.0 + math.exp(-max(min(z, 60.0), -60.0)))


def _gerar_codigo_kotlin(modelo_json: Dict[str, Any]) -> str:
    """Gera classe Kotlin autocontida (zero dependências) para Android."""
    # Achata todas as árvores em arrays contínuos com offsets por árvore (compacto e rápido na JVM/ART)
    offsets: List[int] = []
    cl_all: List[int] = []
    cr_all: List[int] = []
    ft_all: List[int] = []
    th_all: List[float] = []
    lp_all: List[float] = []

    cursor = 0
    for tr in modelo_json["trees"]:
        offsets.append(cursor)
        n = len(tr["children_left"])
        cl_all.extend(tr["children_left"])
        cr_all.extend(tr["children_right"])
        ft_all.extend(tr["feature"])
        th_all.extend(tr["threshold"])
        lp_all.extend(tr["leaf_proba"])
        cursor += n

    def _chunk_list(vals, per_line=20, fmt=str):
        lines = []
        for i in range(0, len(vals), per_line):
            lines.append("        " + ", ".join(fmt(v) for v in vals[i : i + per_line]))
        return ",\n".join(lines)

    feats_kt = ",\n".join(f'        "{f}"' for f in modelo_json["features"])
    platt = modelo_json["platt"]

    return f"""// Gerado automaticamente pelo pipeline RotaSegura (zero dependências externas)
package com.rotasegura.ml

import kotlin.math.exp
import kotlin.math.ln

object RotaSeguraFallDetector {{
    const val N_TREES: Int = {modelo_json["n_trees"]}
    const val N_FEATURES: Int = {modelo_json["n_features"]}
    const val DECISION_THRESHOLD: Double = {modelo_json["decision_threshold"]:.7f}
    const val PLATT_ENABLED: Boolean = {"true" if platt["enabled"] else "false"}
    const val PLATT_COEF: Double = {platt["coef"]:.10f}
    const val PLATT_INTERCEPT: Double = {platt["intercept"]:.10f}

    val FEATURE_NAMES: Array<String> = arrayOf(
{feats_kt}
    )

    private val TREE_OFFSETS = intArrayOf(
{_chunk_list(offsets, 20)}
    )

    private val CHILDREN_LEFT = intArrayOf(
{_chunk_list(cl_all, 24)}
    )

    private val CHILDREN_RIGHT = intArrayOf(
{_chunk_list(cr_all, 24)}
    )

    private val FEATURE_IDX = intArrayOf(
{_chunk_list(ft_all, 24)}
    )

    private val THRESHOLDS = doubleArrayOf(
{_chunk_list(th_all, 10, lambda v: f"{v:.7f}")}
    )

    private val LEAF_PROBAS = doubleArrayOf(
{_chunk_list(lp_all, 10, lambda v: f"{v:.7f}")}
    )

    fun predictProba(features: DoubleArray): Double {{
        require(features.size == N_FEATURES) {{
            "Esperado vetor de $N_FEATURES features, recebido ${{features.size}}"
        }}
        var acc = 0.0
        for (t in 0 until N_TREES) {{
            val off = TREE_OFFSETS[t]
            var node = 0
            while (CHILDREN_LEFT[off + node] != -1) {{
                val fIdx = FEATURE_IDX[off + node]
                node = if (features[fIdx] <= THRESHOLDS[off + node]) {{
                    CHILDREN_LEFT[off + node]
                }} else {{
                    CHILDREN_RIGHT[off + node]
                }}
            }}
            acc += LEAF_PROBAS[off + node]
        }}
        val raw = (acc / N_TREES).coerceIn(1e-6, 1.0 - 1e-6)
        if (!PLATT_ENABLED) return raw
        val logit = ln(raw / (1.0 - raw))
        val z = (PLATT_COEF * logit + PLATT_INTERCEPT).coerceIn(-60.0, 60.0)
        return 1.0 / (1.0 + exp(-z))
    }}

    fun isFall(features: DoubleArray, threshold: Double = DECISION_THRESHOLD): Boolean {{
        return predictProba(features) >= threshold
    }}
}}
"""


def _gerar_codigo_c99(modelo_json: Dict[str, Any]) -> str:
    """Gera header C99 autocontido (para embarcado, JNI ou iOS/C++)."""
    offsets: List[int] = []
    cl_all: List[int] = []
    cr_all: List[int] = []
    ft_all: List[int] = []
    th_all: List[float] = []
    lp_all: List[float] = []

    cursor = 0
    for tr in modelo_json["trees"]:
        offsets.append(cursor)
        n = len(tr["children_left"])
        cl_all.extend(tr["children_left"])
        cr_all.extend(tr["children_right"])
        ft_all.extend(tr["feature"])
        th_all.extend(tr["threshold"])
        lp_all.extend(tr["leaf_proba"])
        cursor += n

    def _chunk_list(vals, per_line=20, fmt=str):
        lines = []
        for i in range(0, len(vals), per_line):
            lines.append("    " + ", ".join(fmt(v) for v in vals[i : i + per_line]))
        return ",\n".join(lines)

    platt = modelo_json["platt"]
    n_nodes = len(cl_all)

    return f"""/* Gerado automaticamente pelo pipeline RotaSegura (C99 autocontido) */
#ifndef ROTASEGURA_MODEL_H
#define ROTASEGURA_MODEL_H

#include <math.h>

#define ROTASEGURA_N_TREES {modelo_json["n_trees"]}
#define ROTASEGURA_N_FEATURES {modelo_json["n_features"]}
#define ROTASEGURA_N_NODES {n_nodes}
#define ROTASEGURA_THRESHOLD {modelo_json["decision_threshold"]:.7f}
#define ROTASEGURA_PLATT_ENABLED {1 if platt["enabled"] else 0}
#define ROTASEGURA_PLATT_COEF {platt["coef"]:.10f}
#define ROTASEGURA_PLATT_INTERCEPT {platt["intercept"]:.10f}

static const int RS_TREE_OFFSETS[ROTASEGURA_N_TREES] = {{
{_chunk_list(offsets, 20)}
}};

static const int RS_CHILDREN_LEFT[ROTASEGURA_N_NODES] = {{
{_chunk_list(cl_all, 24)}
}};

static const int RS_CHILDREN_RIGHT[ROTASEGURA_N_NODES] = {{
{_chunk_list(cr_all, 24)}
}};

static const int RS_FEATURE_IDX[ROTASEGURA_N_NODES] = {{
{_chunk_list(ft_all, 24)}
}};

static const double RS_THRESHOLDS[ROTASEGURA_N_NODES] = {{
{_chunk_list(th_all, 10, lambda v: f"{v:.7f}")}
}};

static const double RS_LEAF_PROBAS[ROTASEGURA_N_NODES] = {{
{_chunk_list(lp_all, 10, lambda v: f"{v:.7f}")}
}};

static inline double rotasegura_predict_proba(const double *features) {{
    double acc = 0.0;
    for (int t = 0; t < ROTASEGURA_N_TREES; ++t) {{
        int off = RS_TREE_OFFSETS[t];
        int node = 0;
        while (RS_CHILDREN_LEFT[off + node] != -1) {{
            int f_idx = RS_FEATURE_IDX[off + node];
            if (features[f_idx] <= RS_THRESHOLDS[off + node]) {{
                node = RS_CHILDREN_LEFT[off + node];
            }} else {{
                node = RS_CHILDREN_RIGHT[off + node];
            }}
        }}
        acc += RS_LEAF_PROBAS[off + node];
    }}
    double raw = acc / (double)ROTASEGURA_N_TREES;
    if (raw < 1e-6) raw = 1e-6;
    if (raw > 1.0 - 1e-6) raw = 1.0 - 1e-6;
    if (!ROTASEGURA_PLATT_ENABLED) return raw;
    double logit = log(raw / (1.0 - raw));
    double z = ROTASEGURA_PLATT_COEF * logit + ROTASEGURA_PLATT_INTERCEPT;
    if (z > 60.0) z = 60.0;
    if (z < -60.0) z = -60.0;
    return 1.0 / (1.0 + exp(-z));
}}

static inline int rotasegura_is_fall(const double *features) {{
    return rotasegura_predict_proba(features) >= ROTASEGURA_THRESHOLD ? 1 : 0;
}}

#endif /* ROTASEGURA_MODEL_H */
"""


def exportar_modelo_embarcado(
    artefato_ou_caminho: Dict[str, Any] | Path | str,
    dest_dir: Path | str,
) -> Dict[str, Path]:
    """Exporta o modelo treinado para JSON portátil, Kotlin (Android) e C99."""
    artefato = (
        joblib.load(artefato_ou_caminho)
        if isinstance(artefato_ou_caminho, (str, Path))
        else artefato_ou_caminho
    )
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)

    modelo_json = extrair_modelo_portatil(artefato)
    p_json = dest / "rotasegura_model_portable.json"
    p_kt = dest / "RotaSeguraFallDetector.kt"
    p_c = dest / "rotasegura_model.h"

    p_json.write_text(json.dumps(modelo_json, indent=2), encoding="utf-8")
    p_kt.write_text(_gerar_codigo_kotlin(modelo_json), encoding="utf-8")
    p_c.write_text(_gerar_codigo_c99(modelo_json), encoding="utf-8")

    return {"json": p_json, "kotlin": p_kt, "c99": p_c}
