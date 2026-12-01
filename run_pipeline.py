#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ponto de entrada do pipeline incremental RotaSegura v3
(A: Sub-5Hz + B: Delta Gravidade Deadzone 15° & Seleção Pós-Augment + C: Limiar Otimizado k=0 & k=1).

Uso:
    python run_pipeline.py --data-dir ./Dataset --out-dir ./pipeline_outputs_v3
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.augmentation import BancoVibracao
from src.config import Config
from src.features import montar_dataset
from src.io_data import carregar_todas_gravacoes, localizar_dataset
from src.metrics import score_composto
from src.train import (
    avaliar_robustez_vibracao,
    construir_modelos,
    treinar_e_salvar_modelo_final,
    validar_configuracao,
)


def _resumir_linha(nome: str, df_res: pd.DataFrame, n_feats: int, thr: float) -> dict:
    return {
        "etapa_modelo": nome,
        "n_features": n_feats,
        "limiar_mediano": round(thr, 3),
        "f1": f"{df_res['f1'].mean():.3f} ± {df_res['f1'].std():.3f}",
        "recall_evento": f"{df_res['recall_evento'].mean():.3f} ± {df_res['recall_evento'].std():.3f}",
        "AP_global": f"{df_res['AP'].mean():.3f} ± {df_res['AP'].std():.3f}",
        "AP_so_quedas": f"{df_res['AP_so_quedas'].mean():.3f} ± {df_res['AP_so_quedas'].std():.3f}",
        "FA_por_hora": round(float(df_res["FA_por_hora"].mean()), 2),
        "score_composto": round(score_composto(df_res), 4),
    }


def main():
    parser = argparse.ArgumentParser(description="Pipeline incremental anti-overfitting v3 — RotaSegura")
    parser.add_argument("--data-dir", type=str, default=None, help="Caminho para Dataset/Datasetog")
    parser.add_argument("--out-dir", type=str, default="pipeline_outputs_v3", help="Diretório de saída")
    parser.add_argument("--fast", action="store_true", help="Execução rápida (1 semente CV) para teste")
    args = parser.parse_args()

    t0 = time.time()
    cfg = Config(sementes_cv=(0,)) if args.fast else Config()
    data_dir = localizar_dataset(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Carregando gravações com segmentação anti-gap (> {cfg.max_gap_s*1000:.0f} ms)...")
    gravacoes = carregar_todas_gravacoes(data_dir, cfg, quebrar_em_gaps=True)
    eventos = {g.sid: g.evento for g in gravacoes if g.evento is not None}
    total_gaps = sum(g.n_gaps_removidos for g in gravacoes)
    print(f"  {len(gravacoes)} gravações carregadas | {total_gaps} gaps isolados com sucesso.")

    print(f"[2/4] Extraindo janelas (invariantes + sub-5Hz + delta_gra deadzone {cfg.deadzone_gra_deg:.0f}° + bandas)...")
    data_inv, feats_inv = montar_dataset(gravacoes, cfg, apenas_invariantes=True)
    base_inv = data_inv[~data_inv["excluida"]].reset_index(drop=True)
    print(f"  {len(base_inv):,} janelas utilizáveis | {len(feats_inv)} features candidatas invariantes.")

    banco_vib = BancoVibracao(gravacoes, cfg)
    rf_profunda = lambda: RandomForestClassifier(
        n_estimators=200, class_weight="balanced_subsample", n_jobs=-1, random_state=cfg.random_state
    )

    print("[3/4] Executando benchmark incremental (Etapa 1 -> Etapa 1+2 -> Etapa 1+2+3 calibrados k=0+k=1)...")
    tabela = []

    res_e1, feats_e1, thr_e1 = validar_configuracao(
        base_inv, feats_inv, eventos, cfg,
        modelo_fn=rf_profunda,
        usar_selecao_anti_vies=True,
        usar_pesos_contexto=False,
        banco_vib=None,
        calibrar_e_otimizar=False,
    )
    tabela.append(_resumir_linha("Etapa 1: Anti-gap + Sub-5Hz + Deadzone (RF padrão)", res_e1, len(feats_e1), thr_e1))

    res_e2, feats_e2, thr_e2 = validar_configuracao(
        base_inv, feats_inv, eventos, cfg,
        modelo_fn=rf_profunda,
        usar_selecao_anti_vies=True,
        usar_pesos_contexto=True,
        banco_vib=banco_vib,
        calibrar_e_otimizar=cfg.usar_calibracao_e_limiar,
    )
    tabela.append(_resumir_linha("Etapa 1+2: + Seleção Pós-Aug + Calibração k0/k1 (RF)", res_e2, len(feats_e2), thr_e2))

    modelos_e3 = construir_modelos(cfg)
    melhor_nome, melhor_score, melhor_feats, melhor_thr = None, -1e9, feats_e2, thr_e2
    feats_por_modelo = {}

    for nome_m, m_fn in modelos_e3.items():
        res_m, feats_m, thr_m = validar_configuracao(
            base_inv, feats_inv, eventos, cfg,
            modelo_fn=m_fn,
            usar_selecao_anti_vies=True,
            usar_pesos_contexto=True,
            banco_vib=banco_vib,
            calibrar_e_otimizar=cfg.usar_calibracao_e_limiar,
        )
        feats_por_modelo[nome_m] = feats_m
        tabela.append(_resumir_linha(f"Etapa 1+2+3: {nome_m}", res_m, len(feats_m), thr_m))
        sc = score_composto(res_m)
        if sc > melhor_score:
            melhor_score = sc
            melhor_nome = nome_m
            melhor_feats = feats_m
            melhor_thr = thr_m

    tab_df = pd.DataFrame(tabela)
    tab_df.to_csv(out_dir / "01_benchmark_incremental.csv", index=False, encoding="utf-8-sig")
    print("\nBenchmark Incremental:")
    print(tab_df.to_string(index=False))

    print("\n[4/4] Avaliando robustez à vibração para TODOS os 3 modelos da Etapa 3...")
    vib_partes = []
    for nome_m, m_fn in modelos_e3.items():
        vdf = avaliar_robustez_vibracao(
            base_inv, feats_por_modelo[nome_m], gravacoes, eventos, cfg,
            modelo_fn=m_fn,
            nome_modelo=nome_m,
            usar_pesos_contexto=True,
            usar_augment=True,
            calibrar_e_otimizar=cfg.usar_calibracao_e_limiar,
        )
        vib_partes.append(vdf)

    vib_all = pd.concat(vib_partes, ignore_index=True)
    vib_all.to_csv(out_dir / "02_robustez_vibracao_todos_modelos.csv", index=False, encoding="utf-8-sig")
    print("\nRobustez à vibração (recall_evento por k):")
    print(vib_all.pivot(index="modelo", columns="k", values="recall_evento").round(3).to_string())
    print("\nRobustez à vibração (F1 por k):")
    print(vib_all.pivot(index="modelo", columns="k", values="f1").round(3).to_string())
    print("\nFalsos alarmes/hora (k=0.0):")
    print(vib_all[vib_all["k"] == 0.0][["modelo", "limiar", "FA_por_hora"]].round(3).to_string(index=False))

    print(f"\nTreinando e salvando modelo vencedor ({melhor_nome}, score={melhor_score:.4f})...")
    artefato = treinar_e_salvar_modelo_final(
        base_inv, melhor_feats, gravacoes, eventos, cfg,
        modelo_fn=modelos_e3[melhor_nome],
        caminho_saida=out_dir / "rotasegura_modelo_final.joblib",
    )
    with open(out_dir / "03_features_selecionadas_consenso.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "melhor_modelo": melhor_nome,
                "score_composto": round(melhor_score, 4),
                "limiar_cv_mediano": round(melhor_thr, 4),
                "limiar_modelo_final": round(float(artefato["threshold"]), 4),
                "features": melhor_feats,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(f"\nPipeline v3 concluído em {time.time() - t0:.1f}s. Saídas em: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
