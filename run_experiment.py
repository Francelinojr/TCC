#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pipeline completo, executável e reproduzível — RotaSegura.

Conecta:
  1. Leitura dos sensores com alinhamento por tolerância e reamostragem anti-aliasing.
  2. Associação de anotações e exclusões por sessão (ex.: Quedas/Q(1)/anotacoes.csv) ou globais.
  3. Janelamento e rotulagem temporal por sobreposição de evento e exclusões.
  4. Validação cruzada agrupada por sessão (StratifiedGroupKFold) sem vazamento,
     com augmentation, seleção anti-viés, calibração e limiar ajustados exclusivamente no treino.
  5. Análise de erros OOF (sem descarte de erros do conjunto avaliado).
  6. Stress-test de robustez à vibração real.
  7. Exportação do modelo final calibrado, manifesto JSON e relatório Markdown.

Exemplos de uso:
  python run_experiment.py --data-dir ./Dataset --out-dir ./outputs
  python run_experiment.py --demo-synthetic --out-dir ./outputs_demo
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from rotasegura import __version__ as PKG_VERSION
from rotasegura.augmentation import BancoVibracao
from rotasegura.config import Config
from rotasegura.data_loader import (
    carregar_todas_gravacoes,
    localizar_dataset,
    resumir_qualidade_gravacoes,
)
from rotasegura.evaluation import (
    analisar_erros_oof,
    calcular_matriz_confusao,
    gerar_figuras_avaliacao,
    score_composto,
)
from rotasegura.features import montar_dataset
from rotasegura.modeling import (
    avaliar_robustez_vibracao,
    construir_modelos,
    treinar_e_salvar_modelo_final,
    validar_configuracao,
)

logger = logging.getLogger("rotasegura.pipeline")


def gerar_dataset_sintetico_demo(dest_dir: Path, seed: int = 42, n_normal: int = 6, n_quedas: int = 6) -> Path:
    """
    Gera um dataset sintético fisicamente plausível (com estrutura real Normal/ e
    Quedas/Q(k)/anotacoes.csv + exclusoes.csv) para testes de fumaça e reprodutibilidade.
    """
    rng = np.random.default_rng(seed)
    fs = 100.0
    (dest_dir / "Normal").mkdir(parents=True, exist_ok=True)
    (dest_dir / "Quedas").mkdir(parents=True, exist_ok=True)

    # Gravações Normal (pilotagem com vibração de 8-16 Hz e gravidade estável)
    for i in range(1, n_normal + 1):
        pasta = dest_dir / "Normal" / f"N({i})"
        pasta.mkdir(parents=True, exist_ok=True)
        dur = 18.0
        t = np.arange(0.0, dur, 1.0 / fs)
        n = len(t)
        vib_a = (
            1.4 * np.sin(2 * np.pi * rng.uniform(8.0, 14.0) * t)[:, None]
            + rng.normal(0.0, 0.35, size=(n, 3))
        )
        vib_g = (
            0.25 * np.sin(2 * np.pi * rng.uniform(8.0, 14.0) * t)[:, None]
            + rng.normal(0.0, 0.08, size=(n, 3))
        )
        gra = np.tile(np.array([0.0, 0.0, 9.81]), (n, 1)) + rng.normal(0.0, 0.05, size=(n, 3))

        for nome, arr in (("Accelerometer", vib_a), ("Gyroscope", vib_g), ("Gravity", gra)):
            pd.DataFrame({"seconds_elapsed": t, "x": arr[:, 0], "y": arr[:, 1], "z": arr[:, 2]}).to_csv(
                pasta / f"{nome}.csv", index=False
            )

    # Gravações Quedas com anotações por sessão (Q(1)/anotacoes.csv) e exclusão no final
    for i in range(1, n_quedas + 1):
        pasta = dest_dir / "Quedas" / f"Q({i})"
        pasta.mkdir(parents=True, exist_ok=True)
        dur = 16.0
        t = np.arange(0.0, dur, 1.0 / fs)
        n = len(t)
        e0 = float(rng.uniform(6.0, 8.0))
        e1 = e0 + float(rng.uniform(1.5, 2.2))

        acc = rng.normal(0.0, 0.25, size=(n, 3))
        gyr = rng.normal(0.0, 0.06, size=(n, 3))
        gra = np.tile(np.array([0.0, 0.0, 9.81]), (n, 1)) + rng.normal(0.0, 0.04, size=(n, 3))

        # Simula tombamento (rotação de ~80° na gravidade + pulso de impacto e giro)
        mask_ev = (t >= e0) & (t <= e1)
        idx_ev = np.where(mask_ev)[0]
        if len(idx_ev) > 0:
            prog = np.linspace(0.0, 1.0, len(idx_ev))
            theta = prog * np.deg2rad(80.0)
            pulso = np.sin(np.pi * prog)
            acc[idx_ev, 0] += 14.0 * pulso
            acc[idx_ev, 2] += 10.0 * pulso
            gyr[idx_ev, 1] += 4.5 * pulso
            gra[idx_ev, 0] = 9.81 * np.sin(theta)
            gra[idx_ev, 2] = 9.81 * np.cos(theta)
            after = t > e1
            gra[after, 0] = 9.81 * np.sin(np.deg2rad(80.0))
            gra[after, 2] = 9.81 * np.cos(np.deg2rad(80.0))

        for nome, arr in (("Accelerometer", acc), ("Gyroscope", gyr), ("Gravity", gra)):
            pd.DataFrame({"seconds_elapsed": t, "x": arr[:, 0], "y": arr[:, 1], "z": arr[:, 2]}).to_csv(
                pasta / f"{nome}.csv", index=False
            )

        pd.DataFrame([{"session_id": f"Quedas/Q({i})", "start_time": round(e0, 3), "end_time": round(e1, 3)}]).to_csv(
            pasta / "anotacoes.csv", index=False
        )
        pd.DataFrame([{"session_id": f"Quedas/Q({i})", "start_time": 14.5, "end_time": 16.0}]).to_csv(
            pasta / "exclusoes.csv", index=False
        )

    return dest_dir


def _df_para_markdown(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    """Converte DataFrame em tabela Markdown sem exigir a dependência opcional `tabulate`."""
    if df.empty:
        return "_(sem registros)_"
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = []
    for _, row in df.iterrows():
        vals = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                vals.append("NaN" if not np.isfinite(v) else format(float(v), floatfmt))
            else:
                vals.append(str(v))
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep, *rows])


def _caminho_relativo_seguro(p: Path) -> str:
    """Converte um caminho para POSIX relativo ao diretório atual (sem expor caminhos locais)."""
    try:
        rel = p.resolve().relative_to(Path.cwd().resolve())
        return rel.as_posix() or "."
    except ValueError:
        return p.name


def _formatar_relatorio_md(
    cfg: Config,
    data_dir: Path,
    qual_df: pd.DataFrame,
    base_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    vencedor: str,
    feats_consenso: List[str],
    thr_consenso: float,
    cm_df: pd.DataFrame,
    erros_janelas: pd.DataFrame,
    erros_eventos: pd.DataFrame,
    stress_df: Optional[pd.DataFrame],
) -> str:
    linhas = [
        "# Relatório de Experimento — RotaSegura\n",
        f"- **Versão do pacote**: `{PKG_VERSION}`",
        f"- **Dataset**: `{_caminho_relativo_seguro(data_dir)}`",
        f"- **Taxa de amostragem alvo**: `{cfg.fs} Hz` | **Janela**: `{cfg.janela_s}s` | **Passo**: `{cfg.passo_s}s`",
        f"- **Alinhamento**: `max_gap_s={cfg.max_gap_s}s`, `align_tol_s={cfg.align_tol_s}s`, `anti_aliasing={cfg.usar_anti_aliasing}`",
        f"- **Sintéticos**: `{cfg.incluir_sinteticos}` | **Calibração**: `{cfg.calibracao_metodo}` | **Sementes CV**: `{list(cfg.sementes_cv)}` | **Folds**: `{cfg.n_splits}`\n",
        "## 1. Resumo dos Dados e Anotações",
        f"- **Gravações carregadas**: {len(qual_df)} "
        f"(Normal={int((qual_df['origem'] == 'Normal').sum())}, "
        f"Quedas={int((qual_df['origem'] == 'Quedas').sum())}, "
        f"Sinteticos={int((qual_df['origem'] == 'Sinteticos').sum())})",
        f"- **Fontes de anotação**: `{qual_df['fonte_anotacao'].value_counts().to_dict()}`",
        f"- **Janelas totais**: {len(base_df)} "
        f"(Positivas={int(((~base_df['excluida']) & (~base_df['ambigua']) & (base_df['y'] == 1)).sum())}, "
        f"Negativas={int(((~base_df['excluida']) & (~base_df['ambigua']) & (base_df['y'] == 0)).sum())}, "
        f"Ambíguas={int(base_df['ambigua'].sum())}, "
        f"Excluídas={int(base_df['excluida'].sum())})\n",
        "## 2. Comparação de Modelos (StratifiedGroupKFold sem vazamento)",
    ]

    cols_show = [
        "modelo", "score_composto", "AP_mean", "AP_so_quedas_mean",
        "f1_mean", "recall_evento_mean", "FA_por_hora_mean", "brier_mean", "ece_mean",
    ]
    cols_exist = [c for c in cols_show if c in comp_df.columns]
    linhas.append(_df_para_markdown(comp_df[cols_exist], floatfmt=".4f"))
    linhas.append("")
    linhas.append(f"### Modelo Vencedor: `{vencedor}`")
    linhas.append(f"- **Limiar de consenso (mediana dos folds)**: `{thr_consenso:.4f}`")
    linhas.append(f"- **Features de consenso ({len(feats_consenso)})**: `{', '.join(feats_consenso)}`\n")

    linhas.append("## 3. Matriz de Confusão OOF (Modelo Vencedor)")
    linhas.append(_df_para_markdown(cm_df.reset_index().rename(columns={"index": "Classe Real"}), floatfmt=".0f"))
    linhas.append("")

    linhas.append("## 4. Análise de Erros OOF (sem descarte de amostras)")
    n_fp = int((erros_janelas["tipo_erro"] == "FP").sum()) if not erros_janelas.empty else 0
    n_fn = int((erros_janelas["tipo_erro"] == "FN").sum()) if not erros_janelas.empty else 0
    n_ev_miss = int((~erros_eventos["detectado"]).sum()) if not erros_eventos.empty else 0
    linhas.append(f"- **Janelas com erro OOF**: FP={n_fp}, FN={n_fn}")
    linhas.append(f"- **Eventos de queda não detectados**: {n_ev_miss} de {len(erros_eventos)}\n")

    if stress_df is not None and not stress_df.empty:
        linhas.append("## 5. Stress-Test de Robustez à Vibração")
        s_cols = [c for c in ["modelo", "k", "AP", "f1", "recall_evento", "FA_por_hora", "brier", "ece"] if c in stress_df.columns]
        linhas.append(_df_para_markdown(stress_df[s_cols], floatfmt=".4f"))
        linhas.append("")

    return "\n".join(linhas)


def run_pipeline(
    data_dir: Optional[str | Path] = None,
    out_dir: str | Path = "outputs",
    cfg: Optional[Config] = None,
    modelos_selecionados: Optional[Sequence[str]] = None,
    usar_selecao_anti_vies: bool = True,
    usar_augment: bool = True,
    usar_pesos_contexto: bool = True,
    apenas_invariantes: bool = True,
    executar_stress_test: bool = True,
    demo_synthetic: bool = False,
) -> Dict[str, Any]:
    """Executa o pipeline completo de ponta a ponta e retorna o manifesto de resultados."""
    t_ini = time.time()
    out_path = Path(out_dir)
    metrics_dir = out_path / "metrics"
    figures_dir = out_path / "figures"
    predictions_dir = out_path / "predictions"
    models_dir = out_path / "models"
    for d in (out_path, metrics_dir, figures_dir, predictions_dir, models_dir):
        d.mkdir(parents=True, exist_ok=True)
    cfg = cfg or Config()

    if demo_synthetic:
        dataset_path = gerar_dataset_sintetico_demo(out_path / "synthetic_dataset", seed=cfg.random_state)
        logger.info("Dataset sintético de demonstração gerado em: %s", dataset_path.resolve())
    else:
        dataset_path = localizar_dataset(str(data_dir) if data_dir is not None else None)
        logger.info("Dataset localizado em: %s", dataset_path.resolve())

    # 1. Leitura e auditoria de qualidade + anotações
    gravacoes = carregar_todas_gravacoes(dataset_path, cfg, quebrar_em_gaps=True)
    if not gravacoes:
        raise RuntimeError(f"Nenhuma gravação válida encontrada em {dataset_path}.")
    qual_df = resumir_qualidade_gravacoes(gravacoes)
    qual_df.to_csv(metrics_dir / "01_qualidade_e_anotacoes.csv", index=False, encoding="utf-8-sig")

    eventos_mapa: Dict[str, List[Tuple[float, float]]] = {
        g.sid: list(g.eventos) for g in gravacoes if g.origem in {"Quedas", "Sinteticos"} and g.eventos
    }

    # 2. Janelamento e rotulagem temporal
    base_df, candidate_cols = montar_dataset(gravacoes, cfg, apenas_invariantes=apenas_invariantes)
    logger.info(
        "Dataset janelado: %d janelas, %d features candidatas, %d sessões.",
        len(base_df),
        len(candidate_cols),
        base_df["session_id"].nunique(),
    )

    # 3. Validação cruzada agrupada por sessão (sem vazamento)
    banco_vib = BancoVibracao(gravacoes, cfg) if usar_augment else None
    todos_modelos = construir_modelos(cfg)
    nomes_modelos = list(modelos_selecionados) if modelos_selecionados else list(todos_modelos.keys())

    resultados_modelos = {}
    linhas_comp = []
    partes_folds = []
    partes_sementes = []

    for nome in nomes_modelos:
        if nome not in todos_modelos:
            raise ValueError(f"Modelo desconhecido '{nome}'. Disponíveis: {list(todos_modelos.keys())}")
        logger.info("Validando modelo '%s' via StratifiedGroupKFold...", nome)
        res = validar_configuracao(
            base_df=base_df,
            candidate_cols=candidate_cols,
            eventos=eventos_mapa,
            cfg=cfg,
            modelo_fn=todos_modelos[nome],
            usar_selecao_anti_vies=usar_selecao_anti_vies,
            usar_pesos_contexto=usar_pesos_contexto,
            banco_vib=banco_vib,
            apenas_invariantes=apenas_invariantes,
            calibrar_e_otimizar=cfg.usar_calibracao_e_limiar,
        )
        resultados_modelos[nome] = res

        ms = res.metricas_por_semente.copy()
        ms.insert(0, "modelo", nome)
        partes_sementes.append(ms)

        mf = res.metricas_por_fold.copy()
        mf.insert(0, "modelo", nome)
        partes_folds.append(mf)

        sc = score_composto(res.metricas_por_semente)
        linha = {"modelo": nome, "score_composto": sc, "limiar_consenso": res.limiar_consenso, "n_features_consenso": len(res.features_consenso)}
        for col in ("AP", "AUC", "AP_so_quedas", "f1", "precisao", "recall_janela", "recall_evento", "FA_por_hora", "brier", "ece"):
            if col in res.metricas_por_semente.columns:
                linha[f"{col}_mean"] = float(res.metricas_por_semente[col].mean())
                linha[f"{col}_std"] = float(res.metricas_por_semente[col].std(ddof=0))
        linhas_comp.append(linha)

    comp_df = pd.DataFrame(linhas_comp).sort_values("score_composto", ascending=False).reset_index(drop=True)
    comp_df.to_csv(metrics_dir / "02_comparacao_modelos.csv", index=False, encoding="utf-8-sig")
    pd.concat(partes_folds, ignore_index=True).to_csv(metrics_dir / "03_metricas_por_fold.csv", index=False, encoding="utf-8-sig")
    pd.concat(partes_sementes, ignore_index=True).to_csv(metrics_dir / "04_metricas_por_semente.csv", index=False, encoding="utf-8-sig")

    vencedor = str(comp_df.iloc[0]["modelo"])
    res_venc = resultados_modelos[vencedor]
    logger.info("Modelo vencedor: %s (score_composto=%.4f)", vencedor, float(comp_df.iloc[0]["score_composto"]))

    # 4. Matriz de confusão, figuras e análise de erros OOF (erros são auditados, nunca descartados)
    cm_df = calcular_matriz_confusao(res_venc.oof_predicoes, thr=None)
    cm_df.to_csv(metrics_dir / "05_matriz_confusao.csv", encoding="utf-8-sig")
    figuras_geradas = gerar_figuras_avaliacao(res_venc.oof_predicoes, figures_dir, vencedor, cfg, thr=None)

    erros_janelas, erros_eventos = analisar_erros_oof(res_venc.oof_predicoes, eventos_mapa, cfg, thr=None)
    erros_janelas.to_csv(predictions_dir / "analise_erros_janelas.csv", index=False, encoding="utf-8-sig")
    erros_eventos.to_csv(predictions_dir / "analise_erros_eventos.csv", index=False, encoding="utf-8-sig")
    res_venc.oof_predicoes.to_csv(predictions_dir / "predicoes_oof_vencedor.csv", index=False, encoding="utf-8-sig")

    # 5. Stress-test de vibração
    stress_df = None
    if executar_stress_test:
        logger.info("Executando stress-test de robustez à vibração para '%s'...", vencedor)
        stress_df = avaliar_robustez_vibracao(
            base_df=base_df[base_df["origem"] != "Sinteticos"].reset_index(drop=True)
            if cfg.incluir_sinteticos == "apenas_treino"
            else base_df,
            candidate_cols=candidate_cols,
            gravacoes=gravacoes,
            eventos=eventos_mapa,
            cfg=cfg,
            modelo_fn=todos_modelos[vencedor],
            nome_modelo=vencedor,
            usar_selecao_anti_vies=usar_selecao_anti_vies,
            usar_pesos_contexto=usar_pesos_contexto,
            usar_augment=usar_augment,
            apenas_invariantes=apenas_invariantes,
            calibrar_e_otimizar=cfg.usar_calibracao_e_limiar,
        )
        stress_df.to_csv(metrics_dir / "07_stress_test_vibracao.csv", index=False, encoding="utf-8-sig")

    # 6. Treinamento e exportação do modelo final
    modelo_path = models_dir / "modelo_final.joblib"
    artefato = treinar_e_salvar_modelo_final(
        base_df=base_df,
        cols_consenso=res_venc.features_consenso,
        gravacoes=gravacoes,
        eventos=eventos_mapa,
        cfg=cfg,
        modelo_fn=todos_modelos[vencedor],
        caminho_saida=modelo_path,
        nome_modelo=vencedor,
        usar_augment=usar_augment,
        usar_pesos_contexto=usar_pesos_contexto,
        apenas_invariantes=apenas_invariantes,
    )

    # 7. Manifesto e relatório Markdown
    relatorio_md = _formatar_relatorio_md(
        cfg=cfg,
        data_dir=dataset_path,
        qual_df=qual_df,
        base_df=base_df,
        comp_df=comp_df,
        vencedor=vencedor,
        feats_consenso=res_venc.features_consenso,
        thr_consenso=res_venc.limiar_consenso,
        cm_df=cm_df,
        erros_janelas=erros_janelas,
        erros_eventos=erros_eventos,
        stress_df=stress_df,
    )
    (out_path / "relatorio_experimento.md").write_text(relatorio_md, encoding="utf-8")

    manifesto = {
        "versao_pacote": PKG_VERSION,
        "dataset": _caminho_relativo_seguro(dataset_path),
        "out_dir": _caminho_relativo_seguro(out_path),
        "tempo_execucao_s": round(time.time() - t_ini, 2),
        "modelo_vencedor": vencedor,
        "score_composto_vencedor": float(comp_df.iloc[0]["score_composto"]),
        "limiar_consenso": res_venc.limiar_consenso,
        "limiar_modelo_final": float(artefato["threshold"]),
        "features_consenso": res_venc.features_consenso,
        "matriz_confusao_oof": cm_df.to_dict(),
        "figuras_geradas": [_caminho_relativo_seguro(p) for p in figuras_geradas],
        "config": cfg.to_dict(),
        "metadata_modelo_final": artefato["metadata"],
        "artefato_modelo": _caminho_relativo_seguro(modelo_path),
    }
    (models_dir / "manifesto_experimento.json").write_text(
        json.dumps(manifesto, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    logger.info("Pipeline concluído em %.2fs. Artefatos em: %s", manifesto["tempo_execucao_s"], out_path.resolve())
    return manifesto


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pipeline executável e reproduzível — RotaSegura")
    parser.add_argument("--data-dir", type=str, default=None, help="Diretório do dataset contendo Normal/ e Quedas/")
    parser.add_argument("--out-dir", type=str, default="outputs", help="Diretório de saída dos artefatos e relatórios")
    parser.add_argument("--demo-synthetic", action="store_true", help="Gera dataset sintético e executa pipeline completo")
    parser.add_argument("--n-splits", type=int, default=5, help="Número de folds do StratifiedGroupKFold")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="Sementes para CV repetido")
    parser.add_argument("--random-state", type=int, default=42, help="Semente global de reprodutibilidade")
    parser.add_argument("--calibracao", choices=["platt", "isotonic", "none"], default="platt", help="Método de calibração")
    parser.add_argument(
        "--incluir-sinteticos",
        choices=["ignorar", "apenas_treino", "incluir"],
        default="ignorar",
        help="Como tratar a pasta opcional Sinteticos/ (padrão seguro: ignorar)",
    )
    parser.add_argument("--models", type=str, nargs="+", default=None, help="Subconjunto de modelos (ex.: LogReg_L2 RF_Rasa_Regularizada)")
    parser.add_argument("--no-augment", action="store_true", help="Desativa augmentation de vibração no treino")
    parser.add_argument("--no-selection", action="store_true", help="Desativa seleção anti-viés de features")
    parser.add_argument("--skip-stress-test", action="store_true", help="Pula stress-test de robustez à vibração")
    parser.add_argument("--verbose", action="store_true", help="Ativa logs detalhados (DEBUG)")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    cfg = Config(
        n_splits=args.n_splits,
        sementes_cv=tuple(args.seeds),
        random_state=args.random_state,
        calibracao_metodo=args.calibracao,
        incluir_sinteticos=args.incluir_sinteticos,
        usar_calibracao_e_limiar=(args.calibracao != "none"),
    )
    run_pipeline(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        cfg=cfg,
        modelos_selecionados=args.models,
        usar_selecao_anti_vies=not args.no_selection,
        usar_augment=not args.no_augment,
        executar_stress_test=not args.skip_stress_test,
        demo_synthetic=args.demo_synthetic,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
