from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from rotasegura.annotations import mapear_anotacoes_dataset
from rotasegura.augmentation import BancoVibracao
from rotasegura.config import CANAIS_INVARIANTES, PARES_CORR_INVARIANTES, Config
from rotasegura.data_loader import carregar_gravacao, carregar_todas_gravacoes
from rotasegura.evaluation import (
    analisar_erros_oof,
    avaliar_predicoes,
    avaliar_predicoes_com_debounce,
    calcular_ece,
    calcular_matriz_confusao,
)
from rotasegura.export_embedded import exportar_modelo_embarcado, extrair_modelo_portatil, predict_proba_portatil
from rotasegura.features import (
    _calcular_estatisticas_janelas,
    extrair_features_gravacao,
    extrair_features_selecionadas_janela,
    montar_dataset,
)
from rotasegura.modeling import construir_modelos, treinar_modelo_com_calibracao, validar_configuracao
from rotasegura.preprocessing import extrair_canais_bloco
from rotasegura.realtime import DetectorTempoReal
from rotasegura.windowing import rotular_janelas_temporais
from run_experiment import gerar_dataset_sintetico_demo, run_pipeline


def _escrever_sensores(pasta: Path, t: np.ndarray, acc: np.ndarray, gyr: np.ndarray, gra: np.ndarray) -> None:
    pasta.mkdir(parents=True, exist_ok=True)
    for nome, arr in (("Accelerometer", acc), ("Gyroscope", gyr), ("Gravity", gra)):
        pd.DataFrame({"seconds_elapsed": t, "x": arr[:, 0], "y": arr[:, 1], "z": arr[:, 2]}).to_csv(
            pasta / f"{nome}.csv", index=False
        )


class TestRotaSeguraPipeline(unittest.TestCase):
    def test_associacao_anotacoes_por_sessao_e_global(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "Dataset"
            t = np.arange(0.0, 12.0, 0.01)
            zeros = np.zeros((len(t), 3))
            gra = np.tile(np.array([0.0, 0.0, 9.81]), (len(t), 1))

            # 1. Normal (incluindo espaço no nome da pasta, como 'N (1)')
            _escrever_sensores(root / "Normal" / "N (1)", t, zeros, zeros, gra)

            # 2. Queda com anotação e exclusão DENTRO da pasta Q(1)
            q1 = root / "Quedas" / "Q(1)"
            _escrever_sensores(q1, t, zeros, zeros, gra)
            pd.DataFrame([{"start_time": 4.0, "end_time": 6.0}]).to_csv(q1 / "anotacoes.csv", index=False)
            pd.DataFrame([{"start_time": 10.0, "end_time": 11.5}]).to_csv(q1 / "exclusoes.csv", index=False)

            # 3. Sinteticos/S(1) com anotação local
            s1 = root / "Sinteticos" / "S(1)"
            _escrever_sensores(s1, t, zeros, zeros, gra)
            pd.DataFrame([{"start_time": 2.0, "end_time": 4.0}]).to_csv(s1 / "anotacoes.csv", index=False)

            # 3. Queda com anotação no CSV GLOBAL por nome da pasta e por timestamp
            q2 = root / "Quedas" / "Q(2)"
            _escrever_sensores(q2, t, zeros, zeros, gra)
            q3 = root / "Quedas" / "queda_2025_03_04_12_30_45"
            _escrever_sensores(q3, t, zeros, zeros, gra)

            # 4. Queda SEM anotação (não pode ser rotulada nem como evento nem como negativo)
            q4 = root / "Quedas" / "Q(sem_anot)"
            _escrever_sensores(q4, t, zeros, zeros, gra)

            pd.DataFrame([
                {"session_id": "Quedas/Q(2)", "start_time": 3.0, "end_time": 5.0},
                {"session_id": "2025-03-04_12-30-45", "start_time": 5.0, "end_time": 7.0},
            ]).to_csv(root / "Quedas" / "anotacoes.csv", index=False)

            eventos, exclusoes, fontes = mapear_anotacoes_dataset(root)
            self.assertEqual(eventos["Q(1)"], [(4.0, 6.0)])
            self.assertEqual(exclusoes["Q(1)"], [(10.0, 11.5)])
            self.assertEqual(fontes["Q(1)"], "sessao")
            self.assertEqual(eventos["Q(2)"], [(3.0, 5.0)])
            self.assertEqual(fontes["Q(2)"], "global")
            self.assertEqual(eventos["queda_2025_03_04_12_30_45"], [(5.0, 7.0)])
            self.assertEqual(fontes["queda_2025_03_04_12_30_45"], "global")
            self.assertEqual(eventos["S(1)"], [(2.0, 4.0)])
            self.assertEqual(fontes["S(1)"], "sessao")
            self.assertEqual(fontes["Q(sem_anot)"], "ausente")

            cfg = Config()
            gravs = carregar_todas_gravacoes(root, cfg)
            by_sid = {g.sid: g for g in gravs}
            self.assertIsNotNone(extrair_features_gravacao(by_sid["Q(1)"], cfg))
            # Queda sem anotação deve ser ignorada no janelamento supervisionado
            self.assertIsNone(extrair_features_gravacao(by_sid["Q(sem_anot)"], cfg))

    def test_rotulagem_temporal_eventos_ambiguidade_exclusoes(self):
        cfg = Config(janela_s=2.0, passo_s=1.0, sobreposicao_min=0.5)
        t0 = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        # Evento [3.5, 5.5] (2s -> limiar 1.0s), segundo evento [8.0, 9.5] (1.5s -> limiar 0.75s)
        # Exclusão [0.5, 1.2]
        y, exc, amb = rotular_janelas_temporais(
            t0, cfg, eventos=[(3.5, 5.5), (8.0, 9.5)], exclusoes=[(0.5, 1.2)]
        )
        # Janelas [0,2] e [1,3] sobrepõem exclusão [0.5, 1.2]
        self.assertTrue(exc[0] and exc[1])
        self.assertFalse(exc[2])
        # Janela [2,4] tem 0.5s de sobreposição (<1.0s) -> ambígua
        self.assertEqual(y[2], 0)
        self.assertTrue(amb[2])
        # Janelas [3,5] (1.5s), [4,6] (1.5s) -> positivas
        self.assertEqual(y[3], 1)
        self.assertEqual(y[4], 1)
        self.assertFalse(amb[3] or amb[4])
        # Janela [5,7] tem 0.5s de sobreposição -> ambígua
        self.assertEqual(y[5], 0)
        self.assertTrue(amb[5])
        # Janela [6,8] -> negativa limpa
        self.assertEqual(y[6], 0)
        self.assertFalse(amb[6])
        # Janela [7,9] sobrepõe [8.0, 9.5] por 1.0s >= 0.75s -> positiva
        self.assertEqual(y[7], 1)
        self.assertEqual(y[8], 1)

    def test_alinhamento_gaps_anti_aliasing_e_trechos_congelados(self):
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp) / "Q(aa)"
            # 200 Hz com tom de 75 Hz (acima de Nyquist=50 Hz para fs=100 Hz) + gap de 0.3s
            t1 = np.arange(0.0, 4.0, 0.005)
            t2 = np.arange(4.3, 8.3, 0.005)
            t = np.concatenate([t1, t2])
            sig_75hz = np.sin(2 * np.pi * 75.0 * t)
            acc = np.column_stack([sig_75hz, np.zeros_like(t), np.zeros_like(t)])
            gyr = np.zeros((len(t), 3))
            # Trecho congelado de 25 amostras no meio do bloco 1 (NÃO deve apagar linhas)
            gyr[100:125] = 0.123
            gra = np.tile(np.array([0.0, 0.0, 9.81]), (len(t), 1))
            _escrever_sensores(pasta, t, acc, gyr, gra)

            cfg_aa = Config(fs=100.0, max_gap_s=0.05, align_tol_s=0.05, usar_anti_aliasing=True)
            g_aa = carregar_gravacao(pasta, "Quedas", cfg_aa, eventos=[(1.0, 2.5)])
            self.assertIsNotNone(g_aa)
            # Gap de 0.3s deve quebrar em 2 blocos contínuos
            self.assertEqual(len(g_aa.blocos), 2)
            self.assertEqual(g_aa.n_gaps_removidos, 1)
            # Anti-aliasing deve ter sido aplicado e atenuado fortemente o tom de 75 Hz
            self.assertTrue(g_aa.qualidade_sensores["Accelerometer"].anti_aliasing_aplicado)
            rms_aa = float(np.sqrt(np.mean(g_aa.blocos[0].acc[20:-20, 0] ** 2)))
            self.assertLess(rms_aa, 0.15)
            # Trecho congelado deve ser diagnosticado sem comprimir a grade temporal
            self.assertGreaterEqual(g_aa.qualidade_sensores["Gyroscope"].n_trechos_congelados, 1)
            self.assertAlmostEqual(g_aa.blocos[0].t[-1] - g_aa.blocos[0].t[0], 3.99, delta=0.03)

    def test_zero_vazamento_banco_vibracao_e_cv(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds = gerar_dataset_sintetico_demo(Path(tmp) / "ds", seed=7, n_normal=4, n_quedas=4)
            cfg = Config(n_splits=2, n_splits_interno=2, sementes_cv=(0,), aug_copias=1)
            gravs = carregar_todas_gravacoes(ds, cfg)
            banco = BancoVibracao(gravs, cfg)

            # Guarda explícita contra sessões proibidas
            with self.assertRaises(ValueError):
                banco.obter_banco({"N(1)", "N(2)"}, sids_proibidos={"N(2)"})
            with self.assertRaises(ValueError):
                banco.gerar_augment_treino({"N(1)", "Q(1)"}, semente=0, sids_proibidos={"Q(1)"})

            base_df, cols = montar_dataset(gravs, cfg)
            eventos = {g.sid: g.eventos for g in gravs if g.origem == "Quedas" and g.eventos}
            modelos = construir_modelos(cfg)

            with self.assertRaises(ValueError):
                treinar_modelo_com_calibracao(
                    trd_real=base_df,
                    cols=cols,
                    eventos=eventos,
                    cfg=cfg,
                    modelo_fn=modelos["LogReg_L2"],
                    semente=0,
                    sids_proibidos={"Q(1)"},
                )

            res = validar_configuracao(
                base_df=base_df,
                candidate_cols=cols,
                eventos=eventos,
                cfg=cfg,
                modelo_fn=modelos["LogReg_L2"],
                banco_vib=banco,
            )
            # Nenhuma janela de avaliação deve ser descartada (sem filtragem de erros OOF)
            n_validas = int(((~base_df["excluida"]) & (~base_df["ambigua"])).sum())
            self.assertEqual(int(res.metricas_por_semente["n_janelas_avaliadas"].iloc[0]), n_validas)
            # Predições OOF devem ter exatamente o mesmo número de janelas reais (sem augment no teste)
            self.assertEqual(len(res.oof_predicoes), len(base_df))
            self.assertTrue(res.oof_predicoes["p"].notna().all())
            self.assertTrue(res.oof_predicoes["thr"].notna().all())
            # Métricas de calibração presentes e finitas
            self.assertTrue(np.isfinite(res.metricas_por_semente["brier"].iloc[0]))
            self.assertTrue(np.isfinite(res.metricas_por_semente["ece"].iloc[0]))

            # Análise de erros OOF funciona sem alterar o DataFrame original
            ej, ee = analisar_erros_oof(res.oof_predicoes, eventos, cfg, thr=None)
            self.assertEqual(len(ee), len(eventos))
            self.assertLessEqual(len(ej), n_validas)

    def test_metricas_ece_e_limiar_por_fold(self):
        cfg = Config()
        ece_perf = calcular_ece(np.array([0, 0, 1, 1]), np.array([0.0, 0.0, 1.0, 1.0]))
        self.assertAlmostEqual(ece_perf, 0.0, places=6)

        df = pd.DataFrame({
            "session_id": ["N(1)", "N(1)", "Q(1)", "Q(1)"],
            "origem": ["Normal", "Normal", "Quedas", "Quedas"],
            "t0": [0.0, 1.0, 0.0, 4.0],
            "t1": [2.0, 3.0, 2.0, 6.0],
            "y": [0, 0, 0, 1],
            "ambigua": [False, False, False, False],
            "excluida": [False, False, False, False],
            "p": [0.2, 0.4, 0.3, 0.7],
            "thr": [0.5, 0.5, 0.6, 0.6],
        })
        m = avaliar_predicoes(df, {"Q(1)": [(4.0, 6.0)]}, cfg, thr=None)
        self.assertEqual(m["tp"], 1)
        self.assertEqual(m["fp"], 0)
        self.assertEqual(m["fn"], 0)
        self.assertEqual(m["recall_evento"], 1.0)
        self.assertEqual(m["alarmes_falsos_corrida"], 0.0)
        cm = calcular_matriz_confusao(df, thr=None)
        self.assertEqual(int(cm.iloc[0, 0]), 3)
        self.assertEqual(int(cm.iloc[1, 1]), 1)

    def test_sinteticos_apenas_no_treino(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds = gerar_dataset_sintetico_demo(Path(tmp) / "ds", seed=11, n_normal=4, n_quedas=4)
            # Copia uma queda para Sinteticos/S(1)
            t = np.arange(0.0, 12.0, 0.01)
            zeros = np.zeros((len(t), 3))
            gra = np.tile(np.array([0.0, 0.0, 9.81]), (len(t), 1))
            s1 = ds / "Sinteticos" / "S(1)"
            _escrever_sensores(s1, t, zeros, zeros, gra)
            pd.DataFrame([{"start_time": 4.0, "end_time": 6.0}]).to_csv(s1 / "anotacoes.csv", index=False)

            cfg = Config(n_splits=2, n_splits_interno=2, sementes_cv=(0,), aug_copias=1, incluir_sinteticos="apenas_treino")
            gravs = carregar_todas_gravacoes(ds, cfg)
            base_df, cols = montar_dataset(gravs, cfg)
            self.assertTrue((base_df["origem"] == "Sinteticos").any())

            eventos = {g.sid: g.eventos for g in gravs if g.origem in {"Quedas", "Sinteticos"} and g.eventos}
            res = validar_configuracao(
                base_df=base_df,
                candidate_cols=cols,
                eventos=eventos,
                cfg=cfg,
                modelo_fn=construir_modelos(cfg)["LogReg_L2"],
                banco_vib=BancoVibracao(gravs, cfg),
            )
            # Sinteticos NUNCA podem aparecer na avaliação OOF
            self.assertFalse((res.oof_predicoes["origem"] == "Sinteticos").any())

    def test_pipeline_completo_reproduzivel_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            out1 = Path(tmp) / "run1"
            out2 = Path(tmp) / "run2"
            cfg = Config(
                n_splits=3,
                n_splits_interno=2,
                sementes_cv=(0,),
                aug_copias=1,
                ks_teste_vibracao=(0.0, 1.0),
                random_state=42,
            )
            m1 = run_pipeline(
                out_dir=out1,
                cfg=cfg,
                modelos_selecionados=["LogReg_L2", "RF_Rasa_Regularizada"],
                executar_stress_test=True,
                demo_synthetic=True,
            )
            m2 = run_pipeline(
                out_dir=out2,
                cfg=cfg,
                modelos_selecionados=["LogReg_L2", "RF_Rasa_Regularizada"],
                executar_stress_test=True,
                demo_synthetic=True,
            )

            # Reprodutibilidade determinística
            self.assertEqual(m1["modelo_vencedor"], m2["modelo_vencedor"])
            self.assertAlmostEqual(m1["score_composto_vencedor"], m2["score_composto_vencedor"], places=6)
            self.assertEqual(m1["features_consenso"], m2["features_consenso"])

            # Todos os artefatos gerados na estrutura outputs/{metrics,figures,predictions,models}/
            esperados = [
                "metrics/01_qualidade_e_anotacoes.csv",
                "metrics/02_comparacao_modelos.csv",
                "metrics/03_metricas_por_fold.csv",
                "metrics/04_metricas_por_semente.csv",
                "metrics/05_matriz_confusao.csv",
                "metrics/07_stress_test_vibracao.csv",
                "predictions/predicoes_oof_vencedor.csv",
                "predictions/analise_erros_janelas.csv",
                "predictions/analise_erros_eventos.csv",
                "models/modelo_final.joblib",
                "models/manifesto_experimento.json",
                "relatorio_experimento.md",
            ]
            for arq in esperados:
                self.assertTrue((out1 / arq).exists(), f"Artefato ausente: {arq}")

            artefato = joblib.load(out1 / "models" / "modelo_final.joblib")
            self.assertIn("model", artefato)
            self.assertIn("threshold", artefato)
            self.assertIn("features", artefato)
            self.assertIn("metadata", artefato)

            manifesto_lido = json.loads((out1 / "models" / "manifesto_experimento.json").read_text(encoding="utf-8"))
            self.assertEqual(manifesto_lido["modelo_vencedor"], m1["modelo_vencedor"])
            self.assertIn("matriz_confusao_oof", manifesto_lido)

    def test_extrator_rapido_equivalencia_numerica(self):
        cfg = Config(passo_s=0.5)
        rng = np.random.default_rng(99)
        n = int(cfg.janela_s * cfg.fs)
        acc = rng.normal(0.0, 2.0, size=(n, 3))
        gyr = rng.normal(0.0, 0.8, size=(n, 3))
        gra = np.tile(np.array([0.0, 0.0, 9.81]), (n, 1)) + rng.normal(0.0, 0.3, size=(n, 3))
        M, u_gra = extrair_canais_bloco(acc, gyr, gra, cfg, apenas_invariantes=True)

        full_dict = _calcular_estatisticas_janelas(
            M[None, :, :], u_gra[None, :, :], CANAIS_INVARIANTES, PARES_CORR_INVARIANTES, cfg
        )
        todas = sorted(full_dict.keys())
        fast_vec = extrair_features_selecionadas_janela(M, u_gra, todas, cfg, canais=CANAIS_INVARIANTES)
        ref_vec = np.array([float(full_dict[f][0]) for f in todas], dtype=float)
        np.testing.assert_allclose(fast_vec, ref_vec, rtol=1e-5, atol=1e-6)

    def test_exportacao_portatil_e_detector_tempo_real(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds = gerar_dataset_sintetico_demo(Path(tmp) / "ds", seed=19, n_normal=3, n_quedas=3)
            cfg = Config(passo_s=0.5, n_splits=2, n_splits_interno=2, sementes_cv=(0,), aug_copias=1)
            gravs = carregar_todas_gravacoes(ds, cfg)
            base_df, cols = montar_dataset(gravs, cfg)
            eventos = {g.sid: g.eventos for g in gravs if g.origem == "Quedas" and g.eventos}
            rf_fn = construir_modelos(cfg)["RF_Rasa_Regularizada"]

            mc = treinar_modelo_com_calibracao(
                trd_real=base_df,
                cols=cols[:12],
                eventos=eventos,
                cfg=cfg,
                modelo_fn=rf_fn,
                semente=0,
                banco_vib=None,
                calibrar_e_otimizar=True,
            )
            artefato = {
                "nome_modelo": "RF_Test",
                "model": mc.base_model,
                "calibrator": mc.calibrator,
                "threshold": mc.threshold,
                "features": cols[:12],
                "config": cfg,
            }
            paths = exportar_modelo_embarcado(artefato, Path(tmp) / "exp")
            for k in ("json", "kotlin", "c99"):
                self.assertTrue(paths[k].exists())
                self.assertGreater(paths[k].stat().st_size, 200)

            modelo_json = extrair_modelo_portatil(artefato)
            X_sub = base_df[cols[:12]].iloc[:25].to_numpy(float)
            p_sk = mc.predict_proba_positiva(X_sub)
            p_port = np.array([predict_proba_portatil(modelo_json, x) for x in X_sub])
            np.testing.assert_allclose(p_port, p_sk, atol=1e-5)

            # Testa Watchdog de dropout e Estágio 2 GPS no DetectorTempoReal
            det = DetectorTempoReal(artefato, cfg=cfg, watchdog_gap_s=0.10, min_consecutivas=1, duracao_confirmacao_s=1.0)
            n = int(cfg.janela_s * cfg.fs)
            t = np.arange(0.0, 2.0, 1.0 / cfg.fs)
            t_gap = t.copy()
            t_gap[100:] += 0.35
            zeros = np.zeros((n, 3))
            gra = np.tile(np.array([0.0, 0.0, 9.81]), (n, 1))
            res_gap = det.avaliar_janela(t_gap, zeros, zeros, gra)
            self.assertEqual(res_gap.status, "SENSOR_DROPOUT")
            self.assertGreater(res_gap.gap_detectado_s, 0.30)


if __name__ == "__main__":
    unittest.main()
