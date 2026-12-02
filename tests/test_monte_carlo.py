"""Test unitari offline per volatilità empirica, simulatore Monte Carlo e strategie formazione."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
import pytest

from engine.lineup_optimizer import optimize_lineup, optimize_weekend_lineup
from engine.metrics import PRIOR_SIGMA_FM, PRIOR_SIGMA_MV, compute_volatility
from engine.monte_carlo import simulate_lineup_monte_carlo


def _make_mc_player(
    pid: int,
    role: str,
    nome: str,
    xfm_match: float = 6.5,
    xmv: float = 6.2,
    p_voto: float = 1.0,
    sigma_fm: float | None = None,
    sigma_mv: float | None = None,
    squadra: str = "TeamA",
) -> dict[str, Any]:
    return {
        "Id": pid,
        "R": role,
        "Nome": nome,
        "Squadra": squadra,
        "PV": 12,
        "MV": xmv,
        "FM": xfm_match,
        "xMV": xmv,
        "xFM": xfm_match,
        "Forma_grezza": xfm_match,
        "xFM_match": xfm_match,
        "p_voto": p_voto,
        "moltiplicatore_auto": 1.0,
        "moltiplicatore_matchup": 1.0,
        "avversario": "vs TeamB (C)",
        "sigma_FM": PRIOR_SIGMA_FM[role] if sigma_fm is None else sigma_fm,
        "sigma_MV": PRIOR_SIGMA_MV[role] if sigma_mv is None else sigma_mv,
        "Forma": 60.0,
        "Overall": 72.0,
    }


def _make_full_25_roster() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    pid = 1
    for i in range(3):
        rows.append(_make_mc_player(pid, "P", f"P{i}", xfm_match=5.6 - 0.3 * i, xmv=6.5 - 0.2 * i, p_voto=0.95 if i == 0 else 0.85))
        pid += 1
    for i in range(8):
        rows.append(_make_mc_player(pid, "D", f"D{i}", xfm_match=6.6 - 0.1 * i, xmv=6.6 - 0.08 * i, p_voto=0.92 if i < 5 else 0.70))
        pid += 1
    for i in range(8):
        rows.append(_make_mc_player(pid, "C", f"C{i}", xfm_match=7.1 - 0.15 * i, xmv=6.3 - 0.05 * i, p_voto=0.92 if i < 5 else 0.65))
        pid += 1
    for i in range(6):
        rows.append(_make_mc_player(pid, "A", f"A{i}", xfm_match=7.8 - 0.25 * i, xmv=6.3 - 0.05 * i, p_voto=0.90 if i < 4 else 0.60))
        pid += 1
    return pd.DataFrame(rows)


class TestEmpiricalVolatility:
    def test_empirical_bayes_shrinkage_and_prior_fallback(self) -> None:
        listone = pd.DataFrame(
            [
                {"Id": 1, "R": "A", "Nome": "Esplosivo"},
                {"Id": 2, "R": "D", "Nome": "Esordiente1Voto"},
                {"Id": 3, "R": "C", "Nome": "NessunVoto"},
            ]
        )
        voti = pd.DataFrame(
            [
                {"G": 9, "Id": 1, "Nome": "Esplosivo", "Voto": 6.0, "Fantavoto": 6.0, "ha_voto": True},
                {"G": 10, "Id": 1, "Nome": "Esplosivo", "Voto": 7.5, "Fantavoto": 13.5, "ha_voto": True},
                {"G": 11, "Id": 1, "Nome": "Esplosivo", "Voto": 5.5, "Fantavoto": 5.0, "ha_voto": True},
                {"G": 12, "Id": 1, "Nome": "Esplosivo", "Voto": 7.0, "Fantavoto": 10.0, "ha_voto": True},
                {"G": 13, "Id": 1, "Nome": "Esplosivo", "Voto": 5.5, "Fantavoto": 5.5, "ha_voto": True},
                # Solo 1 partita a voto -> deve usare esattamente il prior del ruolo D
                {"G": 13, "Id": 2, "Nome": "Esordiente1Voto", "Voto": 6.5, "Fantavoto": 9.5, "ha_voto": True},
            ]
        )

        vol = compute_volatility(listone, voti)
        fv_sample_var = float(np.var([6.0, 13.5, 5.0, 10.0, 5.5], ddof=1))
        expected_sfm = float(np.sqrt((5.0 * fv_sample_var + 5.0 * (PRIOR_SIGMA_FM["A"] ** 2)) / 10.0))

        assert vol.loc[0, "sigma_FM"] == pytest.approx(expected_sfm, abs=1e-2)
        assert vol.loc[0, "sigma_FM"] > PRIOR_SIGMA_FM["A"]
        assert vol.loc[1, "sigma_FM"] == pytest.approx(PRIOR_SIGMA_FM["D"])
        assert vol.loc[1, "sigma_MV"] == pytest.approx(PRIOR_SIGMA_MV["D"])
        assert vol.loc[2, "sigma_FM"] == pytest.approx(PRIOR_SIGMA_FM["C"])
        assert vol.loc[2, "sigma_MV"] == pytest.approx(PRIOR_SIGMA_MV["C"])


class TestMonteCarloEngine:
    def test_reproducibility_and_7_modules_speed_under_1s(self) -> None:
        roster_df = _make_full_25_roster()
        names = roster_df["Nome"].tolist()

        t0 = time.perf_counter()
        res1 = optimize_lineup(
            player_names=names,
            listone_df=roster_df,
            modificatore_difesa=True,
            strategy="balanced",
            run_monte_carlo=True,
            n_sim=10_000,
            seed=42,
        )
        elapsed = time.perf_counter() - t0
        assert elapsed < 1.0, f"Simulazione 7 moduli x 10.000 scenari troppo lenta: {elapsed:.3f}s"

        res2 = optimize_weekend_lineup(
            player_names=names,
            listone_df=roster_df,
            modificatore_difesa=True,
            strategy="balanced",
            run_monte_carlo=True,
            n_sim=10_000,
            seed=42,
        )
        assert res1["modulo"] == res2["modulo"]
        assert np.array_equal(res1["monte_carlo"]["scores"], res2["monte_carlo"]["scores"])
        assert len(res1["classifica_moduli"]) == 7
        assert all("prob_66" in m and "expected_goals" in m for m in res1["classifica_moduli"])

    def test_probability_monotonicity_and_analytical_mean_alignment(self) -> None:
        # Tutti i titolari con p_voto = 1.0 e modificatore disattivo -> media MC vicina alla somma analitica
        roster_df = _make_full_25_roster()
        roster_df["p_voto"] = 1.0
        names = roster_df["Nome"].tolist()

        res = optimize_lineup(
            player_names=names,
            listone_df=roster_df,
            modificatore_difesa=False,
            strategy="balanced",
            run_monte_carlo=True,
            n_sim=10_000,
            seed=123,
        )
        mc = res["monte_carlo"]
        assert 1.0 >= mc["prob_66"] >= mc["prob_72"] >= mc["prob_78"] >= mc["prob_84"] >= 0.0
        assert mc["prob_in_10"] == pytest.approx(0.0)
        assert mc["mean"] == pytest.approx(res["punteggio_atteso"], abs=0.20)
        assert mc["p10"] < mc["p25"] < mc["p50"] < mc["p75"] < mc["p90"]

    def test_no_bench_reuse_and_prob_in_10_increases_without_cover(self) -> None:
        # 2 attaccanti titolari assenti (p_voto = 0.0), ma SOLO 1 panchinaro disponibile (p_voto = 1.0):
        # il panchinaro deve coprire UNO solo dei due slot -> l'altro resta 0.0 e prob_in_10 == 1.0!
        rows = [
            _make_mc_player(1, "P", "P0", xfm_match=6.0, p_voto=1.0, sigma_fm=0.0, sigma_mv=0.0),
            _make_mc_player(2, "D", "D0", xfm_match=6.0, p_voto=1.0, sigma_fm=0.0, sigma_mv=0.0),
            _make_mc_player(3, "D", "D1", xfm_match=6.0, p_voto=1.0, sigma_fm=0.0, sigma_mv=0.0),
            _make_mc_player(4, "D", "D2", xfm_match=6.0, p_voto=1.0, sigma_fm=0.0, sigma_mv=0.0),
            _make_mc_player(5, "C", "C0", xfm_match=6.0, p_voto=1.0, sigma_fm=0.0, sigma_mv=0.0),
            _make_mc_player(6, "C", "C1", xfm_match=6.0, p_voto=1.0, sigma_fm=0.0, sigma_mv=0.0),
            _make_mc_player(7, "C", "C2", xfm_match=6.0, p_voto=1.0, sigma_fm=0.0, sigma_mv=0.0),
            _make_mc_player(8, "C", "C3", xfm_match=6.0, p_voto=1.0, sigma_fm=0.0, sigma_mv=0.0),
            _make_mc_player(9, "A", "A0", xfm_match=7.0, p_voto=1.0, sigma_fm=0.0, sigma_mv=0.0),
            _make_mc_player(10, "A", "A1", xfm_match=7.0, p_voto=0.0, sigma_fm=0.0, sigma_mv=0.0),
            _make_mc_player(11, "A", "A2", xfm_match=7.0, p_voto=0.0, sigma_fm=0.0, sigma_mv=0.0),
            _make_mc_player(12, "A", "ABench1", xfm_match=6.5, p_voto=1.0, sigma_fm=0.0, sigma_mv=0.0),
        ]
        df = pd.DataFrame(rows)
        lineup = {
            "modulo": "3-4-3",
            "titolari": [{"nome": r["Nome"], "ruolo": r["R"]} for r in rows[:11]],
            "panchina": {"P": [], "D": [], "C": [], "A": [{"nome": "ABench1", "ruolo": "A"}]},
        }
        mc_one_sub = simulate_lineup_monte_carlo(lineup, df, modificatore_difesa=False, n_sim=2_000, seed=7)
        # 8 giocatori da 6.0 (=48) + A0 (7.0) + ABench1 usato UNA sola volta (6.5) + slot scoperto (0.0) = 61.5
        assert mc_one_sub["mean"] == pytest.approx(61.5, abs=1e-6)
        assert mc_one_sub["prob_in_10"] == pytest.approx(1.0)

        # Aggiungendo un secondo panchinaro valido ABench2 -> entrambi gli slot coperti, prob_in_10 == 0.0
        rows.append(_make_mc_player(13, "A", "ABench2", xfm_match=6.0, p_voto=1.0, sigma_fm=0.0, sigma_mv=0.0))
        df2 = pd.DataFrame(rows)
        lineup2 = {
            "modulo": "3-4-3",
            "titolari": [{"nome": r["Nome"], "ruolo": r["R"]} for r in rows[:11]],
            "panchina": {
                "P": [],
                "D": [],
                "C": [],
                "A": [{"nome": "ABench1", "ruolo": "A"}, {"nome": "ABench2", "ruolo": "A"}],
            },
        }
        mc_two_subs = simulate_lineup_monte_carlo(lineup2, df2, modificatore_difesa=False, n_sim=2_000, seed=7)
        assert mc_two_subs["mean"] == pytest.approx(67.5, abs=1e-6)
        assert mc_two_subs["prob_in_10"] == pytest.approx(0.0)

    def test_discrete_defense_modifier_zero_for_3_def_and_positive_for_4_def(self) -> None:
        rows = [
            _make_mc_player(1, "P", "GK", xfm_match=5.5, xmv=6.7, p_voto=1.0),
            _make_mc_player(2, "D", "D1", xfm_match=6.5, xmv=6.8, p_voto=1.0),
            _make_mc_player(3, "D", "D2", xfm_match=6.5, xmv=6.7, p_voto=1.0),
            _make_mc_player(4, "D", "D3", xfm_match=6.5, xmv=6.6, p_voto=1.0),
            _make_mc_player(5, "D", "D4", xfm_match=6.4, xmv=6.5, p_voto=1.0),
            _make_mc_player(6, "C", "C1", xfm_match=6.8, xmv=6.2, p_voto=1.0),
            _make_mc_player(7, "C", "C2", xfm_match=6.7, xmv=6.2, p_voto=1.0),
            _make_mc_player(8, "C", "C3", xfm_match=6.6, xmv=6.1, p_voto=1.0),
            _make_mc_player(9, "C", "C4", xfm_match=6.5, xmv=6.1, p_voto=1.0),
            _make_mc_player(10, "A", "A1", xfm_match=7.5, xmv=6.3, p_voto=1.0),
            _make_mc_player(11, "A", "A2", xfm_match=7.3, xmv=6.2, p_voto=1.0),
            _make_mc_player(12, "A", "A3", xfm_match=7.1, xmv=6.1, p_voto=1.0),
        ]
        df = pd.DataFrame(rows)

        lineup_343 = {
            "modulo": "3-4-3",
            "titolari": [{"nome": n, "ruolo": r} for n, r in [
                ("GK", "P"), ("D1", "D"), ("D2", "D"), ("D3", "D"),
                ("C1", "C"), ("C2", "C"), ("C3", "C"), ("C4", "C"),
                ("A1", "A"), ("A2", "A"), ("A3", "A"),
            ]],
            "panchina": {"P": [], "D": [{"nome": "D4", "ruolo": "D"}], "C": [], "A": []},
        }
        lineup_433 = {
            "modulo": "4-3-3",
            "titolari": [{"nome": n, "ruolo": r} for n, r in [
                ("GK", "P"), ("D1", "D"), ("D2", "D"), ("D3", "D"), ("D4", "D"),
                ("C1", "C"), ("C2", "C"), ("C3", "C"),
                ("A1", "A"), ("A2", "A"), ("A3", "A"),
            ]],
            "panchina": {"P": [], "D": [], "C": [{"nome": "C4", "ruolo": "C"}], "A": []},
        }

        mc_343 = simulate_lineup_monte_carlo(lineup_343, df, modificatore_difesa=True, n_sim=5_000, seed=42)
        mc_433 = simulate_lineup_monte_carlo(lineup_433, df, modificatore_difesa=True, n_sim=5_000, seed=42)

        assert mc_343["mod_mean"] == pytest.approx(0.0)
        assert mc_433["mod_mean"] > 2.0

    def test_strategy_safe_prefers_stable_and_upside_prefers_explosive(self) -> None:
        # Rosa con 1 solo modulo possibile (4-3-3: 1P, 4D, 3C, 4A) in cui il 3° slot A si gioca
        # tra Stabile (sigma_FM=0.40) ed Esplosivo (sigma_FM=3.20) a PARITA' di xFM_match e p_voto!
        rows = [
            _make_mc_player(1, "P", "GK1", xfm_match=5.5, xmv=6.2, p_voto=1.0),
            _make_mc_player(2, "D", "D1", xfm_match=6.2, xmv=6.1, p_voto=1.0),
            _make_mc_player(3, "D", "D2", xfm_match=6.2, xmv=6.1, p_voto=1.0),
            _make_mc_player(4, "D", "D3", xfm_match=6.2, xmv=6.1, p_voto=1.0),
            _make_mc_player(5, "D", "D4", xfm_match=6.2, xmv=6.1, p_voto=1.0),
            _make_mc_player(6, "C", "C1", xfm_match=6.6, xmv=6.1, p_voto=1.0),
            _make_mc_player(7, "C", "C2", xfm_match=6.6, xmv=6.1, p_voto=1.0),
            _make_mc_player(8, "C", "C3", xfm_match=6.6, xmv=6.1, p_voto=1.0),
            _make_mc_player(9, "A", "TopA1", xfm_match=8.2, xmv=6.5, p_voto=1.0, sigma_fm=1.5),
            _make_mc_player(10, "A", "TopA2", xfm_match=8.0, xmv=6.4, p_voto=1.0, sigma_fm=1.5),
            _make_mc_player(11, "A", "Stabile", xfm_match=6.9, xmv=6.3, p_voto=1.0, sigma_fm=0.40),
            _make_mc_player(12, "A", "Esplosivo", xfm_match=6.9, xmv=6.3, p_voto=1.0, sigma_fm=3.20),
        ]
        df = pd.DataFrame(rows)
        names = df["Nome"].tolist()

        res_safe = optimize_lineup(
            player_names=names,
            listone_df=df,
            modificatore_difesa=False,
            strategy="safe",
            n_sim=5_000,
            seed=42,
        )
        res_upside = optimize_lineup(
            player_names=names,
            listone_df=df,
            modificatore_difesa=False,
            strategy="upside",
            n_sim=5_000,
            seed=42,
        )

        safe_starters = {t["nome"] for t in res_safe["titolari"]}
        upside_starters = {t["nome"] for t in res_upside["titolari"]}

        assert "Stabile" in safe_starters and "Esplosivo" not in safe_starters
        assert "Esplosivo" in upside_starters and "Stabile" not in upside_starters
        assert res_safe["monte_carlo"]["std"] < res_upside["monte_carlo"]["std"]

    def test_safe_never_worse_than_balanced_on_prob_66_with_deep_bench(self) -> None:
        # Rosa con titolari ad alto xFM ma p_voto intermedia (0.50) coperti da panchina affidabile (0.90):
        # Safe deve ottenere prob_66 >= prob_66(balanced) a parità di seed.
        rows = [
            _make_mc_player(1, "P", "GK1", xfm_match=5.6, xmv=6.3, p_voto=0.95, sigma_fm=1.2),
            _make_mc_player(2, "P", "GK2", xfm_match=5.0, xmv=6.0, p_voto=0.90, sigma_fm=1.1),
            _make_mc_player(3, "D", "D1", xfm_match=6.5, xmv=6.3, p_voto=0.92, sigma_fm=0.8),
            _make_mc_player(4, "D", "D2", xfm_match=6.4, xmv=6.2, p_voto=0.92, sigma_fm=0.8),
            _make_mc_player(5, "D", "D3", xfm_match=6.3, xmv=6.1, p_voto=0.85, sigma_fm=0.9),
            _make_mc_player(6, "D", "D4_Risk", xfm_match=6.4, xmv=6.1, p_voto=0.50, sigma_fm=1.0),
            _make_mc_player(7, "D", "D5_Bench", xfm_match=6.0, xmv=6.0, p_voto=0.90, sigma_fm=0.85),
            _make_mc_player(8, "C", "C1", xfm_match=7.2, xmv=6.4, p_voto=0.92, sigma_fm=1.2),
            _make_mc_player(9, "C", "C2_Risk", xfm_match=7.1, xmv=6.2, p_voto=0.50, sigma_fm=1.6),
            _make_mc_player(10, "C", "C3_Risk", xfm_match=6.9, xmv=6.1, p_voto=0.55, sigma_fm=1.5),
            _make_mc_player(11, "C", "C4_Bench", xfm_match=6.2, xmv=6.0, p_voto=0.92, sigma_fm=1.1),
            _make_mc_player(12, "C", "C5_Bench", xfm_match=6.1, xmv=6.0, p_voto=0.90, sigma_fm=1.1),
            _make_mc_player(13, "A", "A1", xfm_match=7.6, xmv=6.3, p_voto=0.92, sigma_fm=1.9),
            _make_mc_player(14, "A", "A2", xfm_match=7.4, xmv=6.2, p_voto=0.85, sigma_fm=1.9),
            _make_mc_player(15, "A", "A3", xfm_match=7.3, xmv=6.2, p_voto=0.65, sigma_fm=1.7),
            _make_mc_player(16, "A", "A4_Bench", xfm_match=6.6, xmv=6.0, p_voto=0.90, sigma_fm=1.6),
        ]
        df = pd.DataFrame(rows)
        names = df["Nome"].tolist()

        res_bal = optimize_lineup(
            player_names=names,
            listone_df=df,
            modificatore_difesa=True,
            strategy="balanced",
            run_monte_carlo=True,
            n_sim=5_000,
            seed=42,
        )
        res_safe = optimize_lineup(
            player_names=names,
            listone_df=df,
            modificatore_difesa=True,
            strategy="safe",
            run_monte_carlo=True,
            n_sim=5_000,
            seed=42,
        )
        assert res_safe["monte_carlo"]["prob_66"] >= res_bal["monte_carlo"]["prob_66"]
