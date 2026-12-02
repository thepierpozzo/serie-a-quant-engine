"""Test autosufficienti (offline & CI-safe) per Capitano/Vicecapitano, Switch e p_start (v2.8)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine.lineup_optimizer import (
    optimize_weekend_lineup,
    recommend_best_switch,
    recommend_captain_and_vice,
)
from engine.matchup import (
    enrich_with_matchup,
    load_p_start_weekend,
    load_weekend_league_rules,
    save_probabili_weekend,
)
from engine.monte_carlo import (
    compute_captain_bonus_matrix,
    simulate_lineup_monte_carlo,
)
from engine.probabili import XI_BENCH, XI_STARTER, XI_UNKNOWN, compute_p_start_auto


def _build_synthetic_roster_df() -> pd.DataFrame:
    """Costruisce una rosa Classic sintetica completa (2P, 5D, 5C, 4A) senza file esterni."""
    rows = [
        # Portieri
        {"R": "P", "Nome": "GK_1", "Squadra": "Inter", "PV": 12, "xFM": 5.6, "xFM_match": 5.6, "Forma_grezza": 5.6, "xMV": 6.4, "p_voto": 0.95, "p_start": 0.95, "sigma_FM": 0.8, "sigma_MV": 0.35},
        {"R": "P", "Nome": "GK_2", "Squadra": "Inter", "PV": 2, "xFM": 4.9, "xFM_match": 4.9, "Forma_grezza": 4.9, "xMV": 6.0, "p_voto": 0.80, "p_start": 0.80, "sigma_FM": 1.0, "sigma_MV": 0.45},
        # Difensori (4 titolari + 1 panchinaro)
        {"R": "D", "Nome": "DEF_1", "Squadra": "Inter", "PV": 12, "xFM": 6.6, "xFM_match": 6.6, "Forma_grezza": 6.6, "xMV": 6.5, "p_voto": 0.95, "p_start": 0.95, "sigma_FM": 0.7, "sigma_MV": 0.35},
        {"R": "D", "Nome": "DEF_2", "Squadra": "Milan", "PV": 12, "xFM": 6.3, "xFM_match": 6.3, "Forma_grezza": 6.3, "xMV": 6.3, "p_voto": 0.95, "p_start": 0.95, "sigma_FM": 0.7, "sigma_MV": 0.35},
        {"R": "D", "Nome": "DEF_3", "Squadra": "Napoli", "PV": 11, "xFM": 6.2, "xFM_match": 6.2, "Forma_grezza": 6.2, "xMV": 6.2, "p_voto": 0.90, "p_start": 0.85, "sigma_FM": 0.7, "sigma_MV": 0.40},
        {"R": "D", "Nome": "DEF_4", "Squadra": "Roma", "PV": 11, "xFM": 6.1, "xFM_match": 6.1, "Forma_grezza": 6.1, "xMV": 6.1, "p_voto": 0.90, "p_start": 0.85, "sigma_FM": 0.7, "sigma_MV": 0.40},
        {"R": "D", "Nome": "DEF_5", "Squadra": "Como", "PV": 9, "xFM": 5.8, "xFM_match": 5.8, "Forma_grezza": 5.8, "xMV": 5.9, "p_voto": 0.80, "p_start": 0.75, "sigma_FM": 0.8, "sigma_MV": 0.45},
        # Centrocampisti (3 titolari + 2 panchinari)
        {"R": "C", "Nome": "MID_1", "Squadra": "Inter", "PV": 12, "xFM": 7.4, "xFM_match": 7.4, "Forma_grezza": 7.4, "xMV": 6.8, "p_voto": 0.95, "p_start": 0.92, "sigma_FM": 1.1, "sigma_MV": 0.40},
        {"R": "C", "Nome": "MID_2", "Squadra": "Milan", "PV": 12, "xFM": 7.0, "xFM_match": 7.0, "Forma_grezza": 7.0, "xMV": 6.5, "p_voto": 0.95, "p_start": 0.92, "sigma_FM": 1.0, "sigma_MV": 0.40},
        {"R": "C", "Nome": "MID_3", "Squadra": "Napoli", "PV": 11, "xFM": 6.6, "xFM_match": 6.6, "Forma_grezza": 6.6, "xMV": 6.2, "p_voto": 0.90, "p_start": 0.80, "sigma_FM": 1.0, "sigma_MV": 0.45},
        {"R": "C", "Nome": "MID_4", "Squadra": "Roma", "PV": 10, "xFM": 6.1, "xFM_match": 6.1, "Forma_grezza": 6.1, "xMV": 6.0, "p_voto": 0.85, "p_start": 0.80, "sigma_FM": 1.0, "sigma_MV": 0.45},
        {"R": "C", "Nome": "MID_5", "Squadra": "Lazio", "PV": 8, "xFM": 5.9, "xFM_match": 5.9, "Forma_grezza": 5.9, "xMV": 5.9, "p_voto": 0.75, "p_start": 0.70, "sigma_FM": 1.0, "sigma_MV": 0.45},
        # Attaccanti (3 titolari + 1 panchinaro)
        {"R": "A", "Nome": "ATT_1", "Squadra": "Inter", "PV": 12, "xFM": 8.6, "xFM_match": 8.6, "Forma_grezza": 8.6, "xMV": 6.7, "p_voto": 0.95, "p_start": 0.92, "sigma_FM": 1.6, "sigma_MV": 0.45},
        {"R": "A", "Nome": "ATT_2", "Squadra": "Milan", "PV": 12, "xFM": 7.5, "xFM_match": 7.5, "Forma_grezza": 7.5, "xMV": 6.4, "p_voto": 0.90, "p_start": 0.85, "sigma_FM": 1.5, "sigma_MV": 0.45},
        {"R": "A", "Nome": "ATT_3", "Squadra": "Napoli", "PV": 11, "xFM": 7.0, "xFM_match": 7.0, "Forma_grezza": 7.0, "xMV": 6.2, "p_voto": 0.85, "p_start": 0.40, "sigma_FM": 1.5, "sigma_MV": 0.45},
        {"R": "A", "Nome": "ATT_4", "Squadra": "Roma", "PV": 10, "xFM": 6.9, "xFM_match": 6.9, "Forma_grezza": 6.9, "xMV": 6.2, "p_voto": 0.90, "p_start": 0.85, "sigma_FM": 1.4, "sigma_MV": 0.45},
    ]
    return pd.DataFrame(rows)


def _lineup_from_roster(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estrae una formazione 4-3-3 e la relativa panchina dal DataFrame sintetico."""
    starter_names = [
        "GK_1",
        "DEF_1", "DEF_2", "DEF_3", "DEF_4",
        "MID_1", "MID_2", "MID_3",
        "ATT_1", "ATT_2", "ATT_3",
    ]
    st_df = df[df["Nome"].isin(starter_names)].copy().reset_index(drop=True)
    bn_df = df[~df["Nome"].isin(starter_names)].copy().reset_index(drop=True)
    return st_df, bn_df


class TestPStartEstimationAndPersistence:
    def test_compute_p_start_auto_rules_and_bounds(self) -> None:
        assert compute_p_start_auto(0.0, XI_STARTER) == 0.0
        assert compute_p_start_auto(0.90, XI_STARTER) == pytest.approx(0.90 * 0.94)
        assert compute_p_start_auto(0.70, XI_STARTER) == pytest.approx(0.70)  # min(0.70, max(0.75, ...))
        assert compute_p_start_auto(0.85, XI_BENCH) == pytest.approx(0.20)
        assert compute_p_start_auto(0.15, XI_BENCH) == pytest.approx(0.15)
        assert compute_p_start_auto(0.80, XI_UNKNOWN) == pytest.approx(0.80 * 0.85)
        assert compute_p_start_auto(0.60, XI_UNKNOWN) == pytest.approx(0.60 * 0.65)

        for pv in (0.0, 0.1, 0.45, 0.75, 0.95):
            for st in (XI_STARTER, XI_BENCH, XI_UNKNOWN):
                ps = compute_p_start_auto(pv, st)
                assert 0.0 <= ps <= pv + 1e-12

    def test_p_start_clamped_to_p_voto_and_rules_roundtrip(self, tmp_path: Path) -> None:
        prob_json = tmp_path / "probabili_weekend.json"
        save_probabili_weekend(
            probabili={"ATT_1": 0.60},
            path=prob_json,
            p_start_overrides={"ATT_1": 0.95},  # deve essere clampato a 0.60
            league_rules={
                "use_captain": True,
                "captain_rule": "double_bonus",
                "captain_name": "ATT_1",
                "vice_captain_name": "MID_1",
                "use_switch": True,
                "switch_pair": ("ATT_3", "ATT_4"),
            },
        )
        loaded_ps = load_p_start_weekend(prob_json)
        assert loaded_ps["ATT_1"] == pytest.approx(0.60)

        rules = load_weekend_league_rules(prob_json)
        assert rules["use_captain"] is True
        assert rules["captain_rule"] == "double_bonus"
        assert rules["captain_name"] == "ATT_1"
        assert rules["vice_captain_name"] == "MID_1"
        assert rules["use_switch"] is True
        assert rules["switch_pair"] == ("ATT_3", "ATT_4")

        df = _build_synthetic_roster_df()
        enr = enrich_with_matchup(
            df,
            calendario_path=tmp_path / "no_cal.csv",
            probabili_path=prob_json,
            p_start_override={"ATT_2": 0.99},  # clampato a p_voto
        )
        assert (enr["p_start"] <= enr["p_voto"] + 1e-9).all()
        assert (enr["p_start"] >= 0.0).all()


class TestBackwardCompatibility:
    def test_exact_bit_for_bit_compatibility_when_disabled(self) -> None:
        df = _build_synthetic_roster_df()
        names = df["Nome"].tolist()

        res_default = optimize_weekend_lineup(
            player_names=names,
            listone_df=df,
            modificatore_difesa=True,
            run_monte_carlo=True,
            n_sim=5_000,
            seed=42,
        )
        res_explicit_false = optimize_weekend_lineup(
            player_names=names,
            listone_df=df,
            modificatore_difesa=True,
            run_monte_carlo=True,
            n_sim=5_000,
            seed=42,
            use_captain=False,
            use_switch=False,
        )

        assert res_default["modulo"] == res_explicit_false["modulo"]
        assert res_default["punteggio_atteso"] == res_explicit_false["punteggio_atteso"]
        assert np.array_equal(res_default["monte_carlo"]["scores"], res_explicit_false["monte_carlo"]["scores"])
        assert res_default["monte_carlo"]["captain_bonus_mean"] == 0.0
        assert res_default["monte_carlo"]["switch_trigger_rate"] == 0.0


class TestCaptainAndViceCaptain:
    def test_all_three_captain_rule_presets_deterministic(self) -> None:
        # Matrice deterministica (5 giocatori x 1 scenario)
        mv = np.array([[7.6], [7.2], [6.7], [6.2], [5.5]])
        fm = np.array([[10.6], [8.2], [6.7], [9.2], [5.0]])  # FV - V = [+3.0, +1.0, 0.0, +3.0, -0.5]

        b_scag = compute_captain_bonus_matrix(mv, fm, "voto_scaglioni")[:, 0]
        assert np.allclose(b_scag, [1.5, 1.0, 0.5, 0.0, -0.5])

        b_plus1 = compute_captain_bonus_matrix(mv, fm, "voto_plus1_if_6")[:, 0]
        assert np.allclose(b_plus1, [1.0, 1.0, 1.0, 1.0, 0.0])

        b_dbl = compute_captain_bonus_matrix(mv, fm, "double_bonus")[:, 0]
        assert np.allclose(b_dbl, [3.0, 1.0, 0.0, 3.0, -0.5])

    def test_captain_sv_falls_back_to_vice_captain_across_10000_scenarios(self) -> None:
        df = _build_synthetic_roster_df()
        # Rendi ATT_1 sempre s.v. (p_voto=0.0) e MID_1 sempre a voto con MV=7.2 deterministico (sigma=0)
        df.loc[df["Nome"] == "ATT_1", ["p_voto", "p_start"]] = [0.0, 0.0]
        df.loc[df["Nome"] == "MID_1", ["p_voto", "p_start", "xMV", "xFM_match", "sigma_MV", "sigma_FM"]] = [
            1.0, 1.0, 7.2, 8.2, 0.0, 0.0
        ]
        st_df, bn_df = _lineup_from_roster(df)
        lineup_dict = {"titolari": st_df.to_dict(orient="records"), "panchina_ordinata": bn_df.to_dict(orient="records")}

        base = simulate_lineup_monte_carlo(lineup_dict, df, n_sim=10_000, seed=42, use_captain=False)
        with_cap = simulate_lineup_monte_carlo(
            lineup_dict,
            df,
            n_sim=10_000,
            seed=42,
            use_captain=True,
            captain_name="ATT_1",
            vice_captain_name="MID_1",
            captain_rule="voto_scaglioni",
        )

        # ATT_1 è sempre s.v. -> fascia passa a MID_1 (MV=7.2 -> +1.0 in tutti i 10.000 scenari)
        assert with_cap["captain_active_rate"] == 0.0
        assert with_cap["vice_active_rate"] == 1.0
        assert with_cap["captain_bonus_mean"] == pytest.approx(1.0, abs=1e-4)
        assert with_cap["mean"] == pytest.approx(base["mean"] + 1.0, abs=1e-3)

    def test_recommend_captain_and_vice_adapts_to_rule(self) -> None:
        df = _build_synthetic_roster_df()
        # MID_1 ha voto puro altissimo (xMV=7.3, pochi bonus: xFM=7.4 -> FV-V=0.1)
        # ATT_1 ha voto puro medio (xMV=6.2) ma tantissimi bonus (xFM=9.2 -> FV-V=3.0)
        df.loc[df["Nome"] == "MID_1", ["xMV", "xFM_match", "p_voto", "p_start", "sigma_MV", "sigma_FM"]] = [
            7.3, 7.4, 0.95, 0.95, 0.30, 0.50
        ]
        df.loc[df["Nome"] == "ATT_1", ["xMV", "xFM_match", "p_voto", "p_start", "sigma_MV", "sigma_FM"]] = [
            6.2, 9.2, 0.95, 0.95, 0.35, 1.20
        ]
        st_df, bn_df = _lineup_from_roster(df)

        rec_voto = recommend_captain_and_vice(st_df, bn_df, captain_rule="voto_scaglioni", n_sim=10_000, seed=42)
        assert rec_voto["best_captain"] == "MID_1"
        assert rec_voto["best_vice"] is not None and rec_voto["best_vice"] != "MID_1"
        assert rec_voto["expected_captain_bonus"] > 0.70
        assert len(rec_voto["top_candidates"]) == 3

        rec_double = recommend_captain_and_vice(st_df, bn_df, captain_rule="double_bonus", n_sim=10_000, seed=42)
        assert rec_double["best_captain"] == "ATT_1"
        assert rec_double["expected_captain_bonus"] > 2.5


class TestPreMatchSwitch:
    def test_switch_discards_low_sub_score_of_starter_when_bench_starts(self) -> None:
        df = _build_synthetic_roster_df()
        # Scenario deterministico su ATT_3 (titolare) vs ATT_4 (panchinaro stesso ruolo):
        # ATT_1 e ATT_2 sempre a voto (così non consumano copertura panchina).
        # ATT_3 parte dalla panchina (p_start=0.0) ma entra sempre a gara in corso (p_voto=1.0) con voto basso (5.0).
        # ATT_4 parte titolare dal 1° minuto (p_start=1.0, p_voto=1.0) con voto alto (8.5).
        df.loc[df["Nome"].isin(["ATT_1", "ATT_2"]), ["p_start", "p_voto"]] = [1.0, 1.0]
        df.loc[df["Nome"] == "ATT_3", ["p_start", "p_voto", "xFM_match", "xMV", "sigma_FM", "sigma_MV"]] = [
            0.0, 1.0, 5.0, 5.5, 0.0, 0.0
        ]
        df.loc[df["Nome"] == "ATT_4", ["p_start", "p_voto", "xFM_match", "xMV", "sigma_FM", "sigma_MV"]] = [
            1.0, 1.0, 8.5, 7.0, 0.0, 0.0
        ]
        st_df, bn_df = _lineup_from_roster(df)
        lineup_dict = {"titolari": st_df.to_dict(orient="records"), "panchina_ordinata": bn_df.to_dict(orient="records")}

        no_sw = simulate_lineup_monte_carlo(lineup_dict, df, n_sim=5_000, seed=42, use_switch=False)
        with_sw = simulate_lineup_monte_carlo(
            lineup_dict,
            df,
            n_sim=5_000,
            seed=42,
            use_switch=True,
            switch_pair=("ATT_3", "ATT_4"),
        )

        # Senza switch entra ATT_3 (5.0); con switch scatta al 100% ed entra ATT_4 (8.5) -> +3.50 esatti!
        assert with_sw["switch_trigger_rate"] == 1.0
        assert with_sw["mean"] == pytest.approx(no_sw["mean"] + 3.5, abs=1e-3)

        # Coppia di ruoli diversi (ATT_3 -> MID_4) ignorata (non scatta mai)
        bad_role_sw = simulate_lineup_monte_carlo(
            lineup_dict,
            df,
            n_sim=5_000,
            seed=42,
            use_switch=True,
            switch_pair=("ATT_3", "MID_4"),
        )
        assert bad_role_sw["switch_trigger_rate"] == 0.0
        assert np.array_equal(bad_role_sw["scores"], no_sw["scores"])

    def test_recommend_best_switch_same_role_and_threshold(self) -> None:
        df = _build_synthetic_roster_df()
        # Crea un'occasione chiara di Switch in attacco (ATT_1/ATT_2 titolari certi, ATT_3 in ballottaggio vs ATT_4 titolare)
        df.loc[df["Nome"].isin(["ATT_1", "ATT_2"]), ["p_start", "p_voto"]] = [1.0, 1.0]
        df.loc[df["Nome"] == "ATT_3", ["p_start", "p_voto", "xFM_match", "sigma_FM"]] = [0.25, 0.90, 5.8, 0.8]
        df.loc[df["Nome"] == "ATT_4", ["p_start", "p_voto", "xFM_match", "sigma_FM"]] = [0.90, 0.95, 7.6, 0.8]
        st_df, bn_df = _lineup_from_roster(df)

        rec = recommend_best_switch(st_df, bn_df, n_sim=10_000, seed=42)
        assert rec["recommended"] is True
        assert rec["switch_pair"] == ("ATT_3", "ATT_4")
        assert rec["ruolo"] == "A"
        assert rec["delta_expected_points"] > 0.50
        assert rec["delta_p66"] >= 0.0

        # Se tutti i panchinari sono nettamente più deboli dei titolari (e i titolari partono quasi sempre),
        # nessuna coppia deve superare la soglia +0.05 -> recommended=False
        df_strong = _build_synthetic_roster_df()
        df_strong.loc[df_strong["Nome"].isin(["GK_2", "DEF_5", "MID_4", "MID_5", "ATT_4"]), "xFM_match"] = 4.0
        st_s, bn_s = _lineup_from_roster(df_strong)
        rec_none = recommend_best_switch(st_s, bn_s, n_sim=5_000, seed=42)
        assert rec_none["recommended"] is False
        assert rec_none["switch_pair"] is None
