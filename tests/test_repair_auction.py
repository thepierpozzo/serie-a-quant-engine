"""Test unitari offline per engine/repair_auction.py (Asta di Riparazione)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from engine.lineup_optimizer import load_roster_file
from engine.repair_auction import (
    VERDICT_CUT,
    VERDICT_KEEP,
    compute_repair_prices,
    extract_all_rostered_names,
    get_free_agents,
    recommend_cuts,
    scale_auction_prices,
)


def _synthetic_master_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            # Rosa TeamA (1 P, 2 D, 2 C, 2 A)
            {"Id": 1, "R": "P", "Nome": "GK_Top", "Squadra": "Inter", "PV": 13, "xPV": 36.0, "Overall": 88.0, "xFM": 5.5, "Under/Over": 0.1, "PCA Classic": 28.0, "Qt.A": 18, "Qt.I": 16},
            {"Id": 2, "R": "D", "Nome": "DEF_Top", "Squadra": "Napoli", "PV": 12, "xPV": 34.0, "Overall": 87.0, "xFM": 6.5, "Under/Over": -0.2, "PCA Classic": 24.0, "Qt.A": 15, "Qt.I": 14},
            {"Id": 3, "R": "D", "Nome": "DEF_Bust", "Squadra": "Monza", "PV": 1, "xPV": 4.0, "Overall": 54.0, "xFM": 5.4, "Under/Over": 0.0, "PCA Classic": 0.0, "Qt.A": 12, "Qt.I": 14},
            {"Id": 4, "R": "C", "Nome": "MID_Top", "Squadra": "Milan", "PV": 12, "xPV": 34.0, "Overall": 91.0, "xFM": 7.3, "Under/Over": 0.2, "PCA Classic": 50.0, "Qt.A": 26, "Qt.I": 24},
            {"Id": 5, "R": "C", "Nome": "MID_Bench", "Squadra": "Lecce", "PV": 3, "xPV": 8.0, "Overall": 58.0, "xFM": 5.7, "Under/Over": 0.1, "PCA Classic": 0.0, "Qt.A": 6, "Qt.I": 10},
            {"Id": 6, "R": "A", "Nome": "FWD_Top", "Squadra": "Roma", "PV": 12, "xPV": 34.0, "Overall": 95.0, "xFM": 8.8, "Under/Over": 0.4, "PCA Classic": 140.0, "Qt.A": 38, "Qt.I": 32},
            {"Id": 7, "R": "A", "Nome": "FWD_Bust", "Squadra": "Fiorentina", "PV": 2, "xPV": 5.0, "Overall": 55.0, "xFM": 6.0, "Under/Over": -0.5, "PCA Classic": 0.0, "Qt.A": 20, "Qt.I": 22},
            # Rosa TeamB
            {"Id": 8, "R": "A", "Nome": "FWD_Rival", "Squadra": "Inter", "PV": 12, "xPV": 34.0, "Overall": 93.0, "xFM": 8.2, "Under/Over": 0.3, "PCA Classic": 110.0, "Qt.A": 34, "Qt.I": 30},
            # Svincolati liberi
            {"Id": 9, "R": "P", "Nome": "FA_GK1", "Squadra": "Como", "PV": 11, "xPV": 30.0, "Overall": 82.0, "xFM": 5.2, "Under/Over": 0.0, "PCA Classic": 16.0, "Qt.A": 10, "Qt.I": 8},
            {"Id": 10, "R": "P", "Nome": "FA_GK2", "Squadra": "Parma", "PV": 10, "xPV": 26.0, "Overall": 70.0, "xFM": 4.7, "Under/Over": -0.1, "PCA Classic": 6.0, "Qt.A": 5, "Qt.I": 5},
            {"Id": 11, "R": "D", "Nome": "FA_DEF1", "Squadra": "Bologna", "PV": 12, "xPV": 33.0, "Overall": 80.0, "xFM": 6.3, "Under/Over": -0.3, "PCA Classic": 14.0, "Qt.A": 11, "Qt.I": 8},
            {"Id": 12, "R": "D", "Nome": "FA_DEF2", "Squadra": "Genoa", "PV": 10, "xPV": 25.0, "Overall": 68.0, "xFM": 5.9, "Under/Over": 0.0, "PCA Classic": 3.0, "Qt.A": 4, "Qt.I": 4},
            {"Id": 13, "R": "C", "Nome": "FA_MID1", "Squadra": "Como", "PV": 12, "xPV": 33.0, "Overall": 83.0, "xFM": 6.8, "Under/Over": -0.2, "PCA Classic": 28.0, "Qt.A": 16, "Qt.I": 12},
            {"Id": 14, "R": "C", "Nome": "FA_MID2", "Squadra": "Parma", "PV": 9, "xPV": 22.0, "Overall": 67.0, "xFM": 6.1, "Under/Over": 0.1, "PCA Classic": 2.0, "Qt.A": 4, "Qt.I": 4},
            {"Id": 15, "R": "A", "Nome": "FA_FWD1", "Squadra": "Monza", "PV": 12, "xPV": 33.0, "Overall": 85.0, "xFM": 7.6, "Under/Over": -0.1, "PCA Classic": 62.0, "Qt.A": 22, "Qt.I": 14},
            {"Id": 16, "R": "A", "Nome": "FA_FWD2", "Squadra": "Venezia", "PV": 10, "xPV": 24.0, "Overall": 69.0, "xFM": 6.5, "Under/Over": 0.2, "PCA Classic": 8.0, "Qt.A": 7, "Qt.I": 6},
            {"Id": 17, "R": "A", "Nome": "FA_ZeroPV", "Squadra": "Empoli", "PV": 0, "xPV": 1.0, "Overall": 42.0, "xFM": 5.5, "Under/Over": 0.0, "PCA Classic": 0.0, "Qt.A": 1, "Qt.I": 1},
        ]
    )


def _synthetic_rosters() -> dict[str, object]:
    return {
        "nome_lega": "Lega Test",
        "budget_asta": 500,
        "squadra_utente": "TeamA",
        "rose": {
            "TeamA": [
                {"nome": "GK_Top", "costo": 25},
                {"nome": "DEF_Top", "costo": 20},
                {"nome": "DEF_Bust", "costo": 10},
                {"nome": "MID_Top", "costo": 45},
                {"nome": "MID_Bench", "costo": 5},
                {"nome": "FWD_Top", "costo": 120},
                {"nome": "FWD_Bust", "costo": 35},
            ],
            "TeamB": [
                {"nome": "FWD_Rival", "costo": 105},
            ],
        },
    }


class TestRepairAuction:
    def test_get_free_agents_excludes_all_rostered_players(self) -> None:
        master = _synthetic_master_df()
        rosters = _synthetic_rosters()

        rostered = extract_all_rostered_names(rosters)
        assert len(rostered) == 8

        fa = get_free_agents(master, rosters)
        assert len(fa) == len(master) - 8
        assert set(fa["Nome"]).isdisjoint(rostered)

        # Verifica anche sul dataset reale della lega (o demo se clonato senza dati privati)
        real_master_path = Path("data/processed/master_listone.parquet")
        real_rosters_path = Path("data/rosters/lega_principale.json")
        if not real_master_path.exists() or not real_rosters_path.exists():
            real_master_path = Path("data/demo/master_listone_demo.parquet")
            real_rosters_path = Path("data/demo/rosters_demo.json")
        real_master = pd.read_parquet(real_master_path)
        real_rosters = load_roster_file(real_rosters_path)
        real_taken = extract_all_rostered_names(real_rosters)
        real_fa = get_free_agents(real_master, real_rosters)
        assert len(real_taken) == 200
        assert len(real_fa) == len(real_master) - 200
        assert set(real_fa["Nome"].str.lower()).isdisjoint({n.lower() for n in real_taken})

    def test_recommend_cuts_scores_verdicts_and_refund_rules(self) -> None:
        master = _synthetic_master_df()
        rosters = _synthetic_rosters()

        cuts_100 = recommend_cuts("TeamA", master, rosters, refund_rule="qta_100").set_index("Nome")
        cuts_50 = recommend_cuts("TeamA", master, rosters, refund_rule="qta_50").set_index("Nome")
        cuts_qti = recommend_cuts("TeamA", master, rosters, refund_rule="qti_100").set_index("Nome")
        cuts_fix = recommend_cuts("TeamA", master, rosters, refund_rule="fixed_1").set_index("Nome")

        # Bust / titolarità persa hanno cut_score nettamente superiore ai top player di rosa
        assert cuts_100.loc["FWD_Bust", "cut_score"] > cuts_100.loc["FWD_Top", "cut_score"] + 40.0
        assert cuts_100.loc["DEF_Bust", "cut_score"] > cuts_100.loc["DEF_Top", "cut_score"] + 40.0
        assert cuts_100.loc["FWD_Bust", "verdetto"] == VERDICT_CUT
        assert cuts_100.loc["FWD_Top", "verdetto"] == VERDICT_KEEP

        # Upgrade coerenti rispetto agli svincolati nello stesso ruolo (escludendo FA_ZeroPV)
        assert "FA_FWD1" in str(cuts_100.loc["FWD_Bust", "miglior_svincolato_ruolo"])
        assert cuts_100.loc["FWD_Bust", "delta_overall_upgrade"] == pytest.approx(30.0)
        assert cuts_100.loc["FWD_Top", "delta_overall_upgrade"] == pytest.approx(-10.0)

        # Verifica tutte le regole di recupero crediti
        assert cuts_100.loc["FWD_Bust", "crediti_recupero"] == 20
        assert cuts_50.loc["FWD_Bust", "crediti_recupero"] == 10
        assert cuts_qti.loc["FWD_Bust", "crediti_recupero"] == 22
        assert cuts_fix.loc["FWD_Bust", "crediti_recupero"] == 1
        assert (cuts_fix["crediti_recupero"] == 1).all()

        # Fallback quando Qt.A/Qt.I mancano nel DataFrame -> max(1, round(PCA/4))
        master_no_qt = master.drop(columns=["Qt.A", "Qt.I"])
        cuts_fallback = recommend_cuts("TeamA", master_no_qt, rosters, refund_rule="qta_100").set_index("Nome")
        assert cuts_fallback.loc["FWD_Top", "crediti_recupero"] == round(140.0 / 4.0)
        assert cuts_fallback.loc["FWD_Bust", "crediti_recupero"] == 1

    def test_compute_repair_prices_scaling_bounds_and_no_nans(self) -> None:
        master = _synthetic_master_df()
        rosters = _synthetic_rosters()
        fa = get_free_agents(master, rosters)

        p_low = compute_repair_prices(fa, my_budget_totale=80, avg_league_budget=40, n_teams=8)
        p_high = compute_repair_prices(fa, my_budget_totale=200, avg_league_budget=120, n_teams=8)

        for df_p in (p_low, p_high):
            for col in ("prezzo_equo_riparazione", "max_bid_riparazione", "budget_share_pct"):
                assert not df_p[col].isna().any(), f"Trovati NaN in {col}"
            assert (df_p["prezzo_equo_riparazione"] >= 1).all()
            assert (df_p["max_bid_riparazione"] >= df_p["prezzo_equo_riparazione"]).all()
            assert (df_p["budget_share_pct"] >= 0.0).all()

        # Triplicando il budget medio lega, il prezzo del top svincolato FA_FWD1 cresce sensibilmente
        low_top = p_low.set_index("Nome").loc["FA_FWD1", "prezzo_equo_riparazione"]
        high_top = p_high.set_index("Nome").loc["FA_FWD1", "prezzo_equo_riparazione"]
        assert high_top > low_top * 2.0

        # Svincolato con PV == 0 resta a prezzo minimo 1
        assert p_high.set_index("Nome").loc["FA_ZeroPV", "prezzo_equo_riparazione"] == 1

    def test_scale_auction_prices_tab1_helper(self) -> None:
        master = _synthetic_master_df().head(3)
        scaled_1000 = scale_auction_prices(master, budget_asta=1000, base_budget=500)
        assert scaled_1000.loc[0, "Prezzo Asta (cr)"] == pytest.approx(56.0)
        assert scaled_1000.loc[0, "Max Bid (+15%)"] == pytest.approx(64.4)
        assert scaled_1000.loc[2, "Prezzo Asta (cr)"] == pytest.approx(0.0)
        assert scaled_1000.loc[2, "Max Bid (+15%)"] == pytest.approx(0.0)
