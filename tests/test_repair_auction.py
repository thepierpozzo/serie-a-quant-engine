"""Test unitari offline per engine/repair_auction.py (Asta di Riparazione)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from engine.lineup_optimizer import load_roster_file
from engine.repair_auction import (
    VERDICT_CUT,
    VERDICT_KEEP,
    compute_live_inflation_and_prices,
    compute_opponents_radar,
    compute_repair_prices,
    create_default_live_state,
    evaluate_live_bid_alert,
    extract_all_rostered_names,
    get_free_agents,
    get_live_synergies_and_plan_b,
    load_live_auction_state,
    recommend_cuts,
    register_live_pick,
    scale_auction_prices,
    toggle_watchlist_player,
    undo_last_pick,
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


class TestLiveAuctionWarRoom:
    def test_opponents_radar_max_bid_and_full_role_zero(self) -> None:
        master = _synthetic_master_df()
        # Aggiunge 2 portieri extra + un Milan GK per verificare reparto P pieno (3/3)
        extra_rows = pd.DataFrame(
            [
                {"Id": 101, "R": "P", "Nome": "GK_2", "Squadra": "Milan", "PV": 10, "xPV": 28.0, "Overall": 78.0, "xFM": 5.1, "Under/Over": 0.0, "PCA Classic": 12.0, "Qt.A": 8, "Qt.I": 8},
                {"Id": 102, "R": "P", "Nome": "GK_3", "Squadra": "Inter", "PV": 2, "xPV": 4.0, "Overall": 55.0, "xFM": 4.8, "Under/Over": 0.0, "PCA Classic": 1.0, "Qt.A": 1, "Qt.I": 1},
            ]
        )
        master_full = pd.concat([master, extra_rows], ignore_index=True)

        rosters = {
            "nome_lega": "Live Test",
            "budget_asta": 500,
            "squadra_utente": "TeamA",
            "crediti_residui": {"TeamA": 100, "TeamB": 40},
            "rose": {
                # TeamA ha già 3 portieri completi -> miss_P == 0, 22 slot mancanti totali
                "TeamA": [
                    {"nome": "GK_Top", "costo": 25},
                    {"nome": "GK_2", "costo": 10},
                    {"nome": "GK_3", "costo": 1},
                ],
                # TeamB ha 1 attaccante -> 24 slot mancanti totali, 40 crediti
                "TeamB": [
                    {"nome": "FWD_Rival", "costo": 105},
                ],
            },
        }
        state = create_default_live_state(mode="rosters", budget_asta=500)
        radar = compute_opponents_radar(rosters, master_full, state).set_index("Squadra")

        # TeamA: 100 - (22 - 1) = 79; reparto P pieno -> max_bid_P == 0, max_bid_A == 79
        assert radar.loc["TeamA", "slot_totali_mancanti"] == 22
        assert radar.loc["TeamA", "miss_P"] == 0
        assert radar.loc["TeamA", "max_bid_assoluto"] == 79
        assert radar.loc["TeamA", "max_bid_P"] == 0
        assert radar.loc["TeamA", "max_bid_A"] == 79

        # TeamB: 40 - (24 - 1) = 17
        assert radar.loc["TeamB", "slot_totali_mancanti"] == 24
        assert radar.loc["TeamB", "max_bid_assoluto"] == 17
        assert radar.loc["TeamB", "max_bid_P"] == 17

        # Con slot_targets già soddisfatti (0 mancanti) -> max_bid_assoluto == 0
        radar_full = compute_opponents_radar(
            rosters,
            master_full,
            state,
            slot_targets={"P": 3, "D": 0, "C": 0, "A": 0},
        ).set_index("Squadra")
        assert radar_full.loc["TeamA", "slot_totali_mancanti"] == 0
        assert radar_full.loc["TeamA", "max_bid_assoluto"] == 0

    def test_live_inflation_and_dynamic_pca_prices(self) -> None:
        master = _synthetic_master_df()
        rosters = _synthetic_rosters()

        # Stato iniziale (0 chiamate) -> inflation_index == 1.00
        st_zero = create_default_live_state(mode="scratch", budget_asta=500)
        res_zero = compute_live_inflation_and_prices(master, rosters, st_zero, user_team="TeamA")
        assert res_zero["inflation_index"] == pytest.approx(1.0)

        # 1 sola chiamata -> ancora 1.00 (< 2 chiamate)
        st_one = register_live_pick(st_zero, "FWD_Top", "TeamB", price=200, master_df=master)
        res_one = compute_live_inflation_and_prices(master, rosters, st_one, user_team="TeamA")
        assert res_one["inflation_index"] == pytest.approx(1.0)

        # 3 chiamate nettamente sopra stima PCA -> inflazione > 1.0 e pca_live rialzato
        st_high = register_live_pick(st_one, "MID_Top", "TeamB", price=80, master_df=master)
        st_high = register_live_pick(st_high, "DEF_Top", "TeamA", price=42, master_df=master)
        res_high = compute_live_inflation_and_prices(master, rosters, st_high, user_team="TeamA")
        assert res_high["inflation_index"] > 1.15

        # 3 chiamate nettamente sotto stima PCA -> inflazione < 1.0
        st_low = create_default_live_state(mode="scratch", budget_asta=500)
        st_low = register_live_pick(st_low, "FWD_Top", "TeamB", price=60, master_df=master)
        st_low = register_live_pick(st_low, "MID_Top", "TeamB", price=20, master_df=master)
        st_low = register_live_pick(st_low, "DEF_Top", "TeamA", price=10, master_df=master)
        res_low = compute_live_inflation_and_prices(master, rosters, st_low, user_team="TeamA")
        assert res_low["inflation_index"] < 0.85

        pca_high = res_high["free_agents_live_df"].set_index("Nome").loc["FA_FWD1", "pca_live"]
        pca_low = res_low["free_agents_live_df"].set_index("Nome").loc["FA_FWD1", "pca_live"]
        assert pca_high > pca_low

    def test_evaluate_live_bid_alert_and_plan_b_on_lost_watchlist(self) -> None:
        master = _synthetic_master_df()
        # Aggiunge un portiere Milan svincolato (alternanza 100% con GK_Top dell'Inter) e un 3° attaccante FA
        extra = pd.DataFrame(
            [
                {"Id": 201, "R": "P", "Nome": "FA_GK_Milan", "Squadra": "Milan", "PV": 12, "xPV": 34.0, "Overall": 85.0, "xFM": 5.4, "Under/Over": 0.0, "PCA Classic": 22.0, "Qt.A": 14, "Qt.I": 12},
                {"Id": 202, "R": "A", "Nome": "FA_FWD3", "Squadra": "Bologna", "PV": 11, "xPV": 30.0, "Overall": 81.0, "xFM": 7.2, "Under/Over": -0.3, "PCA Classic": 45.0, "Qt.A": 18, "Qt.I": 15},
            ]
        )
        master_ext = pd.concat([master, extra], ignore_index=True)
        rosters = _synthetic_rosters()
        state = create_default_live_state(mode="rosters", budget_asta=500, rosters_dict=rosters)

        # Semaforo OCCASIONE su FA_FWD1 (PCA ~62 -> offerta 20 cr è nettamente sotto 0.85 * pca_live)
        al_bargain = evaluate_live_bid_alert("FA_FWD1", 20, "TeamA", master_ext, state, rosters_dict=rosters)
        assert al_bargain["signal"] == "BARGAIN"
        assert "OCCASIONE" in al_bargain["label"]

        # Semaforo SOVRAPPREZZO su FA_FWD1 (offerta 250 cr >> max_bid_recommended)
        al_stop = evaluate_live_bid_alert("FA_FWD1", 250, "TeamA", master_ext, state, rosters_dict=rosters)
        assert al_stop["signal"] == "STOP"
        assert "LASCIA" in al_stop["label"]

        # Aggiunge FA_FWD1 alla watchlist e lo fa acquistare da TeamB -> Piano B automatico attivo
        state = toggle_watchlist_player(state, "FA_FWD1")
        state = register_live_pick(state, "FA_FWD1", "TeamB", price=70, master_df=master_ext)

        syn_plan = get_live_synergies_and_plan_b("TeamA", master_ext, rosters, state)
        assert len(syn_plan["plan_b_alerts"]) == 1
        pb = syn_plan["plan_b_alerts"][0]
        assert pb["lost_player"] == "FA_FWD1"
        assert pb["taken_by"] == "TeamB"
        assert pb["budget_freed"] >= 1
        assert len(pb["substitutes"]) >= 2
        assert all(s["Nome"] != "FA_FWD1" for s in pb["substitutes"])
        assert "FA_FWD3" in [s["Nome"] for s in pb["substitutes"]]
        assert sum(pb["redistributed_budget"].values()) >= 1

        # Verifica sinergia griglia portieri (TeamA ha GK_Top Inter -> FA_GK_Milan alternato 100%)
        assert "100%" in syn_plan["synergies_by_player"].get("FA_GK_Milan", "")

    def test_undo_last_pick_restores_exact_credits_and_slots_with_persistence(
        self, tmp_path: Path
    ) -> None:
        master = _synthetic_master_df()
        rosters = _synthetic_rosters()
        state_file = tmp_path / "auction_live_state.json"

        state0 = create_default_live_state(mode="scratch", budget_asta=500)
        radar0 = compute_opponents_radar(rosters, master, state0).set_index("Squadra")
        cred0 = int(radar0.loc["TeamA", "crediti_residui"])
        slots0 = int(radar0.loc["TeamA", "slot_totali_mancanti"])
        maxbid0 = int(radar0.loc["TeamA", "max_bid_assoluto"])

        state1 = register_live_pick(state0, "FA_FWD1", "TeamA", price=55, master_df=master, path=state_file)
        assert state_file.exists()
        radar1 = compute_opponents_radar(rosters, master, state1).set_index("Squadra")
        assert int(radar1.loc["TeamA", "crediti_residui"]) == cred0 - 55
        assert int(radar1.loc["TeamA", "slot_totali_mancanti"]) == slots0 - 1

        state_reverted, removed = undo_last_pick(state1, path=state_file)
        assert removed is not None and removed["player"] == "FA_FWD1"
        reloaded = load_live_auction_state(state_file, budget_asta=500)
        assert reloaded["picks"] == []

        radar_after = compute_opponents_radar(rosters, master, reloaded).set_index("Squadra")
        assert int(radar_after.loc["TeamA", "crediti_residui"]) == cred0
        assert int(radar_after.loc["TeamA", "slot_totali_mancanti"]) == slots0
        assert int(radar_after.loc["TeamA", "max_bid_assoluto"]) == maxbid0
