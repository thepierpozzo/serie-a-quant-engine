"""Test unitari offline per v3.1: listone_changelog, compute_listone_bugs e trend giocatore."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from engine.listone_changelog import (
    CHANGE_EXIT,
    CHANGE_NEW,
    CHANGE_PRICE_DOWN,
    CHANGE_PRICE_UP,
    CHANGE_TEAM,
    append_listone_changelog,
    compute_listone_changelog,
    compute_player_role_rank,
    get_player_matchday_trend,
    load_listone_changelog,
)
from engine.metrics import compute_listone_bugs


class TestListoneChangelog:
    def test_compute_listone_changelog_all_variation_types_and_persistence(
        self, tmp_path: Path
    ) -> None:
        old_df = pd.DataFrame(
            [
                {"Id": 1, "R": "A", "Nome": "AttStar", "Squadra": "Inter", "Qt.A": 30, "PCA Classic": 95.0},
                {"Id": 2, "R": "C", "Nome": "MidTransfer", "Squadra": "Genoa", "Qt.A": 12, "PCA Classic": 18.0},
                {"Id": 3, "R": "D", "Nome": "DefDrop", "Squadra": "Roma", "Qt.A": 14, "PCA Classic": 22.0},
                {"Id": 4, "R": "A", "Nome": "AttExit", "Squadra": "Monza", "Qt.A": 8, "PCA Classic": 6.5},
                {"Id": 5, "R": "P", "Nome": "GkFlat", "Squadra": "Napoli", "Qt.A": 15, "PCA Classic": 20.0},
            ]
        )
        new_df = pd.DataFrame(
            [
                {"Id": 1, "R": "A", "Nome": "AttStar", "Squadra": "Inter", "Qt.A": 32, "PCA Classic": 102.0},
                {"Id": 2, "R": "C", "Nome": "MidTransfer", "Squadra": "Atalanta", "Qt.A": 12, "PCA Classic": 18.5},
                {"Id": 3, "R": "D", "Nome": "DefDrop", "Squadra": "Roma", "Qt.A": 12, "PCA Classic": 17.0},
                {"Id": 5, "R": "P", "Nome": "GkFlat", "Squadra": "Napoli", "Qt.A": 15, "PCA Classic": 20.4},
                {"Id": 6, "R": "C", "Nome": "MidNew", "Squadra": "Como", "Qt.A": 9, "PCA Classic": 11.0},
            ]
        )

        cl = compute_listone_changelog(old_df, new_df, giornata=14, event_date="2026-12-02")
        assert not cl.empty

        by_key = {(r["Giocatore"], r["tipo_variazione"]): r for r in cl.to_dict(orient="records")}
        assert ("MidNew", CHANGE_NEW) in by_key
        assert ("AttExit", CHANGE_EXIT) in by_key
        assert ("MidTransfer", CHANGE_TEAM) in by_key
        assert "Genoa → Atalanta" in by_key[("MidTransfer", CHANGE_TEAM)]["dettaglio"]
        assert ("AttStar", CHANGE_PRICE_UP) in by_key
        assert by_key[("AttStar", CHANGE_PRICE_UP)]["delta_num"] == pytest.approx(2.0)
        assert ("DefDrop", CHANGE_PRICE_DOWN) in by_key
        assert by_key[("DefDrop", CHANGE_PRICE_DOWN)]["delta_num"] == pytest.approx(-2.0)
        # GkFlat non ha variazioni sopra soglia
        assert not any(r["Giocatore"] == "GkFlat" for r in cl.to_dict(orient="records"))

        # Test persistenza + deduplicazione append
        csv_path = tmp_path / "listone_changelog.csv"
        saved1 = append_listone_changelog(cl, path=csv_path)
        saved2 = append_listone_changelog(cl, path=csv_path)
        reloaded = load_listone_changelog(csv_path)
        assert len(saved1) == len(saved2) == len(reloaded) == len(cl)

        # Fallback su PCA Classic quando Qt.A non è presente
        old_no_qt = old_df.drop(columns=["Qt.A"])
        new_no_qt = new_df.drop(columns=["Qt.A"])
        cl_pca = compute_listone_changelog(old_no_qt, new_no_qt, giornata=14, event_date="2026-12-02")
        assert any(
            r["Giocatore"] == "AttStar" and r["tipo_variazione"] == CHANGE_PRICE_UP and r["delta_num"] == pytest.approx(7.0)
            for r in cl_pca.to_dict(orient="records")
        )


class TestListoneBugsAndTrend:
    def test_compute_listone_bugs_detects_oop_def_mid_value_and_excludes_low_pv(self) -> None:
        df = pd.DataFrame(
            [
                # Difensore offensivo Bug: (1.5 + 1.2) / 10 = 0.27 >= 0.22
                {"R": "D", "Nome": "DefBug", "PV": 10, "p_voto_auto": 0.90, "xG": 1.5, "xA": 1.2, "Under/Over": -0.10, "Overall": 82.0, "PCA Classic": 28.0, "stato_infermeria": "Disponibile", "giornate_stop": 0},
                # Difensore normale: (0.4 + 0.5) / 10 = 0.09 < 0.22
                {"R": "D", "Nome": "DefNormal", "PV": 10, "p_voto_auto": 0.90, "xG": 0.4, "xA": 0.5, "Under/Over": 0.05, "Overall": 72.0, "PCA Classic": 10.0, "stato_infermeria": "Disponibile", "giornate_stop": 0},
                # Centrocampista Bug per xG/PV: 3.2 / 10 = 0.32 >= 0.28 + anche 💎 Valore (Under/Over -0.60, Ov 85)
                {"R": "C", "Nome": "MidBugVal", "PV": 10, "p_voto_auto": 0.88, "xG": 3.2, "xA": 1.0, "Under/Over": -0.60, "Overall": 85.0, "PCA Classic": 45.0, "stato_infermeria": "Disponibile", "giornate_stop": 0},
                # Centrocampista Bug per (xG+xA)/PV: (2.0 + 3.0) / 10 = 0.50 >= 0.45
                {"R": "C", "Nome": "MidBugCombo", "PV": 10, "p_voto_auto": 0.80, "xG": 2.0, "xA": 3.0, "Under/Over": 0.10, "Overall": 80.0, "PCA Classic": 32.0, "stato_infermeria": "Disponibile", "giornate_stop": 0},
                # Difensore con PV < 4 -> ESCLUSO anche con xG altissimi!
                {"R": "D", "Nome": "DefLowPV", "PV": 3, "p_voto_auto": 0.70, "xG": 1.2, "xA": 0.8, "Under/Over": -0.80, "Overall": 76.0, "PCA Classic": 18.0, "stato_infermeria": "Disponibile", "giornate_stop": 0},
                # Centrocampista con p_voto_auto < 0.55 -> ESCLUSO da Bug
                {"R": "C", "Nome": "MidLowStart", "PV": 6, "p_voto_auto": 0.40, "xG": 2.5, "xA": 1.0, "Under/Over": 0.0, "Overall": 70.0, "PCA Classic": 12.0, "stato_infermeria": "Disponibile", "giornate_stop": 0},
                # Attaccante sano Buy-Low Ov >= 70 -> 💎 Valore (ma non ⚡ Bug perché A)
                {"R": "A", "Nome": "AttValue", "PV": 11, "p_voto_auto": 0.92, "xG": 5.5, "xA": 1.2, "Under/Over": -0.55, "Overall": 84.0, "PCA Classic": 75.0, "stato_infermeria": "Disponibile", "giornate_stop": 0},
                # Attaccante infortunato -> NON 💎 Valore
                {"R": "A", "Nome": "AttInjured", "PV": 9, "p_voto_auto": 0.0, "xG": 4.0, "xA": 1.0, "Under/Over": -0.60, "Overall": 78.0, "PCA Classic": 40.0, "stato_infermeria": "Lungo stop", "giornate_stop": 8},
            ]
        )

        badges = compute_listone_bugs(df)
        by_name = dict(zip(df["Nome"], badges))

        assert "⚡ Bug" in by_name["DefBug"]
        assert by_name["DefNormal"] == ""
        assert "⚡ Bug" in by_name["MidBugVal"] and "💎 Valore" in by_name["MidBugVal"]
        assert "⚡ Bug" in by_name["MidBugCombo"]
        assert by_name["DefLowPV"] == ""
        assert "⚡ Bug" not in by_name["MidLowStart"]
        assert by_name["AttValue"] == "💎 Valore"
        assert by_name["AttInjured"] == ""

    def test_role_rank_and_matchday_trend_real_and_synthetic(self) -> None:
        master = pd.DataFrame(
            [
                {"Id": 10, "R": "C", "Nome": "Mid1", "Overall": 88.0, "xFM": 7.6, "MV": 6.5, "FM": 7.7, "PV": 12, "Trend": 0.4},
                {"Id": 11, "R": "C", "Nome": "Mid2", "Overall": 81.0, "xFM": 6.9, "MV": 6.2, "FM": 6.8, "PV": 10, "Trend": -0.2},
                {"Id": 12, "R": "A", "Nome": "Att1", "Overall": 91.0, "xFM": 8.2, "MV": 6.4, "FM": 8.4, "PV": 0, "Trend": 0.0},
            ]
        )
        r1, tot_c, lbl_c = compute_player_role_rank(master, "Mid2")
        assert (r1, tot_c, lbl_c) == (2, 2, "Centrocampisti")

        # Serie reale da voti_giornate
        voti = pd.DataFrame(
            [
                {"G": 11, "Id": 10, "Nome": "Mid1", "Voto": 6.5, "Fantavoto": 9.5, "ha_voto": True},
                {"G": 12, "Id": 10, "Nome": "Mid1", "Voto": 6.0, "Fantavoto": 6.0, "ha_voto": True},
                {"G": 13, "Id": 10, "Nome": "Mid1", "Voto": 7.0, "Fantavoto": 10.0, "ha_voto": True},
            ]
        )
        tr_real, is_real = get_player_matchday_trend(master.iloc[0], voti_giornate_df=voti, current_g=13)
        assert is_real is True and len(tr_real) == 3

        # Serie sintetica deterministica in Demo Mode
        tr_syn1, is_real_syn = get_player_matchday_trend(master.iloc[1], voti_giornate_df=None, current_g=13)
        tr_syn2, _ = get_player_matchday_trend(master.iloc[1], voti_giornate_df=None, current_g=13)
        assert is_real_syn is False and len(tr_syn1) == 8
        assert tr_syn1.equals(tr_syn2)

        # PV == 0 -> DataFrame vuoto
        tr_zero, _ = get_player_matchday_trend(master.iloc[2], voti_giornate_df=None, current_g=13)
        assert tr_zero.empty

    def test_player_card_and_matchday_grid_offline(self) -> None:
        from app.player_card import build_player_card_html
        from engine.player_profile import (
            build_player_card_data,
            build_player_matchday_grid,
            enrich_classic_stats_columns,
        )

        player = {
            "Id": 77,
            "R": "C",
            "Nome": "TestPlayer",
            "Squadra": "Roma",
            "PV": 2,
            "giornate_giocate": 4,
            "titolarita_pct": 50.0,
            "MV": 6.5,
            "FM": 7.5,
            "xFM": 7.1,
            "Overall": 78.4,
            "Gf": 1,
            "Ass": 1,
            "Amm": 1,
            "Esp": 0,
            "Gs": 0,
        }

        enriched = enrich_classic_stats_columns(pd.DataFrame([player]))
        assert enriched.loc[0, "PV/G"] == "2/4"
        assert enriched.loc[0, "Tit%"] == pytest.approx(50.0)
        assert int(enriched.loc[0, "Gol"]) == 1
        assert int(enriched.loc[0, "Ass"]) == 1
        assert int(enriched.loc[0, "Amm"]) == 1
        assert int(enriched.loc[0, "Esp"]) == 0

        # 1. Modalità con colonne titolare/subentrato esplicite -> 3 colori Titolare / Subentrato / Non ha giocato
        voti_split = pd.DataFrame(
            [
                {"G": 1, "Id": 77, "Nome": "TestPlayer", "Voto": 6.5, "Fantavoto": 9.5, "ha_voto": True, "is_sv": False, "titolare": True, "Gf": 1, "Ass": 0, "Amm": 0, "Esp": 0},
                {"G": 2, "Id": 77, "Nome": "TestPlayer", "Voto": 6.0, "Fantavoto": 6.5, "ha_voto": True, "is_sv": False, "titolare": False, "Gf": 0, "Ass": 1, "Amm": 1, "Esp": 0},
            ]
        )
        grid_split = build_player_matchday_grid(player, voti_giornate_df=voti_split, current_g=4)
        assert grid_split["has_data"] is True
        assert grid_split["has_starter_split"] is True
        assert [c["color_key"] for c in grid_split["cells"]] == ["green", "blue", "gray", "gray"]
        assert grid_split["counts"] == {"green": 1, "blue": 1, "gray": 2}
        assert "Voto 6.5" in grid_split["cells"][0]["tooltip"]

        # 2. Fallback Excel voti Fantacalcio standard (solo ha_voto / is_sv)
        voti_std = pd.DataFrame(
            [
                {"G": 1, "Id": 77, "Nome": "TestPlayer", "Voto": 6.5, "Fantavoto": 9.5, "ha_voto": True, "is_sv": False, "Gf": 1, "Ass": 0, "Amm": 0, "Esp": 0},
                {"G": 2, "Id": 77, "Nome": "TestPlayer", "Voto": None, "Fantavoto": None, "ha_voto": False, "is_sv": True, "Gf": 0, "Ass": 0, "Amm": 0, "Esp": 0},
            ]
        )
        card_std = build_player_card_data(player, voti_giornate_df=voti_std, current_g=4)
        assert card_std["matchday_grid"]["has_starter_split"] is False
        assert card_std["matchday_grid"]["legend"]["green"] == "A voto"
        assert card_std["matchday_grid"]["legend"]["blue"] == "S.V. / Subentrato"
        html_std = build_player_card_html(card_std)
        assert "TestPlayer" in html_std
        assert "2/4" in html_std
        assert "50%" in html_std
        assert "1a" in html_std and "4a" in html_std
        assert "Voto 6.5" in html_std

        # 3. Demo Mode (nessun voti_giornate) -> nessuna giornata finta
        card_demo = build_player_card_data(player, voti_giornate_df=pd.DataFrame(), current_g=4)
        assert card_demo["matchday_grid"]["has_data"] is False
        assert card_demo["matchday_grid"]["cells"] == []
        html_demo = build_player_card_html(card_demo)
        assert "non disponibile" in html_demo.lower()
