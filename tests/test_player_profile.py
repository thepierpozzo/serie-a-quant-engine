"""Test unitari offline per engine/player_profile.py (compare_two_players)."""

from __future__ import annotations

import pandas as pd
import pytest

import engine
from engine.player_profile import build_serie_a_team_profile, compare_two_players, compute_mv_no_bonus


def _sample_master_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Id": 1,
                "R": "A",
                "Nome": "Bomber Alpha",
                "Squadra": "Inter",
                "PV": 12,
                "giornate_giocate": 13,
                "titolarita_pct": 92.0,
                "MV": 6.55,
                "FM": 8.40,
                "xFM": 8.15,
                "Gf": 8,
                "Ass": 2,
                "Amm": 1,
                "Esp": 0,
                "Gs": 0,
                "xG": 7.1,
                "xA": 1.8,
                "Forma": 78.0,
                "sigma_FM": 1.45,
                "Overall": 91.5,
                "V_percepito": 86.0,
                "Qt.A": 36,
                "stato_infermeria": "Disponibile",
            },
            {
                "Id": 2,
                "R": "A",
                "Nome": "Punta Beta",
                "Squadra": "Milan",
                "PV": 10,
                "giornate_giocate": 13,
                "titolarita_pct": 70.0,
                "MV": 6.25,
                "FM": 7.35,
                "xFM": 7.60,
                "Gf": 4,
                "Ass": 3,
                "Amm": 2,
                "Esp": 0,
                "Gs": 0,
                "xG": 5.2,
                "xA": 2.4,
                "Forma": 62.0,
                "sigma_FM": 1.10,
                "Overall": 82.0,
                "V_percepito": 68.5,
                "Qt.A": 26,
                "stato_infermeria": "Disponibile",
            },
            {
                "Id": 3,
                "R": "D",
                "Nome": "Terzino Gamma",
                "Squadra": "Napoli",
                "PV": 13,
                "giornate_giocate": 13,
                "titolarita_pct": 96.0,
                "MV": 6.45,
                "FM": 7.05,
                "xFM": 6.95,
                "Gf": 1,
                "Ass": 4,
                "Amm": 2,
                "Esp": 0,
                "Gs": 0,
                "xG": 1.2,
                "xA": 3.1,
                "Forma": 74.0,
                "sigma_FM": 0.78,
                "Overall": 86.0,
                "V_percepito": 61.0,
                "Qt.A": 18,
                "stato_infermeria": "Disponibile",
            },
            {
                "Id": 4,
                "R": "P",
                "Nome": "Portiere Uno",
                "Squadra": "Juventus",
                "PV": 13,
                "giornate_giocate": 13,
                "titolarita_pct": 100.0,
                "MV": 6.35,
                "FM": 5.65,
                "xFM": 5.55,
                "Gf": 0,
                "Ass": 0,
                "Amm": 0,
                "Esp": 0,
                "Gs": 9,
                "xG": float("nan"),
                "xA": float("nan"),
                "xGA": 10.2,
                "Forma": 70.0,
                "sigma_FM": 0.92,
                "Overall": 88.0,
                "V_percepito": 55.0,
                "Qt.A": 16,
                "stato_infermeria": "Disponibile",
            },
            {
                "Id": 5,
                "R": "P",
                "Nome": "Portiere Due",
                "Squadra": "Roma",
                "PV": 11,
                "giornate_giocate": 13,
                "titolarita_pct": 85.0,
                "MV": 6.10,
                "FM": 4.95,
                "xFM": 5.05,
                "Gf": 0,
                "Ass": 0,
                "Amm": 1,
                "Esp": 0,
                "Gs": 15,
                "xG": float("nan"),
                "xA": float("nan"),
                "xGA": 14.1,
                "Forma": 48.0,
                "sigma_FM": 1.25,
                "Overall": 77.0,
                "V_percepito": 39.0,
                "Qt.A": 12,
                "stato_infermeria": "Disponibile",
            },
            {
                "Id": 6,
                "R": "C",
                "Nome": "Esordiente Zero",
                "Squadra": "Como",
                "PV": 0,
                "giornate_giocate": 13,
                "titolarita_pct": 0.0,
                "MV": 0.0,
                "FM": 0.0,
                "xFM": 6.00,
                "Gf": 0,
                "Ass": 0,
                "Amm": 0,
                "Esp": 0,
                "Gs": 0,
                "xG": float("nan"),
                "xA": float("nan"),
                "Forma": 30.0,
                "sigma_FM": 1.35,
                "Overall": 55.0,
                "V_percepito": 5.0,
                "Qt.A": 3,
                "stato_infermeria": "Disponibile",
            },
        ]
    )


class TestCompareTwoPlayers:
    def test_export_and_same_role_comparison_with_voti(self) -> None:
        assert hasattr(engine, "compare_two_players")

        master = _sample_master_df()
        voti = pd.DataFrame(
            [
                {"G": 1, "Id": 1, "Nome": "Bomber Alpha", "Voto": 7.0, "Fantavoto": 10.0, "ha_voto": True, "is_sv": False, "Gf": 1, "Ass": 0},
                {"G": 2, "Id": 2, "Nome": "Punta Beta", "Voto": 6.5, "Fantavoto": 7.5, "ha_voto": True, "is_sv": False, "Gf": 0, "Ass": 1},
            ]
        )

        res = compare_two_players(master, "Bomber Alpha", "Punta Beta", voti_df=voti)
        assert res["same_role"] is True
        assert res["player_a"]["nome"] == "Bomber Alpha"
        assert res["player_b"]["nome"] == "Punta Beta"
        assert res["player_a"]["matchday_grid"]["has_data"] is True
        assert res["player_b"]["matchday_grid"]["has_data"] is True

        by_key = {m["key"]: m for m in res["metrics"]}
        for required_key in (
            "Overall",
            "xFM",
            "FM",
            "MV",
            "PV/G",
            "titolarita_pct",
            "Gol",
            "Assist",
            "xG",
            "xA",
            "Forma",
            "sigma_FM",
            "V_percepito",
            "Qt.A",
        ):
            assert required_key in by_key

        assert by_key["Overall"]["winner"] == "A"
        assert by_key["xFM"]["winner"] == "A"
        assert by_key["Assist"]["winner"] == "B"
        assert by_key["xA"]["winner"] == "B"
        # Volatilità minore è migliore -> Punta Beta (1.10 < 1.45) vince!
        assert by_key["sigma_FM"]["higher_is_better"] is False
        assert by_key["sigma_FM"]["winner"] == "B"
        assert by_key["PV/G"]["delta_display"] == "+2 PV"

        assert len(res["normalized_profile"]) == 6
        assert res["verdict"]["overall_winner"] == "A"
        assert res["verdict"]["upside_winner"] == "A"
        assert "Bomber Alpha" in res["verdict"]["summary"]
        assert res["wins"]["A"] + res["wins"]["B"] + res["wins"]["tie"] == len(res["metrics"])

    def test_goalkeeper_and_cross_role_comparisons(self) -> None:
        master = _sample_master_df()

        # Portiere vs Portiere: include Gs e xGA (lower is better)
        gk_cmp = compare_two_players(master, "Portiere Uno", "Portiere Due")
        assert gk_cmp["same_role"] is True
        gk_by_key = {m["key"]: m for m in gk_cmp["metrics"]}
        assert "Gs" in gk_by_key
        assert gk_by_key["Gs"]["higher_is_better"] is False
        assert gk_by_key["Gs"]["winner"] == "A"  # 9 < 15
        assert "xGA" in gk_by_key
        assert gk_by_key["xGA"]["winner"] == "A"  # 10.2 < 14.1
        assert "xG" not in gk_by_key

        # Cross-ruolo (D vs A)
        cross_cmp = compare_two_players(master, "Terzino Gamma", "Bomber Alpha")
        assert cross_cmp["same_role"] is False
        assert "cross-ruolo" in cross_cmp["verdict"]["summary"].lower()

        # Cross-ruolo con portiere (P vs A) -> include Gs, xG ha "nd" per il portiere
        pa_cmp = compare_two_players(master, "Portiere Uno", "Bomber Alpha")
        assert pa_cmp["same_role"] is False
        pa_by_key = {m["key"]: m for m in pa_cmp["metrics"]}
        assert "Gs" in pa_by_key
        assert pa_by_key["xG"]["winner"] == "nd"
        assert pa_by_key["xG"]["display_a"] == "—"

    def test_missing_xg_xa_zero_pv_and_invalid_player(self) -> None:
        master_no_adv = _sample_master_df().drop(columns=["xG", "xA", "xGA"])
        res_zero = compare_two_players(master_no_adv, "Esordiente Zero", "Punta Beta")
        by_key = {m["key"]: m for m in res_zero["metrics"]}
        assert "xG" not in by_key and "xA" not in by_key
        assert by_key["PV/G"]["display_a"] == "0/13"
        assert res_zero["verdict"]["overall_winner"] == "B"

        with pytest.raises(ValueError, match="non trovato"):
            compare_two_players(master_no_adv, "Fantasma XYZ", "Punta Beta")


class TestBuildSerieATeamProfile:
    def _team_master_df(self) -> pd.DataFrame:
        rows = []
        idx = 1
        # 1 P + 4 D + 4 C + 3 A per Inter (sufficiente per 4-4-2 / 4-3-3 / 3-4-3)
        specs = [
            ("P", "GK One", 86.0, 5.4, 100.0, 0, 10),
            ("D", "Def 1", 84.0, 6.6, 95.0, 1, 0),
            ("D", "Def 2", 80.0, 6.3, 90.0, 0, 0),
            ("D", "Def 3", 78.0, 6.1, 85.0, 0, 0),
            ("D", "Def 4", 75.0, 5.9, 80.0, 0, 0),
            ("C", "Mid 1", 88.0, 7.2, 95.0, 3, 0),
            ("C", "Mid 2", 82.0, 6.8, 88.0, 2, 0),
            ("C", "Mid 3", 79.0, 6.5, 82.0, 1, 0),
            ("C", "Mid 4", 74.0, 6.0, 65.0, 0, 0),
            ("A", "Att 1", 92.0, 8.4, 96.0, 8, 0),
            ("A", "Att 2", 85.0, 7.6, 88.0, 5, 0),
            ("A", "Att 3", 76.0, 6.9, 55.0, 2, 0),
        ]
        for role, name, ov, xfm, tit, gf, gs in specs:
            rows.append(
                {
                    "Id": idx,
                    "R": role,
                    "Nome": name,
                    "Squadra": "Inter",
                    "PV": 12 if tit >= 80 else 7,
                    "giornate_giocate": 13,
                    "titolarita_pct": tit,
                    "p_start_auto": tit / 100.0,
                    "p_voto_auto": min(1.0, tit / 100.0 + 0.05),
                    "MV": 6.4,
                    "FM": xfm + 0.1,
                    "xFM": xfm,
                    "Gf": gf,
                    "Ass": 1,
                    "Amm": 1,
                    "Esp": 0,
                    "Gs": gs,
                    "Overall": ov,
                    "stato_infermeria": "Disponibile",
                }
            )
            idx += 1
        return pd.DataFrame(rows)

    def test_team_profile_with_calendar_and_voti(self) -> None:
        assert hasattr(engine, "build_serie_a_team_profile")
        master = self._team_master_df()
        cal = pd.DataFrame(
            [
                {
                    "Giornata": 14,
                    "Casa": "Inter",
                    "Trasferta": "Milan",
                    "Data_Ora": "2026-12-28 20:45",
                    "lambda_casa": 1.85,
                    "lambda_trasferta": 1.05,
                    "fonte": "demo",
                }
            ]
        )
        voti = pd.DataFrame(
            [
                {"G": 1, "Id": 1, "Nome": "GK One", "Voto": 6.5, "Gs": 0, "ha_voto": True},
                {"G": 2, "Id": 1, "Nome": "GK One", "Voto": 6.0, "Gs": 2, "ha_voto": True},
                {"G": 3, "Id": 1, "Nome": "GK One", "Voto": 7.0, "Gs": 0, "ha_voto": True},
            ]
        )

        prof = build_serie_a_team_profile(master, "Inter", calendario_df=cal, voti_df=voti)
        assert prof["team_name"] == "Inter"
        assert prof["next_match"] is not None
        assert prof["next_match"]["opponent"] == "Milan"
        assert prof["next_match"]["venue_label"] == "Casa"
        assert prof["next_match"]["lambda_for"] == pytest.approx(1.85)
        assert prof["probable_xi"]["count"] == 11
        assert prof["probable_xi"]["total_xfm"] > 60.0
        assert sum(len(prof["roster_by_role"][r]) for r in ("P", "D", "C", "A")) == 12
        assert prof["season_stats"]["gol_fatti"] == 22
        assert prof["season_stats"]["gol_subiti"] == 10
        assert prof["season_stats"]["clean_sheet"] == 2
        assert prof["season_stats"]["has_voti_history"] is True

    def test_team_profile_without_calendar_or_voti(self) -> None:
        master = self._team_master_df()
        prof = build_serie_a_team_profile(master, "inter", calendario_df=None, voti_df=None)
        assert prof["next_match"] is None
        assert prof["season_stats"]["clean_sheet"] is None
        assert prof["season_stats"]["has_voti_history"] is False
        assert prof["season_stats"]["gf_per_partita"] == pytest.approx(22 / 13, abs=0.01)

        with pytest.raises(ValueError, match="non trovata"):
            build_serie_a_team_profile(master, "Squadra Inesistente")


class TestMvNoBonusAndSymmetricCompare:
    def test_compute_mv_no_bonus_filters_bonus_and_handles_missing(self) -> None:
        assert hasattr(engine, "compute_mv_no_bonus")
        assert compute_mv_no_bonus(None, "Player A") is None
        assert compute_mv_no_bonus(pd.DataFrame(), "Player A") is None

        voti = pd.DataFrame(
            [
                # G1: voto puro senza bonus/malus (6.5 == 6.5) -> inclusa
                {"G": 1, "Id": 10, "Nome": "Player A", "Squadra": "Inter", "Voto": 6.5, "Fantavoto": 6.5, "ha_voto": True},
                # G2: gol (+3) -> esclusa
                {"G": 2, "Id": 10, "Nome": "Player A", "Squadra": "Inter", "Voto": 7.0, "Fantavoto": 10.0, "ha_voto": True},
                # G3: ammonizione (-0.5) -> esclusa
                {"G": 3, "Id": 10, "Nome": "Player A", "Squadra": "Inter", "Voto": 6.0, "Fantavoto": 5.5, "ha_voto": True},
                # G4: voto puro senza bonus/malus (7.5 == 7.5) -> inclusa
                {"G": 4, "Id": 10, "Nome": "Player A", "Squadra": "Inter", "Voto": 7.5, "Fantavoto": 7.5, "ha_voto": True},
                # Player B: solo bonus -> None
                {"G": 1, "Id": 11, "Nome": "Player B", "Squadra": "Milan", "Voto": 6.5, "Fantavoto": 9.5, "ha_voto": True},
            ]
        )
        assert compute_mv_no_bonus(voti, "Player A", squadra="Inter", player_id=10) == pytest.approx(7.0)
        assert compute_mv_no_bonus(voti, "Player B", squadra="Milan", player_id=11) is None

        # Fallback su colonne evento quando Fantavoto non è presente
        voti_no_fv = pd.DataFrame(
            [
                {"G": 1, "Nome": "Player C", "Voto": 6.0, "Gf": 0, "Ass": 0, "Amm": 0, "Esp": 0, "Gs": 0},
                {"G": 2, "Nome": "Player C", "Voto": 7.0, "Gf": 1, "Ass": 0, "Amm": 0, "Esp": 0, "Gs": 0},
                {"G": 3, "Nome": "Player C", "Voto": 6.5, "Gf": 0, "Ass": 0, "Amm": 0, "Esp": 0, "Gs": 0},
            ]
        )
        assert compute_mv_no_bonus(voti_no_fv, "Player C") == pytest.approx(6.25)

    def test_compare_two_players_symmetric_rows_with_calendar_and_voti(self) -> None:
        master = _sample_master_df()
        cal = pd.DataFrame(
            [
                {"Giornata": 14, "Casa": "Inter", "Trasferta": "Milan", "Data_Ora": "2026-12-28 20:45", "lambda_casa": 1.9, "lambda_trasferta": 1.1, "fonte": "demo"},
            ]
        )
        voti = pd.DataFrame(
            [
                {"G": 1, "Id": 1, "Nome": "Bomber Alpha", "Squadra": "Inter", "Voto": 6.5, "Fantavoto": 6.5, "ha_voto": True},
                {"G": 2, "Id": 1, "Nome": "Bomber Alpha", "Squadra": "Inter", "Voto": 7.5, "Fantavoto": 10.5, "ha_voto": True},
                {"G": 1, "Id": 2, "Nome": "Punta Beta", "Squadra": "Milan", "Voto": 6.0, "Fantavoto": 6.0, "ha_voto": True},
            ]
        )
        res = compare_two_players(master, "Bomber Alpha", "Punta Beta", voti_df=voti, calendario_df=cal)

        next_labels = [r["label"] for r in res["next_matchday_rows"]]
        assert next_labels == ["VS", "FVA", "xTit", "FMvs", "Gol", "Assist", "Gialli", "Rossi"]
        vs_row = next(r for r in res["next_matchday_rows"] if r["label"] == "VS")
        assert "Milan" in vs_row["val_a"] and "Inter" in vs_row["val_b"]
        assert vs_row["winner"] == "none"

        season_labels = [r["label"] for r in res["season_rows"]]
        assert season_labels == [
            "FM", "xFM", "MV", "xMV", "MVnoB", "FIA", "PV/G", "% Titolarità", "Gol", "Assist", "Gialli", "Rossi"
        ]
        mvnob_row = next(r for r in res["season_rows"] if r["label"] == "MVnoB")
        assert mvnob_row["val_a"] == "6.50"
        assert mvnob_row["val_b"] == "6.00"
        assert mvnob_row["winner"] == "A"
