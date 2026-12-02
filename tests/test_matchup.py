"""Test unitari offline per FotMob fixtures/table, moltiplicatori ruolo-specifici e quote."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import requests

from engine.ingestion import (
    CALENDARIO_QUOTE_COLS,
    fetch_fotmob_fixtures_and_table,
    parse_fotmob_fixtures_and_table,
)
from engine.matchup import (
    MATCHUP_AUTO_LABEL,
    MULTIPLIER_MAX,
    MULTIPLIER_MIN,
    compute_role_matchup_multiplier,
    enrich_with_matchup,
    get_calendario_metadata,
    load_calendario_quote,
    load_matchup_overrides,
    load_matchup_preset_labels,
    load_probabili_weekend,
    odds_to_expected_goals,
    save_probabili_weekend,
)


def _mock_fotmob_next_data() -> dict[str, Any]:
    return {
        "props": {
            "pageProps": {
                "table": [
                    {
                        "data": {
                            "table": {
                                "all": [
                                    {"name": "Internazionale", "played": 13, "scoresStr": "34-10"},
                                    {"name": "Bologna", "played": 13, "scoresStr": "18-17"},
                                    {"name": "Roma", "played": 13, "scoresStr": "26-11"},
                                    {"name": "Venezia", "played": 13, "scoresStr": "8-28"},
                                ],
                                "xg": [
                                    {"name": "Internazionale", "played": 13, "xg": 32.5, "xgConceded": 11.0},
                                    {"name": "Bologna", "played": 13, "xg": 17.8, "xgConceded": 16.5},
                                    {"name": "Roma", "played": 13, "xg": 25.0, "xgConceded": 12.2},
                                    {"name": "Venezia", "played": 13, "xg": 10.2, "xgConceded": 27.4},
                                ],
                            }
                        }
                    }
                ],
                "fixtures": {
                    "allMatches": [
                        {
                            "round": "13",
                            "roundName": 13,
                            "home": {"name": "Roma"},
                            "away": {"name": "Venezia"},
                            "status": {"utcTime": "2026-11-29T14:00:00Z", "started": True, "finished": True, "cancelled": False},
                        },
                        {
                            "round": "14",
                            "roundName": 14,
                            "home": {"name": "Internazionale"},
                            "away": {"name": "Venezia"},
                            "status": {"utcTime": "2026-12-05T17:00:00Z", "started": False, "finished": False, "cancelled": False},
                        },
                        {
                            "round": "14",
                            "roundName": 14,
                            "home": {"name": "Bologna"},
                            "away": {"name": "Roma"},
                            "status": {"utcTime": "2026-12-04T19:45:00Z", "started": False, "finished": False, "cancelled": False},
                        },
                    ]
                },
            }
        }
    }


def _mini_roster_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"Id": 1, "R": "P", "Nome": "GK_Inter", "Squadra": "Inter", "PV": 13, "xFM": 5.5, "xMV": 6.3, "Forma_grezza": 5.5},
            {"Id": 2, "R": "D", "Nome": "DEF_Inter", "Squadra": "Inter", "PV": 13, "xFM": 6.6, "xMV": 6.4, "Forma_grezza": 6.6},
            {"Id": 3, "R": "C", "Nome": "MID_Inter", "Squadra": "Inter", "PV": 13, "xFM": 7.2, "xMV": 6.4, "Forma_grezza": 7.2},
            {"Id": 4, "R": "A", "Nome": "FWD_Inter", "Squadra": "Inter", "PV": 13, "xFM": 8.2, "xMV": 6.5, "Forma_grezza": 8.2},
            {"Id": 5, "R": "P", "Nome": "GK_Venezia", "Squadra": "Venezia", "PV": 13, "xFM": 4.8, "xMV": 6.0, "Forma_grezza": 4.8},
            {"Id": 6, "R": "A", "Nome": "FWD_NoMatch", "Squadra": "Parma", "PV": 10, "xFM": 6.5, "xMV": 6.0, "Forma_grezza": 6.5},
        ]
    )


class TestFotMobFixturesAndTableParsing:
    def test_parse_mock_fixtures_and_table_computes_canonical_teams_and_lambdas(self) -> None:
        html = f'<html><script id="__NEXT_DATA__">{json.dumps(_mock_fotmob_next_data())}</script></html>'
        fixtures_df, profiles_df = parse_fotmob_fixtures_and_table(html, target_round=14)

        assert list(fixtures_df.columns) == list(CALENDARIO_QUOTE_COLS)
        assert len(fixtures_df) == 2
        assert len(profiles_df) == 4
        assert set(fixtures_df["Giornata"].unique()) == {14}

        # Nomi canonici: Internazionale -> Inter, ordinati cronologicamente (Bologna-Roma il 4 dic prima di Inter-Venezia il 5 dic)
        assert fixtures_df.loc[0, "Casa"] == "Bologna"
        assert fixtures_df.loc[0, "Trasferta"] == "Roma"
        assert fixtures_df.loc[0, "Data_Ora"] == "2026-12-04 20:45"

        assert fixtures_df.loc[1, "Casa"] == "Inter"
        assert fixtures_df.loc[1, "Trasferta"] == "Venezia"
        assert fixtures_df.loc[1, "fonte"] == "fotmob"
        # Inter forte in casa vs Venezia debole -> lambda_casa >> lambda_trasferta
        assert fixtures_df.loc[1, "lambda_casa"] > 2.2
        assert fixtures_df.loc[1, "lambda_trasferta"] < 0.8

    def test_fetch_preserves_manual_odds_unless_forced(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        html = f'<html><script id="__NEXT_DATA__">{json.dumps(_mock_fotmob_next_data())}</script></html>'

        class MockResp:
            def __init__(self, text: str) -> None:
                self.text = text

            def raise_for_status(self) -> None:
                return None

        monkeypatch.setattr(requests.Session, "get", lambda self, url, **kw: MockResp(html))
        cal_csv = tmp_path / "calendario_quote.csv"

        # 1. Prima scrittura da FotMob
        df1 = fetch_fotmob_fixtures_and_table(target_round=14, output_path=cal_csv)
        assert cal_csv.exists()
        assert df1["quota_1"].isna().all()

        # 2. L'utente inserisce quote manuali per Inter-Venezia
        df1.loc[df1["Casa"] == "Inter", ["quota_1", "quota_X", "quota_2", "quota_over25"]] = [1.20, 6.50, 14.0, 1.55]
        df1.to_csv(cal_csv, index=False)

        # 3. Nuovo fetch senza force_fixtures=True -> preserva le quote manuali!
        df2 = fetch_fotmob_fixtures_and_table(target_round=14, output_path=cal_csv, force_fixtures=False)
        inter_row = df2[df2["Casa"] == "Inter"].iloc[0]
        assert inter_row["quota_1"] == pytest.approx(1.20)
        assert inter_row["quota_over25"] == pytest.approx(1.55)
        assert inter_row["fonte"] == "quote_manuali"

        # 4. Con force_fixtures=True -> sovrascrive pulito
        df3 = fetch_fotmob_fixtures_and_table(target_round=14, output_path=cal_csv, force_fixtures=True)
        assert df3["quota_1"].isna().all()
        assert (df3["fonte"] == "fotmob").all()


class TestRoleSpecificMatchupAndOdds:
    def test_role_specific_directions_and_neutral_center(self) -> None:
        # 1. Partita media (1.30 vs 1.30) -> tutti i ruoli centrati esattamente a 1.00
        for role in ("P", "D", "C", "A"):
            assert compute_role_matchup_multiplier(1.30, 1.30, role) == pytest.approx(1.0, abs=1e-4)

        # 2. Squadra forte in casa vs debole -> tutti i ruoli > 1.00
        for role in ("P", "D", "C", "A"):
            m = compute_role_matchup_multiplier(2.30, 0.65, role)
            assert 1.00 < m <= MULTIPLIER_MAX

        # 3. Partita equilibrata da Over (2.1 vs 2.0) -> A e C > 1.00, P < 1.00
        m_a_over = compute_role_matchup_multiplier(2.1, 2.0, "A")
        m_c_over = compute_role_matchup_multiplier(2.1, 2.0, "C")
        m_p_over = compute_role_matchup_multiplier(2.1, 2.0, "P")
        assert m_a_over > 1.03
        assert m_c_over > 1.02
        assert m_p_over < 0.96

        # 4. Partita bloccata da Under (0.7 vs 0.7) -> P > 1.00, A < 1.00
        m_p_under = compute_role_matchup_multiplier(0.7, 0.7, "P")
        m_d_under = compute_role_matchup_multiplier(0.7, 0.7, "D")
        m_a_under = compute_role_matchup_multiplier(0.7, 0.7, "A")
        assert m_p_under > 1.05
        assert m_d_under > 1.02
        assert m_a_under < 0.96

    def test_bookmaker_odds_vig_removal_over25_and_bounds(self, tmp_path: Path) -> None:
        # Match da Over equilibrato via quote
        lam_h_over, lam_a_over = odds_to_expected_goals(2.40, 3.60, 2.75, quota_over25=1.45)
        assert lam_h_over + lam_a_over > 3.1

        # Match da Under equilibrato via quote
        lam_h_under, lam_a_under = odds_to_expected_goals(2.65, 3.00, 2.85, quota_over25=2.65)
        assert lam_h_under + lam_a_under < 2.3

        # Quote estreme restano sempre nei bounds [0.85, 1.15]
        cal_csv = tmp_path / "calendario_quote.csv"
        pd.DataFrame(
            [
                {
                    "Giornata": 14,
                    "Casa": "Inter",
                    "Trasferta": "Venezia",
                    "Data_Ora": "2026-12-05 18:00",
                    "lambda_casa": 1.30,
                    "lambda_trasferta": 1.30,
                    "quota_1": 1.12,
                    "quota_X": 8.50,
                    "quota_2": 21.0,
                    "quota_over25": 1.38,
                    "fonte": "quote_manuali",
                }
            ]
        ).to_csv(cal_csv, index=False)

        cal_loaded = load_calendario_quote(cal_csv)
        meta = get_calendario_metadata(cal_loaded)
        assert meta["disponibile"] is True
        assert meta["giornata"] == 14
        assert meta["num_partite"] == 1

        enriched = enrich_with_matchup(
            _mini_roster_df(),
            calendario_path=cal_csv,
            probabili_path=tmp_path / "missing_prob.json",
            current_g=13,
        )
        by_name = enriched.set_index("Nome")

        # Quote bookmaker prevalgono sulle lambda neutre (1.30/1.30)
        assert by_name.loc["FWD_Inter", "moltiplicatore_auto"] > 1.10
        assert by_name.loc["GK_Venezia", "moltiplicatore_auto"] < 0.92
        assert (enriched["moltiplicatore_matchup"] >= MULTIPLIER_MIN).all()
        assert (enriched["moltiplicatore_matchup"] <= MULTIPLIER_MAX).all()

        # Formattazione colonna avversario
        assert by_name.loc["FWD_Inter", "avversario"] == "vs Venezia (C)"
        assert by_name.loc["GK_Venezia", "avversario"] == "@ Inter (T)"
        assert by_name.loc["FWD_NoMatch", "avversario"] == "—"
        assert by_name.loc["FWD_NoMatch", "moltiplicatore_auto"] == pytest.approx(1.0)

    def test_manual_override_precedence_over_auto_in_probabili_weekend(self, tmp_path: Path) -> None:
        cal_csv = tmp_path / "calendario_quote.csv"
        pd.DataFrame(
            [
                {
                    "Giornata": 14,
                    "Casa": "Inter",
                    "Trasferta": "Venezia",
                    "Data_Ora": "2026-12-05 18:00",
                    "lambda_casa": 2.45,
                    "lambda_trasferta": 0.60,
                    "quota_1": np.nan,
                    "quota_X": np.nan,
                    "quota_2": np.nan,
                    "quota_over25": np.nan,
                    "fonte": "fotmob",
                }
            ]
        ).to_csv(cal_csv, index=False)

        prob_json = tmp_path / "probabili_weekend.json"
        # FWD_Inter resta su "Auto", MID_Inter ha override manuale "Difficile (0.90)"
        save_probabili_weekend(
            {"FWD_Inter": 0.95, "MID_Inter": 0.90},
            path=prob_json,
            matchup_overrides={"FWD_Inter": MATCHUP_AUTO_LABEL, "MID_Inter": "Difficile (0.90)"},
        )

        assert load_probabili_weekend(prob_json) == {"FWD_Inter": 0.95, "MID_Inter": 0.90}
        assert load_matchup_overrides(prob_json) == {"MID_Inter": pytest.approx(0.90)}
        assert load_matchup_preset_labels(prob_json)["MID_Inter"] == "Difficile (0.90)"

        enriched = enrich_with_matchup(
            _mini_roster_df(),
            calendario_path=cal_csv,
            probabili_path=prob_json,
            current_g=13,
        )
        by_name = enriched.set_index("Nome")

        # FWD_Inter usa moltiplicatore_auto (> 1.10)
        assert by_name.loc["FWD_Inter", "moltiplicatore_auto"] > 1.10
        assert by_name.loc["FWD_Inter", "moltiplicatore_matchup"] == pytest.approx(
            by_name.loc["FWD_Inter", "moltiplicatore_auto"]
        )

        # MID_Inter conserva moltiplicatore_auto alto ma applica override manuale 0.90
        assert by_name.loc["MID_Inter", "moltiplicatore_auto"] > 1.10
        assert by_name.loc["MID_Inter", "moltiplicatore_matchup"] == pytest.approx(0.90)

        # Se a runtime l'utente riporta MID_Inter su "Auto" (None), ripristina moltiplicatore_auto
        enriched_reset = enrich_with_matchup(
            _mini_roster_df(),
            calendario_path=cal_csv,
            probabili_path=prob_json,
            multiplier_override={"MID_Inter": None},
            current_g=13,
        )
        by_reset = enriched_reset.set_index("Nome")
        assert by_reset.loc["MID_Inter", "moltiplicatore_matchup"] == pytest.approx(
            by_reset.loc["MID_Inter", "moltiplicatore_auto"]
        )
