"""Test unitari offline per engine/fixtures_fdr.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import engine
from engine.fixtures_fdr import (
    abbreviate_team,
    build_fallback_schedule,
    build_fdr_matrix,
    compute_team_strength_table,
    evaluate_gk_combination,
    fetch_fotmob_full_schedule,
    load_or_build_schedule,
    rank_gk_pairings,
    score_fixture_fdr,
)


def _sample_master_df() -> pd.DataFrame:
    clubs = [
        ("Inter", 88.0, 7.6),
        ("Napoli", 86.0, 7.4),
        ("Milan", 84.0, 7.2),
        ("Juventus", 83.0, 7.1),
        ("Atalanta", 81.0, 7.0),
        ("Roma", 79.0, 6.8),
        ("Lazio", 77.0, 6.6),
        ("Fiorentina", 74.0, 6.4),
        ("Bologna", 71.0, 6.2),
        ("Torino", 68.0, 6.0),
        ("Lecce", 63.0, 5.7),
        ("Venezia", 60.0, 5.5),
    ]
    rows = []
    pid = 1
    for team, ov, xfm in clubs:
        for i in range(4):
            rows.append(
                {
                    "Id": pid,
                    "R": "P" if i == 0 else "C",
                    "Nome": f"Player_{pid}",
                    "Squadra": team,
                    "Overall": ov - i * 0.5,
                    "xFM": xfm - i * 0.1,
                }
            )
            pid += 1
    return pd.DataFrame(rows)


class TestFixturesFdrCore:
    def test_exports_present(self) -> None:
        for sym in (
            "abbreviate_team",
            "build_fallback_schedule",
            "build_fdr_matrix",
            "compute_team_strength_table",
            "evaluate_gk_combination",
            "fetch_fotmob_full_schedule",
            "load_or_build_schedule",
            "rank_gk_pairings",
            "score_fixture_fdr",
        ):
            assert hasattr(engine, sym)

    def test_abbreviate_team(self) -> None:
        assert abbreviate_team("Inter") == "INT"
        assert abbreviate_team("Hellas Verona") == "VER"
        assert abbreviate_team("Custom Club") == "CUS"

    def test_team_strength_bounds_and_non_mutation(self) -> None:
        raw_df = _sample_master_df()
        snap = raw_df.copy(deep=True)
        st_df = compute_team_strength_table(raw_df)
        pd.testing.assert_frame_equal(raw_df, snap)
        assert len(st_df) == 12
        assert float(st_df["strength"].max()) == pytest.approx(5.0)
        assert float(st_df["strength"].min()) == pytest.approx(1.0)
        assert st_df.iloc[0]["Squadra"] == "Inter"
        assert st_df.iloc[-1]["Squadra"] == "Venezia"

    def test_score_fixture_fdr_bounds_and_home_advantage(self) -> None:
        strength = {"Inter": 5.0, "Mid": 3.0, "Venezia": 1.0}
        for team in strength:
            f_home = score_fixture_fdr(team, is_home=True, team_strength=strength)
            f_away = score_fixture_fdr(team, is_home=False, team_strength=strength)
            assert 1 <= f_home <= 5
            assert 1 <= f_away <= 5
            assert f_away >= f_home
        assert score_fixture_fdr("Inter", is_home=False, team_strength=strength) == 5
        assert score_fixture_fdr("Venezia", is_home=True, team_strength=strength) == 1

    def test_fallback_schedule_is_deterministic_and_valid(self) -> None:
        teams = ["Inter", "Milan", "Napoli", "Roma", "Como", "Torino"]
        s1 = build_fallback_schedule(teams, start_giornata=14, num_giornate=6)
        s2 = build_fallback_schedule(teams, start_giornata=14, num_giornate=6)
        pd.testing.assert_frame_equal(s1, s2)
        assert set(s1["Giornata"].unique().tolist()) == {14, 15, 16, 17, 18, 19}
        assert (s1["Casa"] != s1["Trasferta"]).all()
        for g_num, grp in s1.groupby("Giornata"):
            played = grp["Casa"].tolist() + grp["Trasferta"].tolist()
            assert len(played) == len(set(played)), f"Duplicato nella giornata {g_num}"

    def test_fetch_fotmob_full_schedule_error_returns_empty(self) -> None:
        res = fetch_fotmob_full_schedule(fetcher=lambda _u, _t: (_ for _ in ()).throw(TimeoutError("offline")))
        assert res.empty

    def test_load_or_build_schedule_demo_mode_never_fetches(self) -> None:
        df = _sample_master_df()
        sched, src = load_or_build_schedule(df, start_giornata=14, horizon=5, is_demo_mode=True, fetch_online=True)
        assert src == "fallback_demo"
        assert set(range(14, 19)).issubset(set(sched["Giornata"].unique().tolist()))


class TestFdrMatrixAndGkGrid:
    def test_build_fdr_matrix_ordering_filter_and_easiest_hardest(self) -> None:
        df = _sample_master_df()
        teams = df["Squadra"].unique().tolist()
        sched = build_fallback_schedule(teams, start_giornata=14, num_giornate=8)

        mat = build_fdr_matrix(sched, df, start_giornata=14, horizon=5)
        assert mat["giornate"] == [14, 15, 16, 17, 18]
        assert len(mat["rows"]) == 12
        avgs = [r["avg_fdr"] for r in mat["rows"]]
        assert avgs == sorted(avgs)
        assert len(mat["easiest"]) == 5
        assert len(mat["hardest"]) == 5
        assert mat["easiest"][0]["avg_fdr"] <= mat["hardest"][0]["avg_fdr"]

        filtered = build_fdr_matrix(sched, df, start_giornata=14, horizon=5, teams_filter=["Inter", "Milan"])
        assert {r["team"] for r in filtered["rows"]} == {"Inter", "Milan"}

    def test_evaluate_gk_combination_and_rank_pairings(self) -> None:
        df = _sample_master_df()
        teams = df["Squadra"].unique().tolist()
        sched = build_fallback_schedule(teams, start_giornata=14, num_giornate=10)

        ev = evaluate_gk_combination(["Inter", "Venezia"], sched, df, start_giornata=14, horizon=10)
        assert ev["horizon"] == 10
        assert 0.0 <= ev["home_coverage_pct"] <= 100.0
        assert 0.0 <= ev["compatibility_score"] <= 100.0
        assert len(ev["round_by_round"]) == 10
        for rnd in ev["round_by_round"]:
            assert rnd["team"] in ("Inter", "Venezia")
            assert 1 <= rnd["fdr"] <= 5

        top_all = rank_gk_pairings(sched, df, start_giornata=14, horizon=10, top_n=10)
        assert len(top_all) == 10
        scores = [r["compatibility_score"] for r in top_all]
        assert scores == sorted(scores, reverse=True)

        anchor_res = rank_gk_pairings(sched, df, start_giornata=14, horizon=10, anchor_team="Inter", top_n=5)
        assert len(anchor_res) == 5
        assert all("Inter" in r["teams"] for r in anchor_res)

        top6 = set(compute_team_strength_table(df)["Squadra"].tolist()[:6])
        low_cost = rank_gk_pairings(sched, df, start_giornata=14, horizon=10, exclude_top_teams=True, top_n=10)
        assert len(low_cost) == 10
        for pair in low_cost:
            assert all(t not in top6 for t in pair["teams"])
