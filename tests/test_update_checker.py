"""Test unitari offline per engine/update_checker.py."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

import engine
from engine.update_checker import (
    check_database_freshness,
    fetch_fotmob_latest_completed_matchday,
    get_local_voti_matchdays,
    resolve_current_giornata,
)


def _mock_fotmob_html(matches: list[dict]) -> str:
    payload = {"props": {"pageProps": {"fixtures": {"allMatches": matches}}}}
    return f'<html><script id="__NEXT_DATA__" type="application/json">{json.dumps(payload)}</script></html>'


class TestLocalVotiMatchdays:
    def test_detects_max_and_internal_gaps(self, tmp_path: Path) -> None:
        vdir = tmp_path / "voti_giornate"
        vdir.mkdir()
        for name in ("g01.xlsx", "g02.xlsx", "g04.xlsx", "g05.xlsx", ".hidden.xlsx", "~$g06.xlsx"):
            (vdir / name).write_bytes(b"stub")

        info = get_local_voti_matchdays(raw_dir=tmp_path)
        assert info["present_giornate"] == [1, 2, 4, 5]
        assert info["max_local_giornata"] == 5
        assert info["internal_gaps"] == [3]

    def test_empty_dir_uses_processed_df_fallback(self, tmp_path: Path) -> None:
        df = pd.DataFrame({"Nome": ["Player A"], "PV": [10], "R": ["A"]})
        info = get_local_voti_matchdays(raw_dir=tmp_path, processed_df=df)
        assert info["present_giornate"] == []
        assert info["max_local_giornata"] >= 10
        assert info["internal_gaps"] == []


class TestFotmobFetcher:
    def test_parses_latest_finished_non_cancelled_round(self) -> None:
        html = _mock_fotmob_html(
            [
                {"round": 15, "status": {"finished": True, "cancelled": False}},
                {"round": 16, "status": {"finished": True, "cancelled": False}},
                {"round": 17, "status": {"finished": True, "cancelled": True}},
                {"round": 18, "status": {"finished": False, "cancelled": False}},
            ]
        )
        res = fetch_fotmob_latest_completed_matchday(fetcher=lambda _url, _t: html)
        assert res == 16

    def test_fetcher_error_returns_none_without_raising(self) -> None:
        def _boom(_url: str, _t: float) -> str:
            raise TimeoutError("offline")

        assert fetch_fotmob_latest_completed_matchday(fetcher=_boom) is None
        assert fetch_fotmob_latest_completed_matchday(fetcher=lambda _u, _t: "<html>no data</html>") is None


class TestFreshnessCheck:
    def test_up_to_date_missing_votes_and_offline(self, tmp_path: Path) -> None:
        vdir = tmp_path / "voti_giornate"
        vdir.mkdir()
        for g in (1, 2, 3, 4):
            (vdir / f"g{g:02d}.xlsx").write_bytes(b"stub")

        up = check_database_freshness(raw_dir=tmp_path, fotmob_latest=4)
        assert up["status"] == "up_to_date"
        assert up["missing_giornate"] == []

        miss = check_database_freshness(raw_dir=tmp_path, fotmob_latest=6)
        assert miss["status"] == "missing_votes"
        assert miss["missing_giornate"] == [5, 6]
        assert "G5" in miss["message"] and "G6" in miss["message"]

        off = check_database_freshness(
            raw_dir=tmp_path,
            fetch_online=True,
            fetcher=lambda _u, _t: (_ for _ in ()).throw(RuntimeError("net down")),
        )
        assert off["status"] == "offline"
        assert off["fotmob_latest"] is None

    def test_internal_gap_triggers_missing_votes(self, tmp_path: Path) -> None:
        vdir = tmp_path / "voti_giornate"
        vdir.mkdir()
        for g in (1, 2, 4):
            (vdir / f"g{g:02d}.xlsx").write_bytes(b"stub")

        res = check_database_freshness(raw_dir=tmp_path, fotmob_latest=4)
        assert res["status"] == "missing_votes"
        assert res["internal_gaps"] == [3]
        assert res["missing_giornate"] == [3]

    def test_resolve_current_giornata_uses_max_local_over_pv(self, tmp_path: Path) -> None:
        vdir = tmp_path / "voti_giornate"
        vdir.mkdir()
        for g in range(1, 17):
            (vdir / f"g{g:02d}.xlsx").write_bytes(b"stub")
        df = pd.DataFrame({"Nome": ["Player A"], "PV": [15], "R": ["A"]})
        assert resolve_current_giornata(df, raw_dir=tmp_path, is_demo_mode=False) == 16
        # In Demo Mode non legge voti_giornate reali
        assert resolve_current_giornata(df, raw_dir=tmp_path, is_demo_mode=True) == 15

    def test_exports_present(self) -> None:
        for nm in (
            "get_local_voti_matchdays",
            "fetch_fotmob_latest_completed_matchday",
            "check_database_freshness",
            "resolve_current_giornata",
        ):
            assert hasattr(engine, nm)
