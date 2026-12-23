"""Test unitari per engine/user_profile.py (tutto su tmp_path)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import engine
from engine.setup_wizard import get_setup_status, list_league_files
from engine.user_profile import (
    FOOTBALL_QUOTES,
    create_empty_user_profile,
    get_top_used_leagues,
    load_user_profile,
    pick_random_quote,
    record_league_access,
    save_user_profile,
    set_manager_name,
)


class TestUserProfile:
    def test_load_missing_and_invalid_returns_empty(self, tmp_path: Path) -> None:
        assert load_user_profile(tmp_path / "nope.json") == {"manager_name": None, "league_usage": {}}
        bad = tmp_path / "bad.json"
        bad.write_text("{not json", encoding="utf-8")
        assert load_user_profile(bad)["manager_name"] is None

    def test_save_and_load_roundtrip(self, tmp_path: Path) -> None:
        path = tmp_path / "sub" / "user_profile.json"
        prof = set_manager_name(create_empty_user_profile(), "  Mister Test  ")
        prof = record_league_access(prof, "lega_a")
        saved = save_user_profile(prof, path)
        assert saved == path and path.exists()
        loaded = load_user_profile(path)
        assert loaded["manager_name"] == "Mister Test"
        assert loaded["league_usage"]["lega_a"]["count"] == 1

    def test_set_manager_name_empty_resets_to_none(self) -> None:
        prof = set_manager_name(create_empty_user_profile(), "Nome")
        assert set_manager_name(prof, "   ")["manager_name"] is None

    def test_record_league_access_is_non_mutating_and_increments(self) -> None:
        base = create_empty_user_profile()
        t1 = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)
        t2 = dt.datetime(2026, 1, 2, tzinfo=dt.timezone.utc)
        p1 = record_league_access(base, "x", now=t1)
        p2 = record_league_access(p1, "x", now=t2)
        assert base["league_usage"] == {}
        assert p1["league_usage"]["x"]["count"] == 1
        assert p2["league_usage"]["x"]["count"] == 2
        assert p2["league_usage"]["x"]["last_used"] == t2.isoformat()

    def test_get_top_used_leagues_ordering(self) -> None:
        t = lambda d: dt.datetime(2026, 1, d, tzinfo=dt.timezone.utc)  # noqa: E731
        prof = create_empty_user_profile()
        prof = record_league_access(prof, "beta", now=t(1))
        prof = record_league_access(prof, "alpha", now=t(2))
        prof = record_league_access(prof, "gamma", now=t(3))
        prof = record_league_access(prof, "gamma", now=t(4))
        avail = ["alpha", "beta", "gamma", "delta", "eps"]
        # gamma (2) > alpha (1, piu recente) > beta (1) ; poi mai usate in ordine alfabetico
        assert get_top_used_leagues(avail, prof, limit=3) == ["gamma", "alpha", "beta"]
        assert get_top_used_leagues(avail, prof, limit=5)[3:] == ["delta", "eps"]
        assert get_top_used_leagues(["zeta", "ada"], create_empty_user_profile(), limit=3) == ["ada", "zeta"]
        assert get_top_used_leagues(["gamma"], prof, limit=0) == []

    def test_unavailable_leagues_are_ignored(self) -> None:
        prof = record_league_access(create_empty_user_profile(), "ghost")
        assert get_top_used_leagues(["real"], prof) == ["real"]


class TestQuotes:
    def test_exactly_32_non_empty_quotes(self) -> None:
        assert len(FOOTBALL_QUOTES) == 32
        for text, author in FOOTBALL_QUOTES:
            assert text.strip() and author.strip()

    def test_pick_random_quote_seeded_and_valid(self) -> None:
        assert pick_random_quote(seed=7) == pick_random_quote(seed=7)
        assert pick_random_quote() in FOOTBALL_QUOTES

    def test_exports_in_engine_package(self) -> None:
        for name in ("load_user_profile", "save_user_profile", "record_league_access", "get_top_used_leagues", "pick_random_quote", "FOOTBALL_QUOTES"):
            assert hasattr(engine, name)


class TestServiceFilesIgnored:
    def test_user_profile_json_not_counted_as_league(self, tmp_path: Path) -> None:
        rosters = tmp_path / "rosters"
        save_user_profile(create_empty_user_profile(), rosters / "user_profile.json")
        (rosters / "watchlists.json").write_text('{"lists": {}}', encoding="utf-8")
        (rosters / "lega_x.json").write_text('{"rose": {}}', encoding="utf-8")
        assert [p.name for p in list_league_files(rosters)] == ["lega_x.json"]
        assert get_setup_status(tmp_path)["rosters_count"] == 1
