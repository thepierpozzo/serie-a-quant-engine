"""Test unitari offline per engine/watchlists.py (CRUD, non-mutazione, persistenza su tmp_path)."""

from __future__ import annotations

from pathlib import Path

import pytest

import engine
from engine.watchlists import (
    add_player_to_watchlist,
    create_empty_watchlists,
    create_watchlist,
    delete_watchlist,
    get_watchlist_players,
    load_watchlists,
    remove_player_from_watchlist,
    save_watchlists,
)


class TestWatchlists:
    def test_exports_present_in_engine(self) -> None:
        for sym in (
            "DEFAULT_WATCHLISTS_PATH",
            "create_empty_watchlists",
            "load_watchlists",
            "save_watchlists",
            "create_watchlist",
            "delete_watchlist",
            "add_player_to_watchlist",
            "remove_player_from_watchlist",
            "get_watchlist_players",
        ):
            assert hasattr(engine, sym)

    def test_crud_and_non_mutation(self) -> None:
        base = create_empty_watchlists()
        with_list = create_watchlist(base, "Target Scambi")
        assert base == {"lists": {}}
        assert "Target Scambi" in with_list["lists"]

        with pytest.raises(ValueError, match="esiste già"):
            create_watchlist(with_list, "target scambi")

        with_p1 = add_player_to_watchlist(with_list, "Target Scambi", "Player Alpha")
        assert with_list["lists"]["Target Scambi"] == []
        # Idempotente (case-insensitive)
        with_p1_dup = add_player_to_watchlist(with_p1, "Target Scambi", "player alpha")
        assert get_watchlist_players(with_p1_dup, "Target Scambi") == ["Player Alpha"]

        with_p2 = add_player_to_watchlist(with_p1_dup, "Target Scambi", "Player Beta")
        assert get_watchlist_players(with_p2, "Target Scambi") == ["Player Alpha", "Player Beta"]

        after_rm = remove_player_from_watchlist(with_p2, "Target Scambi", "Player Alpha")
        assert get_watchlist_players(after_rm, "Target Scambi") == ["Player Beta"]
        assert get_watchlist_players(with_p2, "Target Scambi") == ["Player Alpha", "Player Beta"]

        after_del = delete_watchlist(after_rm, "target scambi")
        assert after_del == {"lists": {}}

        with pytest.raises(ValueError, match="non può essere vuoto"):
            create_watchlist(base, "   ")
        with pytest.raises(ValueError, match="non trovata"):
            add_player_to_watchlist(base, "Inesistente", "Player Alpha")

    def test_persistence_roundtrip_tmp_path(self, tmp_path: Path) -> None:
        target = tmp_path / "watchlists.json"
        assert load_watchlists(target) == {"lists": {}}

        data = create_watchlist(create_empty_watchlists(), "Scommesse")
        data = add_player_to_watchlist(data, "Scommesse", "Player Gamma")
        data = add_player_to_watchlist(data, "Scommesse", "Player Delta")
        saved_path = save_watchlists(data, path=target)
        assert saved_path == target and target.exists()

        reloaded = load_watchlists(target)
        assert get_watchlist_players(reloaded, "Scommesse") == ["Player Gamma", "Player Delta"]

        # Gestione file corrotto -> fallback vuoto
        bad_path = tmp_path / "corrupt.json"
        bad_path.write_text("{not-json", encoding="utf-8")
        assert load_watchlists(bad_path) == {"lists": {}}
