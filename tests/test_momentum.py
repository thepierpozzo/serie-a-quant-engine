"""Test unitari offline per engine/momentum.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import engine
from engine.momentum import (
    build_momentum_boards,
    compute_momentum_highlights,
    default_min_pv_for_matchday,
    resolve_player_ownership,
)


def _sample_master_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"Id": 1, "R": "A", "Nome": "Hot Star", "Squadra": "Inter", "PV": 10, "MV": 6.8, "FM": 7.8, "xFM": 7.2, "Forma_grezza": 8.9, "Overall": 91.0},
            {"Id": 2, "R": "C", "Nome": "Buy Low Gem", "Squadra": "Milan", "PV": 10, "MV": 6.3, "FM": 6.2, "xFM": 7.3, "Forma_grezza": 6.4, "Overall": 85.0},
            {"Id": 3, "R": "A", "Nome": "Sell High Peak", "Squadra": "Napoli", "PV": 10, "MV": 6.6, "FM": 8.1, "xFM": 6.8, "Forma_grezza": 8.0, "Overall": 88.0},
            {"Id": 4, "R": "D", "Nome": "Cold Dip", "Squadra": "Roma", "PV": 10, "MV": 6.0, "FM": 6.6, "xFM": 6.5, "Forma_grezza": 5.3, "Overall": 79.0},
            {"Id": 5, "R": "C", "Nome": "Free Agent Hot", "Squadra": "Como", "PV": 8, "MV": 6.5, "FM": 7.1, "xFM": 6.9, "Forma_grezza": 8.1, "Overall": 83.0},
            {"Id": 6, "R": "P", "Nome": "Bench Keeper", "Squadra": "Inter", "PV": 1, "MV": 6.0, "FM": 5.5, "xFM": 5.7, "Forma_grezza": 5.5, "Overall": 68.0},
        ]
    )


def _sample_rosters() -> dict:
    return {
        "nome_lega": "Lega Demo",
        "squadra_utente": "Alpha FC",
        "rose": {
            "Alpha FC": [{"nome": "Hot Star"}, {"nome": "Cold Dip"}],
            "Beta United": [{"nome": "Buy Low Gem"}, {"nome": "Sell High Peak"}],
        },
    }


class TestMomentumExportsAndOwnership:
    def test_exports_present(self) -> None:
        for sym in (
            "build_momentum_boards",
            "compute_momentum_highlights",
            "default_min_pv_for_matchday",
            "resolve_player_ownership",
        ):
            assert hasattr(engine, sym)

    def test_default_min_pv_bounds(self) -> None:
        assert default_min_pv_for_matchday(1) == 3
        assert default_min_pv_for_matchday(13) == 3
        assert default_min_pv_for_matchday(16) == 4
        assert default_min_pv_for_matchday(25) == 5

    def test_resolve_player_ownership(self) -> None:
        df = _sample_master_df()
        own_none = resolve_player_ownership(df, None, "Alpha FC")
        assert (own_none == "ALL").all()

        own = resolve_player_ownership(df, _sample_rosters(), "Alpha FC")
        assert own.iloc[0] == "MY_TEAM"
        assert own.iloc[1] == "OWNED:Beta United"
        assert own.iloc[2] == "OWNED:Beta United"
        assert own.iloc[3] == "MY_TEAM"
        assert own.iloc[4] == "FREE_AGENT"


class TestBuildMomentumBoards:
    def test_board_ordering_non_mutation_and_highlights(self) -> None:
        raw_df = _sample_master_df()
        snapshot = raw_df.copy(deep=True)
        orig_ov = raw_df["Overall"].to_numpy().copy()
        orig_xfm = raw_df["xFM"].to_numpy().copy()

        boards = build_momentum_boards(
            raw_df,
            current_giornata=13,
            league_rosters=_sample_rosters(),
            active_team="Alpha FC",
            top_n=10,
        )

        # Nessuna mutazione sull'input
        pd.testing.assert_frame_equal(raw_df, snapshot)
        np.testing.assert_array_equal(orig_ov, raw_df["Overall"].to_numpy())
        np.testing.assert_array_equal(orig_xfm, raw_df["xFM"].to_numpy())

        assert boards["meta"]["has_league"] is True
        assert boards["meta"]["min_pv_used"] == 3
        # Bench Keeper (PV=1) escluso dalla soglia default min_pv=3
        assert boards["meta"]["total_eligible"] == 5

        assert boards["in_fiamme"].iloc[0]["Nome"] == "Hot Star"
        assert boards["buy_low"].iloc[0]["Nome"] == "Buy Low Gem"
        assert boards["sell_high"].iloc[0]["Nome"] == "Sell High Peak"
        assert boards["in_calo"].iloc[0]["Nome"] == "Cold Dip"

        hl = compute_momentum_highlights(boards)
        assert hl["in_fiamme"] is not None and hl["in_fiamme"]["nome"] == "Hot Star"
        assert hl["buy_low"] is not None and hl["buy_low"]["nome"] == "Buy Low Gem"
        assert hl["sell_high"] is not None and hl["sell_high"]["nome"] == "Sell High Peak"
        assert hl["in_calo"] is not None and hl["in_calo"]["nome"] == "Cold Dip"

    def test_role_and_scope_filters(self) -> None:
        df = _sample_master_df()
        rosters = _sample_rosters()

        my_only = build_momentum_boards(df, current_giornata=13, league_rosters=rosters, active_team="Alpha FC", scope="my_team")
        assert set(my_only["in_fiamme"]["ownership"].tolist()) == {"MY_TEAM"}

        fa_only = build_momentum_boards(df, current_giornata=13, league_rosters=rosters, active_team="Alpha FC", scope="free_agents")
        assert fa_only["in_fiamme"]["Nome"].tolist() == ["Free Agent Hot"]

        opp_mid = build_momentum_boards(
            df,
            current_giornata=13,
            league_rosters=rosters,
            active_team="Alpha FC",
            roles=["C"],
            scope="opponents",
        )
        assert opp_mid["buy_low"]["Nome"].tolist() == ["Buy Low Gem"]

    def test_fallback_on_low_pv_dataset_and_empty_df(self) -> None:
        small = pd.DataFrame(
            [
                {"Id": 1, "R": "A", "Nome": "Rookie 1", "Squadra": "Inter", "PV": 1, "MV": 6.1, "FM": 6.1, "xFM": 6.1, "Overall": 70.0},
            ]
        )
        res = build_momentum_boards(small, current_giornata=10)
        assert res["meta"]["min_pv_used"] == 1
        assert len(res["in_fiamme"]) == 1

        empty_res = build_momentum_boards(pd.DataFrame(), current_giornata=10)
        assert empty_res["meta"]["total_eligible"] == 0
        assert empty_res["in_fiamme"].empty
        assert compute_momentum_highlights(empty_res)["buy_low"] is None
