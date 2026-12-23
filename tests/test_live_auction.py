"""Test unitari offline per engine/live_auction.py."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import engine
from engine.lineup_optimizer import list_roster_files
from engine.live_auction import (
    clear_auction_state,
    compute_dynamic_max_bid,
    compute_repair_budget,
    create_scratch_auction_state,
    evaluate_live_bid,
    get_auction_state_path,
    identify_role_top_players,
    load_auction_state,
    record_scratch_pass,
    record_scratch_pick,
    save_auction_state,
    sync_auction_picks_to_rosters,
    undo_last_scratch_action,
)
from engine.setup_wizard import get_setup_status


def _synth_master_df() -> pd.DataFrame:
    rows = []
    specs = [
        ("P", 10, 82, 40),
        ("D", 16, 84, 30),
        ("C", 16, 86, 55),
        ("A", 14, 90, 120),
    ]
    pid = 1
    for role, count, base_ov, base_pca in specs:
        for i in range(count):
            rows.append(
                {
                    "Id": pid,
                    "R": role,
                    "Nome": f"{role}_Player_{i + 1}",
                    "Squadra": f"Club {(i % 4) + 1}",
                    "Overall": float(base_ov - i * 2.0),
                    "xFM": float(7.5 - i * 0.2),
                    "PCA Classic": float(max(1.0, base_pca - i * 7.0)),
                    "Qt.A": float(max(1.0, 25 - i * 2)),
                }
            )
            pid += 1
    return pd.DataFrame(rows)


class TestAtomicPersistenceAndExclusion:
    def test_atomic_save_load_clear_and_excluded_from_league_lists(self, tmp_path: Path) -> None:
        rosters_dir = tmp_path / "rosters"
        rosters_dir.mkdir()
        (rosters_dir / "lega_demo.json").write_text('{"rose": {"Alpha FC": []}}', encoding="utf-8")

        state_path = get_auction_state_path("Lega Demo", rosters_dir=rosters_dir)
        state = create_scratch_auction_state("Lega Demo", "Alpha FC", initial_budget=500, n_teams=8)
        save_auction_state(state, state_path)
        assert state_path.exists()
        assert state_path.name == "auction_state_lega_demo.json"

        loaded = load_auction_state(state_path)
        assert loaded is not None
        assert loaded["team_name"] == "Alpha FC"
        assert loaded["initial_budget"] == 500

        # Ignorato sia da list_roster_files sia da get_setup_status
        assert [p.name for p in list_roster_files(rosters_dir)] == ["lega_demo.json"]
        status = get_setup_status(tmp_path)
        assert status["rosters_count"] == 1

        assert clear_auction_state(state_path) is True
        assert load_auction_state(state_path) is None


class TestScratchTransitionsAndSync:
    def test_pick_pass_undo_and_sync_to_rosters(self) -> None:
        st0 = create_scratch_auction_state("Lega Demo", "Alpha FC", initial_budget=500)
        st1 = record_scratch_pick(st0, {"nome": "A_Player_1", "ruolo": "A", "squadra_serie_a": "Club 1", "id_fantacalcio": 1}, 110)
        assert st1["remaining_credits"] == 390
        assert st1["called_count"] == 1
        assert len(st1["picks"]) == 1
        assert st0["remaining_credits"] == 500  # non mutante

        st2 = record_scratch_pass(st1, "A_Player_2", "A")
        assert st2["called_count"] == 2
        assert st2["passed"] == ["A_Player_2"]

        st3 = undo_last_scratch_action(st2)
        assert st3["passed"] == []
        assert st3["called_count"] == 1

        st4 = undo_last_scratch_action(st3)
        assert st4["picks"] == []
        assert st4["remaining_credits"] == 500
        assert st4["called_count"] == 0

        synced = sync_auction_picks_to_rosters({"rose": {"Alpha FC": []}, "budget_asta": 500}, "Alpha FC", st1["picks"], 390)
        assert len(synced["rose"]["Alpha FC"]) == 1
        assert synced["crediti_residui"]["Alpha FC"] == 390

    def test_pick_blocks_over_budget_and_duplicates(self) -> None:
        st0 = create_scratch_auction_state("Lega Demo", "Alpha FC", initial_budget=50)
        with pytest.raises(ValueError):
            record_scratch_pick(st0, {"nome": "A_Player_1", "ruolo": "A"}, 60)
        st1 = record_scratch_pick(st0, {"nome": "A_Player_1", "ruolo": "A"}, 20)
        with pytest.raises(ValueError):
            record_scratch_pick(st1, {"nome": "A_Player_1", "ruolo": "A"}, 5)


class TestDynamicMaxBidAnalyzer:
    def test_respects_hard_cap_always(self) -> None:
        df = _synth_master_df()
        top_a = df[df["Nome"] == "A_Player_1"].iloc[0]
        state = create_scratch_auction_state("Lega Demo", "Alpha FC", initial_budget=50)
        res = compute_dynamic_max_bid(top_a, df, state)
        # 25 slot rimanenti -> hard_cap = 50 - 24 = 26
        assert res["hard_cap"] == 26
        assert res["dynamic_max_bid"] <= res["hard_cap"]
        assert res["fair_value"] <= res["hard_cap"]

    def test_surplus_carryover_increases_max_bid(self) -> None:
        df = _synth_master_df()
        mid_a = df[df["Nome"] == "A_Player_4"].iloc[0]

        # Caso 1: Portieri presi spendendo molto (80 cr su target 40 cr -> deficit)
        st_def = create_scratch_auction_state("Lega Demo", "Alpha FC", initial_budget=500)
        for i, cost in enumerate((70, 5, 5), start=1):
            st_def = record_scratch_pick(st_def, {"nome": f"P_Player_{i}", "ruolo": "P"}, cost)

        # Caso 2: Portieri presi spendendo pochissimo (3 cr su target 40 cr -> surplus)
        st_sur = create_scratch_auction_state("Lega Demo", "Alpha FC", initial_budget=500)
        for i, cost in enumerate((1, 1, 1), start=1):
            st_sur = record_scratch_pick(st_sur, {"nome": f"P_Player_{i}", "ruolo": "P"}, cost)

        r_def = compute_dynamic_max_bid(mid_a, df, st_def)
        r_sur = compute_dynamic_max_bid(mid_a, df, st_sur)
        assert r_sur["surplus_delta"] > r_def["surplus_delta"]
        assert r_sur["dynamic_max_bid"] >= r_def["dynamic_max_bid"]

    def test_missing_top_player_boost_applied_and_removed_once_acquired(self) -> None:
        df = _synth_master_df()
        top_names = identify_role_top_players(df, "A")
        assert "a_player_1" in top_names and "a_player_2" in top_names

        row_top2 = df[df["Nome"] == "A_Player_2"].iloc[0]
        st_empty = create_scratch_auction_state("Lega Demo", "Alpha FC", initial_budget=500)
        res_need_top = compute_dynamic_max_bid(row_top2, df, st_empty)
        assert res_need_top["is_top_player"] is True
        assert res_need_top["top_in_role"] == 0
        assert res_need_top["top_boost_delta"] > 0

        st_with_top = record_scratch_pick(st_empty, {"nome": "A_Player_1", "ruolo": "A"}, 100)
        res_has_top = compute_dynamic_max_bid(row_top2, df, st_with_top)
        assert res_has_top["top_in_role"] == 1
        assert res_has_top["top_boost_delta"] == 0
        assert res_need_top["dynamic_max_bid"] >= res_has_top["dynamic_max_bid"]

    def test_evaluate_live_bid_semaphores(self) -> None:
        dyn = {"fair_value": 100, "dynamic_max_bid": 120, "hard_cap": 150, "reasons": ["test"]}
        assert evaluate_live_bid(85, dyn)["status"] == "AFFARE"
        assert evaluate_live_bid(105, dyn)["status"] == "IN TARGET"
        assert evaluate_live_bid(125, dyn)["status"] == "AL LIMITE"
        assert evaluate_live_bid(160, dyn)["status"] == "FUORI BUDGET"


class TestRepairBudget:
    def test_manual_refunds_and_direct_override(self) -> None:
        b1 = compute_repair_budget(
            base_credits=20,
            cut_players=["P1", "P2"],
            default_refunds={"P1": 10, "P2": 5},
            manual_refunds={"P1": 18},
        )
        assert b1["refund_breakdown"] == {"P1": 18, "P2": 5}
        assert b1["total_refunds"] == 23
        assert b1["total_budget"] == 43
        assert b1["override_active"] is False

        b2 = compute_repair_budget(
            base_credits=20,
            cut_players=["P1"],
            default_refunds={"P1": 10},
            manual_remaining_credits=75,
        )
        assert b2["override_active"] is True
        assert b2["computed_total"] == 30
        assert b2["total_budget"] == 75

    def test_exports_present(self) -> None:
        for nm in ("save_auction_state", "load_auction_state", "compute_dynamic_max_bid", "evaluate_live_bid", "compute_repair_budget"):
            assert hasattr(engine, nm)
