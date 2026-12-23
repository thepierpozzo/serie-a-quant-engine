"""Test unitari offline per engine/trade_finder.py (v5.2 — Fase 1)."""

from __future__ import annotations

import copy
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from engine.lineup_optimizer import load_roster_file
from engine.trade_finder import (
    analyze_team_positional_needs,
    build_player_lookup,
    fast_best_xi_xfm,
    find_win_win_trades,
)


def _make_synthetic_league() -> tuple[pd.DataFrame, dict]:
    """Costruisce una lega sintetica a 4 squadre con clear SURPLUS/NEED incrociati A <-> C."""
    rows: list[dict] = []
    rose: dict[str, list[dict]] = {}

    def _add(team: str, name: str, role: str, club: str, xfm: float, fm: float | None = None, ov: float = 70.0) -> None:
        fm_v = xfm if fm is None else fm
        rows.append(
            {
                "Nome": name,
                "R": role,
                "Squadra": club,
                "xFM": xfm,
                "FM": fm_v,
                "Overall": ov,
                "PV": 12,
            }
        )
        rose.setdefault(team, []).append({"nome": name, "costo": 10})

    # Alpha FC: fortissima in A (4 top), debole in C
    for i, s in enumerate([6.4, 5.9, 5.5]):
        _add("Alpha FC", f"Alpha_P{i}", "P", f"ClubP{i}", s)
    for i, s in enumerate([6.4, 6.2, 6.1, 5.9, 5.7, 5.5]):
        _add("Alpha FC", f"Alpha_D{i}", "D", f"ClubD{i}", s)
    for i, s in enumerate([6.1, 5.9, 5.8, 5.6, 5.5, 5.4]):
        _add("Alpha FC", f"Alpha_C{i}", "C", f"ClubC{i}", s, fm=s + (0.35 if i == 0 else 0.0))
    for i, s in enumerate([8.2, 7.9, 7.6, 7.3, 6.8]):
        _add("Alpha FC", f"Alpha_A{i}", "A", f"ClubA{i}", s, ov=80.0 - i * 2)

    # Beta United: fortissima in C (5 top), debole in A
    for i, s in enumerate([6.3, 5.8, 5.4]):
        _add("Beta United", f"Beta_P{i}", "P", f"ClubP{i}", s)
    for i, s in enumerate([6.3, 6.1, 6.0, 5.8, 5.6, 5.4]):
        _add("Beta United", f"Beta_D{i}", "D", f"ClubD{i}", s)
    for i, s in enumerate([7.8, 7.5, 7.3, 7.1, 6.8, 6.2]):
        _add("Beta United", f"Beta_C{i}", "C", f"ClubC{i}", s, fm=s - (0.30 if i == 0 else 0.0), ov=79.0 - i * 2)
    for i, s in enumerate([6.4, 6.2, 6.0, 5.8, 5.6]):
        _add("Beta United", f"Beta_A{i}", "A", f"ClubA{i}", s, ov=68.0 - i)

    # Gamma City & Delta Club: squadre medie per ancorare la mediana di lega
    for team, shift in (("Gamma City", 0.0), ("Delta Club", -0.05)):
        pref = team.split()[0]
        for i, s in enumerate([6.3, 5.8, 5.4]):
            _add(team, f"{pref}_P{i}", "P", f"ClubP{i}", s + shift)
        for i, s in enumerate([6.3, 6.2, 6.0, 5.8, 5.6, 5.5]):
            _add(team, f"{pref}_D{i}", "D", f"ClubD{i}", s + shift)
        for i, s in enumerate([6.7, 6.5, 6.4, 6.1, 5.9, 5.7]):
            _add(team, f"{pref}_C{i}", "C", f"ClubC{i}", s + shift)
        for i, s in enumerate([7.2, 7.0, 6.8, 6.4, 6.0]):
            _add(team, f"{pref}_A{i}", "A", f"ClubA{i}", s + shift)

    return pd.DataFrame(rows), {"nome_lega": "Lega Test", "squadra_utente": "Alpha FC", "rose": rose}


class TestTradeFinder:
    def test_analyze_team_positional_needs_identifies_surplus_and_need(self) -> None:
        df, rosters = _make_synthetic_league()
        needs = analyze_team_positional_needs(rosters, df)

        assert set(needs.keys()) == {"Alpha FC", "Beta United", "Gamma City", "Delta Club"}
        assert needs["Alpha FC"]["A"]["status"] == "SURPLUS"
        assert needs["Alpha FC"]["A"]["delta_vs_league"] > 0.3
        assert needs["Alpha FC"]["C"]["status"] == "NEED"
        assert needs["Alpha FC"]["C"]["delta_vs_league"] < -0.3

        assert needs["Beta United"]["C"]["status"] == "SURPLUS"
        assert needs["Beta United"]["C"]["delta_vs_league"] > 0.3
        assert needs["Beta United"]["A"]["status"] == "NEED"
        assert needs["Beta United"]["A"]["delta_vs_league"] < -0.3

    def test_fast_best_xi_xfm_selects_optimal_module_and_fallback(self) -> None:
        df, rosters = _make_synthetic_league()
        lookup = build_player_lookup(df)
        alpha_names = [p["nome"] for p in rosters["rose"]["Alpha FC"]]
        xi_score, mod = fast_best_xi_xfm(alpha_names, lookup)
        assert mod in {"3-4-3", "4-3-3"}
        assert xi_score > 70.0

        # Fallback su FM quando xFM manca
        fm_only_lookup = {
            "P1": {"ruolo": "P", "xFM": 0.0, "FM": 6.2},
            "D1": {"ruolo": "D", "FM": 6.4},
            "D2": {"ruolo": "D", "FM": 6.3},
            "D3": {"ruolo": "D", "FM": 6.2},
            "C1": {"ruolo": "C", "FM": 6.8},
            "C2": {"ruolo": "C", "FM": 6.6},
            "C3": {"ruolo": "C", "FM": 6.5},
            "C4": {"ruolo": "C", "FM": 6.4},
            "A1": {"ruolo": "A", "FM": 7.5},
            "A2": {"ruolo": "A", "FM": 7.2},
            "A3": {"ruolo": "A", "FM": 7.0},
        }
        sc_fb, mod_fb = fast_best_xi_xfm(list(fm_only_lookup.keys()), fm_only_lookup)
        assert mod_fb == "3-4-3"
        assert sc_fb == pytest.approx(sum(v["FM"] for v in fm_only_lookup.values()), abs=1e-3)

    def test_find_win_win_trades_role_invariance_1v1_and_2v2(self) -> None:
        df, rosters = _make_synthetic_league()
        for mode in ("all", "2v2", "1v1"):
            res = find_win_win_trades(rosters, "Alpha FC", df, trade_mode=mode, top_n=12)
            assert res["scanned_opponents"] == 3
            for prop in res["proposals"]:
                give_roles = Counter(p["ruolo"] for p in prop["give"])
                rec_roles = Counter(p["ruolo"] for p in prop["receive"])
                assert give_roles == rec_roles
                assert not (set(prop["give_names"]) & set(prop["receive_names"]))
                if mode == "2v2":
                    assert prop["trade_type"] == "2v2"
                    assert len(prop["give"]) == 2
                elif mode == "1v1":
                    assert prop["trade_type"] == "1v1"
                    assert len(prop["give"]) == 1

        # Verifica invarianza anche sul dataset Demo reale a 8 squadre
        demo_df = pd.read_parquet(Path("data/demo/master_listone_demo.parquet"))
        demo_rosters = load_roster_file(Path("data/demo/rosters_demo.json"))
        demo_res = find_win_win_trades(demo_rosters, "Alpha FC", demo_df, trade_mode="all", top_n=12)
        assert demo_res["scanned_opponents"] == len(demo_rosters["rose"]) - 1
        assert len(demo_res["proposals"]) > 0
        for prop in demo_res["proposals"]:
            assert Counter(p["ruolo"] for p in prop["give"]) == Counter(p["ruolo"] for p in prop["receive"])

    def test_only_win_win_target_role_opponent_and_excluded(self) -> None:
        df, rosters = _make_synthetic_league()
        res_ww = find_win_win_trades(
            rosters,
            "Alpha FC",
            df,
            trade_mode="2v2",
            target_role="C",
            opponent_filter="Beta United",
            only_win_win=True,
            top_n=10,
        )
        assert res_ww["scanned_opponents"] == 1
        assert len(res_ww["proposals"]) > 0
        for prop in res_ww["proposals"]:
            assert prop["opponent"] == "Beta United"
            assert prop["primary_upgrade_role"] == "C"
            assert prop["my_xi_delta"] > 0.0
            assert prop["opp_xi_delta"] > 0.0
            assert prop["tag"] == "WIN-WIN"

        excluded = ["Alpha_A0", "Alpha_A1"]
        res_ex = find_win_win_trades(
            rosters,
            "Alpha FC",
            df,
            trade_mode="all",
            excluded_out_players=excluded,
            top_n=10,
        )
        for prop in res_ex["proposals"]:
            assert not (set(excluded) & set(prop["give_names"]))

    def test_whatsapp_pitch_non_empty_speed_and_non_mutation(self) -> None:
        demo_df = pd.read_parquet(Path("data/demo/master_listone_demo.parquet"))
        demo_rosters = load_roster_file(Path("data/demo/rosters_demo.json"))

        df_before = demo_df.copy(deep=True)
        rosters_before = copy.deepcopy(demo_rosters)

        t0 = time.perf_counter()
        res = find_win_win_trades(demo_rosters, "Alpha FC", demo_df, trade_mode="all", top_n=12)
        elapsed = time.perf_counter() - t0

        assert elapsed < 0.5, f"Scansione troppo lenta: {elapsed:.3f}s"
        pd.testing.assert_frame_equal(demo_df, df_before)
        assert demo_rosters == rosters_before

        assert len(res["proposals"]) > 0
        for prop in res["proposals"]:
            assert isinstance(prop["reason"], str) and len(prop["reason"].strip()) > 15
            assert isinstance(prop["whatsapp_pitch"], str) and len(prop["whatsapp_pitch"].strip()) > 25

    def test_single_team_returns_empty_proposals(self) -> None:
        df, rosters = _make_synthetic_league()
        single = {"nome_lega": "Solo", "rose": {"Alpha FC": rosters["rose"]["Alpha FC"]}}
        res = find_win_win_trades(single, "Alpha FC", df)
        assert res["proposals"] == []
        assert res["scanned_opponents"] == 0

    def test_skips_pv_zero_players_and_fixes_italian_articles(self) -> None:
        demo_df = pd.read_parquet(Path("data/demo/master_listone_demo.parquet"))
        demo_rosters = load_roster_file(Path("data/demo/rosters_demo.json"))
        res = find_win_win_trades(demo_rosters, "Alpha FC", demo_df, trade_mode="all", top_n=12)
        assert len(res["proposals"]) > 0
        for prop in res["proposals"]:
            for p in prop["give"] + prop["receive"]:
                assert int(p["PV"]) > 0, f"Proposto giocatore con PV=0: {p}"
            assert "la attacco" not in prop["whatsapp_pitch"].lower()
            assert "la porta" in prop["whatsapp_pitch"].lower() or "la difesa" in prop["whatsapp_pitch"].lower() or "il centrocampo" in prop["whatsapp_pitch"].lower() or "l'attacco" in prop["whatsapp_pitch"].lower() or "in porta" in prop["whatsapp_pitch"].lower() or "in difesa" in prop["whatsapp_pitch"].lower() or "in centrocampo" in prop["whatsapp_pitch"].lower() or "in attacco" in prop["whatsapp_pitch"].lower()
