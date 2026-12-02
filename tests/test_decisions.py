"""Test unitari e di integrazione per matchup, lineup_optimizer e trade_engine."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from engine.lineup_optimizer import (
    VALID_MODULES,
    _defense_modifier_fast,
    compute_defense_modifier_bonus,
    evaluate_roster_strength,
    extract_team_player_names,
    load_roster_file,
    optimize_weekend_lineup,
)
from engine.matchup import (
    enrich_with_matchup,
    load_probabili_weekend,
    save_probabili_weekend,
)
from engine.trade_engine import (
    compute_acceptability_index,
    compute_perceived_value,
    find_acceptable_trades,
)


def _make_player(
    pid: int,
    role: str,
    nome: str,
    squadra: str = "TeamA",
    pv: int = 12,
    mv: float = 6.2,
    fm: float = 6.5,
    hmv: float = 6.2,
    hfm: float = 6.5,
    xfm: float = 6.5,
    xmv: float = 6.2,
    xpv: float = 34.0,
    forma: float = 60.0,
    forma_grezza: float | None = None,
    pca: float = 15.0,
    pma: float = float("nan"),
) -> dict[str, object]:
    return {
        "Id": pid,
        "R": role,
        "Nome": nome,
        "Squadra": squadra,
        "PV": pv,
        "MV": mv,
        "FM": fm,
        "hMV": hmv,
        "hFM": hfm,
        "xFM": xfm,
        "xMV": xmv,
        "xPV": xpv,
        "Forma": forma,
        "Forma_grezza": xfm if forma_grezza is None else forma_grezza,
        "Overall": 70.0,
        "PCA Classic": pca,
        "PMA Classic": pma,
    }


class TestMatchup:
    def test_fallback_when_files_missing(self, tmp_path: Path) -> None:
        df = pd.DataFrame(
            [
                _make_player(1, "A", "Titolare", pv=13, xfm=8.0, forma_grezza=8.4),
                _make_player(2, "C", "Riserva", pv=0, xfm=6.0, forma_grezza=6.0),
                _make_player(3, "D", "Parziale", pv=6, xfm=6.4, forma_grezza=6.0),
            ]
        )
        enriched = enrich_with_matchup(
            df,
            calendario_path=tmp_path / "missing_cal.csv",
            probabili_path=tmp_path / "missing_prob.json",
            current_g=13,
        )
        assert (enriched["moltiplicatore_matchup"] == 1.0).all()
        by_name = enriched.set_index("Nome")
        assert by_name.loc["Titolare", "xFM_match"] == pytest.approx(0.75 * 8.0 + 0.25 * 8.4)
        assert by_name.loc["Titolare", "p_voto"] == pytest.approx(0.95)
        assert by_name.loc["Riserva", "p_voto"] == pytest.approx(0.0)
        assert by_name.loc["Parziale", "p_voto"] == pytest.approx(6.0 / 13.0, abs=1e-3)

    def test_odds_multiplier_bounds_and_probabili_roundtrip(self, tmp_path: Path) -> None:
        cal_csv = tmp_path / "calendario_quote.csv"
        pd.DataFrame(
            [
                {"Squadra": "Inter", "Avversario": "Lecce", "Casa": True, "Quota_1": 1.25, "Quota_X": 6.0, "Quota_2": 12.0},
                {"Squadra": "Lecce", "Avversario": "Inter", "Casa": False, "Quota_1": 1.25, "Quota_X": 6.0, "Quota_2": 12.0},
            ]
        ).to_csv(cal_csv, index=False)

        prob_json = tmp_path / "probabili_weekend.json"
        save_probabili_weekend({"Lautaro": 0.90, "Falcone": 1.0, "Fuori": 0.0}, path=prob_json)
        loaded_prob = load_probabili_weekend(prob_json)
        assert loaded_prob == {"Falcone": 1.0, "Fuori": 0.0, "Lautaro": 0.9}

        df = pd.DataFrame(
            [
                _make_player(1, "A", "Lautaro", squadra="Inter", pv=6, xfm=8.0),
                _make_player(2, "P", "Falcone", squadra="Lecce", pv=13, xfm=5.0),
                _make_player(3, "C", "Fuori", squadra="Inter", pv=10, xfm=6.5),
            ]
        )
        enriched = enrich_with_matchup(df, calendario_path=cal_csv, probabili_path=prob_json, current_g=13)
        by_name = enriched.set_index("Nome")

        assert 0.85 <= by_name.loc["Lautaro", "moltiplicatore_matchup"] <= 1.15
        assert 0.85 <= by_name.loc["Falcone", "moltiplicatore_matchup"] <= 1.15
        assert by_name.loc["Lautaro", "moltiplicatore_matchup"] > 1.05
        assert by_name.loc["Falcone", "moltiplicatore_matchup"] < 0.95
        assert by_name.loc["Lautaro", "p_voto"] == pytest.approx(0.90)
        assert by_name.loc["Fuori", "p_voto"] == pytest.approx(0.0)


class TestLineupOptimizer:
    def test_defense_modifier_exact_norm_and_fast_equivalence(self) -> None:
        # Meno di 4 difensori -> bonus 0
        b0, m0 = compute_defense_modifier_bonus(6.5, [6.5, 6.5, 6.5])
        assert b0 == 0.0 and m0 is None

        # 4 difensori: usa portiere + 3 migliori (esclude il 5.5)
        bonus, avg = compute_defense_modifier_bonus(6.4, [6.8, 6.6, 6.2, 5.5], sigma=0.35)
        expected_avg = (6.4 + 6.8 + 6.6 + 6.2) / 4.0
        assert avg == pytest.approx(expected_avg)

        expected_bonus = (
            1.0 * norm.sf(6.0, loc=expected_avg, scale=0.35)
            + 2.0 * norm.sf(6.5, loc=expected_avg, scale=0.35)
            + 3.0 * norm.sf(7.0, loc=expected_avg, scale=0.35)
        )
        assert bonus == pytest.approx(expected_bonus, abs=1e-9)
        assert _defense_modifier_fast(6.4, [6.8, 6.6, 6.2, 5.5], sigma=0.35) == pytest.approx(
            expected_bonus, abs=1e-9
        )

    def test_module_selection_defense_modifier_and_bench_cover(self) -> None:
        # 1 P, 4 D (tutti alti in xMV ma xFM moderata), 4 C (4° C leggermente migliore del 4° D per xFM), 3 A
        # Con modificatore_difesa=True deve scegliere 4-3-3; con False deve scegliere 3-4-3!
        players = [
            _make_player(1, "P", "GK1", xfm=5.5, xmv=6.6),
            _make_player(2, "D", "D1", xfm=6.5, xmv=6.7),
            _make_player(3, "D", "D2", xfm=6.5, xmv=6.6),
            _make_player(4, "D", "D3", xfm=6.4, xmv=6.5),
            _make_player(5, "D", "D4", xfm=6.1, xmv=6.4),
            _make_player(6, "C", "C1", xfm=7.2, xmv=6.3),
            _make_player(7, "C", "C2", xfm=7.0, xmv=6.2),
            _make_player(8, "C", "C3", xfm=6.9, xmv=6.2),
            _make_player(9, "C", "C4", xfm=6.5, xmv=6.1),
            _make_player(10, "A", "A1", xfm=8.0, xmv=6.4),
            _make_player(11, "A", "A2", xfm=7.5, xmv=6.3),
            _make_player(12, "A", "A3", xfm=7.2, xmv=6.2),
            _make_player(13, "A", "A4_bench", xfm=6.0, xmv=6.0),
        ]
        df = pd.DataFrame(players)
        names = [p["Nome"] for p in players]
        prob_all_one = {str(n): 1.0 for n in names}

        res_mod = optimize_weekend_lineup(
            names, df, modificatore_difesa=True, probabili_override=prob_all_one
        )
        res_nomod = optimize_weekend_lineup(
            names, df, modificatore_difesa=False, probabili_override=prob_all_one
        )
        assert res_mod["modulo"] == "4-3-3"
        assert res_mod["bonus_modificatore"] > 1.5
        assert res_nomod["modulo"] == "3-4-3"
        assert res_nomod["bonus_modificatore"] == 0.0

        # Verifica gestione p_voto < 1 con copertura panchina (A1 p_voto=0.6, A4_bench p_voto=1.0, xFM=6.0)
        prob_risk = dict(prob_all_one)
        prob_risk["A1"] = 0.60
        res_risk = optimize_weekend_lineup(
            names, df, modificatore_difesa=False, probabili_override=prob_risk
        )
        a1_entry = next(t for t in res_risk["titolari"] if t["nome"] == "A1")
        assert a1_entry["contributo_atteso"] == pytest.approx(0.60 * 8.0 + 0.40 * 6.0, abs=1e-3)
        assert a1_entry["primo_panchinaro"] == "A4_bench"
        assert any(al["nome"] == "A1" for al in res_risk["alert_rischio"])

        # Senza copertura in panchina per A4_bench (p_voto=0.0): l'ottimizzatore cambia modulo in 4-4-2
        # per usare A3 come copertura di A1 invece di rischiare di giocare in 10!
        prob_nocover = dict(prob_risk)
        prob_nocover["A4_bench"] = 0.0
        res_nocover = optimize_weekend_lineup(
            names, df, modificatore_difesa=False, probabili_override=prob_nocover
        )
        assert res_nocover["modulo"] == "4-4-2"

        # E se anche il portiere ha p_voto=0.60 senza alcun panchinaro P (nessuna copertura possibile),
        # viene penalizzato con fallback 0.0 (0.60 * 5.5 = 3.30)
        prob_gk_risk = dict(prob_all_one)
        prob_gk_risk["GK1"] = 0.60
        res_gk_nc = optimize_weekend_lineup(
            names, df, modificatore_difesa=False, probabili_override=prob_gk_risk
        )
        gk_nc = next(t for t in res_gk_nc["titolari"] if t["nome"] == "GK1")
        assert gk_nc["contributo_atteso"] == pytest.approx(0.60 * 5.5, abs=1e-3)
        assert gk_nc["primo_panchinaro"] is None
        assert any(al["nome"] == "GK1" for al in res_gk_nc["alert_rischio"])

    def test_marginal_impact_weak_attack_beats_stacked_midfield(self) -> None:
        """Test cruciale: aggiungere un top A a un attacco debole genera un Delta_V_reale
        nettamente superiore rispetto ad aggiungere un pari top C a un centrocampo già fortissimo."""
        rows: list[dict[str, object]] = []
        pid = 1
        # 3 P standard
        for i in range(3):
            rows.append(_make_player(pid, "P", f"P{i}", xfm=5.2 - 0.1 * i, xmv=6.2, xpv=34.0))
            pid += 1
        # 8 D standard
        for i in range(8):
            rows.append(_make_player(pid, "D", f"D{i}", xfm=6.2 - 0.05 * i, xmv=6.1, xpv=34.0))
            pid += 1
        # 8 C: 5 centrocampisti GIA' FORTISSIMI (7.7..7.5) + 3 riserve scarse (5.8)
        for i in range(5):
            rows.append(_make_player(pid, "C", f"TopC{i}", xfm=7.7 - 0.05 * i, xmv=6.4, xpv=35.0))
            pid += 1
        for i in range(3):
            rows.append(_make_player(pid, "C", f"WeakC{i}", xfm=5.8, xmv=5.8, xpv=30.0))
            pid += 1
        # 6 A: tutti ATTACCANTI DEBOLI (5.9..5.7)
        for i in range(6):
            rows.append(_make_player(pid, "A", f"WeakA{i}", xfm=5.9 - 0.04 * i, xmv=5.8, xpv=34.0))
            pid += 1

        # Due nuovi acquisti di PARI FASCIA elite (xFM=8.3, xPV=35)
        rows.append(_make_player(pid, "C", "NewEliteC", xfm=8.3, xmv=6.5, xpv=35.0))
        pid += 1
        rows.append(_make_player(pid, "A", "NewEliteA", xfm=8.3, xmv=6.5, xpv=35.0))

        df = pd.DataFrame(rows)
        base_roster = [str(r["Nome"]) for r in rows[:-2]]

        base_v = evaluate_roster_strength(base_roster, df, modificatore_difesa=True)["V_reale"]

        # Caso 1: sostituisco una riserva C con NewEliteC (reparto C già strapieno)
        roster_plus_c = [n if n != "WeakC0" else "NewEliteC" for n in base_roster]
        v_plus_c = evaluate_roster_strength(roster_plus_c, df, modificatore_difesa=True)["V_reale"]
        delta_c = v_plus_c - base_v

        # Caso 2: sostituisco un attaccante debole con NewEliteA (reparto A carente)
        roster_plus_a = [n if n != "WeakA0" else "NewEliteA" for n in base_roster]
        v_plus_a = evaluate_roster_strength(roster_plus_a, df, modificatore_difesa=True)["V_reale"]
        delta_a = v_plus_a - base_v

        assert delta_a > delta_c + 1.0, (
            f"Atteso Delta_V_reale(A)={delta_a:.3f} >> Delta_V_reale(C)={delta_c:.3f}"
        )


class TestTradeEngine:
    def test_perceived_value_fallback_and_range(self) -> None:
        df = pd.DataFrame(
            [
                _make_player(1, "A", "Star", pv=12, fm=9.5, hfm=8.5, forma=90.0, pca=130.0, pma=np.nan),
                _make_player(2, "C", "Mid", pv=12, fm=7.0, hfm=6.8, forma=60.0, pca=45.0, pma=60.0),
                _make_player(3, "D", "Bench", pv=0, fm=0.0, hfm=6.0, forma=30.0, pca=0.0, pma=np.nan),
            ]
        )
        vp = compute_perceived_value(df)
        assert (vp >= 0.0).all() and (vp <= 100.0).all()
        assert vp.iloc[0] > vp.iloc[1] > vp.iloc[2]

    def test_synthetic_cross_role_2x2_win_win_discovered(self) -> None:
        """Team U ha C fortissimi e A deboli; Team O ha A fortissimi e C deboli.
        Il motore deve trovare lo scambio 2x2 trasversale (C+A <-> C+A) win-win."""
        rows: list[dict[str, object]] = []
        pid = 1
        # Pool comune per 2 squadre (25 giocatori ciascuna = 50)
        for team_tag in ("U", "O"):
            for i in range(3):
                rows.append(_make_player(pid, "P", f"{team_tag}_P{i}", xfm=5.2, xmv=6.1, fm=5.2, hfm=5.2, xpv=34.0, pca=10.0))
                pid += 1
            for i in range(8):
                rows.append(_make_player(pid, "D", f"{team_tag}_D{i}", xfm=6.2, xmv=6.1, fm=6.2, hfm=6.2, xpv=34.0, pca=12.0))
                pid += 1

        # Team U: 5 Top C (di cui 1 sacrificabile con alto V_percepito) + 3 C base; 6 A deboli
        for i in range(5):
            rows.append(_make_player(pid, "C", f"U_C{i}", xfm=7.8 - 0.05 * i, xmv=6.5, fm=8.0, hfm=7.5, forma=85.0, xpv=35.0, pca=70.0))
            pid += 1
        for i in range(5, 8):
            rows.append(_make_player(pid, "C", f"U_C{i}", xfm=5.8, xmv=5.9, fm=5.8, hfm=5.8, forma=40.0, xpv=28.0, pca=3.0))
            pid += 1
        for i in range(6):
            rows.append(_make_player(pid, "A", f"U_A{i}", xfm=5.9, xmv=5.9, fm=5.9, hfm=5.9, forma=40.0, xpv=32.0, pca=5.0))
            pid += 1

        # Team O: 8 C deboli; 4 Top A (1 sacrificabile) + 2 A base
        for i in range(8):
            rows.append(_make_player(pid, "C", f"O_C{i}", xfm=5.8, xmv=5.9, fm=5.8, hfm=5.8, forma=40.0, xpv=32.0, pca=4.0))
            pid += 1
        for i in range(4):
            rows.append(_make_player(pid, "A", f"O_A{i}", xfm=7.9 - 0.05 * i, xmv=6.5, fm=7.8, hfm=7.4, forma=82.0, xpv=35.0, pca=72.0))
            pid += 1
        for i in range(4, 6):
            rows.append(_make_player(pid, "A", f"O_A{i}", xfm=5.8, xmv=5.9, fm=5.8, hfm=5.8, forma=40.0, xpv=28.0, pca=3.0))
            pid += 1

        df = pd.DataFrame(rows)
        u_names = [str(r["Nome"]) for r in rows if str(r["Nome"]).startswith("U_")]
        o_names = [str(r["Nome"]) for r in rows if str(r["Nome"]).startswith("O_")]

        roster_data = {
            "nome_lega": "Test League",
            "budget_asta": 500,
            "modificatore_difesa": True,
            "squadra_utente": "TeamU",
            "rose": {"TeamU": u_names, "TeamO": o_names},
        }

        trades = find_acceptable_trades(
            df,
            roster_data=roster_data,
            trade_types=("2x2",),
            top_n=10,
        )
        assert len(trades) > 0
        best = trades[0]
        assert best["tipo"] == "2x2"
        assert best["Delta_V_reale_utente"] >= 0.40
        assert best["Delta_V_reale_avversario"] > 0.40  # vero win-win!
        assert best["Indice_Accettabilita"] > 60.0
        assert Counter(p["ruolo"] for p in best["ceduti"]) == Counter(p["ruolo"] for p in best["ricevuti"]) == {"C": 1, "A": 1}

    def test_real_league_quotas_thresholds_and_performance(self) -> None:
        master_path = Path("data/processed/master_listone.parquet")
        roster_path = Path("data/rosters/lega_principale.json")
        if not master_path.exists() or not roster_path.exists():
            master_path = Path("data/demo/master_listone_demo.parquet")
            roster_path = Path("data/demo/rosters_demo.json")
        assert master_path.exists() and roster_path.exists()

        master_df = pd.read_parquet(master_path)
        league = load_roster_file(roster_path)
        first_team = next(iter(league["rose"].keys()))

        t0 = time.perf_counter()
        trades = find_acceptable_trades(
            master_df,
            roster_data=league,
            squadra_utente=first_team,
            trade_types=("1x1", "2x2"),
            top_n=15,
        )
        elapsed = time.perf_counter() - t0
        assert elapsed < 5.0, f"Scansione lega troppo lenta: {elapsed:.2f}s"

        role_by_name = dict(zip(master_df["Nome"].astype(str), master_df["R"].astype(str)))
        user_base_names = extract_team_player_names(league, first_team)
        expected_quotas = dict(Counter(role_by_name[n] for n in user_base_names))

        for tr in trades:
            # Verifica soglie di accettabilità
            assert tr["Delta_V_reale_utente"] >= 0.40
            assert tr["Delta_V_reale_avversario"] >= -0.35
            assert -5.0 <= tr["Delta_V_percepito_pct"] <= 20.0
            assert 0.0 <= tr["Indice_Accettabilita"] <= 100.0

            # Verifica preservazione esatta quote 3P, 8D, 8C, 6A per entrambe le squadre
            ceduti_names = [p["nome"] for p in tr["ceduti"]]
            ricevuti_names = [p["nome"] for p in tr["ricevuti"]]
            opp_base_names = extract_team_player_names(league, tr["avversario"])

            user_after = [n for n in user_base_names if n not in ceduti_names] + ricevuti_names
            opp_after = [n for n in opp_base_names if n not in ricevuti_names] + ceduti_names

            assert dict(Counter(role_by_name[n] for n in user_after)) == expected_quotas
            assert dict(Counter(role_by_name[n] for n in opp_after)) == expected_quotas

            # Confronto titolari prima/dopo sempre da 11 giocatori
            assert len(tr["titolari_utente_prima"]["titolari"]) == 11
            assert len(tr["titolari_utente_dopo"]["titolari"]) == 11
            assert len(tr["titolari_avversario_prima"]["titolari"]) == 11
            assert len(tr["titolari_avversario_dopo"]["titolari"]) == 11
            assert tr["titolari_utente_dopo"]["modulo"] in VALID_MODULES
            assert tr["titolari_avversario_dopo"]["modulo"] in VALID_MODULES

        # Verifica anche monotonicità Indice_Accettabilita
        assert compute_acceptability_index(0.5, 0.10) > compute_acceptability_index(-0.30, -0.04)
