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
    compute_remaining_sos,
    compute_slot_value,
    evaluate_trade,
    find_acceptable_trades,
    get_structural_best_xi,
    suggest_counter_offers,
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

    def test_convex_slot_value_and_max_anchor_gap_protection(self) -> None:
        """Verifica curva convessa del valore dello slot e blocco 2x2 '2 medi <-> 1 top + 1 riserva'."""
        star = {"Overall": 91.0, "PCA Classic": 115.0, "p_voto_auto": 0.95, "sos_mult_6g": 1.0}
        med_a = {"Overall": 72.0, "PCA Classic": 24.0, "p_voto_auto": 0.85, "sos_mult_6g": 1.0}
        med_b = {"Overall": 71.0, "PCA Classic": 22.0, "p_voto_auto": 0.85, "sos_mult_6g": 1.0}
        bench = {"Overall": 55.0, "PCA Classic": 3.0, "p_voto_auto": 0.55, "sos_mult_6g": 1.0}

        val_star = compute_slot_value(star, max_pca=120.0)
        val_med_sum = compute_slot_value(med_a, max_pca=120.0) + compute_slot_value(med_b, max_pca=120.0)
        val_star_plus_bench = val_star + compute_slot_value(bench, max_pca=120.0)
        assert val_star > val_med_sum, f"Atteso slot top ({val_star}) > somma 2 medi ({val_med_sum})"
        assert val_star_plus_bench > val_med_sum

        # Costruisce due rose dove U ha 2 medi (OV 73, 72) con alto V_percepito e O ha 1 Top (OV 91) + 1 riserva (OV 56)
        rows: list[dict[str, object]] = []
        pid = 1
        for tag in ("U", "O"):
            for i in range(3):
                r = _make_player(pid, "P", f"{tag}_P{i}", xfm=5.2, xmv=6.1, fm=5.2, hfm=5.2, xpv=34.0, pca=8.0)
                r["Overall"] = 66.0
                rows.append(r)
                pid += 1
            for i in range(8):
                r = _make_player(pid, "D", f"{tag}_D{i}", xfm=6.2, xmv=6.1, fm=6.2, hfm=6.2, xpv=34.0, pca=10.0)
                r["Overall"] = 66.0
                rows.append(r)
                pid += 1
        # Team U: 2 medi (C0 OV 73, A0 OV 72) + resto standard
        for i in range(8):
            r = _make_player(pid, "C", f"U_C{i}", xfm=7.0 if i == 0 else 6.1, fm=7.8 if i == 0 else 6.0, forma=82.0 if i == 0 else 50.0, pca=35.0 if i == 0 else 8.0)
            r["Overall"] = 73.0 if i == 0 else 63.0
            rows.append(r)
            pid += 1
        for i in range(6):
            r = _make_player(pid, "A", f"U_A{i}", xfm=7.0 if i == 0 else 6.0, fm=7.7 if i == 0 else 6.0, forma=80.0 if i == 0 else 50.0, pca=34.0 if i == 0 else 8.0)
            r["Overall"] = 72.0 if i == 0 else 62.0
            rows.append(r)
            pid += 1
        # Team O: 1 Top A (O_A0 OV 91) + 1 C riserva (O_C7 OV 56) che sommano ~stesso V_percepito di U_C0+U_A0
        for i in range(8):
            is_bench = i == 7
            r = _make_player(pid, "C", f"O_C{i}", xfm=5.6 if is_bench else 6.3, fm=5.6 if is_bench else 6.3, forma=35.0 if is_bench else 55.0, pca=2.0 if is_bench else 12.0)
            r["Overall"] = 56.0 if is_bench else 65.0
            rows.append(r)
            pid += 1
        for i in range(6):
            is_top = i == 0
            r = _make_player(pid, "A", f"O_A{i}", xfm=9.2 if is_top else 6.2, fm=9.0 if is_top else 6.2, forma=92.0 if is_top else 55.0, pca=115.0 if is_top else 10.0)
            r["Overall"] = 91.0 if is_top else 65.0
            rows.append(r)
            pid += 1

        df = pd.DataFrame(rows)
        roster_data = {
            "nome_lega": "Anchor Gap Test",
            "budget_asta": 500,
            "modificatore_difesa": True,
            "squadra_utente": "TeamU",
            "rose": {
                "TeamU": [str(r["Nome"]) for r in rows if str(r["Nome"]).startswith("U_")],
                "TeamO": [str(r["Nome"]) for r in rows if str(r["Nome"]).startswith("O_")],
            },
        }

        ev = evaluate_trade(
            listone_df=df,
            roster_data=roster_data,
            squadra_utente="TeamU",
            avversario="TeamO",
            ceduti_names=["U_C0", "U_A0"],
            ricevuti_names=["O_C7", "O_A0"],
            max_anchor_gap=8.5,
        )
        assert ev["valido"] is True
        assert ev["anchor_gap"] == pytest.approx(18.0, abs=0.1)
        assert ev["anchor_gap_ok"] is False

        # find_acceptable_trades con max_anchor_gap=8.5 deve scartare la proposta
        trades = find_acceptable_trades(
            df,
            roster_data=roster_data,
            trade_types=("2x2",),
            min_delta_user=0.1,
            min_delta_opp=-1.0,
            min_perceived_equity=-0.40,
            max_perceived_equity=0.40,
            max_anchor_gap=8.5,
        )
        for tr in trades:
            assert tr["anchor_gap"] <= 8.5
            in_names = {p["nome"] for p in tr["ricevuti"]}
            assert "O_A0" not in in_names

    def test_credit_delta_rebalances_trade_and_enforces_remaining_budget(self) -> None:
        """Un conguaglio crediti riequilibra uno scambio altrimenti respinto e rispetta il budget residuo."""
        rows: list[dict[str, object]] = []
        pid = 1
        for tag in ("U", "O"):
            for i in range(3):
                rows.append(_make_player(pid, "P", f"{tag}_P{i}", xfm=5.2, xmv=6.1, fm=5.2, pca=10.0))
                pid += 1
            for i in range(8):
                rows.append(_make_player(pid, "D", f"{tag}_D{i}", xfm=6.2, xmv=6.1, fm=6.2, pca=12.0))
                pid += 1
            for i in range(8):
                rows.append(_make_player(pid, "C", f"{tag}_C{i}", xfm=6.4, xmv=6.1, fm=6.4, pca=15.0))
                pid += 1
            for i in range(6):
                if tag == "U" and i == 0:
                    r = _make_player(pid, "A", "U_A0", xfm=7.2, fm=7.3, hfm=7.1, forma=68.0, pca=52.0)
                    r["Overall"] = 78.0
                elif tag == "O" and i == 0:
                    r = _make_player(pid, "A", "O_A0", xfm=7.9, fm=7.9, hfm=7.6, forma=80.0, pca=72.0)
                    r["Overall"] = 83.0
                else:
                    r = _make_player(pid, "A", f"{tag}_A{i}", xfm=6.0, fm=6.0, hfm=6.0, forma=50.0, pca=10.0)
                    r["Overall"] = 64.0
                rows.append(r)
                pid += 1

        df = pd.DataFrame(rows)
        roster_data = {
            "nome_lega": "Credit Test",
            "budget_asta": 500,
            "modificatore_difesa": True,
            "squadra_utente": "TeamU",
            "crediti_residui": {"TeamU": 35, "TeamO": 10},
            "rose": {
                "TeamU": [str(r["Nome"]) for r in rows if str(r["Nome"]).startswith("U_")],
                "TeamO": [str(r["Nome"]) for r in rows if str(r["Nome"]).startswith("O_")],
            },
        }

        ev_no_cash = evaluate_trade(
            df, roster_data, "TeamU", "TeamO", ["U_A0"], ["O_A0"], credit_delta=0
        )
        ev_with_cash = evaluate_trade(
            df, roster_data, "TeamU", "TeamO", ["U_A0"], ["O_A0"], credit_delta=-25
        )
        assert ev_no_cash["valido"] is True and ev_with_cash["valido"] is True
        assert ev_no_cash["Delta_V_percepito_pct"] < -5.0
        assert ev_with_cash["Delta_V_percepito_pct"] > ev_no_cash["Delta_V_percepito_pct"]
        assert ev_with_cash["Delta_V_percepito_pct"] >= -5.0
        assert ev_with_cash["Indice_Accettabilita"] > ev_no_cash["Indice_Accettabilita"]
        assert "O_A0" in ev_with_cash["xi_in_user"] and "U_A0" in ev_with_cash["xi_out_user"]

        # Superare il budget residuo di TeamU (35 cr) deve essere bloccato
        ev_over_budget = evaluate_trade(
            df, roster_data, "TeamU", "TeamO", ["U_A0"], ["O_A0"], credit_delta=-40
        )
        assert ev_over_budget["valido"] is False
        assert "crediti residui" in str(ev_over_budget["errore"]).lower()

    def test_suggest_counter_offers_returns_balanced_proposals(self) -> None:
        """suggest_counter_offers trova controproposte valide ed equilibrate per un target avversario."""
        rows: list[dict[str, object]] = []
        pid = 1
        for tag in ("U", "O"):
            for i in range(3):
                rows.append(_make_player(pid, "P", f"{tag}_P{i}", xfm=5.2, xmv=6.1, fm=5.2, pca=10.0))
                pid += 1
            for i in range(8):
                rows.append(_make_player(pid, "D", f"{tag}_D{i}", xfm=6.2, xmv=6.1, fm=6.2, pca=12.0))
                pid += 1

        # TeamU: forte a C (5 top C), debole in A
        for i in range(5):
            r = _make_player(pid, "C", f"U_C{i}", xfm=7.7 - 0.05 * i, fm=7.9, hfm=7.5, forma=82.0, pca=65.0)
            r["Overall"] = 82.0 - i
            rows.append(r)
            pid += 1
        for i in range(5, 8):
            r = _make_player(pid, "C", f"U_C{i}", xfm=5.9, fm=5.9, hfm=5.9, forma=45.0, pca=5.0)
            r["Overall"] = 62.0
            rows.append(r)
            pid += 1
        for i in range(6):
            r = _make_player(pid, "A", f"U_A{i}", xfm=6.0, fm=6.0, hfm=6.0, forma=48.0, pca=8.0)
            r["Overall"] = 63.0
            rows.append(r)
            pid += 1

        # TeamO: forte in A (4 top A), debole a C
        for i in range(8):
            r = _make_player(pid, "C", f"O_C{i}", xfm=5.9, fm=5.9, hfm=5.9, forma=45.0, pca=6.0)
            r["Overall"] = 62.0
            rows.append(r)
            pid += 1
        for i in range(4):
            r = _make_player(pid, "A", f"O_A{i}", xfm=8.0 - 0.05 * i, fm=7.9, hfm=7.5, forma=82.0, pca=70.0)
            r["Overall"] = 84.0 - i
            rows.append(r)
            pid += 1
        for i in range(4, 6):
            r = _make_player(pid, "A", f"O_A{i}", xfm=5.9, fm=5.9, hfm=5.9, forma=45.0, pca=5.0)
            r["Overall"] = 61.0
            rows.append(r)
            pid += 1

        df = pd.DataFrame(rows)
        roster_data = {
            "nome_lega": "Counter Offer League",
            "budget_asta": 500,
            "modificatore_difesa": True,
            "squadra_utente": "TeamU",
            "crediti_residui": {"TeamU": 30, "TeamO": 30},
            "rose": {
                "TeamU": [str(r["Nome"]) for r in rows if str(r["Nome"]).startswith("U_")],
                "TeamO": [str(r["Nome"]) for r in rows if str(r["Nome"]).startswith("O_")],
            },
        }

        offers = suggest_counter_offers(
            user_team="TeamU",
            target_player_name="O_A0",
            master_df=df,
            rosters_dict=roster_data,
            allow_credits=True,
            max_credit_offer=30,
            top_n=5,
        )
        assert len(offers) >= 1
        top = offers[0]
        assert any(p["nome"] == "O_A0" for p in top["ricevuti"])
        assert top["delta_xi_user"] > 0.0
        assert top["delta_xi_opp"] >= -0.20 or top["opp_weak_dept_upgrade"] is True
        assert top["anchor_gap_ok"] is True
        assert "O_A0" in top["xi_in_user"]

        # Verifica anche baseline structural XI helper
        baseline = get_structural_best_xi(df, roster_data, "TeamU")
        assert len(baseline["titolari_df"]) == 11
        assert baseline["crediti_residui"] == 30

    def test_compute_remaining_sos_neutral_fallback_and_6g_weighting(self, tmp_path: Path) -> None:
        """compute_remaining_sos restituisce 1.00 senza calendario multi-giornata e [0.94, 1.06] con 6 giornate."""
        df = pd.DataFrame(
            [
                _make_player(1, "A", "AttEasy", squadra="Inter", pv=13, xfm=8.0),
                _make_player(2, "A", "AttHard", squadra="Lecce", pv=13, xfm=6.5),
                _make_player(3, "P", "GkEasy", squadra="Inter", pv=13, xfm=5.8),
            ]
        )
        # 1. File mancante -> fallback neutro 1.00
        sos_missing = compute_remaining_sos(df, calendario_path=tmp_path / "missing_6g.csv", current_g=13)
        assert (sos_missing == 1.0).all()

        # 2. Calendario di una sola giornata -> fallback neutro 1.00 (no overfitting su 1 match)
        cal_1g = pd.DataFrame(
            [{"Giornata": 14, "Casa": "Inter", "Trasferta": "Lecce", "lambda_casa": 2.4, "lambda_trasferta": 0.6}]
        )
        sos_1g = compute_remaining_sos(df, calendario_df=cal_1g, current_g=13)
        assert (sos_1g == 1.0).all()

        # 3. Calendario 6 giornate (G=14..19): Inter ha calendario facilissimo, Lecce difficilissimo
        cal_6g = pd.DataFrame(
            [
                {"Giornata": g, "Casa": "Inter", "Trasferta": "Lecce", "lambda_casa": 2.35, "lambda_trasferta": 0.65}
                for g in range(14, 20)
            ]
        )
        sos_6g = compute_remaining_sos(df, calendario_df=cal_6g, current_g=13)
        assert (sos_6g >= 0.94).all() and (sos_6g <= 1.06).all()
        assert sos_6g.iloc[0] > 1.02  # AttEasy (Inter)
        assert sos_6g.iloc[1] < 0.98  # AttHard (Lecce)
        assert sos_6g.iloc[2] > 1.02  # GkEasy (Inter, alta prob clean sheet)

        # 4. Verifica peso leggermente maggiore sulle prime 3 giornate (G14..16 facili vs G17..19 difficili)
        cal_front_easy = pd.DataFrame(
            [
                {"Giornata": g, "Casa": "Inter", "Trasferta": "Lecce", "lambda_casa": 2.3 if g <= 16 else 0.7, "lambda_trasferta": 0.7 if g <= 16 else 2.3}
                for g in range(14, 20)
            ]
        )
        cal_back_easy = pd.DataFrame(
            [
                {"Giornata": g, "Casa": "Inter", "Trasferta": "Lecce", "lambda_casa": 0.7 if g <= 16 else 2.3, "lambda_trasferta": 2.3 if g <= 16 else 0.7}
                for g in range(14, 20)
            ]
        )
        sos_front = compute_remaining_sos(df, calendario_df=cal_front_easy, current_g=13)
        sos_back = compute_remaining_sos(df, calendario_df=cal_back_easy, current_g=13)
        assert sos_front.iloc[0] > sos_back.iloc[0]

    def test_low_pv_high_fm_outlier_penalized_vs_regular_starter(self) -> None:
        """Un outlier 6/16 PV (bassa titolarità, FM=8.2) non deve superare un titolare 15/16 PV (FM=6.9)."""
        df = pd.DataFrame(
            [
                {
                    **_make_player(1, "C", "Outlier6PV", pv=6, fm=8.2, hfm=6.2, xfm=6.9, xpv=14.0, forma=88.0, pca=28.0),
                    "giornate_giocate": 16,
                    "pv_ratio": 6.0 / 16.0,
                    "titolarita_pct": 12.5,
                    "p_voto_auto": 0.40,
                    "Overall": 68.0,
                },
                {
                    **_make_player(2, "C", "Starter15PV", pv=15, fm=6.9, hfm=6.7, xfm=7.0, xpv=35.0, forma=68.0, pca=32.0),
                    "giornate_giocate": 16,
                    "pv_ratio": 15.0 / 16.0,
                    "titolarita_pct": 90.0,
                    "p_voto_auto": 0.94,
                    "Overall": 82.0,
                },
                {
                    **_make_player(3, "C", "MidBase", pv=14, fm=6.3, hfm=6.2, xfm=6.3, xpv=32.0, forma=52.0, pca=14.0),
                    "giornate_giocate": 16,
                    "pv_ratio": 14.0 / 16.0,
                    "titolarita_pct": 85.0,
                    "p_voto_auto": 0.88,
                    "Overall": 70.0,
                },
                {
                    **_make_player(4, "C", "MidLow", pv=12, fm=5.8, hfm=5.8, xfm=5.8, xpv=27.0, forma=45.0, pca=6.0),
                    "giornate_giocate": 16,
                    "pv_ratio": 12.0 / 16.0,
                    "titolarita_pct": 70.0,
                    "p_voto_auto": 0.75,
                    "Overall": 62.0,
                },
            ]
        )
        vp = compute_perceived_value(df)
        assert vp.iloc[1] > vp.iloc[0], f"Atteso Starter15PV ({vp.iloc[1]}) > Outlier6PV ({vp.iloc[0]})"

        slot_outlier = compute_slot_value(df.iloc[0], max_pca=100.0, current_g=16)
        slot_starter = compute_slot_value(df.iloc[1], max_pca=100.0, current_g=16)
        assert slot_starter > slot_outlier

        # Verifica che uno stesso giocatore con PV=6/16 (< 0.45*16=7.2) subisca sconto liquidità rispetto a PV=15/16
        same_stats_low = df.iloc[[0]].copy()
        same_stats_high = df.iloc[[0]].copy()
        same_stats_high["PV"] = 15
        same_stats_high["pv_ratio"] = 15.0 / 16.0
        same_stats_high["titolarita_pct"] = 90.0
        same_df = pd.concat([same_stats_low, same_stats_high, df.iloc[2:]], ignore_index=True)
        vp_same = compute_perceived_value(same_df)
        assert vp_same.iloc[0] < vp_same.iloc[1] * 0.72

    def test_trade_finder_respects_untouchables(self) -> None:
        """Passando excluded_out_players, nessun giocatore intoccabile compare tra i ceduti."""
        rows: list[dict[str, object]] = []
        pid = 1
        for tag in ("U", "O"):
            for i in range(3):
                rows.append(_make_player(pid, "P", f"{tag}_P{i}", xfm=5.2, xmv=6.1, fm=5.2, hfm=5.2, xpv=34.0, pca=10.0))
                pid += 1
            for i in range(8):
                rows.append(_make_player(pid, "D", f"{tag}_D{i}", xfm=6.2, xmv=6.1, fm=6.2, hfm=6.2, xpv=34.0, pca=12.0))
                pid += 1
        for i in range(5):
            r = _make_player(pid, "C", f"U_C{i}", xfm=7.8 - 0.04 * i, xmv=6.5, fm=8.0, hfm=7.5, forma=85.0, xpv=35.0, pca=70.0)
            r["Overall"] = 84.0 - i
            rows.append(r)
            pid += 1
        for i in range(5, 8):
            r = _make_player(pid, "C", f"U_C{i}", xfm=5.8, xmv=5.9, fm=5.8, hfm=5.8, forma=40.0, xpv=28.0, pca=3.0)
            r["Overall"] = 60.0
            rows.append(r)
            pid += 1
        for i in range(6):
            r = _make_player(pid, "A", f"U_A{i}", xfm=5.9, xmv=5.9, fm=5.9, hfm=5.9, forma=40.0, xpv=32.0, pca=5.0)
            r["Overall"] = 62.0
            rows.append(r)
            pid += 1
        for i in range(8):
            r = _make_player(pid, "C", f"O_C{i}", xfm=5.8, xmv=5.9, fm=5.8, hfm=5.8, forma=40.0, xpv=32.0, pca=4.0)
            r["Overall"] = 61.0
            rows.append(r)
            pid += 1
        for i in range(4):
            r = _make_player(pid, "A", f"O_A{i}", xfm=7.9 - 0.04 * i, xmv=6.5, fm=7.8, hfm=7.4, forma=82.0, xpv=35.0, pca=72.0)
            r["Overall"] = 84.0 - i
            rows.append(r)
            pid += 1
        for i in range(4, 6):
            r = _make_player(pid, "A", f"O_A{i}", xfm=5.8, xmv=5.9, fm=5.8, hfm=5.8, forma=40.0, xpv=28.0, pca=3.0)
            r["Overall"] = 60.0
            rows.append(r)
            pid += 1

        df = pd.DataFrame(rows)
        roster_data = {
            "nome_lega": "Untouchable Test",
            "budget_asta": 500,
            "modificatore_difesa": True,
            "squadra_utente": "TeamU",
            "crediti_residui": {"TeamU": 30, "TeamO": 30},
            "rose": {
                "TeamU": [str(r["Nome"]) for r in rows if str(r["Nome"]).startswith("U_")],
                "TeamO": [str(r["Nome"]) for r in rows if str(r["Nome"]).startswith("O_")],
            },
        }

        base_trades = find_acceptable_trades(df, roster_data=roster_data, trade_types=("1x1", "2x2"), top_n=15)
        assert len(base_trades) > 0
        locked_player = base_trades[0]["ceduti"][0]["nome"]

        filtered_trades = find_acceptable_trades(
            df,
            roster_data=roster_data,
            trade_types=("1x1", "2x2"),
            top_n=25,
            excluded_out_players=[locked_player],
        )
        for tr in filtered_trades:
            out_names = {p["nome"] for p in tr["ceduti"]}
            assert locked_player not in out_names
            # Il giocatore bloccato resta nella rosa (e nel Best-11 se titolare)
            assert any(p["nome"] == locked_player for p in tr["titolari_utente_dopo"]["titolari"]) or locked_player in roster_data["rose"]["TeamU"]

        # Verifica anche suggest_counter_offers: acquisto esclude locked_player dalle uscite; cessione diretta torna []
        offers_acq = suggest_counter_offers(
            user_team="TeamU",
            target_player_name="O_A0",
            master_df=df,
            rosters_dict=roster_data,
            excluded_out_players=[locked_player],
            top_n=10,
        )
        for tr in offers_acq:
            assert locked_player not in {p["nome"] for p in tr["ceduti"]}

        offers_sell_locked = suggest_counter_offers(
            user_team="TeamU",
            target_player_name=locked_player,
            master_df=df,
            rosters_dict=roster_data,
            excluded_out_players=[locked_player],
            top_n=5,
        )
        assert offers_sell_locked == []
