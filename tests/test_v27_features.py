"""Test offline rigorosi per le feature v2.7:
1. Auto-squalifiche deterministiche & Diffidati (`engine/injuries.py`, `engine/metrics.py`).
2. Rigoristi automatici & calibrazione anti-doppio conteggio (`engine/penalties.py`).
3. Probabili automatiche con decay 5G + FotMob XI + gerarchia (`engine/probabili.py`, `engine/matchup.py`).
4. Motore Consigli quantitativi (`engine/advisor.py`).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from engine.advisor import (
    build_roster_alerts,
    get_buy_low_sell_high,
    get_matchday_sits,
    get_matchday_starts,
)
from engine.injuries import (
    INFORTUNI_COLS,
    STATO_DISPONIBILE,
    STATO_IN_DUBBIO,
    STATO_INFORTUNIO_BREVE,
    STATO_SQUALIFICATO,
    detect_disciplinary_suspensions,
    merge_injuries_with_manual,
    save_manual_injury_override,
)
from engine.matchup import enrich_with_matchup
from engine.metrics import (
    apply_penalty_takers_adjustment,
    compute_all_metrics,
    recompute_metrics_after_penalty_update,
)
from engine.penalties import (
    compute_penalty_adjustments,
    infer_penalty_takers,
    merge_penalty_takers_with_manual,
    save_manual_penalty_override,
)
from engine.probabili import (
    TREND_DOWN,
    TREND_UP,
    XI_BENCH,
    XI_STARTER,
    compute_smart_probabili,
    parse_fotmob_match_lineup,
)


def _make_listone_base() -> pd.DataFrame:
    rows = [
        # Squadra Inter (con rigoristi reali)
        {"Id": 1, "R": "P", "Nome": "GK_Inter", "Squadra": "Inter", "Pv": 12, "Mv": 6.2, "Fm": 5.2, "Gf": 0, "Gs": 10, "Rp": 0, "Rc": 0, "R+": 0, "R-": 0, "Ass": 0, "Amm": 1, "Esp": 0, "Au": 0},
        {"Id": 2, "R": "D", "Nome": "Def_Diff4", "Squadra": "Inter", "Pv": 12, "Mv": 6.4, "Fm": 6.6, "Gf": 1, "Gs": 0, "Rp": 0, "Rc": 0, "R+": 0, "R-": 0, "Ass": 2, "Amm": 4, "Esp": 0, "Au": 0},
        {"Id": 3, "R": "D", "Nome": "Def_Amm5", "Squadra": "Inter", "Pv": 12, "Mv": 6.2, "Fm": 6.3, "Gf": 0, "Gs": 0, "Rp": 0, "Rc": 0, "R+": 0, "R-": 0, "Ass": 1, "Amm": 5, "Esp": 0, "Au": 0},
        {"Id": 4, "R": "C", "Nome": "Mid_Diff9", "Squadra": "Inter", "Pv": 12, "Mv": 6.3, "Fm": 6.8, "Gf": 2, "Gs": 0, "Rp": 0, "Rc": 0, "R+": 0, "R-": 0, "Ass": 3, "Amm": 9, "Esp": 0, "Au": 0},
        {"Id": 5, "R": "C", "Nome": "Pen_HighRc", "Squadra": "Inter", "Pv": 10, "Mv": 6.4, "Fm": 7.4, "Gf": 3, "Gs": 0, "Rp": 0, "Rc": 3, "R+": 3, "R-": 0, "Ass": 2, "Amm": 1, "Esp": 0, "Au": 0},
        {"Id": 6, "R": "A", "Nome": "Att_Red", "Squadra": "Inter", "Pv": 11, "Mv": 6.5, "Fm": 7.8, "Gf": 6, "Gs": 0, "Rp": 0, "Rc": 1, "R+": 1, "R-": 0, "Ass": 2, "Amm": 2, "Esp": 1, "Au": 0},
        # Squadra Milan (0 rigori calciati -> fallback offensivo + anti-doppio conteggio)
        {"Id": 7, "R": "P", "Nome": "GK_Milan", "Squadra": "Milan", "Pv": 12, "Mv": 6.1, "Fm": 5.1, "Gf": 0, "Gs": 11, "Rp": 0, "Rc": 0, "R+": 0, "R-": 0, "Ass": 0, "Amm": 0, "Esp": 0, "Au": 0},
        {"Id": 8, "R": "D", "Nome": "Def_Amm10", "Squadra": "Milan", "Pv": 12, "Mv": 6.1, "Fm": 6.1, "Gf": 0, "Gs": 0, "Rp": 0, "Rc": 0, "R+": 0, "R-": 0, "Ass": 0, "Amm": 10, "Esp": 0, "Au": 0},
        {"Id": 9, "R": "C", "Nome": "Mid_Rising", "Squadra": "Milan", "Pv": 6, "Mv": 6.3, "Fm": 6.8, "Gf": 1, "Gs": 0, "Rp": 0, "Rc": 0, "R+": 0, "R-": 0, "Ass": 2, "Amm": 1, "Esp": 0, "Au": 0},
        {"Id": 10, "R": "C", "Nome": "Mid_Falling", "Squadra": "Milan", "Pv": 6, "Mv": 6.3, "Fm": 6.8, "Gf": 1, "Gs": 0, "Rp": 0, "Rc": 0, "R+": 0, "R-": 0, "Ass": 2, "Amm": 1, "Esp": 0, "Au": 0},
        {"Id": 11, "R": "A", "Nome": "Att_ZeroRc_Star", "Squadra": "Milan", "Pv": 12, "Mv": 6.6, "Fm": 8.0, "Gf": 7, "Gs": 0, "Rp": 0, "Rc": 0, "R+": 0, "R-": 0, "Ass": 3, "Amm": 1, "Esp": 0, "Au": 0},
        {"Id": 12, "R": "A", "Nome": "Att_Milan_2", "Squadra": "Milan", "Pv": 11, "Mv": 6.2, "Fm": 7.0, "Gf": 3, "Gs": 0, "Rp": 0, "Rc": 0, "R+": 0, "R-": 0, "Ass": 1, "Amm": 0, "Esp": 0, "Au": 0},
    ]
    return pd.DataFrame(rows)


class TestDisciplinarySuspensionsAndDiffidati:
    def test_red_card_and_yellow_accumulation_and_diffidati(self, tmp_path: Path) -> None:
        lst = _make_listone_base()
        # Ultima giornata G=13: Att_Red espulso; Def_Amm5 (5 gialli) e Def_Amm10 (10 gialli) ammoniti in G13
        latest_voti = pd.DataFrame(
            [
                {"G": 13, "Id": 6, "R": "A", "Nome": "Att_Red", "Squadra": "Inter", "Voto": 5.0, "Fantavoto": 4.0, "ha_voto": True, "Amm": 0, "Esp": 1},
                {"G": 13, "Id": 3, "R": "D", "Nome": "Def_Amm5", "Squadra": "Inter", "Voto": 6.0, "Fantavoto": 5.5, "ha_voto": True, "Amm": 1, "Esp": 0},
                {"G": 13, "Id": 8, "R": "D", "Nome": "Def_Amm10", "Squadra": "Milan", "Voto": 6.0, "Fantavoto": 5.5, "ha_voto": True, "Amm": 1, "Esp": 0},
                {"G": 13, "Id": 2, "R": "D", "Nome": "Def_Diff4", "Squadra": "Inter", "Voto": 6.5, "Fantavoto": 6.0, "ha_voto": True, "Amm": 1, "Esp": 0},
            ]
        )

        susp = detect_disciplinary_suspensions(lst, latest_voti)
        by_nm = susp.set_index("Nome")

        assert set(by_nm.index) == {"Att_Red", "Def_Amm5", "Def_Amm10"}
        assert by_nm.loc["Att_Red", "stato_infermeria"] == STATO_SQUALIFICATO
        assert int(by_nm.loc["Att_Red", "giornate_stop"]) == 1
        assert by_nm.loc["Att_Red", "fonte"] == "auto_disciplinary"
        assert "Espulsione" in str(by_nm.loc["Att_Red", "motivo"])

        assert by_nm.loc["Def_Amm5", "stato_infermeria"] == STATO_SQUALIFICATO
        assert "somma ammonizioni" in str(by_nm.loc["Def_Amm5", "motivo"])
        assert by_nm.loc["Def_Amm10", "stato_infermeria"] == STATO_SQUALIFICATO

        # Verifica diffidati (Amm in {4, 9, 14}) in compute_all_metrics
        master, _ = compute_all_metrics(
            lst,
            voti_giornate_df=latest_voti,
            current_g=13,
            coaches_map_path=tmp_path / "none.csv",
            pma_path=tmp_path / "none.csv",
            infortuni_path=None,
            rigoristi_path=None,
            lineup_signals_path=None,
        )
        m_idx = master.set_index("Nome")
        assert bool(m_idx.loc["Def_Diff4", "diffidato"]) is True
        assert bool(m_idx.loc["Mid_Diff9", "diffidato"]) is True
        assert bool(m_idx.loc["Def_Amm5", "diffidato"]) is False
        assert m_idx.loc["Att_Red", "stato_infermeria"] == STATO_SQUALIFICATO

    def test_priority_manual_over_auto_disciplinary_over_fotmob(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "infortuni.csv"
        # Manuale forza Att_Red a Disponibile (es. ricorso accolto)
        save_manual_injury_override(
            nome="Att_Red",
            squadra="Inter",
            stato_infermeria=STATO_DISPONIBILE,
            giornate_stop=0,
            motivo="Ricorso accolto",
            csv_path=csv_path,
        )
        auto_disc = pd.DataFrame(
            [
                {"Nome": "Att_Red", "Squadra": "Inter", "stato_infermeria": STATO_SQUALIFICATO, "giornate_stop": 1, "rientro_stimato": "G15", "motivo": "Espulsione", "fonte": "auto_disciplinary"},
                {"Nome": "Def_Amm5", "Squadra": "Inter", "stato_infermeria": STATO_SQUALIFICATO, "giornate_stop": 1, "rientro_stimato": "G15", "motivo": "Somma ammonizioni", "fonte": "auto_disciplinary"},
            ],
            columns=list(INFORTUNI_COLS),
        )
        fotmob = pd.DataFrame(
            [
                {"Nome": "Def_Amm5", "Squadra": "Inter", "stato_infermeria": STATO_IN_DUBBIO, "giornate_stop": 0, "rientro_stimato": "Doubtful", "motivo": "FotMob", "fonte": "fotmob"},
                {"Nome": "Mid_Diff9", "Squadra": "Inter", "stato_infermeria": STATO_INFORTUNIO_BREVE, "giornate_stop": 2, "rientro_stimato": "2w", "motivo": "FotMob", "fonte": "fotmob"},
            ],
            columns=list(INFORTUNI_COLS),
        )

        merged = merge_injuries_with_manual(fotmob, existing_csv_path=csv_path, auto_disciplinary_df=auto_disc).set_index("Nome")
        # manual > auto_disciplinary
        assert merged.loc["Att_Red", "stato_infermeria"] == STATO_DISPONIBILE
        assert merged.loc["Att_Red", "fonte"] == "manual"
        # auto_disciplinary > fotmob
        assert merged.loc["Def_Amm5", "stato_infermeria"] == STATO_SQUALIFICATO
        assert merged.loc["Def_Amm5", "fonte"] == "auto_disciplinary"
        # fotmob conservato per il resto
        assert merged.loc["Mid_Diff9", "stato_infermeria"] == STATO_INFORTUNIO_BREVE
        assert merged.loc["Mid_Diff9", "fonte"] == "fotmob"


class TestPenaltyTakersAndAntiDoubleCounting:
    def test_infer_penalties_and_anti_double_count_adjustment(self, tmp_path: Path) -> None:
        lst = _make_listone_base()
        master, _ = compute_all_metrics(
            lst,
            current_g=13,
            coaches_map_path=tmp_path / "none.csv",
            pma_path=tmp_path / "none.csv",
            infortuni_path=None,
            rigoristi_path=None,
            lineup_signals_path=None,
        )
        rig = infer_penalty_takers(master).set_index("Squadra")

        # Inter: Pen_HighRc ha Rc=3 -> 1° rigorista, Att_Red ha Rc=1 -> 2° rigorista
        assert rig.loc["Inter", "rigorista_1"] == "Pen_HighRc"
        assert rig.loc["Inter", "rigorista_2"] == "Att_Red"
        # Milan: 0 rigori calciati -> Att_ZeroRc_Star (top attaccante) 1° rigorista
        assert rig.loc["Milan", "rigorista_1"] == "Att_ZeroRc_Star"

        # Anti-doppio conteggio:
        # - Pen_HighRc: Rc=3, PV=10 -> obs_rate=0.30 >= 0.14 -> penalty_xfm_adj == 0.0
        # - Att_ZeroRc_Star: Rc=0, PV=12 -> obs_rate=0.0 -> penalty_xfm_adj == 0.28 (> 0)
        adj = compute_penalty_adjustments(master, rig.reset_index())
        adj_by_nm = adj.set_index(master["Nome"])
        assert float(adj_by_nm.loc["Pen_HighRc", "penalty_xfm_adj"]) == pytest.approx(0.0, abs=1e-6)
        assert float(adj_by_nm.loc["Att_ZeroRc_Star", "penalty_xfm_adj"]) == pytest.approx(0.28, abs=1e-4)
        assert adj_by_nm.loc["Att_ZeroRc_Star", "rigorista_badge"] == "🎯 1°"

        # Verifica che il ricalcolo manuale non sommi mai due volte penalty_xfm_adj
        xfm_before = float(master.set_index("Nome").loc["Att_ZeroRc_Star", "xFM"])
        recomp = recompute_metrics_after_penalty_update(master, rig.reset_index(), current_g=13)
        xfm_after = float(recomp.set_index("Nome").loc["Att_ZeroRc_Star", "xFM"])
        assert xfm_after == pytest.approx(xfm_before, abs=1e-3)

        # Manual override vince su auto-inferenza
        rig_csv = tmp_path / "rigoristi.csv"
        save_manual_penalty_override("Milan", "Att_Milan_2", "Att_ZeroRc_Star", csv_path=rig_csv)
        merged_rig = merge_penalty_takers_with_manual(rig.reset_index(), existing_csv_path=rig_csv).set_index("Squadra")
        assert merged_rig.loc["Milan", "rigorista_1"] == "Att_Milan_2"
        assert merged_rig.loc["Milan", "fonte"] == "manual"


class TestSmartProbabiliAndHierarchy:
    def test_recent_rising_starter_beats_falling_starter_same_pv(self, tmp_path: Path) -> None:
        lst = _make_listone_base()
        # Mid_Rising (PV=6) gioca le ultime 4 giornate (G10, G11, G12, G13)
        # Mid_Falling (PV=6) ha giocato solo G09 (assente G10..G13)
        voti_rows = [
            {"G": 9, "Id": 10, "Nome": "Mid_Falling", "ha_voto": True, "Voto": 6.5, "Fantavoto": 6.5},
            {"G": 10, "Id": 9, "Nome": "Mid_Rising", "ha_voto": True, "Voto": 6.5, "Fantavoto": 6.5},
            {"G": 11, "Id": 9, "Nome": "Mid_Rising", "ha_voto": True, "Voto": 6.5, "Fantavoto": 6.5},
            {"G": 12, "Id": 9, "Nome": "Mid_Rising", "ha_voto": True, "Voto": 6.5, "Fantavoto": 6.5},
            {"G": 13, "Id": 9, "Nome": "Mid_Rising", "ha_voto": True, "Voto": 6.5, "Fantavoto": 6.5},
        ]
        voti_df = pd.DataFrame(voti_rows)

        prob = compute_smart_probabili(
            lst,
            voti_giornate_df=voti_df,
            current_g=13,
            lineup_signals_path=None,
        ).set_index(lst["Nome"])

        assert float(prob.loc["Mid_Rising", "p_voto_auto"]) > float(prob.loc["Mid_Falling", "p_voto_auto"]) + 0.35
        assert prob.loc["Mid_Rising", "trend_titolarita"] == TREND_UP
        assert prob.loc["Mid_Falling", "trend_titolarita"] == TREND_DOWN

        # Segnale FotMob XI sposta ulteriormente la stima
        xi_df = pd.DataFrame(
            [
                {"Nome": "Mid_Rising", "Squadra": "Milan", "fotmob_xi_status": XI_STARTER, "lineup_type": "predicted", "fonte": "fotmob"},
                {"Nome": "Mid_Falling", "Squadra": "Milan", "fotmob_xi_status": XI_BENCH, "lineup_type": "predicted", "fonte": "fotmob"},
            ]
        )
        prob_xi = compute_smart_probabili(
            lst,
            voti_giornate_df=voti_df,
            current_g=13,
            lineup_signals_df=xi_df,
        ).set_index(lst["Nome"])
        assert float(prob_xi.loc["Mid_Rising", "p_voto_auto"]) > float(prob.loc["Mid_Rising", "p_voto_auto"])

    def test_hierarchy_manual_over_injury_over_p_voto_auto(self, tmp_path: Path) -> None:
        df = pd.DataFrame(
            [
                {"Id": 1, "R": "A", "Nome": "P_Healthy", "Squadra": "Inter", "PV": 12, "xFM": 7.5, "Forma_grezza": 7.5, "p_voto_auto": 0.88, "stato_infermeria": STATO_DISPONIBILE, "giornate_stop": 0},
                {"Id": 2, "R": "A", "Nome": "P_Doubt", "Squadra": "Inter", "PV": 12, "xFM": 7.5, "Forma_grezza": 7.5, "p_voto_auto": 0.88, "stato_infermeria": STATO_IN_DUBBIO, "giornate_stop": 0},
                {"Id": 3, "R": "A", "Nome": "P_Out", "Squadra": "Inter", "PV": 12, "xFM": 7.5, "Forma_grezza": 7.5, "p_voto_auto": 0.88, "stato_infermeria": STATO_SQUALIFICATO, "giornate_stop": 1},
            ]
        )

        # Senza override manuale: injury > p_voto_auto
        enr = enrich_with_matchup(
            df,
            calendario_path=tmp_path / "no.csv",
            probabili_path=tmp_path / "no.json",
            current_g=13,
        ).set_index("Nome")
        assert float(enr.loc["P_Healthy", "p_voto"]) == pytest.approx(0.88)
        assert float(enr.loc["P_Doubt", "p_voto"]) <= 0.35
        assert float(enr.loc["P_Out", "p_voto"]) == 0.0

        # Con override manuale: manual > injury
        enr_man = enrich_with_matchup(
            df,
            calendario_path=tmp_path / "no.csv",
            probabili_path=tmp_path / "no.json",
            probabili_override={"P_Out": 0.75, "P_Doubt": 0.85},
            current_g=13,
        ).set_index("Nome")
        assert float(enr_man.loc["P_Out", "p_voto"]) == pytest.approx(0.75)
        assert float(enr_man.loc["P_Doubt", "p_voto"]) == pytest.approx(0.85)

    def test_parse_fotmob_match_lineup_offline(self) -> None:
        fake_match = {
            "props": {
                "pageProps": {
                    "content": {
                        "lineup": {
                            "lineupType": "lastStarting11",
                            "homeTeam": {
                                "name": "Inter",
                                "starters": [{"name": "Federico Dimarco"}],
                                "subs": [{"name": "Piotr Zieliński"}],
                            },
                            "awayTeam": {
                                "name": "Milan",
                                "starters": [{"name": "Christian Pulisic"}],
                                "subs": [],
                            },
                        }
                    }
                }
            }
        }
        recs = parse_fotmob_match_lineup(fake_match)
        assert len(recs) == 3
        assert any(r["fotmob_name"] == "Federico Dimarco" and r["fotmob_xi_status"] == XI_STARTER for r in recs)
        assert any(r["fotmob_name"] == "Piotr Zieliński" and r["fotmob_xi_status"] == XI_BENCH for r in recs)


class TestQuantitativeAdvisor:
    def test_alerts_disjoint_start_sit_and_buy_low_sell_high(self) -> None:
        df = pd.DataFrame(
            [
                # Start forti (mult >= 1.08, sani, forma alta)
                {"R": "A", "Nome": "Start_1", "Squadra": "Inter", "PV": 12, "FM": 7.0, "xFM": 8.0, "Under/Over": -1.00, "Forma": 85.0, "Overall": 90.0, "p_voto_auto": 0.90, "p_voto_recente": 0.95, "moltiplicatore_auto": 1.10, "avversario": "vs Lecce (C)", "stato_infermeria": STATO_DISPONIBILE, "giornate_stop": 0, "diffidato": True, "ammonizioni": 4, "rigorista_rank": 1, "rigorista_badge": "🎯 1°", "trend_titolarita": TREND_UP},
                {"R": "C", "Nome": "Start_2", "Squadra": "Inter", "PV": 11, "FM": 6.4, "xFM": 7.2, "Under/Over": -0.80, "Forma": 78.0, "Overall": 84.0, "p_voto_auto": 0.85, "p_voto_recente": 0.88, "moltiplicatore_auto": 1.07, "avversario": "vs Lecce (C)", "stato_infermeria": STATO_DISPONIBILE, "giornate_stop": 0, "diffidato": False, "ammonizioni": 1, "rigorista_rank": 0, "rigorista_badge": "", "trend_titolarita": "➡️ Stabile"},
                {"R": "D", "Nome": "Def_Good1", "Squadra": "Inter", "PV": 12, "FM": 6.4, "xFM": 6.5, "Under/Over": -0.10, "Forma": 72.0, "Overall": 80.0, "p_voto_auto": 0.90, "p_voto_recente": 0.90, "moltiplicatore_auto": 1.08, "avversario": "vs Lecce (C)", "stato_infermeria": STATO_DISPONIBILE, "giornate_stop": 0, "diffidato": False, "ammonizioni": 2, "rigorista_rank": 0, "rigorista_badge": "", "trend_titolarita": "➡️ Stabile"},
                # Sit / Trappole (mult <= 0.91, in dubbio, calo titolarità, overperforming)
                {"R": "A", "Nome": "Sit_Overperf", "Squadra": "Lecce", "PV": 10, "FM": 8.2, "xFM": 6.9, "Under/Over": +1.30, "Forma": 82.0, "Overall": 81.0, "p_voto_auto": 0.82, "p_voto_recente": 0.80, "moltiplicatore_auto": 0.90, "avversario": "@ Inter (T)", "stato_infermeria": STATO_DISPONIBILE, "giornate_stop": 0, "diffidato": False, "ammonizioni": 1, "rigorista_rank": 0, "rigorista_badge": "", "trend_titolarita": "➡️ Stabile"},
                {"R": "C", "Nome": "Sit_Doubt", "Squadra": "Roma", "PV": 10, "FM": 7.4, "xFM": 6.6, "Under/Over": +0.80, "Forma": 60.0, "Overall": 76.0, "p_voto_auto": 0.78, "p_voto_recente": 0.75, "moltiplicatore_auto": 0.96, "avversario": "@ Napoli (T)", "stato_infermeria": STATO_IN_DUBBIO, "giornate_stop": 0, "diffidato": False, "ammonizioni": 0, "rigorista_rank": 0, "rigorista_badge": "", "trend_titolarita": "➡️ Stabile"},
                {"R": "D", "Nome": "Sit_Falling", "Squadra": "Roma", "PV": 8, "FM": 6.3, "xFM": 6.1, "Under/Over": +0.20, "Forma": 45.0, "Overall": 72.0, "p_voto_auto": 0.45, "p_voto_recente": 0.20, "moltiplicatore_auto": 0.92, "avversario": "@ Napoli (T)", "stato_infermeria": STATO_DISPONIBILE, "giornate_stop": 0, "diffidato": False, "ammonizioni": 1, "rigorista_rank": 0, "rigorista_badge": "", "trend_titolarita": TREND_DOWN},
                # Squalificato + Rigorista in panchina
                {"R": "D", "Nome": "Def_Squal", "Squadra": "Milan", "PV": 11, "FM": 6.2, "xFM": 6.2, "Under/Over": 0.0, "Forma": 55.0, "Overall": 74.0, "p_voto_auto": 0.85, "p_voto_recente": 0.85, "moltiplicatore_auto": 1.00, "avversario": "vs Como (C)", "stato_infermeria": STATO_SQUALIFICATO, "giornate_stop": 1, "diffidato": False, "ammonizioni": 5, "rigorista_rank": 0, "rigorista_badge": "", "trend_titolarita": "➡️ Stabile"},
                {"R": "C", "Nome": "Pen_Bench", "Squadra": "Milan", "PV": 11, "FM": 6.9, "xFM": 7.1, "Under/Over": -0.20, "Forma": 65.0, "Overall": 78.0, "p_voto_auto": 0.80, "p_voto_recente": 0.80, "moltiplicatore_auto": 1.02, "avversario": "vs Como (C)", "stato_infermeria": STATO_DISPONIBILE, "giornate_stop": 0, "diffidato": False, "ammonizioni": 1, "rigorista_rank": 1, "rigorista_badge": "🎯 1°", "trend_titolarita": "➡️ Stabile"},
            ]
        )

        rosters = {
            "modificatore_difesa": True,
            "rose": {
                "Alpha FC": [{"nome": n, "costo": 10} for n in df["Nome"].tolist()],
            },
        }
        fake_lineup = {
            "titolari": [{"nome": "Start_1"}, {"nome": "Def_Good1"}],
            "panchina_ordinata": [{"nome": "Pen_Bench"}],
        }

        alerts = build_roster_alerts("Alpha FC", df, rosters, lineup_result=fake_lineup)
        cats = {a["category"] for a in alerts}
        assert "Squalifiche" in cats
        assert "In dubbio" in cats
        assert "Diffidati" in cats
        assert "Rigoristi" in cats
        assert "Modificatore Difesa" in cats  # solo 1 difensore sano con p_voto_auto >= 0.70

        starts = get_matchday_starts(df, top_n=5)
        sits = get_matchday_sits(df, top_n=5)
        assert not starts.empty and not sits.empty
        assert set(starts["Nome"]).isdisjoint(set(sits["Nome"]))
        assert "Start_1" in set(starts["Nome"])
        assert "Sit_Overperf" in set(sits["Nome"])
        assert "Sit_Doubt" in set(sits["Nome"])

        buy_low, sell_high = get_buy_low_sell_high(df, min_pv=5, top_n=5)
        assert buy_low.iloc[0]["Nome"] == "Start_1"
        assert float(buy_low.iloc[0]["Under/Over"]) < 0
        assert "Sit_Doubt" not in set(buy_low["Nome"])
        assert sell_high.iloc[0]["Nome"] == "Sit_Overperf"
        assert float(sell_high.iloc[0]["Under/Over"]) > 0
