"""Test offline del modulo Infermeria & Squalificati e sua propagazione nei motori."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd
import pytest

from engine.injuries import (
    INFORTUNI_COLS,
    STATO_DISPONIBILE,
    STATO_IN_DUBBIO,
    STATO_INFORTUNIO_BREVE,
    STATO_LUNGO_STOP,
    STATO_SQUALIFICATO,
    STATO_STAGIONE_FINITA,
    classify_fotmob_unavailability,
    fetch_fotmob_injuries,
    format_injury_badge,
    load_injuries,
    match_injuries_to_listone,
    merge_injuries_with_manual,
    parse_fotmob_team_unavailable,
    save_manual_injury_override,
)
from engine.matchup import enrich_with_matchup
from engine.metrics import compute_all_metrics, recompute_metrics_after_injury_update
from engine.repair_auction import VERDICT_CUT, VERDICT_EVAL, compute_repair_prices, recommend_cuts
from engine.trade_engine import find_acceptable_trades


def _build_synthetic_league_listone() -> pd.DataFrame:
    """Crea un listone sintetico multi-ruolo (P/D/C/A) realistico per test deterministici."""
    rows: list[dict[str, object]] = []
    pid = 1
    specs = [
        ("P", 10, 6.20, 5.10, 12),
        ("D", 28, 6.15, 6.25, 11),
        ("C", 28, 6.20, 6.75, 14),
        ("A", 24, 6.25, 7.35, 18),
    ]
    clubs = ["Inter", "Milan", "Juventus", "Napoli", "Roma", "Lazio", "Atalanta", "Bologna"]
    for role, count, base_mv, base_fm, base_qta in specs:
        for i in range(count):
            quality = 1.0 - (i / max(count - 1, 1))
            pv = 12 if i < int(count * 0.75) else 5
            mv = round(base_mv + 0.55 * (quality - 0.5), 2)
            fm = round(base_fm + 1.80 * (quality - 0.5), 2)
            rows.append(
                {
                    "Id": pid,
                    "R": role,
                    "Rm": role,
                    "Nome": f"Player_{role}_{i+1:02d}",
                    "Squadra": clubs[i % len(clubs)],
                    "Pv": pv,
                    "Mv": mv,
                    "Fm": fm,
                    "Gf": max(0, int(round((fm - mv) * 3))) if role != "P" else 0,
                    "Gs": max(0, int(round((mv - fm) * pv))) if role == "P" else 0,
                    "Rp": 0,
                    "Rc": 0,
                    "R+": 0,
                    "R-": 0,
                    "Ass": 1 if role in ("C", "A") and i < 10 else 0,
                    "Amm": 2,
                    "Esp": 0,
                    "Au": 0,
                    "Qt.A": max(1, int(round(base_qta * (0.4 + quality)))),
                    "Qt.I": max(1, int(round(base_qta * (0.4 + quality)))),
                }
            )
            pid += 1
    return pd.DataFrame(rows)


def _build_two_team_rosters(master_df: pd.DataFrame) -> dict[str, object]:
    """Costruisce 2 rose Classic complete (3P, 8D, 8C, 6A) lasciando svincolati per ruolo."""
    rose: dict[str, list[dict[str, object]]] = {"Team_Alpha": [], "Team_Beta": []}
    quotas = {"P": 3, "D": 8, "C": 8, "A": 6}
    for role, q in quotas.items():
        sub = master_df[master_df["R"] == role].reset_index(drop=True)
        for idx in range(q):
            p_a = sub.iloc[2 * idx]
            p_b = sub.iloc[2 * idx + 1]
            rose["Team_Alpha"].append({"nome": str(p_a["Nome"]), "costo": 10})
            rose["Team_Beta"].append({"nome": str(p_b["Nome"]), "costo": 10})
    return {
        "nome_lega": "Test League",
        "budget_asta": 500,
        "modificatore_difesa": True,
        "squadra_utente": "Team_Alpha",
        "rose": rose,
    }


class TestInjuriesParserAndManualPriority:
    def test_classify_fotmob_unavailability_variants(self) -> None:
        ref = dt.date(2026, 12, 2)

        st_s, g_s, _, _ = classify_fotmob_unavailability("suspension", "", "", current_round=13, reference_date=ref)
        assert st_s == STATO_SQUALIFICATO
        assert g_s == 1

        st_d, g_d, _, _ = classify_fotmob_unavailability("injury", "Doubtful", "", current_round=13, reference_date=ref)
        assert st_d == STATO_IN_DUBBIO
        assert g_d == 0

        st_b, g_b, _, _ = classify_fotmob_unavailability("injury", "About 1-2 weeks", "", current_round=13, reference_date=ref)
        assert st_b == STATO_INFORTUNIO_BREVE
        assert g_b == 2

        st_l, g_l, _, _ = classify_fotmob_unavailability("injury", "Late January 2027", "", current_round=13, reference_date=ref)
        assert st_l == STATO_LUNGO_STOP
        assert 5 <= g_l <= 11

        st_f, g_f, _, _ = classify_fotmob_unavailability("injury", "Out for season", "", current_round=13, reference_date=ref)
        assert st_f == STATO_STAGIONE_FINITA
        assert g_f == 25

    def test_parse_fotmob_team_payload_and_matching(self) -> None:
        fake_next_data = {
            "props": {
                "pageProps": {
                    "fallback": {
                        "team-8636": {
                            "overview": {
                                "lastLineupStats": {
                                    "unavailable": [
                                        {
                                            "name": "Hakan Çalhanoğlu",
                                            "unavailability": {"type": "injury", "expectedReturn": "Late December 2026"},
                                        },
                                        {
                                            "name": "Josep Martínez",
                                            "unavailability": {"type": "injury", "expectedReturn": "Doubtful"},
                                        },
                                    ]
                                }
                            }
                        }
                    }
                }
            }
        }
        raw = parse_fotmob_team_unavailable(
            fake_next_data,
            team_name="Inter",
            team_id=8636,
            current_round=13,
            reference_date=dt.date(2026, 12, 2),
        )
        assert len(raw) == 2

        mini_listone = pd.DataFrame(
            [
                {"Nome": "Calhanoglu", "Squadra": "Inter"},
                {"Nome": "Martinez Jo.", "Squadra": "Inter"},
            ]
        )
        matched = match_injuries_to_listone(raw, mini_listone, mapping_path=Path("/nonexistent/map.json"))
        assert set(matched["Nome"]) == {"Calhanoglu", "Martinez Jo."}

    def test_manual_override_priority_including_forced_available(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "infortuni.csv"

        # 1. Utente forza manualmente Player_A_01 a 'Disponibile' e Player_C_01 a 'Lungo stop' (9g)
        save_manual_injury_override(
            nome="Player_A_01",
            squadra="Inter",
            stato_infermeria=STATO_DISPONIBILE,
            giornate_stop=0,
            motivo="Rientrato in gruppo",
            csv_path=csv_path,
        )
        save_manual_injury_override(
            nome="Player_C_01",
            squadra="Milan",
            stato_infermeria=STATO_LUNGO_STOP,
            giornate_stop=9,
            motivo="Lesione muscolare",
            csv_path=csv_path,
        )

        # 2. FotMob riporta Player_A_01 come infortunato (4g), Player_C_01 come breve (1g), e Player_D_01 squalificato (1g)
        fotmob_df = pd.DataFrame(
            [
                {
                    "Nome": "Player_A_01",
                    "Squadra": "Inter",
                    "stato_infermeria": STATO_INFORTUNIO_BREVE,
                    "giornate_stop": 4,
                    "rientro_stimato": "2027-01-05",
                    "motivo": "Infortunio (FotMob)",
                    "fonte": "fotmob",
                },
                {
                    "Nome": "Player_C_01",
                    "Squadra": "Milan",
                    "stato_infermeria": STATO_INFORTUNIO_BREVE,
                    "giornate_stop": 1,
                    "rientro_stimato": "2026-12-10",
                    "motivo": "Infortunio (FotMob)",
                    "fonte": "fotmob",
                },
                {
                    "Nome": "Player_D_01",
                    "Squadra": "Roma",
                    "stato_infermeria": STATO_SQUALIFICATO,
                    "giornate_stop": 1,
                    "rientro_stimato": "G15",
                    "motivo": "Squalifica",
                    "fonte": "fotmob",
                },
            ],
            columns=list(INFORTUNI_COLS),
        )

        merged = merge_injuries_with_manual(fotmob_df, existing_csv_path=csv_path)
        by_name = merged.set_index("Nome")

        # Override manuale 'Disponibile' NON viene sovrascritto da FotMob
        assert by_name.loc["Player_A_01", "stato_infermeria"] == STATO_DISPONIBILE
        assert int(by_name.loc["Player_A_01", "giornate_stop"]) == 0
        assert by_name.loc["Player_A_01", "fonte"] == "manual"

        # Override manuale 'Lungo stop' (9g) vince su FotMob (1g)
        assert by_name.loc["Player_C_01", "stato_infermeria"] == STATO_LUNGO_STOP
        assert int(by_name.loc["Player_C_01", "giornate_stop"]) == 9
        assert by_name.loc["Player_C_01", "fonte"] == "manual"

        # Giocatore non in override arriva da FotMob
        assert by_name.loc["Player_D_01", "stato_infermeria"] == STATO_SQUALIFICATO
        assert by_name.loc["Player_D_01", "fonte"] == "fotmob"

    def test_fetch_fotmob_injuries_offline_silent_fallback(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        csv_path = tmp_path / "infortuni.csv"
        save_manual_injury_override(
            nome="Player_A_01",
            squadra="Inter",
            stato_infermeria=STATO_SQUALIFICATO,
            giornate_stop=1,
            csv_path=csv_path,
        )

        def _boom(*args, **kwargs):
            raise ConnectionError("Offline")

        monkeypatch.setattr("engine.injuries.requests.get", _boom)
        res = fetch_fotmob_injuries(
            master_df=_build_synthetic_league_listone(),
            current_round=13,
            output_path=csv_path,
        )
        assert len(res) == 1
        assert res.iloc[0]["Nome"] == "Player_A_01"
        assert load_injuries(csv_path).iloc[0]["fonte"] == "manual"
        assert format_injury_badge(STATO_SQUALIFICATO, 1) == "🟥 Squal. (1g)"


class TestInjuryPropagationAcrossEngines:
    def test_xpv_and_pca_discount_1g_vs_10g_vs_season_out(self, tmp_path: Path) -> None:
        raw_df = _build_synthetic_league_listone()
        base_master, _ = compute_all_metrics(
            raw_df,
            current_g=13,
            coaches_map_path=tmp_path / "none.csv",
            pma_path=tmp_path / "none_pma.csv",
            infortuni_path=None,
        )
        base_a1 = base_master[base_master["Nome"] == "Player_A_01"].iloc[0]

        def _with_stop(stato: str, stop_g: int) -> pd.Series:
            inj = pd.DataFrame(
                [
                    {
                        "Nome": "Player_A_01",
                        "Squadra": str(base_a1["Squadra"]),
                        "stato_infermeria": stato,
                        "giornate_stop": stop_g,
                        "rientro_stimato": "",
                        "motivo": "Test",
                        "fonte": "manual",
                    }
                ],
                columns=list(INFORTUNI_COLS),
            )
            upd = recompute_metrics_after_injury_update(base_master, inj, current_g=13)
            return upd[upd["Nome"] == "Player_A_01"].iloc[0]

        row_1g = _with_stop(STATO_SQUALIFICATO, 1)
        row_10g = _with_stop(STATO_LUNGO_STOP, 10)
        row_out = _with_stop(STATO_STAGIONE_FINITA, 25)

        # xPV decresce monotonicamente: sano > 1g > 10g > stagione finita (== PV)
        assert base_a1["xPV"] > row_1g["xPV"] > row_10g["xPV"] > row_out["xPV"]
        assert row_out["xPV"] == pytest.approx(float(base_a1["PV"]), abs=1e-2)

        # Impatto 1g su PCA Classic è minimo; 10g e stagione finita producono un calo netto
        drop_1g = float(base_a1["PCA Classic"] - row_1g["PCA Classic"])
        drop_10g = float(base_a1["PCA Classic"] - row_10g["PCA Classic"])
        drop_out = float(base_a1["PCA Classic"] - row_out["PCA Classic"])
        assert drop_1g >= 0.0
        assert drop_10g > drop_1g * 3.0
        assert drop_out > drop_10g

    def test_matchup_p_voto_rules_and_user_override_respect(self, tmp_path: Path) -> None:
        raw_df = _build_synthetic_league_listone()
        inj = pd.DataFrame(
            [
                {
                    "Nome": "Player_A_01",
                    "Squadra": "Inter",
                    "stato_infermeria": STATO_SQUALIFICATO,
                    "giornate_stop": 1,
                    "rientro_stimato": "G15",
                    "motivo": "Diffida",
                    "fonte": "manual",
                },
                {
                    "Nome": "Player_C_01",
                    "Squadra": "Inter",
                    "stato_infermeria": STATO_IN_DUBBIO,
                    "giornate_stop": 0,
                    "rientro_stimato": "Doubtful",
                    "motivo": "Affaticamento",
                    "fonte": "fotmob",
                },
            ],
            columns=list(INFORTUNI_COLS),
        )
        master_df, _ = compute_all_metrics(
            raw_df,
            current_g=13,
            coaches_map_path=tmp_path / "none.csv",
            pma_path=tmp_path / "none_pma.csv",
            infortuni_df=inj,
        )

        # Senza override utente: squalificato -> 0.0, in dubbio -> <= 0.35
        enriched = enrich_with_matchup(
            master_df,
            calendario_path=tmp_path / "no_cal.csv",
            probabili_path=tmp_path / "no_prob.json",
            current_g=13,
        )
        by_nm = enriched.set_index("Nome")
        assert float(by_nm.loc["Player_A_01", "p_voto"]) == 0.0
        assert float(by_nm.loc["Player_C_01", "p_voto"]) <= 0.35
        assert float(by_nm.loc["Player_D_01", "p_voto"]) > 0.70

        # Con override esplicito utente in probabili_override: l'override vince
        enriched_ov = enrich_with_matchup(
            master_df,
            calendario_path=tmp_path / "no_cal.csv",
            probabili_path=tmp_path / "no_prob.json",
            probabili_override={"Player_C_01": 0.80},
            current_g=13,
        )
        assert float(enriched_ov.set_index("Nome").loc["Player_C_01", "p_voto"]) == pytest.approx(0.80)

    def test_trade_engine_excludes_long_term_injured_incoming(self, tmp_path: Path) -> None:
        raw_df = _build_synthetic_league_listone()
        base_master, _ = compute_all_metrics(
            raw_df,
            current_g=13,
            coaches_map_path=tmp_path / "none.csv",
            pma_path=tmp_path / "none_pma.csv",
            infortuni_path=None,
        )
        rosters = _build_two_team_rosters(base_master)

        # Marca TUTTI gli attaccanti di Team_Beta come lungodegenti (giornate_stop = 6)
        beta_attackers = [
            p["nome"]
            for p in rosters["rose"]["Team_Beta"]
            if str(p["nome"]).startswith("Player_A_")
        ]
        inj = pd.DataFrame(
            [
                {
                    "Nome": nm,
                    "Squadra": "Inter",
                    "stato_infermeria": STATO_LUNGO_STOP,
                    "giornate_stop": 6,
                    "rientro_stimato": "2027-01-30",
                    "motivo": "Lesione",
                    "fonte": "manual",
                }
                for nm in beta_attackers
            ],
            columns=list(INFORTUNI_COLS),
        )
        injured_master = recompute_metrics_after_injury_update(base_master, inj, current_g=13)

        trades = find_acceptable_trades(
            listone_df=injured_master,
            roster_data=rosters,
            squadra_utente="Team_Alpha",
            trade_types=("1x1", "2x2"),
            min_delta_user=-2.0,
            min_delta_opp=-2.0,
            min_perceived_equity=-0.50,
            max_perceived_equity=0.50,
            top_n=50,
            exclude_long_term_injured=True,
        )
        for tr in trades:
            for p_in in tr["ricevuti"]:
                assert int(p_in["giornate_stop"]) < 4
                assert p_in["nome"] not in beta_attackers

    def test_repair_auction_cut_boost_and_injured_target_exclusion(self, tmp_path: Path) -> None:
        raw_df = _build_synthetic_league_listone()
        base_master, _ = compute_all_metrics(
            raw_df,
            current_g=13,
            coaches_map_path=tmp_path / "none.csv",
            pma_path=tmp_path / "none_pma.csv",
            infortuni_path=None,
        )
        rosters = _build_two_team_rosters(base_master)

        # Top attaccante di Team_Alpha va in 'Stagione finita', top centrocampista 5g stop,
        # e miglior svincolato attaccante ha 8g stop
        alpha_top_a = rosters["rose"]["Team_Alpha"][-6]["nome"]  # Player_A_01
        alpha_top_c = [p["nome"] for p in rosters["rose"]["Team_Alpha"] if p["nome"].startswith("Player_C_")][0]
        taken = {p["nome"] for tm in rosters["rose"].values() for p in tm}
        fa_top_a = str(base_master[(base_master["R"] == "A") & (~base_master["Nome"].isin(taken))].iloc[0]["Nome"])

        inj = pd.DataFrame(
            [
                {
                    "Nome": alpha_top_a,
                    "Squadra": "Inter",
                    "stato_infermeria": STATO_STAGIONE_FINITA,
                    "giornate_stop": 25,
                    "rientro_stimato": "Fine stagione",
                    "motivo": "Rottura crociato",
                    "fonte": "manual",
                },
                {
                    "Nome": alpha_top_c,
                    "Squadra": "Milan",
                    "stato_infermeria": STATO_LUNGO_STOP,
                    "giornate_stop": 5,
                    "rientro_stimato": "2027-01-20",
                    "motivo": "Distorsione",
                    "fonte": "manual",
                },
                {
                    "Nome": fa_top_a,
                    "Squadra": "Napoli",
                    "stato_infermeria": STATO_LUNGO_STOP,
                    "giornate_stop": 8,
                    "rientro_stimato": "2027-02-10",
                    "motivo": "Frattura",
                    "fonte": "fotmob",
                },
            ],
            columns=list(INFORTUNI_COLS),
        )
        injured_master = recompute_metrics_after_injury_update(base_master, inj, current_g=13)

        # 1. recommend_cuts spinge il top attaccante 'Stagione finita' a Da Svincolare e il 5g almeno a Da Valutare
        cuts = recommend_cuts("Team_Alpha", injured_master, rosters, refund_rule="qta_100")
        by_nm = cuts.set_index("Nome")
        assert by_nm.loc[alpha_top_a, "verdetto"] == VERDICT_CUT
        assert float(by_nm.loc[alpha_top_a, "cut_score"]) >= 65.0
        assert "Stagione finita" in str(by_nm.loc[alpha_top_a, "motivazione"])

        assert by_nm.loc[alpha_top_c, "verdetto"] in (VERDICT_EVAL, VERDICT_CUT)
        assert float(by_nm.loc[alpha_top_c, "cut_score"]) >= 40.0

        # 2. compute_repair_prices esclude lo svincolato con 8g stop di default
        fa_all = injured_master[~injured_master["Nome"].isin(taken)].copy()
        prices_filtered = compute_repair_prices(fa_all, my_budget_totale=80.0, exclude_injured_targets=True)
        assert fa_top_a not in set(prices_filtered["Nome"])

        prices_all = compute_repair_prices(fa_all, my_budget_totale=80.0, exclude_injured_targets=False)
        assert fa_top_a in set(prices_all["Nome"])
