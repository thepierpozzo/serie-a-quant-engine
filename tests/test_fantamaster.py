"""Test unitari e di integrazione offline per il supporto nativo FantaMaster."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import openpyxl
import pandas as pd
import pytest

import app.main as app_main
import engine
from engine.ingestion import (
    CLASSIC_ROLES,
    load_listone,
    normalize_player_name_key,
    reconstruct_listone_stats_from_voti,
)
from engine.lineup_optimizer import compute_league_department_summary, optimize_weekend_lineup
from engine.metrics import compute_all_metrics
from engine.repair_auction import compute_repair_prices, get_free_agents, recommend_cuts
from engine.roster_importer import add_player_to_roster, create_empty_league
from engine.trade_engine import find_acceptable_trades


def _build_fantamaster_xlsx_bytes(
    rows: list[list[Any]],
    title: str = "Quotazioni Fantacalcio FantaMaster",
    sheet_name: str = "Tutti",
) -> io.BytesIO:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = sheet_name
    ws.append([title])
    ws.append(["Nome", "Squadra", "Ruolo", "Quotazione", "Trequartista"])
    for r in rows:
        ws.append(r)
    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf


def _build_fantacalcio_xlsx_bytes(rows: list[list[Any]]) -> io.BytesIO:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Tutti"
    ws.append(["Statistiche Fantacalcio Stagione 2026 27"])
    ws.append(
        ["Id", "R", "Rm", "Nome", "Squadra", "Pv", "Mv", "Fm", "Gf", "Gs", "Rp", "Rc", "R+", "R-", "Ass", "Amm", "Esp", "Au"]
    )
    for r in rows:
        ws.append(r)
    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf


def _synthetic_voti_giornate_df() -> pd.DataFrame:
    """Voti giornate sintetici con nomi puntati, apostrofi e omonimi cross-squadra."""
    rows = [
        # G1
        {"G": 1, "Id": 101, "R": "P", "Nome": "Moretti S.", "Squadra": "Inter", "Voto": 6.5, "Fantavoto": 5.5, "ha_voto": True, "Gf": 0, "Gs": 1, "Rp": 0, "Rs": 0, "Rf": 0, "Au": 0, "Amm": 0, "Esp": 0, "Ass": 0},
        {"G": 1, "Id": 102, "R": "D", "Nome": "Ndicka", "Squadra": "Roma", "Voto": 6.0, "Fantavoto": 5.5, "ha_voto": True, "Gf": 0, "Gs": 0, "Rp": 0, "Rs": 0, "Rf": 0, "Au": 0, "Amm": 1, "Esp": 0, "Ass": 0},
        {"G": 1, "Id": 103, "R": "C", "Nome": "Paz N.", "Squadra": "Como", "Voto": 7.0, "Fantavoto": 8.0, "ha_voto": True, "Gf": 0, "Gs": 0, "Rp": 0, "Rs": 0, "Rf": 0, "Au": 0, "Amm": 0, "Esp": 0, "Ass": 1},
        {"G": 1, "Id": 104, "R": "A", "Nome": "Martinez L.", "Squadra": "Inter", "Voto": 7.5, "Fantavoto": 10.5, "ha_voto": True, "Gf": 1, "Gs": 0, "Rp": 0, "Rs": 0, "Rf": 0, "Au": 0, "Amm": 0, "Esp": 0, "Ass": 0},
        {"G": 1, "Id": 105, "R": "C", "Nome": "Rossi A.", "Squadra": "Inter", "Voto": 6.5, "Fantavoto": 9.5, "ha_voto": True, "Gf": 1, "Gs": 0, "Rp": 0, "Rs": 0, "Rf": 0, "Au": 0, "Amm": 0, "Esp": 0, "Ass": 0},
        {"G": 1, "Id": 106, "R": "C", "Nome": "Rossi A.", "Squadra": "Milan", "Voto": 5.5, "Fantavoto": 4.5, "ha_voto": True, "Gf": 0, "Gs": 0, "Rp": 0, "Rs": 0, "Rf": 0, "Au": 0, "Amm": 0, "Esp": 1, "Ass": 0},
        # G2
        {"G": 2, "Id": 101, "R": "P", "Nome": "Moretti S.", "Squadra": "Inter", "Voto": 7.0, "Fantavoto": 10.0, "ha_voto": True, "Gf": 0, "Gs": 0, "Rp": 1, "Rs": 0, "Rf": 0, "Au": 0, "Amm": 0, "Esp": 0, "Ass": 0},
        {"G": 2, "Id": 102, "R": "D", "Nome": "Ndicka", "Squadra": "Roma", "Voto": 6.5, "Fantavoto": 6.5, "ha_voto": True, "Gf": 0, "Gs": 0, "Rp": 0, "Rs": 0, "Rf": 0, "Au": 0, "Amm": 0, "Esp": 0, "Ass": 0},
        {"G": 2, "Id": 103, "R": "C", "Nome": "Paz N.", "Squadra": "Como", "Voto": 6.5, "Fantavoto": 9.5, "ha_voto": True, "Gf": 0, "Gs": 0, "Rp": 0, "Rs": 0, "Rf": 1, "Au": 0, "Amm": 0, "Esp": 0, "Ass": 0},
        {"G": 2, "Id": 104, "R": "A", "Nome": "Martinez L.", "Squadra": "Inter", "Voto": 6.0, "Fantavoto": 3.0, "ha_voto": True, "Gf": 0, "Gs": 0, "Rp": 0, "Rs": 1, "Rf": 0, "Au": 0, "Amm": 0, "Esp": 0, "Ass": 0},
        # G3
        {"G": 3, "Id": 104, "R": "A", "Nome": "Martinez L.", "Squadra": "Inter", "Voto": 7.5, "Fantavoto": 13.5, "ha_voto": True, "Gf": 1, "Gs": 0, "Rp": 0, "Rs": 0, "Rf": 1, "Au": 0, "Amm": 0, "Esp": 0, "Ass": 0},
        # Senza voto (non deve incrementare PV)
        {"G": 3, "Id": 103, "R": "C", "Nome": "Paz N.", "Squadra": "Como", "Voto": float("nan"), "Fantavoto": float("nan"), "ha_voto": False, "Gf": 0, "Gs": 0, "Rp": 0, "Rs": 0, "Rf": 0, "Au": 0, "Amm": 0, "Esp": 0, "Ass": 0},
    ]
    return pd.DataFrame(rows)


def _build_full_fantamaster_league_rows() -> tuple[list[list[Any]], pd.DataFrame]:
    """Genera 32 giocatori FantaMaster (sufficenti per 2 squadre da 16 giocatori + svincolati)."""
    fm_rows: list[list[Any]] = []
    voti_rows: list[dict[str, Any]] = []
    specs = [
        ("P", 4, 14, "NO"),
        ("D", 10, 11, "NO"),
        ("C", 10, 18, "SI"),
        ("A", 8, 26, "NO"),
    ]
    clubs = ["Inter", "Milan", "Napoli", "Roma", "Juventus", "Atalanta", "Lazio", "Bologna"]
    pid = 500
    idx = 0
    for role, cnt, base_q, treq_flag in specs:
        for i in range(cnt):
            # Alterna nomi senza punto e con apostrofo per testare normalizzazione
            name = f"Player{role}{i} L" if i % 2 == 0 else f"O'Player{role}{i}"
            voto_name = f"Player{role}{i} L." if i % 2 == 0 else f"OPlayer{role}{i}"
            club = clubs[idx % len(clubs)]
            q_val = base_q + (cnt - i)
            fm_rows.append([name, club, role, q_val, treq_flag if (i % 3 == 0) else "NO"])
            for g in (1, 2, 3, 4):
                voto = 6.0 + (0.25 if i < cnt // 2 else -0.25)
                gf = 1 if (role == "A" and g % 2 == 0 and i < 4) else (1 if (role == "C" and g == 1 and i < 2) else 0)
                gs = 1 if (role == "P" and g % 2 == 0) else 0
                fv = voto + 3.0 * gf - 1.0 * gs
                voti_rows.append(
                    {
                        "G": g,
                        "Id": pid,
                        "R": role,
                        "Nome": voto_name,
                        "Squadra": club,
                        "Voto": voto,
                        "Fantavoto": fv,
                        "ha_voto": True,
                        "Gf": gf,
                        "Gs": gs,
                        "Rp": 0,
                        "Rs": 0,
                        "Rf": 0,
                        "Au": 0,
                        "Amm": 0,
                        "Esp": 0,
                        "Ass": 0,
                    }
                )
            pid += 1
            idx += 1
    return fm_rows, pd.DataFrame(voti_rows)


class TestFantaMasterSupport:
    def test_exports_and_name_normalization(self) -> None:
        assert hasattr(engine, "normalize_player_name_key")
        assert hasattr(engine, "reconstruct_listone_stats_from_voti")

        assert normalize_player_name_key("Martinez L.") == normalize_player_name_key("Martinez L")
        assert normalize_player_name_key("Paz N.") == normalize_player_name_key("Paz N")
        assert normalize_player_name_key("N'Dicka") == normalize_player_name_key("Ndicka")
        assert normalize_player_name_key("  De  Roon  M. ") == "de roon m"

    def test_fantamaster_detection_and_column_mapping(self, tmp_path: Path) -> None:
        rows = [
            ["Moretti S", "Inter", "P", 14, "NO"],
            ["N'Dicka", "Roma", "D", 12, "NO"],
            ["Paz N", "Como", "C", 22, "SI"],
            ["Martinez L", "Inter", "A", 36, "NO"],
            ["Rookie Z", "Bologna", "A", 5, "sì"],
            ["Mister X", "Inter", "ALL", 1, "NO"],  # Deve essere escluso
        ]
        buf = _build_fantamaster_xlsx_bytes(rows)
        df_mem = load_listone(buf)

        # Verifica anche lettura da file su disco
        xlsx_path = tmp_path / "fantamaster_listone.xlsx"
        xlsx_path.write_bytes(buf.getvalue())
        df_disk = load_listone(xlsx_path)

        for df in (df_mem, df_disk):
            assert len(df) == 5
            assert set(df["R"].unique()) == CLASSIC_ROLES
            assert (df["listone_source"] == "fantamaster").all()
            assert list(df["Qt.A"]) == [14.0, 12.0, 22.0, 36.0, 5.0]
            assert list(df["Qt.I"]) == [14.0, 12.0, 22.0, 36.0, 5.0]
            assert df["Trequartista"].dtype == bool
            assert df.loc[df["Nome"] == "Paz N", "Trequartista"].iloc[0]
            assert df.loc[df["Nome"] == "Rookie Z", "Trequartista"].iloc[0]
            assert not df.loc[df["Nome"] == "Martinez L", "Trequartista"].iloc[0]
            assert "Pv" in df.columns and "Mv" in df.columns and "Fm" in df.columns
            assert (df["Pv"] == 0).all()
            assert bool(df.attrs.get("needs_stats_reconstruction")) is True

    def test_reconstruct_stats_from_voti_with_name_normalization(self) -> None:
        rows = [
            ["Moretti S", "Inter", "P", 14, "NO"],
            ["N'Dicka", "Roma", "D", 12, "NO"],
            ["Paz N", "Como", "C", 22, "SI"],
            ["Martinez L", "Inter", "A", 36, "NO"],
            ["Rossi A", "Inter", "C", 10, "NO"],
            ["Rossi A", "Milan", "C", 8, "NO"],
            ["Senza Presenze", "Lazio", "A", 3, "NO"],
        ]
        listone_df = load_listone(_build_fantamaster_xlsx_bytes(rows))
        voti_df = _synthetic_voti_giornate_df()

        recon = reconstruct_listone_stats_from_voti(listone_df, voti_df)
        assert bool(recon.attrs.get("needs_stats_reconstruction")) is False
        by_key = {(r["Nome"], r["Squadra"]): r for r in recon.to_dict(orient="records")}

        # Moretti S -> 2 presenze, 1 gol subito, 1 rigore parato
        m = by_key[("Moretti S", "Inter")]
        assert m["Pv"] == 2 and m["Gs"] == 1 and m["Rp"] == 1 and m["Id"] == 101
        assert m["Mv"] == pytest.approx(6.75, abs=0.01)
        assert m["Fm"] == pytest.approx(7.75, abs=0.01)

        # N'Dicka <-> Ndicka
        nd = by_key[("N'Dicka", "Roma")]
        assert nd["Pv"] == 2 and nd["Amm"] == 1 and nd["Id"] == 102

        # Paz N <-> Paz N. (riga SV non conta su PV; Rf confluisce in Gf, R+ e Rc)
        pz = by_key[("Paz N", "Como")]
        assert pz["Pv"] == 2 and pz["Ass"] == 1 and pz["Gf"] == 1 and pz["R+"] == 1 and pz["Rc"] == 1

        # Martinez L <-> Martinez L. (Gf su azione + Rf + Rs)
        mt = by_key[("Martinez L", "Inter")]
        assert mt["Pv"] == 3 and mt["Gf"] == 3 and mt["R+"] == 1 and mt["R-"] == 1 and mt["Rc"] == 2
        assert mt["Mv"] == pytest.approx(7.0, abs=0.01)
        assert mt["Fm"] == pytest.approx(9.0, abs=0.01)

        # Disambiguazione omonimi per squadra
        ri = by_key[("Rossi A", "Inter")]
        rm = by_key[("Rossi A", "Milan")]
        assert ri["Pv"] == 1 and ri["Gf"] == 1 and ri["Esp"] == 0
        assert rm["Pv"] == 1 and rm["Gf"] == 0 and rm["Esp"] == 1

        # Giocatore senza presenze -> PV = 0
        sp = by_key[("Senza Presenze", "Lazio")]
        assert sp["Pv"] == 0 and sp["Mv"] == 0.0 and sp["Fm"] == 0.0

    def test_compute_all_metrics_on_fantamaster_dataset(self) -> None:
        rows = [
            ["Moretti S", "Inter", "P", 14, "NO"],
            ["N'Dicka", "Roma", "D", 12, "NO"],
            ["Paz N", "Como", "C", 22, "SI"],
            ["Martinez L", "Inter", "A", 36, "NO"],
            ["Senza Presenze", "Lazio", "A", 3, "NO"],
        ]
        raw_fm = load_listone(_build_fantamaster_xlsx_bytes(rows))
        voti_df = _synthetic_voti_giornate_df()

        # 1. Con voti giornate -> ricostruzione automatica senza KeyError: 'PV'
        master_df, meta = compute_all_metrics(
            listone_df=raw_fm,
            storico_df=None,
            voti_giornate_df=voti_df,
            infortuni_path=None,
            rigoristi_path=None,
            lineup_signals_path=None,
        )
        assert meta["listone_source"] == "fantamaster"
        assert (master_df["listone_source"] == "fantamaster").all()
        assert "Trequartista" in master_df.columns and "Qt.A" in master_df.columns
        assert master_df.loc[master_df["Nome"] == "Martinez L", "PV"].iloc[0] == 3
        assert master_df.loc[master_df["Nome"] == "Senza Presenze", "PV"].iloc[0] == 0
        for col in ("xMV", "xFM", "xPV", "Overall", "PCA Classic"):
            assert not master_df[col].isna().any(), f"NaN inattesi nella colonna {col}"

        # 2. Senza voti giornate -> nessun KeyError: 'PV' e metriche valorizzate su prior ruolo
        master_empty, meta_empty = compute_all_metrics(
            listone_df=raw_fm,
            storico_df=None,
            voti_giornate_df=pd.DataFrame(),
            infortuni_path=None,
            rigoristi_path=None,
            lineup_signals_path=None,
        )
        assert meta_empty["listone_source"] == "fantamaster"
        assert (master_empty["PV"] == 0).all()
        assert not master_empty["xFM"].isna().any()
        assert not master_empty["Overall"].isna().any()

    def test_fantamaster_cross_tab_engines_and_ui_badge(self) -> None:
        fm_rows, voti_df = _build_full_fantamaster_league_rows()
        raw_fm = load_listone(_build_fantamaster_xlsx_bytes(fm_rows))
        master_df, meta = compute_all_metrics(
            listone_df=raw_fm,
            storico_df=None,
            voti_giornate_df=voti_df,
            infortuni_path=None,
            rigoristi_path=None,
            lineup_signals_path=None,
        )
        assert meta["listone_source"] == "fantamaster"
        assert app_main._detect_listone_source(master_df) == "fantamaster"

        # Costruisce lega sintetica Alpha FC / Beta FC tramite gli helper del compositore manuale
        league = create_empty_league("Lega FM Test", ["Alpha FC", "Beta FC"], initial_budget=500)
        quotas = {"P": 1, "D": 4, "C": 4, "A": 3}
        for role, k in quotas.items():
            pool = master_df[master_df["R"] == role].reset_index(drop=True)
            for i in range(k):
                r_a = pool.iloc[i]
                league = add_player_to_roster(
                    league, "Alpha FC", str(r_a["Nome"]), role, int(r_a["Qt.A"]),
                    id_fantacalcio=int(r_a["Id"]), squadra_serie_a=str(r_a["Squadra"]),
                )
                r_b = pool.iloc[k + i]
                league = add_player_to_roster(
                    league, "Beta FC", str(r_b["Nome"]), role, int(r_b["Qt.A"]),
                    id_fantacalcio=int(r_b["Id"]), squadra_serie_a=str(r_b["Squadra"]),
                )

        # Tab 2: riepilogo reparti
        summary = compute_league_department_summary(league, master_df, modificatore_difesa=True)
        assert set(summary["teams"].keys()) == {"Alpha FC", "Beta FC"}

        # Tab 3: ottimizzazione formazione
        alpha_names = [p["nome"] for p in league["rose"]["Alpha FC"]]
        lineup = optimize_weekend_lineup(
            player_names=alpha_names,
            listone_df=master_df,
            modificatore_difesa=True,
            run_monte_carlo=False,
        )
        assert len(lineup["titolari"]) == 11

        # Tab 4: motore scambi
        trades = find_acceptable_trades(
            listone_df=master_df,
            roster_data=league,
            squadra_utente="Alpha FC",
            modificatore_difesa=True,
            min_pv=1,
        )
        assert isinstance(trades, list)

        # Tab 5: riparazione (tagli + prezzi svincolati)
        cuts_df = recommend_cuts(team_name="Alpha FC", master_df=master_df, rosters_dict=league)
        assert not cuts_df.empty
        fa_df = get_free_agents(master_df, league)
        repair_df = compute_repair_prices(free_agents_df=fa_df, my_budget_totale=100, n_teams=2)
        assert isinstance(repair_df, pd.DataFrame) and not repair_df.empty

    def test_fantacalcio_backward_compatibility(self) -> None:
        buf = _build_fantacalcio_xlsx_bytes(
            [
                [1, "P", "Por", "GK_Alpha", "Inter", 10, 6.2, 5.4, 0, 8, 1, 0, 0, 0, 0, 0, 0, 0],
                [2, "D", "Dc", "Def_Alpha", "Milan", 10, 6.1, 6.3, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0],
                [3, "C", "C", "Mid_Alpha", "Roma", 9, 6.3, 7.0, 2, 0, 0, 0, 0, 0, 2, 1, 0, 0],
                [4, "A", "Pc", "Att_Alpha", "Napoli", 10, 6.5, 8.1, 5, 0, 0, 1, 1, 0, 1, 0, 0, 0],
            ]
        )
        df = load_listone(buf)
        assert len(df) == 4
        assert (df["listone_source"] == "fantacalcio").all()
        assert bool(df.attrs.get("needs_stats_reconstruction")) is False
        assert int(df.loc[df["Nome"] == "Att_Alpha", "Pv"].iloc[0]) == 10
        assert app_main._detect_listone_source(df) == "fantacalcio"
