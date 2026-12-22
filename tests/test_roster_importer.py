"""Test unitari offline per engine/roster_importer.py (import Excel, diff e backup JSON)."""

from __future__ import annotations

import io
import json
import os
import re
import time
from pathlib import Path

import openpyxl
import pandas as pd
import pytest

import engine
import engine.ingestion as ing_mod
from engine.roster_importer import (
    DEFAULT_CLASSIC_SLOTS,
    add_player_to_roster,
    apply_trade_to_rosters,
    create_empty_league,
    diff_rosters,
    get_team_untouchables,
    parse_rosters_excel,
    remove_player_from_roster,
    save_rosters_with_backup,
    set_team_untouchables,
    slugify_league_name,
    sync_newer_roster_excels,
    validate_league_rosters,
)


def _synthetic_master_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"Id": 101, "R": "P", "Nome": "Moretti", "Squadra": "Inter"},
            {"Id": 102, "R": "D", "Nome": "Conti", "Squadra": "Milan"},
            {"Id": 103, "R": "C", "Nome": "Rinaldi", "Squadra": "Napoli"},
            {"Id": 104, "R": "A", "Nome": "Esposito", "Squadra": "Roma"},
            {"Id": 105, "R": "P", "Nome": "Marchetti", "Squadra": "Juventus"},
            {"Id": 106, "R": "D", "Nome": "Fontana", "Squadra": "Atalanta"},
            {"Id": 107, "R": "C", "Nome": "Santoro", "Squadra": "Lazio"},
            {"Id": 108, "R": "A", "Nome": "Lombardi", "Squadra": "Fiorentina"},
            {"Id": 109, "R": "C", "Nome": "Barbieri", "Squadra": "Bologna"},
        ]
    )


def _build_horizontal_excel_bytes() -> io.BytesIO:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "ROSE"
    ws.append(["Alpha FC", "costo", None, "Beta FC", "costo", None, "Empty Club", "costo"])
    ws.append(["Moretti", 25, None, "Marchetti", 20, None, "totale", 0])
    ws.append(["Conti", 18, None, "Fontana", 15, None, None, None])
    ws.append(["Rinaldi", 42, None, "Santoro", 38, None, None, None])
    ws.append(["Esposito", 120, None, "Lombardi", 110, None, None, None])
    ws.append(["totale", 205, None, "totale", 183, None, None, None])
    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf


def _build_vertical_excel_bytes() -> io.BytesIO:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Rose Lega"
    # Blocco 1: Alpha FC con crediti residui espliciti
    ws.append(["Alpha FC"])
    ws.append(["Crediti residui: 75"])
    ws.append(["Ruolo", "Calciatore", "Squadra", "Qt.A", "Costo"])
    ws.append(["P", "Moretti", "Inter", 16, 25])
    ws.append(["D", "Conti", "Milan", 12, 18])
    ws.append(["C", "rinaldi", "Napoli", 24, 42])  # lowercase -> normalizzato su master_df
    ws.append(["A", "Esposito", "Roma", 34, 120])
    ws.append([])
    # Blocco 2: Beta FC con crediti residui espliciti su due celle
    ws.append(["Beta FC", "Crediti residui: 112"])
    ws.append(["Ruolo", "Calciatore", "Squadra", "Qt.A", "Costo"])
    ws.append(["P", "Marchetti", "Juventus", 14, 20])
    ws.append(["D", "Fontana", "Atalanta", 11, 15])
    ws.append(["C", "Santoro", "Lazio", 20, 38])
    ws.append(["A", "Lombardi", "Fiorentina", 31, 110])
    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf


class TestRosterImporter:
    def test_parse_rosters_excel_horizontal_and_vertical_bytesio(self) -> None:
        master = _synthetic_master_df()

        # 1. Formato orizzontale ROSE (da BytesIO)
        horiz_buf = _build_horizontal_excel_bytes()
        parsed_h = parse_rosters_excel(horiz_buf, master_df=master, budget_asta=500)
        assert list(parsed_h["rose"].keys()) == ["Alpha FC", "Beta FC"]
        assert parsed_h["squadra_utente"] == "Alpha FC"
        assert len(parsed_h["rose"]["Alpha FC"]) == 4
        assert parsed_h["rose"]["Alpha FC"][0] == {
            "nome": "Moretti",
            "costo": 25,
            "id_fantacalcio": 101,
            "ruolo": "P",
            "squadra_serie_a": "Inter",
        }
        assert parsed_h["crediti_residui"]["Alpha FC"] == 500 - 205
        assert parsed_h["crediti_residui"]["Beta FC"] == 500 - 183

        # 2. Formato verticale Ruolo / Calciatore / Squadra / Qt.A / Costo + Crediti residui
        vert_buf = _build_vertical_excel_bytes()
        parsed_v = parse_rosters_excel(vert_buf, master_df=master, budget_asta=500)
        assert list(parsed_v["rose"].keys()) == ["Alpha FC", "Beta FC"]
        alpha_names = [p["nome"] for p in parsed_v["rose"]["Alpha FC"]]
        assert "Rinaldi" in alpha_names  # normalizzato da lowercase 'rinaldi'
        assert parsed_v["crediti_residui"] == {"Alpha FC": 75, "Beta FC": 112}
        assert parsed_v["rose"]["Beta FC"][3]["ruolo"] == "A"
        assert parsed_v["rose"]["Beta FC"][3]["costo"] == 110

    def test_parse_rosters_excel_html_xls_fallback(self) -> None:
        master = _synthetic_master_df()
        html_xls = (
            "<html><body><table>"
            "<tr><th>Alpha FC</th><th>costo</th><th>Beta FC</th><th>costo</th></tr>"
            "<tr><td>Moretti</td><td>25</td><td>Marchetti</td><td>20</td></tr>"
            "<tr><td>Conti</td><td>18</td><td>Fontana</td><td>15</td></tr>"
            "<tr><td>totale</td><td>43</td><td>totale</td><td>35</td></tr>"
            "</table></body></html>"
        ).encode("utf-8")
        parsed = parse_rosters_excel(html_xls, master_df=master)
        assert set(parsed["rose"].keys()) == {"Alpha FC", "Beta FC"}
        assert parsed["rose"]["Alpha FC"][0]["id_fantacalcio"] == 101

    def test_diff_rosters_trade_free_agent_and_credits(self) -> None:
        old_rosters = {
            "nome_lega": "Demo League",
            "budget_asta": 500,
            "modificatore_difesa": True,
            "squadra_utente": "Alpha FC",
            "crediti_residui": {"Alpha FC": 40, "Beta FC": 25},
            "rose": {
                "Alpha FC": [
                    {"nome": "Moretti", "costo": 25, "ruolo": "P"},
                    {"nome": "Rinaldi", "costo": 42, "ruolo": "C"},
                ],
                "Beta FC": [
                    {"nome": "Marchetti", "costo": 20, "ruolo": "P"},
                    {"nome": "Santoro", "costo": 38, "ruolo": "C"},
                ],
            },
        }
        new_rosters = {
            "nome_lega": "Demo League",
            "budget_asta": 500,
            "modificatore_difesa": True,
            "squadra_utente": "Alpha FC",
            "crediti_residui": {"Alpha FC": 25, "Beta FC": 40},
            "rose": {
                "Alpha FC": [
                    {"nome": "Moretti", "costo": 25, "ruolo": "P"},
                    {"nome": "Santoro", "costo": 38, "ruolo": "C"},
                    {"nome": "Barbieri", "costo": 5, "ruolo": "C"},
                ],
                "Beta FC": [
                    {"nome": "Marchetti", "costo": 20, "ruolo": "P"},
                    {"nome": "Rinaldi", "costo": 42, "ruolo": "C"},
                ],
            },
        }

        diff = diff_rosters(old_rosters, new_rosters)
        transfers = {(t["player"], t["from_team"], t["to_team"]) for t in diff["transfers"]}
        assert ("Rinaldi", "Alpha FC", "Beta FC") in transfers
        assert ("Santoro", "Beta FC", "Alpha FC") in transfers
        assert diff["credit_changes"]["Alpha FC"] == {"old": 40, "new": 25, "delta": -15}
        assert diff["credit_changes"]["Beta FC"] == {"old": 25, "new": 40, "delta": 15}
        assert any("Barbieri" in ln for ln in diff["summary_lines"])
        assert diff["total_changes"] >= 5

    def test_save_rosters_with_backup_and_sync_newer_excel(self, tmp_path: Path) -> None:
        target = tmp_path / "rosters.json"
        v1 = {
            "nome_lega": "Test League",
            "budget_asta": 500,
            "modificatore_difesa": True,
            "squadra_utente": "Alpha FC",
            "crediti_residui": {"Alpha FC": 100},
            "rose": {"Alpha FC": [{"nome": "Moretti", "costo": 25}]},
        }
        v2 = {
            "nome_lega": "Test League",
            "budget_asta": 500,
            "modificatore_difesa": True,
            "squadra_utente": "Alpha FC",
            "crediti_residui": {"Alpha FC": 90},
            "rose": {"Alpha FC": [{"nome": "Moretti", "costo": 35}]},
        }

        saved1, bak1 = save_rosters_with_backup(v1, target)
        assert saved1 == target and bak1 is None
        assert json.loads(target.read_text(encoding="utf-8")) == v1

        saved2, bak2 = save_rosters_with_backup(v2, target)
        assert saved2 == target and bak2 == tmp_path / "rosters.json.bak"
        assert bak2.exists()
        assert json.loads(bak2.read_text(encoding="utf-8")) == v1
        assert json.loads(target.read_text(encoding="utf-8")) == v2

        # Verifica auto-sync quando un .xlsx in rosters_dir è più recente del .json
        rosters_dir = tmp_path / "rosters_sync"
        rosters_dir.mkdir()
        json_p = rosters_dir / "demo_league.json"
        json_p.write_text(json.dumps(v1), encoding="utf-8")

        xls_p = rosters_dir / "demo_league.xlsx"
        xls_p.write_bytes(_build_horizontal_excel_bytes().getvalue())
        old_ts = xls_p.stat().st_mtime - 60.0
        os.utime(json_p, (old_ts, old_ts))

        updates = sync_newer_roster_excels(rosters_dir=rosters_dir, master_df=_synthetic_master_df())
        assert len(updates) == 1
        assert updates[0]["target"] == json_p
        assert updates[0]["backup"] == rosters_dir / "demo_league.json.bak"
        reloaded = json.loads(json_p.read_text(encoding="utf-8"))
        assert set(reloaded["rose"].keys()) == {"Alpha FC", "Beta FC"}
        assert reloaded["nome_lega"] == "Test League"

    def test_weekly_sync_does_not_overwrite_newer_json(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Regression test: un vecchio Excel (t0) non deve mai sovrascrivere un JSON più recente (t1 > t0)."""
        rosters_dir = tmp_path / "rosters"
        rosters_dir.mkdir()

        # 1. Vecchio Excel iniziale (Alpha FC ha Rinaldi, Beta FC ha Santoro) a t0
        old_xls = rosters_dir / "league.xlsx"
        old_xls.write_bytes(_build_horizontal_excel_bytes().getvalue())
        t0 = time.time() - 300.0
        os.utime(old_xls, (t0, t0))

        # 2. JSON aggiornato successivamente (t1 > t0) dopo uno scambio Rinaldi <-> Santoro
        updated_json_payload = {
            "nome_lega": "Demo League",
            "budget_asta": 500,
            "modificatore_difesa": True,
            "squadra_utente": "Alpha FC",
            "source_updated_at": round(time.time(), 3),
            "crediti_residui": {"Alpha FC": 299, "Beta FC": 313},
            "rose": {
                "Alpha FC": [
                    {"nome": "Moretti", "costo": 25, "id_fantacalcio": 101, "ruolo": "P", "squadra_serie_a": "Inter"},
                    {"nome": "Conti", "costo": 18, "id_fantacalcio": 102, "ruolo": "D", "squadra_serie_a": "Milan"},
                    {"nome": "Santoro", "costo": 38, "id_fantacalcio": 107, "ruolo": "C", "squadra_serie_a": "Lazio"},
                    {"nome": "Esposito", "costo": 120, "id_fantacalcio": 104, "ruolo": "A", "squadra_serie_a": "Roma"},
                ],
                "Beta FC": [
                    {"nome": "Marchetti", "costo": 20, "id_fantacalcio": 105, "ruolo": "P", "squadra_serie_a": "Juventus"},
                    {"nome": "Fontana", "costo": 15, "id_fantacalcio": 106, "ruolo": "D", "squadra_serie_a": "Atalanta"},
                    {"nome": "Rinaldi", "costo": 42, "id_fantacalcio": 103, "ruolo": "C", "squadra_serie_a": "Napoli"},
                    {"nome": "Lombardi", "costo": 110, "id_fantacalcio": 108, "ruolo": "A", "squadra_serie_a": "Fiorentina"},
                ],
            },
        }
        target_json = rosters_dir / "league.json"
        save_rosters_with_backup(updated_json_payload, target_json)

        # 3. sync_newer_roster_excels() NON deve sovrascrivere target_json
        updates = sync_newer_roster_excels(rosters_dir=rosters_dir, master_df=_synthetic_master_df())
        assert updates == []
        after = json.loads(target_json.read_text(encoding="utf-8"))
        alpha_names = [p["nome"] for p in after["rose"]["Alpha FC"]]
        beta_names = [p["nome"] for p in after["rose"]["Beta FC"]]
        assert "Santoro" in alpha_names and "Rinaldi" not in alpha_names
        assert "Rinaldi" in beta_names and "Santoro" not in beta_names

        # 4. Anche run_ingestion() non deve sovrascrivere DEFAULT_ROSTER_JSON_PATH con un vecchio DEFAULT_ROSE_PATH
        raw_old_xls = tmp_path / "rose_lega.xlsx"
        raw_old_xls.write_bytes(_build_horizontal_excel_bytes().getvalue())
        os.utime(raw_old_xls, (t0, t0))

        monkeypatch.setattr(ing_mod, "DEFAULT_ROSTER_JSON_PATH", target_json)
        monkeypatch.setattr(ing_mod, "DEFAULT_ROSE_PATH", raw_old_xls)
        monkeypatch.setattr(ing_mod, "load_listone", lambda: _synthetic_master_df().assign(Pv=10, Mv=6.2, Fm=6.5))
        monkeypatch.setattr(ing_mod, "load_storico", lambda: pd.DataFrame())
        monkeypatch.setattr(ing_mod, "load_voti_giornate", lambda: pd.DataFrame())
        monkeypatch.setattr(ing_mod, "load_advanced_stats", lambda **kw: (pd.DataFrame(), "fallback"))
        monkeypatch.setattr(ing_mod, "merge_understat_stats", lambda df, adv, **kw: (df.assign(understat_id=None), {}))

        res_ing = ing_mod.run_ingestion(verbose=False)
        after_ing = json.loads(target_json.read_text(encoding="utf-8"))
        assert [p["nome"] for p in after_ing["rose"]["Alpha FC"]] == alpha_names
        assert [p["nome"] for p in res_ing["rosters"]["rose"]["Alpha FC"]] == alpha_names

    def test_slugify_league_name(self) -> None:
        assert slugify_league_name("Lega Amici 2026") == "lega_amici_2026"
        assert slugify_league_name("  Città & Amici — Serie A!  ") == "citta_amici_serie_a"
        assert slugify_league_name("___") == "nuova_lega"
        assert slugify_league_name("") == "nuova_lega"
        for sample in ("Lega Amici 2026", "Top-10 / Gold", "èàìòù", ""):
            slug = slugify_league_name(sample)
            assert re.fullmatch(r"^[a-z0-9_]+$", slug) is not None

    def test_create_empty_league_and_exports(self) -> None:
        # Verifica esportazioni pubbliche da engine/__init__.py
        for sym in (
            "DEFAULT_CLASSIC_SLOTS",
            "slugify_league_name",
            "create_empty_league",
            "add_player_to_roster",
            "remove_player_from_roster",
            "validate_league_rosters",
        ):
            assert hasattr(engine, sym)

        league = create_empty_league(
            league_name="Lega Amici 2026",
            team_names=["Alpha FC", "Beta FC"],
            initial_budget=500,
        )
        assert league["league_name"] == "Lega Amici 2026"
        assert league["nome_lega"] == "Lega Amici 2026"
        assert league["budget_asta"] == 500
        assert league["modificatore_difesa"] is True
        assert league["squadra_utente"] == "Alpha FC"
        assert league["crediti_residui"] == {"Alpha FC": 500, "Beta FC": 500}
        assert league["rose"] == {"Alpha FC": [], "Beta FC": []}
        assert league["source_filename"] == "manual_builder"
        assert isinstance(league["source_updated_at"], float)

        with pytest.raises(ValueError):
            create_empty_league("   ", ["Alpha FC", "Beta FC"])
        with pytest.raises(ValueError):
            create_empty_league("Lega Test", [])
        with pytest.raises(ValueError):
            create_empty_league("Lega Test", ["Alpha FC", "alpha fc"])
        with pytest.raises(ValueError):
            create_empty_league("Lega Test", ["Alpha FC", "Beta FC"], initial_budget=-10)

    def test_add_and_remove_player_with_credits(self) -> None:
        league = create_empty_league("Lega Demo", ["Alpha FC", "Beta FC"], initial_budget=100)

        # Aggiunta con detrazione crediti
        league = add_player_to_roster(
            league,
            "Alpha FC",
            "Moretti",
            "P",
            price=25,
            deduct_budget=True,
            id_fantacalcio=101,
            squadra_serie_a="Inter",
        )
        assert league["crediti_residui"]["Alpha FC"] == 75
        assert league["rose"]["Alpha FC"][0] == {
            "nome": "Moretti",
            "costo": 25,
            "id_fantacalcio": 101,
            "ruolo": "P",
            "squadra_serie_a": "Inter",
        }

        # Aggiunta senza detrazione crediti
        league = add_player_to_roster(
            league,
            "Alpha FC",
            "Conti",
            "d",
            price=18,
            deduct_budget=False,
            id_fantacalcio=102,
            squadra_serie_a="Milan",
        )
        assert league["crediti_residui"]["Alpha FC"] == 75
        assert league["rose"]["Alpha FC"][1]["ruolo"] == "D"

        # Blocco crediti negativi di default (senza mutazione parziale)
        with pytest.raises(ValueError, match="Crediti insufficienti"):
            add_player_to_roster(league, "Alpha FC", "Esposito", "A", price=90, deduct_budget=True)
        assert league["crediti_residui"]["Alpha FC"] == 75
        assert len(league["rose"]["Alpha FC"]) == 2

        # Consente crediti negativi solo se esplicitamente richiesto
        over = add_player_to_roster(
            league,
            "Alpha FC",
            "Esposito",
            "A",
            price=90,
            deduct_budget=True,
            allow_negative_budget=True,
        )
        assert over["crediti_residui"]["Alpha FC"] == -15

        # Rimozione con rimborso
        after_rem_refund = remove_player_from_roster(league, "Alpha FC", "Moretti", refund_budget=True)
        assert after_rem_refund["crediti_residui"]["Alpha FC"] == 100
        assert [p["nome"] for p in after_rem_refund["rose"]["Alpha FC"]] == ["Conti"]

        # Rimozione senza rimborso
        after_rem_no_refund = remove_player_from_roster(league, "Alpha FC", "moretti", refund_budget=False)
        assert after_rem_no_refund["crediti_residui"]["Alpha FC"] == 75
        assert [p["nome"] for p in after_rem_no_refund["rose"]["Alpha FC"]] == ["Conti"]

        # Edge cases di validazione
        with pytest.raises(ValueError):
            remove_player_from_roster(league, "Alpha FC", "Inesistente")
        with pytest.raises(ValueError):
            add_player_to_roster(league, "Gamma FC", "Rinaldi", "C", price=10)
        with pytest.raises(ValueError):
            add_player_to_roster(league, "Alpha FC", "Rinaldi", "ALL", price=10)

    def test_add_player_blocks_duplicates_across_teams(self) -> None:
        league = create_empty_league("Lega Unica", ["Alpha FC", "Beta FC"], initial_budget=500)
        league = add_player_to_roster(league, "Alpha FC", "Rinaldi", "C", price=40)

        with pytest.raises(ValueError, match="Alpha FC"):
            add_player_to_roster(league, "Beta FC", "Rinaldi", "C", price=35)
        with pytest.raises(ValueError, match="Alpha FC"):
            add_player_to_roster(league, "Beta FC", "rinaldi", "C", price=35)
        with pytest.raises(ValueError, match="Alpha FC"):
            add_player_to_roster(league, "Alpha FC", "Rinaldi", "C", price=20)

        # Dopo la rimozione da Alpha FC, il giocatore torna assegnabile a Beta FC
        league = remove_player_from_roster(league, "Alpha FC", "Rinaldi", refund_budget=True)
        league = add_player_to_roster(league, "Beta FC", "Rinaldi", "C", price=35)
        assert league["crediti_residui"]["Alpha FC"] == 500
        assert league["crediti_residui"]["Beta FC"] == 465

    def test_validate_league_rosters_and_manual_save_protected_from_sync(
        self, tmp_path: Path
    ) -> None:
        league = create_empty_league("Lega Amici 2026", ["Alpha FC", "Beta FC"], initial_budget=500)

        # Popola Alpha FC con esattamente 3P, 8D, 8C, 6A = 25 giocatori
        idx = 1
        for role, count in DEFAULT_CLASSIC_SLOTS.items():
            for n in range(count):
                league = add_player_to_roster(
                    league,
                    "Alpha FC",
                    f"Alpha_{role}_{n}",
                    role,
                    price=10,
                    id_fantacalcio=idx,
                    squadra_serie_a="Inter",
                )
                idx += 1

        # Beta FC volutamente incompleta (solo 1 portiere)
        league = add_player_to_roster(
            league,
            "Beta FC",
            "Beta_P_0",
            "P",
            price=15,
            id_fantacalcio=idx,
            squadra_serie_a="Milan",
        )

        report = validate_league_rosters(league)
        assert report["is_valid"] is True
        assert report["has_errors"] is False
        assert report["is_complete"] is False
        assert report["complete_teams"] == 1
        assert report["total_players"] == 26
        assert report["duplicates"] == []
        assert report["teams"]["Alpha FC"]["is_complete"] is True
        assert report["teams"]["Alpha FC"]["crediti_residui"] == 250
        assert report["teams"]["Beta FC"]["is_complete"] is False
        assert report["teams"]["Beta FC"]["missing_slots"] == {"P": 2, "D": 8, "C": 8, "A": 6}
        assert report["warnings"]

        # Rilevamento duplicati e crediti negativi
        corrupted = json.loads(json.dumps(league))
        corrupted["rose"]["Beta FC"].append(
            {"nome": "Alpha_P_0", "costo": 1, "id_fantacalcio": 999, "ruolo": "P", "squadra_serie_a": "Inter"}
        )
        corrupted["crediti_residui"]["Beta FC"] = -5
        bad_report = validate_league_rosters(corrupted)
        assert bad_report["is_valid"] is False
        assert bad_report["has_errors"] is True
        assert len(bad_report["duplicates"]) == 1
        assert bad_report["duplicates"][0]["player"] == "Alpha_P_0"

        # Salvataggio manuale protetto da sync_newer_roster_excels() con vecchio Excel
        rosters_dir = tmp_path / "rosters"
        rosters_dir.mkdir()
        slug = slugify_league_name(league["league_name"])
        old_xls = rosters_dir / f"{slug}.xlsx"
        old_xls.write_bytes(_build_horizontal_excel_bytes().getvalue())
        t0 = time.time() - 300.0
        os.utime(old_xls, (t0, t0))

        league["source_updated_at"] = round(time.time(), 3)
        target_json = rosters_dir / f"{slug}.json"
        saved_path, _ = save_rosters_with_backup(league, target_path=target_json)
        assert saved_path == target_json

        updates = sync_newer_roster_excels(rosters_dir=rosters_dir, master_df=_synthetic_master_df())
        assert updates == []
        reloaded = json.loads(target_json.read_text(encoding="utf-8"))
        assert reloaded["source_filename"] == "manual_builder"
        assert len(reloaded["rose"]["Alpha FC"]) == 25
        assert len(reloaded["rose"]["Beta FC"]) == 1

    def test_untouchables_helpers_and_excel_preservation(self) -> None:
        base = create_empty_league("Lega Demo", ["Alpha FC", "Beta FC"], initial_budget=500)
        assert get_team_untouchables(base, "Alpha FC") == []

        updated = set_team_untouchables(base, "Alpha FC", ["Moretti", "Conti", "moretti", " "])
        assert get_team_untouchables(updated, "Alpha FC") == ["Moretti", "Conti"]
        assert get_team_untouchables(updated, "Beta FC") == []
        # Nessuna mutazione sul dizionario originale
        assert get_team_untouchables(base, "Alpha FC") == []

        # Re-import Excel deve preservare gli intoccabili delle squadre ancora presenti
        parsed = parse_rosters_excel(
            _build_horizontal_excel_bytes(),
            master_df=_synthetic_master_df(),
            existing_rosters=updated,
        )
        assert get_team_untouchables(parsed, "Alpha FC") == ["Moretti", "Conti"]

    def test_apply_trade_to_rosters_1x1_2x2_credits_untouchables_and_iso_timestamp(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import datetime as dt

        assert hasattr(engine, "apply_trade_to_rosters")

        base = create_empty_league("Lega Scambi", ["Alpha FC", "Beta FC"], initial_budget=200)
        base = add_player_to_roster(base, "Alpha FC", "Moretti", "P", price=25, id_fantacalcio=101, squadra_serie_a="Inter")
        base = add_player_to_roster(base, "Alpha FC", "Conti", "D", price=18, id_fantacalcio=102, squadra_serie_a="Milan")
        base = add_player_to_roster(base, "Alpha FC", "Rinaldi", "C", price=42, id_fantacalcio=103, squadra_serie_a="Napoli")
        base = add_player_to_roster(base, "Alpha FC", "Esposito", "A", price=80, id_fantacalcio=104, squadra_serie_a="Roma")

        base = add_player_to_roster(base, "Beta FC", "Marchetti", "P", price=20, id_fantacalcio=105, squadra_serie_a="Juventus")
        base = add_player_to_roster(base, "Beta FC", "Fontana", "D", price=15, id_fantacalcio=106, squadra_serie_a="Atalanta")
        base = add_player_to_roster(base, "Beta FC", "Santoro", "C", price=38, id_fantacalcio=107, squadra_serie_a="Lazio")
        base = add_player_to_roster(base, "Beta FC", "Lombardi", "A", price=100, id_fantacalcio=108, squadra_serie_a="Fiorentina")

        # Crediti residui: Alpha FC = 35, Beta FC = 27
        assert base["crediti_residui"] == {"Alpha FC": 35, "Beta FC": 27}
        base = set_team_untouchables(base, "Alpha FC", ["Rinaldi", "Esposito"])
        base = set_team_untouchables(base, "Beta FC", ["Santoro", "Lombardi"])
        base_snapshot = json.dumps(base, sort_keys=True)

        # 1. Scambio 1x1 senza conguaglio: preserva metadati completi e rimuove ceduti dagli intoccabili
        tr1 = apply_trade_to_rosters(
            base,
            team_a="Alpha FC",
            players_from_a=["Rinaldi"],
            team_b="Beta FC",
            players_from_b=["Santoro"],
            credits_a_to_b=0,
        )
        # Input originale immutato
        assert json.dumps(base, sort_keys=True) == base_snapshot

        alpha_by_name = {p["nome"]: p for p in tr1["rose"]["Alpha FC"]}
        beta_by_name = {p["nome"]: p for p in tr1["rose"]["Beta FC"]}
        assert "Santoro" in alpha_by_name and "Rinaldi" not in alpha_by_name
        assert "Rinaldi" in beta_by_name and "Santoro" not in beta_by_name
        assert alpha_by_name["Santoro"] == {
            "nome": "Santoro",
            "costo": 38,
            "id_fantacalcio": 107,
            "ruolo": "C",
            "squadra_serie_a": "Lazio",
        }
        assert beta_by_name["Rinaldi"] == {
            "nome": "Rinaldi",
            "costo": 42,
            "id_fantacalcio": 103,
            "ruolo": "C",
            "squadra_serie_a": "Napoli",
        }
        assert tr1["crediti_residui"] == {"Alpha FC": 35, "Beta FC": 27}
        assert get_team_untouchables(tr1, "Alpha FC") == ["Esposito"]
        assert get_team_untouchables(tr1, "Beta FC") == ["Lombardi"]

        # source_updated_at è stringa ISO valida
        assert isinstance(tr1["source_updated_at"], str)
        parsed_ts = dt.datetime.fromisoformat(tr1["source_updated_at"])
        assert parsed_ts.tzinfo is not None

        # 2. Scambio 2x2 con conguaglio positivo (Alpha versa 20 cr a Beta)
        tr2_pos = apply_trade_to_rosters(
            base,
            team_a="Alpha FC",
            players_from_a=["Conti", "Rinaldi"],
            team_b="Beta FC",
            players_from_b=["Fontana", "Santoro"],
            credits_a_to_b=20,
        )
        assert tr2_pos["crediti_residui"] == {"Alpha FC": 15, "Beta FC": 47}
        assert {"Fontana", "Santoro"}.issubset({p["nome"] for p in tr2_pos["rose"]["Alpha FC"]})
        assert {"Conti", "Rinaldi"}.issubset({p["nome"] for p in tr2_pos["rose"]["Beta FC"]})

        # 3. Scambio 2x2 con conguaglio negativo (Beta versa 15 cr a Alpha)
        tr2_neg = apply_trade_to_rosters(
            base,
            team_a="Alpha FC",
            players_from_a=["Conti", "Esposito"],
            team_b="Beta FC",
            players_from_b=["Fontana", "Lombardi"],
            credits_a_to_b=-15,
        )
        assert tr2_neg["crediti_residui"] == {"Alpha FC": 50, "Beta FC": 12}

        # 4. Protezione anti-sovrascrittura in sync_newer_roster_excels e run_ingestion con timestamp ISO
        rosters_dir = tmp_path / "rosters_iso"
        rosters_dir.mkdir()
        old_xls = rosters_dir / "league.xlsx"
        old_xls.write_bytes(_build_horizontal_excel_bytes().getvalue())
        t0 = time.time() - 300.0
        os.utime(old_xls, (t0, t0))

        target_json = rosters_dir / "league.json"
        save_rosters_with_backup(tr1, target_json)
        assert sync_newer_roster_excels(rosters_dir=rosters_dir, master_df=_synthetic_master_df()) == []

        raw_old_xls = tmp_path / "rose_lega.xlsx"
        raw_old_xls.write_bytes(_build_horizontal_excel_bytes().getvalue())
        os.utime(raw_old_xls, (t0, t0))
        monkeypatch.setattr(ing_mod, "DEFAULT_ROSTER_JSON_PATH", target_json)
        monkeypatch.setattr(ing_mod, "DEFAULT_ROSE_PATH", raw_old_xls)
        monkeypatch.setattr(ing_mod, "load_listone", lambda: _synthetic_master_df().assign(Pv=10, Mv=6.2, Fm=6.5))
        monkeypatch.setattr(ing_mod, "load_storico", lambda: pd.DataFrame())
        monkeypatch.setattr(ing_mod, "load_voti_giornate", lambda: pd.DataFrame())
        monkeypatch.setattr(ing_mod, "load_advanced_stats", lambda **kw: (pd.DataFrame(), "fallback"))
        monkeypatch.setattr(ing_mod, "merge_understat_stats", lambda df, adv, **kw: (df.assign(understat_id=None), {}))
        res_ing = ing_mod.run_ingestion(verbose=False)
        assert "Santoro" in [p["nome"] for p in res_ing["rosters"]["rose"]["Alpha FC"]]

    def test_apply_trade_to_rosters_validation_errors_no_partial_mutation(self) -> None:
        base = create_empty_league("Lega Errori", ["Alpha FC", "Beta FC"], initial_budget=100)
        base = add_player_to_roster(base, "Alpha FC", "Rinaldi", "C", price=60, id_fantacalcio=103, squadra_serie_a="Napoli")
        base = add_player_to_roster(base, "Alpha FC", "Esposito", "A", price=30, id_fantacalcio=104, squadra_serie_a="Roma")
        base = add_player_to_roster(base, "Beta FC", "Santoro", "C", price=80, id_fantacalcio=107, squadra_serie_a="Lazio")
        # Alpha residui = 10, Beta residui = 20
        before = json.dumps(base, sort_keys=True)

        # Squadra inesistente
        with pytest.raises(ValueError, match="non trovata"):
            apply_trade_to_rosters(base, "Gamma FC", ["Rinaldi"], "Beta FC", ["Santoro"])
        # Stessa squadra
        with pytest.raises(ValueError, match="diverse"):
            apply_trade_to_rosters(base, "Alpha FC", ["Rinaldi"], "Alpha FC", ["Esposito"])
        # Lista vuota
        with pytest.raises(ValueError, match="almeno un giocatore"):
            apply_trade_to_rosters(base, "Alpha FC", [], "Beta FC", ["Santoro"])
        # Duplicati nella lista
        with pytest.raises(ValueError, match="duplicato"):
            apply_trade_to_rosters(base, "Alpha FC", ["Rinaldi", "rinaldi"], "Beta FC", ["Santoro"])
        # Giocatore mancante nella squadra cedente
        with pytest.raises(ValueError, match="non trovato"):
            apply_trade_to_rosters(base, "Alpha FC", ["Inesistente"], "Beta FC", ["Santoro"])
        # Crediti insufficienti per Alpha (credits_a_to_b = +15 > 10)
        with pytest.raises(ValueError, match="Crediti insufficienti"):
            apply_trade_to_rosters(base, "Alpha FC", ["Rinaldi"], "Beta FC", ["Santoro"], credits_a_to_b=15)
        # Crediti insufficienti per Beta (credits_a_to_b = -25 -> Beta paga 25 > 20)
        with pytest.raises(ValueError, match="Crediti insufficienti"):
            apply_trade_to_rosters(base, "Alpha FC", ["Rinaldi"], "Beta FC", ["Santoro"], credits_a_to_b=-25)

        # Nessuna mutazione parziale su base
        assert json.dumps(base, sort_keys=True) == before
