"""Test unitari offline per engine/roster_importer.py (import Excel, diff e backup JSON)."""

from __future__ import annotations

import io
import json
import os
import time
from pathlib import Path

import openpyxl
import pandas as pd
import pytest

import engine.ingestion as ing_mod
from engine.roster_importer import (
    diff_rosters,
    parse_rosters_excel,
    save_rosters_with_backup,
    sync_newer_roster_excels,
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
