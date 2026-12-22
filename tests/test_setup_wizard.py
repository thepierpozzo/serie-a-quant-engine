"""Test unitari offline per engine/setup_wizard.py (tutto su tmp_path)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import openpyxl
import pandas as pd
import pytest

from engine.setup_wizard import (
    get_setup_status,
    inspect_and_save_listone,
    inspect_and_save_roster_excel,
    inspect_and_save_voti_files,
    resolve_voti_giornata_number,
    run_weekly_pipeline_in_app,
    save_manual_quick_league,
)


def _workbook_to_bytes(wb: openpyxl.Workbook) -> bytes:
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _build_fantacalcio_stats_bytes() -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Tutti"
    ws.append(["Statistiche Serie A - Fantacalcio"])
    ws.append(["Id", "R", "Rm", "Nome", "Squadra", "Pv", "Mv", "Fm", "Gf", "Gs", "Rp", "Rc", "R+", "R-", "Ass", "Amm", "Esp", "Au"])
    rows = [
        [101, "P", "Por", "Portiere Uno", "Alpha", 10, 6.2, 5.4, 0, 8, 1, 0, 0, 0, 0, 0, 0, 0],
        [102, "P", "Por", "Portiere Due", "Beta", 10, 6.0, 5.0, 0, 10, 0, 0, 0, 0, 0, 0, 0, 0],
        [201, "D", "Dc", "Difensore Uno", "Alpha", 10, 6.3, 6.6, 1, 0, 0, 0, 0, 0, 1, 2, 0, 0],
        [202, "D", "Dd", "Difensore Due", "Beta", 9, 6.0, 6.1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0],
        [301, "C", "Cc", "Centro Uno", "Alpha", 10, 6.4, 7.2, 3, 0, 0, 0, 0, 0, 2, 1, 0, 0],
        [302, "C", "M", "Centro Due", "Beta", 8, 6.1, 6.4, 1, 0, 0, 0, 0, 0, 1, 3, 0, 0],
        [401, "A", "Pc", "Attaccante Uno", "Alpha", 10, 6.5, 8.1, 6, 0, 0, 1, 1, 0, 1, 1, 0, 0],
        [402, "A", "Pc", "Attaccante Due", "Beta", 10, 6.2, 7.4, 4, 0, 0, 0, 0, 0, 1, 0, 0, 0],
    ]
    for r in rows:
        ws.append(r)
    return _workbook_to_bytes(wb)


def _build_fantacalcio_quotazioni_bytes() -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Tutti"
    ws.append(["Quotazioni Serie A - Fantacalcio"])
    ws.append(["Id", "R", "Rm", "Nome", "Squadra", "Qt.A", "Qt.I"])
    ws.append([101, "P", "Por", "Portiere Uno", "Alpha", 12, 10])
    ws.append([401, "A", "Pc", "Attaccante Uno", "Alpha", 30, 28])
    return _workbook_to_bytes(wb)


def _build_fantamaster_bytes() -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Listone"
    ws.append(["Listone FantaMaster 2025/26"])
    ws.append(["Nome", "Squadra", "Ruolo", "Quotazione", "Trequartista"])
    ws.append(["Portiere Uno", "Alpha", "P", 12, "No"])
    ws.append(["Difensore Uno", "Alpha", "D", 14, "No"])
    ws.append(["Centro Uno", "Alpha", "C", 20, "Si"])
    ws.append(["Attaccante Uno", "Beta", "A", 32, "No"])
    return _workbook_to_bytes(wb)


def _build_voti_bytes(header_text: str, include_red_card: bool = False) -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Fantacalcio"
    ws.append([header_text])
    ws.append(["Solo su Fantacalcio"])
    ws.append(["Questo file e sintetico"])
    ws.append(["Dettaglio voti"])
    ws.append(["Alpha"])
    ws.append(["Cod.", "Ruolo", "Nome", "Voto", "Gf", "Gs", "Rp", "Rs", "Rf", "Au", "Amm", "Esp", "Ass"])
    ws.append([101, "P", "Portiere Uno", 6.5, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    ws.append([201, "D", "Difensore Uno", 6.0, 0, 0, 0, 0, 0, 0, 0, 1 if include_red_card else 0, 0])
    ws.append([301, "C", "Centro Uno", 7.0, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    ws.append([401, "A", "Attaccante Uno", 6.5, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    return _workbook_to_bytes(wb)


def _build_roster_excel_bytes() -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "ROSE"
    ws.append(["Team Alfa", "costo", None, "Team Beta", "costo"])
    ws.append(["Portiere Uno", 15, None, "Portiere Due", 12])
    ws.append(["Difensore Uno", 20, None, "Difensore Due", 18])
    ws.append(["Centro Uno", 35, None, "Centro Due", 25])
    ws.append(["Attaccante Uno", 120, None, "Attaccante Due", 95])
    return _workbook_to_bytes(wb)


class TestListoneInspection:
    def test_fantacalcio_statistiche_saved_cleanly(self, tmp_path: Path) -> None:
        raw_dir = tmp_path / "raw"
        res = inspect_and_save_listone(
            _build_fantacalcio_stats_bytes(),
            "Statistiche_2025_26.xlsx",
            raw_dir=raw_dir,
        )
        assert res["format"] == "fantacalcio_statistiche"
        assert res["needs_voti"] is False
        assert res["warning"] is None
        assert res["players_count"] == 8
        assert res["teams_count"] == 2
        assert (raw_dir / "listone_corrente.xlsx").exists()

    def test_fantamaster_flags_needs_voti(self, tmp_path: Path) -> None:
        raw_dir = tmp_path / "raw"
        res = inspect_and_save_listone(
            _build_fantamaster_bytes(),
            "Listone_FantaMaster.xlsx",
            raw_dir=raw_dir,
        )
        assert res["format"] == "fantamaster"
        assert res["needs_voti"] is True
        assert res["warning"] is not None
        assert "Voti Giornate" in res["warning"]
        assert res["players_count"] == 4

    def test_fantacalcio_quotazioni_flags_needs_voti(self, tmp_path: Path) -> None:
        raw_dir = tmp_path / "raw"
        res = inspect_and_save_listone(
            _build_fantacalcio_quotazioni_bytes(),
            "Quotazioni_Fantacalcio.xlsx",
            raw_dir=raw_dir,
        )
        assert res["format"] == "fantacalcio_quotazioni"
        assert res["needs_voti"] is True
        assert res["warning"] is not None

    def test_invalid_bytes_raise_value_error(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError):
            inspect_and_save_listone(b"non sono un file excel", "rotto.xlsx", raw_dir=tmp_path)


class TestVotiInspection:
    def test_multi_file_upload_and_skip_invalid(self, tmp_path: Path) -> None:
        raw_dir = tmp_path / "raw"
        files = [
            ("Voti_Fantacalcio_Stagione_2025_26_Giornata_1.xlsx", _build_voti_bytes("Voti 1a giornata")),
            ("foglio_senza_numero.xlsx", _build_voti_bytes("Voti 2ª giornata Serie A")),
            ("corrotto.xlsx", b"not-an-xlsx"),
        ]
        res = inspect_and_save_voti_files(files, raw_dir=raw_dir)
        assert res["saved_count"] == 2
        assert res["giornate_detected"] == [1, 2]
        assert (raw_dir / "voti_giornate" / "g01.xlsx").exists()
        assert (raw_dir / "voti_giornate" / "g02.xlsx").exists()
        assert len(res["skipped_files"]) == 1
        assert res["skipped_files"][0]["filename"] == "corrotto.xlsx"

    def test_resolve_voti_giornata_number_from_header(self) -> None:
        payload = _build_voti_bytes("Voti ufficiali Giornata 14")
        assert resolve_voti_giornata_number("export_strano.xlsx", payload) == 14
        assert resolve_voti_giornata_number("g07_test.xlsx", b"") == 7


class TestRosterAndStatus:
    def test_roster_excel_and_manual_league_save(self, tmp_path: Path) -> None:
        rosters_dir = tmp_path / "rosters"
        res = inspect_and_save_roster_excel(
            _build_roster_excel_bytes(),
            "Rose_Amici.xlsx",
            rosters_dir=rosters_dir,
            league_name="Lega Demo Test",
        )
        assert res["league_slug"] == "lega_demo_test"
        assert res["teams_count"] == 2
        assert res["players_count"] == 8
        assert res["saved_path"].exists()

        manual = save_manual_quick_league(
            league_name="Nuova Lega",
            team_names=["Team Uno", "Team Due", "Team Tre", "Team Quattro"],
            initial_budget=350,
            rosters_dir=rosters_dir,
        )
        assert manual["saved_path"].exists()
        loaded = json.loads(manual["saved_path"].read_text(encoding="utf-8"))
        assert loaded["budget_asta"] == 350
        assert len(loaded["rose"]) == 4

    def test_get_setup_status_ignores_watchlists_json(self, tmp_path: Path) -> None:
        status_empty = get_setup_status(tmp_path)
        assert status_empty["has_listone"] is False
        assert status_empty["voti_count"] == 0
        assert status_empty["rosters_count"] == 0
        assert status_empty["is_ready_for_live"] is False

        raw_dir = tmp_path / "raw"
        rosters_dir = tmp_path / "rosters"
        inspect_and_save_listone(_build_fantacalcio_stats_bytes(), "listone.xlsx", raw_dir=raw_dir)
        inspect_and_save_voti_files(
            [
                ("g01.xlsx", _build_voti_bytes("Voti 1a giornata")),
                ("g02.xlsx", _build_voti_bytes("Voti 2a giornata")),
            ],
            raw_dir=raw_dir,
        )
        inspect_and_save_roster_excel(_build_roster_excel_bytes(), "rose.xlsx", rosters_dir=rosters_dir, league_name="Lega Alpha")
        # watchlists.json non deve essere contato come file lega
        (rosters_dir / "watchlists.json").write_text('{"lists": {}}', encoding="utf-8")

        status_partial = get_setup_status(tmp_path)
        assert status_partial["has_listone"] is True
        assert status_partial["listone_source"] == "fantacalcio_statistiche"
        assert status_partial["voti_count"] == 2
        assert status_partial["voti_giornate_range"] == "G1–G2"
        assert status_partial["rosters_count"] == 1
        assert status_partial["is_ready_for_live"] is False


class TestInAppPipelineOffline:
    def test_run_weekly_pipeline_offline_on_tmp_path(self, tmp_path: Path) -> None:
        raw_dir = tmp_path / "raw"
        rosters_dir = tmp_path / "rosters"
        inspect_and_save_listone(_build_fantacalcio_stats_bytes(), "listone.xlsx", raw_dir=raw_dir)
        inspect_and_save_voti_files(
            [("g01.xlsx", _build_voti_bytes("Voti 1a giornata", include_red_card=True))],
            raw_dir=raw_dir,
        )
        inspect_and_save_roster_excel(
            _build_roster_excel_bytes(),
            "rose.xlsx",
            rosters_dir=rosters_dir,
            league_name="Lega Offline",
        )

        progress_events: list[tuple[str, int]] = []
        result = run_weekly_pipeline_in_app(
            progress_callback=lambda lbl, pct: progress_events.append((lbl, pct)),
            data_dir=tmp_path,
            offline_mode=True,
            skip_injuries=True,
            skip_lineups=True,
            skip_fixtures=True,
        )

        out_pq: Path = result["output_path"]
        assert out_pq.exists()
        assert len(result["master_df"]) == 8
        assert progress_events and progress_events[-1][1] == 100
        assert all(0 <= p <= 100 for _, p in progress_events)

        saved_df = pd.read_parquet(out_pq)
        assert "Overall" in saved_df.columns
        assert "xFM" in saved_df.columns

        final_status = get_setup_status(tmp_path)
        assert final_status["has_processed_dataset"] is True
        assert final_status["is_ready_for_live"] is True
