"""Test unitari e di integrazione per engine/ingestion.py."""

from __future__ import annotations

import json
import os
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pandas as pd
import pytest
import requests

from engine.ingestion import (
    CLASSIC_ROLES,
    DEFAULT_LISTONE_PATH,
    DEFAULT_ROSTER_JSON_PATH,
    DEFAULT_STORICO_DIR,
    DEFAULT_VOTI_DIR,
    UNDERSTAT_REQUIRED_COLS,
    _extract_fotmob_stat_urls,
    _fetch_fotmob_stats_with_source,
    fetch_fotmob_stats,
    fetch_understat_stats,
    load_advanced_stats,
    load_fbref_stats,
    load_fotmob_stats,
    load_listone,
    load_storico,
    load_voti_giornate,
    merge_understat_stats,
    parse_fotmob_stat_payloads,
    parse_rose_lega,
)


_HAS_LOCAL_LISTONE = DEFAULT_LISTONE_PATH.exists()
_HAS_LOCAL_STORICO = DEFAULT_STORICO_DIR.exists() and any(
    f.suffix == ".xlsx" and not f.name.startswith((".", "~$")) for f in DEFAULT_STORICO_DIR.glob("*.xlsx")
)
_HAS_LOCAL_VOTI = DEFAULT_VOTI_DIR.exists() and any(
    f.suffix == ".xlsx" and not f.name.startswith((".", "~$")) for f in DEFAULT_VOTI_DIR.glob("*.xlsx")
)


def _write_synthetic_listone_xlsx(path: Path, rows: list[list[Any]]) -> Path:
    """Crea un file Excel listone sintetico nel formato reale Fantacalcio.it (foglio 'Tutti')."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Tutti"
    ws.append(["Statistiche Fantacalcio Stagione 2026 27"])
    ws.append(
        ["Id", "R", "Rm", "Nome", "Squadra", "Pv", "Mv", "Fm", "Gf", "Gs", "Rp", "Rc", "R+", "R-", "Ass", "Amm", "Esp", "Au"]
    )
    for r in rows:
        ws.append(r)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    wb.close()
    return path


def _write_synthetic_voti_xlsx(path: Path, teams_blocks: dict[str, list[list[Any]]]) -> Path:
    """Crea un file Excel `gXX.xlsx` nel formato reale Fantacalcio.it (foglio 'Fantacalcio')."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Fantacalcio"
    ws.append(["Voti Ufficiali Fantacalcio - Giornata sintetica"])
    ws.append(["Solo su uso test"])
    ws.append(["Disclaimer"])
    ws.append([None])
    for team_name, player_rows in teams_blocks.items():
        ws.append([team_name])
        ws.append(["Cod.", "Ruolo", "Nome", "Voto", "Gf", "Gs", "Rp", "Rs", "Rf", "Au", "Amm", "Esp", "Ass"])
        for pr in player_rows:
            ws.append(pr)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    wb.close()
    return path


class TestLoadListone:
    def test_loads_synthetic_listone_classic_only_and_pv_zero(self, tmp_path: Path) -> None:
        xlsx = _write_synthetic_listone_xlsx(
            tmp_path / "listone_test.xlsx",
            [
                [1, "P", "Por", "GK_Alpha", "Inter", 12, 6.25, 5.40, 0, 10, 1, 0, 0, 0, 0, 1, 0, 0],
                [2, "D", "Dc", "Def_Alpha", "Milan", 11, 6.10, 6.35, 1, 0, 0, 0, 0, 0, 1, 2, 0, 0],
                [3, "C", "C", "Mid_Alpha", "Roma", 10, 6.30, 7.10, 2, 0, 0, 1, 1, 0, 2, 1, 0, 0],
                [4, "A", "Pc", "Att_Alpha", "Napoli", 12, 6.50, 8.20, 6, 0, 0, 2, 2, 0, 1, 0, 0, 0],
                [5, "A", "Pc", "Rookie_Zero", "Como", 0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [6, "ALL", "All", "Coach_Ignored", "Inter", 12, 6.5, 6.5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            ],
        )
        df = load_listone(xlsx)
        assert len(df) == 5
        assert set(df["R"].unique()) == CLASSIC_ROLES
        assert "ALL" not in set(df["R"].unique())
        assert df["Id"].is_unique

        pv_zero = df[df["Pv"] == 0]
        assert len(pv_zero) == 1
        assert not pv_zero["Mv"].isna().any()
        assert not pv_zero["Fm"].isna().any()

    @pytest.mark.skipif(not _HAS_LOCAL_LISTONE, reason="Local private dataset not present on CI")
    def test_loads_real_listone_classic_only(self) -> None:
        df = load_listone()
        assert len(df) >= 500
        assert set(df["R"].unique()) == CLASSIC_ROLES
        assert df["Id"].is_unique

        required = {
            "Id",
            "R",
            "Rm",
            "Nome",
            "Squadra",
            "Pv",
            "Mv",
            "Fm",
            "Gf",
            "Gs",
            "Rp",
            "Rc",
            "R+",
            "R-",
            "Ass",
            "Amm",
            "Esp",
            "Au",
        }
        assert required.issubset(set(df.columns))

    @pytest.mark.skipif(not _HAS_LOCAL_LISTONE, reason="Local private dataset not present on CI")
    def test_handles_pv_zero_players(self) -> None:
        df = load_listone()
        pv_zero = df[df["Pv"] == 0]
        assert len(pv_zero) > 0
        assert not pv_zero["Mv"].isna().any()
        assert not pv_zero["Fm"].isna().any()


class TestLoadStorico:
    def test_loads_synthetic_storico_seasons_with_year_tags(self, tmp_path: Path) -> None:
        storico_dir = tmp_path / "storico"
        for season in ("2023_24", "2024_25", "2025_26"):
            _write_synthetic_listone_xlsx(
                storico_dir / f"{season}.xlsx",
                [
                    [1, "P", "Por", "GK_H", "Inter", 30, 6.2, 5.2, 0, 30, 1, 0, 0, 0, 0, 1, 0, 0],
                    [2, "D", "Dc", "Def_H", "Milan", 28, 6.1, 6.3, 1, 0, 0, 0, 0, 0, 2, 4, 0, 0],
                    [3, "C", "C", "Mid_H", "Roma", 32, 6.3, 7.0, 4, 0, 0, 0, 0, 0, 5, 3, 0, 0],
                    [4, "A", "Pc", "Att_H", "Napoli", 34, 6.5, 8.1, 14, 0, 0, 3, 2, 1, 4, 2, 0, 0],
                ],
            )
        df = load_storico(storico_dir)
        assert len(df) == 12
        assert set(df["Stagione"].unique()) == {"2023_24", "2024_25", "2025_26"}
        assert set(df["Anno"].unique()) == {2023, 2024, 2025}
        assert set(df["R"].unique()) == CLASSIC_ROLES
        assert df["Anno"].is_monotonic_increasing

    @pytest.mark.skipif(not _HAS_LOCAL_STORICO, reason="Local private dataset not present on CI")
    def test_loads_all_seasons_with_year_tags(self) -> None:
        df = load_storico()
        assert len(df) == 2006
        assert set(df["Stagione"].unique()) == {"2023_24", "2024_25", "2025_26"}
        assert set(df["Anno"].unique()) == {2023, 2024, 2025}
        assert set(df["R"].unique()) == CLASSIC_ROLES
        assert df["Anno"].is_monotonic_increasing


class TestLoadVotiGiornate:
    @staticmethod
    def _build_synthetic_voti_dir(tmp_path: Path) -> Path:
        voti_dir = tmp_path / "voti_giornate"
        _write_synthetic_voti_xlsx(
            voti_dir / "g09.xlsx",
            {
                "Atalanta": [
                    [101, "P", "GK_Atalanta", 6.0, 0, 2, 0, 0, 0, 0, 0, 0, 0],  # 6 - 2 = 4.0
                    [102, "D", "Def_SV_Pure", "6*", 0, 0, 0, 0, 0, 0, 0, 0, 0],  # SV puro
                    [103, "C", "Mid_SV_Amm", "6*", 0, 0, 0, 0, 0, 0, 1, 0, 0],  # 6* con giallo -> 5.5
                    [104, "A", "Att_Gol", 7.0, 1, 0, 0, 0, 0, 0, 0, 0, 1],  # 7 + 3 + 1 = 11.0
                    [901, "ALL", "Coach_Atalanta", 6.5, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # escluso
                ],
            },
        )
        _write_synthetic_voti_xlsx(
            voti_dir / "g12.xlsx",
            {
                "Monza": [
                    [201, "P", "GK_Monza", 6.5, 0, 0, 1, 0, 0, 0, 0, 0, 0],  # 6.5 + 3 = 9.5
                    [202, "A", "Att_PenAndGoal", 7.5, 1, 0, 0, 0, 1, 0, 1, 0, 1],  # 7.5 + 6 + 1 - 0.5 = 14.0
                    [203, "D", "Def_Autogol", 5.0, 0, 0, 0, 0, 0, 1, 0, 1, 0],  # 5 - 2 - 1 = 2.0
                    [204, "C", "Mid_PenMiss", 5.5, 0, 0, 0, 1, 0, 0, 0, 0, 0],  # 5.5 - 3 = 2.5
                    [902, "ALL", "Coach_Monza", 6.0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                ],
            },
        )
        return voti_dir

    def test_loads_giornate_and_excludes_coaches(self, tmp_path: Path) -> None:
        voti_dir = self._build_synthetic_voti_dir(tmp_path)
        df = load_voti_giornate(voti_dir)
        assert len(df) == 8
        assert set(df["G"].unique()) == {9, 12}
        assert set(df["R"].unique()) == CLASSIC_ROLES
        assert "ALL" not in set(df["R"].unique())
        assert (df["Squadra"].str.len() > 0).all()

    def test_handles_6_star_sv_and_events(self, tmp_path: Path) -> None:
        voti_dir = self._build_synthetic_voti_dir(tmp_path)
        df = load_voti_giornate(voti_dir)
        # 6* senza eventi -> SV puro (ha_voto=False, Voto=NaN, Fantavoto=NaN)
        sv_pure = df[(df["Voto_raw"] == "6*") & (~df["ha_voto"])]
        assert len(sv_pure) == 1
        assert sv_pure["is_sv"].all()
        assert sv_pure["Voto"].isna().all()
        assert sv_pure["Fantavoto"].isna().all()

        # 6* con ammonizione -> voto base 6.0 - 0.5 = 5.5
        sv_amm = df[(df["Voto_raw"] == "6*") & (df["Amm"] == 1) & (df["Gf"] == 0)]
        assert len(sv_amm) == 1
        assert sv_amm["ha_voto"].all()
        assert (sv_amm["Voto"] == 6.0).all()
        assert np.allclose(sv_amm["Fantavoto"], 5.5)

    def test_computes_fantavoto_with_penalties_and_goals(self, tmp_path: Path) -> None:
        voti_dir = self._build_synthetic_voti_dir(tmp_path)
        df = load_voti_giornate(voti_dir)

        gk = df[(df["G"] == 9) & (df["Nome"] == "GK_Atalanta")].iloc[0]
        assert gk["Voto"] == pytest.approx(6.0)
        assert gk["Gs"] == 2
        assert gk["Fantavoto"] == pytest.approx(4.0)

        att = df[(df["G"] == 12) & (df["Nome"] == "Att_PenAndGoal")].iloc[0]
        assert att["Gf"] == 1
        assert att["Rf"] == 1
        assert att["Fantavoto"] == pytest.approx(14.0)

        gk_rp = df[(df["G"] == 12) & (df["Nome"] == "GK_Monza")].iloc[0]
        assert gk_rp["Fantavoto"] == pytest.approx(9.5)

        def_au = df[(df["G"] == 12) & (df["Nome"] == "Def_Autogol")].iloc[0]
        assert def_au["Fantavoto"] == pytest.approx(2.0)

        mid_rs = df[(df["G"] == 12) & (df["Nome"] == "Mid_PenMiss")].iloc[0]
        assert mid_rs["Fantavoto"] == pytest.approx(2.5)

    @pytest.mark.skipif(not _HAS_LOCAL_VOTI, reason="Local private dataset not present on CI")
    def test_loads_real_voti_giornate_if_present(self) -> None:
        df = load_voti_giornate()
        assert len(df) > 1500
        assert {9, 10, 11, 12, 13}.issubset(set(df["G"].unique()))
        assert set(df["R"].unique()) == CLASSIC_ROLES
        assert "ALL" not in set(df["R"].unique())


class TestParseRoseLega:
    def test_parses_real_rosters_schema_and_counts(self, tmp_path: Path) -> None:
        if not Path("data/raw/rose_lega.xlsx").exists():
            pytest.skip("File locale data/raw/rose_lega.xlsx non presente (modalità Demo/CI).")
        listone_df = load_listone()
        out_json = tmp_path / "lega_test.json"
        payload = parse_rose_lega(
            output_path=out_json,
            listone_df=listone_df,
        )

        assert out_json.exists()
        loaded = json.loads(out_json.read_text(encoding="utf-8"))
        assert loaded == payload

        assert payload["nome_lega"] == "Lega Principale"
        assert payload["budget_asta"] == 500
        assert payload["modificatore_difesa"] is True

        active_teams = list(payload["rose"].keys())
        assert len(active_teams) == 8
        assert payload["squadra_utente"] == active_teams[0]

        for team, players in payload["rose"].items():
            assert len(players) == 25, f"{team} dovrebbe avere 25 giocatori"
            names = [p["nome"] for p in players]
            assert all(n.lower() != "totale" for n in names)
            role_counts = pd.Series([p["ruolo"] for p in players]).value_counts().to_dict()
            assert role_counts == {"P": 3, "D": 8, "C": 8, "A": 6}
            assert all("id_fantacalcio" in p and p["costo"] >= 1 for p in players)

    def test_include_empty_teams_option(self) -> None:
        if not Path("data/raw/rose_lega.xlsx").exists():
            pytest.skip("File locale data/raw/rose_lega.xlsx non presente (modalità Demo/CI).")
        payload = parse_rose_lega(output_path=None, include_empty_teams=True)
        assert len(payload["rose"]) == 11
        empty_teams = [t for t, plist in payload["rose"].items() if len(plist) == 0]
        assert len(empty_teams) == 3

    def test_generated_lega_principale_json_valid(self) -> None:
        if not DEFAULT_ROSTER_JSON_PATH.exists():
            pytest.skip("File locale data/rosters/lega_principale.json non presente (modalità Demo/CI).")
        data = json.loads(DEFAULT_ROSTER_JSON_PATH.read_text(encoding="utf-8"))
        for key in ("nome_lega", "budget_asta", "modificatore_difesa", "squadra_utente", "rose"):
            assert key in data
        assert data["squadra_utente"] in data["rose"]


class TestUnderstatFetchAndMerge:
    def test_fetch_reads_existing_cache(self, tmp_path: Path) -> None:
        cache_csv = tmp_path / "advanced_stats.csv"
        sample = pd.DataFrame(
            [
                {
                    "understat_id": "7006",
                    "player_name": "Lautaro Martínez",
                    "team_title": "Inter",
                    "games": 10,
                    "time": 850,
                    "goals": 7,
                    "assists": 2,
                    "xG": 6.42,
                    "xA": 1.85,
                    "npxG": 5.66,
                    "shots": 32,
                    "key_passes": 14,
                    "yellow_cards": 2,
                    "red_cards": 0,
                    "position": "F",
                    "xGChain": 8.1,
                    "xGBuildup": 2.3,
                }
            ]
        )
        sample.to_csv(cache_csv, index=False)

        df = fetch_understat_stats(cache_path=cache_csv, force_refresh=False)
        assert len(df) == 1
        assert df.loc[0, "player_name"] == "Lautaro Martínez"
        assert df.loc[0, "xG"] == pytest.approx(6.42)

    def test_fetch_network_error_falls_back_to_cache_or_empty(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Simula modulo understatapi che solleva errore di rete
        class FailingClient:
            def __enter__(self) -> FailingClient:
                return self

            def __exit__(self, *args: object) -> None:
                return None

            def league(self, league: str) -> FailingClient:
                return self

            def get_player_data(self, season: str) -> list[dict[str, object]]:
                raise ConnectionError("Simulated network failure")

        fake_mod = types.SimpleNamespace(UnderstatClient=FailingClient)
        monkeypatch.setitem(sys.modules, "understatapi", fake_mod)

        # 1. Senza cache -> DataFrame vuoto con colonne attese
        empty_cache = tmp_path / "missing.csv"
        df_empty = fetch_understat_stats(cache_path=empty_cache, force_refresh=True)
        assert df_empty.empty
        assert list(df_empty.columns) == list(UNDERSTAT_REQUIRED_COLS)

        # 2. Con cache esistente -> fallback pulito su cache
        existing_cache = tmp_path / "existing.csv"
        pd.DataFrame(
            [{"understat_id": "1", "player_name": "Nico Paz", "team_title": "Como", "xG": 3.5}]
        ).to_csv(existing_cache, index=False)
        df_fallback = fetch_understat_stats(cache_path=existing_cache, force_refresh=True)
        assert len(df_fallback) == 1
        assert df_fallback.loc[0, "player_name"] == "Nico Paz"

    def test_merge_empty_understat_leaves_nan_without_crashing(self, tmp_path: Path) -> None:
        listone_df = pd.DataFrame(
            [
                {"Id": i + 1, "R": ["P", "D", "C", "A"][i % 4], "Nome": f"Player_{i + 1}", "Squadra": "Inter", "Pv": 10, "Mv": 6.2, "Fm": 6.8}
                for i in range(10)
            ]
        )
        mapping_file = tmp_path / "name_mapping.json"
        merged, mapping = merge_understat_stats(
            listone_df,
            pd.DataFrame(),
            mapping_path=mapping_file,
            verbose=False,
        )
        assert len(merged) == 10
        assert mapping_file.exists()
        assert mapping == {}
        for col in ("xG", "xA", "npxG", "time", "shots", "key_passes", "team_title"):
            assert col in merged.columns
            assert merged[col].isna().all()

    def test_merge_disambiguates_homonyms_transfers_and_flags_below_threshold(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        mini_listone = pd.DataFrame(
            [
                {"Id": 2764, "R": "A", "Nome": "Martinez L.", "Squadra": "Inter", "Pv": 6, "Mv": 6.75, "Fm": 9.08},
                {"Id": 5810, "R": "P", "Nome": "Martinez Jo.", "Squadra": "Inter", "Pv": 4, "Mv": 6.2, "Fm": 5.5},
                {"Id": 7071, "R": "A", "Nome": "Esposito F.P.", "Squadra": "Inter", "Pv": 11, "Mv": 6.55, "Fm": 8.18},
                {"Id": 4201, "R": "A", "Nome": "Esposito Se.", "Squadra": "Cagliari", "Pv": 10, "Mv": 6.1, "Fm": 6.8},
                {"Id": 5734, "R": "A", "Nome": "Soulè", "Squadra": "Roma", "Pv": 13, "Mv": 6.69, "Fm": 8.0},
                {"Id": 2170, "R": "P", "Nome": "Milinkovic-Savic V.", "Squadra": "Napoli", "Pv": 6, "Mv": 6.42, "Fm": 5.92},
                {"Id": 9999, "R": "A", "Nome": "Esordiente Sconosciuto", "Squadra": "Monza", "Pv": 1, "Mv": 6.0, "Fm": 6.0},
            ]
        )

        mini_understat = pd.DataFrame(
            [
                {"id": "7006", "player_name": "Lautaro Martínez", "team_title": "Inter", "games": 6, "time": 500, "xG": 4.5, "xA": 0.9, "npxG": 4.5, "shots": 20, "key_passes": 8, "yellow_cards": 2, "red_cards": 0},
                {"id": "8111", "player_name": "Josep Martínez", "team_title": "Inter", "games": 4, "time": 360, "xG": 0.0, "xA": 0.0, "npxG": 0.0, "shots": 0, "key_passes": 0, "yellow_cards": 0, "red_cards": 0},
                {"id": "9001", "player_name": "Francesco Pio Esposito", "team_title": "Inter", "games": 11, "time": 820, "xG": 5.2, "xA": 1.1, "npxG": 5.2, "shots": 24, "key_passes": 9, "yellow_cards": 2, "red_cards": 0},
                {"id": "9002", "player_name": "Sebastiano Esposito", "team_title": "Cagliari", "games": 10, "time": 750, "xG": 3.1, "xA": 1.4, "npxG": 2.3, "shots": 18, "key_passes": 11, "yellow_cards": 1, "red_cards": 0},
                {"id": "9965", "player_name": "Matías Soulé", "team_title": "Roma", "games": 13, "time": 1100, "xG": 4.1, "xA": 2.8, "npxG": 4.1, "shots": 29, "key_passes": 22, "yellow_cards": 2, "red_cards": 0},
                {"id": "6167", "player_name": "Vanja Milinkovic-Savic", "team_title": "Torino,Napoli", "games": 6, "time": 540, "xG": 0.0, "xA": 0.0, "npxG": 0.0, "shots": 0, "key_passes": 0, "yellow_cards": 0, "red_cards": 0},
            ]
        )

        mapping_file = tmp_path / "name_mapping.json"
        merged, mapping = merge_understat_stats(
            mini_listone,
            mini_understat,
            mapping_path=mapping_file,
            score_threshold=85.0,
            verbose=True,
        )

        by_nome = merged.set_index("Nome")
        assert by_nome.loc["Martinez L.", "understat_name"] == "Lautaro Martínez"
        assert by_nome.loc["Martinez Jo.", "understat_name"] == "Josep Martínez"
        assert by_nome.loc["Esposito F.P.", "understat_name"] == "Francesco Pio Esposito"
        assert by_nome.loc["Esposito Se.", "understat_name"] == "Sebastiano Esposito"
        assert by_nome.loc["Soulè", "understat_name"] == "Matías Soulé"
        assert by_nome.loc["Milinkovic-Savic V.", "understat_name"] == "Vanja Milinkovic-Savic"

        # Giocatore non abbinato sotto soglia -> NaN e stampato su stdout
        assert pd.isna(by_nome.loc["Esordiente Sconosciuto", "understat_id"])
        captured = capsys.readouterr().out
        assert "Esordiente Sconosciuto" in captured

        # Verifica salvataggio JSON
        saved_map = json.loads(mapping_file.read_text(encoding="utf-8"))
        assert len(saved_map) == 6
        assert saved_map["Martinez L. (Inter)"]["understat_id"] == "7006"

    def test_merge_respects_manual_override(self, tmp_path: Path) -> None:
        mapping_file = tmp_path / "name_mapping.json"
        mapping_file.write_text(
            json.dumps(
                {
                    "Ramon (Como)": {
                        "understat_id": "12345",
                        "understat_name": "Jacobo Ramón Naveros",
                        "manual": True,
                    }
                }
            ),
            encoding="utf-8",
        )

        mini_listone = pd.DataFrame(
            [{"Id": 6869, "R": "D", "Nome": "Ramon", "Squadra": "Como", "Pv": 13, "Mv": 6.42, "Fm": 7.08}]
        )
        mini_understat = pd.DataFrame(
            [{"id": "12345", "player_name": "Jacobo Ramón Naveros", "team_title": "Como", "games": 13, "time": 1150, "xG": 1.8, "xA": 0.4, "npxG": 1.8, "shots": 11, "key_passes": 5, "yellow_cards": 1, "red_cards": 0}]
        )

        merged, _ = merge_understat_stats(
            mini_listone,
            mini_understat,
            mapping_path=mapping_file,
            verbose=False,
        )
        assert merged.loc[0, "understat_id"] == "12345"
        assert merged.loc[0, "understat_match_score"] == 100.0


class TestFBrefPlanBAndPriority:
    def test_load_fbref_double_header_repeated_rows_transfers_and_gk(self, tmp_path: Path) -> None:
        stats_csv = tmp_path / "fbref_stats.csv"
        stats_csv.write_text(
            "\n".join(
                [
                    "Unnamed: 0_level_0,Unnamed: 1_level_0,Unnamed: 2_level_0,Unnamed: 3_level_0,Playing Time,Playing Time,Performance,Performance,Performance,Performance,Expected,Expected,Expected",
                    "Rk,Player,Pos,Squad,MP,Min,Gls,Ast,CrdY,CrdR,xG,npxG,xAG",
                    '1,Lautaro Martínez,FW,Inter,12,"1,020",8,2,2,0,6.8,6.0,1.9',
                    "Rk,Player,Pos,Squad,MP,Min,Gls,Ast,CrdY,CrdR,xG,npxG,xAG",
                    "2,Vanja Milinkovic-Savic,GK,Torino,3,270,0,0,0,0,0.0,0.0,0.0",
                    "3,Vanja Milinkovic-Savic,GK,Napoli,6,540,0,0,1,0,0.0,0.0,0.0",
                ]
            ),
            encoding="utf-8",
        )

        gk_csv = tmp_path / "fbref_gk.csv"
        gk_csv.write_text(
            "\n".join(
                [
                    "Unnamed: 0,Unnamed: 1,Unnamed: 2,Playing Time,Expected",
                    "Rk,Player,Squad,Min,PSxG",
                    "1,Vanja Milinkovic-Savic,Napoli,810,7.2",
                    "Rk,Player,Squad,Min,PSxG",
                ]
            ),
            encoding="utf-8",
        )

        fbref_df = load_fbref_stats(stats_path=stats_csv, gk_path=gk_csv)
        assert len(fbref_df) == 2
        by_name = fbref_df.set_index("player_name")

        assert by_name.loc["Lautaro Martínez", "time"] == pytest.approx(1020.0)
        assert by_name.loc["Lautaro Martínez", "xG"] == pytest.approx(6.8)
        assert by_name.loc["Lautaro Martínez", "xA"] == pytest.approx(1.9)
        assert by_name.loc["Lautaro Martínez", "yellow_cards"] == pytest.approx(2.0)

        # Trasferito aggregato (270 + 540 = 810) + PSxG -> xGA da fbref_gk.csv
        assert by_name.loc["Vanja Milinkovic-Savic", "time"] == pytest.approx(810.0)
        assert by_name.loc["Vanja Milinkovic-Savic", "team_title"] == "Torino,Napoli"
        assert by_name.loc["Vanja Milinkovic-Savic", "xGA"] == pytest.approx(7.2)

    def test_load_advanced_stats_priority_hierarchy(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Simula errore di rete Understat e FotMob (test 100% offline)
        class FailingClient:
            def __enter__(self) -> FailingClient:
                return self

            def __exit__(self, *args: object) -> None:
                return None

            def league(self, league: str) -> FailingClient:
                return self

            def get_player_data(self, season: str) -> list[dict[str, object]]:
                raise ConnectionError("Offline")

        def failing_get(*args: Any, **kwargs: Any) -> Any:
            raise requests.ConnectionError("FotMob offline")

        monkeypatch.setitem(sys.modules, "understatapi", types.SimpleNamespace(UnderstatClient=FailingClient))
        monkeypatch.setattr(requests.Session, "get", failing_get)

        us_cache = tmp_path / "advanced_stats.csv"
        fm_cache = tmp_path / "fotmob_stats.csv"
        fbref_csv = tmp_path / "fbref_stats.csv"
        missing_gk = tmp_path / "fbref_gk.csv"

        # 1. Nessun file -> fallback
        df_fb, src_fb = load_advanced_stats(
            understat_cache=us_cache,
            fotmob_cache=fm_cache,
            fbref_stats_path=fbref_csv,
            fbref_gk_path=missing_gk,
            force_refresh_understat=True,
            force_refresh_fotmob=True,
        )
        assert src_fb == "fallback"
        assert df_fb.empty

        # 2. Solo FBref presente -> piano B fbref
        fbref_csv.write_text(
            "Rk,Player,Pos,Squad,MP,Min,Gls,Ast,CrdY,CrdR,xG,npxG,xAG\n"
            "1,Nico Paz,MF,Como,12,1000,4,4,1,0,3.9,3.9,3.1\n",
            encoding="utf-8",
        )
        df_b, src_b = load_advanced_stats(
            understat_cache=us_cache,
            fotmob_cache=fm_cache,
            fbref_stats_path=fbref_csv,
            fbref_gk_path=missing_gk,
            force_refresh_understat=True,
            force_refresh_fotmob=True,
        )
        assert src_b == "fbref"
        assert len(df_b) == 1

        # 3. FotMob in cache -> priorità a FotMob rispetto a FBref
        pd.DataFrame(
            [{"understat_id": "fotmob_10", "player_name": "Nico Paz", "team_title": "Como", "xG": 4.0, "xA": 2.9, "time": 980}]
        ).to_csv(fm_cache, index=False)
        df_fm, src_fm = load_advanced_stats(
            understat_cache=us_cache,
            fotmob_cache=fm_cache,
            fbref_stats_path=fbref_csv,
            fbref_gk_path=missing_gk,
            force_refresh_understat=True,
            force_refresh_fotmob=False,
        )
        assert src_fm == "fotmob_cache"
        assert df_fm.loc[0, "xG"] == pytest.approx(4.0)

        # 4. Understat valido in cache -> priorità a understat rispetto a FotMob e FBref
        pd.DataFrame(
            [{"understat_id": "10", "player_name": "Nico Paz", "team_title": "Como", "xG": 4.2, "xA": 3.0, "time": 1000}]
        ).to_csv(us_cache, index=False)
        df_us, src_us = load_advanced_stats(
            understat_cache=us_cache,
            fotmob_cache=fm_cache,
            fbref_stats_path=fbref_csv,
            fbref_gk_path=missing_gk,
            force_refresh_understat=False,
            force_refresh_fotmob=False,
        )
        assert src_us == "understat"
        assert df_us.loc[0, "xG"] == pytest.approx(4.2)


class TestFotMobIntegration:
    def _mock_payloads(self) -> dict[str, dict[str, Any]]:
        return {
            "mins_played": {
                "TopLists": [
                    {
                        "StatList": [
                            {"ParticipantName": "Donyell Malen", "ParticiantId": 660301, "TeamName": "Roma", "StatValue": 787.0, "SubStatValue": 12.0, "MinutesPlayed": 787, "MatchesPlayed": 12, "Positions": [105]},
                            {"ParticipantName": "Lautaro Martínez", "ParticiantId": 7006, "TeamName": "Internazionale", "StatValue": 900.0, "SubStatValue": 11.0, "MinutesPlayed": 900, "MatchesPlayed": 11, "Positions": [105]},
                            {"ParticipantName": "Marten de Roon", "ParticiantId": 101, "TeamName": "Roma", "StatValue": 472.0, "SubStatValue": 7.0, "MinutesPlayed": 472, "MatchesPlayed": 7, "Positions": [74]},
                            {"ParticipantName": "Christos Mandas", "ParticiantId": 915156, "TeamName": "Lazio", "StatValue": 1170.0, "SubStatValue": 13.0, "MinutesPlayed": 1170, "MatchesPlayed": 13, "Positions": [11]},
                            {"ParticipantName": "David de Gea", "ParticiantId": 182917, "TeamName": "Fiorentina", "StatValue": 1124.0, "SubStatValue": 13.0, "MinutesPlayed": 1124, "MatchesPlayed": 13, "Positions": [11]},
                        ]
                    }
                ]
            },
            "expected_goals": {
                "TopLists": [
                    {
                        "StatList": [
                            {"ParticipantName": "Donyell Malen", "ParticiantId": 660301, "TeamName": "Roma", "StatValue": 12.0, "SubStatValue": 13.0, "MinutesPlayed": 787, "MatchesPlayed": 12},
                            {"ParticipantName": "Lautaro Martínez", "ParticiantId": 7006, "TeamName": "Internazionale", "StatValue": 6.4, "SubStatValue": 7.0, "MinutesPlayed": 900, "MatchesPlayed": 11},
                            # Giocatore senza MinutesPlayed -> time resta NaN per fallback PV*75 in metrics.py
                            {"ParticipantName": "Albert Guðmundsson", "ParticiantId": 665188, "TeamName": "Lazio", "StatValue": 2.1, "SubStatValue": 2.0},
                        ]
                    }
                ]
            },
            "expected_assists": {
                "TopLists": [
                    {
                        "StatList": [
                            {"ParticipantName": "Donyell Malen", "ParticiantId": 660301, "TeamName": "Roma", "StatValue": 1.8, "SubStatValue": 3.0, "MinutesPlayed": 787, "MatchesPlayed": 12},
                            {"ParticipantName": "Lautaro Martínez", "ParticiantId": 7006, "TeamName": "Internazionale", "StatValue": 1.5, "SubStatValue": 2.0, "MinutesPlayed": 900, "MatchesPlayed": 11},
                            {"ParticipantName": "Albert Guðmundsson", "ParticiantId": 665188, "TeamName": "Lazio", "StatValue": 1.4, "SubStatValue": 1.0},
                        ]
                    }
                ]
            },
            "yellow_card": {
                "TopLists": [
                    {
                        "StatList": [
                            {"ParticipantName": "Lautaro Martínez", "ParticiantId": 7006, "TeamName": "Internazionale", "StatValue": 2.0, "MinutesPlayed": 900, "MatchesPlayed": 11},
                        ]
                    }
                ]
            },
            "red_card": {"TopLists": [{"StatList": []}]},
            "_goals_prevented": {
                "TopLists": [
                    {
                        "StatList": [
                            {"ParticipantName": "Christos Mandas", "ParticiantId": 915156, "TeamName": "Lazio", "StatValue": 6.8, "SubStatValue": 10.0, "MinutesPlayed": 1170, "MatchesPlayed": 13},
                            {"ParticipantName": "David de Gea", "ParticiantId": 182917, "TeamName": "Fiorentina", "StatValue": -4.0, "SubStatValue": 29.0, "MinutesPlayed": 1124, "MatchesPlayed": 13},
                        ]
                    }
                ]
            },
            "goals_conceded": {
                "TopLists": [
                    {
                        "StatList": [
                            {"ParticipantName": "Christos Mandas", "ParticiantId": 915156, "TeamName": "Lazio", "StatValue": 0.8, "SubStatValue": 10.0, "MinutesPlayed": 1170, "MatchesPlayed": 13},
                            {"ParticipantName": "David de Gea", "ParticiantId": 182917, "TeamName": "Fiorentina", "StatValue": 2.3, "SubStatValue": 29.0, "MinutesPlayed": 1124, "MatchesPlayed": 13},
                        ]
                    }
                ]
            },
        }

    def test_extract_fotmob_stat_urls_from_html(self) -> None:
        next_data = {
            "props": {
                "pageProps": {
                    "stats": {
                        "players": [
                            {"name": "expected_goals", "fetchAllUrl": "https://data.fotmob.com/stats/55/season/36072/expected_goals.json"},
                            {"name": "expected_assists", "fetchAllUrl": "https://data.fotmob.com/stats/55/season/36072/expected_assists.json"},
                            {"name": "mins_played", "fetchAllUrl": "https://data.fotmob.com/stats/55/season/36072/mins_played.json"},
                            {"name": "_goals_prevented", "fetchAllUrl": "https://data.fotmob.com/stats/55/season/36072/_goals_prevented.json"},
                        ]
                    }
                }
            }
        }
        html = f'<html><head><script id="__NEXT_DATA__" type="application/json">{json.dumps(next_data)}</script></head></html>'
        urls = _extract_fotmob_stat_urls(html)
        assert urls["expected_goals"].endswith("/expected_goals.json")
        assert urls["expected_assists"].endswith("/expected_assists.json")
        assert urls["mins_played"].endswith("/mins_played.json")
        assert urls["_goals_prevented"].endswith("/_goals_prevented.json")

    def test_parse_fotmob_stat_payloads_outfield_gk_and_missing_minutes(self) -> None:
        df = parse_fotmob_stat_payloads(self._mock_payloads())
        assert len(df) == 6
        by_name = df.set_index("player_name")

        # Attaccante con xG/xA/minuti
        assert by_name.loc["Donyell Malen", "understat_id"] == "fotmob_660301"
        assert by_name.loc["Donyell Malen", "xG"] == pytest.approx(12.0)
        assert by_name.loc["Donyell Malen", "xA"] == pytest.approx(1.8)
        assert by_name.loc["Donyell Malen", "time"] == pytest.approx(787.0)
        assert by_name.loc["Donyell Malen", "yellow_cards"] == pytest.approx(0.0)

        # Giocatore in mins_played con 0 tiri (assente da expected_goals) -> xG=0.0
        assert by_name.loc["Marten de Roon", "xG"] == pytest.approx(0.0)
        assert by_name.loc["Marten de Roon", "time"] == pytest.approx(472.0)

        # Giocatore senza MinutesPlayed -> time resta NaN
        assert pd.isna(by_name.loc["Albert Guðmundsson", "time"])
        assert by_name.loc["Albert Guðmundsson", "xG"] == pytest.approx(2.1)

        # Portieri: xGA = goals_conceded + goals_prevented
        assert by_name.loc["Christos Mandas", "position"] == "GK"
        assert by_name.loc["Christos Mandas", "xGA"] == pytest.approx(16.8)
        assert by_name.loc["David de Gea", "xGA"] == pytest.approx(25.0)

    def test_fetch_fotmob_cache_freshness_refresh_and_offline_fallback(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        payloads = self._mock_payloads()
        next_data = {
            "props": {
                "pageProps": {
                    "stats": {
                        "players": [
                            {"name": name, "fetchAllUrl": f"https://mock.fotmob/{name}.json"}
                            for name in payloads
                        ]
                    }
                }
            }
        }
        mock_html = f'<html><script id="__NEXT_DATA__">{json.dumps(next_data)}</script></html>'

        call_count = {"n": 0}

        class MockResponse:
            def __init__(self, text: str = "", json_data: Any = None) -> None:
                self.text = text
                self._json = json_data

            def raise_for_status(self) -> None:
                return None

            def json(self) -> Any:
                return self._json

        def fake_get(self_session: Any, url: str, **kwargs: Any) -> MockResponse:
            call_count["n"] += 1
            if "fotmob.com/leagues/" in url:
                return MockResponse(text=mock_html)
            for name, pl in payloads.items():
                if url.endswith(f"/{name}.json"):
                    return MockResponse(json_data=pl)
            raise AssertionError(f"Unexpected URL: {url}")

        monkeypatch.setattr(requests.Session, "get", fake_get)
        cache_csv = tmp_path / "fotmob_stats.csv"

        # 1. Cache assente -> scarica live e salva CSV
        df_live, src_live = _fetch_fotmob_stats_with_source(cache_path=cache_csv, force_refresh=False)
        assert src_live == "fotmob_live"
        assert cache_csv.exists()
        assert len(df_live) == 6
        calls_after_first = call_count["n"]
        assert calls_after_first >= 2

        # 2. load_fotmob_stats rilegge la cache pulita
        df_loaded = load_fotmob_stats(cache_path=cache_csv)
        assert len(df_loaded) == 6
        assert list(df_loaded.columns) == list(UNDERSTAT_REQUIRED_COLS)

        # 3. Cache fresca (< 5 giorni) + force_refresh=False -> nessuna chiamata HTTP
        df_cached, src_cached = _fetch_fotmob_stats_with_source(cache_path=cache_csv, force_refresh=False)
        assert src_cached == "fotmob_cache"
        assert call_count["n"] == calls_after_first
        assert len(df_cached) == 6

        # 4. Cache vecchia (> 5 giorni) -> aggiorna automaticamente da rete
        six_days_ago = time.time() - 6 * 86400
        os.utime(cache_csv, (six_days_ago, six_days_ago))
        df_stale, src_stale = _fetch_fotmob_stats_with_source(cache_path=cache_csv, force_refresh=False)
        assert src_stale == "fotmob_live"
        assert call_count["n"] > calls_after_first
        assert len(df_stale) == 6

        # 5. Errore di rete su force_refresh=True -> fallback pulito alla cache locale
        def failing_get(*args: Any, **kwargs: Any) -> Any:
            raise requests.ConnectionError("Offline")

        monkeypatch.setattr(requests.Session, "get", failing_get)
        df_fb = fetch_fotmob_stats(cache_path=cache_csv, force_refresh=True)
        assert len(df_fb) == 6

    def test_merge_fotmob_internazionale_and_extended_diacritics(self, tmp_path: Path) -> None:
        mini_listone = pd.DataFrame(
            [
                {"Id": 2764, "R": "A", "Nome": "Martinez L.", "Squadra": "Inter", "Pv": 11, "Mv": 6.6, "Fm": 8.4},
                {"Id": 4001, "R": "P", "Nome": "Skorupski", "Squadra": "Bologna", "Pv": 11, "Mv": 6.3, "Fm": 5.2},
                {"Id": 5001, "R": "A", "Nome": "Gudmundsson A.", "Squadra": "Lazio", "Pv": 6, "Mv": 6.2, "Fm": 6.8},
            ]
        )
        fotmob_df = pd.DataFrame(
            [
                {"understat_id": "fotmob_7006", "player_name": "Lautaro Martínez", "team_title": "Internazionale", "games": 11, "time": 900, "xG": 6.4, "xA": 1.5},
                {"understat_id": "fotmob_2001", "player_name": "Łukasz Skorupski", "team_title": "Bologna", "games": 11, "time": 990, "xG": 0.0, "xA": 0.0, "xGA": 12.6},
                {"understat_id": "fotmob_665188", "player_name": "Albert Guðmundsson", "team_title": "Lazio", "games": 6, "time": 132, "xG": 1.2, "xA": 0.9},
            ]
        )
        merged, _ = merge_understat_stats(
            mini_listone,
            fotmob_df,
            mapping_path=tmp_path / "name_mapping.json",
            verbose=False,
        )
        by_nome = merged.set_index("Nome")
        assert by_nome.loc["Martinez L.", "understat_id"] == "fotmob_7006"
        assert by_nome.loc["Skorupski", "understat_id"] == "fotmob_2001"
        assert by_nome.loc["Skorupski", "xGA"] == pytest.approx(12.6)
        assert by_nome.loc["Gudmundsson A.", "understat_id"] == "fotmob_665188"
