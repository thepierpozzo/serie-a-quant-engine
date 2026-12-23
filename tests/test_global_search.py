"""Test unitari offline per engine/global_search.py."""

from __future__ import annotations

import pandas as pd
import pytest

import engine
from engine.global_search import parse_role_query, search_global_entities


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"R": "P", "Nome": "Portiere Top", "Squadra": "Inter", "Overall": 88.0, "xFM": 5.9, "FM": 6.0, "PV": 12},
            {"R": "D", "Nome": "Difensore Forte", "Squadra": "Milan", "Overall": 84.0, "xFM": 6.4, "FM": 6.5, "PV": 12},
            {"R": "C", "Nome": "Alvarez M.", "Squadra": "Inter", "Overall": 85.0, "xFM": 7.0, "FM": 7.1, "PV": 12},
            {"R": "C", "Nome": "Nico Pàz", "Squadra": "Como", "Overall": 86.0, "xFM": 7.2, "FM": 7.4, "PV": 12},
            {"R": "A", "Nome": "Rossi L.", "Squadra": "Inter", "Overall": 91.0, "xFM": 8.4, "FM": 8.6, "PV": 12},
            {"R": "A", "Nome": "Super Rossi", "Squadra": "Napoli", "Overall": 93.0, "xFM": 8.6, "FM": 8.5, "PV": 12},
            {"R": "A", "Nome": "Bianchi", "Squadra": "Roma", "Overall": 82.0, "xFM": 6.9, "FM": 6.8, "PV": 10},
        ]
    )


class TestGlobalSearch:
    def test_exports_present(self) -> None:
        assert hasattr(engine, "parse_role_query")
        assert hasattr(engine, "search_global_entities")

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("p", "P"),
            ("POR", "P"),
            ("portiere", "P"),
            ("Portieri", "P"),
            ("d", "D"),
            ("dif", "D"),
            ("Difensore", "D"),
            ("difensori", "D"),
            ("c", "C"),
            ("cen", "C"),
            ("Centrocampista", "C"),
            ("centrocampisti", "C"),
            ("a", "A"),
            ("att", "A"),
            ("attaccante", "A"),
            ("ATTACCANTI", "A"),
            ("inter", None),
            ("", None),
            ("rossi", None),
        ],
    )
    def test_parse_role_query(self, raw: str, expected: str | None) -> None:
        assert parse_role_query(raw) == expected

    def test_empty_and_no_match(self) -> None:
        df = _sample_df()
        empty_res = search_global_entities("   ", df)
        assert empty_res["matched_role"] is None
        assert empty_res["players"].empty
        assert empty_res["teams"] == []
        assert empty_res["coaches"] == []

        none_res = search_global_entities("zzzzzz", df)
        assert none_res["players"].empty
        assert none_res["teams"] == []
        assert none_res["coaches"] == []

    def test_role_query_and_single_char_role_no_noise(self) -> None:
        df = _sample_df()
        res_att = search_global_entities("attaccanti", df)
        assert res_att["matched_role"] == "A"
        assert set(res_att["players"]["R"].tolist()) == {"A"}
        assert res_att["players"].iloc[0]["Nome"] == "Super Rossi"

        # Query 1-char "a" matcha solo ruolo A (non "Alvarez" C)
        res_a = search_global_entities("a", df)
        assert res_a["matched_role"] == "A"
        assert set(res_a["players"]["R"].tolist()) == {"A"}
        assert res_a["teams"] == []
        assert res_a["coaches"] == []

        res_p = search_global_entities("portieri", df)
        assert res_p["matched_role"] == "P"
        assert res_p["players"]["Nome"].tolist() == ["Portiere Top"]

    def test_accent_insensitive_and_coaches_with_fia(self) -> None:
        df = _sample_df()
        registry = {
            "Como": {"nome": "Cesc Fàbregas", "modulo_preferito": "4-2-3-1"},
            "Inter": {"nome": "Cristian Chivu", "modulo_preferito": "3-5-2"},
            "Milan": {"nome": "Ivan Jurić", "modulo_preferito": "3-4-2-1"},
        }
        res_paz = search_global_entities("nico paz", df, coaches_registry=registry)
        assert res_paz["players"].iloc[0]["Nome"] == "Nico Pàz"

        res_coach = search_global_entities("fabregas", df, coaches_registry=registry)
        assert len(res_coach["coaches"]) == 1
        assert res_coach["coaches"][0]["coach_name"] == "Cesc Fàbregas"
        assert res_coach["coaches"][0]["team"] == "Como"
        assert res_coach["coaches"][0]["module"] == "4-2-3-1"
        assert isinstance(res_coach["coaches"][0]["fia"], float)

        res_juric = search_global_entities("juric", df, coaches_registry=registry)
        assert len(res_juric["coaches"]) == 1
        assert res_juric["coaches"][0]["team"] == "Milan"

    def test_team_search_and_player_ranking_priority(self) -> None:
        df = _sample_df()
        # "inter" matcha club, allenatore e giocatori del club
        res_team = search_global_entities("inter", df)
        assert res_team["teams"] == ["Inter"]
        assert len(res_team["players"]) == 3
        assert len(res_team["coaches"]) == 1
        assert res_team["coaches"][0]["team"] == "Inter"

        # Exact/prefix "rossi" mette "Rossi L." (prefix) prima di "Super Rossi" (substring)
        res_name = search_global_entities("rossi", df)
        assert res_name["players"]["Nome"].tolist() == ["Rossi L.", "Super Rossi"]
