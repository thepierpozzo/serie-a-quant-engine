"""Test unitari offline per engine/coaches.py (anagrafica allenatori, FIA per ruolo, profilo)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import engine
from engine.coaches import (
    attach_fia_column,
    build_coach_profile,
    compute_coach_impact_by_role,
    format_fia_signed,
    get_coach_metadata,
    load_coaches_registry,
    normalize_fia_value,
)


def _sample_two_team_df() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    idx = 1

    # Squadra Alpha: forte in A e D, PV=0 in C (edge case)
    alpha_specs = [
        ("P", "Alpha GK", 12, 5.5, 80.0, 0, 10),
        ("D", "Alpha D1", 10, 6.8, 84.0, 1, 0),
        ("D", "Alpha D2", 10, 6.6, 81.0, 0, 0),
        ("D", "Alpha D3", 8, 6.5, 79.0, 0, 0),
        ("D", "Alpha D4", 5, 6.4, 75.0, 0, 0),
        ("C", "Alpha C1", 0, 0.0, 60.0, 0, 0),
        ("C", "Alpha C2", 0, 0.0, 58.0, 0, 0),
        ("C", "Alpha C3", 0, 0.0, 55.0, 0, 0),
        ("A", "Alpha A1", 12, 9.0, 92.0, 9, 0),
        ("A", "Alpha A2", 12, 8.6, 88.0, 7, 0),
        ("A", "Alpha A3", 6, 8.2, 82.0, 4, 0),
    ]
    # Squadra Beta: sotto media in A e D, presente in C (con PV=2 per testare fallback baseline)
    beta_specs = [
        ("P", "Beta GK", 12, 4.7, 74.0, 0, 18),
        ("D", "Beta D1", 10, 5.6, 70.0, 0, 0),
        ("D", "Beta D2", 10, 5.4, 68.0, 0, 0),
        ("D", "Beta D3", 8, 5.5, 66.0, 0, 0),
        ("D", "Beta D4", 5, 5.4, 64.0, 0, 0),
        ("C", "Beta C1", 2, 7.0, 72.0, 1, 0),
        ("C", "Beta C2", 1, 6.4, 69.0, 0, 0),
        ("C", "Beta C3", 1, 6.0, 65.0, 0, 0),
        ("A", "Beta A1", 12, 6.4, 75.0, 2, 0),
        ("A", "Beta A2", 12, 6.0, 71.0, 1, 0),
        ("A", "Beta A3", 6, 5.8, 67.0, 1, 0),
    ]

    for team, specs in (("Inter", alpha_specs), ("ClubSconosciuto", beta_specs)):
        for role, nm, pv, fm, ov, gf, gs in specs:
            rows.append(
                {
                    "Id": idx,
                    "R": role,
                    "Nome": nm,
                    "Squadra": team,
                    "PV": pv,
                    "giornate_giocate": 12,
                    "titolarita_pct": round(min(100.0, pv / 12.0 * 100.0), 1),
                    "p_start_auto": min(1.0, pv / 12.0),
                    "p_voto_auto": min(1.0, pv / 12.0),
                    "MV": 6.2 if pv > 0 else 0.0,
                    "FM": fm,
                    "xFM": fm - 0.1 if pv > 0 else 5.5,
                    "Gf": gf,
                    "Ass": 1 if pv > 0 else 0,
                    "Amm": 0,
                    "Esp": 0,
                    "Gs": gs,
                    "Overall": ov,
                    "stato_infermeria": "Disponibile",
                }
            )
            idx += 1
    return pd.DataFrame(rows)


class TestCoachesRegistryAndFia:
    def test_exports_present_in_engine(self) -> None:
        for symbol in (
            "DEFAULT_COACHES_REGISTRY",
            "load_coaches_registry",
            "get_coach_metadata",
            "compute_coach_impact_by_role",
            "attach_fia_column",
            "build_coach_profile",
        ):
            assert hasattr(engine, symbol)

    def test_registry_offline_override_and_unmapped_fallback(self, tmp_path: Path) -> None:
        reg_default = load_coaches_registry(coaches_map_path=None)
        inter_meta = get_coach_metadata("Inter", reg_default)
        assert inter_meta["from_registry"] is True
        assert inter_meta["nome"] != "Allenatore Inter"

        unknown_meta = get_coach_metadata("ClubSconosciuto", reg_default)
        assert unknown_meta["from_registry"] is False
        assert unknown_meta["nome"] == "Allenatore ClubSconosciuto"

        # CSV override sceglie la stagione più recente
        csv_path = tmp_path / "coaches_map.csv"
        csv_path.write_text(
            "\n".join(
                [
                    "Stagione,Squadra,Allenatore",
                    "2024_25,Inter,Vecchio Allenatore",
                    "2026_27,Inter,Nuovo Tecnico",
                    "2026_27,ClubSconosciuto,Mister X",
                ]
            ),
            encoding="utf-8",
        )
        reg_custom = load_coaches_registry(coaches_map_path=csv_path)
        assert get_coach_metadata("Inter", reg_custom)["nome"] == "Nuovo Tecnico"
        assert get_coach_metadata("ClubSconosciuto", reg_custom)["nome"] == "Mister X"
        # Preserva metadati fallback quando CSV ha solo Stagione,Squadra,Allenatore
        assert get_coach_metadata("Inter", reg_custom)["modulo_preferito"] is not None

    def test_compute_coach_impact_by_role_shrinkage_and_pv_zero(self) -> None:
        master = _sample_two_team_df()
        orig_overall = master["Overall"].copy()
        orig_xfm = master["xFM"].copy()

        fia_df = compute_coach_impact_by_role(master, k=15.0)
        assert len(fia_df) == 2
        assert list(fia_df["Squadra"]) == ["Inter", "ClubSconosciuto"]

        inter = fia_df[fia_df["Squadra"] == "Inter"].iloc[0]
        club_s = fia_df[fia_df["Squadra"] == "ClubSconosciuto"].iloc[0]

        # Inter ha PV = 0 nei centrocampisti -> FIA_C == 0.0 esattamente
        assert inter["pv_C"] == 0
        assert inter["FIA_C"] == 0.0
        # Anche in C la baseline fallback PV >= 1 coincide con ClubSconosciuto -> scostamento 0.0
        assert club_s["FIA_C"] == pytest.approx(0.0, abs=1e-4)

        # Verifica formula esatta con shrinkage k=15 su ruolo A per Inter:
        # Inter A: (12*9.0 + 12*8.6 + 6*8.2)/30 = 260.4/30 = 8.68
        # ClubSconosciuto A: (12*6.4 + 12*6.0 + 6*5.8)/30 = 183.6/30 = 6.12
        # League baseline A (PV>=3): (260.4 + 183.6)/60 = 7.40
        expected_inter_a = (8.68 - 7.40) * (30.0 / (30.0 + 15.0))
        assert inter["FIA_A"] == pytest.approx(expected_inter_a, abs=1e-3)
        assert club_s["FIA_A"] == pytest.approx(-expected_inter_a, abs=1e-3)

        assert inter["rank_FIA"] == 1
        assert club_s["rank_FIA"] == 2
        # Verifica garanzia read-only su Overall e xFM
        pd.testing.assert_series_equal(master["Overall"], orig_overall)
        pd.testing.assert_series_equal(master["xFM"], orig_xfm)

        # Edge case DataFrame vuoto
        assert compute_coach_impact_by_role(pd.DataFrame()).empty

    def test_attach_fia_column_is_readonly_copy(self) -> None:
        master = _sample_two_team_df()
        orig_cols = set(master.columns)
        enriched = attach_fia_column(master, k=15.0)
        assert "FIA" not in orig_cols or "FIA" not in master.columns
        assert "FIA" in enriched.columns
        pd.testing.assert_series_equal(enriched["Overall"], master["Overall"])
        pd.testing.assert_series_equal(enriched["xFM"], master["xFM"])

        alpha_c_fia = enriched[(enriched["Squadra"] == "Inter") & (enriched["R"] == "C")]["FIA"].iloc[0]
        alpha_a_fia = enriched[(enriched["Squadra"] == "Inter") & (enriched["R"] == "A")]["FIA"].iloc[0]
        assert alpha_c_fia == 0.0
        assert alpha_a_fia > 0.5

    def test_build_coach_profile_mapped_and_unmapped(self) -> None:
        master = _sample_two_team_df()
        reg = load_coaches_registry(coaches_map_path=None)

        prof_inter = build_coach_profile(master, "Inter", coaches_registry=reg)
        assert prof_inter["coach"]["squadra"] == "Inter"
        assert prof_inter["coach"]["from_registry"] is True
        assert prof_inter["preferred_module"] == reg["Inter"]["modulo_preferito"]
        assert prof_inter["probable_xi"]["count"] == 11
        assert prof_inter["probable_xi"]["total_xfm"] > 50.0
        assert prof_inter["season_stats"]["gol_fatti"] == 21
        assert prof_inter["season_stats"]["gol_subiti"] == 10
        assert prof_inter["fia"]["total_coaches"] == 2
        assert prof_inter["fia"]["rank"] == 1
        assert prof_inter["fia"]["by_role"]["C"] == 0.0

        prof_unknown = build_coach_profile(master, "ClubSconosciuto", coaches_registry=reg)
        assert prof_unknown["coach"]["nome"] == "Allenatore ClubSconosciuto"
        assert prof_unknown["coach"]["from_registry"] is False
        assert prof_unknown["preferred_module"] == prof_unknown["probable_xi"]["module"]
        assert prof_unknown["fia"]["rank"] == 2

    def test_fia_zero_normalization_no_negative_zero(self) -> None:
        import math

        from app.ui_theme import build_coach_row_html

        assert hasattr(engine, "normalize_fia_value")
        assert hasattr(engine, "format_fia_signed")

        norm = normalize_fia_value(-0.001)
        assert norm == 0.0
        assert not math.copysign(1.0, norm) < 0.0

        assert format_fia_signed(-0.001) == "0.00"
        assert format_fia_signed(-0.0049) == "0.00"
        assert format_fia_signed(0.004) == "0.00"
        assert format_fia_signed(0.0) == "0.00"
        assert format_fia_signed(-0.12) == "-0.12"
        assert format_fia_signed(0.18) == "+0.18"

        row_html = build_coach_row_html("Coach Zero", "Inter", "3-5-2", fia_totale=-0.001)
        assert ">0.00<" in row_html
        assert "-0.00" not in row_html
        assert "#EF4444" not in row_html
