"""Test unitari offline per engine/scout_metrics.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import engine
from engine.scout_metrics import (
    SCOUT_INDICATOR_BY_KEY,
    SCOUT_INDICATOR_CATALOG,
    SCOUT_INDICATOR_CATEGORIES,
    attach_scout_indicators,
    filter_and_sort_scout_df,
    format_scout_indicator_value,
)


def _sample_master_df() -> pd.DataFrame:
    rows = []
    # 10 attaccanti per verificare il salto da 1° Slot (1..8) a 2° Slot (9..10) con league_size=8
    for i in range(1, 11):
        rows.append(
            {
                "Id": 100 + i,
                "R": "A",
                "Nome": f"Attaccante {i}",
                "Squadra": "Inter" if i <= 5 else "Milan",
                "PV": 10 if i <= 7 else 4,
                "MV": round(6.50 - i * 0.06, 2),
                "FM": round(7.40 - i * 0.12, 2),
                "xFM": round(7.20 - i * 0.10, 2),
                "Overall": round(92.0 - i * 1.5, 1),
                "Qt.A": max(1, 35 - i * 2),
            }
        )
    rows.append(
        {
            "Id": 201,
            "R": "C",
            "Nome": "Centrocampista 1",
            "Squadra": "Napoli",
            "PV": 10,
            "MV": 6.40,
            "FM": 7.00,
            "xFM": 6.80,
            "Overall": 84.0,
            "Qt.A": 22,
            "p_start_auto": 0.90,
        }
    )
    rows.append(
        {
            "Id": 301,
            "R": "D",
            "Nome": "Difensore 1",
            "Squadra": "Roma",
            "PV": 0,
            "MV": 0.0,
            "FM": 0.0,
            "xFM": 5.50,
            "Overall": 58.0,
            "Qt.A": 2,
        }
    )
    return pd.DataFrame(rows)


def _sample_voti_df() -> pd.DataFrame:
    # Attaccante 1 (Id 101): 6 partite, di cui 2 senza bonus (voto 6.0 e 7.0 -> MVnoB = 6.50)
    # ultime 5 gare FV: [6.0, 7.0, 9.5, 10.0, 8.5] -> media = 8.20
    records = [
        {"Id": 101, "Nome": "Attaccante 1", "G": 1, "Voto": 6.0, "Fantavoto": 6.0, "ha_voto": True},
        {"Id": 101, "Nome": "Attaccante 1", "G": 2, "Voto": 6.5, "Fantavoto": 9.5, "ha_voto": True},
        {"Id": 101, "Nome": "Attaccante 1", "G": 3, "Voto": 7.0, "Fantavoto": 7.0, "ha_voto": True},
        {"Id": 101, "Nome": "Attaccante 1", "G": 4, "Voto": 6.5, "Fantavoto": 9.5, "ha_voto": True},
        {"Id": 101, "Nome": "Attaccante 1", "G": 5, "Voto": 7.0, "Fantavoto": 10.0, "ha_voto": True},
        {"Id": 101, "Nome": "Attaccante 1", "G": 6, "Voto": 6.0, "Fantavoto": 8.5, "ha_voto": True},
        # Match solo per nome normalizzato su Centrocampista 1
        {"Id": 999, "Nome": "centrocampista 1", "G": 1, "Voto": 6.2, "Fantavoto": 6.2, "ha_voto": True},
    ]
    return pd.DataFrame(records)


def _sample_storico_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"Id": 101, "Nome": "Attaccante 1", "PV": 30, "MV": 6.50, "FM": 7.80},
            {"Id": 101, "Nome": "Attaccante 1", "PV": 10, "MV": 6.10, "FM": 7.00},
        ]
    )


class TestScoutCatalogAndExports:
    def test_catalog_has_16_indicators_across_5_categories(self) -> None:
        assert SCOUT_INDICATOR_CATEGORIES == (
            "Principali",
            "Previsionali",
            "Valori di acquisto",
            "Stato attuale",
            "Prestazioni All Time",
        )
        assert len(SCOUT_INDICATOR_CATALOG) == 16
        assert {item["category"] for item in SCOUT_INDICATOR_CATALOG} == set(SCOUT_INDICATOR_CATEGORIES)
        for item in SCOUT_INDICATOR_CATALOG:
            assert item["key"] in SCOUT_INDICATOR_BY_KEY
            assert str(item["description"]).strip() != ""
        for sym in (
            "SCOUT_INDICATOR_CATEGORIES",
            "SCOUT_INDICATOR_CATALOG",
            "SCOUT_INDICATOR_BY_KEY",
            "attach_scout_indicators",
            "filter_and_sort_scout_df",
            "format_scout_indicator_value",
        ):
            assert hasattr(engine, sym)

    def test_format_scout_indicator_value_avoids_negative_zero(self) -> None:
        assert format_scout_indicator_value(None, "MVnoB") == "—"
        assert format_scout_indicator_value(float("nan"), "hFM") == "—"
        assert format_scout_indicator_value(-0.001, "FIA") == "0.00"
        assert format_scout_indicator_value(-0.001, "Trend") == "0.00"
        assert format_scout_indicator_value(0.25, "Under/Over") == "+0.25"
        assert format_scout_indicator_value(10.0, "PV") == "10"


class TestAttachScoutIndicators:
    def test_enriches_read_only_without_mutating_master_or_core_metrics(self) -> None:
        raw_df = _sample_master_df()
        original_snapshot = raw_df.copy(deep=True)
        orig_overall = raw_df["Overall"].to_numpy().copy()
        orig_xfm = raw_df["xFM"].to_numpy().copy()

        enriched = attach_scout_indicators(
            raw_df,
            voti_df=_sample_voti_df(),
            storico_df=_sample_storico_df(),
            league_size=8,
            current_giornata=10,
        )

        # Nessuna mutazione sull'input
        pd.testing.assert_frame_equal(raw_df, original_snapshot)
        # Invarianza bit-a-bit di Overall e xFM
        np.testing.assert_array_equal(enriched["Overall"].to_numpy(), orig_overall)
        np.testing.assert_array_equal(enriched["xFM"].to_numpy(), orig_xfm)

        att1 = enriched[enriched["Nome"] == "Attaccante 1"].iloc[0]
        assert att1["Under/Over"] == pytest.approx(round(att1["FM"] - att1["xFM"], 2))
        assert att1["xMV"] == pytest.approx(att1["MV"])
        assert att1["MVnoB"] == pytest.approx(6.50)
        assert att1["Forma"] == pytest.approx(8.90)  # media ultime 5: (9.5+7.0+9.5+10.0+8.5)/5
        assert att1["Trend"] == pytest.approx(round(8.90 - att1["FM"], 2))
        assert att1["hMV"] == pytest.approx(6.40)  # (30*6.5 + 10*6.1)/40
        assert att1["hFM"] == pytest.approx(7.60)  # (30*7.8 + 10*7.0)/40
        assert att1["PCA"] == pytest.approx(att1["Qt.A"])
        assert att1["PMA"] == pytest.approx(att1["Qt.A"])
        assert att1["Slot"] == 1
        assert att1["Slot_label"] == "1 SLOT"
        assert att1["PV_pct"] == pytest.approx(100.0)
        assert att1["xPV_pct"] == pytest.approx(round(att1["xPV"] / 38.0 * 100.0, 1))

        # Slot > 1 per rank 9 e 10 su league_size = 8
        att9 = enriched[enriched["Nome"] == "Attaccante 9"].iloc[0]
        assert att9["Slot"] == 2
        assert att9["Slot_label"] == "2 SLOT"

        # Fallback nome normalizzato su MVnoB
        c1 = enriched[enriched["Nome"] == "Centrocampista 1"].iloc[0]
        assert c1["MVnoB"] == pytest.approx(6.20)
        assert c1["xPV"] == pytest.approx(round(10 + 28 * 0.90, 1))

        # Giocatore con PV == 0 e nessun storico
        d1 = enriched[enriched["Nome"] == "Difensore 1"].iloc[0]
        assert pd.isna(d1["MVnoB"])
        assert pd.isna(d1["hMV"])
        assert d1["PV_pct"] == pytest.approx(0.0)

    def test_empty_df_and_slot_cap_at_9(self) -> None:
        empty_out = attach_scout_indicators(pd.DataFrame(), league_size=8, current_giornata=10)
        for col in ("Under/Over", "xMV", "FIA", "xPV", "PCA", "PMA", "MVnoB", "Forma", "Trend", "hMV", "hFM", "Slot", "Slot_label", "PV_pct", "xPV_pct"):
            assert col in empty_out.columns

        big = pd.DataFrame(
            [
                {"Id": i, "R": "C", "Nome": f"C{i}", "Squadra": "Inter", "PV": 5, "MV": 6.0, "FM": 6.0, "xFM": 6.0, "Overall": 90.0 - i}
                for i in range(1, 20)
            ]
        )
        res = attach_scout_indicators(big, league_size=2, current_giornata=10)
        assert int(res["Slot"].max()) == 9
        assert res.loc[res["Slot"] == 9, "Slot_label"].iloc[0] == ">8 SLOT"


class TestFilterAndSortScout:
    def test_combined_filters_and_sorting(self) -> None:
        enriched = attach_scout_indicators(
            _sample_master_df(),
            voti_df=_sample_voti_df(),
            storico_df=_sample_storico_df(),
            league_size=8,
            current_giornata=10,
        )

        # Filtro combinato ruolo + slot + squadra + pv% + fm + xfm + mvnob
        f1 = filter_and_sort_scout_df(
            enriched,
            roles=["A"],
            search="Attaccante",
            slots=[1],
            teams=["Inter"],
            min_pv_pct=75,
            min_xpv_pct=75,
            min_fm=6.75,
            min_xfm=6.50,
            min_mvnob=6.25,
            sort_by="FM",
            ascending=False,
        )
        assert f1["Nome"].tolist() == ["Attaccante 1"]

        # Ordinamento ascendente per Overall
        f2 = filter_and_sort_scout_df(
            enriched,
            roles=["A"],
            sort_by="Overall",
            ascending=True,
        )
        assert f2.iloc[0]["Nome"] == "Attaccante 10"
        assert f2.iloc[-1]["Nome"] == "Attaccante 1"
