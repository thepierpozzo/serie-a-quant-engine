"""Test unitari offline per engine/model_backtest.py (v5.2 — Fase 3)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import engine
from engine.model_backtest import compute_model_backtest


def _make_synth_df() -> pd.DataFrame:
    rows = [
        {"Nome": "P1", "R": "P", "Squadra": "Club A", "PV": 10, "xFM": 5.8, "FM": 6.0},
        {"Nome": "P2", "R": "P", "Squadra": "Club B", "PV": 10, "xFM": 6.0, "FM": 5.9},
        {"Nome": "P3", "R": "P", "Squadra": "Club C", "PV": 8, "xFM": 5.5, "FM": 5.5},
        {"Nome": "D1", "R": "D", "Squadra": "Club A", "PV": 12, "xFM": 6.2, "FM": 6.4},
        {"Nome": "D2", "R": "D", "Squadra": "Club B", "PV": 11, "xFM": 6.4, "FM": 6.1},
        {"Nome": "D3", "R": "D", "Squadra": "Club C", "PV": 9, "xFM": 6.0, "FM": 6.2},
        {"Nome": "C1", "R": "C", "Squadra": "Club A", "PV": 12, "xFM": 6.8, "FM": 7.6},  # underest +0.80
        {"Nome": "C2", "R": "C", "Squadra": "Club B", "PV": 12, "xFM": 7.0, "FM": 6.9},
        {"Nome": "C3", "R": "C", "Squadra": "Club C", "PV": 10, "xFM": 6.5, "FM": 6.3},
        {"Nome": "A1", "R": "A", "Squadra": "Club A", "PV": 12, "xFM": 8.0, "FM": 7.0},  # overest -1.00
        {"Nome": "A2", "R": "A", "Squadra": "Club B", "PV": 10, "xFM": 7.5, "FM": 7.3},
        {"Nome": "A3", "R": "A", "Squadra": "Club C", "PV": 2, "xFM": 7.0, "FM": 7.0},   # escluso con min_pv=5
        {"Nome": "Z0", "R": "A", "Squadra": "Club D", "PV": 0, "xFM": 7.2, "FM": 0.0},   # escluso FM == 0
    ]
    return pd.DataFrame(rows)


class TestModelBacktest:
    def test_exact_metrics_roles_tiers_outliers_and_non_mutation(self) -> None:
        df = _make_synth_df()
        df_copy = df.copy(deep=True)

        res = compute_model_backtest(df, min_pv=5, top_outliers=3)
        pd.testing.assert_frame_equal(df, df_copy)

        ov = res["overall"]
        assert ov["n_players"] == 11
        assert ov["min_pv_used"] == 5

        sub = df[(df["PV"] >= 5) & (df["FM"] > 0)]
        errs = sub["FM"] - sub["xFM"]
        assert ov["mae"] == pytest.approx(float(errs.abs().mean()), abs=1e-3)
        assert ov["rmse"] == pytest.approx(float((errs ** 2).mean() ** 0.5), abs=1e-3)
        assert ov["bias"] == pytest.approx(float(errs.mean()), abs=1e-3)
        assert ov["within_025_pct"] == pytest.approx(float((errs.abs() <= 0.25).mean() * 100.0), abs=0.1)
        assert ov["within_050_pct"] == pytest.approx(float((errs.abs() <= 0.50).mean() * 100.0), abs=0.1)
        assert ov["pearson_r"] is not None and ov["pearson_r"] > 0.7

        assert [r["role"] for r in res["by_role"]] == ["P", "D", "C", "A"]
        assert {t["tier"] for t in res["by_tier"]} == {"Top", "Titolari", "Rotazione"}

        assert res["top_overestimated"][0]["Nome"] == "A1"
        assert res["top_overestimated"][0]["Errore"] == pytest.approx(-1.0, abs=1e-2)
        assert res["top_underestimated"][0]["Nome"] == "C1"
        assert res["top_underestimated"][0]["Errore"] == pytest.approx(0.8, abs=1e-2)

        assert list(res["scatter_df"].columns) == ["Nome", "R", "Squadra", "PV", "xFM", "FM", "Errore"]
        assert len(res["scatter_df"]) == 11
        assert isinstance(res["calibration_hint"], str) and len(res["calibration_hint"]) > 10

    def test_small_sample_fallback_and_zero_variance_pearson(self) -> None:
        df_small = pd.DataFrame(
            [
                {"Nome": f"P{i}", "R": "C", "Squadra": "Club", "PV": 2, "xFM": 6.5, "FM": 6.5}
                for i in range(5)
            ]
        )
        res = compute_model_backtest(df_small, min_pv=5)
        assert res["overall"]["min_pv_used"] == 1
        assert res["overall"]["n_players"] == 5
        assert res["overall"]["mae"] == 0.0
        assert res["overall"]["bias"] == 0.0
        assert res["overall"]["pearson_r"] is None

    def test_empty_and_demo_dataset_and_export(self) -> None:
        assert hasattr(engine, "compute_model_backtest")
        empty = compute_model_backtest(pd.DataFrame(), min_pv=5)
        assert empty["overall"]["n_players"] == 0

        demo_df = pd.read_parquet(Path("data/demo/master_listone_demo.parquet"))
        res_demo = compute_model_backtest(demo_df, min_pv=5, top_outliers=5)
        assert res_demo["overall"]["n_players"] >= 50
        assert len(res_demo["top_overestimated"]) == 5
        assert len(res_demo["top_underestimated"]) == 5
