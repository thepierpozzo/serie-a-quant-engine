"""Test unitari e di integrazione per engine/metrics.py e weekly_update."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import pytest

from engine.ingestion import (
    DEFAULT_LISTONE_PATH,
    load_listone,
    load_storico,
    load_voti_giornate,
)
from engine.metrics import (
    FIA_CLIP_LIMIT,
    ROLE_ORDER,
    compute_all_metrics,
    compute_fia,
    compute_forma_and_trend,
    compute_overall,
    compute_pca_classic,
    normalize_coach_name,
)

_HAS_LOCAL_LISTONE = DEFAULT_LISTONE_PATH.exists()


@pytest.fixture(scope="module")
def real_metrics_bundle() -> tuple[pd.DataFrame, dict[str, object]]:
    if not _HAS_LOCAL_LISTONE:
        pytest.skip("Local private dataset not present on CI")
    listone_df = load_listone()
    storico_df = load_storico()
    voti_df = load_voti_giornate()
    return compute_all_metrics(
        listone_df=listone_df,
        storico_df=storico_df,
        voti_giornate_df=voti_df,
        budget_asta=500,
        num_squadre=8,
    )


@pytest.mark.skipif(not _HAS_LOCAL_LISTONE, reason="Local private dataset not present on CI")
class TestRealDatasetMetrics:
    def test_required_columns_and_no_nans(
        self, real_metrics_bundle: tuple[pd.DataFrame, dict[str, object]]
    ) -> None:
        df, meta = real_metrics_bundle
        assert len(df) >= 500
        assert 1 <= int(meta["G"]) <= 38
        assert meta["understat_active"] is False

        no_nan_cols = [
            "MV",
            "FM",
            "PV",
            "hMV",
            "hFM",
            "Forma",
            "Forma_grezza",
            "Trend",
            "FIA",
            "xMV",
            "xFM",
            "Under/Over",
            "xPV",
            "giornate_giocate",
            "pv_ratio",
            "titolarita_pct",
            "PCA Classic",
            "Overall",
        ]
        for col in no_nan_cols:
            assert col in df.columns, f"Colonna mancante: {col}"
            assert not df[col].isna().any(), f"Trovati NaN in {col}"

        assert "PMA Classic" in df.columns
        assert df["PMA Classic"].isna().all()
        assert (df["FIA"].abs() <= FIA_CLIP_LIMIT + 1e-6).all()
        assert (df["FIA"].abs() > 1e-6).any()

    def test_ranges_and_sorting(
        self, real_metrics_bundle: tuple[pd.DataFrame, dict[str, object]]
    ) -> None:
        df, _ = real_metrics_bundle

        assert (df["Overall"] >= 40.0).all() and (df["Overall"] <= 99.0).all()
        assert (df["Forma"] >= 0.0).all() and (df["Forma"] <= 100.0).all()
        assert (df["xPV"] >= 0.0).all() and (df["xPV"] <= 38.0).all()
        assert (df["pv_ratio"] >= 0.0).all() and (df["pv_ratio"] <= 1.0).all()
        assert (df["titolarita_pct"] >= 0.0).all() and (df["titolarita_pct"] <= 100.0).all()
        assert (df["giornate_giocate"] >= 1).all() and (df["giornate_giocate"] <= 38).all()

        # Verifica ordinamento per ruolo (P, D, C, A) e Overall decrescente intra-ruolo
        role_indices = [ROLE_ORDER.index(r) for r in df["R"]]
        assert role_indices == sorted(role_indices)

        for role in ROLE_ORDER:
            role_overall = df[df["R"] == role]["Overall"].to_numpy()
            assert np.all(role_overall[:-1] >= role_overall[1:]), (
                f"Overall non decrescente per il ruolo {role}"
            )
            # La sigmoide evita ex-aequo schiacciati al tetto 99.0 tra i top di reparto
            assert (df[df["R"] == role]["Overall"].head(3) < 99.0).all()
            assert (df[df["R"] == role]["Forma"].head(3) < 100.0).all()

    def test_goalkeeper_xpv_weight_higher_than_outfield(self) -> None:
        from engine.metrics import compute_overall

        # Due giocatori identici tranne xPV (35 vs 15), testati prima come P e poi come D
        base_rows = [
            {"R": "P", "PV": 13, "xFM": 5.3, "FM": 5.3, "hFM": 5.3, "xPV": 35.0, "Forma": 60.0, "FIA": 0.0},
            {"R": "P", "PV": 6, "xFM": 5.3, "FM": 5.3, "hFM": 5.3, "xPV": 15.0, "Forma": 60.0, "FIA": 0.0},
            {"R": "P", "PV": 10, "xFM": 5.0, "FM": 5.0, "hFM": 5.0, "xPV": 25.0, "Forma": 50.0, "FIA": 0.0},
            {"R": "P", "PV": 10, "xFM": 4.8, "FM": 4.8, "hFM": 4.8, "xPV": 22.0, "Forma": 45.0, "FIA": 0.0},
            {"R": "P", "PV": 10, "xFM": 5.6, "FM": 5.6, "hFM": 5.6, "xPV": 28.0, "Forma": 65.0, "FIA": 0.0},
        ]
        df_p = pd.DataFrame(base_rows)
        df_d = df_p.copy()
        df_d["R"] = "D"

        ov_p = compute_overall(df_p, current_g=13)
        ov_d = compute_overall(df_d, current_g=13)
        # Lo stacco di Overall tra xPV=35 e xPV=15 è maggiore per P (w_xpv=0.25) che per D (w_xpv=0.15)
        assert (ov_p.iloc[0] - ov_p.iloc[1]) > (ov_d.iloc[0] - ov_d.iloc[1])

    def test_under_over_sign_coherence(
        self, real_metrics_bundle: tuple[pd.DataFrame, dict[str, object]]
    ) -> None:
        df, _ = real_metrics_bundle

        active = df[df["PV"] > 0]
        diff = active["FM"] - active["xFM"]
        assert np.allclose(active["Under/Over"], diff, atol=1e-2)
        assert (active.loc[diff > 0.01, "Under/Over"] > 0).all()
        assert (active.loc[diff < -0.01, "Under/Over"] < 0).all()

        inactive = df[df["PV"] == 0]
        assert (inactive["Under/Over"] == 0.0).all()

    def test_pv_zero_and_trend_rules(
        self, real_metrics_bundle: tuple[pd.DataFrame, dict[str, object]]
    ) -> None:
        df, _ = real_metrics_bundle

        # Trend == 0.0 quando PV < 3
        low_pv = df[df["PV"] < 3]
        assert len(low_pv) > 0
        assert (low_pv["Trend"] == 0.0).all()

        # Nessun giocatore con PV == 0 nella Top 5 di ciascun ruolo
        for role in ROLE_ORDER:
            top5 = df[df["R"] == role].head(5)
            assert (top5["PV"] > 0).all(), f"Giocatore PV==0 nella Top 5 di {role}"

        # Media Overall dei PV==0 significativamente inferiore a quella dei titolari PV>=8
        mean_ov_zero = df[df["PV"] == 0]["Overall"].mean()
        mean_ov_starters = df[df["PV"] >= 8]["Overall"].mean()
        assert mean_ov_zero < mean_ov_starters - 15.0

    def test_pca_classic_budget_and_floor(
        self, real_metrics_bundle: tuple[pd.DataFrame, dict[str, object]]
    ) -> None:
        df, _ = real_metrics_bundle
        pca_500 = df["PCA Classic"]

        # Tutti i giocatori con PCA > 0 hanno prezzo >= 1
        assert (pca_500[pca_500 > 0] >= 1.0).all()
        # Somma complessiva prossima a num_squadre * budget_asta (4000)
        assert pca_500.sum() == pytest.approx(4000.0, rel=0.02)

        # Raddoppiando il budget raddoppia il totale PCA
        pca_1000 = compute_pca_classic(df, budget_asta=1000, num_squadre=8)
        assert pca_1000.sum() == pytest.approx(8000.0, rel=0.02)
        assert pca_1000.max() > pca_500.max() * 1.8


class TestDemoAndSyntheticMetricsInvariants:
    """Verifica su dataset demo (sempre disponibile su CI) tutti gli invarianti principali delle metriche."""

    def test_demo_dataset_required_columns_ranges_and_pca_invariants(self) -> None:
        demo_path = Path("data/demo/master_listone_demo.parquet")
        assert demo_path.exists()
        df = pd.read_parquet(demo_path)
        assert len(df) >= 200

        no_nan_cols = [
            "MV",
            "FM",
            "PV",
            "hMV",
            "hFM",
            "Forma",
            "Forma_grezza",
            "Trend",
            "FIA",
            "xMV",
            "xFM",
            "Under/Over",
            "xPV",
            "PCA Classic",
            "Overall",
        ]
        for col in no_nan_cols:
            assert col in df.columns, f"Colonna mancante: {col}"
            assert not df[col].isna().any(), f"Trovati NaN in {col}"

        assert (df["Overall"] >= 40.0).all() and (df["Overall"] <= 99.0).all()
        assert (df["Forma"] >= 0.0).all() and (df["Forma"] <= 100.0).all()
        assert (df["xPV"] >= 0.0).all() and (df["xPV"] <= 38.0).all()

        # Ordinamento per ruolo e Overall decrescente
        role_indices = [ROLE_ORDER.index(r) for r in df["R"]]
        assert role_indices == sorted(role_indices)
        for role in ROLE_ORDER:
            role_overall = df[df["R"] == role]["Overall"].to_numpy()
            assert np.all(role_overall[:-1] >= role_overall[1:])
            assert (df[df["R"] == role]["PV"].head(5) > 0).all()

        # Coerenza segno Under/Over
        active = df[df["PV"] > 0]
        assert np.allclose(active["Under/Over"], active["FM"] - active["xFM"], atol=1e-2)
        assert (df[df["PV"] == 0]["Under/Over"] == 0.0).all()
        assert (df[df["PV"] < 3]["Trend"] == 0.0).all()

        # Floor e somma PCA Classic
        pca_500 = df["PCA Classic"]
        assert (pca_500[pca_500 > 0] >= 1.0).all()
        assert pca_500.sum() == pytest.approx(4000.0, rel=0.03)
        pca_1000 = compute_pca_classic(df, budget_asta=1000, num_squadre=8)
        assert pca_1000.sum() == pytest.approx(8000.0, rel=0.03)
        assert pca_1000.max() > pca_500.max() * 1.8

    def test_goalkeeper_xpv_weight_higher_than_outfield_ci(self) -> None:
        base_rows = [
            {"R": "P", "PV": 13, "xFM": 5.3, "FM": 5.3, "hFM": 5.3, "xPV": 35.0, "Forma": 60.0, "FIA": 0.0},
            {"R": "P", "PV": 6, "xFM": 5.3, "FM": 5.3, "hFM": 5.3, "xPV": 15.0, "Forma": 60.0, "FIA": 0.0},
            {"R": "P", "PV": 10, "xFM": 5.0, "FM": 5.0, "hFM": 5.0, "xPV": 25.0, "Forma": 50.0, "FIA": 0.0},
            {"R": "P", "PV": 10, "xFM": 4.8, "FM": 4.8, "hFM": 4.8, "xPV": 22.0, "Forma": 45.0, "FIA": 0.0},
            {"R": "P", "PV": 10, "xFM": 5.6, "FM": 5.6, "hFM": 5.6, "xPV": 28.0, "Forma": 65.0, "FIA": 0.0},
        ]
        df_p = pd.DataFrame(base_rows)
        df_d = df_p.copy()
        df_d["R"] = "D"

        ov_p = compute_overall(df_p, current_g=13)
        ov_d = compute_overall(df_d, current_g=13)
        assert (ov_p.iloc[0] - ov_p.iloc[1]) > (ov_d.iloc[0] - ov_d.iloc[1])


class TestUnderstatAndFallbackBranches:
    def _make_synthetic_listone(self, with_understat: bool) -> pd.DataFrame:
        rows = [
            # Attaccante sfortunato: tanti xG (9.0) ma pochi gol reali -> FM bassa (6.3), buy-low
            {
                "Id": 1,
                "R": "A",
                "Nome": "Sfortunato",
                "Squadra": "Inter",
                "Pv": 10,
                "Mv": 6.20,
                "Fm": 6.30,
                "Gf": 1,
                "Gs": 0,
                "Rp": 0,
                "Ass": 0,
                "Amm": 1,
                "Esp": 0,
                "Au": 0,
                "xG": 9.0 if with_understat else np.nan,
                "xA": 2.0 if with_understat else np.nan,
                "npxG": 8.2 if with_understat else np.nan,
                "time": 900.0 if with_understat else np.nan,
                "yellow_cards": 1.0 if with_understat else np.nan,
                "red_cards": 0.0 if with_understat else np.nan,
            },
            # Attaccante fortunato: pochi xG (1.5) ma tanti gol -> FM altissima (9.0), sell-high
            {
                "Id": 2,
                "R": "A",
                "Nome": "Fortunato",
                "Squadra": "Milan",
                "Pv": 10,
                "Mv": 6.40,
                "Fm": 9.00,
                "Gf": 8,
                "Gs": 0,
                "Rp": 0,
                "Ass": 2,
                "Amm": 0,
                "Esp": 0,
                "Au": 0,
                "xG": 1.5 if with_understat else np.nan,
                "xA": 0.5 if with_understat else np.nan,
                "npxG": 1.5 if with_understat else np.nan,
                "time": 900.0 if with_understat else np.nan,
                "yellow_cards": 0.0 if with_understat else np.nan,
                "red_cards": 0.0 if with_understat else np.nan,
            },
            # Attaccante normale per stabilizzare media ruolo
            {
                "Id": 3,
                "R": "A",
                "Nome": "Regolare",
                "Squadra": "Roma",
                "Pv": 10,
                "Mv": 6.10,
                "Fm": 7.10,
                "Gf": 3,
                "Gs": 0,
                "Rp": 0,
                "Ass": 1,
                "Amm": 1,
                "Esp": 0,
                "Au": 0,
                "xG": 3.2 if with_understat else np.nan,
                "xA": 1.1 if with_understat else np.nan,
                "npxG": 3.2 if with_understat else np.nan,
                "time": 880.0 if with_understat else np.nan,
                "yellow_cards": 1.0 if with_understat else np.nan,
                "red_cards": 0.0 if with_understat else np.nan,
            },
            # Esordiente con PV == 0 e nessun dato storico né Understat
            {
                "Id": 4,
                "R": "A",
                "Nome": "EsordienteZero",
                "Squadra": "Como",
                "Pv": 0,
                "Mv": 0.0,
                "Fm": 0.0,
                "Gf": 0,
                "Gs": 0,
                "Rp": 0,
                "Ass": 0,
                "Amm": 0,
                "Esp": 0,
                "Au": 0,
                "xG": np.nan,
                "xA": np.nan,
                "npxG": np.nan,
                "time": np.nan,
                "yellow_cards": np.nan,
                "red_cards": np.nan,
            },
        ]
        return pd.DataFrame(rows)

    def test_understat_active_formula_buy_low_and_sell_high(self) -> None:
        df_in = self._make_synthetic_listone(with_understat=True)
        out, meta = compute_all_metrics(df_in, storico_df=None, voti_giornate_df=None, current_g=10)

        assert meta["understat_active"] is True
        by_name = out.set_index("Nome")

        # Sfortunato: xBonus90 = (3*9 + 1*2 - 0.5*1)/10 = 2.85 -> FM_expected = 6.20 + 2.85 = 9.05
        # Con w_s = 0.5 e prior ruolo ~7.47 -> xFM > 8.0 >> FM (6.30) -> Under/Over nettamente negativo!
        assert by_name.loc["Sfortunato", "xFM"] > 7.8
        assert by_name.loc["Sfortunato", "Under/Over"] < -1.5

        # Fortunato: xBonus90 = (3*1.5 + 1*0.5)/10 = 0.50 -> FM_expected = 6.40 + 0.50 = 6.90
        # xFM < FM (9.00) -> Under/Over nettamente positivo!
        assert by_name.loc["Fortunato", "xFM"] < 7.5
        assert by_name.loc["Fortunato", "Under/Over"] > 1.5

        # EsordienteZero: nessun NaN, Overall basso e in [40, 99]
        assert not pd.isna(by_name.loc["EsordienteZero", "xFM"])
        assert not pd.isna(by_name.loc["EsordienteZero", "Overall"])
        assert 40.0 <= by_name.loc["EsordienteZero", "Overall"] <= 60.0
        assert by_name.loc["EsordienteZero", "Under/Over"] == 0.0

    def test_understat_fallback_branch_no_nans(self) -> None:
        df_in = self._make_synthetic_listone(with_understat=False)
        out, meta = compute_all_metrics(df_in, storico_df=None, voti_giornate_df=None, current_g=10)

        assert meta["understat_active"] is False
        assert not out[["xMV", "xFM", "Under/Over", "xPV", "Overall"]].isna().any().any()

        by_name = out.set_index("Nome")
        # In fallback: Fortunato (FM=9.0 >> prior) regredisce -> Under/Over positivo
        assert by_name.loc["Fortunato", "Under/Over"] > 0.5
        # Sfortunato (FM=6.3 < prior) regredisce verso l'alto -> Under/Over negativo
        assert by_name.loc["Sfortunato", "Under/Over"] < -0.2

    def test_optional_coaches_map_and_pma_csv(self, tmp_path: Path) -> None:
        df_in = self._make_synthetic_listone(with_understat=False)

        storico = pd.DataFrame(
            [
                {"Id": 101, "R": "A", "Nome": "OldA1", "Squadra": "Inter", "Pv": 30, "Mv": 6.5, "Fm": 8.5, "Anno": 2025, "Stagione": "2025_26"},
                {"Id": 102, "R": "A", "Nome": "OldA2", "Squadra": "Milan", "Pv": 30, "Mv": 6.0, "Fm": 6.5, "Anno": 2025, "Stagione": "2025_26"},
            ]
        )
        coaches_csv = tmp_path / "coaches_map.csv"
        pd.DataFrame(
            [
                {"Squadra": "Inter", "Anno": 2025, "Allenatore": "CoachOffensivo"},
                {"Squadra": "Milan", "Anno": 2025, "Allenatore": "CoachDifensivo"},
            ]
        ).to_csv(coaches_csv, index=False)

        pma_csv = tmp_path / "aste_pma.csv"
        pd.DataFrame(
            [
                {"Id": 1, "Nome": "Sfortunato", "PMA Classic": 75.0},
                {"Id": 2, "Nome": "Fortunato", "PMA Classic": 110.0},
            ]
        ).to_csv(pma_csv, index=False)

        out, _ = compute_all_metrics(
            df_in,
            storico_df=storico,
            voti_giornate_df=None,
            current_g=10,
            coaches_map_path=coaches_csv,
            pma_path=pma_csv,
        )
        by_name = out.set_index("Nome")
        assert by_name.loc["Sfortunato", "FIA"] > 0.0
        assert by_name.loc["Fortunato", "FIA"] < 0.0
        assert by_name.loc["Sfortunato", "PMA Classic"] == pytest.approx(75.0)
        assert by_name.loc["Fortunato", "PMA Classic"] == pytest.approx(110.0)
        assert pd.isna(by_name.loc["Regolare", "PMA Classic"])

    def test_fia_with_stagione_coaches_map_and_club_change(self, tmp_path: Path) -> None:
        """Verifica FIA con formato `Stagione,Squadra,Allenatore`, righe segnaposto vuote
        e allenatore che cambia squadra tra 2025_26 e 2026_27."""
        df_in = self._make_synthetic_listone(with_understat=False)
        # In 2025_26 CoachTop allenava la Roma (attaccanti con FM=8.5 >> media 7.5);
        # in 2026_27 CoachTop passa all'Inter (dove gioca 'Sfortunato') -> FIA positivo!
        storico = pd.DataFrame(
            [
                {"Id": 201, "R": "A", "Nome": "AttRoma", "Squadra": "Roma", "Pv": 30, "Mv": 6.5, "Fm": 8.5, "Anno": 2025, "Stagione": "2025_26"},
                {"Id": 202, "R": "A", "Nome": "AttMilan", "Squadra": "Milan", "Pv": 30, "Mv": 6.0, "Fm": 6.5, "Anno": 2025, "Stagione": "2025_26"},
            ]
        )
        coaches_csv = tmp_path / "coaches_map.csv"
        coaches_csv.write_text(
            "\n".join(
                [
                    "Stagione,Squadra,Allenatore",
                    "2026_27,Inter,CoachTop",
                    "2026_27,Milan,CoachBasso",
                    "2025_26,Roma,CoachTop",
                    "2025_26,Milan,CoachBasso",
                    "2024_25,Roma,",  # riga segnaposto vuota: deve essere ignorata senza errori
                ]
            ),
            encoding="utf-8",
        )
        out, _ = compute_all_metrics(
            df_in,
            storico_df=storico,
            voti_giornate_df=None,
            current_g=10,
            coaches_map_path=coaches_csv,
        )
        by_name = out.set_index("Nome")
        # Excess = +1.0, n = 30 -> shrinkage = 30 / (30 + 60) = 1/3 -> FIA = +0.3333
        assert by_name.loc["Sfortunato", "FIA"] == pytest.approx(1.0 * (30.0 / 90.0), abs=1e-3)
        assert by_name.loc["Fortunato", "FIA"] == pytest.approx(-1.0 * (30.0 / 90.0), abs=1e-3)
        # Squadra senza allenatore storico compilato (Como) -> 0.0
        assert by_name.loc["EsordienteZero", "FIA"] == pytest.approx(0.0)

    def test_pma_flexible_semicolon_budget_scaling_and_fuzzy_matching(self, tmp_path: Path) -> None:
        listone_sub = pd.DataFrame(
            [
                {"Id": 2764, "R": "A", "Nome": "Martinez L.", "Squadra": "Inter", "Pv": 10, "Mv": 6.6, "Fm": 8.5},
                {"Id": 6875, "R": "C", "Nome": "Paz N.", "Squadra": "Como", "Pv": 12, "Mv": 6.4, "Fm": 7.7},
                {"Id": 5734, "R": "A", "Nome": "Soulè", "Squadra": "Roma", "Pv": 12, "Mv": 6.5, "Fm": 7.9},
            ]
        )
        pma_csv = tmp_path / "aste_pma.csv"
        # Separatore ';', virgole decimali, nomi estesi da matchare con rapidfuzz, scala Budget=1000 -> 500
        pma_csv.write_text(
            "Calciatore;Squadra;Prezzo Medio;Budget\n"
            "Lautaro Martínez;Inter;360,0;1000\n"
            "Nico Paz;Como;171,0;1000\n"
            "Matias Soule;Roma;120,0;1000\n",
            encoding="utf-8",
        )
        out, _ = compute_all_metrics(
            listone_sub,
            storico_df=None,
            voti_giornate_df=None,
            current_g=12,
            budget_asta=500,
            pma_path=pma_csv,
        )
        by_name = out.set_index("Nome")
        assert by_name.loc["Martinez L.", "PMA Classic"] == pytest.approx(180.0)
        assert by_name.loc["Paz N.", "PMA Classic"] == pytest.approx(85.5)
        assert by_name.loc["Soulè", "PMA Classic"] == pytest.approx(60.0)

    def test_init_coaches_template_no_overwrite(self, tmp_path: Path) -> None:
        from scripts.init_coaches_template import build_coaches_template

        teams_20 = [f"Club_{i:02d}" for i in range(1, 21)]
        voti_dir = tmp_path / "voti_giornate"
        voti_dir.mkdir(parents=True, exist_ok=True)
        wb_v = openpyxl.Workbook()
        ws_v = wb_v.active
        ws_v.title = "Fantacalcio"
        for hdr in ("Voti sintetici", "Riga 2", "Riga 3", None):
            ws_v.append([hdr])
        for idx, tm in enumerate(teams_20, start=1):
            ws_v.append([tm])
            ws_v.append(["Cod.", "Ruolo", "Nome", "Voto", "Gf", "Gs", "Rp", "Rs", "Rf", "Au", "Amm", "Esp", "Ass"])
            ws_v.append([idx, "A", f"Player_{idx}", 6.5, 0, 0, 0, 0, 0, 0, 0, 0, 0])
            ws_v.append([900 + idx, "ALL", f"Coach_{idx}", 6.5, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        wb_v.save(voti_dir / "g13.xlsx")
        wb_v.close()

        storico_dir = tmp_path / "storico_serie_a"
        storico_dir.mkdir(parents=True, exist_ok=True)
        for season in ("2023_24", "2024_25", "2025_26"):
            wb_s = openpyxl.Workbook()
            ws_s = wb_s.active
            ws_s.title = "Tutti"
            ws_s.append([f"Statistiche {season}"])
            ws_s.append(["Id", "R", "Rm", "Nome", "Squadra", "Pv", "Mv", "Fm", "Gf", "Gs", "Rp", "Rc", "R+", "R-", "Ass", "Amm", "Esp", "Au"])
            for idx, tm in enumerate(teams_20, start=1):
                ws_s.append([idx, "A", "Pc", f"Hist_{idx}", tm, 20, 6.2, 7.0, 5, 0, 0, 0, 0, 0, 2, 1, 0, 0])
            wb_s.save(storico_dir / f"{season}.xlsx")
            wb_s.close()

        out_csv = tmp_path / "coaches_map.csv"
        path1, df1, written1 = build_coaches_template(
            output_path=out_csv,
            voti_dir=voti_dir,
            storico_dir=storico_dir,
            force=False,
        )
        assert written1 is True
        assert path1.exists()
        assert len(df1[df1["Stagione"] == "2026_27"]) == 20
        assert len(df1[df1["Stagione"] != "2026_27"]) == 60

        # Modifica simulata dall'utente: una seconda chiamata senza force=True non deve sovrascrivere
        out_csv.write_text("Stagione,Squadra,Allenatore\n2026_27,Inter,ModificatoUtente\n", encoding="utf-8")
        _, df2, written2 = build_coaches_template(
            output_path=out_csv,
            voti_dir=voti_dir,
            storico_dir=storico_dir,
            force=False,
        )
        assert written2 is False
        assert df2.loc[0, "Allenatore"] == "ModificatoUtente"

    def test_missing_time_falls_back_to_pv_times_75(self) -> None:
        df_in = self._make_synthetic_listone(with_understat=True)
        # Rimuove i minuti solo per 'Sfortunato': deve usare PV*75=750 senza cadere nel fallback conservativo
        df_in.loc[df_in["Nome"] == "Sfortunato", "time"] = np.nan
        df_in["advanced_source"] = "fotmob_live"

        out, meta = compute_all_metrics(df_in, storico_df=None, voti_giornate_df=None, current_g=10)
        assert meta["understat_active"] is True
        assert meta["advanced_source"] == "fotmob_live"

        by_name = out.set_index("Nome")
        # Con time=PV*75=750, xBonus per partita = (3*9 + 1*2 - 0.5*1)/10 = 2.85 -> FM_expected = 9.05 -> xFM > 7.8
        assert by_name.loc["Sfortunato", "xFM"] > 7.8
        assert by_name.loc["Sfortunato", "Under/Over"] < -1.5

    def test_goalkeeper_xga_from_fotmob_drives_under_over(self) -> None:
        gk_df = pd.DataFrame(
            [
                {
                    "Id": 10,
                    "R": "P",
                    "Nome": "PortiereFortunato",
                    "Squadra": "Lazio",
                    "Pv": 13,
                    "Mv": 6.40,
                    "Fm": 5.63,  # 10 gol subiti
                    "Gs": 10,
                    "Rp": 0,
                    "Amm": 0,
                    "Esp": 0,
                    "xG": 0.0,
                    "xA": 0.0,
                    "xGA": 16.8,  # goals_conceded 10 + goals_prevented 6.8 -> attesi molti più gol subiti
                    "time": 1170.0,
                    "advanced_source": "fotmob_live",
                },
                {
                    "Id": 11,
                    "R": "P",
                    "Nome": "PortiereSfortunato",
                    "Squadra": "Fiorentina",
                    "Pv": 13,
                    "Mv": 6.10,
                    "Fm": 3.87,  # 29 gol subiti
                    "Gs": 29,
                    "Rp": 0,
                    "Amm": 0,
                    "Esp": 0,
                    "xG": 0.0,
                    "xA": 0.0,
                    "xGA": 25.0,  # goals_conceded 29 + goals_prevented -4.0 -> meno gol attesi
                    "time": 1124.0,
                    "advanced_source": "fotmob_live",
                },
                {
                    "Id": 12,
                    "R": "P",
                    "Nome": "PortiereMedio",
                    "Squadra": "Milan",
                    "Pv": 13,
                    "Mv": 6.20,
                    "Fm": 5.10,
                    "Gs": 14,
                    "Rp": 0,
                    "Amm": 0,
                    "Esp": 0,
                    "xG": 0.0,
                    "xA": 0.0,
                    "xGA": 15.0,
                    "time": 1170.0,
                    "advanced_source": "fotmob_live",
                },
            ]
        )
        out, meta = compute_all_metrics(gk_df, storico_df=None, voti_giornate_df=None, current_g=13)
        assert meta["understat_active"] is True
        assert meta["advanced_source"] == "fotmob_live"
        by_name = out.set_index("Nome")
        assert by_name.loc["PortiereFortunato", "Under/Over"] > 0.3
        assert by_name.loc["PortiereSfortunato", "Under/Over"] < -0.3


class TestCoachNormalizationFiaAndSampleReliability:
    def test_normalize_coach_name_accents_prefixes_and_homonyms(self) -> None:
        assert normalize_coach_name("Cesc Fàbregas") == "fabregas"
        assert normalize_coach_name("Fabregas") == "fabregas"
        assert normalize_coach_name("Ivan Jurić") == "juric"
        assert normalize_coach_name("Juric") == "juric"
        assert normalize_coach_name("Kosta Runjaić") == "runjaic"
        assert normalize_coach_name("Runjaic") == "runjaic"
        assert normalize_coach_name("Gian Piero Gasperini") == "gasperini"
        assert normalize_coach_name("GASPERINI") == "gasperini"

        # Prefissi nobiliari / composti
        assert normalize_coach_name("Eusebio Di Francesco") == "di francesco"
        assert normalize_coach_name("DI FRANCESCO") == "di francesco"
        assert normalize_coach_name("Roberto D'Aversa") == "d'aversa"
        assert normalize_coach_name("Roberto D’Aversa") == "d'aversa"
        assert normalize_coach_name("D'AVERSA") == "d'aversa"
        assert normalize_coach_name("Daniele De Rossi") == "de rossi"
        assert normalize_coach_name("DE ROSSI") == "de rossi"
        assert normalize_coach_name("Marco Del Vecchio") == "del vecchio"
        assert normalize_coach_name("Andrea Della Rocca") == "della rocca"
        assert normalize_coach_name("Ruud van Nistelrooy") == "van nistelrooy"
        assert normalize_coach_name("Thomas von Heesen") == "von heesen"
        assert normalize_coach_name("Amorim R.") == "amorim"
        assert normalize_coach_name("Rúben Amorim") == "amorim"

        # Disambiguazione omonimi
        assert normalize_coach_name("Simone Inzaghi") == "inzaghi s"
        assert normalize_coach_name("Inzaghi S.") == "inzaghi s"
        assert normalize_coach_name("Filippo Inzaghi") == "inzaghi f"
        assert normalize_coach_name("Inzaghi F.") == "inzaghi f"
        assert normalize_coach_name("Simone Inzaghi") != normalize_coach_name("Filippo Inzaghi")

    def test_compute_fia_matches_fantacalcio_to_wikipedia_and_clips(self, tmp_path: Path) -> None:
        listone = pd.DataFrame(
            [
                {"Id": 1, "R": "A", "Nome": "AttRoma", "Squadra": "Roma", "Pv": 10, "Mv": 6.4, "Fm": 8.0},
                {"Id": 2, "R": "A", "Nome": "AttComo", "Squadra": "Como", "Pv": 10, "Mv": 6.3, "Fm": 7.5},
                {"Id": 3, "R": "A", "Nome": "AttSassuolo", "Squadra": "Sassuolo", "Pv": 10, "Mv": 6.0, "Fm": 6.5},
                {"Id": 4, "R": "A", "Nome": "AttMilan", "Squadra": "Milan", "Pv": 10, "Mv": 6.2, "Fm": 7.0},
                {"Id": 5, "R": "A", "Nome": "AttInter", "Squadra": "Inter", "Pv": 10, "Mv": 6.5, "Fm": 8.1},
                {"Id": 6, "R": "A", "Nome": "AttSalernitana", "Squadra": "Salernitana", "Pv": 10, "Mv": 5.8, "Fm": 6.0},
            ]
        )
        storico = pd.DataFrame(
            [
                # Gasperini all'Atalanta nel 2024_25 con attaccanti esplosivi (+2.5 sopra media -> clipped a +0.35)
                {"Id": 101, "R": "A", "Nome": "GaspA", "Squadra": "Atalanta", "Pv": 90, "Mv": 6.8, "Fm": 9.5, "Anno": 2024, "Stagione": "2024_25"},
                # Cesc Fàbregas al Como (+0.4 sopra media)
                {"Id": 102, "R": "A", "Nome": "FabA", "Squadra": "Como", "Pv": 60, "Mv": 6.3, "Fm": 7.4, "Anno": 2024, "Stagione": "2024_25"},
                # Roberto D'Aversa all'Empoli (-0.8 sotto media)
                {"Id": 103, "R": "A", "Nome": "DavA", "Squadra": "Empoli", "Pv": 60, "Mv": 5.8, "Fm": 6.2, "Anno": 2024, "Stagione": "2024_25"},
                # Simone Inzaghi all'Inter (+1.0) vs Filippo Inzaghi alla Salernitana (-1.5)
                {"Id": 104, "R": "A", "Nome": "SInzA", "Squadra": "Inter", "Pv": 60, "Mv": 6.5, "Fm": 8.0, "Anno": 2024, "Stagione": "2024_25"},
                {"Id": 105, "R": "A", "Nome": "FInzA", "Squadra": "Salernitana", "Pv": 60, "Mv": 5.6, "Fm": 5.5, "Anno": 2024, "Stagione": "2024_25"},
                # Squadre di controllo per stabilizzare media di lega ~7.0
                {"Id": 106, "R": "A", "Nome": "MidA", "Squadra": "Torino", "Pv": 150, "Mv": 6.0, "Fm": 7.0, "Anno": 2024, "Stagione": "2024_25"},
            ]
        )
        coaches_csv = tmp_path / "coaches_map.csv"
        coaches_csv.write_text(
            "\n".join(
                [
                    "Stagione,Squadra,Allenatore",
                    "2026_27,Roma,GASPERINI",
                    "2026_27,Como,Fabregas",
                    "2026_27,Sassuolo,D'AVERSA",
                    "2026_27,Milan,Amorim R.",
                    "2026_27,Inter,Inzaghi S.",
                    "2026_27,Salernitana,Inzaghi F.",
                    "2024_25,Atalanta,Gian Piero Gasperini",
                    "2024_25,Como,Cesc Fàbregas",
                    "2024_25,Empoli,Roberto D'Aversa",
                    "2024_25,Inter,Simone Inzaghi",
                    "2024_25,Salernitana,Filippo Inzaghi",
                ]
            ),
            encoding="utf-8",
        )

        fia = compute_fia(listone, storico_df=storico, coaches_map_path=coaches_csv)
        by_team = dict(zip(listone["Squadra"], fia))

        # Gasperini cambia club (Atalanta -> Roma), matchato e clippato a +0.35
        assert by_team["Roma"] == pytest.approx(FIA_CLIP_LIMIT)
        # Cesc Fàbregas (accenti) -> positivo
        assert 0.0 < by_team["Como"] <= FIA_CLIP_LIMIT
        # Roberto D'Aversa (apostrofo + cambio club Empoli -> Sassuolo) -> negativo
        assert -FIA_CLIP_LIMIT <= by_team["Sassuolo"] < 0.0
        # Amorim R. (esordiente senza storico) -> 0.0 esatto
        assert by_team["Milan"] == pytest.approx(0.0)
        # Omonimi Simone vs Filippo Inzaghi nettamente separati (segno opposto)
        assert by_team["Inter"] > 0.15
        assert by_team["Salernitana"] < -0.15

    def test_wikipedia_coaches_table_parser_prevalent_and_threshold(self) -> None:
        from scripts.init_coaches_template import (
            parse_wikipedia_coaches_table,
            select_prevalent_coach,
        )

        assert select_prevalent_coach("Gian Piero Gasperini") == "Gian Piero Gasperini"
        # Somma ritorni dello stesso tecnico: Dionisi 20 + 5 = 25 >= 15
        assert (
            select_prevalent_coach(
                "Alessio Dionisi (1ª-20ª) | Emiliano Bigica (21ª) | Alessio Dionisi (22ª-26ª) | Davide Ballardini (27ª-38ª)"
            )
            == "Alessio Dionisi"
        )
        # Nessun tecnico >= 15 giornate (12, 12, 14) -> stringa vuota
        assert (
            select_prevalent_coach(
                "Rudi Garcia (1ª-12ª) | Walter Mazzarri (13ª-20ª) | Francesco Calzona (21ª) | Walter Mazzarri (22ª-25ª) | Francesco Calzona (26ª-38ª)"
            )
            == ""
        )

        mock_html = """
        <h2><span id="Allenatori_e_primatisti">Allenatori e primatisti</span></h2>
        <table class="wikitable">
          <tr><th>Squadra</th><th>Allenatore</th><th>Giocatore</th></tr>
          <tr><td><a href="#">Como</a></td><td><a href="#">Cesc Fàbregas</a></td><td>Butez</td></tr>
          <tr><td><a href="#">Milan</a></td><td>Paulo Fonseca (1ª-8ª)<br/>Sérgio Conceição (9ª)<br/>Paulo Fonseca (10ª-18ª)<br/>Sérgio Conceição (19ª-38ª)<sup>[1]</sup></td><td>Maignan</td></tr>
          <tr><td><a href="#">Napoli</a></td><td>Rudi Garcia (1ª-12ª)<br/>Walter Mazzarri (13ª-20ª)<br/>Francesco Calzona (21ª)<br/>Walter Mazzarri (22ª-25ª)<br/>Francesco Calzona (26ª-38ª)</td><td>Lobotka</td></tr>
        </table>
        """
        parsed = parse_wikipedia_coaches_table(mock_html, min_matchdays=15)
        assert parsed == {
            "Como": "Cesc Fàbregas",
            "Milan": "Sérgio Conceição",
            "Napoli": "",
        }

    def test_overall_sample_reliability_dampens_low_pv_without_altering_regulars(self) -> None:
        # Stesse medie alte su tutte le metriche: cambia solo PV (12 vs 9 vs 4 su G=13)
        rows = [
            {"R": "C", "PV": 12, "xFM": 7.4, "FM": 8.2, "hFM": 7.0, "xPV": 30.0, "Forma": 82.0, "FIA": 0.15},
            {"R": "C", "PV": 9, "xFM": 7.4, "FM": 8.2, "hFM": 7.0, "xPV": 30.0, "Forma": 82.0, "FIA": 0.15},
            {"R": "C", "PV": 4, "xFM": 7.4, "FM": 8.2, "hFM": 7.0, "xPV": 30.0, "Forma": 82.0, "FIA": 0.15},
            # Base di giocatori medi per stabilizzare media e deviazione standard intra-ruolo
            {"R": "C", "PV": 11, "xFM": 6.3, "FM": 6.3, "hFM": 6.3, "xPV": 28.0, "Forma": 50.0, "FIA": 0.0},
            {"R": "C", "PV": 10, "xFM": 6.1, "FM": 6.1, "hFM": 6.2, "xPV": 25.0, "Forma": 48.0, "FIA": 0.0},
            {"R": "C", "PV": 12, "xFM": 5.9, "FM": 5.8, "hFM": 6.0, "xPV": 29.0, "Forma": 42.0, "FIA": -0.05},
            {"R": "C", "PV": 9, "xFM": 6.5, "FM": 6.6, "hFM": 6.4, "xPV": 26.0, "Forma": 56.0, "FIA": 0.05},
        ]
        df = pd.DataFrame(rows)
        ov = compute_overall(df, current_g=13)

        # PV = 12 e PV = 9 sono entrambi >= 0.65 * 13 (8.45) -> rel == 1.0 -> Overall identico
        assert ov.iloc[0] == pytest.approx(ov.iloc[1])
        # PV = 4 / 13 ha rel = sqrt(4 / 8.45) < 1 -> Overall strettamente inferiore al titolare
        assert ov.iloc[2] < ov.iloc[0] - 2.0

    def test_low_pv_high_fm_outlier_penalized_vs_regular_starter(self) -> None:
        from engine.trade_engine import compute_perceived_value

        rows = [
            # Outlier stile Mbangula: 6/16 PV, bassa titolarità (2 partenze), FM esplosiva 8.2
            {
                "Id": 1,
                "R": "C",
                "Nome": "OutlierLowPV",
                "Squadra": "Bologna",
                "Pv": 6,
                "Mv": 6.7,
                "Fm": 8.2,
                "Gf": 4,
                "Ass": 1,
                "Amm": 0,
                "Esp": 0,
                "time": 260.0,
                "starts": 2,
            },
            # Titolare affidabile: 15/16 PV, 14 da titolare, FM solida 6.9
            {
                "Id": 2,
                "R": "C",
                "Nome": "RegularStarter",
                "Squadra": "Milan",
                "Pv": 15,
                "Mv": 6.3,
                "Fm": 6.9,
                "Gf": 3,
                "Ass": 3,
                "Amm": 2,
                "Esp": 0,
                "time": 1240.0,
                "starts": 14,
            },
            # Base centrocampisti per stabilizzare medie intra-ruolo
            {"Id": 3, "R": "C", "Nome": "MidA", "Squadra": "Roma", "Pv": 14, "Mv": 6.1, "Fm": 6.4, "Gf": 1, "Ass": 2, "Amm": 2, "Esp": 0, "time": 1100.0, "starts": 13},
            {"Id": 4, "R": "C", "Nome": "MidB", "Squadra": "Lazio", "Pv": 13, "Mv": 6.0, "Fm": 6.1, "Gf": 1, "Ass": 1, "Amm": 3, "Esp": 0, "time": 1000.0, "starts": 12},
            {"Id": 5, "R": "C", "Nome": "MidC", "Squadra": "Torino", "Pv": 12, "Mv": 5.9, "Fm": 5.9, "Gf": 0, "Ass": 1, "Amm": 4, "Esp": 0, "time": 900.0, "starts": 10},
            {"Id": 6, "R": "C", "Nome": "MidD", "Squadra": "Genoa", "Pv": 10, "Mv": 5.8, "Fm": 5.8, "Gf": 0, "Ass": 0, "Amm": 2, "Esp": 0, "time": 750.0, "starts": 8},
        ]
        df_in = pd.DataFrame(rows)
        out, _ = compute_all_metrics(
            df_in,
            storico_df=None,
            voti_giornate_df=None,
            current_g=16,
            infortuni_path=None,
            rigoristi_path=None,
            lineup_signals_path=None,
        )
        out["V_percepito"] = compute_perceived_value(out)
        by_name = out.set_index("Nome")

        assert int(by_name.loc["OutlierLowPV", "giornate_giocate"]) == 16
        assert by_name.loc["OutlierLowPV", "pv_ratio"] == pytest.approx(6.0 / 16.0, abs=1e-3)
        assert by_name.loc["OutlierLowPV", "titolarita_pct"] == pytest.approx(12.5, abs=0.2)
        assert by_name.loc["RegularStarter", "titolarita_pct"] == pytest.approx(87.5, abs=0.2)

        assert by_name.loc["RegularStarter", "Overall"] > by_name.loc["OutlierLowPV", "Overall"]
        assert by_name.loc["RegularStarter", "V_percepito"] > by_name.loc["OutlierLowPV", "V_percepito"]

    def test_forma_shrinkage_prevents_short_sample_outlier(self) -> None:
        listone = pd.DataFrame(
            [
                {"Id": 1, "R": "C", "Nome": "Outlier4PV", "Squadra": "Bologna", "PV": 4, "MV": 6.8, "FM": 8.8},
                {"Id": 2, "R": "C", "Nome": "Titolare12PV", "Squadra": "Milan", "PV": 12, "MV": 6.8, "FM": 8.8},
                {"Id": 3, "R": "C", "Nome": "Medio1", "Squadra": "Roma", "PV": 11, "MV": 6.0, "FM": 6.3},
                {"Id": 4, "R": "C", "Nome": "Medio2", "Squadra": "Lazio", "PV": 10, "MV": 6.0, "FM": 6.1},
                {"Id": 5, "R": "C", "Nome": "Medio3", "Squadra": "Torino", "PV": 12, "MV": 5.9, "FM": 5.9},
            ]
        )
        hmv_hfm = pd.DataFrame({"hFM": [6.3] * 5}, index=listone.index)
        forma_df = compute_forma_and_trend(
            listone_df=listone,
            voti_giornate_df=None,
            hmv_hfm_df=hmv_hfm,
            role_fm_prior={"P": 5.0, "D": 6.0, "C": 6.3, "A": 6.8},
        )
        # Con stessa FM=8.8, il giocatore con PV=4 subisce maggiore shrinkage verso 6.3 rispetto a PV=12
        assert forma_df.loc[0, "Forma_grezza"] < forma_df.loc[1, "Forma_grezza"]
        assert forma_df.loc[0, "Forma"] < forma_df.loc[1, "Forma"]
        assert forma_df.loc[0, "Forma"] < 90.0
