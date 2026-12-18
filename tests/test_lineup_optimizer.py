"""Test di regressione per esclusione indisponibili in lineup_optimizer e metriche."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from engine.injuries import (
    INFORTUNI_COLS,
    STATO_DISPONIBILE,
    STATO_IN_DUBBIO,
    STATO_INFORTUNIO_BREVE,
    STATO_LUNGO_STOP,
    STATO_SQUALIFICATO,
    STATO_STAGIONE_FINITA,
)
from engine.lineup_optimizer import optimize_weekend_lineup
from engine.metrics import compute_all_metrics, recompute_metrics_after_injury_update


def _make_player(
    pid: int,
    role: str,
    nome: str,
    squadra: str = "TeamA",
    pv: int = 12,
    xfm: float = 6.5,
    xmv: float = 6.2,
    p_voto: float = 0.90,
    p_start: float | None = None,
    sigma_fm: float = 1.10,
    sigma_mv: float = 0.45,
    overall: float = 72.0,
    stato_infermeria: str = STATO_DISPONIBILE,
    giornate_stop: int = 0,
    is_injured: bool = False,
) -> dict[str, object]:
    ps = p_voto if p_start is None else p_start
    return {
        "Id": pid,
        "R": role,
        "Nome": nome,
        "Squadra": squadra,
        "PV": pv,
        "MV": xmv,
        "FM": xfm,
        "hMV": xmv,
        "hFM": xfm,
        "xFM": xfm,
        "xFM_match": xfm,
        "xMV": xmv,
        "xPV": 30.0 if p_voto > 0.0 else float(pv),
        "Forma": 65.0,
        "Forma_grezza": xfm,
        "Overall": overall,
        "PCA Classic": 15.0,
        "PMA Classic": float("nan"),
        "p_voto": p_voto,
        "p_voto_auto": p_voto,
        "p_start": ps,
        "p_start_auto": ps,
        "sigma_FM": sigma_fm,
        "sigma_MV": sigma_mv,
        "stato_infermeria": stato_infermeria,
        "giornate_stop": giornate_stop,
        "is_injured": is_injured,
    }


def _build_full_roster_with_injured_stars() -> pd.DataFrame:
    """Costruisce una rosa Classic completa con 2 top player (A e D) infortunati e sostituti sani."""
    rows = [
        # Portieri (2)
        _make_player(1, "P", "GK_Main", xfm=5.5, xmv=6.4, p_voto=0.95, overall=80.0),
        _make_player(2, "P", "GK_Sub", xfm=5.0, xmv=6.0, p_voto=0.85, overall=68.0),
        # Difensori (6): Star_D_Inj (Overall 90, xFM 7.5, xMV 7.0) infortunato + 5 sani
        _make_player(
            3, "D", "Star_D_Inj", xfm=7.5, xmv=7.0, p_voto=0.0, sigma_fm=0.40,
            overall=90.0, stato_infermeria=STATO_LUNGO_STOP, giornate_stop=6,
        ),
        _make_player(4, "D", "D_Healthy_1", xfm=6.5, xmv=6.5, p_voto=0.95, overall=80.0),
        _make_player(5, "D", "D_Healthy_2", xfm=6.4, xmv=6.4, p_voto=0.95, overall=78.0),
        _make_player(6, "D", "D_Healthy_3", xfm=6.3, xmv=6.3, p_voto=0.90, overall=76.0),
        _make_player(7, "D", "D_Healthy_4", xfm=6.2, xmv=6.2, p_voto=0.90, overall=74.0),
        _make_player(8, "D", "D_Healthy_5", xfm=5.9, xmv=6.0, p_voto=0.85, overall=68.0),
        # Centrocampisti (6)
        _make_player(9, "C", "C_Healthy_1", xfm=7.2, xmv=6.4, p_voto=0.95, overall=82.0),
        _make_player(10, "C", "C_Healthy_2", xfm=6.9, xmv=6.3, p_voto=0.95, overall=79.0),
        _make_player(11, "C", "C_Healthy_3", xfm=6.7, xmv=6.2, p_voto=0.90, overall=76.0),
        _make_player(12, "C", "C_Healthy_4", xfm=6.5, xmv=6.1, p_voto=0.90, overall=74.0),
        _make_player(13, "C", "C_Healthy_5", xfm=6.2, xmv=6.0, p_voto=0.85, overall=70.0),
        _make_player(14, "C", "C_Healthy_6", xfm=5.9, xmv=5.9, p_voto=0.80, overall=66.0),
        # Attaccanti (5): Star_A_Inj (Overall 90, xFM 7.5) infortunato + 4 sani
        _make_player(
            15, "A", "Star_A_Inj", xfm=7.5, xmv=6.8, p_voto=0.0, sigma_fm=0.50,
            overall=90.0, stato_infermeria=STATO_INFORTUNIO_BREVE, giornate_stop=2,
        ),
        _make_player(16, "A", "A_Healthy_1", xfm=7.6, xmv=6.5, p_voto=0.95, overall=85.0),
        _make_player(17, "A", "A_Healthy_2", xfm=7.1, xmv=6.3, p_voto=0.95, overall=80.0),
        _make_player(18, "A", "A_Healthy_3", xfm=6.8, xmv=6.1, p_voto=0.90, overall=75.0),
        _make_player(19, "A", "A_Healthy_4", xfm=6.3, xmv=6.0, p_voto=0.85, overall=70.0),
    ]
    return pd.DataFrame(rows)


class TestUnavailableStarterExclusion:
    def test_injured_player_never_selected_as_starter(self) -> None:
        df = _build_full_roster_with_injured_stars()
        names = df["Nome"].tolist()

        for mod_flag in (True, False):
            for strat in ("balanced", "safe", "upside"):
                res = optimize_weekend_lineup(
                    player_names=names,
                    listone_df=df,
                    modificatore_difesa=mod_flag,
                    strategy=strat,
                    run_monte_carlo=True,
                    n_sim=1_000,
                    seed=42,
                )
                starter_names = {t["nome"] for t in res["titolari"]}
                assert "Star_A_Inj" not in starter_names, f"Star_A_Inj schierato ({strat}, mod={mod_flag})"
                assert "Star_D_Inj" not in starter_names, f"Star_D_Inj schierato ({strat}, mod={mod_flag})"
                assert all(t["p_voto"] > 0.01 for t in res["titolari"])
                assert all(t["primo_panchinaro"] not in ("Star_A_Inj", "Star_D_Inj") for t in res["titolari"])

                # Gli indisponibili devono restare in coda alla panchina del rispettivo ruolo
                assert res["panchina"]["A"][-1]["nome"] == "Star_A_Inj"
                assert res["panchina"]["D"][-1]["nome"] == "Star_D_Inj"

    def test_zero_p_voto_player_never_delegates_to_healthy_bench(self) -> None:
        """Anche con stato_infermeria='Disponibile', p_voto=0.0 non deve mai delegare al panchinaro
        (né in Safe a bassa sigma_FM né con Modificatore Difesa ed xMV altissimo)."""
        rows = [
            _make_player(1, "P", "GK1", xfm=5.5, xmv=6.3, p_voto=0.95),
            # Difensore a p_voto=0.0 con xMV=7.8 e sigma_FM=0.10 (tenterà il modificatore fantasma e Safe)
            _make_player(2, "D", "D_Zero_Phantom", xfm=7.5, xmv=7.8, p_voto=0.0, sigma_fm=0.10, overall=92.0),
            _make_player(3, "D", "D1", xfm=6.4, xmv=6.5, p_voto=0.95),
            _make_player(4, "D", "D2", xfm=6.3, xmv=6.4, p_voto=0.95),
            _make_player(5, "D", "D3", xfm=6.2, xmv=6.3, p_voto=0.95),
            _make_player(6, "D", "D4_Backup", xfm=6.0, xmv=6.1, p_voto=0.95, sigma_fm=1.40),
            _make_player(7, "C", "C1", xfm=7.0, xmv=6.3, p_voto=0.95),
            _make_player(8, "C", "C2", xfm=6.8, xmv=6.2, p_voto=0.95),
            _make_player(9, "C", "C3", xfm=6.6, xmv=6.1, p_voto=0.95),
            _make_player(10, "C", "C4", xfm=6.3, xmv=6.0, p_voto=0.95),
            # Attaccante a p_voto=0.0 con sigma_FM bassissima vs backup sano con sigma_FM alta
            _make_player(11, "A", "A_Zero_LowVar", xfm=8.5, xmv=6.8, p_voto=0.0, sigma_fm=0.10, overall=95.0),
            _make_player(12, "A", "A1", xfm=7.4, xmv=6.4, p_voto=0.95, sigma_fm=1.60),
            _make_player(13, "A", "A2", xfm=7.2, xmv=6.3, p_voto=0.95, sigma_fm=1.60),
            _make_player(14, "A", "A3_Backup", xfm=6.6, xmv=6.1, p_voto=0.95, sigma_fm=2.80),
        ]
        df = pd.DataFrame(rows)
        names = df["Nome"].tolist()

        for mod_flag in (True, False):
            for strat in ("balanced", "safe", "upside"):
                res = optimize_weekend_lineup(
                    player_names=names,
                    listone_df=df,
                    modificatore_difesa=mod_flag,
                    strategy=strat,
                    run_monte_carlo=True,
                    n_sim=1_000,
                    seed=7,
                )
                starters = {t["nome"] for t in res["titolari"]}
                assert "D_Zero_Phantom" not in starters
                assert "A_Zero_LowVar" not in starters

    def test_suspended_and_is_injured_flag_excluded_even_with_stale_p_voto(self) -> None:
        df = _build_full_roster_with_injured_stars()
        # Simula valori stale di p_voto=0.92 su giocatori squalificati o con is_injured=True
        df.loc[df["Nome"] == "D_Healthy_1", ["stato_infermeria", "giornate_stop", "p_voto"]] = [
            STATO_SQUALIFICATO, 1, 0.92,
        ]
        df.loc[df["Nome"] == "C_Healthy_1", ["is_injured", "p_voto"]] = [True, 0.92]

        res = optimize_weekend_lineup(
            player_names=df["Nome"].tolist(),
            listone_df=df,
            modificatore_difesa=True,
            strategy="balanced",
            run_monte_carlo=True,
            n_sim=500,
            seed=42,
        )
        starters = {t["nome"] for t in res["titolari"]}
        assert "D_Healthy_1" not in starters
        assert "C_Healthy_1" not in starters
        assert "Star_A_Inj" not in starters
        assert "Star_D_Inj" not in starters

    def test_unavailable_used_only_as_last_resort_when_role_short(self) -> None:
        """Con un solo portiere disponibile/infortunato e 3 difensori sani + 1 infortunato,
        l'ottimizzatore sceglie un modulo a 3 difensori (0 difensori infortunati)
        e usa il portiere infortunato solo come ultima risorsa inevitabile."""
        rows = [
            _make_player(1, "P", "GK_Only_Inj", xfm=5.5, xmv=6.5, p_voto=0.0, stato_infermeria=STATO_INFORTUNIO_BREVE, giornate_stop=2),
            _make_player(2, "D", "D_Inj_Top", xfm=7.5, xmv=7.2, p_voto=0.0, stato_infermeria=STATO_LUNGO_STOP, giornate_stop=5),
            _make_player(3, "D", "D1", xfm=6.2, xmv=6.2, p_voto=0.95),
            _make_player(4, "D", "D2", xfm=6.1, xmv=6.1, p_voto=0.95),
            _make_player(5, "D", "D3", xfm=6.0, xmv=6.0, p_voto=0.95),
            _make_player(6, "C", "C1", xfm=6.8, xmv=6.2, p_voto=0.95),
            _make_player(7, "C", "C2", xfm=6.7, xmv=6.2, p_voto=0.95),
            _make_player(8, "C", "C3", xfm=6.6, xmv=6.1, p_voto=0.95),
            _make_player(9, "C", "C4", xfm=6.5, xmv=6.1, p_voto=0.95),
            _make_player(10, "A", "A1", xfm=7.4, xmv=6.4, p_voto=0.95),
            _make_player(11, "A", "A2", xfm=7.2, xmv=6.3, p_voto=0.95),
            _make_player(12, "A", "A3", xfm=7.0, xmv=6.2, p_voto=0.95),
        ]
        df = pd.DataFrame(rows)
        res = optimize_weekend_lineup(
            player_names=df["Nome"].tolist(),
            listone_df=df,
            modificatore_difesa=True,
            strategy="balanced",
        )
        starters = {t["nome"] for t in res["titolari"]}
        assert res["modulo"] in ("3-4-3", "3-5-2")
        assert "D_Inj_Top" not in starters
        assert "GK_Only_Inj" in starters
        assert res["bonus_modificatore"] == 0.0


class TestMetricsInjuryPVotoZero:
    def test_metrics_forces_p_voto_auto_and_p_start_zero_for_definite_unavailability_only(
        self, tmp_path: Path
    ) -> None:
        listone = pd.DataFrame(
            [
                {"Id": 1, "R": "P", "Nome": "P_Breve", "Squadra": "Inter", "Pv": 12, "Mv": 6.2, "Fm": 5.3, "Gs": 9},
                {"Id": 2, "R": "D", "Nome": "D_Lungo", "Squadra": "Milan", "Pv": 12, "Mv": 6.3, "Fm": 6.5, "Gf": 1, "Ass": 1},
                {"Id": 3, "R": "C", "Nome": "C_Stagione", "Squadra": "Napoli", "Pv": 12, "Mv": 6.4, "Fm": 7.0, "Gf": 2, "Ass": 2},
                {"Id": 4, "R": "A", "Nome": "A_OutLabel", "Squadra": "Roma", "Pv": 12, "Mv": 6.5, "Fm": 7.6, "Gf": 5, "Ass": 1},
                {"Id": 5, "R": "D", "Nome": "D_Squal", "Squadra": "Juventus", "Pv": 12, "Mv": 6.2, "Fm": 6.2, "Gf": 0, "Ass": 1},
                {"Id": 6, "R": "C", "Nome": "C_Dubbio", "Squadra": "Atalanta", "Pv": 12, "Mv": 6.3, "Fm": 6.9, "Gf": 2, "Ass": 1},
                {"Id": 7, "R": "A", "Nome": "A_Override", "Squadra": "Lazio", "Pv": 12, "Mv": 6.4, "Fm": 7.5, "Gf": 4, "Ass": 2},
                {"Id": 8, "R": "A", "Nome": "A_Healthy", "Squadra": "Bologna", "Pv": 12, "Mv": 6.4, "Fm": 7.4, "Gf": 4, "Ass": 1},
            ]
        )

        inj = pd.DataFrame(
            [
                {"Nome": "P_Breve", "Squadra": "Inter", "stato_infermeria": STATO_INFORTUNIO_BREVE, "giornate_stop": 2, "rientro_stimato": "", "motivo": "Stop", "fonte": "manual"},
                {"Nome": "D_Lungo", "Squadra": "Milan", "stato_infermeria": STATO_LUNGO_STOP, "giornate_stop": 6, "rientro_stimato": "", "motivo": "Lesione", "fonte": "manual"},
                {"Nome": "C_Stagione", "Squadra": "Napoli", "stato_infermeria": STATO_STAGIONE_FINITA, "giornate_stop": 25, "rientro_stimato": "", "motivo": "Crociato", "fonte": "manual"},
                {"Nome": "A_OutLabel", "Squadra": "Roma", "stato_infermeria": "Out", "giornate_stop": 0, "rientro_stimato": "", "motivo": "Out", "fonte": "manual"},
                {"Nome": "D_Squal", "Squadra": "Juventus", "stato_infermeria": STATO_SQUALIFICATO, "giornate_stop": 1, "rientro_stimato": "", "motivo": "Rossi", "fonte": "manual"},
                {"Nome": "C_Dubbio", "Squadra": "Atalanta", "stato_infermeria": STATO_IN_DUBBIO, "giornate_stop": 0, "rientro_stimato": "", "motivo": "Dubbio", "fonte": "fotmob"},
                {"Nome": "A_Override", "Squadra": "Lazio", "stato_infermeria": STATO_INFORTUNIO_BREVE, "giornate_stop": 2, "rientro_stimato": "", "motivo": "Stop", "fonte": "fotmob"},
            ],
            columns=list(INFORTUNI_COLS),
        )

        sig_json = tmp_path / "lineup_signals.json"
        sig_json.write_text(
            json.dumps({"giocatori": {"A_Override": {"p_voto": 0.85, "p_start": 0.80}}}),
            encoding="utf-8",
        )

        master, _ = compute_all_metrics(
            listone,
            current_g=13,
            coaches_map_path=tmp_path / "no_coaches.csv",
            pma_path=tmp_path / "no_pma.csv",
            infortuni_df=inj,
            rigoristi_path=None,
            lineup_signals_path=sig_json,
        )
        by_nm = master.set_index("Nome")

        for nm in ("P_Breve", "D_Lungo", "C_Stagione", "A_OutLabel", "D_Squal"):
            assert float(by_nm.loc[nm, "p_voto_auto"]) == 0.0
            assert float(by_nm.loc[nm, "p_start_auto"]) == 0.0
            assert by_nm.loc[nm, "titolarita_tag"] == "🔴 Out"

        # Semplice dubbio NON viene forzato a 0.0
        assert float(by_nm.loc["C_Dubbio", "p_voto_auto"]) > 0.50
        assert float(by_nm.loc["C_Dubbio", "p_start_auto"]) > 0.0

        # Override esplicito in lineup_signals.json viene rispettato
        assert float(by_nm.loc["A_Override", "p_voto_auto"]) == pytest.approx(0.85)
        assert float(by_nm.loc["A_Override", "p_start_auto"]) == pytest.approx(0.80)

        # Verifica recompute_metrics_after_injury_update: infortunio -> 0.0, poi rientro -> ripristino > 0
        assert float(by_nm.loc["A_Healthy", "p_voto_auto"]) > 0.70
        inj_h = pd.concat(
            [
                inj,
                pd.DataFrame(
                    [
                        {
                            "Nome": "A_Healthy",
                            "Squadra": "Bologna",
                            "stato_infermeria": STATO_INFORTUNIO_BREVE,
                            "giornate_stop": 2,
                            "rientro_stimato": "",
                            "motivo": "Stop",
                            "fonte": "manual",
                        }
                    ],
                    columns=list(INFORTUNI_COLS),
                ),
            ],
            ignore_index=True,
        )
        recomp_inj = recompute_metrics_after_injury_update(
            master, inj_h, current_g=13, lineup_signals_json_path=sig_json
        ).set_index("Nome")
        assert float(recomp_inj.loc["A_Healthy", "p_voto_auto"]) == 0.0
        assert float(recomp_inj.loc["A_Healthy", "p_start_auto"]) == 0.0
        assert recomp_inj.loc["A_Healthy", "titolarita_tag"] == "🔴 Out"
        assert float(recomp_inj.loc["A_Override", "p_voto_auto"]) == pytest.approx(0.85)

        recomp_back = recompute_metrics_after_injury_update(
            recomp_inj.reset_index(), inj, current_g=13, lineup_signals_json_path=sig_json
        ).set_index("Nome")
        assert float(recomp_back.loc["A_Healthy", "p_voto_auto"]) > 0.70
        assert float(recomp_back.loc["A_Healthy", "p_start_auto"]) > 0.0
