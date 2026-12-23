"""Test unitari offline per engine/probable_lineups.py."""

from __future__ import annotations

import pandas as pd
import pytest

import engine
from engine.probable_lineups import (
    apply_availability_to_session_overrides,
    build_availability_overrides,
    fetch_probable_lineups_online,
)


def _sample_roster() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"Nome": "Player One", "R": "A", "Squadra": "Inter", "stato_infermeria": "Disponibile", "giornate_stop": 0},
            {"Nome": "Player Two", "R": "C", "Squadra": "Milan", "stato_infermeria": "Disponibile", "giornate_stop": 0},
            {"Nome": "Player Three", "R": "D", "Squadra": "Napoli", "stato_infermeria": "Disponibile", "giornate_stop": 0},
            {"Nome": "Player Four", "R": "P", "Squadra": "Roma", "stato_infermeria": "Disponibile", "giornate_stop": 0},
        ]
    )


class TestProbableLineups:
    def test_exports_present(self) -> None:
        for sym in (
            "build_availability_overrides",
            "fetch_probable_lineups_online",
            "apply_availability_to_session_overrides",
        ):
            assert hasattr(engine, sym)

    def test_build_availability_overrides_statuses_and_non_mutation(self) -> None:
        roster = _sample_roster()
        snap = roster.copy(deep=True)
        injuries = pd.DataFrame(
            [
                {"Nome": "Player One", "stato_infermeria": "Squalificato", "giornate_stop": 1, "motivo_stop": "Rosso"},
                {"Nome": "Player Two", "stato_infermeria": "In dubbio", "giornate_stop": 1, "motivo_stop": "Affaticamento"},
            ]
        )
        ext = {
            "player three": {"status": "BALLOTTAGGIO", "p_start": 0.60, "note": "Concorrenza"},
            "player four": {"status": "TITOLARE", "p_start": 0.95},
        }
        res = build_availability_overrides(roster, injuries_df=injuries, external_status=ext)
        pd.testing.assert_frame_equal(roster, snap)

        ov = res["p_voto_overrides"]
        assert ov["Player One"] == pytest.approx(0.0)
        assert 0.50 <= ov["Player Two"] <= 0.65
        assert 0.50 <= ov["Player Three"] <= 0.65
        assert ov["Player Four"] >= 0.90

        sev_by_name = {a["nome"]: a["severity"] for a in res["alerts"]}
        assert sev_by_name["Player One"] == "danger"
        assert sev_by_name["Player Two"] == "warning"
        assert sev_by_name["Player Three"] == "warning"
        assert res["summary"]["unavailable_count"] == 1
        assert res["summary"]["doubtful_count"] == 2
        assert res["summary"]["starters_confirmed"] == 1

    def test_fetch_probable_lineups_online_mock_and_error(self) -> None:
        mock_payload = {
            "Player One": {"status": "TITOLARE", "p_start": 0.92, "squadra": "Inter"},
            "Player Two": {"status": "INFORTUNATO", "p_start": 0.0, "squadra": "Milan"},
        }
        res_ok = fetch_probable_lineups_online(teams=["Inter"], fetcher=lambda _u, _t: mock_payload)
        assert len(res_ok) == 1
        assert "player one" in res_ok

        res_err = fetch_probable_lineups_online(fetcher=lambda _u, _t: (_ for _ in ()).throw(TimeoutError("offline")))
        assert res_err == {}

    def test_apply_availability_preserves_or_overwrites_manual(self) -> None:
        existing = {"Player One": 0.80, "Player Two": 0.70}
        incoming = {"Player One": 0.0, "Player Two": 0.55, "Player Three": 0.92}

        keep = apply_availability_to_session_overrides(
            existing,
            incoming,
            manual_keys={"Player One"},
            preserve_manual=True,
        )
        assert keep["Player One"] == pytest.approx(0.80)
        assert keep["Player Two"] == pytest.approx(0.55)
        assert keep["Player Three"] == pytest.approx(0.92)

        overwrite = apply_availability_to_session_overrides(
            existing,
            incoming,
            manual_keys={"Player One"},
            preserve_manual=False,
        )
        assert overwrite["Player One"] == pytest.approx(0.0)
