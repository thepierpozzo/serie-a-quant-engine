"""Update Checker offline-safe: confronta giornate voti locali con FotMob Serie A."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import requests

from engine.ingestion import (
    DATA_RAW_DIR,
    FOTMOB_FIXTURES_PAGE_URL_TEMPLATE,
    FOTMOB_HTTP_HEADERS,
    FOTMOB_LEAGUE_ID,
    _extract_fotmob_next_data,
)
from engine.metrics import N_TOT, detect_current_matchday
from engine.setup_wizard import resolve_voti_giornata_number

logger = logging.getLogger(__name__)


def get_local_voti_matchdays(
    raw_dir: Path | str = DATA_RAW_DIR,
    processed_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Rileva le giornate presenti in `raw_dir/voti_giornate`, la giornata massima e i buchi interni."""
    voti_dir = Path(raw_dir) / "voti_giornate"
    present_set: set[int] = set()

    if voti_dir.exists() and voti_dir.is_dir():
        for file_path in sorted(voti_dir.glob("*.xlsx")):
            if file_path.name.startswith((".", "~$")):
                continue
            g_num = resolve_voti_giornata_number(file_path.name, b"")
            if g_num is None:
                try:
                    g_num = resolve_voti_giornata_number(file_path.name, file_path.read_bytes())
                except Exception:
                    g_num = None
            if g_num is not None and 1 <= int(g_num) <= N_TOT:
                present_set.add(int(g_num))

    present_giornate = sorted(present_set)
    max_from_files = max(present_giornate) if present_giornate else 0
    max_from_df = 0
    if processed_df is not None and not processed_df.empty:
        try:
            max_from_df = int(detect_current_matchday(processed_df))
        except Exception:
            max_from_df = 0

    max_local = max(max_from_files, max_from_df)
    internal_gaps = (
        [g for g in range(1, max_from_files + 1) if g not in present_set]
        if max_from_files > 1
        else []
    )
    return {
        "present_giornate": present_giornate,
        "max_local_giornata": int(max_local),
        "internal_gaps": internal_gaps,
    }


def resolve_current_giornata(
    master_df: pd.DataFrame | None,
    raw_dir: Path | str | None = None,
    is_demo_mode: bool = False,
) -> int:
    """Calcola la giornata corrente coerente: `max(max_local_voti, max_pv, detect_current_matchday)`."""
    max_pv = 0
    detected_g = 1
    if master_df is not None and not master_df.empty:
        if "PV" in master_df.columns:
            pv_vals = pd.to_numeric(master_df["PV"], errors="coerce").dropna()
            if not pv_vals.empty:
                max_pv = int(round(float(pv_vals.max())))
        try:
            detected_g = int(detect_current_matchday(master_df))
        except Exception:
            detected_g = 1

    max_local = 0
    if not is_demo_mode and raw_dir is not None:
        try:
            max_local = int(
                get_local_voti_matchdays(raw_dir=raw_dir, processed_df=master_df)["max_local_giornata"]
            )
        except Exception:
            max_local = 0

    return int(np.clip(max(max_local, max_pv, detected_g, 1), 1, N_TOT))


def _extract_latest_completed_round(payload: Any) -> int | None:
    """Estrae il numero massimo di giornata con almeno una partita conclusa (non cancellata)."""
    if isinstance(payload, int):
        return payload if 1 <= payload <= N_TOT else None
    try:
        next_data = _extract_fotmob_next_data(payload)
    except Exception:
        return None

    fixtures_obj = (
        next_data.get("props", {})
        .get("pageProps", {})
        .get("fixtures", {})
    )
    all_matches = fixtures_obj.get("allMatches", []) if isinstance(fixtures_obj, dict) else []
    if not isinstance(all_matches, list) or not all_matches:
        return None

    finished_rounds: list[int] = []
    for match in all_matches:
        if not isinstance(match, dict):
            continue
        status_obj = match.get("status") or {}
        if not bool(status_obj.get("finished", False)) or bool(status_obj.get("cancelled", False)):
            continue
        raw_round = match.get("round")
        if raw_round is None or str(raw_round).strip() == "":
            raw_round = match.get("roundName")
        m_num = re.search(r"(\d{1,2})", str(raw_round or ""))
        if m_num:
            rnd = int(m_num.group(1))
            if 1 <= rnd <= N_TOT:
                finished_rounds.append(rnd)
    return max(finished_rounds) if finished_rounds else None


def fetch_fotmob_latest_completed_matchday(
    timeout: float = 4.0,
    fetcher: Callable[[str, float], Any] | None = None,
    league_id: int = FOTMOB_LEAGUE_ID,
) -> int | None:
    """Interroga FotMob per l'ultima giornata Serie A conclusa. Mai eccezioni su offline/timeout."""
    url = FOTMOB_FIXTURES_PAGE_URL_TEMPLATE.format(league_id=league_id)
    try:
        if fetcher is not None:
            raw = fetcher(url, float(timeout))
        else:
            resp = requests.get(url, headers=FOTMOB_HTTP_HEADERS, timeout=float(timeout))
            resp.raise_for_status()
            raw = resp.text
        return _extract_latest_completed_round(raw)
    except Exception as exc:
        logger.debug("Update checker FotMob offline/errore: %s", exc)
        return None


def _format_giornate_list(giornate: list[int]) -> str:
    return ", ".join(f"G{int(g)}" for g in sorted(giornate))


def check_database_freshness(
    raw_dir: Path | str = DATA_RAW_DIR,
    processed_df: pd.DataFrame | None = None,
    fotmob_latest: int | None = None,
    fetch_online: bool = False,
    timeout: float = 4.0,
    fetcher: Callable[[str, float], Any] | None = None,
) -> dict[str, Any]:
    """Confronta le giornate locali con FotMob e restituisce stato e giornate mancanti."""
    local_info = get_local_voti_matchdays(raw_dir=raw_dir, processed_df=processed_df)
    max_local = int(local_info["max_local_giornata"])
    internal_gaps = list(local_info["internal_gaps"])

    remote: int | None = fotmob_latest
    if remote is None and fetch_online:
        remote = fetch_fotmob_latest_completed_matchday(timeout=timeout, fetcher=fetcher)

    missing_tail: list[int] = []
    if remote is not None and int(remote) > max_local:
        missing_tail = list(range(max_local + 1, int(remote) + 1))

    missing_giornate = sorted(set(internal_gaps) | set(missing_tail))

    if missing_giornate:
        status = "missing_votes"
        if missing_tail and internal_gaps:
            message = (
                f"Aggiornamento voti: mancano {_format_giornate_list(missing_giornate)} "
                f"(buchi interni + ultime giornate Serie A)."
            )
        elif missing_tail:
            message = (
                f"Aggiornamento voti: mancano {_format_giornate_list(missing_tail)} "
                f"rispetto alla Serie A (FotMob G{int(remote)})."
            )
        else:
            message = (
                f"Rilevati buchi interni nei file voti: mancano {_format_giornate_list(internal_gaps)}."
            )
    elif remote is None:
        status = "offline"
        message = (
            f"Database locale fino a G{max_local} — controllo online FotMob non disponibile."
            if max_local > 0
            else "Nessun file voti locale — controllo online FotMob non disponibile."
        )
    else:
        status = "up_to_date"
        message = f"Database aggiornato fino a G{max_local} (allineato con FotMob G{int(remote)})."

    return {
        "status": status,
        "max_local": max_local,
        "fotmob_latest": int(remote) if remote is not None else None,
        "missing_giornate": missing_giornate,
        "internal_gaps": internal_gaps,
        "message": message,
    }
