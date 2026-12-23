"""Sync pure-Python e offline-safe di probabili formazioni, squalificati e indisponibili."""

from __future__ import annotations

import logging
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import requests

from engine.ingestion import (
    FOTMOB_FIXTURES_PAGE_URL_TEMPLATE,
    FOTMOB_HTTP_HEADERS,
    FOTMOB_LEAGUE_ID,
    _extract_fotmob_next_data,
    canonical_team_name,
    normalize_player_name_key,
)
from engine.injuries import is_definitely_unavailable, normalize_injury_status

logger = logging.getLogger(__name__)

_UNAVAILABLE_TOKENS = ("SQUALIFICAT", "INFORTUNAT", "INDISPONIBIL", "OUT", "SOSPES")
_DOUBTFUL_TOKENS = ("DUBBI", "BALLOTTAGG", "FORSE")
_BENCH_TOKENS = ("PANCHIN", "RISERV", "BENCH")
_STARTER_TOKENS = ("TITOLAR", "STARTER", "CONFERMAT")


def _classify_external_status(raw_status: Any) -> str:
    s = str(raw_status or "").strip().upper()
    if any(tok in s for tok in _UNAVAILABLE_TOKENS):
        return "UNAVAILABLE"
    if any(tok in s for tok in _DOUBTFUL_TOKENS):
        return "DOUBTFUL"
    if any(tok in s for tok in _BENCH_TOKENS):
        return "BENCH"
    if any(tok in s for tok in _STARTER_TOKENS):
        return "STARTER"
    return "UNKNOWN"


def _index_injuries_df(injuries_df: pd.DataFrame | None) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if injuries_df is None or injuries_df.empty or "Nome" not in injuries_df.columns:
        return out
    for row in injuries_df.to_dict(orient="records"):
        nm = str(row.get("Nome") or "").strip()
        if not nm:
            continue
        norm_k = normalize_player_name_key(nm)
        if not norm_k:
            continue
        stato = normalize_injury_status(row.get("stato_infermeria") or row.get("stato") or "Disponibile")
        try:
            stop = int(round(float(row.get("giornate_stop", 0) or 0)))
        except (TypeError, ValueError):
            stop = 0
        motivo = str(row.get("motivo_stop") or row.get("note") or "").strip()
        out[norm_k] = {"stato": stato, "stop": stop, "motivo": motivo}
    return out


def build_availability_overrides(
    roster_df: pd.DataFrame,
    injuries_df: pd.DataFrame | None = None,
    external_status: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Incrocia rosa, `injuries_df` ed eventuali status esterni generando `p_voto_overrides` e alert."""
    empty_summary = {
        "unavailable_count": 0,
        "doubtful_count": 0,
        "bench_count": 0,
        "starters_confirmed": 0,
        "total_synced": 0,
    }
    if roster_df is None or roster_df.empty or "Nome" not in roster_df.columns:
        return {"p_voto_overrides": {}, "alerts": [], "summary": empty_summary}

    inj_map = _index_injuries_df(injuries_df)
    ext_map: dict[str, Mapping[str, Any]] = {}
    if isinstance(external_status, Mapping):
        for k, v in external_status.items():
            if isinstance(v, Mapping):
                nk = normalize_player_name_key(str(k))
                if nk:
                    ext_map[nk] = v

    p_voto_overrides: dict[str, float] = {}
    alerts: list[dict[str, Any]] = []
    unav_cnt = 0
    doubt_cnt = 0
    bench_cnt = 0
    start_cnt = 0

    for row in roster_df.to_dict(orient="records"):
        nome = str(row.get("Nome") or "").strip()
        if not nome:
            continue
        ruolo = str(row.get("R") or "").strip().upper()
        squadra = str(row.get("Squadra") or "").strip()
        nk = normalize_player_name_key(nome)

        # Stato base da injuries_df o colonne già sul roster_df
        inj_entry = inj_map.get(nk)
        if inj_entry is not None:
            stato_inj = str(inj_entry["stato"])
            stop_inj = int(inj_entry["stop"])
            motivo_inj = str(inj_entry["motivo"])
        else:
            stato_inj = normalize_injury_status(row.get("stato_infermeria", "Disponibile"))
            try:
                stop_inj = int(round(float(row.get("giornate_stop", 0) or 0)))
            except (TypeError, ValueError):
                stop_inj = 0
            motivo_inj = str(row.get("motivo_stop") or "").strip()

        ext_entry = ext_map.get(nk)
        ext_cls = _classify_external_status(ext_entry.get("status")) if ext_entry else "UNKNOWN"
        ext_note = str(ext_entry.get("note") or "").strip() if ext_entry else ""
        ext_p: float | None = None
        if ext_entry and ext_entry.get("p_start") is not None:
            try:
                val = float(ext_entry["p_start"])
                if np.isfinite(val):
                    ext_p = float(np.clip(val / 100.0 if val > 1.0 else val, 0.0, 1.0))
            except (TypeError, ValueError):
                ext_p = None

        # Regole priorità: indisponibile/squalificato > dubbio/ballottaggio > panchina > titolare
        is_doubtful_inj = ("dubbio" in stato_inj.lower()) and (stop_inj <= 1)
        if (not is_doubtful_inj and is_definitely_unavailable(stato_inj, stop_inj)) or ext_cls == "UNAVAILABLE":
            p_voto_overrides[nome] = 0.0
            unav_cnt += 1
            reason = ext_note or motivo_inj or stato_inj
            alerts.append(
                {
                    "nome": nome,
                    "ruolo": ruolo,
                    "squadra": squadra,
                    "severity": "danger",
                    "status": "INDISPONIBILE" if ext_cls == "UNAVAILABLE" else stato_inj.upper(),
                    "p_voto": 0.0,
                    "note": reason,
                }
            )
            continue

        if "dubbio" in stato_inj.lower() or ext_cls == "DOUBTFUL":
            target_p = 0.55 if "dubbio" in stato_inj.lower() else 0.60
            if ext_p is not None:
                target_p = float(np.clip(ext_p, 0.50, 0.65))
            p_voto_overrides[nome] = round(target_p, 2)
            doubt_cnt += 1
            reason = ext_note or motivo_inj or ("In ballottaggio" if ext_cls == "DOUBTFUL" else "In dubbio")
            alerts.append(
                {
                    "nome": nome,
                    "ruolo": ruolo,
                    "squadra": squadra,
                    "severity": "warning",
                    "status": "BALLOTTAGGIO" if ext_cls == "DOUBTFUL" else "DUBBIO",
                    "p_voto": round(target_p, 2),
                    "note": reason,
                }
            )
            continue

        if ext_cls == "BENCH":
            target_p = float(np.clip(ext_p if ext_p is not None else 0.35, 0.15, 0.50))
            p_voto_overrides[nome] = round(target_p, 2)
            bench_cnt += 1
            alerts.append(
                {
                    "nome": nome,
                    "ruolo": ruolo,
                    "squadra": squadra,
                    "severity": "info",
                    "status": "PANCHINA",
                    "p_voto": round(target_p, 2),
                    "note": ext_note or "Partenza stimata dalla panchina",
                }
            )
            continue

        if ext_cls == "STARTER":
            target_p = float(np.clip(ext_p if ext_p is not None else 0.92, 0.90, 0.95))
            p_voto_overrides[nome] = round(target_p, 2)
            start_cnt += 1

    return {
        "p_voto_overrides": p_voto_overrides,
        "alerts": alerts,
        "summary": {
            "unavailable_count": unav_cnt,
            "doubtful_count": doubt_cnt,
            "bench_count": bench_cnt,
            "starters_confirmed": start_cnt,
            "total_synced": len(p_voto_overrides),
        },
    }


def _parse_external_lineup_payload(
    raw: Any,
    teams_filter: set[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Interpreta sia dict strutturato mock sia payload FotMob `__NEXT_DATA__`."""
    if isinstance(raw, Mapping) and "props" not in raw:
        # Formato diretto già normalizzabile `{nome: {"status": ..., "p_start": ..., "note": ...}}`
        out_direct: dict[str, dict[str, Any]] = {}
        for k, v in raw.items():
            if not isinstance(v, Mapping):
                continue
            tm = str(v.get("squadra") or v.get("team") or "").strip()
            if teams_filter and tm and canonical_team_name(tm).lower() not in teams_filter:
                continue
            nk = normalize_player_name_key(str(k))
            if nk:
                out_direct[nk] = dict(v)
        return out_direct

    try:
        next_data = _extract_fotmob_next_data(raw)
    except Exception:
        return {}

    fixtures_obj = next_data.get("props", {}).get("pageProps", {}).get("fixtures", {})
    matches = fixtures_obj.get("allMatches", []) if isinstance(fixtures_obj, dict) else []
    if not isinstance(matches, list):
        return {}

    out: dict[str, dict[str, Any]] = {}
    for m in matches:
        if not isinstance(m, dict):
            continue
        status_obj = m.get("status") or {}
        if bool(status_obj.get("finished", False)) or bool(status_obj.get("cancelled", False)):
            continue
        lineup_obj = m.get("lineup") or {}
        for side_key in ("homeTeam", "awayTeam"):
            side = lineup_obj.get(side_key) if isinstance(lineup_obj, dict) else None
            if not isinstance(side, dict):
                continue
            team_nm = canonical_team_name(str(side.get("name") or "")).lower()
            if teams_filter and team_nm and team_nm not in teams_filter:
                continue
            for p in side.get("starters") or []:
                nm = str((p or {}).get("name") or "").strip()
                nk = normalize_player_name_key(nm)
                if nk:
                    out[nk] = {"status": "TITOLARE", "p_start": 0.92, "note": "Probabile XI"}
            for p in side.get("unavailable") or []:
                nm = str((p or {}).get("name") or "").strip()
                nk = normalize_player_name_key(nm)
                if nk:
                    out[nk] = {"status": "INFORTUNATO", "p_start": 0.0, "note": "Indisponibile"}
    return out


def fetch_probable_lineups_online(
    teams: Sequence[str] | None = None,
    timeout: float = 5.0,
    fetcher: Callable[[str, float], Any] | None = None,
    league_id: int = FOTMOB_LEAGUE_ID,
) -> dict[str, dict[str, Any]]:
    """Tenta il sync online delle probabili formazioni (offline-safe: ritorna `{}` su errore)."""
    url = FOTMOB_FIXTURES_PAGE_URL_TEMPLATE.format(league_id=league_id)
    teams_filter = (
        {canonical_team_name(str(t).strip()).lower() for t in teams if str(t).strip()}
        if teams
        else None
    )
    try:
        if fetcher is not None:
            raw = fetcher(url, float(timeout))
        else:
            resp = requests.get(url, headers=FOTMOB_HTTP_HEADERS, timeout=float(timeout))
            resp.raise_for_status()
            raw = resp.text
        return _parse_external_lineup_payload(raw, teams_filter=teams_filter)
    except Exception as exc:
        logger.debug("Sync probabili formazioni offline/errore: %s", exc)
        return {}


def apply_availability_to_session_overrides(
    existing_overrides: Mapping[str, Any] | None,
    new_overrides: Mapping[str, float] | None,
    *,
    manual_keys: Sequence[str] | set[str] | None = None,
    preserve_manual: bool = True,
) -> dict[str, float]:
    """Fonde gli override automatici con quelli di sessione preservando le modifiche manuali se richiesto."""
    merged: dict[str, float] = {}
    detected_manual: set[str] = {str(k).strip() for k in (manual_keys or []) if str(k).strip()}

    if isinstance(existing_overrides, Mapping):
        for k, v in existing_overrides.items():
            name = str(k).strip()
            if not name:
                continue
            if isinstance(v, Mapping):
                if bool(v.get("manual", False)):
                    detected_manual.add(name)
                try:
                    merged[name] = float(np.clip(float(v.get("p_voto", 0.0)), 0.0, 1.0))
                except (TypeError, ValueError):
                    continue
            else:
                try:
                    merged[name] = float(np.clip(float(v), 0.0, 1.0))
                except (TypeError, ValueError):
                    continue

    if isinstance(new_overrides, Mapping):
        for k, v in new_overrides.items():
            name = str(k).strip()
            if not name:
                continue
            if preserve_manual and name in detected_manual:
                continue
            try:
                merged[name] = float(np.clip(float(v), 0.0, 1.0))
            except (TypeError, ValueError):
                continue

    return merged
