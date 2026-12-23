"""Motore di ricerca globale pure-Python (case/accent-insensitive) per calciatori, club, ruoli e allenatori."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

import pandas as pd

from engine.coaches import (
    DEFAULT_COACHES_REGISTRY,
    compute_coach_impact_by_role,
    get_coach_metadata,
)

_ROLE_QUERY_ALIASES: dict[str, str] = {
    "p": "P",
    "por": "P",
    "port": "P",
    "portiere": "P",
    "portieri": "P",
    "d": "D",
    "dif": "D",
    "difensore": "D",
    "difensori": "D",
    "c": "C",
    "cen": "C",
    "cent": "C",
    "centrocampista": "C",
    "centrocampisti": "C",
    "a": "A",
    "att": "A",
    "attaccante": "A",
    "attaccanti": "A",
}

_SPACE_RE = re.compile(r"\s+")


def _normalize_search_text(text: Any) -> str:
    """Normalizza una stringa in lowercase ASCII-compatibile (rimuove accenti e spazi doppi)."""
    raw = str(text or "").strip()
    if not raw:
        return ""
    decomposed = unicodedata.normalize("NFKD", raw)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return _SPACE_RE.sub(" ", stripped.lower()).strip()


def parse_role_query(query: str) -> str | None:
    """Riconosce query di ruolo italiane o sigle (`P`, `D`, `C`, `A`)."""
    norm = _normalize_search_text(query)
    if not norm:
        return None
    return _ROLE_QUERY_ALIASES.get(norm)


def _match_text_priority(name_norm: str, query_norm: str) -> int | None:
    """Restituisce priorità testuale (`0` exact, `1` prefix, `2` token prefix, `3` substring) o `None`."""
    if not name_norm or not query_norm:
        return None
    if name_norm == query_norm:
        return 0
    if name_norm.startswith(query_norm):
        return 1
    if any(tok.startswith(query_norm) for tok in name_norm.split()):
        return 2
    if query_norm in name_norm:
        return 3
    return None


def search_global_entities(
    query: str,
    master_df: pd.DataFrame,
    coaches_registry: dict[str, dict[str, Any]] | None = None,
    *,
    limit_players: int = 24,
    limit_teams: int = 6,
    limit_coaches: int = 6,
) -> dict[str, Any]:
    """Esegue ricerca globale su calciatori, squadre Serie A e allenatori."""
    raw_q = str(query or "").strip()
    q_norm = _normalize_search_text(raw_q)
    empty_players = pd.DataFrame() if master_df is None else master_df.iloc[0:0].copy()

    if not q_norm or master_df is None or master_df.empty:
        return {
            "query": raw_q,
            "matched_role": None,
            "players": empty_players,
            "teams": [],
            "coaches": [],
        }

    matched_role = parse_role_query(raw_q)
    is_single_char_role = len(q_norm) == 1 and matched_role is not None

    # ── Calciatori ──────────────────────────────────────────────────────────
    work = master_df.copy()
    names_s = work["Nome"].astype(str) if "Nome" in work.columns else pd.Series("", index=work.index)
    teams_s = work["Squadra"].astype(str) if "Squadra" in work.columns else pd.Series("", index=work.index)
    roles_s = (
        work["R"].astype(str).str.strip().str.upper()
        if "R" in work.columns
        else pd.Series("", index=work.index)
    )

    prios: list[int | None] = []
    if is_single_char_role:
        for role_val in roles_s.tolist():
            prios.append(4 if role_val == matched_role else None)
    else:
        for nm, tm, role_val in zip(names_s.tolist(), teams_s.tolist(), roles_s.tolist()):
            nm_norm = _normalize_search_text(nm)
            tm_norm = _normalize_search_text(tm)
            prio = _match_text_priority(nm_norm, q_norm)
            if prio is None and matched_role is not None and role_val == matched_role:
                prio = 4
            if prio is None and q_norm in tm_norm:
                prio = 5
            prios.append(prio)

    work["_prio"] = prios
    work = work[work["_prio"].notna()].copy()
    if not work.empty:
        work["_prio"] = work["_prio"].astype(int)
        work["_ov"] = (
            pd.to_numeric(work["Overall"], errors="coerce").fillna(-1.0)
            if "Overall" in work.columns
            else 0.0
        )
        work["_xfm"] = (
            pd.to_numeric(work["xFM"], errors="coerce").fillna(-1.0)
            if "xFM" in work.columns
            else 0.0
        )
        work["_nome_sort"] = work["Nome"].astype(str).str.lower() if "Nome" in work.columns else ""
        work = work.sort_values(
            by=["_prio", "_ov", "_xfm", "_nome_sort"],
            ascending=[True, False, False, True],
            kind="stable",
        )
        work = work.drop(columns=["_prio", "_ov", "_xfm", "_nome_sort"]).head(max(0, int(limit_players))).reset_index(drop=True)
    else:
        work = empty_players

    # ── Squadre e Allenatori ────────────────────────────────────────────────
    matched_teams: list[str] = []
    matched_coaches: list[dict[str, Any]] = []

    if not is_single_char_role and "Squadra" in master_df.columns:
        all_teams = sorted(
            {str(t).strip() for t in master_df["Squadra"].dropna().astype(str).tolist() if str(t).strip()}
        )

        # Squadre: prefix prima, poi substring, poi ordine alfabetico
        team_hits: list[tuple[int, str]] = []
        for tm in all_teams:
            tm_norm = _normalize_search_text(tm)
            t_prio = _match_text_priority(tm_norm, q_norm)
            if t_prio is not None:
                team_hits.append((t_prio, tm))
        team_hits.sort(key=lambda item: (item[0], item[1].lower()))
        matched_teams = [tm for _, tm in team_hits[: max(0, int(limit_teams))]]

        # Allenatori dal registry con FIA totale read-only
        reg = coaches_registry if coaches_registry is not None else DEFAULT_COACHES_REGISTRY
        fia_df = compute_coach_impact_by_role(master_df)
        fia_lookup: dict[str, float] = {
            str(r["Squadra"]).strip().lower(): float(r["FIA_totale"])
            for r in fia_df.to_dict(orient="records")
        } if not fia_df.empty else {}

        coach_hits: list[tuple[int, str, dict[str, Any]]] = []
        for tm in all_teams:
            meta = get_coach_metadata(tm, coaches_registry=reg)
            coach_name = str(meta.get("nome") or "").strip()
            c_norm = _normalize_search_text(coach_name)
            t_norm = _normalize_search_text(tm)
            c_prio = _match_text_priority(c_norm, q_norm)
            if c_prio is None and q_norm in t_norm:
                c_prio = 4
            if c_prio is not None:
                coach_hits.append(
                    (
                        c_prio,
                        coach_name.lower(),
                        {
                            "coach_name": coach_name,
                            "team": tm,
                            "module": str(meta.get("modulo_preferito") or "—"),
                            "fia": fia_lookup.get(tm.strip().lower(), 0.0),
                        },
                    )
                )
        coach_hits.sort(key=lambda item: (item[0], item[1]))
        matched_coaches = [entry for _, _, entry in coach_hits[: max(0, int(limit_coaches))]]

    return {
        "query": raw_q,
        "matched_role": matched_role,
        "players": work,
        "teams": matched_teams,
        "coaches": matched_coaches,
    }
