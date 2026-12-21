"""Gestione Infermeria & Squalificati (auto-fetch FotMob + override manuali persistenti)."""

from __future__ import annotations

import datetime as dt
import json
import logging
import math
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from engine.ingestion import (
    DATA_RAW_DIR,
    DEFAULT_NAME_MAPPING_PATH,
    FOTMOB_HTTP_HEADERS,
    FOTMOB_LEAGUE_ID,
    FOTMOB_TABLE_PAGE_URL_TEMPLATE,
    _normalize_team,
    _normalize_text,
    _parse_fantacalcio_name,
    _score_name_match,
    canonical_team_name,
    normalize_player_name_key,
)

logger = logging.getLogger(__name__)

DEFAULT_INFORTUNI_PATH: Path = DATA_RAW_DIR / "infortuni.csv"

INFORTUNI_COLS: tuple[str, ...] = (
    "Nome",
    "Squadra",
    "stato_infermeria",
    "giornate_stop",
    "rientro_stimato",
    "motivo",
    "fonte",
)

STATO_DISPONIBILE: str = "Disponibile"
STATO_IN_DUBBIO: str = "In dubbio"
STATO_SQUALIFICATO: str = "Squalificato"
STATO_INFORTUNIO_BREVE: str = "Infortunio breve"
STATO_LUNGO_STOP: str = "Lungo stop"
STATO_STAGIONE_FINITA: str = "Stagione finita"

UNAVAILABLE_INJURY_STATUSES: frozenset[str] = frozenset(
    {
        STATO_SQUALIFICATO,
        STATO_INFORTUNIO_BREVE,
        STATO_LUNGO_STOP,
        STATO_STAGIONE_FINITA,
    }
)

ALLOWED_INJURY_STATUSES: tuple[str, ...] = (
    STATO_DISPONIBILE,
    STATO_IN_DUBBIO,
    STATO_SQUALIFICATO,
    STATO_INFORTUNIO_BREVE,
    STATO_LUNGO_STOP,
    STATO_STAGIONE_FINITA,
)

INJURY_STATUS_DEFAULTS: dict[str, int] = {
    STATO_DISPONIBILE: 0,
    STATO_IN_DUBBIO: 0,
    STATO_SQUALIFICATO: 1,
    STATO_INFORTUNIO_BREVE: 2,
    STATO_LUNGO_STOP: 8,
    STATO_STAGIONE_FINITA: 25,
}

LONG_TERM_STOP_THRESHOLD: int = 4
SEVERE_STOP_THRESHOLD: int = 8
DOUBTFUL_P_VOTO_CAP: float = 0.35
SEASON_TOTAL_ROUNDS: int = 38

DIFFIDATI_YELLOW_COUNTS: frozenset[int] = frozenset({4, 9, 14})
SUSPENSION_YELLOW_COUNTS: frozenset[int] = frozenset({5, 10, 15})
INJURY_SOURCE_PRIORITY: dict[str, int] = {
    "demo": 1,
    "fotmob": 1,
    "auto_disciplinary": 2,
    "manual": 3,
}

_MONTH_NAME_TO_NUM: dict[str, int] = {
    "january": 1,
    "jan": 1,
    "gennaio": 1,
    "february": 2,
    "feb": 2,
    "febbraio": 2,
    "march": 3,
    "mar": 3,
    "marzo": 3,
    "april": 4,
    "apr": 4,
    "aprile": 4,
    "may": 5,
    "maggio": 5,
    "june": 6,
    "jun": 6,
    "giugno": 6,
    "july": 7,
    "jul": 7,
    "luglio": 7,
    "august": 8,
    "aug": 8,
    "agosto": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "settembre": 9,
    "october": 10,
    "oct": 10,
    "ottobre": 10,
    "november": 11,
    "nov": 11,
    "novembre": 11,
    "december": 12,
    "dec": 12,
    "dicembre": 12,
}

_PERIOD_TO_DAY: dict[str, int] = {
    "early": 5,
    "start": 5,
    "inizio": 5,
    "mid": 15,
    "meta": 15,
    "metà": 15,
    "late": 25,
    "end": 27,
    "fine": 25,
}

_SUSPENSION_TYPES: frozenset[str] = frozenset(
    {"suspension", "suspended", "redcard", "yellowcards", "disciplinary", "ban"}
)


def empty_injuries_df() -> pd.DataFrame:
    """Restituisce un DataFrame infermeria vuoto con lo schema canonico."""
    return pd.DataFrame(columns=list(INFORTUNI_COLS))


def default_stop_for_status(stato_infermeria: str, current_round: int = 13) -> int:
    """Restituisce il numero di `giornate_stop` di default per uno stato infermeria."""
    stato = normalize_injury_status(stato_infermeria)
    if stato == STATO_STAGIONE_FINITA:
        return max(1, SEASON_TOTAL_ROUNDS - int(max(0, min(current_round, SEASON_TOTAL_ROUNDS))))
    return int(INJURY_STATUS_DEFAULTS.get(stato, 0))


def normalize_injury_status(raw_status: Any) -> str:
    """Normalizza una stringa stato infermeria su uno dei valori ammessi."""
    if raw_status is None or (isinstance(raw_status, float) and math.isnan(raw_status)):
        return STATO_DISPONIBILE
    cleaned = str(raw_status).strip()
    if not cleaned:
        return STATO_DISPONIBILE
    low = cleaned.lower()
    for allowed in ALLOWED_INJURY_STATUSES:
        if low == allowed.lower():
            return allowed
    if "stagione" in low or "season" in low:
        return STATO_STAGIONE_FINITA
    if "squal" in low or "susp" in low:
        return STATO_SQUALIFICATO
    if "dubb" in low or "doubt" in low:
        return STATO_IN_DUBBIO
    if "lung" in low or "long" in low:
        return STATO_LUNGO_STOP
    if "infort" in low or "injur" in low or "stop" in low:
        return STATO_INFORTUNIO_BREVE
    if low == "out" or low.startswith("out ") or "🔴 out" in low or "indisp" in low:
        return STATO_INFORTUNIO_BREVE
    return STATO_DISPONIBILE


def is_definitely_unavailable(stato_infermeria: Any, giornate_stop: Any = 0) -> bool:
    """Restituisce True solo se il giocatore è sicuramente indisponibile (escluso 'In dubbio')."""
    stato = normalize_injury_status(stato_infermeria)
    try:
        stop_val = int(round(float(giornate_stop))) if giornate_stop is not None and pd.notna(giornate_stop) else 0
    except (TypeError, ValueError):
        stop_val = 0
    return (stato in UNAVAILABLE_INJURY_STATUSES) or (stop_val >= 1)


def format_injury_badge(stato_infermeria: Any, giornate_stop: Any = 0) -> str:
    """Formatta un badge compatto per le tabelle UI (`✅`, `⚠️ In dubbio`, `🟥 Squal. (1g)`, `🚑 Stop (6g)`)."""
    stato = normalize_injury_status(stato_infermeria)
    try:
        stop_val = int(round(float(giornate_stop))) if giornate_stop is not None and pd.notna(giornate_stop) else 0
    except (TypeError, ValueError):
        stop_val = 0
    stop_val = max(0, stop_val)

    if stato == STATO_DISPONIBILE:
        return "✅"
    if stato == STATO_IN_DUBBIO:
        return "⚠️ In dubbio"
    if stato == STATO_SQUALIFICATO:
        return f"🟥 Squal. ({max(1, stop_val)}g)"
    if stato == STATO_STAGIONE_FINITA:
        return f"🏥 Stag. finita ({max(1, stop_val)}g)" if stop_val > 0 else "🏥 Stag. finita"
    return f"🚑 Stop ({max(1, stop_val)}g)"


def _parse_return_date(
    expected_return: str,
    expected_return_date: str = "",
    reference_date: dt.date | None = None,
) -> dt.date | None:
    """Estrae una data stimata di rientro da ISO timestamp o etichetta FotMob (es. 'Late January 2027')."""
    today = reference_date or dt.date.today()

    if expected_return_date:
        iso_clean = str(expected_return_date).strip()
        m_iso = re.match(r"(\d{4})-(\d{2})-(\d{2})", iso_clean)
        if m_iso:
            try:
                return dt.date(int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3)))
            except ValueError:
                pass

    text = str(expected_return or "").strip()
    if not text:
        return None

    # ISO diretta dentro expected_return
    m_iso2 = re.match(r"(\d{4})-(\d{2})-(\d{2})", text)
    if m_iso2:
        try:
            return dt.date(int(m_iso2.group(1)), int(m_iso2.group(2)), int(m_iso2.group(3)))
        except ValueError:
            pass

    low = text.lower()
    # Pattern: "Early/Mid/Late Month YYYY" oppure "Month YYYY"
    m_period = re.search(
        r"\b(?:(early|mid|late|start|end|inizio|meta|metà|fine)\s+)?([a-z]+)\s+(\d{4})\b",
        low,
    )
    if m_period:
        period_tok, month_tok, year_tok = m_period.group(1), m_period.group(2), m_period.group(3)
        month_num = _MONTH_NAME_TO_NUM.get(month_tok)
        if month_num is not None:
            day_num = _PERIOD_TO_DAY.get(period_tok or "mid", 15)
            year_num = int(year_tok)
            try:
                return dt.date(year_num, month_num, min(day_num, 28))
            except ValueError:
                pass

    # Pattern: "Month DD, YYYY" o "DD Month YYYY"
    m_mdy = re.search(r"\b([a-z]+)\s+(\d{1,2})(?:,\s*|\s+)(\d{4})\b", low)
    if m_mdy:
        month_num = _MONTH_NAME_TO_NUM.get(m_mdy.group(1))
        if month_num is not None:
            try:
                return dt.date(int(m_mdy.group(3)), month_num, int(m_mdy.group(2)))
            except ValueError:
                pass

    m_dmy = re.search(r"\b(\d{1,2})\s+([a-z]+)\s+(\d{4})\b", low)
    if m_dmy:
        month_num = _MONTH_NAME_TO_NUM.get(m_dmy.group(2))
        if month_num is not None:
            try:
                return dt.date(int(m_dmy.group(3)), month_num, int(m_dmy.group(1)))
            except ValueError:
                pass

    # Pattern senza anno: "Early/Mid/Late Month" -> inferisce anno futuro più vicino
    m_no_yr = re.search(r"\b(?:(early|mid|late)\s+)?([a-z]+)\b", low)
    if m_no_yr and m_no_yr.group(2) in _MONTH_NAME_TO_NUM:
        month_num = _MONTH_NAME_TO_NUM[m_no_yr.group(2)]
        day_num = _PERIOD_TO_DAY.get(m_no_yr.group(1) or "mid", 15)
        year_num = today.year + (1 if month_num < today.month else 0)
        try:
            return dt.date(year_num, month_num, min(day_num, 28))
        except ValueError:
            pass

    return None


def classify_fotmob_unavailability(
    unav_type: str,
    expected_return: str = "",
    expected_return_date: str = "",
    current_round: int = 13,
    reference_date: dt.date | None = None,
) -> tuple[str, int, str, str]:
    """Converte i metadati FotMob in `(stato_infermeria, giornate_stop, rientro_stimato, motivo)`."""
    today = reference_date or dt.date.today()
    remaining_rounds = max(1, SEASON_TOTAL_ROUNDS - int(max(0, min(current_round, SEASON_TOTAL_ROUNDS - 1))))

    raw_type = str(unav_type or "injury").strip()
    type_low = raw_type.lower()
    ret_text = str(expected_return or "").strip()
    ret_low = ret_text.lower()
    ret_date_raw = str(expected_return_date or "").strip()

    parsed_date = _parse_return_date(ret_text, ret_date_raw, reference_date=today)
    rientro_label = parsed_date.isoformat() if parsed_date is not None else ret_text

    # 1. Squalifica
    if type_low in _SUSPENSION_TYPES or "susp" in type_low or "card" in type_low:
        stop_days = (parsed_date - today).days if parsed_date is not None else 0
        stop_g = min(remaining_rounds, max(1, math.ceil(stop_days / 7.0))) if stop_days > 0 else 1
        return STATO_SQUALIFICATO, int(stop_g), rientro_label or "Prossimo turno", "Squalifica"

    # 2. Impegno con nazionale (es. Coppa d'Africa / nazionali giovanili)
    is_intl = "international" in type_low or "national" in type_low
    motivo_base = "Impegno nazionale" if is_intl else "Infortunio (FotMob)"

    # 3. Stagione finita esplicita
    if "out for season" in ret_low or "rest of season" in ret_low or "season-ending" in ret_low:
        return STATO_STAGIONE_FINITA, int(remaining_rounds), ret_text or "Fine stagione", "Stagione finita (FotMob)"

    # 4. In dubbio / rientro in gruppo
    if "doubt" in ret_low or "back in training" in ret_low or "questionable" in ret_low:
        motivo_dub = "In rientro (gruppo)" if "training" in ret_low else "In dubbio (FotMob)"
        return STATO_IN_DUBBIO, 0, ret_text or "In dubbio", motivo_dub

    # 5. Durate testuali brevi (es. "A few days", "About 1-2 weeks", "3 weeks")
    if "few days" in ret_low or "day" in ret_low:
        return STATO_INFORTUNIO_BREVE, 1, ret_text, motivo_base

    m_weeks = re.search(r"(\d+)\s*(?:-\s*(\d+))?\s*week", ret_low)
    if m_weeks:
        w_hi = int(m_weeks.group(2) or m_weeks.group(1))
        stop_g = min(remaining_rounds, max(1, w_hi))
    elif parsed_date is not None:
        days_delta = (parsed_date - today).days
        stop_g = min(remaining_rounds, max(1, math.ceil(days_delta / 7.0))) if days_delta > 0 else 1
    else:
        # "Unknown" o testo non parsabile -> stop prudenziale breve (2 giornate)
        stop_g = min(remaining_rounds, INJURY_STATUS_DEFAULTS[STATO_INFORTUNIO_BREVE])

    if stop_g >= 12 or stop_g >= remaining_rounds:
        stato = STATO_STAGIONE_FINITA if stop_g >= 12 else STATO_LUNGO_STOP
    elif stop_g >= 5:
        stato = STATO_LUNGO_STOP
    else:
        stato = STATO_INFORTUNIO_BREVE

    return stato, int(stop_g), rientro_label or "N/D", motivo_base


def _extract_next_data_from_html(html_text: str) -> dict[str, Any]:
    """Estrae il JSON `__NEXT_DATA__` da una pagina HTML FotMob."""
    match = re.search(
        r'<script\s+id="__NEXT_DATA__"[^>]*>(.*?)</script>',
        str(html_text),
        flags=re.DOTALL,
    )
    if not match:
        raise ValueError("Tag <script id=\"__NEXT_DATA__\"> non trovato nella pagina FotMob.")
    return json.loads(match.group(1))


def parse_fotmob_team_unavailable(
    team_next_data: dict[str, Any],
    team_name: str,
    team_id: int | str | None = None,
    current_round: int = 13,
    reference_date: dt.date | None = None,
) -> list[dict[str, Any]]:
    """Estrae gli indisponibili da `__NEXT_DATA__` di una pagina squadra FotMob (funzione pura offline)."""
    page_props = team_next_data.get("props", {}).get("pageProps", {})
    fallback = page_props.get("fallback", {})

    team_payload: dict[str, Any] = {}
    if isinstance(fallback, dict):
        if team_id is not None and f"team-{team_id}" in fallback:
            team_payload = fallback[f"team-{team_id}"] or {}
        else:
            for key, val in fallback.items():
                if str(key).startswith("team-") and isinstance(val, dict):
                    team_payload = val
                    break
    if not team_payload and isinstance(page_props.get("overview"), dict):
        team_payload = page_props

    overview = team_payload.get("overview") if isinstance(team_payload, dict) else {}
    last_lineup = overview.get("lastLineupStats") if isinstance(overview, dict) else {}
    unavailable = last_lineup.get("unavailable") if isinstance(last_lineup, dict) else []
    if not isinstance(unavailable, list):
        return []

    canon_team = canonical_team_name(team_name)
    records: list[dict[str, Any]] = []
    for player in unavailable:
        if not isinstance(player, dict):
            continue
        p_name = str(player.get("name", "")).strip()
        if not p_name:
            continue
        unav = player.get("unavailability") if isinstance(player.get("unavailability"), dict) else {}
        stato, stop_g, rientro, motivo = classify_fotmob_unavailability(
            unav_type=str(unav.get("type", "injury")),
            expected_return=str(unav.get("expectedReturn", "")),
            expected_return_date=str(unav.get("expectedReturnDate", "")),
            current_round=current_round,
            reference_date=reference_date,
        )
        records.append(
            {
                "fotmob_name": p_name,
                "Squadra": canon_team,
                "stato_infermeria": stato,
                "giornate_stop": int(stop_g),
                "rientro_stimato": rientro,
                "motivo": motivo,
                "fonte": "fotmob",
            }
        )
    return records


def _load_reverse_name_mapping(mapping_path: Path | str = DEFAULT_NAME_MAPPING_PATH) -> dict[str, str]:
    """Carica `name_mapping.json` invertito `{external_norm_name: canonical_listone_name}`."""
    path = Path(mapping_path)
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    rev: dict[str, str] = {}
    for fc_name, ext_name in raw.items():
        if not ext_name:
            continue
        rev[_normalize_text(str(ext_name))] = str(fc_name).strip()
    return rev


def match_injuries_to_listone(
    raw_records: list[dict[str, Any]],
    master_df: pd.DataFrame,
    mapping_path: Path | str = DEFAULT_NAME_MAPPING_PATH,
    same_team_threshold: float = 82.0,
    cross_team_threshold: float = 92.0,
) -> pd.DataFrame:
    """Allinea gli indisponibili FotMob sui nomi canonici del listone tramite `rapidfuzz`."""
    if not raw_records or master_df.empty or "Nome" not in master_df.columns:
        return empty_injuries_df()

    rev_mapping = _load_reverse_name_mapping(mapping_path)

    # Indicizza i giocatori del listone per nome e squadra
    listone_entries: list[dict[str, Any]] = []
    by_exact_name: dict[str, dict[str, Any]] = {}
    by_team: dict[str, list[dict[str, Any]]] = {}

    for rec in master_df[["Nome", "Squadra"]].drop_duplicates(subset=["Nome"]).to_dict(orient="records"):
        fc_name = str(rec["Nome"]).strip()
        fc_team = canonical_team_name(str(rec.get("Squadra", "")).strip())
        fc_team_norm = _normalize_team(fc_team)
        fc_norm = _normalize_text(fc_name)
        fc_surname, fc_initials = _parse_fantacalcio_name(fc_name)
        entry = {
            "Nome": fc_name,
            "Squadra": fc_team,
            "team_norm": fc_team_norm,
            "norm_name": fc_norm,
            "surname": fc_surname,
            "initials": fc_initials,
        }
        listone_entries.append(entry)
        by_exact_name[fc_name.lower()] = entry
        by_team.setdefault(fc_team_norm, []).append(entry)

    matched_rows: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    for raw in raw_records:
        fm_name = str(raw.get("fotmob_name", raw.get("Nome", ""))).strip()
        if not fm_name:
            continue
        fm_norm = _normalize_text(fm_name)
        fm_team_norm = _normalize_team(str(raw.get("Squadra", "")))

        matched_entry: dict[str, Any] | None = None

        # 1. Override esplicito da name_mapping.json
        mapped_fc = rev_mapping.get(fm_norm)
        if mapped_fc and mapped_fc.lower() in by_exact_name:
            matched_entry = by_exact_name[mapped_fc.lower()]

        # 2. Match esatto sul nome (preferendo stessa squadra)
        if matched_entry is None:
            for cand in by_team.get(fm_team_norm, []):
                if cand["norm_name"] == fm_norm:
                    matched_entry = cand
                    break

        # 3. Fuzzy matching intra-squadra
        if matched_entry is None:
            best_score = 0.0
            best_cand: dict[str, Any] | None = None
            for cand in by_team.get(fm_team_norm, []):
                sc = _score_name_match(
                    fc_surname=cand["surname"],
                    fc_initials=cand["initials"],
                    us_norm_name=fm_norm,
                    same_team=True,
                )
                if sc > best_score:
                    best_score = sc
                    best_cand = cand
            if best_cand is not None and best_score >= same_team_threshold:
                matched_entry = best_cand

        # 4. Fallback fuzzy cross-squadra ad alta confidenza (es. trasferimenti)
        if matched_entry is None:
            best_score = 0.0
            best_cand = None
            for cand in listone_entries:
                sc = _score_name_match(
                    fc_surname=cand["surname"],
                    fc_initials=cand["initials"],
                    us_norm_name=fm_norm,
                    same_team=False,
                )
                if sc > best_score:
                    best_score = sc
                    best_cand = cand
            if best_cand is not None and best_score >= cross_team_threshold:
                matched_entry = best_cand

        if matched_entry is None:
            continue

        key_lower = matched_entry["Nome"].lower()
        if key_lower in seen_names:
            continue
        seen_names.add(key_lower)

        matched_rows.append(
            {
                "Nome": matched_entry["Nome"],
                "Squadra": matched_entry["Squadra"],
                "stato_infermeria": normalize_injury_status(raw.get("stato_infermeria")),
                "giornate_stop": max(0, int(raw.get("giornate_stop", 0))),
                "rientro_stimato": str(raw.get("rientro_stimato", "")).strip(),
                "motivo": str(raw.get("motivo", "")).strip(),
                "fonte": str(raw.get("fonte", "fotmob")).strip().lower() or "fotmob",
            }
        )

    if not matched_rows:
        return empty_injuries_df()

    df = pd.DataFrame(matched_rows, columns=list(INFORTUNI_COLS))
    return df.sort_values(by=["giornate_stop", "Squadra", "Nome"], ascending=[False, True, True]).reset_index(drop=True)


def _normalize_injuries_df(df: pd.DataFrame) -> pd.DataFrame:
    """Garantisce schema canonico e tipi puliti per un DataFrame infermeria."""
    if df is None or df.empty:
        return empty_injuries_df()

    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    for col in INFORTUNI_COLS:
        if col not in out.columns:
            out[col] = 0 if col == "giornate_stop" else ""

    out = out[list(INFORTUNI_COLS)].copy()
    out["Nome"] = out["Nome"].astype("object").fillna("").astype(str).str.strip()
    out = out[out["Nome"] != ""].copy()
    if out.empty:
        return empty_injuries_df()

    out["Squadra"] = out["Squadra"].astype("object").fillna("").astype(str).str.strip().map(canonical_team_name)
    out["stato_infermeria"] = out["stato_infermeria"].map(normalize_injury_status)
    out["giornate_stop"] = (
        pd.to_numeric(out["giornate_stop"], errors="coerce").fillna(0).clip(lower=0).round().astype(int)
    )
    # Coerenza minima: Disponibile / In dubbio hanno sempre 0 giornate_stop
    zero_mask = out["stato_infermeria"].isin([STATO_DISPONIBILE, STATO_IN_DUBBIO])
    out.loc[zero_mask, "giornate_stop"] = 0

    out["rientro_stimato"] = out["rientro_stimato"].astype("object").fillna("").astype(str).str.strip()
    out["motivo"] = out["motivo"].astype("object").fillna("").astype(str).str.strip()
    out["fonte"] = out["fonte"].astype("object").fillna("manual").astype(str).str.strip().str.lower()
    out.loc[~out["fonte"].isin(["fotmob", "auto_disciplinary", "manual", "demo"]), "fonte"] = "manual"

    # Deduplica per Nome (case-insensitive): priorità manual > auto_disciplinary > fotmob/demo
    out["_src_prio"] = out["fonte"].map(INJURY_SOURCE_PRIORITY).fillna(1).astype(int)
    out["_name_key"] = out["Nome"].str.lower()
    out = (
        out.sort_values(by=["_src_prio"], ascending=[True])
        .drop_duplicates(subset=["_name_key"], keep="last")
        .drop(columns=["_src_prio", "_name_key"])
        .sort_values(by=["giornate_stop", "Squadra", "Nome"], ascending=[False, True, True])
        .reset_index(drop=True)
    )
    return out


def detect_disciplinary_suspensions(
    listone_df: pd.DataFrame,
    latest_matchday_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """Rileva squalifiche deterministiche dall'ultima giornata e dalle ammonizioni cumulate.

    Regole:
      - Espulsione: `Esp >= 1` nell'ultima giornata -> `Squalificato`, `giornate_stop = 1`,
        `motivo = "Espulsione ultima giornata"`, `fonte = "auto_disciplinary"`.
      - Somma ammonizioni: `Amm in {5, 10, 15}` nel listone **e** `Amm >= 1` nell'ultima
        giornata -> `Squalificato`, `giornate_stop = 1`,
        `motivo = "Squalifica per somma ammonizioni"`, `fonte = "auto_disciplinary"`.
    """
    if listone_df is None or listone_df.empty or latest_matchday_df is None or latest_matchday_df.empty:
        return empty_injuries_df()

    latest = latest_matchday_df.copy()
    max_g: int | None = None
    if "G" in latest.columns:
        g_num = pd.to_numeric(latest["G"], errors="coerce")
        if g_num.notna().any():
            max_g = int(g_num.max())
            latest = latest[g_num == max_g].copy()

    if latest.empty:
        return empty_injuries_df()

    latest["_esp"] = pd.to_numeric(latest["Esp"], errors="coerce").fillna(0).astype(int) if "Esp" in latest.columns else 0
    latest["_amm"] = pd.to_numeric(latest["Amm"], errors="coerce").fillna(0).astype(int) if "Amm" in latest.columns else 0

    # Aggrega per giocatore nell'ultima giornata (per Id, Nome lower e chiave normalizzata)
    esp_by_id: set[int] = set()
    amm_by_id: set[int] = set()
    esp_by_name: set[str] = set()
    amm_by_name: set[str] = set()
    esp_by_norm: set[str] = set()
    amm_by_norm: set[str] = set()
    has_latest_id = "Id" in latest.columns

    for rec in latest.to_dict(orient="records"):
        nm_l = str(rec.get("Nome", "")).strip().lower()
        nm_norm = normalize_player_name_key(nm_l)
        pid = int(rec["Id"]) if has_latest_id and pd.notna(rec.get("Id")) else None
        if int(rec["_esp"]) >= 1:
            if pid is not None:
                esp_by_id.add(pid)
            if nm_l:
                esp_by_name.add(nm_l)
            if nm_norm:
                esp_by_norm.add(nm_norm)
        if int(rec["_amm"]) >= 1:
            if pid is not None:
                amm_by_id.add(pid)
            if nm_l:
                amm_by_name.add(nm_l)
            if nm_norm:
                amm_by_norm.add(nm_norm)

    has_list_id = "Id" in listone_df.columns
    amm_list_col = "Amm" if "Amm" in listone_df.columns else ("ammonizioni" if "ammonizioni" in listone_df.columns else None)
    rientro_label = f"G{min(SEASON_TOTAL_ROUNDS, max_g + 2)}" if max_g is not None else "Prossimo turno"

    rows: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    for rec in listone_df.to_dict(orient="records"):
        nome = str(rec.get("Nome", "")).strip()
        if not nome:
            continue
        nm_l = nome.lower()
        nm_norm = normalize_player_name_key(nm_l)
        if nm_l in seen_names:
            continue
        squadra = canonical_team_name(str(rec.get("Squadra", "")).strip())
        pid = int(rec["Id"]) if has_list_id and pd.notna(rec.get("Id")) else None
        cum_amm = int(pd.to_numeric(rec.get(amm_list_col, 0), errors="coerce") or 0) if amm_list_col else 0

        had_red = (pid is not None and pid in esp_by_id) or (nm_l in esp_by_name) or (bool(nm_norm) and nm_norm in esp_by_norm)
        had_yellow_latest = (pid is not None and pid in amm_by_id) or (nm_l in amm_by_name) or (bool(nm_norm) and nm_norm in amm_by_norm)

        if had_red:
            seen_names.add(nm_l)
            rows.append(
                {
                    "Nome": nome,
                    "Squadra": squadra,
                    "stato_infermeria": STATO_SQUALIFICATO,
                    "giornate_stop": 1,
                    "rientro_stimato": rientro_label,
                    "motivo": "Espulsione ultima giornata",
                    "fonte": "auto_disciplinary",
                }
            )
        elif cum_amm in SUSPENSION_YELLOW_COUNTS and had_yellow_latest:
            seen_names.add(nm_l)
            rows.append(
                {
                    "Nome": nome,
                    "Squadra": squadra,
                    "stato_infermeria": STATO_SQUALIFICATO,
                    "giornate_stop": 1,
                    "rientro_stimato": rientro_label,
                    "motivo": "Squalifica per somma ammonizioni",
                    "fonte": "auto_disciplinary",
                }
            )

    if not rows:
        return empty_injuries_df()
    return _normalize_injuries_df(pd.DataFrame(rows, columns=list(INFORTUNI_COLS)))


def load_injuries(csv_path: Path | str = DEFAULT_INFORTUNI_PATH) -> pd.DataFrame:
    """Carica `infortuni.csv` (restituisce DataFrame vuoto con schema canonico se assente)."""
    path = Path(csv_path)
    if not path.exists():
        return empty_injuries_df()
    try:
        raw = pd.read_csv(path)
    except Exception as exc:
        logger.warning("Impossibile leggere %s (%s): uso infermeria vuota", path, exc)
        return empty_injuries_df()
    return _normalize_injuries_df(raw)


def merge_injuries_with_manual(
    fotmob_df: pd.DataFrame,
    existing_csv_path: Path | str = DEFAULT_INFORTUNI_PATH,
    auto_disciplinary_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Fonde infermeria FotMob, squalifiche automatiche disciplinari e override manuali.

    Gerarchia di priorità rigorosa: `manual` > `auto_disciplinary` > `fotmob`.
    Ogni riga con `fonte == "manual"` nel CSV esistente vince sempre e non viene mai
    sovrascritta (anche se l'utente ha forzato manualmente il giocatore a `"Disponibile"`).
    """
    existing = load_injuries(existing_csv_path)
    manual_rows = existing[existing["fonte"] == "manual"].copy() if not existing.empty else empty_injuries_df()
    manual_keys = {nm.strip().lower() for nm in manual_rows["Nome"].astype(str)} if not manual_rows.empty else set()

    if auto_disciplinary_df is not None:
        disc_rows = _normalize_injuries_df(auto_disciplinary_df)
        if not disc_rows.empty:
            disc_rows = disc_rows.copy()
            disc_rows["fonte"] = "auto_disciplinary"
    else:
        disc_rows = (
            existing[existing["fonte"] == "auto_disciplinary"].copy()
            if not existing.empty
            else empty_injuries_df()
        )

    if not disc_rows.empty and manual_keys:
        disc_rows = disc_rows[~disc_rows["Nome"].str.lower().isin(manual_keys)].copy()
    disc_keys = {nm.strip().lower() for nm in disc_rows["Nome"].astype(str)} if not disc_rows.empty else set()

    fm_clean = _normalize_injuries_df(fotmob_df)
    if not fm_clean.empty:
        fm_clean = fm_clean.copy()
        fm_clean["fonte"] = "fotmob"
        blocked_keys = manual_keys | disc_keys
        if blocked_keys:
            fm_clean = fm_clean[~fm_clean["Nome"].str.lower().isin(blocked_keys)].copy()

    combined = pd.concat([fm_clean, disc_rows, manual_rows], ignore_index=True)
    return _normalize_injuries_df(combined)


def save_manual_injury_override(
    nome: str,
    squadra: str,
    stato_infermeria: str,
    giornate_stop: int,
    motivo: str = "",
    rientro_stimato: str = "",
    csv_path: Path | str = DEFAULT_INFORTUNI_PATH,
) -> pd.DataFrame:
    """Salva o aggiorna un override manuale persistente in `infortuni.csv` (`fonte = 'manual'`)."""
    nome_clean = str(nome).strip()
    if not nome_clean:
        raise ValueError("Il nome giocatore è obbligatorio per salvare un override infermeria.")

    stato_clean = normalize_injury_status(stato_infermeria)
    stop_clean = 0 if stato_clean in (STATO_DISPONIBILE, STATO_IN_DUBBIO) else max(1, int(giornate_stop))

    existing = load_injuries(csv_path)
    if not existing.empty:
        existing = existing[existing["Nome"].str.lower() != nome_clean.lower()].copy()

    new_row = pd.DataFrame(
        [
            {
                "Nome": nome_clean,
                "Squadra": canonical_team_name(str(squadra).strip()),
                "stato_infermeria": stato_clean,
                "giornate_stop": stop_clean,
                "rientro_stimato": str(rientro_stimato or "").strip(),
                "motivo": str(motivo or "").strip() or ("Override manuale" if stato_clean != STATO_DISPONIBILE else "Rientrato (override manuale)"),
                "fonte": "manual",
            }
        ],
        columns=list(INFORTUNI_COLS),
    )

    updated = _normalize_injuries_df(pd.concat([existing, new_row], ignore_index=True))
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    updated.to_csv(path, index=False)
    return updated


def fetch_fotmob_injuries(
    master_df: pd.DataFrame,
    current_round: int = 13,
    league_id: int = FOTMOB_LEAGUE_ID,
    output_path: Path | str | None = DEFAULT_INFORTUNI_PATH,
    mapping_path: Path | str = DEFAULT_NAME_MAPPING_PATH,
    reference_date: dt.date | None = None,
    timeout: int = 20,
    max_workers: int = 5,
) -> pd.DataFrame:
    """Scarica best-effort gli indisponibili delle 20 squadre Serie A da FotMob.

    Fonde automaticamente con gli override manuali in `output_path` (che non vengono mai
    sovrascritti) e degrada silenziosamente in caso di assenza rete o errore HTTP.
    """
    existing_fallback = load_injuries(output_path) if output_path is not None else empty_injuries_df()

    try:
        table_url = FOTMOB_TABLE_PAGE_URL_TEMPLATE.format(league_id=league_id)
        resp = requests.get(table_url, headers=FOTMOB_HTTP_HEADERS, timeout=timeout)
        resp.raise_for_status()
        table_data = _extract_next_data_from_html(resp.text)

        table_blocks = table_data.get("props", {}).get("pageProps", {}).get("table", [])
        teams_list: list[dict[str, Any]] = []
        if isinstance(table_blocks, list) and table_blocks:
            teams_list = (
                table_blocks[0]
                .get("data", {})
                .get("table", {})
                .get("all", [])
            ) or []

        if not teams_list:
            logger.warning("FotMob injuries: nessuna squadra trovata in %s", table_url)
            return existing_fallback

        def _fetch_single_team(team_info: dict[str, Any]) -> list[dict[str, Any]]:
            page_url = str(team_info.get("pageUrl", "")).strip()
            t_name = str(team_info.get("name", "")).strip()
            t_id = team_info.get("id")
            if not page_url or not t_name:
                return []
            full_url = page_url if page_url.startswith("http") else f"https://www.fotmob.com{page_url}"
            r = requests.get(full_url, headers=FOTMOB_HTTP_HEADERS, timeout=timeout)
            r.raise_for_status()
            team_nd = _extract_next_data_from_html(r.text)
            return parse_fotmob_team_unavailable(
                team_next_data=team_nd,
                team_name=t_name,
                team_id=t_id,
                current_round=current_round,
                reference_date=reference_date,
            )

        all_raw_records: list[dict[str, Any]] = []
        failed_teams = 0
        with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as executor:
            futures = [executor.submit(_fetch_single_team, tm) for tm in teams_list]
            for fut in as_completed(futures):
                try:
                    all_raw_records.extend(fut.result())
                except Exception as exc:
                    failed_teams += 1
                    logger.debug("FotMob injuries: errore fetch singola squadra: %s", exc)

        if not all_raw_records and failed_teams >= len(teams_list):
            logger.warning("FotMob injuries: tutte le richieste squadra sono fallite; mantengo cache locale.")
            return existing_fallback

        matched_df = match_injuries_to_listone(
            raw_records=all_raw_records,
            master_df=master_df,
            mapping_path=mapping_path,
        )
        merged_df = (
            merge_injuries_with_manual(matched_df, existing_csv_path=output_path)
            if output_path is not None
            else matched_df
        )
        if output_path is not None:
            out_file = Path(output_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            merged_df.to_csv(out_file, index=False)
        return merged_df
    except Exception as exc:
        logger.warning("FotMob injuries fetch non riuscito (%s): fallback silenzioso su file locale.", exc)
        return existing_fallback
