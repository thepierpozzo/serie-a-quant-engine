"""Probabili automatiche: decay esponenziale 5G + segnali XI FotMob + tag titolarità."""

from __future__ import annotations

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from engine.ingestion import (
    DATA_RAW_DIR,
    DEFAULT_NAME_MAPPING_PATH,
    FOTMOB_FIXTURES_PAGE_URL_TEMPLATE,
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
from engine.injuries import (
    STATO_IN_DUBBIO,
    is_definitely_unavailable,
    normalize_injury_status,
)

logger = logging.getLogger(__name__)

DEFAULT_LINEUP_SIGNALS_PATH: Path = DATA_RAW_DIR / "fotmob_lineups.csv"
DEFAULT_MANUAL_LINEUP_SIGNALS_JSON: Path = DATA_RAW_DIR / "lineup_signals.json"

LINEUP_SIGNALS_COLS: tuple[str, ...] = (
    "Nome",
    "Squadra",
    "fotmob_xi_status",
    "lineup_type",
    "fonte",
)

RECENT_DECAY_WEIGHTS: tuple[float, ...] = (1.00, 0.80, 0.60, 0.45, 0.30)

TREND_UP: str = "📈 In crescita"
TREND_DOWN: str = "📉 In calo"
TREND_STABLE: str = "➡️ Stabile"

XI_STARTER: str = "Titolare"
XI_BENCH: str = "Panchina"
XI_UNKNOWN: str = "Sconosciuto"

TAG_TITOLARE: str = "🟢 Titolare"
TAG_BALLOTTAGGIO: str = "🟡 Ballottaggio"
TAG_PANCHINA: str = "🟠 Panchina"
TAG_OUT: str = "🔴 Out"


def empty_lineup_signals_df() -> pd.DataFrame:
    """Restituisce un DataFrame segnali XI FotMob vuoto con schema canonico."""
    return pd.DataFrame(columns=list(LINEUP_SIGNALS_COLS))


def _parse_optional_prob(val: Any) -> float | None:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    try:
        parsed = float(str(val).strip().replace(",", "."))
    except (TypeError, ValueError):
        return None
    if not np.isfinite(parsed):
        return None
    if parsed > 1.0:
        parsed = parsed / 100.0
    return float(np.clip(parsed, 0.0, 1.0))


def load_manual_lineup_signals_json(
    json_path: Path | str | None = DEFAULT_MANUAL_LINEUP_SIGNALS_JSON,
) -> dict[str, dict[str, float | None]]:
    """Carica eventuali override manuali di titolarità da `lineup_signals.json`.

    Supporta dizionario piatto `{"Nome": 0.85}`, dizionario annidato
    `{"giocatori": {"Nome": {"p_voto": 0.85, "p_start": 0.70}}}` oppure lista di record.
    Restituisce `{nome_lower: {"p_voto": float | None, "p_start": float | None}}`.
    """
    if json_path is None:
        return {}
    path = Path(json_path)
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Impossibile leggere %s (%s): ignoro override manuali.", path, exc)
        return {}

    overrides: dict[str, dict[str, float | None]] = {}
    if isinstance(raw, dict):
        source = raw.get("giocatori", raw) if isinstance(raw.get("giocatori"), dict) else raw
        if not isinstance(source, dict):
            return {}
        for name, val in source.items():
            nm_k = str(name).strip().lower()
            if not nm_k:
                continue
            if isinstance(val, dict):
                pv = _parse_optional_prob(val.get("p_voto", val.get("p_voto_auto")))
                ps = _parse_optional_prob(val.get("p_start", val.get("p_start_auto")))
                if pv is not None or ps is not None or bool(val.get("force_available")):
                    overrides[nm_k] = {"p_voto": pv, "p_start": ps}
            else:
                pv = _parse_optional_prob(val)
                if pv is not None:
                    overrides[nm_k] = {"p_voto": pv, "p_start": None}
    elif isinstance(raw, list):
        for rec in raw:
            if not isinstance(rec, dict):
                continue
            nm_k = str(rec.get("Nome", rec.get("nome", ""))).strip().lower()
            if not nm_k:
                continue
            pv = _parse_optional_prob(rec.get("p_voto", rec.get("p_voto_auto")))
            ps = _parse_optional_prob(rec.get("p_start", rec.get("p_start_auto")))
            if pv is not None or ps is not None or bool(rec.get("force_available")):
                overrides[nm_k] = {"p_voto": pv, "p_start": ps}
    return overrides


def classify_titolarita_tag(p_voto_eff: float) -> str:
    """Converte una probabilità di voto `[0, 1]` nel tag leggibile di titolarità."""
    p = float(np.clip(p_voto_eff, 0.0, 1.0))
    if p >= 0.78:
        return TAG_TITOLARE
    if p >= 0.45:
        return TAG_BALLOTTAGGIO
    if p >= 0.15:
        return TAG_PANCHINA
    return TAG_OUT


def compute_p_start_auto(p_voto_auto: float, fotmob_xi_status: str = XI_UNKNOWN) -> float:
    """Stima la probabilità `p_start_auto` di partire titolare dal 1° minuto (`0 <= p_start_auto <= p_voto_auto`)."""
    p_v = float(np.clip(p_voto_auto, 0.0, 1.0))
    if p_v <= 0.0:
        return 0.0
    xi_clean = str(fotmob_xi_status or XI_UNKNOWN).strip()
    if xi_clean == XI_STARTER:
        p_s = min(p_v, max(0.75, p_v * 0.94))
    elif xi_clean == XI_BENCH:
        p_s = min(p_v, 0.20)
    else:
        p_s = p_v * 0.85 if p_v >= 0.75 else p_v * 0.65
    return float(np.clip(min(p_s, p_v), 0.0, 1.0))


def compute_recent_availability(
    listone_df: pd.DataFrame,
    voti_giornate_df: pd.DataFrame | None,
    current_g: int,
) -> pd.DataFrame:
    """Calcola `p_voto_recente` (decay esponenziale ultime 5G), `trend_titolarita` e `has_recent_history`.

    Pesi decrescenti dalla giornata più recente (`G`) alla 5ª più recente (`G-4`):
      `[1.00, 0.80, 0.60, 0.45, 0.30]`.
    """
    n = len(listone_df)
    pv_col = "PV" if "PV" in listone_df.columns else "Pv"
    g_safe = float(max(int(current_g), 1))
    pv_arr = (
        pd.to_numeric(listone_df[pv_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if pv_col in listone_df.columns
        else np.zeros(n, dtype=float)
    )
    season_rate = np.clip(pv_arr / g_safe, 0.0, 1.0)

    if voti_giornate_df is None or voti_giornate_df.empty or "G" not in voti_giornate_df.columns:
        return pd.DataFrame(
            {
                "p_voto_recente": np.round(season_rate, 4),
                "trend_titolarita": [TREND_STABLE] * n,
                "has_recent_history": np.zeros(n, dtype=bool),
            },
            index=listone_df.index,
        )

    vg = voti_giornate_df.copy()
    vg["_G"] = pd.to_numeric(vg["G"], errors="coerce")
    vg = vg.dropna(subset=["_G"]).copy()
    recent_rounds = sorted(vg["_G"].astype(int).unique().tolist(), reverse=True)[: len(RECENT_DECAY_WEIGHTS)]

    if len(recent_rounds) < 2:
        return pd.DataFrame(
            {
                "p_voto_recente": np.round(season_rate, 4),
                "trend_titolarita": [TREND_STABLE] * n,
                "has_recent_history": np.zeros(n, dtype=bool),
            },
            index=listone_df.index,
        )

    weights = RECENT_DECAY_WEIGHTS[: len(recent_rounds)]
    total_weight = float(sum(weights))

    # Mappa {round_num: (set_id_a_voto, set_nome_lower_a_voto, set_nome_norm_a_voto)}
    attended_by_round: dict[int, tuple[set[int], set[str], set[str]]] = {}
    has_vg_id = "Id" in vg.columns
    has_ha_voto = "ha_voto" in vg.columns

    for rnd in recent_rounds:
        sub = vg[vg["_G"].astype(int) == rnd]
        if has_ha_voto:
            sub = sub[sub["ha_voto"].astype(bool)]
        elif "Voto" in sub.columns:
            sub = sub[pd.to_numeric(sub["Voto"], errors="coerce").notna()]

        ids_set = set(pd.to_numeric(sub["Id"], errors="coerce").dropna().astype(int).tolist()) if has_vg_id else set()
        names_set = set(sub["Nome"].astype(str).str.strip().str.lower().tolist()) if "Nome" in sub.columns else set()
        norm_names_set = (
            {normalize_player_name_key(n) for n in sub["Nome"].astype(str).tolist() if normalize_player_name_key(n)}
            if "Nome" in sub.columns
            else set()
        )
        attended_by_round[rnd] = (ids_set, names_set, norm_names_set)

    p_recent = np.zeros(n, dtype=float)
    trends: list[str] = [TREND_STABLE] * n
    has_list_id = "Id" in listone_df.columns

    for idx, rec in enumerate(listone_df.to_dict(orient="records")):
        pid = int(rec["Id"]) if has_list_id and pd.notna(rec.get("Id")) else None
        nm_l = str(rec.get("Nome", "")).strip().lower()
        nm_norm = normalize_player_name_key(nm_l)

        w_sum = 0.0
        for rnd, w in zip(recent_rounds, weights):
            ids_r, names_r, norms_r = attended_by_round[rnd]
            present = (
                (pid is not None and pid in ids_r)
                or (nm_l in names_r)
                or (bool(nm_norm) and nm_norm in norms_r)
            )
            if present:
                w_sum += w

        p_rec_i = float(np.clip(w_sum / total_weight, 0.0, 1.0))
        p_recent[idx] = p_rec_i

        delta = p_rec_i - float(season_rate[idx])
        if delta >= 0.20:
            trends[idx] = TREND_UP
        elif delta <= -0.20:
            trends[idx] = TREND_DOWN
        else:
            trends[idx] = TREND_STABLE

    return pd.DataFrame(
        {
            "p_voto_recente": np.round(p_recent, 4),
            "trend_titolarita": trends,
            "has_recent_history": np.ones(n, dtype=bool),
        },
        index=listone_df.index,
    )


def _extract_next_data_from_html(html_text: str) -> dict[str, Any]:
    match = re.search(
        r'<script\s+id="__NEXT_DATA__"[^>]*>(.*?)</script>',
        str(html_text),
        flags=re.DOTALL,
    )
    if not match:
        raise ValueError("Tag <script id=\"__NEXT_DATA__\"> non trovato nella pagina FotMob.")
    return json.loads(match.group(1))


def parse_fotmob_match_lineup(match_next_data: dict[str, Any]) -> list[dict[str, Any]]:
    """Estrae `starters` (`Titolare`) e `subs` (`Panchina`) dal JSON `__NEXT_DATA__` di una partita FotMob."""
    page_props = match_next_data.get("props", {}).get("pageProps", {})
    content = page_props.get("content") if isinstance(page_props, dict) else {}
    lineup = content.get("lineup") if isinstance(content, dict) else {}
    if not isinstance(lineup, dict):
        return []

    lineup_type = str(lineup.get("lineupType", lineup.get("source", "lastStarting11")) or "").strip()
    records: list[dict[str, Any]] = []

    for side_key in ("homeTeam", "awayTeam"):
        team_obj = lineup.get(side_key)
        if not isinstance(team_obj, dict):
            continue
        team_name = canonical_team_name(str(team_obj.get("name", "")).strip())
        if not team_name:
            continue

        starters = team_obj.get("starters") or []
        subs = team_obj.get("subs") or team_obj.get("bench") or []

        for p in starters:
            if isinstance(p, dict) and str(p.get("name", "")).strip():
                records.append(
                    {
                        "fotmob_name": str(p["name"]).strip(),
                        "Squadra": team_name,
                        "fotmob_xi_status": XI_STARTER,
                        "lineup_type": lineup_type or "match_lineup",
                        "fonte": "fotmob",
                    }
                )
        for p in subs:
            if isinstance(p, dict) and str(p.get("name", "")).strip():
                records.append(
                    {
                        "fotmob_name": str(p["name"]).strip(),
                        "Squadra": team_name,
                        "fotmob_xi_status": XI_BENCH,
                        "lineup_type": lineup_type or "match_lineup",
                        "fonte": "fotmob",
                    }
                )
    return records


def parse_fotmob_team_last_lineup(
    team_next_data: dict[str, Any],
    team_name: str,
    team_id: int | str | None = None,
) -> list[dict[str, Any]]:
    """Estrae `starters` e `subs` da `overview.lastLineupStats` di una pagina squadra FotMob."""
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
    lls = overview.get("lastLineupStats") if isinstance(overview, dict) else {}
    if not isinstance(lls, dict):
        return []

    canon_team = canonical_team_name(team_name)
    records: list[dict[str, Any]] = []
    for p in lls.get("starters") or []:
        if isinstance(p, dict) and str(p.get("name", "")).strip():
            records.append(
                {
                    "fotmob_name": str(p["name"]).strip(),
                    "Squadra": canon_team,
                    "fotmob_xi_status": XI_STARTER,
                    "lineup_type": "lastLineupStats",
                    "fonte": "fotmob",
                }
            )
    for p in lls.get("subs") or []:
        if isinstance(p, dict) and str(p.get("name", "")).strip():
            records.append(
                {
                    "fotmob_name": str(p["name"]).strip(),
                    "Squadra": canon_team,
                    "fotmob_xi_status": XI_BENCH,
                    "lineup_type": "lastLineupStats",
                    "fonte": "fotmob",
                }
            )
    return records


def _load_reverse_name_mapping(mapping_path: Path | str = DEFAULT_NAME_MAPPING_PATH) -> dict[str, str]:
    path = Path(mapping_path)
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    return {_normalize_text(str(ext)): str(fc).strip() for fc, ext in raw.items() if ext}


def match_lineup_signals_to_listone(
    raw_records: list[dict[str, Any]],
    master_df: pd.DataFrame,
    mapping_path: Path | str = DEFAULT_NAME_MAPPING_PATH,
    same_team_threshold: float = 82.0,
) -> pd.DataFrame:
    """Allinea i segnali XI FotMob sui nomi canonici del listone."""
    if not raw_records or master_df is None or master_df.empty or "Nome" not in master_df.columns:
        return empty_lineup_signals_df()

    rev_mapping = _load_reverse_name_mapping(mapping_path)
    by_exact: dict[str, dict[str, Any]] = {}
    by_team: dict[str, list[dict[str, Any]]] = {}

    for rec in master_df[["Nome", "Squadra"]].drop_duplicates(subset=["Nome"]).to_dict(orient="records"):
        fc_name = str(rec["Nome"]).strip()
        fc_team = canonical_team_name(str(rec.get("Squadra", "")).strip())
        fc_team_norm = _normalize_team(fc_team)
        fc_surname, fc_initials = _parse_fantacalcio_name(fc_name)
        entry = {
            "Nome": fc_name,
            "Squadra": fc_team,
            "norm_name": _normalize_text(fc_name),
            "surname": fc_surname,
            "initials": fc_initials,
        }
        by_exact[fc_name.lower()] = entry
        by_team.setdefault(fc_team_norm, []).append(entry)

    # Se un giocatore compare sia come Titolare che come Panchina, Titolare prevale
    status_prio = {XI_UNKNOWN: 0, XI_BENCH: 1, XI_STARTER: 2}
    matched_by_name: dict[str, dict[str, Any]] = {}

    for raw in raw_records:
        fm_name = str(raw.get("fotmob_name", raw.get("Nome", ""))).strip()
        if not fm_name:
            continue
        fm_norm = _normalize_text(fm_name)
        fm_team_norm = _normalize_team(str(raw.get("Squadra", "")))

        matched: dict[str, Any] | None = None
        mapped_fc = rev_mapping.get(fm_norm)
        if mapped_fc and mapped_fc.lower() in by_exact:
            matched = by_exact[mapped_fc.lower()]

        if matched is None:
            for cand in by_team.get(fm_team_norm, []):
                if cand["norm_name"] == fm_norm:
                    matched = cand
                    break

        if matched is None:
            best_sc = 0.0
            best_c: dict[str, Any] | None = None
            for cand in by_team.get(fm_team_norm, []):
                sc = _score_name_match(
                    fc_surname=cand["surname"],
                    fc_initials=cand["initials"],
                    us_norm_name=fm_norm,
                    same_team=True,
                )
                if sc > best_sc:
                    best_sc = sc
                    best_c = cand
            if best_c is not None and best_sc >= same_team_threshold:
                matched = best_c

        if matched is None:
            continue

        nm_key = matched["Nome"].lower()
        new_status = str(raw.get("fotmob_xi_status", XI_UNKNOWN)).strip()
        prev = matched_by_name.get(nm_key)
        if prev is None or status_prio.get(new_status, 0) >= status_prio.get(prev["fotmob_xi_status"], 0):
            matched_by_name[nm_key] = {
                "Nome": matched["Nome"],
                "Squadra": matched["Squadra"],
                "fotmob_xi_status": new_status if new_status in (XI_STARTER, XI_BENCH) else XI_UNKNOWN,
                "lineup_type": str(raw.get("lineup_type", "")).strip(),
                "fonte": str(raw.get("fonte", "fotmob")).strip().lower() or "fotmob",
            }

    if not matched_by_name:
        return empty_lineup_signals_df()

    df = pd.DataFrame(list(matched_by_name.values()), columns=list(LINEUP_SIGNALS_COLS))
    return df.sort_values(by=["Squadra", "fotmob_xi_status", "Nome"], ascending=[True, False, True]).reset_index(drop=True)


def load_fotmob_lineup_signals(csv_path: Path | str = DEFAULT_LINEUP_SIGNALS_PATH) -> pd.DataFrame:
    """Carica la cache `fotmob_lineups.csv` (DataFrame vuoto se assente)."""
    path = Path(csv_path)
    if not path.exists():
        return empty_lineup_signals_df()
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        logger.warning("Impossibile leggere %s (%s): uso segnali XI vuoti.", path, exc)
        return empty_lineup_signals_df()
    if df.empty:
        return empty_lineup_signals_df()
    df = df.copy()
    for col in LINEUP_SIGNALS_COLS:
        if col not in df.columns:
            df[col] = ""
    df = df[list(LINEUP_SIGNALS_COLS)].copy()
    for col in LINEUP_SIGNALS_COLS:
        df[col] = df[col].astype("object").fillna("").astype(str).str.strip()
    return df[df["Nome"] != ""].reset_index(drop=True)


def fetch_fotmob_lineup_signals(
    master_df: pd.DataFrame,
    target_round: int = 14,
    league_id: int = FOTMOB_LEAGUE_ID,
    output_path: Path | str | None = DEFAULT_LINEUP_SIGNALS_PATH,
    mapping_path: Path | str = DEFAULT_NAME_MAPPING_PATH,
    timeout: int = 20,
    max_workers: int = 5,
) -> pd.DataFrame:
    """Scarica best-effort gli XI previsti (o ultimi XI titolari) delle 20 squadre da FotMob.

    Usa le 10 pagine match di `target_round` (`content.lineup`), con fallback su
    `overview.lastLineupStats` delle pagine squadra. Degrada silenziosamente offline.
    """
    existing_fallback = load_fotmob_lineup_signals(output_path) if output_path is not None else empty_lineup_signals_df()

    try:
        fix_url = FOTMOB_FIXTURES_PAGE_URL_TEMPLATE.format(league_id=league_id)
        resp = requests.get(fix_url, headers=FOTMOB_HTTP_HEADERS, timeout=timeout)
        resp.raise_for_status()
        fix_nd = _extract_next_data_from_html(resp.text)

        page_props = fix_nd.get("props", {}).get("pageProps", {})
        all_matches = (
            page_props.get("fixtures", {}).get("allMatches")
            or page_props.get("matches", {}).get("allMatches")
            or []
        )
        if not all_matches and isinstance(page_props.get("fallback"), dict):
            for val in page_props["fallback"].values():
                if isinstance(val, dict) and isinstance(val.get("fixtures"), dict):
                    all_matches = val["fixtures"].get("allMatches") or []
                    if all_matches:
                        break

        target_urls: list[str] = []
        for m in all_matches:
            if not isinstance(m, dict):
                continue
            r_raw = m.get("round") or m.get("roundName")
            try:
                r_num = int(str(r_raw).strip())
            except (TypeError, ValueError):
                continue
            if r_num == int(target_round):
                p_url = str(m.get("pageUrl", "")).strip()
                if p_url:
                    target_urls.append(p_url if p_url.startswith("http") else f"https://www.fotmob.com{p_url}")

        all_raw_records: list[dict[str, Any]] = []
        covered_teams: set[str] = set()

        def _fetch_match(url: str) -> list[dict[str, Any]]:
            r = requests.get(url, headers=FOTMOB_HTTP_HEADERS, timeout=timeout)
            r.raise_for_status()
            return parse_fotmob_match_lineup(_extract_next_data_from_html(r.text))

        if target_urls:
            with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as ex:
                futs = [ex.submit(_fetch_match, u) for u in target_urls]
                for fut in as_completed(futs):
                    try:
                        recs = fut.result()
                        all_raw_records.extend(recs)
                        for rec in recs:
                            covered_teams.add(_normalize_team(str(rec.get("Squadra", ""))))
                    except Exception as exc:
                        logger.debug("FotMob lineup match fetch fallito: %s", exc)

        # Fallback su team overview per eventuali squadre non coperte dai match
        if len(covered_teams) < 18:
            try:
                table_url = FOTMOB_TABLE_PAGE_URL_TEMPLATE.format(league_id=league_id)
                tr = requests.get(table_url, headers=FOTMOB_HTTP_HEADERS, timeout=timeout)
                tr.raise_for_status()
                tnd = _extract_next_data_from_html(tr.text)
                t_blocks = tnd.get("props", {}).get("pageProps", {}).get("table", [])
                teams_list = t_blocks[0].get("data", {}).get("table", {}).get("all", []) if t_blocks else []
                missing_teams = [
                    tm for tm in teams_list
                    if _normalize_team(str(tm.get("name", ""))) not in covered_teams and tm.get("pageUrl")
                ]

                def _fetch_team(tm: dict[str, Any]) -> list[dict[str, Any]]:
                    u = str(tm["pageUrl"])
                    full_u = u if u.startswith("http") else f"https://www.fotmob.com{u}"
                    rt = requests.get(full_u, headers=FOTMOB_HTTP_HEADERS, timeout=timeout)
                    rt.raise_for_status()
                    return parse_fotmob_team_last_lineup(
                        _extract_next_data_from_html(rt.text),
                        team_name=str(tm.get("name", "")),
                        team_id=tm.get("id"),
                    )

                if missing_teams:
                    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as ex:
                        for fut in as_completed([ex.submit(_fetch_team, tm) for tm in missing_teams]):
                            try:
                                all_raw_records.extend(fut.result())
                            except Exception as exc:
                                logger.debug("FotMob team lastLineup fallback fallito: %s", exc)
            except Exception as exc:
                logger.debug("FotMob table fallback lineups fallito: %s", exc)

        if not all_raw_records:
            return existing_fallback

        matched = match_lineup_signals_to_listone(
            raw_records=all_raw_records,
            master_df=master_df,
            mapping_path=mapping_path,
        )
        if output_path is not None and not matched.empty:
            out_file = Path(output_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            matched.to_csv(out_file, index=False)
        return matched
    except Exception as exc:
        logger.warning("FotMob lineup signals non disponibili (%s): fallback silenzioso.", exc)
        return existing_fallback


def compute_smart_probabili(
    listone_df: pd.DataFrame,
    voti_giornate_df: pd.DataFrame | None = None,
    current_g: int = 13,
    lineup_signals_df: pd.DataFrame | None = None,
    lineup_signals_path: Path | str | None = DEFAULT_LINEUP_SIGNALS_PATH,
    manual_signals_path: Path | str | None = None,
) -> pd.DataFrame:
    """Calcola `p_voto_auto`, `p_start_auto`, `p_voto_recente`, `trend_titolarita`, `fotmob_xi_status` e `titolarita_tag`.

    Formula:
      - `p_base = 0.65 * p_voto_recente + 0.35 * (PV / G)` (fallback `PV / G` se <2 giornate).
      - Aggiustamento FotMob:
        * `"Titolare"` -> `min(0.95, 0.55 * p_base + 0.45 * 0.92)`
        * `"Panchina"` -> `max(0.15, 0.55 * p_base + 0.45 * 0.30)`
        * `"Sconosciuto"` -> `min(0.95, p_base)`
      - Giocatori sicuramente indisponibili (infortunati certi o squalificati): `p_voto_auto = 0.0`
        e `p_start_auto = 0.0`, salvo override manuale esplicito in `lineup_signals.json` o `fonte == "manual"`.
    """
    n = len(listone_df)
    if n == 0:
        return pd.DataFrame(
            columns=[
                "p_voto_auto",
                "p_start_auto",
                "p_voto_auto_base",
                "p_start_auto_base",
                "p_voto_recente",
                "trend_titolarita",
                "fotmob_xi_status",
                "titolarita_tag",
            ]
        )

    pv_col = "PV" if "PV" in listone_df.columns else "Pv"
    g_safe = float(max(int(current_g), 1))
    pv_arr = (
        pd.to_numeric(listone_df[pv_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if pv_col in listone_df.columns
        else np.zeros(n, dtype=float)
    )
    season_rate = np.clip(pv_arr / g_safe, 0.0, 1.0)

    recent_df = compute_recent_availability(listone_df, voti_giornate_df, current_g=int(current_g))
    p_recent = recent_df["p_voto_recente"].to_numpy(dtype=float)
    trends = recent_df["trend_titolarita"].astype(str).tolist()
    has_recent = recent_df["has_recent_history"].to_numpy(dtype=bool)

    manual_overrides: dict[str, dict[str, float | None]] = {}
    if lineup_signals_path is not None and str(lineup_signals_path).lower().endswith(".json"):
        manual_overrides.update(load_manual_lineup_signals_json(lineup_signals_path))
        sig_df = lineup_signals_df if lineup_signals_df is not None else empty_lineup_signals_df()
    else:
        sig_df = (
            lineup_signals_df
            if lineup_signals_df is not None
            else (load_fotmob_lineup_signals(lineup_signals_path) if lineup_signals_path is not None else empty_lineup_signals_df())
        )
    if manual_signals_path is not None:
        manual_overrides.update(load_manual_lineup_signals_json(manual_signals_path))

    xi_lookup: dict[str, str] = {}
    if sig_df is not None and not sig_df.empty and "Nome" in sig_df.columns:
        for rec in sig_df.to_dict(orient="records"):
            nm_k = str(rec.get("Nome", "")).strip().lower()
            st_xi = str(rec.get("fotmob_xi_status", XI_UNKNOWN)).strip()
            if nm_k and st_xi in (XI_STARTER, XI_BENCH):
                xi_lookup[nm_k] = st_xi
            if nm_k and str(rec.get("fonte", "")).strip().lower() == "manual":
                pv_m = _parse_optional_prob(rec.get("p_voto", rec.get("p_voto_auto")))
                ps_m = _parse_optional_prob(rec.get("p_start", rec.get("p_start_auto")))
                manual_overrides.setdefault(nm_k, {"p_voto": pv_m, "p_start": ps_m})

    p_auto = np.zeros(n, dtype=float)
    p_start_auto = np.zeros(n, dtype=float)
    p_auto_base = np.zeros(n, dtype=float)
    p_start_auto_base = np.zeros(n, dtype=float)
    xi_statuses: list[str] = [XI_UNKNOWN] * n
    tags: list[str] = [TAG_OUT] * n

    has_inf_stop = "giornate_stop" in listone_df.columns
    has_inf_stato = "stato_infermeria" in listone_df.columns
    stops_arr = (
        pd.to_numeric(listone_df["giornate_stop"], errors="coerce").fillna(0).astype(int).to_numpy()
        if has_inf_stop
        else np.zeros(n, dtype=int)
    )
    stati_arr = (
        listone_df["stato_infermeria"].astype(str).tolist()
        if has_inf_stato
        else ["Disponibile"] * n
    )

    for idx, raw_name in enumerate(listone_df["Nome"].astype(str)):
        nm_k = raw_name.strip().lower()
        xi_st = xi_lookup.get(nm_k, XI_UNKNOWN)
        xi_statuses[idx] = xi_st

        if has_recent[idx]:
            p_base = 0.65 * float(p_recent[idx]) + 0.35 * float(season_rate[idx])
        else:
            p_base = float(season_rate[idx])

        if xi_st == XI_STARTER:
            p_val = min(0.95, 0.55 * p_base + 0.45 * 0.92)
        elif xi_st == XI_BENCH:
            p_val = max(0.15, 0.55 * p_base + 0.45 * 0.30)
        else:
            p_val = min(0.95, p_base)

        p_val = float(np.clip(p_val, 0.0, 0.95))
        ps_val = compute_p_start_auto(p_val, xi_st)
        p_auto_base[idx] = p_val
        p_start_auto_base[idx] = ps_val

        manual_ov = manual_overrides.get(nm_k)
        if manual_ov is not None:
            p_eff = float(manual_ov["p_voto"]) if manual_ov.get("p_voto") is not None else p_val
            ps_eff = (
                float(manual_ov["p_start"])
                if manual_ov.get("p_start") is not None
                else compute_p_start_auto(p_eff, xi_st)
            )
            ps_eff = float(np.clip(min(ps_eff, p_eff), 0.0, 1.0))
            p_auto[idx] = p_eff
            p_start_auto[idx] = ps_eff
            p_for_tag = p_eff
        elif is_definitely_unavailable(stati_arr[idx], stops_arr[idx]):
            p_auto[idx] = 0.0
            p_start_auto[idx] = 0.0
            p_for_tag = 0.0
        else:
            p_auto[idx] = p_val
            p_start_auto[idx] = ps_val
            p_for_tag = (
                min(p_val, 0.35)
                if normalize_injury_status(stati_arr[idx]) == STATO_IN_DUBBIO
                else p_val
            )
        tags[idx] = classify_titolarita_tag(p_for_tag)

    return pd.DataFrame(
        {
            "p_voto_auto": np.round(p_auto, 4),
            "p_start_auto": np.round(p_start_auto, 4),
            "p_voto_auto_base": np.round(p_auto_base, 4),
            "p_start_auto_base": np.round(p_start_auto_base, 4),
            "p_voto_recente": np.round(p_recent, 4),
            "trend_titolarita": trends,
            "fotmob_xi_status": xi_statuses,
            "titolarita_tag": tags,
        },
        index=listone_df.index,
    )
