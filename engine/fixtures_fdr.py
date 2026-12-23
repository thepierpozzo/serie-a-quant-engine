"""Motore pure-Python read-only per Calendario FDR e Griglia Portieri (Classic)."""

from __future__ import annotations

import itertools
import logging
import re
from pathlib import Path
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
)
from engine.metrics import N_TOT

logger = logging.getLogger(__name__)

_TEAM_ABBR_MAP: dict[str, str] = {
    "inter": "INT",
    "milan": "MIL",
    "juventus": "JUV",
    "napoli": "NAP",
    "atalanta": "ATA",
    "roma": "ROM",
    "lazio": "LAZ",
    "fiorentina": "FIO",
    "bologna": "BOL",
    "torino": "TOR",
    "udinese": "UDI",
    "genoa": "GEN",
    "cagliari": "CAG",
    "empoli": "EMP",
    "lecce": "LEC",
    "parma": "PAR",
    "venezia": "VEN",
    "verona": "VER",
    "hellas verona": "VER",
    "monza": "MON",
    "como": "COM",
    "sassuolo": "SAS",
    "frosinone": "FRO",
    "cremonese": "CRE",
    "pisa": "PIS",
}


def abbreviate_team(team: str) -> str:
    """Restituisce la sigla canonica a 3 lettere di un club di Serie A."""
    cleaned = str(team or "").strip()
    if not cleaned:
        return "—"
    low = cleaned.lower()
    if low in _TEAM_ABBR_MAP:
        return _TEAM_ABBR_MAP[low]
    canon = canonical_team_name(cleaned).strip().lower()
    if canon in _TEAM_ABBR_MAP:
        return _TEAM_ABBR_MAP[canon]
    letters = re.sub(r"[^A-Za-z]", "", cleaned)
    return (letters[:3] or cleaned[:3]).upper()


def build_fallback_schedule(
    teams: Sequence[str],
    start_giornata: int,
    num_giornate: int = 10,
) -> pd.DataFrame:
    """Genera un calendario deterministico round-robin (metodo del cerchio) senza chiamate di rete."""
    clean_teams = sorted({str(t).strip() for t in teams if str(t).strip()})
    if len(clean_teams) < 2 or int(num_giornate) <= 0:
        return pd.DataFrame(columns=["Giornata", "Casa", "Trasferta"])

    pool: list[str | None] = list(clean_teams)
    if len(pool) % 2 == 1:
        pool.append(None)

    n = len(pool)
    rounds_per_leg = n - 1
    fixed = pool[0]
    rotating = pool[1:]

    leg_rounds: list[list[tuple[str, str]]] = []
    for r_idx in range(rounds_per_leg):
        circle = [fixed] + rotating
        pairs: list[tuple[str, str]] = []
        for i in range(n // 2):
            t1 = circle[i]
            t2 = circle[n - 1 - i]
            if t1 is None or t2 is None:
                continue
            # Alternanza casa/trasferta standard Berger (bilanciata ~5C/5T su 10 turni)
            if i == 0:
                pairs.append((t1, t2) if r_idx % 2 == 0 else (t2, t1))
            else:
                pairs.append((t1, t2) if i % 2 == 0 else (t2, t1))
        leg_rounds.append(pairs)
        rotating = [rotating[-1]] + rotating[:-1]

    g_start = max(1, int(start_giornata))
    g_end = min(N_TOT, g_start + int(num_giornate) - 1) if g_start <= N_TOT else g_start + int(num_giornate) - 1

    rows: list[dict[str, Any]] = []
    for g_num in range(g_start, g_end + 1):
        round_idx = (g_num - 1) % (2 * rounds_per_leg)
        is_return_leg = round_idx >= rounds_per_leg
        base_pairs = leg_rounds[round_idx % rounds_per_leg]
        for home, away in base_pairs:
            h_team, a_team = (away, home) if is_return_leg else (home, away)
            rows.append({"Giornata": int(g_num), "Casa": h_team, "Trasferta": a_team})

    return pd.DataFrame(rows, columns=["Giornata", "Casa", "Trasferta"])


def fetch_fotmob_full_schedule(
    timeout: float = 4.0,
    fetcher: Callable[[str, float], Any] | None = None,
    league_id: int = FOTMOB_LEAGUE_ID,
) -> pd.DataFrame:
    """Estrae tutte le partite Serie A da FotMob in modo offline-safe (mai eccezioni)."""
    url = FOTMOB_FIXTURES_PAGE_URL_TEMPLATE.format(league_id=league_id)
    try:
        if fetcher is not None:
            raw = fetcher(url, float(timeout))
        else:
            resp = requests.get(url, headers=FOTMOB_HTTP_HEADERS, timeout=float(timeout))
            resp.raise_for_status()
            raw = resp.text
        next_data = _extract_fotmob_next_data(raw)
        fixtures_obj = next_data.get("props", {}).get("pageProps", {}).get("fixtures", {})
        all_matches = fixtures_obj.get("allMatches", []) if isinstance(fixtures_obj, dict) else []
        if not isinstance(all_matches, list) or not all_matches:
            return pd.DataFrame(columns=["Giornata", "Casa", "Trasferta"])

        rows: list[dict[str, Any]] = []
        for m in all_matches:
            if not isinstance(m, dict):
                continue
            status_obj = m.get("status") or {}
            if bool(status_obj.get("cancelled", False)):
                continue
            raw_round = m.get("round") if m.get("round") is not None else m.get("roundName")
            m_rnd = re.search(r"(\d{1,2})", str(raw_round or ""))
            if not m_rnd:
                continue
            g_num = int(m_rnd.group(1))
            if not (1 <= g_num <= N_TOT):
                continue
            home_raw = (m.get("home") or {}).get("name") or (m.get("home") or {}).get("shortName") or ""
            away_raw = (m.get("away") or {}).get("name") or (m.get("away") or {}).get("shortName") or ""
            home_name = canonical_team_name(str(home_raw).strip())
            away_name = canonical_team_name(str(away_raw).strip())
            if home_name and away_name and home_name.lower() != away_name.lower():
                rows.append({"Giornata": g_num, "Casa": home_name, "Trasferta": away_name})
        return pd.DataFrame(rows, columns=["Giornata", "Casa", "Trasferta"]).drop_duplicates()
    except Exception as exc:
        logger.debug("Fetch calendario FotMob fallito/offline: %s", exc)
        return pd.DataFrame(columns=["Giornata", "Casa", "Trasferta"])


def _normalize_schedule_df(df: pd.DataFrame | None) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["Giornata", "Casa", "Trasferta"])
    if not {"Giornata", "Casa", "Trasferta"}.issubset(df.columns):
        return pd.DataFrame(columns=["Giornata", "Casa", "Trasferta"])
    work = df[["Giornata", "Casa", "Trasferta"]].copy()
    work["Giornata"] = pd.to_numeric(work["Giornata"], errors="coerce")
    work = work.dropna(subset=["Giornata"]).copy()
    work["Giornata"] = work["Giornata"].astype(int)
    work["Casa"] = work["Casa"].astype(str).str.strip().map(canonical_team_name)
    work["Trasferta"] = work["Trasferta"].astype(str).str.strip().map(canonical_team_name)
    work = work[(work["Casa"] != "") & (work["Trasferta"] != "") & (work["Casa"] != work["Trasferta"])]
    return work.drop_duplicates(subset=["Giornata", "Casa", "Trasferta"]).reset_index(drop=True)


def load_or_build_schedule(
    master_df: pd.DataFrame,
    *,
    start_giornata: int,
    horizon: int = 10,
    calendario_path: Path | str | None = None,
    is_demo_mode: bool = False,
    fetch_online: bool = False,
) -> tuple[pd.DataFrame, str]:
    """Risolve il calendario sulle prossime `horizon` giornate con fallback deterministico offline-safe."""
    g_start = max(1, min(N_TOT, int(start_giornata)))
    g_end = min(N_TOT, g_start + max(1, int(horizon)) - 1)
    needed_giornate = set(range(g_start, g_end + 1))

    teams = (
        sorted({str(t).strip() for t in master_df["Squadra"].dropna().astype(str).tolist() if str(t).strip()})
        if (master_df is not None and not master_df.empty and "Squadra" in master_df.columns)
        else []
    )

    local_sched = pd.DataFrame(columns=["Giornata", "Casa", "Trasferta"])
    if calendario_path is not None:
        cp = Path(calendario_path)
        if cp.exists() and cp.is_file():
            try:
                local_sched = _normalize_schedule_df(pd.read_csv(cp))
            except Exception:
                local_sched = pd.DataFrame(columns=["Giornata", "Casa", "Trasferta"])

    if not local_sched.empty:
        local_g = set(local_sched["Giornata"].unique().tolist())
        if not is_demo_mode and needed_giornate.issubset(local_g):
            return local_sched, "calendario_locale"

    if not is_demo_mode and fetch_online:
        remote_sched = _normalize_schedule_df(fetch_fotmob_full_schedule())
        if not remote_sched.empty:
            rem_g = set(remote_sched["Giornata"].unique().tolist())
            if needed_giornate.issubset(rem_g) or len(rem_g & needed_giornate) >= max(1, len(needed_giornate) // 2):
                # Completa eventuali buchi con fallback
                missing = sorted(needed_giornate - rem_g)
                if not missing:
                    return remote_sched, "fotmob_live"
                fb = build_fallback_schedule(teams, g_start, num_giornate=max(1, g_end - g_start + 1))
                fb_miss = fb[fb["Giornata"].isin(missing)]
                merged = pd.concat([remote_sched, fb_miss], ignore_index=True)
                return _normalize_schedule_df(merged), "fotmob_live"

    all_sched_teams = set(teams)
    if not local_sched.empty:
        all_sched_teams.update(local_sched["Casa"].dropna().astype(str).tolist())
        all_sched_teams.update(local_sched["Trasferta"].dropna().astype(str).tolist())
    fallback = build_fallback_schedule(sorted(all_sched_teams), g_start, num_giornate=max(1, g_end - g_start + 1))
    if not local_sched.empty:
        local_in_range = local_sched[local_sched["Giornata"].isin(needed_giornate)]
        if not local_in_range.empty:
            covered_g = set(local_in_range["Giornata"].unique().tolist())
            fb_rest = fallback[~fallback["Giornata"].isin(covered_g)]
            merged = pd.concat([local_in_range, fb_rest], ignore_index=True)
            label = "fallback_demo" if is_demo_mode else "fallback_ibrido"
            return _normalize_schedule_df(merged), label

    return fallback, "fallback_demo" if is_demo_mode else "fallback_locale"


def compute_team_strength_table(master_df: pd.DataFrame) -> pd.DataFrame:
    """Calcola l'indice di forza `1.0..5.0` per club sui top 14 giocatori (sola lettura)."""
    cols = ["Squadra", "strength", "avg_overall", "avg_xfm", "rank"]
    if master_df is None or master_df.empty or "Squadra" not in master_df.columns:
        return pd.DataFrame(columns=cols)

    work = master_df.copy()
    work["Squadra"] = work["Squadra"].astype(str).str.strip()
    work = work[work["Squadra"] != ""].copy()
    if work.empty:
        return pd.DataFrame(columns=cols)

    work["_ov"] = pd.to_numeric(work["Overall"], errors="coerce").fillna(50.0) if "Overall" in work.columns else 50.0
    work["_xfm"] = pd.to_numeric(work["xFM"], errors="coerce").fillna(6.0) if "xFM" in work.columns else 6.0

    rows: list[dict[str, Any]] = []
    for team, grp in work.groupby("Squadra", sort=True):
        top_grp = grp.sort_values(by=["_ov", "_xfm"], ascending=[False, False]).head(14)
        rows.append(
            {
                "Squadra": str(team),
                "avg_overall": float(top_grp["_ov"].mean()),
                "avg_xfm": float(top_grp["_xfm"].mean()),
            }
        )

    out = pd.DataFrame(rows)
    if len(out) == 1:
        out["strength"] = 3.0
        out["rank"] = 1
        return out[cols]

    ov_std = float(out["avg_overall"].std(ddof=0))
    xfm_std = float(out["avg_xfm"].std(ddof=0))
    ov_z = (out["avg_overall"] - float(out["avg_overall"].mean())) / ov_std if ov_std > 1e-9 else 0.0
    xfm_z = (out["avg_xfm"] - float(out["avg_xfm"].mean())) / xfm_std if xfm_std > 1e-9 else 0.0
    composite = 0.60 * ov_z + 0.40 * xfm_z

    c_min = float(composite.min())
    c_max = float(composite.max())
    if c_max - c_min > 1e-9:
        strength = 1.0 + 4.0 * (composite - c_min) / (c_max - c_min)
    else:
        strength = pd.Series(3.0, index=out.index)

    out["strength"] = strength.round(2)
    out["avg_overall"] = out["avg_overall"].round(2)
    out["avg_xfm"] = out["avg_xfm"].round(2)
    out = out.sort_values(by=["strength", "Squadra"], ascending=[False, True]).reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1, dtype=int)
    return out[cols]


def _lookup_team_strength(opponent: str, team_strength: Mapping[str, float]) -> float:
    raw = str(opponent or "").strip()
    if not raw or not team_strength:
        return 3.0
    if raw in team_strength:
        return float(team_strength[raw])
    raw_l = raw.lower()
    raw_c = canonical_team_name(raw).lower()
    for k, v in team_strength.items():
        kl = str(k).strip().lower()
        if kl == raw_l or canonical_team_name(str(k)).lower() == raw_c:
            return float(v)
    return 3.0


def score_fixture_fdr(
    opponent: str,
    is_home: bool,
    team_strength: Mapping[str, float],
) -> int:
    """Assegna un voto discreto FDR `1..5` (trasferta +0.45 difficoltà, casa -0.35)."""
    base = _lookup_team_strength(opponent, team_strength)
    adj = -0.35 if bool(is_home) else 0.45
    return int(np.clip(round(base + adj), 1, 5))


def _build_team_fixtures_index(
    schedule_df: pd.DataFrame,
    giornate: list[int],
) -> dict[str, dict[int, tuple[str, bool]]]:
    norm_sched = _normalize_schedule_df(schedule_df)
    g_set = set(giornate)
    idx: dict[str, dict[int, tuple[str, bool]]] = {}
    for row in norm_sched.to_dict(orient="records"):
        g_num = int(row["Giornata"])
        if g_num not in g_set:
            continue
        home = str(row["Casa"])
        away = str(row["Trasferta"])
        idx.setdefault(home, {})[g_num] = (away, True)
        idx.setdefault(away, {})[g_num] = (home, False)
    return idx


def build_fdr_matrix(
    schedule_df: pd.DataFrame,
    master_df: pd.DataFrame,
    *,
    start_giornata: int,
    horizon: int = 5,
    teams_filter: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Costruisce la matrice di difficoltà calendario FDR ordinata dal calendario più facile al più duro."""
    g_start = max(1, min(N_TOT, int(start_giornata)))
    g_end = min(N_TOT, g_start + max(1, int(horizon)) - 1)
    giornate = list(range(g_start, g_end + 1))

    strength_df = compute_team_strength_table(master_df)
    strength_map: dict[str, float] = {
        str(r["Squadra"]): float(r["strength"])
        for r in strength_df.to_dict(orient="records")
    }
    fx_idx = _build_team_fixtures_index(schedule_df, giornate)

    all_teams = sorted(strength_map.keys()) if strength_map else sorted(fx_idx.keys())
    if teams_filter is not None:
        allow_l = {str(t).strip().lower() for t in teams_filter if str(t).strip()}
        allow_c = {canonical_team_name(str(t)).lower() for t in teams_filter if str(t).strip()}
        teams = [t for t in all_teams if t.lower() in allow_l or canonical_team_name(t).lower() in allow_c]
    else:
        teams = all_teams

    rows: list[dict[str, Any]] = []
    for team in teams:
        t_fx = fx_idx.get(team, {})
        cells: list[dict[str, Any]] = []
        fdr_vals: list[int] = []
        home_cnt = 0
        for g_num in giornate:
            match = t_fx.get(g_num)
            if match is None:
                cells.append(
                    {
                        "giornata": g_num,
                        "opponent": "—",
                        "opponent_short": "BYE",
                        "is_home": False,
                        "fdr": 3,
                        "label": "—",
                    }
                )
                continue
            opp, is_home = match
            fdr = score_fixture_fdr(opp, is_home, strength_map)
            opp_short = abbreviate_team(opp)
            lbl = f"{opp_short} (C)" if is_home else f"@ {opp_short}"
            if is_home:
                home_cnt += 1
            fdr_vals.append(fdr)
            cells.append(
                {
                    "giornata": g_num,
                    "opponent": opp,
                    "opponent_short": opp_short,
                    "is_home": bool(is_home),
                    "fdr": fdr,
                    "label": lbl,
                }
            )
        avg_fdr = round(float(np.mean(fdr_vals)), 2) if fdr_vals else 3.0
        rows.append(
            {
                "team": team,
                "avg_fdr": avg_fdr,
                "home_count": int(home_cnt),
                "cells": cells,
            }
        )

    rows.sort(key=lambda r: (float(r["avg_fdr"]), -int(r["home_count"]), str(r["team"]).lower()))
    easiest = list(rows[:5])
    hardest = list(reversed(rows[-5:])) if rows else []

    return {
        "giornate": giornate,
        "rows": rows,
        "easiest": easiest,
        "hardest": hardest,
        "team_strength": strength_map,
    }


def evaluate_gk_combination(
    teams: Sequence[str],
    schedule_df: pd.DataFrame,
    master_df: pd.DataFrame,
    *,
    start_giornata: int,
    horizon: int = 10,
) -> dict[str, Any]:
    """Valuta la compatibilità calendario di una coppia/trio di portieri sulle prossime `horizon` giornate."""
    clean_teams = list(dict.fromkeys(str(t).strip() for t in teams if str(t).strip()))
    g_start = max(1, min(N_TOT, int(start_giornata)))
    g_end = min(N_TOT, g_start + max(1, int(horizon)) - 1)
    giornate = list(range(g_start, g_end + 1))

    if not clean_teams or not giornate:
        return {
            "teams": clean_teams,
            "horizon": len(giornate),
            "home_coverage_count": 0,
            "home_coverage_pct": 0.0,
            "avg_best_fdr": 3.0,
            "hard_matches_count": 0,
            "compatibility_score": 0.0,
            "round_by_round": [],
        }

    strength_df = compute_team_strength_table(master_df)
    strength_map: dict[str, float] = {
        str(r["Squadra"]): float(r["strength"])
        for r in strength_df.to_dict(orient="records")
    }
    fx_idx = _build_team_fixtures_index(schedule_df, giornate)

    round_by_round: list[dict[str, Any]] = []
    home_cov = 0
    hard_cnt = 0
    best_fdrs: list[int] = []

    for g_num in giornate:
        candidates: list[dict[str, Any]] = []
        for tm in clean_teams:
            match = fx_idx.get(tm, {}).get(g_num)
            if match is None:
                continue
            opp, is_home = match
            fdr = score_fixture_fdr(opp, is_home, strength_map)
            candidates.append(
                {
                    "giornata": g_num,
                    "team": tm,
                    "team_short": abbreviate_team(tm),
                    "opponent": opp,
                    "opponent_short": abbreviate_team(opp),
                    "is_home": bool(is_home),
                    "fdr": fdr,
                }
            )
        if not candidates:
            continue
        # Sceglie FDR minimo; a parità privilegia chi gioca in casa
        candidates.sort(key=lambda c: (int(c["fdr"]), 0 if c["is_home"] else 1, str(c["team"]).lower()))
        best = candidates[0]
        if best["is_home"]:
            home_cov += 1
        if int(best["fdr"]) >= 4:
            hard_cnt += 1
        best_fdrs.append(int(best["fdr"]))
        round_by_round.append(best)

    total_rounds = len(best_fdrs)
    if total_rounds == 0:
        return {
            "teams": clean_teams,
            "horizon": 0,
            "home_coverage_count": 0,
            "home_coverage_pct": 0.0,
            "avg_best_fdr": 3.0,
            "hard_matches_count": 0,
            "compatibility_score": 0.0,
            "round_by_round": [],
        }

    home_pct = round(100.0 * home_cov / float(total_rounds), 1)
    avg_fdr = round(float(np.mean(best_fdrs)), 2)
    ease_pct = float(np.clip((5.0 - avg_fdr) / 4.0 * 100.0, 0.0, 100.0))
    avoid_hard_pct = float(np.clip(100.0 * (total_rounds - hard_cnt) / float(total_rounds), 0.0, 100.0))
    comp_score = round(float(np.clip(0.40 * home_pct + 0.45 * ease_pct + 0.15 * avoid_hard_pct, 0.0, 100.0)), 1)

    return {
        "teams": clean_teams,
        "horizon": total_rounds,
        "home_coverage_count": int(home_cov),
        "home_coverage_pct": home_pct,
        "avg_best_fdr": avg_fdr,
        "hard_matches_count": int(hard_cnt),
        "compatibility_score": comp_score,
        "round_by_round": round_by_round,
    }


def rank_gk_pairings(
    schedule_df: pd.DataFrame,
    master_df: pd.DataFrame,
    *,
    start_giornata: int,
    horizon: int = 10,
    anchor_team: str | None = None,
    exclude_top_teams: bool = False,
    top_n: int = 10,
) -> list[dict[str, Any]]:
    """Classifica le migliori coppie di portieri (o i migliori partner per `anchor_team`)."""
    strength_df = compute_team_strength_table(master_df)
    if strength_df.empty:
        return []

    ordered_teams = strength_df["Squadra"].astype(str).tolist()
    top_6 = set(ordered_teams[:6])

    if exclude_top_teams:
        pool = [t for t in ordered_teams if t not in top_6]
    else:
        pool = list(ordered_teams)

    pairings: list[tuple[str, str]] = []
    if anchor_team and str(anchor_team).strip():
        anchor_clean = str(anchor_team).strip()
        anchor_match = next(
            (t for t in ordered_teams if t.lower() == anchor_clean.lower()),
            canonical_team_name(anchor_clean),
        )
        for partner in pool:
            if partner.lower() == anchor_match.lower():
                continue
            pairings.append((anchor_match, partner))
    else:
        for t1, t2 in itertools.combinations(sorted(pool), 2):
            pairings.append((t1, t2))

    results: list[dict[str, Any]] = []
    for t1, t2 in pairings:
        ev = evaluate_gk_combination(
            [t1, t2],
            schedule_df=schedule_df,
            master_df=master_df,
            start_giornata=start_giornata,
            horizon=horizon,
        )
        ev["partner"] = t2 if anchor_team else None
        results.append(ev)

    results.sort(
        key=lambda r: (
            -float(r["compatibility_score"]),
            float(r["avg_best_fdr"]),
            -int(r["home_coverage_count"]),
            int(r["hard_matches_count"]),
            str(r["teams"]),
        )
    )
    return results[: max(1, int(top_n))]
