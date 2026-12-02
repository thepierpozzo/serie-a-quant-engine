"""Simulatore Monte Carlo vettorizzato (10.000 scenari) per formazioni Classic."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from engine.metrics import PRIOR_SIGMA_FM, PRIOR_SIGMA_MV, ROLE_ORDER

DEFAULT_N_SIM: int = 10_000
DEFAULT_SEED: int = 42
DEFAULT_MV_FM_RHO: float = 0.65
MV_CLIP_MIN: float = 3.5
MV_CLIP_MAX: float = 8.5


def _safe_float(val: Any, fallback: float) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return fallback
    try:
        out = float(val)
        return out if np.isfinite(out) else fallback
    except (TypeError, ValueError):
        return fallback


def _build_roster_lookup(roster_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Indicizza `roster_df` per nome giocatore (esatto e lowercase) per lookup rapido."""
    lookup: dict[str, dict[str, Any]] = {}
    if roster_df is None or roster_df.empty:
        return lookup

    name_col = "Nome" if "Nome" in roster_df.columns else ("nome" if "nome" in roster_df.columns else None)
    if name_col is None:
        return lookup

    for rec in roster_df.to_dict(orient="records"):
        nm = str(rec.get(name_col, "")).strip()
        if not nm:
            continue
        lookup[nm] = rec
        lookup.setdefault(nm.lower(), rec)
    return lookup


def _resolve_player_params(
    entry: dict[str, Any],
    role: str,
    roster_lookup: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Estrae `(nome, ruolo, xFM_match, xMV, p_voto, sigma_FM, sigma_MV)` con fallback ai prior."""
    nome = str(entry.get("nome") or entry.get("Nome") or "").strip()
    row = roster_lookup.get(nome) or roster_lookup.get(nome.lower()) or {}

    role_u = str(entry.get("ruolo") or entry.get("R") or row.get("R") or role).strip().upper()
    prior_fm = PRIOR_SIGMA_FM.get(role_u, 1.35)
    prior_mv = PRIOR_SIGMA_MV.get(role_u, 0.55)

    xfm_match = _safe_float(
        entry.get("xFM_match"),
        _safe_float(
            row.get("xFM_match"),
            _safe_float(entry.get("xFM"), _safe_float(row.get("xFM"), 6.0)),
        ),
    )
    xmv = _safe_float(
        entry.get("xMV"),
        _safe_float(row.get("xMV"), 6.0),
    )
    p_voto = float(
        np.clip(
            _safe_float(entry.get("p_voto"), _safe_float(row.get("p_voto"), 0.0)),
            0.0,
            1.0,
        )
    )
    sigma_fm = max(
        0.0,
        _safe_float(entry.get("sigma_FM"), _safe_float(row.get("sigma_FM"), prior_fm)),
    )
    sigma_mv = max(
        0.0,
        _safe_float(entry.get("sigma_MV"), _safe_float(row.get("sigma_MV"), prior_mv)),
    )

    return {
        "nome": nome,
        "ruolo": role_u,
        "xFM_match": xfm_match,
        "xMV": xmv,
        "p_voto": p_voto,
        "sigma_FM": sigma_fm,
        "sigma_MV": sigma_mv,
    }


def simulate_lineup_monte_carlo(
    lineup_dict: dict[str, Any],
    roster_df: pd.DataFrame,
    modificatore_difesa: bool = True,
    n_sim: int = DEFAULT_N_SIM,
    seed: int = DEFAULT_SEED,
    rho: float = DEFAULT_MV_FM_RHO,
) -> dict[str, Any]:
    """Simula una formazione Classic su `n_sim` scenari vettorizzati con NumPy.

    Caratteristiche:
      - Estrazione bivariata correlata (`rho = 0.65`) tra `MV_sim` (clipped in `[3.5, 8.5]`)
        e `FM_sim` (centrato su `xFM_match`, deviazione `sigma_FM`).
      - Subentri realistici per ruolo in ordine di panchina senza mai riutilizzare lo stesso
        panchinaro nello stesso scenario; se manca copertura lo slot vale `0.0` (`prob_in_10`).
      - Modificatore Difesa discreto per scenario se `modificatore_difesa=True` e modulo
        con `>= 4` difensori: se portiere attivo + almeno 4 difensori attivi vanno a voto,
        media di `MV_sim(P)` + 3 migliori `MV_sim(D)` (`>=7.0 -> +6`, `>=6.5 -> +3`, `>=6.0 -> +1`).
      - Calcolo fasce gol Classic (`66`, `72`, `78`, `84`) e `expected_goals`.
    """
    if n_sim <= 0:
        raise ValueError("n_sim deve essere positivo.")

    roster_lookup = _build_roster_lookup(roster_df)

    # Estrae titolari e panchina per ruolo mantenendo l'ordine esatto
    starters_by_role: dict[str, list[dict[str, Any]]] = {r: [] for r in ROLE_ORDER}
    for st_entry in lineup_dict.get("titolari", []):
        role_u = str(st_entry.get("ruolo") or st_entry.get("R") or "").strip().upper()
        if role_u in starters_by_role:
            starters_by_role[role_u].append(_resolve_player_params(st_entry, role_u, roster_lookup))

    bench_by_role: dict[str, list[dict[str, Any]]] = {r: [] for r in ROLE_ORDER}
    raw_bench = lineup_dict.get("panchina")
    if isinstance(raw_bench, dict):
        for role_u in ROLE_ORDER:
            for b_entry in raw_bench.get(role_u, []):
                bench_by_role[role_u].append(_resolve_player_params(b_entry, role_u, roster_lookup))
    elif isinstance(lineup_dict.get("panchina_ordinata"), list):
        for b_entry in lineup_dict["panchina_ordinata"]:
            role_u = str(b_entry.get("ruolo") or b_entry.get("R") or "").strip().upper()
            if role_u in bench_by_role:
                bench_by_role[role_u].append(_resolve_player_params(b_entry, role_u, roster_lookup))

    # Costruisce elenco piatto e indici per vettorizzazione completa
    players: list[dict[str, Any]] = []
    starter_indices: dict[str, list[int]] = {r: [] for r in ROLE_ORDER}
    bench_indices: dict[str, list[int]] = {r: [] for r in ROLE_ORDER}

    for role_u in ROLE_ORDER:
        for p in starters_by_role[role_u]:
            starter_indices[role_u].append(len(players))
            players.append(p)
        for p in bench_by_role[role_u]:
            bench_indices[role_u].append(len(players))
            players.append(p)

    m = len(players)
    if m == 0:
        zeros = np.zeros(n_sim, dtype=float)
        return {
            "scores": zeros,
            "n_sim": int(n_sim),
            "mean": 0.0,
            "std": 0.0,
            "p10": 0.0,
            "p25": 0.0,
            "p50": 0.0,
            "p75": 0.0,
            "p90": 0.0,
            "mod_mean": 0.0,
            "prob_in_10": 1.0,
            "prob_66": 0.0,
            "prob_72": 0.0,
            "prob_78": 0.0,
            "prob_84": 0.0,
            "expected_goals": 0.0,
        }

    xfm_arr = np.array([p["xFM_match"] for p in players], dtype=float)
    xmv_arr = np.array([p["xMV"] for p in players], dtype=float)
    pvoto_arr = np.array([p["p_voto"] for p in players], dtype=float)
    sfm_arr = np.array([p["sigma_FM"] for p in players], dtype=float)
    smv_arr = np.array([p["sigma_MV"] for p in players], dtype=float)

    rng = np.random.default_rng(seed)
    rho_c = float(np.clip(rho, -0.999, 0.999))
    rho_orth = math.sqrt(1.0 - rho_c * rho_c)

    # Estrazione vettorizzata correlata (MV_sim, FM_sim) su tutti gli M giocatori × n_sim scenari
    z1 = rng.standard_normal((m, n_sim))
    z2 = rng.standard_normal((m, n_sim))
    z_fm = rho_c * z1 + rho_orth * z2

    mv_sim = np.clip(xmv_arr[:, None] + smv_arr[:, None] * z1, MV_CLIP_MIN, MV_CLIP_MAX)
    fm_sim = xfm_arr[:, None] + sfm_arr[:, None] * z_fm
    plays = rng.random((m, n_sim)) < pvoto_arr[:, None]

    base_scores = np.zeros(n_sim, dtype=float)
    active_count = np.zeros(n_sim, dtype=np.int16)
    role_mv_active: dict[str, np.ndarray] = {}
    role_is_active: dict[str, np.ndarray] = {}

    for role_u in ROLE_ORDER:
        st_idx_list = starter_indices[role_u]
        bn_idx_list = bench_indices[role_u]
        n_st = len(st_idx_list)
        n_bn = len(bn_idx_list)

        if n_st == 0:
            role_mv_active[role_u] = np.empty((0, n_sim), dtype=float)
            role_is_active[role_u] = np.empty((0, n_sim), dtype=bool)
            continue

        slot_fm = np.zeros((n_st, n_sim), dtype=float)
        slot_mv = np.zeros((n_st, n_sim), dtype=float)
        slot_act = np.zeros((n_st, n_sim), dtype=bool)
        bench_used = np.zeros((n_bn, n_sim), dtype=bool) if n_bn > 0 else None

        for s_pos, p_idx in enumerate(st_idx_list):
            st_plays = plays[p_idx]
            slot_fm[s_pos] = np.where(st_plays, fm_sim[p_idx], 0.0)
            slot_mv[s_pos] = np.where(st_plays, mv_sim[p_idx], 0.0)
            slot_act[s_pos] = st_plays

            need_sub = ~st_plays
            if n_bn > 0 and bench_used is not None and np.any(need_sub):
                for b_pos, b_idx in enumerate(bn_idx_list):
                    can_sub = need_sub & (~bench_used[b_pos]) & plays[b_idx]
                    if np.any(can_sub):
                        slot_fm[s_pos] = np.where(can_sub, fm_sim[b_idx], slot_fm[s_pos])
                        slot_mv[s_pos] = np.where(can_sub, mv_sim[b_idx], slot_mv[s_pos])
                        slot_act[s_pos] = slot_act[s_pos] | can_sub
                        bench_used[b_pos] = bench_used[b_pos] | can_sub
                        need_sub = need_sub & (~can_sub)
                        if not np.any(need_sub):
                            break

        base_scores += slot_fm.sum(axis=0)
        active_count += slot_act.sum(axis=0, dtype=np.int16)
        role_mv_active[role_u] = slot_mv
        role_is_active[role_u] = slot_act

    # Modificatore Difesa discreto per scenario (solo se >= 4 difensori nel modulo)
    mod_bonus = np.zeros(n_sim, dtype=float)
    n_def_slots = len(starter_indices["D"])
    if modificatore_difesa and n_def_slots >= 4 and len(starter_indices["P"]) >= 1:
        gk_act = role_is_active["P"][0]
        gk_mv = role_mv_active["P"][0]
        def_act = role_is_active["D"]
        def_mv = role_mv_active["D"]

        def_act_count = def_act.sum(axis=0)
        eligible = gk_act & (def_act_count >= 4)

        if np.any(eligible):
            masked_def_mv = np.where(def_act, def_mv, -1.0)
            sorted_def_mv = np.sort(masked_def_mv, axis=0)
            top3_sum = sorted_def_mv[-3:, :].sum(axis=0)
            mod_avg = (gk_mv + top3_sum) * 0.25

            mod_bonus = np.where(eligible & (mod_avg >= 6.0), 1.0, mod_bonus)
            mod_bonus = np.where(eligible & (mod_avg >= 6.5), 3.0, mod_bonus)
            mod_bonus = np.where(eligible & (mod_avg >= 7.0), 6.0, mod_bonus)

    scores = base_scores + mod_bonus
    goals_sim = np.maximum(0, np.floor((scores - 60.0) / 6.0)).astype(np.int16)

    p10, p25, p50, p75, p90 = np.percentile(scores, [10, 25, 50, 75, 90])

    return {
        "scores": scores,
        "n_sim": int(n_sim),
        "mean": round(float(np.mean(scores)), 3),
        "std": round(float(np.std(scores, ddof=0)), 3),
        "p10": round(float(p10), 2),
        "p25": round(float(p25), 2),
        "p50": round(float(p50), 2),
        "p75": round(float(p75), 2),
        "p90": round(float(p90), 2),
        "mod_mean": round(float(np.mean(mod_bonus)), 3),
        "prob_in_10": round(float(np.mean(active_count < 11)), 4),
        "prob_66": round(float(np.mean(scores >= 66.0)), 4),
        "prob_72": round(float(np.mean(scores >= 72.0)), 4),
        "prob_78": round(float(np.mean(scores >= 78.0)), 4),
        "prob_84": round(float(np.mean(scores >= 84.0)), 4),
        "expected_goals": round(float(np.mean(goals_sim)), 3),
    }
