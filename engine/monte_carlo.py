"""Simulatore Monte Carlo vettorizzato (10.000 scenari) con supporto opzionale Capitano/Vice e Switch."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from engine.metrics import PRIOR_SIGMA_FM, PRIOR_SIGMA_MV, ROLE_ORDER
from engine.probabili import XI_UNKNOWN, compute_p_start_auto

DEFAULT_N_SIM: int = 10_000
DEFAULT_SEED: int = 42
DEFAULT_MV_FM_RHO: float = 0.65
MV_CLIP_MIN: float = 3.5
MV_CLIP_MAX: float = 8.5

CAPTAIN_RULES: dict[str, str] = {
    "voto_scaglioni": "Scaglioni voto puro",
    "voto_plus1_if_6": "+1.0 se V >= 6",
    "double_bonus": "Raddoppio bonus/malus",
}

DEFAULT_CAPTAIN_RULE: str = "voto_scaglioni"
SWITCH_MIN_DELTA_POINTS: float = 0.05


def _safe_float(val: Any, fallback: float) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return fallback
    try:
        out = float(val)
        return out if np.isfinite(out) else fallback
    except (TypeError, ValueError):
        return fallback


def _build_roster_lookup(roster_df: pd.DataFrame | None) -> dict[str, dict[str, Any]]:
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
    """Estrae `(nome, ruolo, xFM_match, xMV, p_voto, p_start, sigma_FM, sigma_MV)` con fallback sicuri."""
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
    xi_st = str(entry.get("fotmob_xi_status") or row.get("fotmob_xi_status") or XI_UNKNOWN).strip()
    raw_ps = _safe_float(
        entry.get("p_start"),
        _safe_float(
            row.get("p_start"),
            _safe_float(entry.get("p_start_auto"), _safe_float(row.get("p_start_auto"), float("nan"))),
        ),
    )
    if np.isfinite(raw_ps):
        p_start = float(np.clip(min(raw_ps, p_voto), 0.0, 1.0))
    else:
        p_start = compute_p_start_auto(p_voto, xi_st)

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
        "p_start": p_start,
        "sigma_FM": sigma_fm,
        "sigma_MV": sigma_mv,
    }


def compute_captain_bonus_matrix(
    mv_sim: np.ndarray,
    fm_sim: np.ndarray,
    captain_rule: str = DEFAULT_CAPTAIN_RULE,
) -> np.ndarray:
    """Calcola vettorialmente il bonus Capitano `(m, n_sim)` secondo `captain_rule`.

    Preset supportati:
      - `"voto_scaglioni"`: +1.5 (V>=7.5), +1.0 (7.0<=V<7.5), +0.5 (6.5<=V<7.0), -0.5 (V<6.0), 0.0 altrimenti.
      - `"voto_plus1_if_6"`: +1.0 se V>=6.0 else 0.0.
      - `"double_bonus"`: aggiunge una seconda volta (FV - V).
    """
    rule = str(captain_rule or DEFAULT_CAPTAIN_RULE).strip().lower()
    if rule == "voto_scaglioni":
        bonus = np.zeros_like(mv_sim, dtype=float)
        bonus = np.where(mv_sim >= 6.5, 0.5, bonus)
        bonus = np.where(mv_sim >= 7.0, 1.0, bonus)
        bonus = np.where(mv_sim >= 7.5, 1.5, bonus)
        bonus = np.where(mv_sim < 6.0, -0.5, bonus)
        return bonus
    if rule == "voto_plus1_if_6":
        return np.where(mv_sim >= 6.0, 1.0, 0.0)
    if rule == "double_bonus":
        return fm_sim - mv_sim
    raise ValueError(f"Regola capitano non valida: {captain_rule!r}. Valori: {tuple(CAPTAIN_RULES.keys())}")


def _coerce_lineup_dict(
    lineup_or_df: dict[str, Any] | pd.DataFrame,
    bench_df: pd.DataFrame | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Accetta sia `lineup_dict` sia `(lineup_df, bench_df)` restituendo `(lineup_dict, combined_df)`."""
    if isinstance(lineup_or_df, dict):
        return lineup_or_df, bench_df if isinstance(bench_df, pd.DataFrame) else pd.DataFrame()

    st_df = lineup_or_df.copy()
    bn_df = bench_df.copy() if isinstance(bench_df, pd.DataFrame) else pd.DataFrame()

    titolari = st_df.to_dict(orient="records") if not st_df.empty else []
    panchina_ord = bn_df.to_dict(orient="records") if not bn_df.empty else []
    combined = pd.concat([st_df, bn_df], ignore_index=True) if (not st_df.empty or not bn_df.empty) else pd.DataFrame()
    return {"titolari": titolari, "panchina_ordinata": panchina_ord}, combined


def _prepare_simulation_state(
    lineup_dict: dict[str, Any],
    roster_df: pd.DataFrame | None,
    n_sim: int,
    seed: int,
    rho: float,
) -> dict[str, Any]:
    """Costruisce la lista piatta giocatori ed estrae le matrici `(mv_sim, fm_sim, starts, plays)`."""
    roster_lookup = _build_roster_lookup(roster_df)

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
        return {
            "players": players,
            "starter_indices": starter_indices,
            "bench_indices": bench_indices,
            "m": 0,
        }

    xfm_arr = np.array([p["xFM_match"] for p in players], dtype=float)
    xmv_arr = np.array([p["xMV"] for p in players], dtype=float)
    pvoto_arr = np.array([p["p_voto"] for p in players], dtype=float)
    pstart_arr = np.array([p["p_start"] for p in players], dtype=float)
    sfm_arr = np.array([p["sigma_FM"] for p in players], dtype=float)
    smv_arr = np.array([p["sigma_MV"] for p in players], dtype=float)

    rng = np.random.default_rng(seed)
    rho_c = float(np.clip(rho, -0.999, 0.999))
    rho_orth = math.sqrt(1.0 - rho_c * rho_c)

    # Estrazione vettorizzata correlata (MV_sim, FM_sim) + coppia coerente (starts, plays) da unica u_avail
    z1 = rng.standard_normal((m, n_sim))
    z2 = rng.standard_normal((m, n_sim))
    z_fm = rho_c * z1 + rho_orth * z2

    mv_sim = np.clip(xmv_arr[:, None] + smv_arr[:, None] * z1, MV_CLIP_MIN, MV_CLIP_MAX)
    fm_sim = xfm_arr[:, None] + sfm_arr[:, None] * z_fm
    u_avail = rng.random((m, n_sim))
    starts = u_avail < pstart_arr[:, None]
    plays = u_avail < pvoto_arr[:, None]

    name_to_idx: dict[str, int] = {}
    name_lower_to_idx: dict[str, int] = {}
    for idx, p in enumerate(players):
        nm = p["nome"]
        name_to_idx[nm] = idx
        name_lower_to_idx.setdefault(nm.lower(), idx)

    return {
        "players": players,
        "starter_indices": starter_indices,
        "bench_indices": bench_indices,
        "m": m,
        "n_sim": n_sim,
        "mv_sim": mv_sim,
        "fm_sim": fm_sim,
        "starts": starts,
        "plays": plays,
        "name_to_idx": name_to_idx,
        "name_lower_to_idx": name_lower_to_idx,
    }


def _resolve_idx(state: dict[str, Any], name: str | None) -> int | None:
    if not name:
        return None
    clean = str(name).strip()
    if not clean:
        return None
    idx = state["name_to_idx"].get(clean)
    return idx if idx is not None else state["name_lower_to_idx"].get(clean.lower())


def _resolve_valid_switch_indices(
    state: dict[str, Any],
    switch_pair: tuple[str, str] | None,
) -> tuple[str, int, int, int, int] | None:
    """Valida `(starter_name, bench_name)` sullo stesso ruolo e restituisce `(role, s_pos, st_idx, b_pos, bn_idx)`."""
    if not switch_pair or len(switch_pair) != 2:
        return None
    st_idx = _resolve_idx(state, switch_pair[0])
    bn_idx = _resolve_idx(state, switch_pair[1])
    if st_idx is None or bn_idx is None or st_idx == bn_idx:
        return None

    for role_u in ROLE_ORDER:
        st_list = state["starter_indices"][role_u]
        bn_list = state["bench_indices"][role_u]
        if st_idx in st_list and bn_idx in bn_list:
            return role_u, st_list.index(st_idx), st_idx, bn_list.index(bn_idx), bn_idx
    return None


def _evaluate_scenarios_from_state(
    state: dict[str, Any],
    modificatore_difesa: bool = True,
    use_switch: bool = False,
    switch_pair: tuple[str, str] | None = None,
    use_captain: bool = False,
    captain_name: str | None = None,
    vice_captain_name: str | None = None,
    captain_rule: str = DEFAULT_CAPTAIN_RULE,
    return_xi_ids: bool = False,
) -> dict[str, Any]:
    """Risolve Switch, sostituzioni s.v., Modificatore Difesa e Capitano/Vice sulle matrici pre-estratte."""
    n_sim = int(state["n_sim"])
    mv_sim = state["mv_sim"]
    fm_sim = state["fm_sim"]
    starts = state["starts"]
    plays = state["plays"]
    starter_indices = state["starter_indices"]
    bench_indices = state["bench_indices"]

    sw_info = _resolve_valid_switch_indices(state, switch_pair) if use_switch else None
    switch_trigger_rate = 0.0

    base_scores = np.zeros(n_sim, dtype=float)
    active_count = np.zeros(n_sim, dtype=np.int16)
    role_mv_active: dict[str, np.ndarray] = {}
    role_is_active: dict[str, np.ndarray] = {}
    xi_id_blocks: list[np.ndarray] = []

    need_xi_ids = bool(use_captain) or bool(return_xi_ids)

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
        slot_pid = np.full((n_st, n_sim), -1, dtype=np.int16) if need_xi_ids else None
        bench_used = np.zeros((n_bn, n_sim), dtype=bool) if n_bn > 0 else None

        # Pre-calcola Switch per questo ruolo (riservando subito il panchinaro negli scenari in cui scatta)
        sw_s_pos: int | None = None
        sw_bn_idx: int | None = None
        sw_mask: np.ndarray | None = None
        if sw_info is not None and sw_info[0] == role_u:
            _, sw_s_pos, sw_st_idx, sw_b_pos, sw_bn_idx = sw_info
            sw_mask = (~starts[sw_st_idx]) & starts[sw_bn_idx]
            switch_trigger_rate = float(np.mean(sw_mask))
            if bench_used is not None and np.any(sw_mask):
                bench_used[sw_b_pos] = bench_used[sw_b_pos] | sw_mask

        for s_pos, p_idx in enumerate(st_idx_list):
            if sw_mask is not None and sw_s_pos == s_pos and sw_bn_idx is not None:
                # Negli scenari sw_mask entra sw_bn_idx (escludendo p_idx anche se entra a gara in corso)
                st_plays = (~sw_mask) & plays[p_idx]
                bn_sw_plays = sw_mask & plays[sw_bn_idx]
                slot_fm[s_pos] = np.where(bn_sw_plays, fm_sim[sw_bn_idx], np.where(st_plays, fm_sim[p_idx], 0.0))
                slot_mv[s_pos] = np.where(bn_sw_plays, mv_sim[sw_bn_idx], np.where(st_plays, mv_sim[p_idx], 0.0))
                slot_act[s_pos] = bn_sw_plays | st_plays
                if slot_pid is not None:
                    slot_pid[s_pos] = np.where(bn_sw_plays, sw_bn_idx, np.where(st_plays, p_idx, -1))
                need_sub = (~sw_mask) & (~st_plays)
            else:
                st_plays = plays[p_idx]
                slot_fm[s_pos] = np.where(st_plays, fm_sim[p_idx], 0.0)
                slot_mv[s_pos] = np.where(st_plays, mv_sim[p_idx], 0.0)
                slot_act[s_pos] = st_plays
                if slot_pid is not None:
                    slot_pid[s_pos] = np.where(st_plays, p_idx, -1)
                need_sub = ~st_plays

            if n_bn > 0 and bench_used is not None and np.any(need_sub):
                for b_pos, b_idx in enumerate(bn_idx_list):
                    can_sub = need_sub & (~bench_used[b_pos]) & plays[b_idx]
                    if np.any(can_sub):
                        slot_fm[s_pos] = np.where(can_sub, fm_sim[b_idx], slot_fm[s_pos])
                        slot_mv[s_pos] = np.where(can_sub, mv_sim[b_idx], slot_mv[s_pos])
                        slot_act[s_pos] = slot_act[s_pos] | can_sub
                        if slot_pid is not None:
                            slot_pid[s_pos] = np.where(can_sub, b_idx, slot_pid[s_pos])
                        bench_used[b_pos] = bench_used[b_pos] | can_sub
                        need_sub = need_sub & (~can_sub)
                        if not np.any(need_sub):
                            break

        base_scores += slot_fm.sum(axis=0)
        active_count += slot_act.sum(axis=0, dtype=np.int16)
        role_mv_active[role_u] = slot_mv
        role_is_active[role_u] = slot_act
        if slot_pid is not None:
            xi_id_blocks.append(slot_pid)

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

    # Bonus Capitano / Vicecapitano sull'XI finale a voto
    cap_bonus = np.zeros(n_sim, dtype=float)
    cap_active_rate = 0.0
    vc_active_rate = 0.0
    final_xi_ids = np.vstack(xi_id_blocks) if xi_id_blocks else np.empty((0, n_sim), dtype=np.int16)

    if use_captain and final_xi_ids.size > 0:
        cap_idx = _resolve_idx(state, captain_name)
        vc_idx = _resolve_idx(state, vice_captain_name)
        if vc_idx is not None and vc_idx == cap_idx:
            vc_idx = None

        bonus_mat = compute_captain_bonus_matrix(mv_sim, fm_sim, captain_rule=captain_rule)
        cap_in_xi = (final_xi_ids == cap_idx).any(axis=0) if cap_idx is not None else np.zeros(n_sim, dtype=bool)
        vc_in_xi = (
            (~cap_in_xi) & (final_xi_ids == vc_idx).any(axis=0)
            if vc_idx is not None
            else np.zeros(n_sim, dtype=bool)
        )
        if cap_idx is not None:
            cap_bonus = np.where(cap_in_xi, bonus_mat[cap_idx], cap_bonus)
            cap_active_rate = float(np.mean(cap_in_xi))
        if vc_idx is not None:
            cap_bonus = np.where(vc_in_xi, bonus_mat[vc_idx], cap_bonus)
            vc_active_rate = float(np.mean(vc_in_xi))

    scores = base_scores + mod_bonus + cap_bonus
    goals_sim = np.maximum(0, np.floor((scores - 60.0) / 6.0)).astype(np.int16)
    p10, p25, p50, p75, p90 = np.percentile(scores, [10, 25, 50, 75, 90])

    out: dict[str, Any] = {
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
        "captain_bonus_mean": round(float(np.mean(cap_bonus)), 3),
        "captain_active_rate": round(cap_active_rate, 4),
        "vice_active_rate": round(vc_active_rate, 4),
        "switch_trigger_rate": round(switch_trigger_rate, 4),
        "prob_in_10": round(float(np.mean(active_count < 11)), 4),
        "prob_66": round(float(np.mean(scores >= 66.0)), 4),
        "prob_72": round(float(np.mean(scores >= 72.0)), 4),
        "prob_78": round(float(np.mean(scores >= 78.0)), 4),
        "prob_84": round(float(np.mean(scores >= 84.0)), 4),
        "expected_goals": round(float(np.mean(goals_sim)), 3),
    }
    if return_xi_ids:
        out["_final_xi_ids"] = final_xi_ids
    return out


def simulate_lineup_monte_carlo(
    lineup_dict: dict[str, Any],
    roster_df: pd.DataFrame | None = None,
    modificatore_difesa: bool = True,
    n_sim: int = DEFAULT_N_SIM,
    seed: int = DEFAULT_SEED,
    rho: float = DEFAULT_MV_FM_RHO,
    use_switch: bool = False,
    switch_pair: tuple[str, str] | None = None,
    use_captain: bool = False,
    captain_name: str | None = None,
    vice_captain_name: str | None = None,
    captain_rule: str = DEFAULT_CAPTAIN_RULE,
) -> dict[str, Any]:
    """Simula una formazione Classic su `n_sim` scenari vettorizzati con NumPy.

    Retrocompatibile al 100%: quando `use_switch=False` e `use_captain=False` (default),
    produce risultati identici alla v2.7 con lo stesso `seed`.
    """
    if n_sim <= 0:
        raise ValueError("n_sim deve essere positivo.")

    state = _prepare_simulation_state(
        lineup_dict=lineup_dict,
        roster_df=roster_df,
        n_sim=n_sim,
        seed=seed,
        rho=rho,
    )
    if state["m"] == 0:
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
            "captain_bonus_mean": 0.0,
            "captain_active_rate": 0.0,
            "vice_active_rate": 0.0,
            "switch_trigger_rate": 0.0,
            "prob_in_10": 1.0,
            "prob_66": 0.0,
            "prob_72": 0.0,
            "prob_78": 0.0,
            "prob_84": 0.0,
            "expected_goals": 0.0,
        }

    return _evaluate_scenarios_from_state(
        state=state,
        modificatore_difesa=modificatore_difesa,
        use_switch=use_switch,
        switch_pair=switch_pair,
        use_captain=use_captain,
        captain_name=captain_name,
        vice_captain_name=vice_captain_name,
        captain_rule=captain_rule,
        return_xi_ids=False,
    )


def recommend_best_switch(
    lineup_df: pd.DataFrame | dict[str, Any],
    bench_df: pd.DataFrame | None = None,
    modificatore_difesa: bool = True,
    n_sim: int = DEFAULT_N_SIM,
    seed: int = DEFAULT_SEED,
    rho: float = DEFAULT_MV_FM_RHO,
    min_delta_points: float = SWITCH_MIN_DELTA_POINTS,
) -> dict[str, Any]:
    """Valuta tutte le coppie `(starter, bench)` dello stesso ruolo su `n_sim` scenari e suggerisce lo Switch ottimale.

    Consiglia lo Switch (`recommended=True`) solo se `delta_expected_points > min_delta_points` (default `0.05`).
    """
    lineup_dict, combined_df = _coerce_lineup_dict(lineup_df, bench_df)
    state = _prepare_simulation_state(lineup_dict, combined_df, n_sim=n_sim, seed=seed, rho=rho)
    if state["m"] == 0:
        return {
            "recommended": False,
            "switch_pair": None,
            "best_candidate_pair": None,
            "ruolo": None,
            "delta_expected_points": 0.0,
            "delta_p66": 0.0,
            "switch_trigger_rate": 0.0,
            "candidates": [],
        }

    base_res = _evaluate_scenarios_from_state(state, modificatore_difesa=modificatore_difesa)
    base_mean = float(np.mean(base_res["scores"]))
    base_p66 = float(np.mean(base_res["scores"] >= 66.0))

    players = state["players"]
    starts = state["starts"]
    candidates: list[dict[str, Any]] = []

    for role_u in ROLE_ORDER:
        st_list = state["starter_indices"][role_u]
        bn_list = state["bench_indices"][role_u]
        if not st_list or not bn_list:
            continue
        for st_idx in st_list:
            not_st_start = ~starts[st_idx]
            if not np.any(not_st_start):
                continue
            for bn_idx in bn_list:
                sw_mask = not_st_start & starts[bn_idx]
                if not np.any(sw_mask):
                    continue
                pair = (players[st_idx]["nome"], players[bn_idx]["nome"])
                cand_res = _evaluate_scenarios_from_state(
                    state,
                    modificatore_difesa=modificatore_difesa,
                    use_switch=True,
                    switch_pair=pair,
                )
                delta_pts = float(np.mean(cand_res["scores"])) - base_mean
                delta_p66 = float(np.mean(cand_res["scores"] >= 66.0)) - base_p66
                candidates.append(
                    {
                        "starter": pair[0],
                        "bench": pair[1],
                        "ruolo": role_u,
                        "delta_expected_points": round(delta_pts, 4),
                        "delta_p66": round(delta_p66, 4),
                        "switch_trigger_rate": round(float(np.mean(sw_mask)), 4),
                    }
                )

    candidates.sort(key=lambda c: (c["delta_expected_points"], c["delta_p66"]), reverse=True)
    if not candidates:
        return {
            "recommended": False,
            "switch_pair": None,
            "best_candidate_pair": None,
            "ruolo": None,
            "delta_expected_points": 0.0,
            "delta_p66": 0.0,
            "switch_trigger_rate": 0.0,
            "candidates": [],
        }

    best = candidates[0]
    best_pair = (best["starter"], best["bench"])
    is_rec = float(best["delta_expected_points"]) > float(min_delta_points)
    return {
        "recommended": is_rec,
        "switch_pair": best_pair if is_rec else None,
        "best_candidate_pair": best_pair,
        "ruolo": best["ruolo"],
        "delta_expected_points": round(float(best["delta_expected_points"]), 3),
        "delta_p66": round(float(best["delta_p66"]), 4),
        "switch_trigger_rate": round(float(best["switch_trigger_rate"]), 4),
        "candidates": candidates[:5],
    }


def recommend_captain_and_vice(
    lineup_df: pd.DataFrame | dict[str, Any],
    bench_df: pd.DataFrame | None = None,
    captain_rule: str = DEFAULT_CAPTAIN_RULE,
    modificatore_difesa: bool = True,
    n_sim: int = DEFAULT_N_SIM,
    seed: int = DEFAULT_SEED,
    rho: float = DEFAULT_MV_FM_RHO,
    use_switch: bool = False,
    switch_pair: tuple[str, str] | None = None,
) -> dict[str, Any]:
    """Valuta vettorialmente tutte le coppie `(Capitano, Vice)` tra gli 11 titolari sui `n_sim` scenari."""
    lineup_dict, combined_df = _coerce_lineup_dict(lineup_df, bench_df)
    state = _prepare_simulation_state(lineup_dict, combined_df, n_sim=n_sim, seed=seed, rho=rho)
    if state["m"] == 0:
        return {
            "captain_rule": captain_rule,
            "best_captain": None,
            "best_vice": None,
            "expected_captain_bonus": 0.0,
            "captain_active_rate": 0.0,
            "vice_active_rate": 0.0,
            "top_candidates": [],
        }

    base_res = _evaluate_scenarios_from_state(
        state,
        modificatore_difesa=modificatore_difesa,
        use_switch=use_switch,
        switch_pair=switch_pair,
        return_xi_ids=True,
    )
    final_xi_ids = base_res["_final_xi_ids"]
    bonus_mat = compute_captain_bonus_matrix(state["mv_sim"], state["fm_sim"], captain_rule=captain_rule)
    players = state["players"]

    all_starter_idxs: list[int] = []
    for role_u in ROLE_ORDER:
        all_starter_idxs.extend(state["starter_indices"][role_u])

    if not all_starter_idxs:
        return {
            "captain_rule": captain_rule,
            "best_captain": None,
            "best_vice": None,
            "expected_captain_bonus": 0.0,
            "captain_active_rate": 0.0,
            "vice_active_rate": 0.0,
            "top_candidates": [],
        }

    # Pre-calcola per ogni titolare: presenza nell'XI finale e bonus condizionato
    n_st = len(all_starter_idxs)
    in_xi_map = np.zeros((n_st, n_sim), dtype=bool)
    cond_bonus = np.zeros((n_st, n_sim), dtype=float)
    solo_means = np.zeros(n_st, dtype=float)

    for k, p_idx in enumerate(all_starter_idxs):
        present = (final_xi_ids == p_idx).any(axis=0)
        in_xi_map[k] = present
        b_vec = np.where(present, bonus_mat[p_idx], 0.0)
        cond_bonus[k] = b_vec
        solo_means[k] = float(np.mean(b_vec))

    # Valutazione vettorizzata di tutte le coppie ordinate (C, VC)
    # E[bonus(C, VC)] = mean(cond_bonus[C]) + mean((~in_xi[C]) * cond_bonus[VC])
    not_in_xi_f = (~in_xi_map).astype(float)
    fallback_matrix = (not_in_xi_f @ cond_bonus.T) / float(n_sim)  # (n_st, n_st)
    pair_means = solo_means[:, None] + fallback_matrix
    np.fill_diagonal(pair_means, -1e9)

    if n_st == 1:
        best_c_pos = 0
        best_v_pos = None
        best_val = float(solo_means[0])
    else:
        flat_idx = int(np.argmax(pair_means))
        best_c_pos, best_v_pos = divmod(flat_idx, n_st)
        best_val = float(pair_means[best_c_pos, best_v_pos])

    best_cap_idx = all_starter_idxs[best_c_pos]
    best_cap_name = players[best_cap_idx]["nome"]
    cap_rate = float(np.mean(in_xi_map[best_c_pos]))

    if best_v_pos is not None:
        best_vc_idx = all_starter_idxs[best_v_pos]
        best_vc_name = players[best_vc_idx]["nome"]
        vc_rate = float(np.mean((~in_xi_map[best_c_pos]) & in_xi_map[best_v_pos]))
    else:
        best_vc_name = None
        vc_rate = 0.0

    # Classifica top 3 candidati capitano individuali (con il loro miglior vice)
    ranked_c = np.argsort(solo_means)[::-1]
    top_candidates: list[dict[str, Any]] = []
    for pos in ranked_c[:3]:
        p_idx = all_starter_idxs[int(pos)]
        best_v_for_c = int(np.argmax(pair_means[int(pos)])) if n_st > 1 else None
        top_candidates.append(
            {
                "nome": players[p_idx]["nome"],
                "ruolo": players[p_idx]["ruolo"],
                "expected_solo_bonus": round(float(solo_means[int(pos)]), 3),
                "best_pair_bonus": round(
                    float(pair_means[int(pos), best_v_for_c]) if best_v_for_c is not None else float(solo_means[int(pos)]),
                    3,
                ),
                "best_vice": players[all_starter_idxs[best_v_for_c]]["nome"] if best_v_for_c is not None else None,
                "active_rate": round(float(np.mean(in_xi_map[int(pos)])), 4),
            }
        )

    return {
        "captain_rule": captain_rule,
        "best_captain": best_cap_name,
        "best_vice": best_vc_name,
        "expected_captain_bonus": round(best_val, 3),
        "captain_active_rate": round(cap_rate, 4),
        "vice_active_rate": round(vc_rate, 4),
        "top_candidates": top_candidates,
    }
