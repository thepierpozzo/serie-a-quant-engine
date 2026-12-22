"""Motore Scambi 'Accettabili' a Lungo Termine per Serie A Quant Engine (Classic).

Integra:
- Valutazione Best-11 strutturale pre/post scambio (Effetto Campetto) per entrambe le squadre;
- Stabilizzazione campione e titolarità (`PV >= 5`, `p_voto_auto >= 0.50`, filtro lungodegenti);
- Strength of Schedule (SoS) residuo sulle prossime `K = 6` giornate (fallback neutro `1.00`);
- Valore dello slot convesso (`compute_slot_value`) + protezione Top Player (`max_anchor_gap`);
- Conguaglio crediti opzionale (`credit_delta`) vincolato ai budget residui reali;
- Suggeritore automatico di controproposte (`suggest_counter_offers`).
"""

from __future__ import annotations

import bisect
import itertools
import math
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd

from engine.ingestion import (
    DATA_RAW_DIR,
    DEFAULT_ROSTER_JSON_PATH,
    SERIE_A_DEFAULT_AVG_GOALS,
    _normalize_team,
    canonical_team_name,
)
from engine.injuries import (
    LONG_TERM_STOP_THRESHOLD,
    format_injury_badge,
    normalize_injury_status,
)
from engine.lineup_optimizer import (
    ROLE_SUB_BASELINE,
    evaluate_roster_strength_fast,
    extract_team_player_names,
    load_roster_file,
)
from engine.matchup import (
    DEFAULT_CALENDARIO_PATH,
    _extract_row_lambdas,
    compute_role_matchup_multiplier,
    load_calendario_quote,
)
from engine.metrics import (
    N_TOT,
    ROLE_ORDER,
    compute_availability_columns,
    detect_current_matchday,
)
from engine.probabili import classify_titolarita_tag

ROLE_TO_IDX: dict[str, int] = {"P": 0, "D": 1, "C": 2, "A": 3}
IDX_TO_ROLE: dict[int, str] = {0: "P", 1: "D", 2: "C", 3: "A"}

DEFAULT_MIN_DELTA_USER: float = 0.40
DEFAULT_MIN_DELTA_OPP: float = -0.35
DEFAULT_MIN_XI_OPP: float = -0.20
DEFAULT_MIN_PERCEIVED_EQUITY: float = -0.05
DEFAULT_MAX_PERCEIVED_EQUITY: float = 0.20

DEFAULT_MIN_PV: int = 5
DEFAULT_MIN_P_VOTO: float = 0.50
DEFAULT_MAX_ANCHOR_GAP: float = 8.5
DEFAULT_SOS_HORIZON: int = 6
SOS_MIN_MULT: float = 0.94
SOS_MAX_MULT: float = 1.06
SOS_ROUND_WEIGHTS: tuple[float, ...] = (1.30, 1.20, 1.10, 0.90, 0.80, 0.70)
DEFAULT_CALENDARIO_SERIE_A_PATH: Path = DATA_RAW_DIR / "calendario_serie_a.csv"

_OV_MIN: float = 40.0
_OV_MAX: float = 99.0
_OV_POW_MIN: float = _OV_MIN ** 1.45
_OV_POW_SPAN: float = (_OV_MAX ** 1.45) - _OV_POW_MIN


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return default
    try:
        out = float(val)
        return out if np.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def _resolve_player_p_voto(row: Mapping[str, Any], current_g: int) -> float:
    """Estrae la continuità d'impiego (`p_voto_auto` se presente, altrimenti fallback `PV / G` o `xPV / 38`)."""
    for key in ("p_voto_auto", "p_voto"):
        if key in row and row[key] is not None and pd.notna(row[key]):
            val = _safe_float(row[key], float("nan"))
            if np.isfinite(val):
                return float(np.clip(val, 0.0, 1.0))

    pv = _safe_float(row.get("PV", row.get("Pv", 0.0)), 0.0)
    if pv > 0.0:
        return float(np.clip(min(0.95, pv / float(max(current_g, 1))), 0.0, 1.0))

    xpv = _safe_float(row.get("xPV", 0.0), 0.0)
    if xpv > 0.0:
        return float(np.clip(xpv / float(N_TOT), 0.0, 0.95))
    return 0.0


def compute_team_remaining_credits(
    roster_data: dict[str, Any],
    team_name: str,
) -> int:
    """Calcola i crediti residui disponibili per una squadra della lega."""
    explicit_map = roster_data.get("crediti_residui")
    if isinstance(explicit_map, dict) and team_name in explicit_map:
        return max(0, int(round(_safe_float(explicit_map[team_name], 0.0))))

    budget_asta = max(0, int(round(_safe_float(roster_data.get("budget_asta", 500), 500.0))))
    raw_players = roster_data.get("rose", {}).get(team_name, [])
    spent = 0
    for item in raw_players:
        if isinstance(item, dict):
            spent += max(0, int(round(_safe_float(item.get("costo", 0), 0.0))))
    return max(0, budget_asta - spent)


def _estimate_team_strength_from_listone(listone_df: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Stima `(att_factor, def_concede_factor)` per squadra dal listone quando il calendario non ha lambda."""
    if listone_df.empty or "Squadra" not in listone_df.columns or "xFM" not in listone_df.columns:
        return {}

    df = listone_df.copy()
    df["_tnorm"] = df["Squadra"].astype(str).map(_normalize_team)
    df["_xfm"] = pd.to_numeric(df["xFM"], errors="coerce").fillna(6.0)
    df["_r"] = df["R"].astype(str).str.strip().str.upper()

    off_df = df[df["_r"].isin(("A", "C"))]
    def_df = df[df["_r"].isin(("P", "D"))]
    league_off = float(off_df["_xfm"].mean()) if not off_df.empty else 6.5
    league_def = float(def_df["_xfm"].mean()) if not def_df.empty else 6.0

    strength: dict[str, tuple[float, float]] = {}
    for tnorm, grp in df.groupby("_tnorm"):
        if not tnorm:
            continue
        g_off = grp[grp["_r"].isin(("A", "C"))].nlargest(5, "_xfm")["_xfm"]
        g_def = grp[grp["_r"].isin(("P", "D"))].nlargest(4, "_xfm")["_xfm"]
        off_avg = float(g_off.mean()) if not g_off.empty else league_off
        def_avg = float(g_def.mean()) if not g_def.empty else league_def
        att_fac = float(np.clip(1.0 + 0.35 * (off_avg - league_off), 0.72, 1.35))
        # Difesa più alta (xFM alta) -> meno gol subiti -> fattore < 1.0
        def_concede_fac = float(np.clip(1.0 - 0.35 * (def_avg - league_def), 0.72, 1.35))
        strength[str(tnorm)] = (att_fac, def_concede_fac)
    return strength


def compute_remaining_sos(
    listone_df: pd.DataFrame,
    calendario_df: pd.DataFrame | None = None,
    calendario_path: Path | str | None = None,
    current_g: int | None = None,
    horizon_k: int = DEFAULT_SOS_HORIZON,
) -> pd.Series:
    """Calcola il moltiplicatore medio ponderato Strength of Schedule sulle prossime `K = 6` giornate.

    Usa un peso leggermente maggiore sulle prime 3 gare (`1.30, 1.20, 1.10, 0.90, 0.80, 0.70`)
    e comprime il risultato nel range `[0.94, 1.06]` centrato su `1.00`.
    Se il calendario multi-giornata (`>= 2` giornate future) non è disponibile, restituisce
    fallback neutro `1.00` senza errori.
    """
    if listone_df.empty:
        return pd.Series(dtype=float, name="sos_mult_6g")

    neutral = pd.Series(1.0, index=listone_df.index, name="sos_mult_6g", dtype=float)

    cal: pd.DataFrame
    if calendario_df is not None:
        cal = calendario_df.copy()
    elif calendario_path is not None:
        cal = load_calendario_quote(calendario_path)
    else:
        if DEFAULT_CALENDARIO_SERIE_A_PATH.exists():
            cal = load_calendario_quote(DEFAULT_CALENDARIO_SERIE_A_PATH)
        else:
            cal = load_calendario_quote(DEFAULT_CALENDARIO_PATH)

    if cal.empty or not {"Casa", "Trasferta"}.issubset(cal.columns):
        return neutral

    g_now = detect_current_matchday(listone_df) if current_g is None else int(current_g)
    k_eff = max(2, int(horizon_k))

    if "Giornata" in cal.columns:
        cal["_g"] = pd.to_numeric(cal["Giornata"], errors="coerce")
        cal = cal[cal["_g"].notna()].copy()
        cal["_g"] = cal["_g"].astype(int)
        future = cal[(cal["_g"] >= g_now + 1) & (cal["_g"] <= g_now + k_eff)].copy()
        distinct_rounds = sorted(future["_g"].unique().tolist())
        # Richiede almeno 2 giornate future per evitare di distorcere uno scambio sul singolo weekend
        if len(distinct_rounds) < 2:
            return neutral
        round_to_pos = {g_val: idx for idx, g_val in enumerate(distinct_rounds[:k_eff])}
    else:
        # Senza colonna Giornata: verifica che ci siano almeno 2 partite per squadra
        future = cal.copy()
        future["_g"] = 0
        if len(future) < 20:
            return neutral
        round_to_pos = {}

    team_strength = _estimate_team_strength_from_listone(listone_df)
    # Accumula per ogni (team_norm, role) liste di (weight, match_mult)
    acc_mults: dict[tuple[str, str], list[tuple[float, float]]] = {}
    team_match_counter: dict[str, int] = {}

    future_sorted = future.sort_values("_g") if "_g" in future.columns else future
    for rec in future_sorted.to_dict(orient="records"):
        h_name = canonical_team_name(str(rec.get("Casa", "")).strip())
        a_name = canonical_team_name(str(rec.get("Trasferta", "")).strip())
        if not h_name or not a_name:
            continue
        h_norm = _normalize_team(h_name)
        a_norm = _normalize_team(a_name)

        lam_h_pair = _extract_row_lambdas(rec, is_home=True)
        if lam_h_pair is not None:
            lam_h, lam_a = lam_h_pair
        else:
            h_att, h_def = team_strength.get(h_norm, (1.0, 1.0))
            a_att, a_def = team_strength.get(a_norm, (1.0, 1.0))
            lam_h = float(np.clip(SERIE_A_DEFAULT_AVG_GOALS * 1.09 * h_att * a_def, 0.45, 3.30))
            lam_a = float(np.clip(SERIE_A_DEFAULT_AVG_GOALS * 0.91 * a_att * h_def, 0.45, 3.30))

        g_val = int(rec.get("_g", 0))
        for t_norm, lf, la in ((h_norm, lam_h, lam_a), (a_norm, lam_a, lam_h)):
            pos = round_to_pos.get(g_val, team_match_counter.get(t_norm, 0))
            if pos >= k_eff:
                continue
            team_match_counter[t_norm] = team_match_counter.get(t_norm, 0) + 1
            w = SOS_ROUND_WEIGHTS[pos] if pos < len(SOS_ROUND_WEIGHTS) else 0.70
            for role in ROLE_ORDER:
                m_val = compute_role_matchup_multiplier(lf, la, role)
                acc_mults.setdefault((t_norm, role), []).append((w, m_val))

    if not acc_mults:
        return neutral

    sos_by_team_role: dict[tuple[str, str], float] = {}
    for key, pairs in acc_mults.items():
        w_sum = sum(w for w, _ in pairs)
        if w_sum <= 0.0:
            sos_by_team_role[key] = 1.0
            continue
        avg_mult = sum(w * m for w, m in pairs) / w_sum
        # Comprime lo scarto multi-giornata in [0.94, 1.06]
        compressed = 1.0 + (avg_mult - 1.0) * 0.55
        sos_by_team_role[key] = round(float(np.clip(compressed, SOS_MIN_MULT, SOS_MAX_MULT)), 4)

    result_vals: list[float] = []
    for row in listone_df[["Squadra", "R"]].to_dict(orient="records"):
        t_norm = _normalize_team(str(row.get("Squadra", "")))
        r_u = str(row.get("R", "")).strip().upper()
        result_vals.append(sos_by_team_role.get((t_norm, r_u), 1.0))

    return pd.Series(result_vals, index=listone_df.index, name="sos_mult_6g", dtype=float)


def compute_slot_value(
    player_row: Mapping[str, Any] | pd.Series,
    max_pca: float = 120.0,
    current_g: int = 13,
) -> float:
    """Calcola il Valore dello Slot stagionale (curva convessa) per un giocatore.

    Combina `PCA Classic` normalizzato, `(Overall ** 1.45)` scalato con convessità sopra il
    livello di rimpiazzo, `sos_mult_6g` e continuità d'impiego (`0.35 + 0.65 * p_voto_auto`),
    in modo che un singolo top player valga nettamente più della somma di due giocatori medi.
    """
    row_map: Mapping[str, Any] = player_row.to_dict() if isinstance(player_row, pd.Series) else player_row

    pca = max(0.0, _safe_float(row_map.get("PCA Classic", row_map.get("PCA_Classic", 0.0)), 0.0))
    overall = float(np.clip(_safe_float(row_map.get("Overall", 60.0), 60.0), _OV_MIN, _OV_MAX))
    sos = float(np.clip(_safe_float(row_map.get("sos_mult_6g", 1.0), 1.0), SOS_MIN_MULT, SOS_MAX_MULT))
    p_voto = _resolve_player_p_voto(row_map, current_g=max(1, int(current_g)))

    pca_norm = float(np.clip((pca / max(float(max_pca), 1.0)) * 100.0, 0.0, 150.0))
    ov_pow_norm = float(np.clip(((overall ** 1.45) - _OV_POW_MIN) / _OV_POW_SPAN, 0.0, 1.0))
    ov_convex = (ov_pow_norm ** 2.2) * 100.0

    continuity = 0.35 + 0.65 * p_voto
    has_sample_info = any(
        k in row_map and row_map[k] is not None and pd.notna(row_map[k])
        for k in ("titolarita_pct", "pv_ratio", "PV", "Pv")
    )
    if has_sample_info:
        g_eff = max(
            1.0,
            _safe_float(row_map.get("giornate_giocate"), float(max(1, int(current_g)))),
        )
        if "pv_ratio" in row_map and row_map["pv_ratio"] is not None and pd.notna(row_map["pv_ratio"]):
            pv_r = float(np.clip(_safe_float(row_map["pv_ratio"], p_voto), 0.0, 1.0))
        elif "PV" in row_map or "Pv" in row_map:
            pv_r = float(np.clip(_safe_float(row_map.get("PV", row_map.get("Pv", 0.0)), 0.0) / g_eff, 0.0, 1.0))
        else:
            pv_r = p_voto

        if "titolarita_pct" in row_map and row_map["titolarita_pct"] is not None and pd.notna(row_map["titolarita_pct"]):
            tit_f = float(np.clip(_safe_float(row_map["titolarita_pct"], 0.0) / 100.0, 0.0, 1.0))
        else:
            tit_f = min(p_voto, pv_r)

        rel_slot = float(np.clip(0.55 * min(1.0, pv_r / 0.70) + 0.45 * min(1.0, tit_f / 0.55), 0.0, 1.0))
        sample_mult = 0.45 + 0.55 * rel_slot
        continuity = min(continuity, 0.35 + 0.65 * min(1.0, 0.50 * p_voto + 0.50 * rel_slot))
        slot_val = (0.45 * pca_norm + 0.55 * ov_convex) * continuity * sample_mult * sos
    else:
        slot_val = (0.45 * pca_norm + 0.55 * ov_convex) * continuity * sos
    return round(float(slot_val), 2)


def compute_perceived_value(listone_df: pd.DataFrame) -> pd.Series:
    """Calcola il Valore Percepito dal mercato (`V_percepito`, scala 0–100).

    Normalizza globalmente le 4 componenti su scala `0–100` (usando `PCA Classic`
    come fallback quando `PMA Classic` è `NaN`), applica shrinkage su `FM` a bassi `PV`,
    pesa:
      `0.45 * FM + 0.25 * PMA_o_PCA + 0.20 * Forma + 0.10 * hFM`
    e sconta il risultato con un fattore di liquidità/affidabilità basato su `pv_ratio`,
    `titolarita_pct` e campione minimo (`PV < max(5, 0.45 * giornate_giocate)`).
    """
    if listone_df.empty:
        return pd.Series(dtype=float, name="V_percepito")

    n = len(listone_df)
    pv_col = "PV" if "PV" in listone_df.columns else "Pv"
    fm_col = "FM" if "FM" in listone_df.columns else "Fm"

    if "giornate_giocate" in listone_df.columns:
        raw_g = pd.to_numeric(listone_df["giornate_giocate"], errors="coerce").dropna()
        g_now = int(np.clip(int(raw_g.max()), 1, N_TOT)) if not raw_g.empty else detect_current_matchday(listone_df)
    else:
        g_now = detect_current_matchday(listone_df)

    pv = pd.to_numeric(listone_df[pv_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    fm = pd.to_numeric(listone_df[fm_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    hfm = (
        pd.to_numeric(listone_df["hFM"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if "hFM" in listone_df.columns
        else fm.copy()
    )
    forma = (
        pd.to_numeric(listone_df["Forma"], errors="coerce").fillna(50.0).to_numpy(dtype=float)
        if "Forma" in listone_df.columns
        else np.full(n, 50.0)
    )

    pma = (
        pd.to_numeric(listone_df["PMA Classic"], errors="coerce").to_numpy(dtype=float)
        if "PMA Classic" in listone_df.columns
        else np.full(n, np.nan)
    )
    pca = (
        pd.to_numeric(listone_df["PCA Classic"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if "PCA Classic" in listone_df.columns
        else np.zeros(n, dtype=float)
    )
    pma_or_pca = np.where(np.isfinite(pma), pma, pca)

    g_safe = float(max(g_now, 1))
    if "pv_ratio" in listone_df.columns:
        pv_ratio = np.clip(
            pd.to_numeric(listone_df["pv_ratio"], errors="coerce")
            .fillna(pd.Series(pv / g_safe, index=listone_df.index))
            .to_numpy(dtype=float),
            0.0,
            1.0,
        )
    else:
        pv_ratio = np.clip(pv / g_safe, 0.0, 1.0)

    if "titolarita_pct" in listone_df.columns:
        raw_tit = pd.to_numeric(listone_df["titolarita_pct"], errors="coerce")
        fallback_tit = compute_availability_columns(listone_df, current_g=g_now)["titolarita_pct"]
        tit_frac = np.clip(raw_tit.fillna(fallback_tit).to_numpy(dtype=float) / 100.0, 0.0, 1.0)
    else:
        tit_frac = np.clip(
            compute_availability_columns(listone_df, current_g=g_now)["titolarita_pct"].to_numpy(dtype=float) / 100.0,
            0.0,
            1.0,
        )

    # Calcola percentili FM preferibilmente sui giocatori con campione sufficiente
    min_ref_pv = max(3.0, 0.25 * g_safe)
    ref_fm = fm[pv >= min_ref_pv]
    if len(ref_fm) < 2:
        ref_fm = fm[pv > 0]

    if len(ref_fm) >= 2:
        fm_low = float(np.percentile(ref_fm, 5))
        fm_high = float(np.max(ref_fm))
        fm_med = float(np.median(ref_fm))
    elif len(ref_fm) == 1:
        fm_low, fm_high, fm_med = 4.0, max(float(ref_fm[0]), 6.0), float(ref_fm[0])
    else:
        fm_low, fm_high, fm_med = 4.0, 9.0, 6.0

    # Shrinkage leggero su FM a bassi PV verso hFM (se > 0) o mediana attiva
    fm_prior = np.where(hfm > 0.0, hfm, fm_med)
    w_fm = pv / (pv + 4.0)
    fm_shrunk = w_fm * fm + (1.0 - w_fm) * fm_prior

    fm_span = max(fm_high - fm_low, 1e-6)
    fm_norm = np.where(
        pv > 0,
        np.clip((fm_shrunk - fm_low) / fm_span * 100.0, 0.0, 100.0),
        0.0,
    )

    max_price = float(np.nanmax(pma_or_pca)) if len(pma_or_pca) > 0 else 0.0
    if max_price > 0.0:
        price_norm = np.clip((pma_or_pca / max_price) * 100.0, 0.0, 100.0)
    else:
        price_norm = np.zeros(n, dtype=float)

    forma_norm = np.clip(forma, 0.0, 100.0)

    hfm_low = float(np.percentile(hfm, 5)) if len(hfm) >= 2 else 4.0
    hfm_high = float(np.max(hfm)) if len(hfm) >= 1 else 9.0
    hfm_span = max(hfm_high - hfm_low, 1e-6)
    hfm_norm = np.clip((hfm - hfm_low) / hfm_span * 100.0, 0.0, 100.0)

    base_v_perc = 0.45 * fm_norm + 0.25 * price_norm + 0.20 * forma_norm + 0.10 * hfm_norm

    # Fattore di liquidità / affidabilità: preserva titolari regolari, sconta bassi PV e bassa titolarità
    pv_factor = np.minimum(1.0, np.power(pv_ratio / 0.70, 1.15))
    tit_factor = np.minimum(1.0, tit_frac / 0.55)
    avail_score = 0.60 * pv_factor + 0.40 * tit_factor
    liquidity_mult = 0.35 + 0.65 * avail_score

    # Sconto aggiuntivo campione ridotto per PV < max(5, 0.45 * giornate_giocate)
    min_sample_pv = max(5.0, 0.45 * g_safe)
    sample_pen = np.where(pv < min_sample_pv, 0.70 + 0.30 * (pv / min_sample_pv), 1.0)

    v_perc = base_v_perc * liquidity_mult * sample_pen
    return pd.Series(np.round(np.clip(v_perc, 0.0, 100.0), 2), index=listone_df.index, name="V_percepito")


def compute_acceptability_index(
    delta_opp: float,
    perceived_equity_ratio: float,
    slot_equity_ratio: float | None = None,
) -> float:
    """Calcola `Indice_Accettabilita` (0–100) premiando win-win, equità percepita e valore slot."""
    opp_score = 55.0 / (1.0 + math.exp(-3.2 * (delta_opp - 0.05)))

    eq_norm = min(1.0, max(0.0, (perceived_equity_ratio - (-0.05)) / 0.25))
    eq_score = 8.0 + 37.0 * (eq_norm ** 0.75)

    total = opp_score + eq_score
    if slot_equity_ratio is not None and slot_equity_ratio < -0.15:
        # Penalizza leggermente proposte che svantaggiano fortemente l'avversario sul valore dello slot
        penalty = min(15.0, abs(slot_equity_ratio + 0.15) * 30.0)
        total -= penalty

    return round(min(100.0, max(0.0, total)), 1)


def _credit_to_value_equivalents(
    credit_delta: int,
    max_pca: float,
) -> tuple[float, float]:
    """Converte `credit_delta` (`>0` utente riceve, `<0` utente paga) in punti `(perc_opp, slot_opp)`."""
    opp_credits_gain = -float(credit_delta)
    scale = max(float(max_pca), 50.0)
    perc_equiv = (opp_credits_gain / scale) * 100.0 * 0.75
    slot_equiv = (opp_credits_gain / scale) * 100.0 * 0.65
    return perc_equiv, slot_equiv


def _build_player_index(
    listone_df: pd.DataFrame,
    calendario_df: pd.DataFrame | None = None,
    calendario_path: Path | str | None = None,
    current_g: int | None = None,
) -> tuple[
    list[dict[str, Any]],
    list[tuple[int, float, float, float, float]],
    dict[str, int],
    dict[str, int],
    float,
]:
    """Costruisce strutture indicizzate ad alte prestazioni dal master listone con SoS e Slot Value."""
    df = listone_df.copy().reset_index(drop=True)
    if "giornate_giocate" in df.columns and current_g is None:
        raw_g = pd.to_numeric(df["giornate_giocate"], errors="coerce").dropna()
        g_now = int(np.clip(int(raw_g.max()), 1, N_TOT)) if not raw_g.empty else detect_current_matchday(df)
    else:
        g_now = detect_current_matchday(df) if current_g is None else max(int(current_g), 1)

    if not {"giornate_giocate", "pv_ratio", "titolarita_pct"}.issubset(df.columns):
        avail_df = compute_availability_columns(df, current_g=g_now)
        for col in ("giornate_giocate", "pv_ratio", "titolarita_pct"):
            if col not in df.columns:
                df[col] = avail_df[col]

    v_perc_series = (
        pd.to_numeric(df["V_percepito"], errors="coerce").fillna(0.0)
        if "V_percepito" in df.columns
        else compute_perceived_value(df)
    )
    df["V_percepito"] = v_perc_series

    if "sos_mult_6g" in df.columns and calendario_df is None and calendario_path is None:
        sos_series = pd.to_numeric(df["sos_mult_6g"], errors="coerce").fillna(1.0).clip(SOS_MIN_MULT, SOS_MAX_MULT)
    else:
        sos_series = compute_remaining_sos(
            df,
            calendario_df=calendario_df,
            calendario_path=calendario_path,
            current_g=g_now,
        )
    df["sos_mult_6g"] = sos_series

    fm_col = "FM" if "FM" in df.columns else "Fm"
    pv_col = "PV" if "PV" in df.columns else "Pv"
    pca_col = "PCA Classic" if "PCA Classic" in df.columns else ("PCA_Classic" if "PCA_Classic" in df.columns else None)
    max_pca = (
        max(50.0, float(pd.to_numeric(df[pca_col], errors="coerce").fillna(0.0).max()))
        if pca_col is not None and not df.empty
        else 120.0
    )

    player_meta: list[dict[str, Any]] = []
    # Tupla veloce per giocatore: (role_idx, rel, xfm_sos, xmv, v_perc)
    fast_tuples: list[tuple[int, float, float, float, float]] = []
    exact_lookup: dict[str, int] = {}
    lower_lookup: dict[str, int] = {}

    for idx, row in enumerate(df.to_dict(orient="records")):
        nome = str(row["Nome"]).strip()
        role = str(row["R"]).strip().upper()
        r_idx = ROLE_TO_IDX.get(role, -1)
        pv = int(round(_safe_float(row.get(pv_col, 0.0), 0.0)))
        xpv = _safe_float(row.get("xPV", 0.0), 0.0)
        rel = min(1.0, max(0.0, xpv / float(N_TOT)))
        xfm = _safe_float(row.get("xFM", 0.0), 0.0)
        sos = float(np.clip(_safe_float(row.get("sos_mult_6g", 1.0), 1.0), SOS_MIN_MULT, SOS_MAX_MULT))
        xfm_sos = xfm * sos
        xmv = _safe_float(row.get("xMV", 6.0), 6.0)
        fm = _safe_float(row.get(fm_col, 0.0), 0.0)
        overall = float(np.clip(_safe_float(row.get("Overall", 60.0), 60.0), _OV_MIN, _OV_MAX))
        pca_val = max(0.0, _safe_float(row.get(pca_col, 0.0) if pca_col else 0.0, 0.0))
        v_perc = _safe_float(row.get("V_percepito", 0.0), 0.0)
        p_voto_auto = _resolve_player_p_voto(row, current_g=g_now)
        g_giocate = int(max(1, round(_safe_float(row.get("giornate_giocate", g_now), float(g_now)))))
        pv_ratio = float(np.clip(_safe_float(row.get("pv_ratio", pv / float(g_giocate)), pv / float(g_giocate)), 0.0, 1.0))
        tit_pct = float(np.clip(_safe_float(row.get("titolarita_pct", 0.0), 0.0), 0.0, 100.0))
        gf_val = int(round(_safe_float(row.get("Gf", row.get("Gol", 0)), 0.0)))
        ass_val = int(round(_safe_float(row.get("Ass", row.get("Assist", 0)), 0.0)))
        amm_val = int(round(_safe_float(row.get("Amm", row.get("ammonizioni", 0)), 0.0)))
        esp_val = int(round(_safe_float(row.get("Esp", 0), 0.0)))
        gs_val = int(round(_safe_float(row.get("Gs", 0), 0.0)))
        slot_val = compute_slot_value(
            {
                "PCA Classic": pca_val,
                "Overall": overall,
                "sos_mult_6g": sos,
                "p_voto_auto": p_voto_auto,
                "PV": pv,
                "giornate_giocate": g_giocate,
                "pv_ratio": pv_ratio,
                "titolarita_pct": tit_pct,
            },
            max_pca=max_pca,
            current_g=g_now,
        )

        stato_i = normalize_injury_status(row.get("stato_infermeria"))
        raw_stop = row.get("giornate_stop", 0)
        stop_i = (
            max(0, int(round(float(raw_stop))))
            if raw_stop is not None and pd.notna(raw_stop)
            else 0
        )

        player_meta.append(
            {
                "idx": idx,
                "nome": nome,
                "ruolo": role,
                "squadra": str(row.get("Squadra", "")).strip(),
                "PV": pv,
                "giornate_giocate": g_giocate,
                "pv_ratio": round(pv_ratio, 4),
                "titolarita_pct": round(tit_pct, 1),
                "PV/G": f"{pv}/{g_giocate}",
                "Gf": gf_val,
                "Ass": ass_val,
                "Amm": amm_val,
                "Esp": esp_val,
                "Gs": gs_val,
                "xFM": round(xfm, 3),
                "xfm_sos": round(xfm_sos, 3),
                "sos_mult_6g": round(sos, 4),
                "FM": round(fm, 2),
                "xMV": round(xmv, 3),
                "xPV": round(xpv, 1),
                "Overall": round(overall, 1),
                "PCA Classic": round(pca_val, 1),
                "p_voto_auto": round(p_voto_auto, 3),
                "titolarita_tag": str(row.get("titolarita_tag") or classify_titolarita_tag(p_voto_auto)),
                "slot_value": slot_val,
                "V_percepito": round(v_perc, 2),
                "stato_infermeria": stato_i,
                "giornate_stop": stop_i,
                "infermeria_badge": format_injury_badge(stato_i, stop_i),
            }
        )
        fast_tuples.append((r_idx, rel, xfm_sos, xmv, v_perc))

        if nome not in exact_lookup:
            exact_lookup[nome] = idx
        lower_key = nome.lower()
        if lower_key not in lower_lookup:
            lower_lookup[lower_key] = idx

    return player_meta, fast_tuples, exact_lookup, lower_lookup, max_pca


def _roster_indices_to_buckets(
    roster_indices: Sequence[int],
    fast_tuples: list[tuple[int, float, float, float, float]],
) -> tuple[
    list[tuple[float, float, float, int]],
    list[tuple[float, float, float, int]],
    list[tuple[float, float, float, int]],
    list[tuple[float, float, float, int]],
]:
    buckets: tuple[
        list[tuple[float, float, float, int]],
        list[tuple[float, float, float, int]],
        list[tuple[float, float, float, int]],
        list[tuple[float, float, float, int]],
    ] = ([], [], [], [])
    for pid in roster_indices:
        r_idx, rel, xfm_sos, xmv, _ = fast_tuples[pid]
        if 0 <= r_idx <= 3:
            buckets[r_idx].append((rel, xfm_sos, xmv, pid))
    return buckets


def _swap_buckets(
    base_buckets: tuple[
        list[tuple[float, float, float, int]],
        list[tuple[float, float, float, int]],
        list[tuple[float, float, float, int]],
        list[tuple[float, float, float, int]],
    ],
    out_ids: Sequence[int],
    in_ids: Sequence[int],
    fast_tuples: list[tuple[int, float, float, float, float]],
) -> tuple[
    list[tuple[float, float, float, int]],
    list[tuple[float, float, float, int]],
    list[tuple[float, float, float, int]],
    list[tuple[float, float, float, int]],
]:
    """Crea una copia leggera dei 4 bucket di ruolo applicando lo scambio out_ids -> in_ids."""
    affected_roles = {fast_tuples[i][0] for i in out_ids} | {fast_tuples[i][0] for i in in_ids}
    out_set = set(out_ids)
    new_list: list[list[tuple[float, float, float, int]]] = [
        list(base_buckets[r]) if r in affected_roles else base_buckets[r]
        for r in range(4)
    ]
    for r in affected_roles:
        new_list[r] = [entry for entry in new_list[r] if entry[3] not in out_set]
    for pid in in_ids:
        r_idx, rel, xfm_sos, xmv, _ = fast_tuples[pid]
        if 0 <= r_idx <= 3:
            new_list[r_idx].append((rel, xfm_sos, xmv, pid))
    return (new_list[0], new_list[1], new_list[2], new_list[3])


def _compute_best11_score(
    starter_ids: tuple[list[int], list[int], list[int], list[int]],
    bonus_mod: float,
    fast_tuples: list[tuple[int, float, float, float, float]],
) -> float:
    """Calcola il punteggio strutturale puro degli 11 titolari + eventuale Modificatore Difesa."""
    total = float(bonus_mod)
    for r_idx, ids in enumerate(starter_ids):
        base_floor = ROLE_SUB_BASELINE[r_idx]
        for pid in ids:
            _, rel, xfm_sos, _, _ = fast_tuples[pid]
            sub_floor = min(0.90 * xfm_sos, base_floor)
            total += rel * xfm_sos + (1.0 - rel) * sub_floor
    return total


def _flatten_starter_ids(
    starter_id_tuple: tuple[list[int], list[int], list[int], list[int]],
) -> list[int]:
    return (
        starter_id_tuple[0]
        + starter_id_tuple[1]
        + starter_id_tuple[2]
        + starter_id_tuple[3]
    )


def _format_lineup_snapshot(
    v_reale: float,
    modulo: str,
    bonus_mod: float,
    starter_id_tuple: tuple[list[int], list[int], list[int], list[int]],
    player_meta: list[dict[str, Any]],
    xi_score: float | None = None,
) -> dict[str, Any]:
    all_ids = _flatten_starter_ids(starter_id_tuple)
    snap: dict[str, Any] = {
        "modulo": modulo,
        "V_reale": round(v_reale, 3),
        "bonus_modificatore": round(bonus_mod, 3),
        "titolari": [
            {
                "nome": player_meta[i]["nome"],
                "ruolo": player_meta[i]["ruolo"],
                "squadra": player_meta[i]["squadra"],
                "xFM": player_meta[i]["xFM"],
                "FM": player_meta[i]["FM"],
                "PV": player_meta[i]["PV"],
                "giornate_giocate": player_meta[i]["giornate_giocate"],
                "PV/G": player_meta[i]["PV/G"],
                "Tit%": player_meta[i]["titolarita_pct"],
                "Gol": player_meta[i]["Gf"],
                "Ass": player_meta[i]["Ass"],
                "Amm": player_meta[i]["Amm"],
                "Esp": player_meta[i]["Esp"],
                "Gs": player_meta[i]["Gs"],
                "sos_mult_6g": player_meta[i]["sos_mult_6g"],
                "Overall": player_meta[i]["Overall"],
                "titolarita_tag": player_meta[i]["titolarita_tag"],
            }
            for i in all_ids
        ],
    }
    if xi_score is not None:
        snap["xi_score"] = round(xi_score, 3)
    return snap


def _compute_league_weak_departments(
    rose: dict[str, Any],
    resolve_ids_fn: Any,
    player_meta: list[dict[str, Any]],
    fast_tuples: list[tuple[int, float, float, float, float]],
) -> dict[str, set[int]]:
    """Identifica i reparti sotto media lega (carenti) per ciascuna squadra."""
    top_n_by_role = (1, 3, 3, 2)
    team_role_avgs: dict[str, dict[int, float]] = {}
    role_pools: dict[int, list[float]] = {r: [] for r in range(4)}

    for sq in rose.keys():
        t_ids = resolve_ids_fn(sq)
        by_r: dict[int, list[float]] = {r: [] for r in range(4)}
        for pid in t_ids:
            r_idx = fast_tuples[pid][0]
            if 0 <= r_idx <= 3:
                by_r[r_idx].append(float(player_meta[pid]["Overall"]))
        team_role_avgs[sq] = {}
        for r in range(4):
            top_vals = sorted(by_r[r], reverse=True)[: top_n_by_role[r]]
            avg_v = float(sum(top_vals) / len(top_vals)) if top_vals else 50.0
            team_role_avgs[sq][r] = avg_v
            role_pools[r].append(avg_v)

    league_avg = {
        r: (float(sum(vals) / len(vals)) if vals else 65.0)
        for r, vals in role_pools.items()
    }
    weak_map: dict[str, set[int]] = {}
    for sq, r_avgs in team_role_avgs.items():
        weak_map[sq] = {r for r, val in r_avgs.items() if val < league_avg[r] - 0.5}
    return weak_map


def _is_weak_dept_upgrade_for_opp(
    opp_weak_roles: set[int],
    out_ids: Sequence[int],
    in_ids: Sequence[int],
    fast_tuples: list[tuple[int, float, float, float, float]],
) -> bool:
    """True se l'avversario migliora nettamente (`+0.25 xFM_sos`) un suo reparto carente."""
    if not opp_weak_roles:
        return False
    # L'avversario riceve `out_ids` e cede `in_ids`
    for r in opp_weak_roles:
        gain = sum(fast_tuples[i][2] for i in out_ids if fast_tuples[i][0] == r)
        loss = sum(fast_tuples[i][2] for i in in_ids if fast_tuples[i][0] == r)
        if gain - loss >= 0.25:
            return True
    return False


def _build_trade_rationale(
    delta_xi_user: float,
    delta_xi_opp: float,
    xi_in_user: list[str],
    xi_out_user: list[str],
    sos_edge: float,
    credit_delta: int,
    opp_weak_dept_upgrade: bool,
) -> str:
    """Genera una motivazione sintetica e leggibile dell'equilibrio dello scambio."""
    parts: list[str] = []
    if xi_in_user:
        parts.append(f"Entra nel tuo Best-11: {', '.join(xi_in_user)} ({delta_xi_user:+.2f} pt/g)")
    else:
        parts.append(f"Impatto sul tuo Best-11: {delta_xi_user:+.2f} pt/g")
    if xi_out_user:
        parts.append(f"esce: {', '.join(xi_out_user)}")

    if delta_xi_opp >= 0.05:
        parts.append(f"win-win per l'avversario ({delta_xi_opp:+.2f} pt/g)")
    elif opp_weak_dept_upgrade:
        parts.append(f"rinforza un reparto carente avversario (ΔXI {delta_xi_opp:+.2f})")
    else:
        parts.append(f"impatto sostenibile per l'avversario ({delta_xi_opp:+.2f} pt/g)")

    if abs(sos_edge) >= 0.005:
        parts.append(f"SoS 6G {sos_edge:+.3f}")
    if credit_delta < 0:
        parts.append(f"conguaglio {-credit_delta} cr offerti")
    elif credit_delta > 0:
        parts.append(f"conguaglio +{credit_delta} cr ricevuti")

    return " · ".join(parts)


def get_structural_best_xi(
    listone_df: pd.DataFrame,
    roster_data: dict[str, Any],
    team_name: str,
    modificatore_difesa: bool | None = None,
    calendario_df: pd.DataFrame | None = None,
    calendario_path: Path | str | None = None,
) -> dict[str, Any]:
    """Restituisce l'XI Titolare Strutturale stagionale (baseline campetto) per una squadra.

    Valutato su `xFM` stagionale, affidabilità `xPV / 38` e SoS sulle prossime 6 giornate,
    indipendente da singola partita o squalifiche/stop brevi.
    """
    use_mod = (
        bool(roster_data.get("modificatore_difesa", True))
        if modificatore_difesa is None
        else bool(modificatore_difesa)
    )
    player_meta, fast_tuples, exact_lookup, lower_lookup, _ = _build_player_index(
        listone_df,
        calendario_df=calendario_df,
        calendario_path=calendario_path,
    )

    names = extract_team_player_names(roster_data, team_name)
    team_ids: list[int] = []
    seen: set[int] = set()
    for nm in names:
        idx = exact_lookup.get(nm)
        if idx is None:
            idx = lower_lookup.get(nm.lower())
        if idx is not None and idx not in seen:
            team_ids.append(idx)
            seen.add(idx)

    buckets = _roster_indices_to_buckets(team_ids, fast_tuples)
    v_reale, modulo, bonus_mod, starter_ids = evaluate_roster_strength_fast(
        buckets, modificatore_difesa=use_mod
    )
    xi_score = _compute_best11_score(starter_ids, bonus_mod, fast_tuples)
    flat_ids = _flatten_starter_ids(starter_ids)

    rows = [
        {
            "Giocatore": player_meta[i]["nome"],
            "Ruolo": player_meta[i]["ruolo"],
            "Squadra": player_meta[i]["squadra"],
            "xFM Stagionale": player_meta[i]["xFM"],
            "FM": player_meta[i]["FM"],
            "PV/G": player_meta[i]["PV/G"],
            "Tit%": player_meta[i]["titolarita_pct"],
            "Gol": player_meta[i]["Gf"],
            "Ass": player_meta[i]["Ass"],
            "Amm": player_meta[i]["Amm"],
            "Esp": player_meta[i]["Esp"],
            "Gs": player_meta[i]["Gs"],
            "SoS 6G": player_meta[i]["sos_mult_6g"],
            "Overall": player_meta[i]["Overall"],
            "Titolarità": player_meta[i]["titolarita_tag"],
            "Infermeria": player_meta[i]["infermeria_badge"],
        }
        for i in flat_ids
    ]
    titolari_df = pd.DataFrame(rows)
    sos_media = float(np.mean([player_meta[i]["sos_mult_6g"] for i in flat_ids])) if flat_ids else 1.0

    return {
        "modulo": modulo,
        "xi_score": round(xi_score, 2),
        "V_reale": round(v_reale, 2),
        "bonus_modificatore": round(bonus_mod, 2),
        "crediti_residui": compute_team_remaining_credits(roster_data, team_name),
        "sos_media_6g": round(sos_media, 4),
        "titolari_df": titolari_df,
    }


def evaluate_trade(
    listone_df: pd.DataFrame,
    roster_data: dict[str, Any],
    squadra_utente: str,
    avversario: str,
    ceduti_names: Sequence[str],
    ricevuti_names: Sequence[str],
    modificatore_difesa: bool | None = None,
    credit_delta: int = 0,
    calendario_df: pd.DataFrame | None = None,
    calendario_path: Path | str | None = None,
    max_anchor_gap: float = DEFAULT_MAX_ANCHOR_GAP,
) -> dict[str, Any]:
    """Valuta uno scambio `1x1` o `2x2` su orizzonte multi-giornata (Best-11, SoS 6G, Slot Value, Crediti).

    Convenzione `credit_delta`:
      - `credit_delta > 0`: `squadra_utente` riceve `+credit_delta` crediti da `avversario`.
      - `credit_delta < 0`: `squadra_utente` paga `abs(credit_delta)` crediti ad `avversario`.
    """
    if not ceduti_names or not ricevuti_names:
        return {"valido": False, "errore": "Seleziona almeno un giocatore da cedere e uno da ricevere."}
    if len(ceduti_names) != len(ricevuti_names) or len(ceduti_names) > 2:
        return {"valido": False, "errore": "Seleziona lo stesso numero di giocatori (1x1 oppure 2x2)."}
    if squadra_utente == avversario:
        return {"valido": False, "errore": "La squadra avversaria deve essere diversa dalla squadra attiva."}

    credit_delta_int = int(round(credit_delta))
    user_rem_credits = compute_team_remaining_credits(roster_data, squadra_utente)
    opp_rem_credits = compute_team_remaining_credits(roster_data, avversario)
    if credit_delta_int < 0 and abs(credit_delta_int) > user_rem_credits:
        return {
            "valido": False,
            "errore": f"Conguaglio superiore ai crediti residui di {squadra_utente} ({user_rem_credits} cr).",
        }
    if credit_delta_int > 0 and credit_delta_int > opp_rem_credits:
        return {
            "valido": False,
            "errore": f"Conguaglio superiore ai crediti residui di {avversario} ({opp_rem_credits} cr).",
        }

    use_mod = (
        bool(roster_data.get("modificatore_difesa", True))
        if modificatore_difesa is None
        else bool(modificatore_difesa)
    )
    player_meta, fast_tuples, exact_lookup, lower_lookup, max_pca = _build_player_index(
        listone_df,
        calendario_df=calendario_df,
        calendario_path=calendario_path,
    )

    def _lookup_id(nm: str) -> int | None:
        key = str(nm).strip()
        idx = exact_lookup.get(key)
        return idx if idx is not None else lower_lookup.get(key.lower())

    def _resolve_ids(names: Sequence[str]) -> list[int]:
        ids: list[int] = []
        seen: set[int] = set()
        for nm in names:
            idx = _lookup_id(nm)
            if idx is not None and idx not in seen:
                ids.append(idx)
                seen.add(idx)
        return ids

    user_ids = _resolve_ids(extract_team_player_names(roster_data, squadra_utente))
    opp_ids = _resolve_ids(extract_team_player_names(roster_data, avversario))
    out_ids = _resolve_ids(ceduti_names)
    in_ids = _resolve_ids(ricevuti_names)

    if len(out_ids) != len(ceduti_names) or len(in_ids) != len(ricevuti_names):
        return {"valido": False, "errore": "Uno o più giocatori selezionati non sono presenti nel listone."}
    if not set(out_ids).issubset(set(user_ids)):
        return {"valido": False, "errore": "I giocatori ceduti devono appartenere alla squadra attiva."}
    if not set(in_ids).issubset(set(opp_ids)):
        return {"valido": False, "errore": "I giocatori ricevuti devono appartenere alla squadra avversaria."}

    out_roles = sorted(fast_tuples[i][0] for i in out_ids)
    in_roles = sorted(fast_tuples[i][0] for i in in_ids)
    if out_roles != in_roles:
        out_r_str = "+".join(player_meta[i]["ruolo"] for i in out_ids)
        in_r_str = "+".join(player_meta[i]["ruolo"] for i in in_ids)
        return {
            "valido": False,
            "errore": f"Quote ruoli Classic non preservate: cedi ({out_r_str}) ma ricevi ({in_r_str}).",
        }

    u_buckets = _roster_indices_to_buckets(user_ids, fast_tuples)
    o_buckets = _roster_indices_to_buckets(opp_ids, fast_tuples)

    u_base = evaluate_roster_strength_fast(u_buckets, modificatore_difesa=use_mod)
    o_base = evaluate_roster_strength_fast(o_buckets, modificatore_difesa=use_mod)
    u_xi_before = _compute_best11_score(u_base[3], u_base[2], fast_tuples)
    o_xi_before = _compute_best11_score(o_base[3], o_base[2], fast_tuples)

    u_after_b = _swap_buckets(u_buckets, out_ids, in_ids, fast_tuples)
    o_after_b = _swap_buckets(o_buckets, in_ids, out_ids, fast_tuples)

    u_after = evaluate_roster_strength_fast(u_after_b, modificatore_difesa=use_mod)
    o_after = evaluate_roster_strength_fast(o_after_b, modificatore_difesa=use_mod)
    u_xi_after = _compute_best11_score(u_after[3], u_after[2], fast_tuples)
    o_xi_after = _compute_best11_score(o_after[3], o_after[2], fast_tuples)

    delta_u = u_after[0] - u_base[0]
    delta_o = o_after[0] - o_base[0]
    delta_xi_u = u_xi_after - u_xi_before
    delta_xi_o = o_xi_after - o_xi_before

    u_before_names = [player_meta[i]["nome"] for i in _flatten_starter_ids(u_base[3])]
    u_after_names = [player_meta[i]["nome"] for i in _flatten_starter_ids(u_after[3])]
    xi_in_user = [n for n in u_after_names if n not in u_before_names]
    xi_out_user = [n for n in u_before_names if n not in u_after_names]

    o_before_names = [player_meta[i]["nome"] for i in _flatten_starter_ids(o_base[3])]
    o_after_names = [player_meta[i]["nome"] for i in _flatten_starter_ids(o_after[3])]
    xi_in_opp = [n for n in o_after_names if n not in o_before_names]
    xi_out_opp = [n for n in o_before_names if n not in o_after_names]

    # Valore percepito, valore slot e conguaglio crediti
    credit_perc_opp, credit_slot_opp = _credit_to_value_equivalents(credit_delta_int, max_pca)
    v_out = sum(fast_tuples[i][4] for i in out_ids)
    v_in = sum(fast_tuples[i][4] for i in in_ids)
    eq = ((v_out + credit_perc_opp) - v_in) / max(v_in, 1e-6)

    slot_out = sum(float(player_meta[i]["slot_value"]) for i in out_ids)
    slot_in = sum(float(player_meta[i]["slot_value"]) for i in in_ids)
    slot_eq = ((slot_out + credit_slot_opp) - slot_in) / max(slot_in, 1.0)

    anchor_gap = abs(
        max(float(player_meta[i]["Overall"]) for i in in_ids)
        - max(float(player_meta[i]["Overall"]) for i in out_ids)
    )
    anchor_gap_ok = True if len(out_ids) == 1 else (anchor_gap <= float(max_anchor_gap))

    sos_edge = float(
        np.mean([player_meta[i]["sos_mult_6g"] for i in in_ids])
        - np.mean([player_meta[i]["sos_mult_6g"] for i in out_ids])
    )

    rose = roster_data.get("rose", {})
    weak_map = _compute_league_weak_departments(
        rose,
        lambda sq: _resolve_ids(extract_team_player_names(roster_data, sq)),
        player_meta,
        fast_tuples,
    )
    opp_weak_upgrade = _is_weak_dept_upgrade_for_opp(
        weak_map.get(avversario, set()), out_ids, in_ids, fast_tuples
    )

    acc = compute_acceptability_index(delta_o, eq, slot_equity_ratio=slot_eq)
    rationale = _build_trade_rationale(
        delta_xi_user=delta_xi_u,
        delta_xi_opp=delta_xi_o,
        xi_in_user=xi_in_user,
        xi_out_user=xi_out_user,
        sos_edge=sos_edge,
        credit_delta=credit_delta_int,
        opp_weak_dept_upgrade=opp_weak_upgrade,
    )

    return {
        "valido": True,
        "errore": None,
        "tipo": f"{len(out_ids)}x{len(in_ids)}",
        "avversario": avversario,
        "ceduti": [player_meta[i] for i in out_ids],
        "ricevuti": [player_meta[i] for i in in_ids],
        "credit_delta": credit_delta_int,
        "Delta_V_reale_utente": round(delta_u, 3),
        "Delta_V_reale_avversario": round(delta_o, 3),
        "delta_xi_user": round(delta_xi_u, 3),
        "delta_xi_opp": round(delta_xi_o, 3),
        "xi_in_user": xi_in_user,
        "xi_out_user": xi_out_user,
        "xi_in_opp": xi_in_opp,
        "xi_out_opp": xi_out_opp,
        "sos_edge": round(sos_edge, 4),
        "slot_value_out": round(slot_out, 2),
        "slot_value_in": round(slot_in, 2),
        "slot_value_delta": round((slot_in - slot_out) - credit_slot_opp, 2),
        "anchor_gap": round(anchor_gap, 2),
        "anchor_gap_ok": bool(anchor_gap_ok),
        "opp_weak_dept_upgrade": bool(opp_weak_upgrade),
        "Delta_V_percepito_pct": round(eq * 100.0, 1),
        "Indice_Accettabilita": acc,
        "rationale": rationale,
        "titolari_utente_prima": _format_lineup_snapshot(*u_base, player_meta, xi_score=u_xi_before),
        "titolari_utente_dopo": _format_lineup_snapshot(*u_after, player_meta, xi_score=u_xi_after),
        "titolari_avversario_prima": _format_lineup_snapshot(*o_base, player_meta, xi_score=o_xi_before),
        "titolari_avversario_dopo": _format_lineup_snapshot(*o_after, player_meta, xi_score=o_xi_after),
    }


def simulate_manual_trade(
    listone_df: pd.DataFrame,
    roster_data: dict[str, Any],
    squadra_utente: str,
    avversario: str,
    ceduti_names: Sequence[str],
    ricevuti_names: Sequence[str],
    modificatore_difesa: bool | None = None,
    credit_delta: int = 0,
    calendario_df: pd.DataFrame | None = None,
    calendario_path: Path | str | None = None,
    max_anchor_gap: float = DEFAULT_MAX_ANCHOR_GAP,
) -> dict[str, Any]:
    """Alias retrocompatibile di `evaluate_trade` per il simulatore manuale."""
    return evaluate_trade(
        listone_df=listone_df,
        roster_data=roster_data,
        squadra_utente=squadra_utente,
        avversario=avversario,
        ceduti_names=ceduti_names,
        ricevuti_names=ricevuti_names,
        modificatore_difesa=modificatore_difesa,
        credit_delta=credit_delta,
        calendario_df=calendario_df,
        calendario_path=calendario_path,
        max_anchor_gap=max_anchor_gap,
    )


def _solve_credit_delta(
    v_out: float,
    v_in: float,
    min_eq: float,
    max_eq: float,
    max_pca: float,
    allow_credits: bool,
    max_credit_offer: int,
    user_rem_credits: int,
    opp_rem_credits: int,
) -> tuple[int, float] | None:
    """Determina il conguaglio crediti ottimale (0 se già equilibrato) e l'equità risultante."""
    if v_in <= 1e-6:
        return None
    eq_zero = (v_out - v_in) / v_in
    if min_eq <= eq_zero <= max_eq:
        return 0, eq_zero
    if not allow_credits or max_credit_offer <= 0:
        return None

    scale = max(float(max_pca), 50.0)
    perc_per_credit = (100.0 * 0.75) / scale  # punti percepiti per 1 credito

    if eq_zero < min_eq:
        # Utente deve pagare crediti all'avversario (credit_delta < 0)
        max_pay = min(int(max_credit_offer), int(user_rem_credits))
        if max_pay <= 0:
            return None
        target_eq = min(max_eq, max(min_eq + 0.02, 0.02))
        needed_perc = (target_eq * v_in) - (v_out - v_in)
        raw_cr = math.ceil((needed_perc / max(perc_per_credit, 1e-6)) / 5.0) * 5
        pay = min(max_pay, max(5, int(raw_cr)))
        c_perc, _ = _credit_to_value_equivalents(-pay, max_pca)
        eq_adj = ((v_out + c_perc) - v_in) / v_in
        if min_eq <= eq_adj <= max_eq:
            return -pay, eq_adj
        # Prova il massimo disponibile se il target era sopra il cap
        c_perc_max, _ = _credit_to_value_equivalents(-max_pay, max_pca)
        eq_max = ((v_out + c_perc_max) - v_in) / v_in
        if min_eq <= eq_max <= max_eq:
            return -max_pay, eq_max
        return None

    # eq_zero > max_eq: l'utente cede di più in percepito -> chiede crediti all'avversario (credit_delta > 0)
    max_recv = min(int(max_credit_offer), int(opp_rem_credits))
    if max_recv <= 0:
        return None
    target_eq = max(min_eq, min(max_eq - 0.02, 0.05))
    excess_perc = (v_out - v_in) - (target_eq * v_in)
    raw_cr = math.ceil((excess_perc / max(perc_per_credit, 1e-6)) / 5.0) * 5
    recv = min(max_recv, max(5, int(raw_cr)))
    c_perc, _ = _credit_to_value_equivalents(recv, max_pca)
    eq_adj = ((v_out + c_perc) - v_in) / v_in
    if min_eq <= eq_adj <= max_eq:
        return recv, eq_adj
    return None


def find_acceptable_trades(
    listone_df: pd.DataFrame,
    roster_data: dict[str, Any] | None = None,
    roster_path: Path | str = DEFAULT_ROSTER_JSON_PATH,
    squadra_utente: str | None = None,
    avversario_filter: str | None = None,
    modificatore_difesa: bool | None = None,
    trade_types: Sequence[Literal["1x1", "2x2"]] = ("1x1", "2x2"),
    min_delta_user: float = DEFAULT_MIN_DELTA_USER,
    min_delta_opp: float = DEFAULT_MIN_DELTA_OPP,
    min_perceived_equity: float = DEFAULT_MIN_PERCEIVED_EQUITY,
    max_perceived_equity: float = DEFAULT_MAX_PERCEIVED_EQUITY,
    top_n: int = 15,
    deduplicate_filler_2x2: bool = True,
    exclude_long_term_injured: bool = True,
    min_pv: int = DEFAULT_MIN_PV,
    min_p_voto: float = DEFAULT_MIN_P_VOTO,
    max_anchor_gap: float = DEFAULT_MAX_ANCHOR_GAP,
    allow_credits: bool = False,
    max_credit_offer: int = 30,
    target_roles: Sequence[str] | None = None,
    calendario_df: pd.DataFrame | None = None,
    calendario_path: Path | str | None = None,
    excluded_out_players: set[str] | list[str] | Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Trova gli scambi `1x1` e `2x2` accettabili a impatto strutturale per `squadra_utente`.

    Preserva rigorosamente le quote ruolo Classic (`3P, 8D, 8C, 6A`), applica SoS a 6 giornate,
    stabilizzazione campione (`min_pv`, `min_p_voto`), protezione Top Player (`max_anchor_gap`),
    conguaglio crediti opzionale e controllo Best-11 reale per entrambe le squadre.
    """
    league = roster_data if roster_data is not None else load_roster_file(roster_path)
    rose: dict[str, Any] = league.get("rose", {})
    user_team = squadra_utente or league.get("squadra_utente")
    if not user_team or user_team not in rose:
        raise KeyError(f"Squadra utente '{user_team}' non trovata nella lega.")

    use_mod = (
        bool(league.get("modificatore_difesa", True))
        if modificatore_difesa is None
        else bool(modificatore_difesa)
    )

    player_meta, fast_tuples, exact_lookup, lower_lookup, max_pca = _build_player_index(
        listone_df,
        calendario_df=calendario_df,
        calendario_path=calendario_path,
    )

    def _resolve_team_ids(team_name: str) -> list[int]:
        names = extract_team_player_names(league, team_name)
        ids: list[int] = []
        seen: set[int] = set()
        for nm in names:
            idx = exact_lookup.get(nm)
            if idx is None:
                idx = lower_lookup.get(nm.lower())
            if idx is not None and idx not in seen:
                ids.append(idx)
                seen.add(idx)
        return ids

    target_role_indices: set[int] | None = (
        {ROLE_TO_IDX[r.strip().upper()] for r in target_roles if r.strip().upper() in ROLE_TO_IDX}
        if target_roles
        else None
    )

    excluded_out_ids: set[int] = set()
    if excluded_out_players:
        for nm in excluded_out_players:
            key = str(nm).strip()
            if not key:
                continue
            idx = exact_lookup.get(key)
            if idx is None:
                idx = lower_lookup.get(key.lower())
            if idx is not None:
                excluded_out_ids.add(idx)

    user_ids = _resolve_team_ids(user_team)
    user_tradeable_ids = [uid for uid in user_ids if uid not in excluded_out_ids]
    user_rem_credits = compute_team_remaining_credits(league, user_team)
    user_buckets = _roster_indices_to_buckets(user_ids, fast_tuples)
    user_base_v, user_base_mod, user_base_bonus, user_base_starters = evaluate_roster_strength_fast(
        user_buckets, modificatore_difesa=use_mod
    )
    user_xi_before = _compute_best11_score(user_base_starters, user_base_bonus, fast_tuples)
    user_before_names = [player_meta[i]["nome"] for i in _flatten_starter_ids(user_base_starters)]
    user_before_snap = _format_lineup_snapshot(
        user_base_v, user_base_mod, user_base_bonus, user_base_starters, player_meta, xi_score=user_xi_before
    )

    weak_depts_map = _compute_league_weak_departments(rose, _resolve_team_ids, player_meta, fast_tuples)

    user_by_role: dict[int, list[int]] = {r: [] for r in range(4)}
    for uid in user_tradeable_ids:
        r_idx = fast_tuples[uid][0]
        if 0 <= r_idx <= 3:
            user_by_role[r_idx].append(uid)

    user_pairs_by_sig: dict[tuple[int, int], list[tuple[int, int, float, float]]] = {}
    if "2x2" in trade_types:
        for u1, u2 in itertools.combinations(user_tradeable_ids, 2):
            r1, r2 = fast_tuples[u1][0], fast_tuples[u2][0]
            if r1 < 0 or r2 < 0:
                continue
            if target_role_indices is not None and (r1 not in target_role_indices and r2 not in target_role_indices):
                continue
            sig = (r1, r2) if r1 <= r2 else (r2, r1)
            v_out = fast_tuples[u1][4] + fast_tuples[u2][4]
            max_ov_out = max(float(player_meta[u1]["Overall"]), float(player_meta[u2]["Overall"]))
            user_pairs_by_sig.setdefault(sig, []).append((u1, u2, v_out, max_ov_out))

    raw_candidates: list[dict[str, Any]] = []
    valid_1x1_lookup: dict[tuple[str, int, int], tuple[float, float]] = {}

    low_factor = 1.0 / (1.0 + max_perceived_equity)
    high_factor = 1.0 / max(1.0 + min_perceived_equity, 1e-6)
    max_pay_perc = (
        _credit_to_value_equivalents(-min(max_credit_offer, user_rem_credits), max_pca)[0]
        if allow_credits
        else 0.0
    )

    def _is_eligible_incoming(pid: int) -> bool:
        m = player_meta[pid]
        if exclude_long_term_injured and m["giornate_stop"] >= LONG_TERM_STOP_THRESHOLD:
            return False
        if m["PV"] < min_pv:
            return False
        if m["p_voto_auto"] < min_p_voto:
            return False
        return True

    for opp_team in rose.keys():
        if opp_team == user_team:
            continue
        if avversario_filter and opp_team != avversario_filter:
            continue
        opp_ids = _resolve_team_ids(opp_team)
        if len(opp_ids) < 11:
            continue

        opp_rem_credits = compute_team_remaining_credits(league, opp_team)
        max_recv_perc = (
            abs(_credit_to_value_equivalents(min(max_credit_offer, opp_rem_credits), max_pca)[0])
            if allow_credits
            else 0.0
        )

        opp_buckets = _roster_indices_to_buckets(opp_ids, fast_tuples)
        opp_base_v, opp_base_mod, opp_base_bonus, opp_base_starters = evaluate_roster_strength_fast(
            opp_buckets, modificatore_difesa=use_mod
        )
        opp_xi_before = _compute_best11_score(opp_base_starters, opp_base_bonus, fast_tuples)
        opp_before_names = [player_meta[i]["nome"] for i in _flatten_starter_ids(opp_base_starters)]
        opp_before_snap = _format_lineup_snapshot(
            opp_base_v, opp_base_mod, opp_base_bonus, opp_base_starters, player_meta, xi_score=opp_xi_before
        )
        opp_weak_roles = weak_depts_map.get(opp_team, set())

        # --- SCAMBI 1x1 (stesso ruolo) ---
        if "1x1" in trade_types:
            opp_by_role: dict[int, list[int]] = {r: [] for r in range(4)}
            for oid in opp_ids:
                if not _is_eligible_incoming(oid):
                    continue
                r_idx = fast_tuples[oid][0]
                if 0 <= r_idx <= 3:
                    if target_role_indices is not None and r_idx not in target_role_indices:
                        continue
                    opp_by_role[r_idx].append(oid)

            for r_idx in range(4):
                u_role_list = user_by_role[r_idx]
                o_role_list = opp_by_role[r_idx]
                for uid in u_role_list:
                    v_out = fast_tuples[uid][4]
                    for oid in o_role_list:
                        if uid == oid:
                            continue
                        v_in = fast_tuples[oid][4]
                        solved = _solve_credit_delta(
                            v_out=v_out,
                            v_in=v_in,
                            min_eq=min_perceived_equity,
                            max_eq=max_perceived_equity,
                            max_pca=max_pca,
                            allow_credits=allow_credits,
                            max_credit_offer=max_credit_offer,
                            user_rem_credits=user_rem_credits,
                            opp_rem_credits=opp_rem_credits,
                        )
                        if solved is None:
                            continue
                        c_delta, eq = solved

                        u_new_b = _swap_buckets(user_buckets, (uid,), (oid,), fast_tuples)
                        u_new_v, u_new_mod, u_new_bonus, u_new_st = evaluate_roster_strength_fast(
                            u_new_b, modificatore_difesa=use_mod
                        )
                        delta_u = u_new_v - user_base_v
                        if delta_u < min_delta_user:
                            continue
                        u_xi_after = _compute_best11_score(u_new_st, u_new_bonus, fast_tuples)
                        delta_xi_u = u_xi_after - user_xi_before
                        if delta_xi_u <= 0.0:
                            continue

                        o_new_b = _swap_buckets(opp_buckets, (oid,), (uid,), fast_tuples)
                        o_new_v, o_new_mod, o_new_bonus, o_new_st = evaluate_roster_strength_fast(
                            o_new_b, modificatore_difesa=use_mod
                        )
                        delta_o = o_new_v - opp_base_v
                        if delta_o < min_delta_opp:
                            continue
                        o_xi_after = _compute_best11_score(o_new_st, o_new_bonus, fast_tuples)
                        delta_xi_o = o_xi_after - opp_xi_before
                        opp_weak_up = _is_weak_dept_upgrade_for_opp(opp_weak_roles, (uid,), (oid,), fast_tuples)
                        if delta_xi_o < DEFAULT_MIN_XI_OPP and not opp_weak_up:
                            continue

                        _, c_slot_opp = _credit_to_value_equivalents(c_delta, max_pca)
                        slot_out = float(player_meta[uid]["slot_value"])
                        slot_in = float(player_meta[oid]["slot_value"])
                        slot_eq = ((slot_out + c_slot_opp) - slot_in) / max(slot_in, 1.0)

                        valid_1x1_lookup[(opp_team, uid, oid)] = (delta_u, delta_o)
                        acc = compute_acceptability_index(delta_o, eq, slot_equity_ratio=slot_eq)
                        rank_score = delta_xi_u * (0.50 + 0.50 * (acc / 100.0))

                        raw_candidates.append(
                            {
                                "tipo": "1x1",
                                "avversario": opp_team,
                                "out_ids": (uid,),
                                "in_ids": (oid,),
                                "credit_delta": c_delta,
                                "Delta_V_reale_utente": round(delta_u, 3),
                                "Delta_V_reale_avversario": round(delta_o, 3),
                                "delta_xi_user": round(delta_xi_u, 3),
                                "delta_xi_opp": round(delta_xi_o, 3),
                                "opp_weak_dept_upgrade": opp_weak_up,
                                "slot_value_out": round(slot_out, 2),
                                "slot_value_in": round(slot_in, 2),
                                "slot_value_delta": round((slot_in - slot_out) - c_slot_opp, 2),
                                "anchor_gap": round(abs(player_meta[oid]["Overall"] - player_meta[uid]["Overall"]), 2),
                                "anchor_gap_ok": True,
                                "Delta_V_percepito_pct": round(eq * 100.0, 1),
                                "Indice_Accettabilita": acc,
                                "_rank_score": rank_score,
                                "_user_before": user_before_snap,
                                "_user_before_names": user_before_names,
                                "_user_after_raw": (u_new_v, u_new_mod, u_new_bonus, u_new_st, u_xi_after),
                                "_opp_before": opp_before_snap,
                                "_opp_before_names": opp_before_names,
                                "_opp_after_raw": (o_new_v, o_new_mod, o_new_bonus, o_new_st, o_xi_after),
                            }
                        )

        # --- SCAMBI 2x2 (stesso multiset di ruoli) con pre-filtro bisect + max_anchor_gap ---
        if "2x2" in trade_types:
            opp_eligible_2x2 = [oid for oid in opp_ids if _is_eligible_incoming(oid)]
            opp_pairs_by_sig: dict[tuple[int, int], list[tuple[float, int, int, float]]] = {}
            for o1, o2 in itertools.combinations(opp_eligible_2x2, 2):
                r1, r2 = fast_tuples[o1][0], fast_tuples[o2][0]
                if r1 < 0 or r2 < 0:
                    continue
                if target_role_indices is not None and (r1 not in target_role_indices and r2 not in target_role_indices):
                    continue
                sig = (r1, r2) if r1 <= r2 else (r2, r1)
                v_in = fast_tuples[o1][4] + fast_tuples[o2][4]
                if v_in > 1e-6:
                    max_ov_in = max(float(player_meta[o1]["Overall"]), float(player_meta[o2]["Overall"]))
                    opp_pairs_by_sig.setdefault(sig, []).append((v_in, o1, o2, max_ov_in))

            opp_keys_by_sig: dict[tuple[int, int], list[float]] = {}
            for sig, pair_list in opp_pairs_by_sig.items():
                pair_list.sort(key=lambda item: item[0])
                opp_keys_by_sig[sig] = [item[0] for item in pair_list]

            for sig, u_pairs in user_pairs_by_sig.items():
                o_pairs = opp_pairs_by_sig.get(sig)
                if not o_pairs:
                    continue
                o_keys = opp_keys_by_sig[sig]

                for u1, u2, v_out, max_ov_out in u_pairs:
                    if v_out <= 1e-6:
                        continue
                    v_in_min = max(0.0, (v_out - max_recv_perc)) * low_factor
                    v_in_max = (v_out + max_pay_perc) * high_factor
                    lo = bisect.bisect_left(o_keys, v_in_min)
                    hi = bisect.bisect_right(o_keys, v_in_max)
                    if lo >= hi:
                        continue

                    slot_out_pair = float(player_meta[u1]["slot_value"]) + float(player_meta[u2]["slot_value"])

                    for pos in range(lo, hi):
                        v_in, o1, o2, max_ov_in = o_pairs[pos]
                        if u1 == o1 or u1 == o2 or u2 == o1 or u2 == o2:
                            continue

                        # Top Player Protection: vieta "2 medi <-> 1 top + 1 riserva"
                        anchor_gap = abs(max_ov_in - max_ov_out)
                        if anchor_gap > float(max_anchor_gap):
                            continue

                        solved = _solve_credit_delta(
                            v_out=v_out,
                            v_in=v_in,
                            min_eq=min_perceived_equity,
                            max_eq=max_perceived_equity,
                            max_pca=max_pca,
                            allow_credits=allow_credits,
                            max_credit_offer=max_credit_offer,
                            user_rem_credits=user_rem_credits,
                            opp_rem_credits=opp_rem_credits,
                        )
                        if solved is None:
                            continue
                        c_delta, eq = solved

                        u_new_b = _swap_buckets(user_buckets, (u1, u2), (o1, o2), fast_tuples)
                        u_new_v, u_new_mod, u_new_bonus, u_new_st = evaluate_roster_strength_fast(
                            u_new_b, modificatore_difesa=use_mod
                        )
                        delta_u = u_new_v - user_base_v
                        if delta_u < min_delta_user:
                            continue
                        u_xi_after = _compute_best11_score(u_new_st, u_new_bonus, fast_tuples)
                        delta_xi_u = u_xi_after - user_xi_before
                        if delta_xi_u <= 0.0:
                            continue

                        o_new_b = _swap_buckets(opp_buckets, (o1, o2), (u1, u2), fast_tuples)
                        o_new_v, o_new_mod, o_new_bonus, o_new_st = evaluate_roster_strength_fast(
                            o_new_b, modificatore_difesa=use_mod
                        )
                        delta_o = o_new_v - opp_base_v
                        if delta_o < min_delta_opp:
                            continue
                        o_xi_after = _compute_best11_score(o_new_st, o_new_bonus, fast_tuples)
                        delta_xi_o = o_xi_after - opp_xi_before
                        opp_weak_up = _is_weak_dept_upgrade_for_opp(
                            opp_weak_roles, (u1, u2), (o1, o2), fast_tuples
                        )
                        if delta_xi_o < DEFAULT_MIN_XI_OPP and not opp_weak_up:
                            continue

                        if deduplicate_filler_2x2 and valid_1x1_lookup:
                            is_filler = False
                            for ua, oa in ((u1, o1), (u1, o2), (u2, o1), (u2, o2)):
                                sub = valid_1x1_lookup.get((opp_team, ua, oa))
                                if sub is not None:
                                    sub_du, sub_do = sub
                                    if abs(delta_u - sub_du) < 0.05 and abs(delta_o - sub_do) < 0.05:
                                        is_filler = True
                                        break
                            if is_filler:
                                continue

                        _, c_slot_opp = _credit_to_value_equivalents(c_delta, max_pca)
                        slot_in_pair = float(player_meta[o1]["slot_value"]) + float(player_meta[o2]["slot_value"])
                        slot_eq = ((slot_out_pair + c_slot_opp) - slot_in_pair) / max(slot_in_pair, 1.0)

                        acc = compute_acceptability_index(delta_o, eq, slot_equity_ratio=slot_eq)
                        rank_score = delta_xi_u * (0.50 + 0.50 * (acc / 100.0))

                        raw_candidates.append(
                            {
                                "tipo": "2x2",
                                "avversario": opp_team,
                                "out_ids": (u1, u2),
                                "in_ids": (o1, o2),
                                "credit_delta": c_delta,
                                "Delta_V_reale_utente": round(delta_u, 3),
                                "Delta_V_reale_avversario": round(delta_o, 3),
                                "delta_xi_user": round(delta_xi_u, 3),
                                "delta_xi_opp": round(delta_xi_o, 3),
                                "opp_weak_dept_upgrade": opp_weak_up,
                                "slot_value_out": round(slot_out_pair, 2),
                                "slot_value_in": round(slot_in_pair, 2),
                                "slot_value_delta": round((slot_in_pair - slot_out_pair) - c_slot_opp, 2),
                                "anchor_gap": round(anchor_gap, 2),
                                "anchor_gap_ok": True,
                                "Delta_V_percepito_pct": round(eq * 100.0, 1),
                                "Indice_Accettabilita": acc,
                                "_rank_score": rank_score,
                                "_user_before": user_before_snap,
                                "_user_before_names": user_before_names,
                                "_user_after_raw": (u_new_v, u_new_mod, u_new_bonus, u_new_st, u_xi_after),
                                "_opp_before": opp_before_snap,
                                "_opp_before_names": opp_before_names,
                                "_opp_after_raw": (o_new_v, o_new_mod, o_new_bonus, o_new_st, o_xi_after),
                            }
                        )

    raw_candidates.sort(
        key=lambda c: (c["_rank_score"], c["delta_xi_user"], c["Indice_Accettabilita"]),
        reverse=True,
    )

    results: list[dict[str, Any]] = []
    for cand in raw_candidates[:top_n]:
        u_v, u_mod, u_bon, u_st, u_xi_a = cand["_user_after_raw"]
        o_v, o_mod, o_bon, o_st, o_xi_a = cand["_opp_after_raw"]
        u_after = _format_lineup_snapshot(u_v, u_mod, u_bon, u_st, player_meta, xi_score=u_xi_a)
        o_after = _format_lineup_snapshot(o_v, o_mod, o_bon, o_st, player_meta, xi_score=o_xi_a)

        u_after_names = [t["nome"] for t in u_after["titolari"]]
        xi_in_user = [n for n in u_after_names if n not in cand["_user_before_names"]]
        xi_out_user = [n for n in cand["_user_before_names"] if n not in u_after_names]

        o_after_names = [t["nome"] for t in o_after["titolari"]]
        xi_in_opp = [n for n in o_after_names if n not in cand["_opp_before_names"]]
        xi_out_opp = [n for n in cand["_opp_before_names"] if n not in o_after_names]

        sos_edge = round(
            float(
                np.mean([player_meta[i]["sos_mult_6g"] for i in cand["in_ids"]])
                - np.mean([player_meta[i]["sos_mult_6g"] for i in cand["out_ids"]])
            ),
            4,
        )
        rationale = _build_trade_rationale(
            delta_xi_user=cand["delta_xi_user"],
            delta_xi_opp=cand["delta_xi_opp"],
            xi_in_user=xi_in_user,
            xi_out_user=xi_out_user,
            sos_edge=sos_edge,
            credit_delta=cand["credit_delta"],
            opp_weak_dept_upgrade=cand["opp_weak_dept_upgrade"],
        )

        results.append(
            {
                "tipo": cand["tipo"],
                "avversario": cand["avversario"],
                "ceduti": [player_meta[i] for i in cand["out_ids"]],
                "ricevuti": [player_meta[i] for i in cand["in_ids"]],
                "credit_delta": cand["credit_delta"],
                "Delta_V_reale_utente": cand["Delta_V_reale_utente"],
                "Delta_V_reale_avversario": cand["Delta_V_reale_avversario"],
                "delta_xi_user": cand["delta_xi_user"],
                "delta_xi_opp": cand["delta_xi_opp"],
                "xi_in_user": xi_in_user,
                "xi_out_user": xi_out_user,
                "xi_in_opp": xi_in_opp,
                "xi_out_opp": xi_out_opp,
                "sos_edge": sos_edge,
                "slot_value_out": cand["slot_value_out"],
                "slot_value_in": cand["slot_value_in"],
                "slot_value_delta": cand["slot_value_delta"],
                "anchor_gap": cand["anchor_gap"],
                "anchor_gap_ok": cand["anchor_gap_ok"],
                "opp_weak_dept_upgrade": cand["opp_weak_dept_upgrade"],
                "Delta_V_percepito_pct": cand["Delta_V_percepito_pct"],
                "Indice_Accettabilita": cand["Indice_Accettabilita"],
                "rationale": rationale,
                "titolari_utente_prima": cand["_user_before"],
                "titolari_utente_dopo": u_after,
                "titolari_avversario_prima": cand["_opp_before"],
                "titolari_avversario_dopo": o_after,
            }
        )

    return results


def suggest_counter_offers(
    user_team: str,
    target_player_name: str,
    master_df: pd.DataFrame,
    rosters_dict: dict[str, Any],
    allow_credits: bool = True,
    max_credit_offer: int = 30,
    modificatore_difesa: bool | None = None,
    calendario_df: pd.DataFrame | None = None,
    calendario_path: Path | str | None = None,
    max_anchor_gap: float = DEFAULT_MAX_ANCHOR_GAP,
    min_pv: int = DEFAULT_MIN_PV,
    min_p_voto: float = DEFAULT_MIN_P_VOTO,
    exclude_long_term_injured: bool = True,
    top_n: int = 5,
    excluded_out_players: set[str] | list[str] | Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Suggerisce le migliori controproposte equilibrate `1x1` e `2x2` (con crediti opzionali).

    Funziona in entrambe le direzioni:
      - Se `target_player_name` è in una rosa avversaria: propone i migliori pacchetti per **acquistarlo**.
      - Se `target_player_name` è nella rosa di `user_team`: propone i migliori pacchetti per **cederlo**.
    """
    rose: dict[str, Any] = rosters_dict.get("rose", {})
    if user_team not in rose:
        raise KeyError(f"Squadra utente '{user_team}' non trovata nella lega.")

    use_mod = (
        bool(rosters_dict.get("modificatore_difesa", True))
        if modificatore_difesa is None
        else bool(modificatore_difesa)
    )
    player_meta, fast_tuples, exact_lookup, lower_lookup, max_pca = _build_player_index(
        master_df,
        calendario_df=calendario_df,
        calendario_path=calendario_path,
    )

    target_key = str(target_player_name).strip()
    target_id = exact_lookup.get(target_key)
    if target_id is None:
        target_id = lower_lookup.get(target_key.lower())
    if target_id is None:
        return []

    def _resolve_team_ids(team_name: str) -> list[int]:
        names = extract_team_player_names(rosters_dict, team_name)
        ids: list[int] = []
        seen: set[int] = set()
        for nm in names:
            idx = exact_lookup.get(nm)
            if idx is None:
                idx = lower_lookup.get(nm.lower())
            if idx is not None and idx not in seen:
                ids.append(idx)
                seen.add(idx)
        return ids

    excluded_out_ids: set[int] = set()
    if excluded_out_players:
        for nm in excluded_out_players:
            key = str(nm).strip()
            if not key:
                continue
            idx = exact_lookup.get(key)
            if idx is None:
                idx = lower_lookup.get(key.lower())
            if idx is not None:
                excluded_out_ids.add(idx)

    user_ids = _resolve_team_ids(user_team)
    user_tradeable_ids = [uid for uid in user_ids if uid not in excluded_out_ids]
    owner_team: str | None = None
    team_ids_cache: dict[str, list[int]] = {user_team: user_ids}
    if target_id in user_ids:
        owner_team = user_team
    else:
        for sq in rose.keys():
            if sq == user_team:
                continue
            sq_ids = _resolve_team_ids(sq)
            team_ids_cache[sq] = sq_ids
            if target_id in sq_ids:
                owner_team = sq
                break

    if owner_team is None:
        return []

    mode_acquire = owner_team != user_team
    if not mode_acquire and target_id in excluded_out_ids:
        return []
    opp_teams_to_scan = [owner_team] if mode_acquire else [sq for sq in rose.keys() if sq != user_team]
    for sq in opp_teams_to_scan:
        if sq not in team_ids_cache:
            team_ids_cache[sq] = _resolve_team_ids(sq)

    user_rem_credits = compute_team_remaining_credits(rosters_dict, user_team)
    user_buckets = _roster_indices_to_buckets(user_ids, fast_tuples)
    user_base_v, user_base_mod, user_base_bonus, user_base_starters = evaluate_roster_strength_fast(
        user_buckets, modificatore_difesa=use_mod
    )
    user_xi_before = _compute_best11_score(user_base_starters, user_base_bonus, fast_tuples)
    user_before_names = [player_meta[i]["nome"] for i in _flatten_starter_ids(user_base_starters)]
    user_before_snap = _format_lineup_snapshot(
        user_base_v, user_base_mod, user_base_bonus, user_base_starters, player_meta, xi_score=user_xi_before
    )

    weak_depts_map = _compute_league_weak_departments(rose, _resolve_team_ids, player_meta, fast_tuples)
    target_role = fast_tuples[target_id][0]

    def _is_eligible_incoming(pid: int, is_explicit_target: bool = False) -> bool:
        if is_explicit_target:
            return True
        m = player_meta[pid]
        if exclude_long_term_injured and m["giornate_stop"] >= LONG_TERM_STOP_THRESHOLD:
            return False
        if m["PV"] < min_pv:
            return False
        if m["p_voto_auto"] < min_p_voto:
            return False
        return True

    raw_candidates: list[dict[str, Any]] = []
    min_eq = DEFAULT_MIN_PERCEIVED_EQUITY
    max_eq = DEFAULT_MAX_PERCEIVED_EQUITY

    for opp_team in opp_teams_to_scan:
        opp_ids = team_ids_cache[opp_team]
        if len(opp_ids) < 11:
            continue
        opp_rem_credits = compute_team_remaining_credits(rosters_dict, opp_team)
        opp_buckets = _roster_indices_to_buckets(opp_ids, fast_tuples)
        opp_base_v, opp_base_mod, opp_base_bonus, opp_base_starters = evaluate_roster_strength_fast(
            opp_buckets, modificatore_difesa=use_mod
        )
        opp_xi_before = _compute_best11_score(opp_base_starters, opp_base_bonus, fast_tuples)
        opp_before_names = [player_meta[i]["nome"] for i in _flatten_starter_ids(opp_base_starters)]
        opp_before_snap = _format_lineup_snapshot(
            opp_base_v, opp_base_mod, opp_base_bonus, opp_base_starters, player_meta, xi_score=opp_xi_before
        )
        opp_weak_roles = weak_depts_map.get(opp_team, set())

        # Costruisce coppie candidate (out_ids, in_ids) per 1x1 e 2x2
        candidate_swaps: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

        if mode_acquire:
            # 1x1: cedi un tuo giocatore stesso ruolo per target_id
            for uid in user_tradeable_ids:
                if fast_tuples[uid][0] == target_role and uid != target_id:
                    candidate_swaps.append(((uid,), (target_id,)))
            # 2x2: (target_id + opp_second) <-> (u1 + u2) stesso multiset ruoli
            opp_seconds = [oid for oid in opp_ids if oid != target_id and _is_eligible_incoming(oid)]
            opp_sec_by_role: dict[int, list[int]] = {r: [] for r in range(4)}
            for oid in opp_seconds:
                r_o = fast_tuples[oid][0]
                if 0 <= r_o <= 3:
                    opp_sec_by_role[r_o].append(oid)

            for u1, u2 in itertools.combinations(user_tradeable_ids, 2):
                r1, r2 = fast_tuples[u1][0], fast_tuples[u2][0]
                if r1 == target_role:
                    other_role = r2
                elif r2 == target_role:
                    other_role = r1
                else:
                    continue
                for o2 in opp_sec_by_role.get(other_role, []):
                    candidate_swaps.append(((u1, u2), (target_id, o2)))
        else:
            # Utente vuole cedere target_id
            opp_elig = [oid for oid in opp_ids if _is_eligible_incoming(oid)]
            for oid in opp_elig:
                if fast_tuples[oid][0] == target_role and oid != target_id:
                    candidate_swaps.append(((target_id,), (oid,)))

            opp_by_role: dict[int, list[int]] = {r: [] for r in range(4)}
            for oid in opp_elig:
                r_o = fast_tuples[oid][0]
                if 0 <= r_o <= 3:
                    opp_by_role[r_o].append(oid)

            for u2 in user_tradeable_ids:
                if u2 == target_id:
                    continue
                r2 = fast_tuples[u2][0]
                if r2 < 0:
                    continue
                if r2 == target_role:
                    for o1, o2 in itertools.combinations(opp_by_role[target_role], 2):
                        candidate_swaps.append(((target_id, u2), (o1, o2)))
                else:
                    for o1 in opp_by_role[target_role]:
                        for o2 in opp_by_role[r2]:
                            candidate_swaps.append(((target_id, u2), (o1, o2)))

        for out_ids, in_ids in candidate_swaps:
            if len(out_ids) == 2:
                max_ov_out = max(float(player_meta[i]["Overall"]) for i in out_ids)
                max_ov_in = max(float(player_meta[i]["Overall"]) for i in in_ids)
                anchor_gap = abs(max_ov_in - max_ov_out)
                if anchor_gap > float(max_anchor_gap):
                    continue
            else:
                anchor_gap = abs(float(player_meta[in_ids[0]]["Overall"]) - float(player_meta[out_ids[0]]["Overall"]))

            v_out = sum(fast_tuples[i][4] for i in out_ids)
            v_in = sum(fast_tuples[i][4] for i in in_ids)
            solved = _solve_credit_delta(
                v_out=v_out,
                v_in=v_in,
                min_eq=min_eq,
                max_eq=max_eq,
                max_pca=max_pca,
                allow_credits=allow_credits,
                max_credit_offer=max_credit_offer,
                user_rem_credits=user_rem_credits,
                opp_rem_credits=opp_rem_credits,
            )
            if solved is None:
                continue
            c_delta, eq = solved

            u_new_b = _swap_buckets(user_buckets, out_ids, in_ids, fast_tuples)
            u_new_v, u_new_mod, u_new_bonus, u_new_st = evaluate_roster_strength_fast(
                u_new_b, modificatore_difesa=use_mod
            )
            u_xi_after = _compute_best11_score(u_new_st, u_new_bonus, fast_tuples)
            delta_xi_u = u_xi_after - user_xi_before
            delta_u = u_new_v - user_base_v
            if delta_xi_u <= 0.0:
                continue

            o_new_b = _swap_buckets(opp_buckets, in_ids, out_ids, fast_tuples)
            o_new_v, o_new_mod, o_new_bonus, o_new_st = evaluate_roster_strength_fast(
                o_new_b, modificatore_difesa=use_mod
            )
            o_xi_after = _compute_best11_score(o_new_st, o_new_bonus, fast_tuples)
            delta_xi_o = o_xi_after - opp_xi_before
            delta_o = o_new_v - opp_base_v
            opp_weak_up = _is_weak_dept_upgrade_for_opp(opp_weak_roles, out_ids, in_ids, fast_tuples)
            if delta_xi_o < DEFAULT_MIN_XI_OPP and not opp_weak_up:
                continue

            _, c_slot_opp = _credit_to_value_equivalents(c_delta, max_pca)
            slot_out = sum(float(player_meta[i]["slot_value"]) for i in out_ids)
            slot_in = sum(float(player_meta[i]["slot_value"]) for i in in_ids)
            slot_eq = ((slot_out + c_slot_opp) - slot_in) / max(slot_in, 1.0)

            acc = compute_acceptability_index(delta_o, eq, slot_equity_ratio=slot_eq)
            # Bilancia probabilità di accettazione e guadagno reale Best-11 (leggera preferenza a 1x1 puliti e meno cash)
            cash_tie_pen = 0.002 * abs(c_delta)
            rank_score = (0.55 * (acc / 100.0) + 0.45 * min(1.0, delta_xi_u / 1.5)) - cash_tie_pen

            raw_candidates.append(
                {
                    "tipo": f"{len(out_ids)}x{len(in_ids)}",
                    "avversario": opp_team,
                    "out_ids": out_ids,
                    "in_ids": in_ids,
                    "credit_delta": c_delta,
                    "Delta_V_reale_utente": round(delta_u, 3),
                    "Delta_V_reale_avversario": round(delta_o, 3),
                    "delta_xi_user": round(delta_xi_u, 3),
                    "delta_xi_opp": round(delta_xi_o, 3),
                    "opp_weak_dept_upgrade": opp_weak_up,
                    "slot_value_out": round(slot_out, 2),
                    "slot_value_in": round(slot_in, 2),
                    "slot_value_delta": round((slot_in - slot_out) - c_slot_opp, 2),
                    "anchor_gap": round(anchor_gap, 2),
                    "anchor_gap_ok": True,
                    "Delta_V_percepito_pct": round(eq * 100.0, 1),
                    "Indice_Accettabilita": acc,
                    "_rank_score": rank_score,
                    "_user_before": user_before_snap,
                    "_user_before_names": user_before_names,
                    "_user_after_raw": (u_new_v, u_new_mod, u_new_bonus, u_new_st, u_xi_after),
                    "_opp_before": opp_before_snap,
                    "_opp_before_names": opp_before_names,
                    "_opp_after_raw": (o_new_v, o_new_mod, o_new_bonus, o_new_st, o_xi_after),
                }
            )

    raw_candidates.sort(
        key=lambda c: (c["_rank_score"], c["Indice_Accettabilita"], c["delta_xi_user"]),
        reverse=True,
    )

    # Diversifica i risultati evitando duplicati con la stessa identica coppia giocatori
    results: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, tuple[int, ...], tuple[int, ...]]] = set()
    for cand in raw_candidates:
        dedup_key = (cand["avversario"], tuple(sorted(cand["out_ids"])), tuple(sorted(cand["in_ids"])))
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        u_v, u_mod, u_bon, u_st, u_xi_a = cand["_user_after_raw"]
        o_v, o_mod, o_bon, o_st, o_xi_a = cand["_opp_after_raw"]
        u_after = _format_lineup_snapshot(u_v, u_mod, u_bon, u_st, player_meta, xi_score=u_xi_a)
        o_after = _format_lineup_snapshot(o_v, o_mod, o_bon, o_st, player_meta, xi_score=o_xi_a)

        u_after_names = [t["nome"] for t in u_after["titolari"]]
        xi_in_user = [n for n in u_after_names if n not in cand["_user_before_names"]]
        xi_out_user = [n for n in cand["_user_before_names"] if n not in u_after_names]

        o_after_names = [t["nome"] for t in o_after["titolari"]]
        xi_in_opp = [n for n in o_after_names if n not in cand["_opp_before_names"]]
        xi_out_opp = [n for n in cand["_opp_before_names"] if n not in o_after_names]

        sos_edge = round(
            float(
                np.mean([player_meta[i]["sos_mult_6g"] for i in cand["in_ids"]])
                - np.mean([player_meta[i]["sos_mult_6g"] for i in cand["out_ids"]])
            ),
            4,
        )
        rationale = _build_trade_rationale(
            delta_xi_user=cand["delta_xi_user"],
            delta_xi_opp=cand["delta_xi_opp"],
            xi_in_user=xi_in_user,
            xi_out_user=xi_out_user,
            sos_edge=sos_edge,
            credit_delta=cand["credit_delta"],
            opp_weak_dept_upgrade=cand["opp_weak_dept_upgrade"],
        )

        results.append(
            {
                "tipo": cand["tipo"],
                "avversario": cand["avversario"],
                "ceduti": [player_meta[i] for i in cand["out_ids"]],
                "ricevuti": [player_meta[i] for i in cand["in_ids"]],
                "credit_delta": cand["credit_delta"],
                "Delta_V_reale_utente": cand["Delta_V_reale_utente"],
                "Delta_V_reale_avversario": cand["Delta_V_reale_avversario"],
                "delta_xi_user": cand["delta_xi_user"],
                "delta_xi_opp": cand["delta_xi_opp"],
                "xi_in_user": xi_in_user,
                "xi_out_user": xi_out_user,
                "xi_in_opp": xi_in_opp,
                "xi_out_opp": xi_out_opp,
                "sos_edge": sos_edge,
                "slot_value_out": cand["slot_value_out"],
                "slot_value_in": cand["slot_value_in"],
                "slot_value_delta": cand["slot_value_delta"],
                "anchor_gap": cand["anchor_gap"],
                "anchor_gap_ok": cand["anchor_gap_ok"],
                "opp_weak_dept_upgrade": cand["opp_weak_dept_upgrade"],
                "Delta_V_percepito_pct": cand["Delta_V_percepito_pct"],
                "Indice_Accettabilita": cand["Indice_Accettabilita"],
                "rationale": rationale,
                "titolari_utente_prima": cand["_user_before"],
                "titolari_utente_dopo": u_after,
                "titolari_avversario_prima": cand["_opp_before"],
                "titolari_avversario_dopo": o_after,
            }
        )
        if len(results) >= top_n:
            break

    return results
