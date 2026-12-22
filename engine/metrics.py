"""Motore statistico — Metriche Listone per Serie A Quant Engine (Classic)."""

from __future__ import annotations

import logging
import re
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from engine.ingestion import (
    CLASSIC_ROLES,
    DATA_RAW_DIR,
    _EXTRA_ASCII_MAP,
    _normalize_team,
    _normalize_text,
    _parse_fantacalcio_name,
    _score_name_match,
    normalize_player_name_key,
    reconstruct_listone_stats_from_voti,
)
from engine.injuries import (
    DEFAULT_INFORTUNI_PATH,
    DIFFIDATI_YELLOW_COUNTS,
    LONG_TERM_STOP_THRESHOLD,
    STATO_DISPONIBILE,
    STATO_IN_DUBBIO,
    STATO_SQUALIFICATO,
    STATO_STAGIONE_FINITA,
    detect_disciplinary_suspensions,
    is_definitely_unavailable,
    load_injuries,
    merge_injuries_with_manual,
    normalize_injury_status,
)
from engine.penalties import (
    DEFAULT_RIGORISTI_PATH,
    compute_penalty_adjustments,
    resolve_penalty_takers,
)
from engine.probabili import (
    DEFAULT_LINEUP_SIGNALS_PATH,
    DEFAULT_MANUAL_LINEUP_SIGNALS_JSON,
    XI_UNKNOWN,
    classify_titolarita_tag,
    compute_p_start_auto,
    compute_smart_probabili,
    load_manual_lineup_signals_json,
)

logger = logging.getLogger(__name__)

N_TOT: int = 38
ROLE_ORDER: tuple[str, ...] = ("P", "D", "C", "A")
ROSTER_SLOTS_CLASSIC: dict[str, int] = {"P": 3, "D": 8, "C": 8, "A": 6}
ROLE_BUDGET_SHARE: dict[str, float] = {"P": 0.08, "D": 0.16, "C": 0.28, "A": 0.48}
SEASON_DECAY_WEIGHTS: tuple[float, ...] = (0.50, 0.30, 0.20)
HIST_PRIOR_WEIGHT: float = 8.0
EMA_ALPHA: float = 0.35
FORMA_PV_PRIOR: float = 3.0
OVERALL_REL_MIN_SHARE: float = 0.65
FIA_SHRINKAGE_K: float = 60.0
FIA_CLIP_LIMIT: float = 0.35
VOR_EXPONENT: float = 1.35

DEFAULT_COACHES_MAP_PATH: Path = DATA_RAW_DIR / "coaches_map.csv"
DEFAULT_ASTE_PMA_PATH: Path = DATA_RAW_DIR / "aste_pma.csv"

COACH_SURNAME_PREFIXES: frozenset[str] = frozenset(
    {
        "di",
        "de",
        "da",
        "del",
        "della",
        "dello",
        "degli",
        "dei",
        "van",
        "von",
        "der",
        "den",
        "la",
        "lo",
        "le",
        "san",
        "santa",
    }
)
DEFAULT_COACH_HOMONYMS: frozenset[str] = frozenset({"inzaghi"})

# Prior di sicurezza nel caso estremo di ruolo privo di giocatori attivi
FALLBACK_ROLE_MV: dict[str, float] = {"P": 6.10, "D": 5.95, "C": 6.00, "A": 6.05}
FALLBACK_ROLE_FM: dict[str, float] = {"P": 4.95, "D": 6.00, "C": 6.35, "A": 6.80}

# Prior di deviazione standard per ruolo (Empirical Bayes volatility shrinkage)
PRIOR_SIGMA_FM: dict[str, float] = {"P": 1.15, "D": 0.95, "C": 1.35, "A": 1.90}
PRIOR_SIGMA_MV: dict[str, float] = {"P": 0.45, "D": 0.55, "C": 0.55, "A": 0.60}
VOLATILITY_PRIOR_K: float = 5.0


def _standardize_base_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalizza i nomi colonna base del listone (PV, MV, FM, Id) senza mai sollevare KeyError."""
    out = df.copy()
    rename_map: dict[str, str] = {}
    if "Pv" in out.columns and "PV" not in out.columns:
        rename_map["Pv"] = "PV"
    if "Mv" in out.columns and "MV" not in out.columns:
        rename_map["Mv"] = "MV"
    if "Fm" in out.columns and "FM" not in out.columns:
        rename_map["Fm"] = "FM"
    if rename_map:
        out = out.rename(columns=rename_map)

    out["R"] = out["R"].astype(str).str.strip().str.upper()
    out = out[out["R"].isin(CLASSIC_ROLES)].copy()
    if "PV" not in out.columns:
        out["PV"] = 0
    if "MV" not in out.columns:
        out["MV"] = 0.0
    if "FM" not in out.columns:
        out["FM"] = 0.0
    out["PV"] = pd.to_numeric(out["PV"], errors="coerce").fillna(0).astype(int)
    out["MV"] = pd.to_numeric(out["MV"], errors="coerce").fillna(0.0).astype(float)
    out["FM"] = pd.to_numeric(out["FM"], errors="coerce").fillna(0.0).astype(float)
    out = out.reset_index(drop=True)
    if "Id" not in out.columns:
        out["Id"] = np.arange(900_001, 900_001 + len(out), dtype=int)
    else:
        fallback_ids = pd.Series(np.arange(900_001, 900_001 + len(out), dtype=int), index=out.index)
        out["Id"] = pd.to_numeric(out["Id"], errors="coerce").fillna(fallback_ids).astype(int)
    if "listone_source" not in out.columns:
        out["listone_source"] = "fantacalcio"
    return out


def detect_current_matchday(
    listone_df: pd.DataFrame,
    voti_giornate_df: pd.DataFrame | None = None,
) -> int:
    """Rileva la giornata corrente giocata `G` (clampata in [1, 38])."""
    candidates: list[int] = []
    if voti_giornate_df is not None and not voti_giornate_df.empty and "G" in voti_giornate_df.columns:
        max_g = pd.to_numeric(voti_giornate_df["G"], errors="coerce").max()
        if pd.notna(max_g) and max_g > 0:
            candidates.append(int(max_g))

    pv_col = "PV" if "PV" in listone_df.columns else "Pv"
    if pv_col in listone_df.columns and not listone_df.empty:
        max_pv = pd.to_numeric(listone_df[pv_col], errors="coerce").max()
        if pd.notna(max_pv) and max_pv > 0:
            candidates.append(int(max_pv))

    g = max(candidates) if candidates else 1
    return int(np.clip(g, 1, N_TOT))


def compute_availability_columns(
    df: pd.DataFrame,
    current_g: int,
) -> pd.DataFrame:
    """Calcola `giornate_giocate`, `pv_ratio` ([0, 1]) e `titolarita_pct` (0..100).

    Usa colonne esplicite di partenze da titolare (`starts` / `titolare_count`) se presenti;
    altrimenti combina `p_start_auto_base` / `p_start_auto` (ancorata a `pv_ratio`) e,
    se disponibile, la quota minuti giocati (`time / (G * 75)`).
    """
    n = len(df)
    g = int(np.clip(current_g, 1, N_TOT))
    if n == 0:
        return pd.DataFrame(
            {
                "giornate_giocate": pd.Series(dtype=int, index=df.index),
                "pv_ratio": pd.Series(dtype=float, index=df.index),
                "titolarita_pct": pd.Series(dtype=float, index=df.index),
            },
            index=df.index,
        )

    pv_col = "PV" if "PV" in df.columns else ("Pv" if "Pv" in df.columns else None)
    if pv_col is not None:
        pv_arr = pd.to_numeric(df[pv_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    else:
        pv_arr = np.zeros(n, dtype=float)

    g_float = float(g)
    pv_ratio = np.clip(pv_arr / g_float, 0.0, 1.0)

    explicit_starts: np.ndarray | None = None
    for cand in ("starts", "titolare_count"):
        if cand in df.columns:
            explicit_starts = pd.to_numeric(df[cand], errors="coerce").to_numpy(dtype=float)
            break

    def _opt_array(col_name: str) -> np.ndarray:
        if col_name in df.columns:
            return pd.to_numeric(df[col_name], errors="coerce").to_numpy(dtype=float)
        return np.full(n, np.nan, dtype=float)

    ps_base = _opt_array("p_start_auto_base")
    ps_curr = _opt_array("p_start_auto")
    pv_auto_base = _opt_array("p_voto_auto_base")
    pv_auto_curr = _opt_array("p_voto_auto")
    time_arr = _opt_array("time")

    tit_frac = np.zeros(n, dtype=float)
    for i in range(n):
        if explicit_starts is not None and np.isfinite(explicit_starts[i]) and explicit_starts[i] >= 0.0:
            tit_frac[i] = float(np.clip(explicit_starts[i] / g_float, 0.0, 1.0))
            continue

        if pv_arr[i] <= 0.0:
            tit_frac[i] = 0.0
            continue

        ratio_i = float(pv_ratio[i])
        if np.isfinite(ps_base[i]) and ps_base[i] >= 0.0:
            p_start_src = float(np.clip(ps_base[i], 0.0, 1.0))
        elif np.isfinite(ps_curr[i]) and ps_curr[i] >= 0.0:
            p_start_src = float(np.clip(ps_curr[i], 0.0, 1.0))
        elif np.isfinite(pv_auto_base[i]) and pv_auto_base[i] >= 0.0:
            pvb = float(np.clip(pv_auto_base[i], 0.0, 1.0))
            p_start_src = pvb * (0.85 if pvb >= 0.75 else 0.65)
        elif np.isfinite(pv_auto_curr[i]) and pv_auto_curr[i] >= 0.0:
            pvc = float(np.clip(pv_auto_curr[i], 0.0, 1.0))
            p_start_src = pvc * (0.85 if pvc >= 0.75 else 0.65)
        else:
            p_start_src = ratio_i * (0.85 if ratio_i >= 0.75 else 0.65)

        p_start_capped = min(p_start_src, ratio_i)
        if np.isfinite(time_arr[i]) and time_arr[i] >= 0.0:
            min_share = float(np.clip(time_arr[i] / (g_float * 75.0), 0.0, 1.0))
            tit_frac[i] = float(np.clip(0.60 * min(min_share, ratio_i) + 0.40 * p_start_capped, 0.0, 1.0))
        else:
            tit_frac[i] = float(np.clip(p_start_capped, 0.0, 1.0))

    return pd.DataFrame(
        {
            "giornate_giocate": np.full(n, g, dtype=int),
            "pv_ratio": np.round(pv_ratio, 4),
            "titolarita_pct": np.round(tit_frac * 100.0, 1),
        },
        index=df.index,
    )


def _compute_role_priors(df: pd.DataFrame) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """Calcola media MV, media FM e bonus medio (FM - MV) per ruolo sui giocatori attivi."""
    role_mv: dict[str, float] = {}
    role_fm: dict[str, float] = {}
    role_bonus: dict[str, float] = {}

    for role in ROLE_ORDER:
        sub = df[df["R"] == role]
        active = sub[sub["PV"] >= 2]
        if len(active) < 3:
            active = sub[sub["PV"] > 0]

        if not active.empty:
            weights = active["PV"].to_numpy(dtype=float)
            mv_mean = float(np.average(active["MV"].to_numpy(dtype=float), weights=weights))
            fm_mean = float(np.average(active["FM"].to_numpy(dtype=float), weights=weights))
        else:
            mv_mean = FALLBACK_ROLE_MV[role]
            fm_mean = FALLBACK_ROLE_FM[role]

        role_mv[role] = mv_mean
        role_fm[role] = fm_mean
        role_bonus[role] = fm_mean - mv_mean

    return role_mv, role_fm, role_bonus


def compute_historical_metrics(
    listone_df: pd.DataFrame,
    storico_df: pd.DataFrame | None,
    role_mv_prior: dict[str, float],
    role_fm_prior: dict[str, float],
) -> pd.DataFrame:
    """Calcola `hMV`, `hFM`, `hist_pv_rate`, `hist_rp_rate`, `has_history` per ogni giocatore.

    Usa peso decrescente per stagione (anno -1: 0.50, anno -2: 0.30, anno -3: 0.20)
    ponderato sui `PV` di ciascuna stagione. Fallback sul prior di ruolo per esordienti.
    """
    n = len(listone_df)
    hmv = np.array([role_mv_prior[r] for r in listone_df["R"]], dtype=float)
    hfm = np.array([role_fm_prior[r] for r in listone_df["R"]], dtype=float)
    hist_pv_rate = np.full(n, np.nan, dtype=float)
    hist_rp_rate = np.zeros(n, dtype=float)
    has_history = np.zeros(n, dtype=bool)

    if storico_df is None or storico_df.empty:
        return pd.DataFrame(
            {
                "hMV": hmv,
                "hFM": hfm,
                "hist_pv_rate": hist_pv_rate,
                "hist_rp_rate": hist_rp_rate,
                "has_history": has_history,
            },
            index=listone_df.index,
        )

    hist = _standardize_base_columns(storico_df)
    if "Anno" not in hist.columns:
        return pd.DataFrame(
            {
                "hMV": hmv,
                "hFM": hfm,
                "hist_pv_rate": hist_pv_rate,
                "hist_rp_rate": hist_rp_rate,
                "has_history": has_history,
            },
            index=listone_df.index,
        )

    years_desc = sorted(hist["Anno"].dropna().astype(int).unique(), reverse=True)
    year_weight_map: dict[int, float] = {}
    for idx, yr in enumerate(years_desc):
        year_weight_map[yr] = (
            SEASON_DECAY_WEIGHTS[idx] if idx < len(SEASON_DECAY_WEIGHTS) else 0.10
        )

    hist["season_w"] = hist["Anno"].astype(int).map(year_weight_map).astype(float)
    hist["Rp_num"] = pd.to_numeric(hist["Rp"], errors="coerce").fillna(0.0) if "Rp" in hist.columns else 0.0

    # Aggregazione per Id (chiave primaria stabile), Nome esatto e chiave normalizzata
    by_id: dict[int, list[dict[str, Any]]] = {}
    by_name: dict[str, list[dict[str, Any]]] = {}
    by_norm_name: dict[str, list[dict[str, Any]]] = {}
    for row in hist[["Id", "Nome", "PV", "MV", "FM", "Rp_num", "season_w"]].to_dict(orient="records"):
        by_id.setdefault(int(row["Id"]), []).append(row)
        raw_nm = str(row["Nome"]).strip().lower()
        by_name.setdefault(raw_nm, []).append(row)
        norm_nm = normalize_player_name_key(raw_nm)
        if norm_nm:
            by_norm_name.setdefault(norm_nm, []).append(row)

    for idx, row in enumerate(listone_df[["Id", "Nome", "R"]].to_dict(orient="records")):
        pid = int(row["Id"])
        pname = str(row["Nome"]).strip().lower()
        pnorm = normalize_player_name_key(pname)
        records = by_id.get(pid) or by_name.get(pname) or (by_norm_name.get(pnorm) if pnorm else None)
        if not records:
            continue

        # Presenze storiche (anche eventuali stagioni a PV == 0 se presente nel listone)
        pv_rate_num = 0.0
        pv_rate_den = 0.0
        mv_num = 0.0
        fm_num = 0.0
        rp_num = 0.0
        stat_den = 0.0

        for rec in records:
            sw = float(rec["season_w"])
            pv = int(rec["PV"])
            pv_rate_num += sw * min(pv, N_TOT) / float(N_TOT)
            pv_rate_den += sw
            if pv > 0:
                w = sw * float(pv)
                mv_num += w * float(rec["MV"])
                fm_num += w * float(rec["FM"])
                rp_num += sw * float(rec["Rp_num"])
                stat_den += w

        if pv_rate_den > 0:
            hist_pv_rate[idx] = pv_rate_num / pv_rate_den
        if stat_den > 0:
            role_r = str(row["R"])
            raw_hmv = mv_num / stat_den
            raw_hfm = fm_num / stat_den
            # Shrinkage verso il prior di ruolo per evitare outlier da 1-2 presenze storiche
            w_hist = stat_den / (stat_den + HIST_PRIOR_WEIGHT)
            hmv[idx] = w_hist * raw_hmv + (1.0 - w_hist) * role_mv_prior[role_r]
            hfm[idx] = w_hist * raw_hfm + (1.0 - w_hist) * role_fm_prior[role_r]
            # Rigori parati attesi per partita (bonus +3 * Rp / PV)
            total_weighted_pv = sum(float(r["season_w"]) * int(r["PV"]) for r in records if int(r["PV"]) > 0)
            hist_rp_rate[idx] = (rp_num / total_weighted_pv) if total_weighted_pv > 0 else 0.0
            has_history[idx] = True

    return pd.DataFrame(
        {
            "hMV": hmv,
            "hFM": hfm,
            "hist_pv_rate": hist_pv_rate,
            "hist_rp_rate": hist_rp_rate,
            "has_history": has_history,
        },
        index=listone_df.index,
    )


def _ema_last(values: np.ndarray, alpha: float = EMA_ALPHA) -> float:
    """Calcola l'ultimo valore della EMA (ordine cronologico crescente)."""
    ema = float(values[0])
    for v in values[1:]:
        ema = alpha * float(v) + (1.0 - alpha) * ema
    return ema


def compute_forma_and_trend(
    listone_df: pd.DataFrame,
    voti_giornate_df: pd.DataFrame | None,
    hmv_hfm_df: pd.DataFrame,
    role_fm_prior: dict[str, float],
) -> pd.DataFrame:
    """Calcola `Forma_grezza`, `Forma` (0-100 intra-ruolo) e `Trend`.

    - `Forma_grezza`: EMA (alpha=0.35) dei Fantavoti delle ultime 5 partite a voto.
      Fallback su `FM` se `PV > 0`, oppure su `hFM`/prior ruolo se `PV == 0`.
    - `Forma`: normalizzazione intra-ruolo su scala 0-100 usando z-score sui giocatori attivi.
    - `Trend`: `FM_ultime_5 - FM`, impostato a `0.0` se `PV < 3` o assenza di voti recenti.
    """
    n = len(listone_df)
    forma_grezza = np.zeros(n, dtype=float)
    trend = np.zeros(n, dtype=float)
    has_recent = np.zeros(n, dtype=bool)

    recent_by_id: dict[int, np.ndarray] = {}
    recent_by_name: dict[str, np.ndarray] = {}
    recent_by_norm_name: dict[str, np.ndarray] = {}

    if voti_giornate_df is not None and not voti_giornate_df.empty:
        valid = voti_giornate_df.copy()
        if "ha_voto" in valid.columns:
            valid = valid[valid["ha_voto"].astype(bool)]
        valid = valid[valid["Fantavoto"].notna()].sort_values("G")

        for pid, grp in valid.groupby("Id"):
            vals = grp["Fantavoto"].to_numpy(dtype=float)[-5:]
            if len(vals) > 0:
                recent_by_id[int(pid)] = vals
        for pname, grp in valid.groupby(valid["Nome"].astype(str).str.strip().str.lower()):
            vals = grp["Fantavoto"].to_numpy(dtype=float)[-5:]
            if len(vals) > 0:
                recent_by_name[str(pname)] = vals
        for pnorm, grp in valid.groupby(valid["Nome"].astype(str).map(normalize_player_name_key)):
            if not pnorm:
                continue
            vals = grp["Fantavoto"].to_numpy(dtype=float)[-5:]
            if len(vals) > 0:
                recent_by_norm_name[str(pnorm)] = vals

    hfm_vals = hmv_hfm_df["hFM"].to_numpy(dtype=float)

    for idx, row in enumerate(listone_df[["Id", "Nome", "R", "PV", "FM"]].to_dict(orient="records")):
        pid = int(row["Id"])
        pname = str(row["Nome"]).strip().lower()
        pnorm = normalize_player_name_key(pname)
        role = str(row["R"])
        pv = int(row["PV"])
        fm = float(row["FM"])

        vals = recent_by_id.get(pid)
        if vals is None:
            vals = recent_by_name.get(pname)
        if vals is None and pnorm:
            vals = recent_by_norm_name.get(pnorm)

        if vals is not None and len(vals) > 0:
            raw_forma = _ema_last(vals, alpha=EMA_ALPHA)
            has_recent[idx] = True
            if pv > 0:
                w_forma = float(pv) / (float(pv) + FORMA_PV_PRIOR)
                forma_grezza[idx] = w_forma * raw_forma + (1.0 - w_forma) * role_fm_prior[role]
            else:
                forma_grezza[idx] = raw_forma
            if pv >= 3:
                trend[idx] = float(np.mean(vals) - fm)
            else:
                trend[idx] = 0.0
        else:
            if pv > 0:
                w_forma = float(pv) / (float(pv) + FORMA_PV_PRIOR)
                forma_grezza[idx] = w_forma * fm + (1.0 - w_forma) * role_fm_prior[role]
            else:
                forma_grezza[idx] = float(hfm_vals[idx]) if not np.isnan(hfm_vals[idx]) else role_fm_prior[role]
            trend[idx] = 0.0

    # Normalizzazione intra-ruolo su scala 0-100 calcolata sui giocatori attivi
    forma_norm = np.full(n, 50.0, dtype=float)
    pv_arr = listone_df["PV"].to_numpy(dtype=int)
    roles_arr = listone_df["R"].to_numpy(dtype=str)

    for role in ROLE_ORDER:
        role_mask = roles_arr == role
        if not np.any(role_mask):
            continue
        ref_mask = role_mask & (pv_arr >= 2) & has_recent
        if np.sum(ref_mask) < 5:
            ref_mask = role_mask & (pv_arr >= 2)
        if np.sum(ref_mask) < 3:
            ref_mask = role_mask

        ref_vals = forma_grezza[ref_mask]
        mu = float(np.mean(ref_vals))
        sigma = float(np.std(ref_vals, ddof=0))
        if sigma < 1e-9:
            forma_norm[role_mask] = 50.0
        else:
            z = np.clip((forma_grezza[role_mask] - mu) / sigma, -5.0, 5.0)
            forma_norm[role_mask] = np.clip(100.0 / (1.0 + np.exp(-0.9 * z)), 0.0, 100.0)

        # Giocatori con PV == 0 senza partite recenti non devono apparire "in forma"
        inactive_mask = role_mask & (pv_arr == 0) & (~has_recent)
        forma_norm[inactive_mask] = np.minimum(forma_norm[inactive_mask], 35.0)

    return pd.DataFrame(
        {
            "Forma_grezza": np.round(forma_grezza, 3),
            "Forma": np.round(forma_norm, 2),
            "Trend": np.round(trend, 3),
        },
        index=listone_df.index,
    )


def compute_volatility(
    listone_df: pd.DataFrame,
    voti_giornate_df: pd.DataFrame | None,
    prior_k: float = VOLATILITY_PRIOR_K,
) -> pd.DataFrame:
    """Stima la volatilità empirica `sigma_FM` e `sigma_MV` tramite Empirical Bayes shrinkage.

    Dai voti per giornata (`voti_giornate/*.xlsx`) calcola la deviazione standard campionaria
    (`ddof=1`) dei voti puri (`Voto`) e delle fantamedie (`Fantavoto`) sulle `n_i` partite a voto,
    poi applica:
        `sigma_i = sqrt((n_i * s_i^2 + k * prior_r^2) / (n_i + k))`
    con `k = 5.0`. Se `n_i < 2`, usa direttamente il prior di ruolo (`PRIOR_SIGMA_FM`, `PRIOR_SIGMA_MV`).
    """
    n = len(listone_df)
    roles = listone_df["R"].astype(str).str.strip().str.upper().to_numpy()
    sigma_fm = np.array([PRIOR_SIGMA_FM.get(r, 1.35) for r in roles], dtype=float)
    sigma_mv = np.array([PRIOR_SIGMA_MV.get(r, 0.55) for r in roles], dtype=float)

    if voti_giornate_df is None or voti_giornate_df.empty:
        return pd.DataFrame(
            {"sigma_FM": np.round(sigma_fm, 3), "sigma_MV": np.round(sigma_mv, 3)},
            index=listone_df.index,
        )

    valid = voti_giornate_df.copy()
    if "ha_voto" in valid.columns:
        valid = valid[valid["ha_voto"].astype(bool)]

    fm_by_id: dict[int, np.ndarray] = {}
    mv_by_id: dict[int, np.ndarray] = {}
    fm_by_name: dict[str, np.ndarray] = {}
    mv_by_name: dict[str, np.ndarray] = {}
    fm_by_norm_name: dict[str, np.ndarray] = {}
    mv_by_norm_name: dict[str, np.ndarray] = {}

    if "Id" in valid.columns:
        for pid, grp in valid.groupby("Id"):
            fv_vals = pd.to_numeric(grp["Fantavoto"], errors="coerce").dropna().to_numpy(dtype=float)
            mv_vals = pd.to_numeric(grp["Voto"], errors="coerce").dropna().to_numpy(dtype=float)
            if len(fv_vals) >= 2:
                fm_by_id[int(pid)] = fv_vals
            if len(mv_vals) >= 2:
                mv_by_id[int(pid)] = mv_vals

    if "Nome" in valid.columns:
        for pname, grp in valid.groupby(valid["Nome"].astype(str).str.strip().str.lower()):
            fv_vals = pd.to_numeric(grp["Fantavoto"], errors="coerce").dropna().to_numpy(dtype=float)
            mv_vals = pd.to_numeric(grp["Voto"], errors="coerce").dropna().to_numpy(dtype=float)
            if len(fv_vals) >= 2:
                fm_by_name[str(pname)] = fv_vals
            if len(mv_vals) >= 2:
                mv_by_name[str(pname)] = mv_vals
        for pnorm, grp in valid.groupby(valid["Nome"].astype(str).map(normalize_player_name_key)):
            if not pnorm:
                continue
            fv_vals = pd.to_numeric(grp["Fantavoto"], errors="coerce").dropna().to_numpy(dtype=float)
            mv_vals = pd.to_numeric(grp["Voto"], errors="coerce").dropna().to_numpy(dtype=float)
            if len(fv_vals) >= 2:
                fm_by_norm_name[str(pnorm)] = fv_vals
            if len(mv_vals) >= 2:
                mv_by_norm_name[str(pnorm)] = mv_vals

    has_id = "Id" in listone_df.columns
    for idx, row in enumerate(listone_df.to_dict(orient="records")):
        role = str(row.get("R", "")).strip().upper()
        prior_fm = PRIOR_SIGMA_FM.get(role, 1.35)
        prior_mv = PRIOR_SIGMA_MV.get(role, 0.55)

        pid = int(row["Id"]) if has_id and pd.notna(row.get("Id")) else None
        pname = str(row.get("Nome", "")).strip().lower()
        pnorm = normalize_player_name_key(pname)

        fv_vals = fm_by_id.get(pid) if pid is not None else None
        if fv_vals is None:
            fv_vals = fm_by_name.get(pname)
        if fv_vals is None and pnorm:
            fv_vals = fm_by_norm_name.get(pnorm)
        if fv_vals is not None and len(fv_vals) >= 2:
            n_i = float(len(fv_vals))
            s_sq = float(np.var(fv_vals, ddof=1))
            sigma_fm[idx] = float(np.sqrt((n_i * s_sq + prior_k * (prior_fm**2)) / (n_i + prior_k)))

        mv_vals = mv_by_id.get(pid) if pid is not None else None
        if mv_vals is None:
            mv_vals = mv_by_name.get(pname)
        if mv_vals is None and pnorm:
            mv_vals = mv_by_norm_name.get(pnorm)
        if mv_vals is not None and len(mv_vals) >= 2:
            n_i = float(len(mv_vals))
            s_sq = float(np.var(mv_vals, ddof=1))
            sigma_mv[idx] = float(np.sqrt((n_i * s_sq + prior_k * (prior_mv**2)) / (n_i + prior_k)))

    return pd.DataFrame(
        {
            "sigma_FM": np.round(sigma_fm, 3),
            "sigma_MV": np.round(sigma_mv, 3),
        },
        index=listone_df.index,
    )


def _parse_season_year(val: Any) -> float:
    """Estrae l'anno iniziale (es. '2025_26' -> 2025) da una stringa stagione o intero."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return float("nan")
    m = re.search(r"(\d{4})", str(val))
    return float(int(m.group(1))) if m else float("nan")


def _parse_coach_name_parts(name: str) -> tuple[str, str]:
    """Estrae `(cognome_canonico, iniziale_nome)` da un nome allenatore Fantacalcio o Wikipedia.

    Gestisce accenti/diacritici, apostrofi, prefissi nobiliari/composti (`di `, `de `,
    `d'`, `da `, `del `, `della `, `van `, `von `) e iniziali puntate (`Amorim R.`, `Inzaghi S.`).
    """
    if not name:
        return "", ""

    text = str(name).strip()
    text = text.replace("’", "'").replace("`", "'").replace("´", "'")
    text = text.translate(_EXTRA_ASCII_MAP)
    decomposed = unicodedata.normalize("NFKD", text)
    ascii_str = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    ascii_str = ascii_str.lower()
    # Normalizza spazi intorno ad apostrofo ('d\' aversa' -> 'd\'aversa') e trattini in spazi
    ascii_str = re.sub(r"\s*'\s*", "'", ascii_str)
    ascii_str = re.sub(r"[^a-z0-9'\.\s]", " ", ascii_str)
    ascii_str = re.sub(r"\s+", " ", ascii_str).strip()
    if not ascii_str:
        return "", ""

    tokens = ascii_str.split()
    if not tokens:
        return "", ""

    # Caso formato breve Fantacalcio con iniziale puntata in coda (es. 'amorim r.', 'inzaghi s.')
    dot_indices = [i for i, tok in enumerate(tokens) if "." in tok]
    if dot_indices and dot_indices[0] > 0:
        surname_tokens = [tok.replace(".", "") for tok in tokens[: dot_indices[0]] if tok.replace(".", "")]
        init_tokens = [p for tok in tokens[dot_indices[0] :] for p in tok.split(".") if p]
        first_initial = init_tokens[0][0] if init_tokens else ""
        # Normalizza eventuale 'd' separato come token singolo davanti al cognome
        if len(surname_tokens) >= 2 and surname_tokens[0] == "d'":
            surname = f"d'{surname_tokens[1]}"
        else:
            surname = " ".join(surname_tokens)
        return surname.strip(), first_initial

    clean_tokens = [tok.replace(".", "") for tok in tokens if tok.replace(".", "")]
    if not clean_tokens:
        return "", ""

    if len(clean_tokens) == 1:
        return clean_tokens[0], ""

    # Costruisce il cognome canonico partendo dall'ultimo token e includendo prefissi composti
    surname_parts = [clean_tokens[-1]]
    idx = len(clean_tokens) - 2
    while idx >= 0 and clean_tokens[idx] in COACH_SURNAME_PREFIXES:
        surname_parts.insert(0, clean_tokens[idx])
        idx -= 1

    surname = " ".join(surname_parts)
    # Normalizza 'd aversa' -> "d'aversa" se il prefisso era separato
    if idx < 0:
        first_initial = ""
    else:
        first_initial = clean_tokens[0][0]

    return surname.strip(), first_initial


def normalize_coach_name(
    name: str,
    homonym_surnames: frozenset[str] | set[str] = DEFAULT_COACH_HOMONYMS,
) -> str:
    """Normalizza il nome di un allenatore in una chiave canonica cross-fonte.

    Esempi:
      - 'Cesc Fàbregas' / 'Fabregas' -> 'fabregas'
      - 'Ivan Jurić' / 'Juric' -> 'juric'
      - 'Kosta Runjaić' / 'Runjaic' -> 'runjaic'
      - 'Gian Piero Gasperini' / 'GASPERINI' -> 'gasperini'
      - 'Eusebio Di Francesco' / 'DI FRANCESCO' -> 'di francesco'
      - "Roberto D'Aversa" / "D'AVERSA" -> "d'aversa"
      - 'Daniele De Rossi' / 'DE ROSSI' -> 'de rossi'
      - 'Simone Inzaghi' / 'Inzaghi S.' -> 'inzaghi s'
      - 'Filippo Inzaghi' / 'Inzaghi F.' -> 'inzaghi f'
    """
    surname, first_initial = _parse_coach_name_parts(name)
    if not surname:
        return ""
    if surname in homonym_surnames and first_initial:
        return f"{surname} {first_initial}"
    return surname


def _prepare_fia_context(
    storico_df: pd.DataFrame | None,
    coaches_map_path: Path | str = DEFAULT_COACHES_MAP_PATH,
) -> tuple[dict[str, str], dict[str, str], dict[tuple[str, str], float], dict[str, list[str]]]:
    """Carica `coaches_map.csv` + `storico_df` e calcola le tabelle FIA per `(coach_key, ruolo)`.

    Returns:
        (current_coach_keys_by_team, current_coach_raw_by_team, fia_lookup, matched_seasons_by_coach)
    """
    path = Path(coaches_map_path)
    if not path.exists() or storico_df is None or storico_df.empty:
        return {}, {}, {}, {}

    try:
        raw_text = path.read_text(encoding="utf-8-sig", errors="replace")
        first_line = raw_text.splitlines()[0] if raw_text.splitlines() else ""
        sep = ";" if first_line.count(";") > first_line.count(",") else ","
        coaches = pd.read_csv(path, sep=sep)
    except Exception as exc:
        logger.warning("Impossibile leggere %s (%s): imposto FIA=0.0", path, exc)
        return {}, {}, {}, {}

    if coaches.empty or "Squadra" not in coaches.columns or "Allenatore" not in coaches.columns:
        return {}, {}, {}, {}

    coaches = coaches.copy()
    coaches["Squadra_norm"] = coaches["Squadra"].astype(str).map(_normalize_team)
    coaches["Allenatore"] = coaches["Allenatore"].astype("object").fillna("").astype(str).str.strip()
    coaches = coaches[coaches["Allenatore"] != ""].copy()
    if coaches.empty:
        return {}, {}, {}, {}

    if "Anno" not in coaches.columns and "Stagione" in coaches.columns:
        coaches["Anno"] = coaches["Stagione"].map(_parse_season_year)
    elif "Anno" in coaches.columns:
        coaches["Anno"] = pd.to_numeric(coaches["Anno"], errors="coerce")

    # Rileva automaticamente eventuali omonimi con lo stesso cognome e iniziali diverse nel CSV
    surnames_to_initials: dict[str, set[str]] = {}
    for raw_coach in coaches["Allenatore"].unique():
        sn, init = _parse_coach_name_parts(str(raw_coach))
        if sn and init:
            surnames_to_initials.setdefault(sn, set()).add(init)
    homonyms = set(DEFAULT_COACH_HOMONYMS) | {
        sn for sn, inits in surnames_to_initials.items() if len(inits) > 1
    }
    coaches["coach_key"] = coaches["Allenatore"].map(
        lambda nm: normalize_coach_name(str(nm), homonym_surnames=homonyms)
    )
    coaches = coaches[coaches["coach_key"] != ""].copy()
    if coaches.empty:
        return {}, {}, {}, {}

    hist = _standardize_base_columns(storico_df)
    hist = hist[hist["PV"] > 0].copy()
    if hist.empty:
        return {}, {}, {}, {}

    hist["Squadra_norm"] = hist["Squadra"].astype(str).map(_normalize_team)

    has_years = "Anno" in coaches.columns and "Anno" in hist.columns and coaches["Anno"].notna().any()
    if has_years:
        coaches_valid = coaches.dropna(subset=["Anno"]).copy()
        coaches_valid["Anno"] = coaches_valid["Anno"].astype(int)
        hist = hist.dropna(subset=["Anno"]).copy()
        hist["Anno"] = pd.to_numeric(hist["Anno"], errors="coerce").astype(int)

        latest_coaches = (
            coaches_valid.sort_values("Anno")
            .drop_duplicates(subset=["Squadra_norm"], keep="last")
        )
        current_coach_keys = dict(zip(latest_coaches["Squadra_norm"], latest_coaches["coach_key"]))
        current_coach_raw = dict(zip(latest_coaches["Squadra_norm"], latest_coaches["Allenatore"]))

        hist_merged = hist.merge(
            coaches_valid[["Squadra_norm", "Anno", "coach_key"]].drop_duplicates(
                subset=["Squadra_norm", "Anno"], keep="last"
            ),
            on=["Squadra_norm", "Anno"],
            how="inner",
        )
    else:
        latest_coaches = coaches.drop_duplicates(subset=["Squadra_norm"], keep="last")
        current_coach_keys = dict(zip(latest_coaches["Squadra_norm"], latest_coaches["coach_key"]))
        current_coach_raw = dict(zip(latest_coaches["Squadra_norm"], latest_coaches["Allenatore"]))
        hist_merged = hist.merge(
            coaches[["Squadra_norm", "coach_key"]].drop_duplicates(subset=["Squadra_norm"]),
            on="Squadra_norm",
            how="inner",
        )

    if hist_merged.empty:
        return current_coach_keys, current_coach_raw, {}, {}

    # Differenziale FM rispetto alla media di campionato del ruolo (per stagione se disponibile)
    if has_years:
        season_role_means: dict[tuple[int, str], float] = {}
        for (yr, role), grp in hist.groupby(["Anno", "R"]):
            season_role_means[(int(yr), str(role))] = float(np.average(grp["FM"], weights=grp["PV"]))
        hist_merged["role_mean"] = [
            season_role_means[(int(yr), str(r))]
            for yr, r in zip(hist_merged["Anno"], hist_merged["R"])
        ]
    else:
        role_means: dict[str, float] = {}
        for role, grp in hist.groupby("R"):
            role_means[str(role)] = float(np.average(grp["FM"], weights=grp["PV"]))
        hist_merged["role_mean"] = hist_merged["R"].map(role_means)

    hist_merged["excess_fm"] = hist_merged["FM"] - hist_merged["role_mean"]

    fia_lookup: dict[tuple[str, str], float] = {}
    for (coach_key, role), grp in hist_merged.groupby(["coach_key", "R"]):
        n_obs = float(grp["PV"].sum())
        mean_diff = float(np.average(grp["excess_fm"], weights=grp["PV"]))
        shrink = n_obs / (n_obs + FIA_SHRINKAGE_K)
        clipped = float(np.clip(mean_diff * shrink, -FIA_CLIP_LIMIT, FIA_CLIP_LIMIT))
        fia_lookup[(str(coach_key), str(role))] = clipped

    matched_seasons: dict[str, list[str]] = {}
    if "Stagione" in hist_merged.columns:
        for coach_key, grp in hist_merged.groupby("coach_key"):
            pairs = sorted(
                {
                    f"{str(st)} ({str(sq)})"
                    for st, sq in zip(grp["Stagione"], grp["Squadra"])
                }
            )
            matched_seasons[str(coach_key)] = pairs
    elif has_years:
        for coach_key, grp in hist_merged.groupby("coach_key"):
            matched_seasons[str(coach_key)] = sorted({str(int(y)) for y in grp["Anno"].unique()})

    return current_coach_keys, current_coach_raw, fia_lookup, matched_seasons


def compute_fia_summary(
    listone_df: pd.DataFrame,
    storico_df: pd.DataFrame | None = None,
    coaches_map_path: Path | str = DEFAULT_COACHES_MAP_PATH,
) -> pd.DataFrame:
    """Restituisce la tabella riepilogativa per i 20 allenatori correnti e il loro FIA per ruolo."""
    current_keys, current_raw, fia_lookup, matched_seasons = _prepare_fia_context(
        storico_df=storico_df,
        coaches_map_path=coaches_map_path,
    )
    teams = sorted(
        listone_df["Squadra"].dropna().astype(str).str.strip().unique(),
        key=str.lower,
    )
    rows: list[dict[str, Any]] = []
    for team in teams:
        sq_norm = _normalize_team(team)
        ckey = current_keys.get(sq_norm, "")
        craw = current_raw.get(sq_norm, "")
        seasons = matched_seasons.get(ckey, [])
        row: dict[str, Any] = {
            "Squadra": team,
            "Allenatore": craw,
            "coach_key": ckey,
            "Stagioni_storiche": ", ".join(seasons) if seasons else "Esordiente",
        }
        for role in ROLE_ORDER:
            row[role] = round(fia_lookup.get((ckey, role), 0.0), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def compute_fia(
    listone_df: pd.DataFrame,
    storico_df: pd.DataFrame | None = None,
    coaches_map_path: Path | str = DEFAULT_COACHES_MAP_PATH,
) -> pd.Series:
    """Calcola `FIA` (Impatto Allenatore) da `coaches_map.csv` + storico.

    Normalizza i nomi allenatori tra formato Fantacalcio (`ALL`) e formato Wikipedia,
    collega ogni tecnico `2026_27` alle sue stagioni storiche (anche su altre squadre),
    applica shrinkage bayesiano `n / (n + 60)` e clipping in `[-0.35, +0.35]`.
    Gli allenatori esordienti restano a `0.0`.
    """
    current_keys, _, fia_lookup, _ = _prepare_fia_context(
        storico_df=storico_df,
        coaches_map_path=coaches_map_path,
    )
    if not current_keys or not fia_lookup:
        return pd.Series(0.0, index=listone_df.index, name="FIA", dtype=float)

    fia_vals = np.zeros(len(listone_df), dtype=float)
    for idx, row in enumerate(listone_df[["Squadra", "R"]].to_dict(orient="records")):
        sq_norm = _normalize_team(str(row["Squadra"]))
        coach_key = current_keys.get(sq_norm)
        if coach_key:
            fia_vals[idx] = fia_lookup.get((coach_key, str(row["R"])), 0.0)

    return pd.Series(np.round(fia_vals, 4), index=listone_df.index, name="FIA", dtype=float)


def compute_bayesian_projections(
    listone_df: pd.DataFrame,
    hmv_hfm_df: pd.DataFrame,
    fia: pd.Series,
    role_bonus_prior: dict[str, float],
    current_g: int,
) -> tuple[pd.DataFrame, bool]:
    """Calcola `xMV`, `xFM`, `Under/Over`, `xPV` con Shrinkage Bayesiano.

    - Se le statistiche Understat (`xG`, `xA`, `time`) sono presenti e valorizzate per il
      giocatore, applica la formula completa basata su `xBonus90`.
    - In caso contrario (Understat assente/in manutenzione o giocatore senza match),
      applica una regressione conservativa dei bonus/malus osservati verso il prior
      storico/di ruolo (`w_b = PV / (PV + 15)`), poi fonde con `hFM + 0.5 * FIA` tramite
      `w_s = PV / (PV + 10)`, garantendo `xFM` e `Under/Over` sempre valorizzati.

    Returns:
        (DataFrame con xMV, xFM, Under/Over, xPV, understat_active_flag)
    """
    n = len(listone_df)
    pv = listone_df["PV"].to_numpy(dtype=float)
    mv = listone_df["MV"].to_numpy(dtype=float)
    fm = listone_df["FM"].to_numpy(dtype=float)
    roles = listone_df["R"].to_numpy(dtype=str)

    hmv = hmv_hfm_df["hMV"].to_numpy(dtype=float)
    hfm = hmv_hfm_df["hFM"].to_numpy(dtype=float)
    hist_pv_rate = hmv_hfm_df["hist_pv_rate"].to_numpy(dtype=float)
    hist_rp_rate = hmv_hfm_df["hist_rp_rate"].to_numpy(dtype=float)
    has_history = hmv_hfm_df["has_history"].to_numpy(dtype=bool)
    fia_arr = fia.to_numpy(dtype=float)

    # Peso stagionale dinamico w_s = PV / (PV + 10) con shrinkage rafforzato per pv_ratio < 0.65
    g_safe_ws = float(max(current_g, 1))
    pv_ratio_ws = np.clip(pv / g_safe_ws, 0.0, 1.0)
    sample_scale = np.minimum(1.0, np.power(pv_ratio_ws / OVERALL_REL_MIN_SHARE, 1.25))
    w_s = pv / (pv + 10.0)
    w_s_eff = w_s * sample_scale

    # xMV = w_s_eff * MV + (1 - w_s_eff) * hMV + 0.25 * FIA
    xmv = w_s_eff * mv + (1.0 - w_s_eff) * hmv + 0.25 * fia_arr

    # Controlla disponibilità colonne avanzate (Understat / FotMob / FBref)
    xg_arr = (
        pd.to_numeric(listone_df["xG"], errors="coerce").to_numpy(dtype=float)
        if "xG" in listone_df.columns
        else np.full(n, np.nan)
    )
    xa_arr = (
        pd.to_numeric(listone_df["xA"], errors="coerce").to_numpy(dtype=float)
        if "xA" in listone_df.columns
        else np.full(n, np.nan)
    )
    time_arr = (
        pd.to_numeric(listone_df["time"], errors="coerce").to_numpy(dtype=float)
        if "time" in listone_df.columns
        else np.full(n, np.nan)
    )
    yc_arr = (
        pd.to_numeric(listone_df["yellow_cards"], errors="coerce").to_numpy(dtype=float)
        if "yellow_cards" in listone_df.columns
        else np.full(n, np.nan)
    )
    rc_arr = (
        pd.to_numeric(listone_df["red_cards"], errors="coerce").to_numpy(dtype=float)
        if "red_cards" in listone_df.columns
        else np.full(n, np.nan)
    )
    xga_arr = (
        pd.to_numeric(listone_df["xGA"], errors="coerce").to_numpy(dtype=float)
        if "xGA" in listone_df.columns
        else np.full(n, np.nan)
    )

    amm_arr = (
        pd.to_numeric(listone_df["Amm"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if "Amm" in listone_df.columns
        else np.zeros(n)
    )
    esp_arr = (
        pd.to_numeric(listone_df["Esp"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if "Esp" in listone_df.columns
        else np.zeros(n)
    )
    gs_arr = (
        pd.to_numeric(listone_df["Gs"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if "Gs" in listone_df.columns
        else np.zeros(n)
    )

    # Media gol subiti per partita dei portieri attivi (per fallback portieri)
    gk_active = (roles == "P") & (pv >= 2)
    mean_gk_gs_per_match = (
        float(np.sum(gs_arr[gk_active]) / np.sum(pv[gk_active]))
        if np.any(gk_active) and np.sum(pv[gk_active]) > 0
        else 1.25
    )

    fm_expected_current = np.zeros(n, dtype=float)
    understat_used_count = 0

    for i in range(n):
        pv_i = pv[i]
        role_i = roles[i]
        if pv_i <= 0:
            # Con PV == 0, w_s = 0 quindi FM_expected_current non pesa su xFM
            fm_expected_current[i] = hfm[i]
            continue

        us_valid_outfield = (
            role_i != "P"
            and np.isfinite(xg_arr[i])
            and np.isfinite(xa_arr[i])
        )
        us_valid_gk = (
            role_i == "P"
            and np.isfinite(xga_arr[i])
        )

        if us_valid_outfield:
            understat_used_count += 1
            eff_time = (
                time_arr[i]
                if (np.isfinite(time_arr[i]) and time_arr[i] > 0)
                else (pv_i * 75.0)
            )
            time_90 = eff_time / 90.0
            minuti_medi = min(eff_time / pv_i, 90.0)
            xg90 = xg_arr[i] / time_90
            xa90 = xa_arr[i] / time_90
            amm_val = yc_arr[i] if np.isfinite(yc_arr[i]) else amm_arr[i]
            esp_val = rc_arr[i] if np.isfinite(rc_arr[i]) else esp_arr[i]
            amm_90 = amm_val / time_90
            esp_90 = esp_val / time_90
            xbonus90 = 3.0 * xg90 + 1.0 * xa90 - 0.5 * amm_90 - 1.0 * esp_90
            fm_expected_current[i] = mv[i] + xbonus90 * (minuti_medi / 90.0)
        elif us_valid_gk:
            understat_used_count += 1
            eff_time = (
                time_arr[i]
                if (np.isfinite(time_arr[i]) and time_arr[i] > 0)
                else (pv_i * 75.0)
            )
            time_90 = eff_time / 90.0
            minuti_medi = min(eff_time / pv_i, 90.0)
            xga90 = xga_arr[i] / time_90
            bonus_rigori_storico = 3.0 * hist_rp_rate[i]
            xbonus90 = -1.0 * xga90 + bonus_rigori_storico
            fm_expected_current[i] = mv[i] + xbonus90 * (minuti_medi / 90.0)
        else:
            # Fallback conservativo: shrinkage sui bonus/malus osservati rispetto a storico e ruolo
            if role_i == "P":
                obs_gs_rate = gs_arr[i] / pv_i
                w_gs = pv_i / (pv_i + 12.0)
                exp_gs_rate = w_gs * obs_gs_rate + (1.0 - w_gs) * mean_gk_gs_per_match
                bonus_rigori_storico = 3.0 * hist_rp_rate[i]
                obs_other_malus = (0.5 * amm_arr[i] + 1.0 * esp_arr[i]) / pv_i
                fm_expected_current[i] = mv[i] - exp_gs_rate + bonus_rigori_storico - obs_other_malus
            else:
                obs_bonus = fm[i] - mv[i]
                hist_bonus = hfm[i] - hmv[i]
                prior_bonus = 0.70 * hist_bonus + 0.30 * role_bonus_prior[role_i]
                w_b = pv_i / (pv_i + 15.0)
                exp_bonus = w_b * obs_bonus + (1.0 - w_b) * prior_bonus
                fm_expected_current[i] = mv[i] + exp_bonus

    # xFM = w_s_eff * FM_expected_current + (1 - w_s_eff) * (hFM + 0.5 * FIA)
    xfm = w_s_eff * fm_expected_current + (1.0 - w_s_eff) * (hfm + 0.5 * fia_arr)

    # Under/Over = FM - xFM (0.0 per giocatori con PV == 0)
    under_over = np.where(pv > 0, fm - xfm, 0.0)

    # xPV = PV + (38 - G) * prob_presenza_attesa
    g_safe = float(max(current_g, 1))
    p_curr = np.clip(pv / g_safe, 0.0, 1.0)
    w_curr = g_safe / (g_safe + 8.0)

    p_hist_eff = np.zeros(n, dtype=float)
    for i in range(n):
        if has_history[i] and np.isfinite(hist_pv_rate[i]):
            base_hist = float(hist_pv_rate[i])
            # Se dopo 5+ giornate il giocatore ha ancora PV == 0, attenua il prior storico
            if pv[i] == 0 and current_g >= 5:
                base_hist *= 0.50
            p_hist_eff[i] = base_hist
        else:
            # Esordiente senza storico
            p_hist_eff[i] = 0.35 if pv[i] > 0 else 0.05

    prob_presenza = np.clip(w_curr * p_curr + (1.0 - w_curr) * p_hist_eff, 0.0, 1.0)
    xpv = np.clip(pv + float(N_TOT - current_g) * prob_presenza, 0.0, float(N_TOT))

    understat_active = understat_used_count > 0

    return (
        pd.DataFrame(
            {
                "xMV": np.round(xmv, 3),
                "xFM": np.round(xfm, 3),
                "Under/Over": np.round(under_over, 3),
                "xPV": np.round(xpv, 2),
            },
            index=listone_df.index,
        ),
        understat_active,
    )


def compute_overall(
    df: pd.DataFrame,
    current_g: int,
) -> pd.Series:
    """Calcola l'Indice Algo Classico (`Overall` 40–99) dinamico per ruolo.

    Media e deviazione standard degli z-score sono calcolate solo sui giocatori
    attivi (`PV >= 2`) intra-ruolo, mappati su `[40, 99]` tramite sigmoide morbida
    `40 + 59 / (1 + exp(-0.85 * z))` per preservare la graduatoria tra i top di reparto.
    Per i Portieri (`P`), il peso di `xPV` sale da `0.20` a `0.30` scalando
    proporzionalmente gli altri pesi.
    """
    t = float(np.clip(current_g, 0, N_TOT)) / float(N_TOT)
    raw_non_xpv_weights: dict[str, float] = {
        "xFM": 0.35 + 0.10 * t,
        "FM": 0.10 + 0.15 * t,
        "hFM": 0.25 * (1.0 - t),
        "Forma": 0.05 + 0.10 * t,
        "FIA": 0.10 * (1.0 - t),
    }
    base_xpv_weight = 0.20
    non_xpv_sum = float(sum(raw_non_xpv_weights.values()))
    base_scale = (1.0 - base_xpv_weight) / max(non_xpv_sum, 1e-9)
    base_weights: dict[str, float] = {
        "xFM": raw_non_xpv_weights["xFM"] * base_scale,
        "FM": raw_non_xpv_weights["FM"] * base_scale,
        "hFM": raw_non_xpv_weights["hFM"] * base_scale,
        "xPV": base_xpv_weight,
        "Forma": raw_non_xpv_weights["Forma"] * base_scale,
        "FIA": raw_non_xpv_weights["FIA"] * base_scale,
    }

    gk_xpv_weight = 0.30
    gk_other_scale = (1.0 - gk_xpv_weight) / (1.0 - base_weights["xPV"])
    gk_weights: dict[str, float] = {
        col: (gk_xpv_weight if col == "xPV" else w * gk_other_scale)
        for col, w in base_weights.items()
    }

    overall = np.full(len(df), 50.0, dtype=float)
    pv_arr = df["PV"].to_numpy(dtype=int)
    roles_arr = df["R"].to_numpy(dtype=str)

    # Fattore di affidabilità campionario e titolarità:
    # 1.0 esatto per titolari (pv_ratio >= 0.65), decadimento più severo per bassi PV / bassa titolarità.
    g_safe = max(float(current_g), 1.0)
    pv_ratio = np.clip(pv_arr.astype(float) / g_safe, 0.0, 1.0)
    pv_rel = np.minimum(1.0, np.power(pv_ratio / OVERALL_REL_MIN_SHARE, 1.35))

    tit_frac: np.ndarray | None = None
    if "titolarita_pct" in df.columns:
        raw_tit = pd.to_numeric(df["titolarita_pct"], errors="coerce").to_numpy(dtype=float)
        if np.isfinite(raw_tit).any():
            tit_frac = np.where(np.isfinite(raw_tit), np.clip(raw_tit / 100.0, 0.0, 1.0), pv_ratio)
    elif "p_start_auto_base" in df.columns:
        raw_ps = pd.to_numeric(df["p_start_auto_base"], errors="coerce").to_numpy(dtype=float)
        if np.isfinite(raw_ps).any():
            tit_frac = np.where(np.isfinite(raw_ps), np.clip(raw_ps, 0.0, 1.0), pv_ratio)
    elif "p_start_auto" in df.columns:
        raw_ps = pd.to_numeric(df["p_start_auto"], errors="coerce").to_numpy(dtype=float)
        if np.isfinite(raw_ps).any():
            tit_frac = np.where(np.isfinite(raw_ps), np.clip(raw_ps, 0.0, 1.0), pv_ratio)

    if tit_frac is not None:
        tit_rel = np.minimum(1.0, np.power(tit_frac / 0.55, 1.15))
    else:
        tit_rel = pv_rel

    rel_arr = np.clip(0.55 * pv_rel + 0.45 * np.minimum(pv_rel, tit_rel), 0.0, 1.0)

    for role in ROLE_ORDER:
        role_mask = roles_arr == role
        if not np.any(role_mask):
            continue

        role_weights = gk_weights if role == "P" else base_weights
        rel_role = rel_arr[role_mask]

        ref_mask = role_mask & (pv_arr >= 2)
        if np.sum(ref_mask) < 5:
            ref_mask = role_mask & (pv_arr >= 1)
        if np.sum(ref_mask) < 3:
            ref_mask = role_mask

        composite = np.zeros(int(np.sum(role_mask)), dtype=float)
        ref_in_role = ref_mask[role_mask]

        for col, w in role_weights.items():
            vals = df.loc[role_mask, col].to_numpy(dtype=float)
            ref_vals = vals[ref_in_role]
            mu = float(np.mean(ref_vals))
            sigma = float(np.std(ref_vals, ddof=0))
            if sigma < 1e-9:
                z = np.zeros_like(vals)
            else:
                z = np.clip((vals - mu) / sigma, -5.0, 5.0)
            # Attenua gli z-score positivi delle componenti di performance per campioni corti;
            # lascia intatto lo z-score di xPV e non premia artificialmente giocatori a PV=0/bassi.
            if col != "xPV":
                z = np.where(z > 0.0, z * rel_role, z)
            composite += w * z

        # Penalità diretta di affidabilità / titolarità (0.0 per titolari regolari con rel_role == 1.0)
        composite -= 0.85 * (1.0 - rel_role)

        ref_comp = composite[ref_in_role]
        mu_s = float(np.mean(ref_comp))
        sigma_s = float(np.std(ref_comp, ddof=0))
        if sigma_s < 1e-9:
            z_final = np.zeros_like(composite)
        else:
            z_final = np.clip((composite - mu_s) / sigma_s, -5.0, 5.0)

        mapped = 40.0 + 59.0 / (1.0 + np.exp(-0.85 * z_final))
        overall[role_mask] = np.clip(mapped, 40.0, 99.0)

    return pd.Series(np.round(overall, 1), index=df.index, name="Overall", dtype=float)


def load_pma_classic(
    listone_df: pd.DataFrame,
    pma_path: Path | str = DEFAULT_ASTE_PMA_PATH,
    budget_asta: int = 500,
    fuzzy_threshold: float = 85.0,
) -> pd.Series:
    """Legge `PMA Classic` da `data/raw/aste_pma.csv` (`NaN` se assente).

    Tollera separatore `,` o `;`, virgole decimali, nomi colonna flessibili
    (`Nome`/`Giocatore`/`Calciatore`/`Player` e `PMA Classic`/`PMA`/`Prezzo`/`Prezzo Medio`),
    scala automaticamente rispetto a `budget_asta` se è presente una colonna `Budget`,
    e applica fuzzy matching `rapidfuzz` per nomi non identici.
    """
    path = Path(pma_path)
    if not path.exists():
        return pd.Series(np.nan, index=listone_df.index, name="PMA Classic", dtype=float)

    try:
        raw_lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
        if not raw_lines:
            return pd.Series(np.nan, index=listone_df.index, name="PMA Classic", dtype=float)
        sep = ";" if raw_lines[0].count(";") > raw_lines[0].count(",") else ","
        pma_df = pd.read_csv(path, sep=sep)
    except Exception as exc:
        logger.warning("Impossibile leggere %s (%s): imposto PMA Classic=NaN", path, exc)
        return pd.Series(np.nan, index=listone_df.index, name="PMA Classic", dtype=float)

    if pma_df.empty:
        return pd.Series(np.nan, index=listone_df.index, name="PMA Classic", dtype=float)

    pma_df = pma_df.copy()
    pma_df.columns = [str(c).strip() for c in pma_df.columns]
    cols_lower = {c.lower(): c for c in pma_df.columns}

    pma_col = next(
        (
            cols_lower[cand]
            for cand in ("pma classic", "pma", "pma_classic", "prezzo medio", "prezzo_medio", "prezzo", "media asta", "media_asta")
            if cand in cols_lower
        ),
        None,
    )
    if pma_col is None:
        return pd.Series(np.nan, index=listone_df.index, name="PMA Classic", dtype=float)

    name_col = next(
        (
            cols_lower[cand]
            for cand in ("nome", "giocatore", "calciatore", "player", "player_name")
            if cand in cols_lower
        ),
        None,
    )
    team_col = next(
        (cols_lower[cand] for cand in ("squadra", "team", "squad") if cand in cols_lower),
        None,
    )
    id_col = cols_lower.get("id")
    budget_col = next(
        (cols_lower[cand] for cand in ("budget", "budget_asta", "scala") if cand in cols_lower),
        None,
    )

    pma_raw = pma_df[pma_col].astype(str).str.strip().str.replace(",", ".", regex=False)
    pma_df["_pma_val"] = pd.to_numeric(pma_raw, errors="coerce")

    # Riscala al budget lega se il CSV dichiara un budget di riferimento diverso (es. 1000 vs 500)
    if budget_col is not None and budget_asta > 0:
        src_budgets = pd.to_numeric(pma_df[budget_col], errors="coerce")
        valid_b = src_budgets > 0
        pma_df.loc[valid_b, "_pma_val"] = (
            pma_df.loc[valid_b, "_pma_val"] * (float(budget_asta) / src_budgets.loc[valid_b])
        )

    result = pd.Series(np.nan, index=listone_df.index, name="PMA Classic", dtype=float)

    # 1. Match esatto per Id
    if id_col is not None and "Id" in listone_df.columns:
        valid_id = pma_df.dropna(subset=[id_col, "_pma_val"]).copy()
        valid_id["_id_int"] = pd.to_numeric(valid_id[id_col], errors="coerce")
        valid_id = valid_id.dropna(subset=["_id_int"]).drop_duplicates(subset=["_id_int"], keep="last")
        id_map = dict(zip(valid_id["_id_int"].astype(int), valid_id["_pma_val"].astype(float)))
        result = listone_df["Id"].astype(int).map(id_map).astype(float)

    # 2. Match esatto su Nome normalizzato + fuzzy matching con rapidfuzz
    if name_col is not None and result.isna().any():
        valid_nm = pma_df.dropna(subset=[name_col, "_pma_val"]).copy()
        valid_nm["_norm_name"] = valid_nm[name_col].astype(str).map(_normalize_text)
        valid_nm["_norm_team"] = (
            valid_nm[team_col].astype(str).map(_normalize_team) if team_col is not None else ""
        )
        valid_nm = valid_nm[valid_nm["_norm_name"] != ""]

        exact_map = (
            valid_nm.drop_duplicates(subset=["_norm_name"], keep="last")
            .set_index("_norm_name")["_pma_val"]
            .to_dict()
        )
        fc_norm_names = listone_df["Nome"].astype(str).map(_normalize_text)
        result = result.fillna(fc_norm_names.map(exact_map).astype(float))

        # 3. Fuzzy matching per i giocatori ancora NaN
        missing_idx = result[result.isna()].index.tolist()
        if missing_idx and not valid_nm.empty:
            cand_records = valid_nm[["_norm_name", "_norm_team", "_pma_val"]].to_dict(orient="records")
            has_team_info = team_col is not None
            for idx in missing_idx:
                fc_name = str(listone_df.at[idx, "Nome"]).strip()
                fc_team = _normalize_team(str(listone_df.at[idx, "Squadra"])) if "Squadra" in listone_df.columns else ""
                fc_surname, fc_initials = _parse_fantacalcio_name(fc_name)
                best_score = 0.0
                best_val: float | None = None

                for cand in cand_records:
                    same_team = (not has_team_info) or (not cand["_norm_team"]) or (cand["_norm_team"] == fc_team)
                    sc = _score_name_match(
                        fc_surname=fc_surname,
                        fc_initials=fc_initials,
                        us_norm_name=cand["_norm_name"],
                        same_team=same_team,
                    )
                    if sc > best_score:
                        best_score = sc
                        best_val = float(cand["_pma_val"])

                if best_val is not None and best_score >= fuzzy_threshold:
                    result.at[idx] = best_val

    return pd.Series(np.round(result.to_numpy(dtype=float), 1), index=listone_df.index, name="PMA Classic", dtype=float)


def compute_pca_classic(
    df: pd.DataFrame,
    budget_asta: int = 500,
    num_squadre: int = 8,
    vor_exponent: float = VOR_EXPONENT,
) -> pd.Series:
    """Calcola `PCA Classic` tramite VOR per ruolo con curva non lineare `VOR^1.35`.

    Parametrizza `budget_asta` (default 500) e `num_squadre` (default 8).
    Distribuisce il budget totale (`num_squadre * budget_asta`) per ruolo secondo le
    quote Classic (`ROLE_BUDGET_SHARE`) con curva `VOR^1.35`, garantendo prezzo minimo
    `1` a tutti i giocatori con `VOR > 0` e `0` ai restanti.
    """
    n = len(df)
    if n == 0 or budget_asta <= 0 or num_squadre <= 0:
        return pd.Series(0.0, index=df.index, name="PCA Classic", dtype=float)

    xfm = df["xFM"].to_numpy(dtype=float)
    xpv = df["xPV"].to_numpy(dtype=float)
    roles = df["R"].to_numpy(dtype=str)

    # Valore stagionale: qualità attesa xFM modulata dalla continuità (xPV/38)^0.35
    availability = np.power(np.clip(xpv, 0.0, float(N_TOT)) / float(N_TOT), 0.35)
    season_value = np.maximum(xfm, 0.0) * availability

    total_budget = float(num_squadre * budget_asta)
    pca = np.zeros(n, dtype=float)

    # Riscalatura quote se nel DataFrame (es. test sintetici) è presente solo un sottoinsieme di ruoli
    present_roles = [r for r in ROLE_ORDER if np.any(roles == r)]
    share_sum = sum(ROLE_BUDGET_SHARE[r] for r in present_roles)
    if share_sum <= 0.0:
        return pd.Series(pca, index=df.index, name="PCA Classic", dtype=float)

    for role in present_roles:
        role_idx = np.where(roles == role)[0]
        slots = ROSTER_SLOTS_CLASSIC[role]
        repl_rank = min(num_squadre * slots, len(role_idx) - 1)

        role_vals = season_value[role_idx]
        sorted_vals = np.sort(role_vals)[::-1]
        replacement_level = float(sorted_vals[repl_rank])

        role_vor = np.maximum(0.0, role_vals - replacement_level)
        pos_local = role_vor > 0.0
        n_pos = int(np.sum(pos_local))
        if n_pos == 0:
            continue

        role_budget = total_budget * (ROLE_BUDGET_SHARE[role] / share_sum)
        distributable = max(0.0, role_budget - float(n_pos))
        curved = np.power(role_vor[pos_local], vor_exponent)
        curved_sum = float(np.sum(curved))

        if curved_sum > 0.0:
            raw_prices = 1.0 + distributable * (curved / curved_sum)
        else:
            raw_prices = np.ones(n_pos, dtype=float)

        pca[role_idx[pos_local]] = np.maximum(1.0, np.round(raw_prices, 1))

    return pd.Series(pca, index=df.index, name="PCA Classic", dtype=float)


def apply_injury_discount(
    df: pd.DataFrame,
    injuries_df: pd.DataFrame | None,
    current_g: int,
    manual_lineup_overrides: dict[str, dict[str, float | None]] | Path | str | None = None,
) -> pd.DataFrame:
    """Fonde lo stato infermeria nel listone e sconta la componente futura di `xPV`.

    Per ogni giocatore con `giornate_stop > 0`:
      - `remaining_games = max(0, 38 - G)`
      - `playable_games = max(0, remaining_games - giornate_stop)`
      - `xPV = PV + max(0, xPV_base - PV) * (playable_games / remaining_games)`
    Salva `xPV_base` (presenze attese pre-sconto) e le colonne `stato_infermeria`,
    `giornate_stop`, `rientro_stimato`, `motivo_stop`, `fonte_infermeria`.
    Forza `p_voto_auto = 0.0` e `p_start_auto = 0.0` per i giocatori sicuramente
    indisponibili (salvo override espliciti in `lineup_signals.json`).
    """
    out = df.copy()
    n = len(out)

    pv_col = "PV" if "PV" in out.columns else "Pv"
    pv = pd.to_numeric(out[pv_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)

    if "xPV_base" in out.columns:
        xpv_base = pd.to_numeric(out["xPV_base"], errors="coerce").fillna(
            pd.to_numeric(out["xPV"], errors="coerce").fillna(0.0)
        ).to_numpy(dtype=float)
    else:
        xpv_base = pd.to_numeric(out["xPV"], errors="coerce").fillna(0.0).to_numpy(dtype=float)

    stati: list[str] = [STATO_DISPONIBILE] * n
    stops = np.zeros(n, dtype=int)
    rientri: list[str] = [""] * n
    motivi: list[str] = [""] * n
    fonti: list[str] = [""] * n

    if injuries_df is not None and not injuries_df.empty and "Nome" in injuries_df.columns:
        inj_lookup: dict[str, dict[str, Any]] = {}
        for rec in injuries_df.to_dict(orient="records"):
            nm_key = str(rec.get("Nome", "")).strip().lower()
            if nm_key:
                inj_lookup[nm_key] = rec

        remaining_cap = max(1, N_TOT - int(np.clip(current_g, 0, N_TOT - 1)))
        for idx, raw_name in enumerate(out["Nome"].astype(str)):
            rec = inj_lookup.get(raw_name.strip().lower())
            if rec is None:
                continue
            stato = normalize_injury_status(rec.get("stato_infermeria"))
            raw_stop = rec.get("giornate_stop", 0)
            try:
                stop_val = int(round(float(raw_stop))) if raw_stop is not None and pd.notna(raw_stop) else 0
            except (TypeError, ValueError):
                stop_val = 0
            stop_val = max(0, stop_val)
            if stato == STATO_STAGIONE_FINITA:
                stop_val = max(stop_val, remaining_cap)
            elif stato in (STATO_DISPONIBILE, STATO_IN_DUBBIO):
                stop_val = 0

            stati[idx] = stato
            stops[idx] = stop_val
            rientri[idx] = str(rec.get("rientro_stimato", "") or "").strip()
            motivi[idx] = str(rec.get("motivo", rec.get("motivo_stop", "")) or "").strip()
            fonti[idx] = str(rec.get("fonte", rec.get("fonte_infermeria", "")) or "").strip().lower()

    remaining_games = float(max(0, N_TOT - int(np.clip(current_g, 0, N_TOT))))
    if remaining_games > 0.0:
        playable_games = np.maximum(0.0, remaining_games - stops.astype(float))
        discount_ratio = playable_games / remaining_games
        future_xpv = np.maximum(0.0, xpv_base - pv)
        xpv_adj = np.where(stops > 0, pv + future_xpv * discount_ratio, xpv_base)
    else:
        xpv_adj = xpv_base.copy()

    out["xPV_base"] = np.round(xpv_base, 2)
    out["xPV"] = np.round(np.clip(xpv_adj, 0.0, float(N_TOT)), 2)
    out["stato_infermeria"] = stati
    out["giornate_stop"] = stops
    out["rientro_stimato"] = rientri
    out["motivo_stop"] = motivi
    out["fonte_infermeria"] = fonti

    # Aggiorna p_voto_auto, p_start_auto e titolarita_tag in coerenza con l'infermeria
    manual_ov_map: dict[str, dict[str, float | None]] = {}
    if isinstance(manual_lineup_overrides, (str, Path)):
        manual_ov_map = load_manual_lineup_signals_json(manual_lineup_overrides)
    elif isinstance(manual_lineup_overrides, dict):
        for k, v in manual_lineup_overrides.items():
            nm_k = str(k).strip().lower()
            if nm_k and isinstance(v, dict):
                manual_ov_map[nm_k] = v

    names_lower = [str(nm).strip().lower() for nm in out["Nome"].astype(str)]
    g_safe = float(max(int(current_g), 1))

    if "p_voto_auto" in out.columns:
        p_auto_curr = pd.to_numeric(out["p_voto_auto"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if "p_voto_auto_base" in out.columns:
            raw_p_base = pd.to_numeric(out["p_voto_auto_base"], errors="coerce").to_numpy(dtype=float)
            p_base_arr = np.where(np.isfinite(raw_p_base), raw_p_base, p_auto_curr)
        else:
            p_base_arr = p_auto_curr.copy()

        xi_vals = (
            out["fotmob_xi_status"].astype(str).tolist()
            if "fotmob_xi_status" in out.columns
            else [XI_UNKNOWN] * n
        )
        if "p_start_auto_base" in out.columns:
            ps_base_arr = pd.to_numeric(out["p_start_auto_base"], errors="coerce").to_numpy(dtype=float, copy=True)
        elif "p_start_auto" in out.columns:
            ps_base_arr = pd.to_numeric(out["p_start_auto"], errors="coerce").to_numpy(dtype=float, copy=True)
        else:
            ps_base_arr = np.full(n, np.nan, dtype=float)

        new_p_auto = np.zeros(n, dtype=float)
        new_ps_auto = np.zeros(n, dtype=float)
        new_tags: list[str] = []

        for i in range(n):
            st_i = stati[i]
            sp_i = int(stops[i])
            xi_i = xi_vals[i]
            p_base_i = float(np.clip(p_base_arr[i], 0.0, 0.95))
            if not is_definitely_unavailable(st_i, sp_i) and p_base_i <= 0.0 and pv[i] > 0.0:
                p_base_i = float(np.clip(pv[i] / g_safe, 0.0, 0.95))
                p_base_arr[i] = p_base_i

            ps_base_i = (
                float(np.clip(ps_base_arr[i], 0.0, p_base_i))
                if np.isfinite(ps_base_arr[i]) and ps_base_arr[i] > 0.0
                else compute_p_start_auto(p_base_i, xi_i)
            )
            ps_base_arr[i] = ps_base_i

            manual_ov = manual_ov_map.get(names_lower[i])
            if manual_ov is not None:
                p_eff = float(manual_ov["p_voto"]) if manual_ov.get("p_voto") is not None else p_base_i
                ps_eff = (
                    float(manual_ov["p_start"])
                    if manual_ov.get("p_start") is not None
                    else compute_p_start_auto(p_eff, xi_i)
                )
                ps_eff = float(np.clip(min(ps_eff, p_eff), 0.0, 1.0))
                new_p_auto[i] = p_eff
                new_ps_auto[i] = ps_eff
                p_for_tag = p_eff
            elif is_definitely_unavailable(st_i, sp_i):
                new_p_auto[i] = 0.0
                new_ps_auto[i] = 0.0
                p_for_tag = 0.0
            elif st_i == STATO_IN_DUBBIO:
                new_p_auto[i] = p_base_i
                new_ps_auto[i] = ps_base_i
                p_for_tag = min(p_base_i, 0.35)
            else:
                new_p_auto[i] = p_base_i
                new_ps_auto[i] = ps_base_i
                p_for_tag = p_base_i
            new_tags.append(classify_titolarita_tag(p_for_tag))

        out["p_voto_auto_base"] = np.round(p_base_arr, 4)
        out["p_start_auto_base"] = np.round(ps_base_arr, 4)
        out["p_voto_auto"] = np.round(new_p_auto, 4)
        out["p_start_auto"] = np.round(new_ps_auto, 4)
        out["titolarita_tag"] = new_tags

        for opt_col, src_arr in (("p_voto", new_p_auto), ("p_start", new_ps_auto)):
            if opt_col in out.columns:
                curr_vals = pd.to_numeric(out[opt_col], errors="coerce").fillna(0.0).to_numpy(dtype=float, copy=True)
                for i in range(n):
                    if names_lower[i] not in manual_ov_map and is_definitely_unavailable(stati[i], stops[i]):
                        curr_vals[i] = 0.0
                out[opt_col] = np.round(curr_vals, 4)

    return out


def apply_penalty_takers_adjustment(
    df: pd.DataFrame,
    rigoristi_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """Applica `rigorista_rank`, `rigorista_badge` e `penalty_xfm_adj` a `xFM` senza doppio conteggio."""
    out = df.copy()
    if out.empty:
        return out

    if "xFM_base" in out.columns:
        xfm_base = pd.to_numeric(out["xFM_base"], errors="coerce").fillna(
            pd.to_numeric(out["xFM"], errors="coerce").fillna(0.0)
        ).to_numpy(dtype=float)
    else:
        xfm_base = pd.to_numeric(out["xFM"], errors="coerce").fillna(0.0).to_numpy(dtype=float)

    pen_df = compute_penalty_adjustments(out, rigoristi_df)
    adjs = pen_df["penalty_xfm_adj"].to_numpy(dtype=float)
    xfm_new = xfm_base + adjs

    pv_col = "PV" if "PV" in out.columns else "Pv"
    pv_vals = pd.to_numeric(out[pv_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    fm_vals = pd.to_numeric(out["FM"], errors="coerce").fillna(0.0).to_numpy(dtype=float)

    out["xFM_base"] = np.round(xfm_base, 3)
    out["rigorista_rank"] = pen_df["rigorista_rank"].to_numpy(dtype=int)
    out["rigorista_badge"] = pen_df["rigorista_badge"].astype(str).values
    out["penalty_xfm_adj"] = np.round(adjs, 4)
    out["xFM"] = np.round(xfm_new, 3)
    out["Under/Over"] = np.round(np.where(pv_vals > 0, fm_vals - xfm_new, 0.0), 3)
    return out


def compute_listone_bugs(
    df: pd.DataFrame,
    min_pv: int = 4,
    min_p_voto: float = 0.55,
) -> pd.Series:
    """Rileva profili 'Bug di Listone' (Out-of-Position) e sottovalutati (`💎 Valore`).

    Regole (richiedono almeno `PV >= 4` e `p_voto_auto >= 0.55` per i Bug di Listone):
      - Difensori (`D`) con `(xG + xA) / PV >= 0.22` -> `"⚡ Bug"`
      - Centrocampisti (`C`) con `xG / PV >= 0.28` oppure `(xG + xA) / PV >= 0.45` -> `"⚡ Bug"`
      - Giocatori sani (`stato_infermeria == Disponibile` / `giornate_stop == 0`) con
        `Under/Over <= -0.45`, `Overall >= 70.0` e `PCA Classic` sopra la mediana attiva di ruolo -> `"💎 Valore"`
      - Se presenti entrambi -> `"⚡ Bug · 💎 Valore"`, altrimenti `""`.
    """
    if df.empty:
        return pd.Series(dtype=str, name="bug_badge")

    n = len(df)
    roles = df["R"].astype(str).str.strip().str.upper().to_numpy()
    pv_col = "PV" if "PV" in df.columns else "Pv"
    pv = pd.to_numeric(df[pv_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)

    if "p_voto_auto" in df.columns:
        p_voto = pd.to_numeric(df["p_voto_auto"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    else:
        g_est = max(int(np.nanmax(pv)) if n > 0 else 1, 1)
        p_voto = np.where(pv > 0.0, np.minimum(0.95, pv / float(g_est)), 0.0)

    xg = (
        pd.to_numeric(df["xG"], errors="coerce").to_numpy(dtype=float)
        if "xG" in df.columns
        else np.full(n, np.nan)
    )
    xa = (
        pd.to_numeric(df["xA"], errors="coerce").to_numpy(dtype=float)
        if "xA" in df.columns
        else np.full(n, np.nan)
    )
    uo = (
        pd.to_numeric(df["Under/Over"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if "Under/Over" in df.columns
        else np.zeros(n, dtype=float)
    )
    overall = (
        pd.to_numeric(df["Overall"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if "Overall" in df.columns
        else np.zeros(n, dtype=float)
    )
    pca = (
        pd.to_numeric(df["PCA Classic"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if "PCA Classic" in df.columns
        else np.zeros(n, dtype=float)
    )
    if "stato_infermeria" in df.columns:
        healthy = df["stato_infermeria"].astype(str).str.strip().to_numpy() == STATO_DISPONIBILE
    else:
        healthy = np.ones(n, dtype=bool)
    if "giornate_stop" in df.columns:
        stops = pd.to_numeric(df["giornate_stop"], errors="coerce").fillna(0).to_numpy(dtype=float)
        healthy = healthy & (stops <= 0.0)

    # Soglia mediana PCA attiva per ruolo (usata per validare i profili 💎 Valore)
    role_pca_floor: dict[str, float] = {}
    for r in ROLE_ORDER:
        r_mask = (roles == r) & (pv >= float(min_pv)) & (pca > 0.0)
        role_pca_floor[r] = float(np.median(pca[r_mask])) if np.any(r_mask) else 0.0

    badges: list[str] = []
    for i in range(n):
        tags: list[str] = []
        pv_i = pv[i]
        r_i = roles[i]
        if pv_i >= float(min_pv) and p_voto[i] >= float(min_p_voto):
            xg_i = xg[i]
            xa_i = xa[i]
            if np.isfinite(xg_i) or np.isfinite(xa_i):
                xg_v = xg_i if np.isfinite(xg_i) else 0.0
                xa_v = xa_i if np.isfinite(xa_i) else 0.0
                xg_xa_per_pv = (xg_v + xa_v) / pv_i
                xg_per_pv = xg_v / pv_i
                if r_i == "D" and xg_xa_per_pv >= 0.22:
                    tags.append("⚡ Bug")
                elif r_i == "C" and (xg_per_pv >= 0.28 or xg_xa_per_pv >= 0.45):
                    tags.append("⚡ Bug")

        if (
            healthy[i]
            and pv_i >= float(min_pv)
            and uo[i] <= -0.45
            and overall[i] >= 70.0
            and pca[i] >= role_pca_floor.get(r_i, 0.0)
        ):
            tags.append("💎 Valore")

        badges.append(" · ".join(tags))

    return pd.Series(badges, index=df.index, name="bug_badge", dtype=str)


def recompute_metrics_after_injury_update(
    master_df: pd.DataFrame,
    injuries_df: pd.DataFrame | None,
    current_g: int | None = None,
    budget_asta: int = 500,
    num_squadre: int = 8,
    lineup_signals_json_path: Path | str | None = DEFAULT_MANUAL_LINEUP_SIGNALS_JSON,
) -> pd.DataFrame:
    """Riapplica lo stato infermeria a un `master_df` già calcolato e ricalcola `xPV`, `Overall` e `PCA Classic`."""
    if master_df.empty:
        return master_df.copy()
    g = detect_current_matchday(master_df) if current_g is None else int(np.clip(current_g, 1, N_TOT))
    updated = apply_injury_discount(
        master_df,
        injuries_df,
        current_g=g,
        manual_lineup_overrides=lineup_signals_json_path,
    )
    avail_df = compute_availability_columns(updated, current_g=g)
    updated["giornate_giocate"] = avail_df["giornate_giocate"]
    updated["pv_ratio"] = avail_df["pv_ratio"]
    updated["titolarita_pct"] = avail_df["titolarita_pct"]
    updated["Overall"] = compute_overall(updated, current_g=g)
    updated["PCA Classic"] = compute_pca_classic(
        updated, budget_asta=budget_asta, num_squadre=num_squadre
    )
    updated["bug_badge"] = compute_listone_bugs(updated)
    role_rank = {r: idx for idx, r in enumerate(ROLE_ORDER)}
    updated["_role_rank"] = updated["R"].map(role_rank)
    updated = (
        updated.sort_values(
            by=["_role_rank", "Overall", "xFM", "FM"],
            ascending=[True, False, False, False],
        )
        .drop(columns=["_role_rank"])
        .reset_index(drop=True)
    )
    return updated


def recompute_metrics_after_penalty_update(
    master_df: pd.DataFrame,
    rigoristi_df: pd.DataFrame | None,
    current_g: int | None = None,
    budget_asta: int = 500,
    num_squadre: int = 8,
) -> pd.DataFrame:
    """Riapplica la gerarchia rigoristi a `master_df` (senza doppio conteggio) e ricalcola `xFM`, `Overall`, `PCA Classic`."""
    if master_df.empty:
        return master_df.copy()
    g = detect_current_matchday(master_df) if current_g is None else int(np.clip(current_g, 1, N_TOT))
    updated = apply_penalty_takers_adjustment(master_df, rigoristi_df)
    avail_df = compute_availability_columns(updated, current_g=g)
    updated["giornate_giocate"] = avail_df["giornate_giocate"]
    updated["pv_ratio"] = avail_df["pv_ratio"]
    updated["titolarita_pct"] = avail_df["titolarita_pct"]
    updated["Overall"] = compute_overall(updated, current_g=g)
    updated["PCA Classic"] = compute_pca_classic(
        updated, budget_asta=budget_asta, num_squadre=num_squadre
    )
    updated["bug_badge"] = compute_listone_bugs(updated)
    role_rank = {r: idx for idx, r in enumerate(ROLE_ORDER)}
    updated["_role_rank"] = updated["R"].map(role_rank)
    updated = (
        updated.sort_values(
            by=["_role_rank", "Overall", "xFM", "FM"],
            ascending=[True, False, False, False],
        )
        .drop(columns=["_role_rank"])
        .reset_index(drop=True)
    )
    return updated


def compute_all_metrics(
    listone_df: pd.DataFrame,
    storico_df: pd.DataFrame | None = None,
    voti_giornate_df: pd.DataFrame | None = None,
    current_g: int | None = None,
    budget_asta: int = 500,
    num_squadre: int = 8,
    coaches_map_path: Path | str = DEFAULT_COACHES_MAP_PATH,
    pma_path: Path | str = DEFAULT_ASTE_PMA_PATH,
    infortuni_path: Path | str | None = DEFAULT_INFORTUNI_PATH,
    infortuni_df: pd.DataFrame | None = None,
    rigoristi_path: Path | str | None = DEFAULT_RIGORISTI_PATH,
    rigoristi_df: pd.DataFrame | None = None,
    save_rigoristi_csv: bool = False,
    lineup_signals_path: Path | str | None = DEFAULT_LINEUP_SIGNALS_PATH,
    lineup_signals_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Calcola tutte le metriche dell'algoritmo Classic sul listone completo.

    Restituisce:
        - DataFrame completo ordinato per ruolo (`P`, `D`, `C`, `A`) e `Overall` decrescente.
        - Dizionario `metadata` con `G`, `understat_active`, `budget_asta`, `num_squadre`,
          conteggi infermeria, diffidati, rigoristi e probabili smart.
    """
    # Ricostruisce automaticamente PV/MV/FM e bonus/malus se il listone ne è sprovvisto (es. FantaMaster)
    pv_existing_col = "PV" if "PV" in listone_df.columns else ("Pv" if "Pv" in listone_df.columns else None)
    listone_src_hint = (
        str(listone_df["listone_source"].dropna().iloc[0]).strip().lower()
        if "listone_source" in listone_df.columns and listone_df["listone_source"].notna().any()
        else "fantacalcio"
    )
    all_pv_zero = (
        bool(pv_existing_col is None)
        or (
            not listone_df.empty
            and pd.to_numeric(listone_df[pv_existing_col], errors="coerce").fillna(0).eq(0).all()
        )
    )
    needs_recon = (
        pv_existing_col is None
        or bool(listone_df.attrs.get("needs_stats_reconstruction"))
        or (listone_src_hint == "fantamaster" and all_pv_zero)
    )
    if needs_recon and voti_giornate_df is not None and not voti_giornate_df.empty:
        listone_df = reconstruct_listone_stats_from_voti(listone_df, voti_giornate_df)

    df = _standardize_base_columns(listone_df)
    g = detect_current_matchday(df, voti_giornate_df) if current_g is None else int(np.clip(current_g, 1, N_TOT))

    # Colonne disciplinari (ammonizioni cumulate e stato diffidato)
    amm_vals = (
        pd.to_numeric(df["Amm"], errors="coerce").fillna(0).clip(lower=0).astype(int)
        if "Amm" in df.columns
        else pd.Series(0, index=df.index, dtype=int)
    )
    df["ammonizioni"] = amm_vals
    df["diffidato"] = amm_vals.isin(DIFFIDATI_YELLOW_COUNTS)

    role_mv_prior, role_fm_prior, role_bonus_prior = _compute_role_priors(df)

    hist_metrics = compute_historical_metrics(df, storico_df, role_mv_prior, role_fm_prior)
    df["hMV"] = np.round(hist_metrics["hMV"], 3)
    df["hFM"] = np.round(hist_metrics["hFM"], 3)

    forma_df = compute_forma_and_trend(df, voti_giornate_df, hist_metrics, role_fm_prior)
    df["Forma_grezza"] = forma_df["Forma_grezza"]
    df["Forma"] = forma_df["Forma"]
    df["Trend"] = forma_df["Trend"]

    vol_df = compute_volatility(df, voti_giornate_df)
    df["sigma_FM"] = vol_df["sigma_FM"]
    df["sigma_MV"] = vol_df["sigma_MV"]

    fia = compute_fia(df, storico_df=storico_df, coaches_map_path=coaches_map_path)
    df["FIA"] = fia

    proj_df, understat_active = compute_bayesian_projections(
        df, hist_metrics, fia, role_bonus_prior, current_g=g
    )
    df["xMV"] = proj_df["xMV"]
    df["xFM"] = proj_df["xFM"]
    df["Under/Over"] = proj_df["Under/Over"]
    df["xPV"] = proj_df["xPV"]

    # Auto-squalifiche deterministiche + infermeria (manual > auto_disciplinary > fotmob)
    auto_disc_df = detect_disciplinary_suspensions(df, voti_giornate_df)
    if infortuni_df is not None:
        resolved_inj_df = infortuni_df
    elif infortuni_path is not None:
        existing_inj = load_injuries(infortuni_path)
        if not auto_disc_df.empty:
            resolved_inj_df = merge_injuries_with_manual(
                fotmob_df=existing_inj[existing_inj["fonte"].isin(["fotmob", "demo"])] if not existing_inj.empty else existing_inj,
                existing_csv_path=infortuni_path,
                auto_disciplinary_df=auto_disc_df,
            )
        else:
            resolved_inj_df = existing_inj
    else:
        resolved_inj_df = auto_disc_df if not auto_disc_df.empty else None

    df = apply_injury_discount(df, resolved_inj_df, current_g=g)

    # Probabili smart (decay 5G + segnali XI FotMob + tag titolarità)
    manual_signals_path = (
        DEFAULT_MANUAL_LINEUP_SIGNALS_JSON
        if (lineup_signals_path is not None and not str(lineup_signals_path).lower().endswith(".json"))
        else None
    )
    prob_df = compute_smart_probabili(
        listone_df=df,
        voti_giornate_df=voti_giornate_df,
        current_g=g,
        lineup_signals_df=lineup_signals_df,
        lineup_signals_path=lineup_signals_path,
        manual_signals_path=manual_signals_path,
    )
    df["p_voto_auto"] = prob_df["p_voto_auto"]
    df["p_start_auto"] = prob_df["p_start_auto"]
    df["p_voto_auto_base"] = prob_df["p_voto_auto_base"]
    df["p_start_auto_base"] = prob_df["p_start_auto_base"]
    df["p_voto_recente"] = prob_df["p_voto_recente"]
    df["trend_titolarita"] = prob_df["trend_titolarita"]
    df["fotmob_xi_status"] = prob_df["fotmob_xi_status"]
    df["titolarita_tag"] = prob_df["titolarita_tag"]

    avail_df = compute_availability_columns(df, current_g=g)
    df["giornate_giocate"] = avail_df["giornate_giocate"]
    df["pv_ratio"] = avail_df["pv_ratio"]
    df["titolarita_pct"] = avail_df["titolarita_pct"]

    # Rigoristi automatici + override manuali + calibrazione anti-doppio conteggio su xFM
    # Calcola un Overall preliminare per supportare il fallback offensivo su squadre a 0 rigori
    df["Overall"] = compute_overall(df, current_g=g)
    resolved_rig_df = resolve_penalty_takers(
        master_df=df,
        csv_path=rigoristi_path,
        rigoristi_df=rigoristi_df,
        save_csv=save_rigoristi_csv,
    )
    df = apply_penalty_takers_adjustment(df, resolved_rig_df)

    df["Overall"] = compute_overall(df, current_g=g)
    df["PMA Classic"] = load_pma_classic(df, pma_path=pma_path, budget_asta=budget_asta)
    df["PCA Classic"] = compute_pca_classic(
        df, budget_asta=budget_asta, num_squadre=num_squadre
    )
    df["bug_badge"] = compute_listone_bugs(df)

    # Determina sorgente avanzata effettiva (understat / fbref / fallback)
    if "advanced_source" in df.columns and df["advanced_source"].notna().any():
        raw_src = str(df["advanced_source"].dropna().iloc[0]).strip().lower()
        effective_source = raw_src if understat_active else "fallback"
    else:
        effective_source = "understat" if understat_active else "fallback"
    df["advanced_source"] = effective_source

    # Ordinamento: ruolo (P, D, C, A) + Overall decrescente + xFM decrescente
    role_rank = {r: idx for idx, r in enumerate(ROLE_ORDER)}
    df["_role_rank"] = df["R"].map(role_rank)
    df = (
        df.sort_values(
            by=["_role_rank", "Overall", "xFM", "FM"],
            ascending=[True, False, False, False],
        )
        .drop(columns=["_role_rank"])
        .reset_index(drop=True)
    )

    fia_players_active = int((df["FIA"].abs() > 1e-6).sum())
    fia_teams_active = int(df.loc[df["FIA"].abs() > 1e-6, "Squadra"].nunique()) if "Squadra" in df.columns else 0
    total_teams = int(df["Squadra"].nunique()) if "Squadra" in df.columns else 0

    non_disp_mask = df["stato_infermeria"] != STATO_DISPONIBILE
    injuries_unavailable = int((df["giornate_stop"] >= 1).sum())
    injuries_doubtful = int((df["stato_infermeria"] == STATO_IN_DUBBIO).sum())
    injuries_suspended = int((df["stato_infermeria"] == STATO_SQUALIFICATO).sum())
    injuries_auto_disciplinary = int((df["fonte_infermeria"] == "auto_disciplinary").sum())
    injuries_long_term = int((df["giornate_stop"] >= LONG_TERM_STOP_THRESHOLD).sum())
    injuries_manual = int((df["fonte_infermeria"] == "manual").sum())
    diffidati_count = int(df["diffidato"].sum())
    rigoristi_rank1_count = int((df["rigorista_rank"] == 1).sum())
    fotmob_xi_covered = int((df["fotmob_xi_status"] != "Sconosciuto").sum())

    listone_source = (
        str(df["listone_source"].dropna().iloc[0]).strip().lower()
        if "listone_source" in df.columns and df["listone_source"].notna().any()
        else "fantacalcio"
    )
    df["listone_source"] = listone_source

    metadata: dict[str, Any] = {
        "G": g,
        "listone_source": listone_source,
        "understat_active": understat_active,
        "advanced_source": effective_source,
        "fia_players_active": fia_players_active,
        "fia_teams_active": fia_teams_active,
        "total_teams": total_teams,
        "injuries_total": int(non_disp_mask.sum()),
        "injuries_unavailable": injuries_unavailable,
        "injuries_doubtful": injuries_doubtful,
        "injuries_suspended": injuries_suspended,
        "injuries_auto_disciplinary": injuries_auto_disciplinary,
        "injuries_long_term": injuries_long_term,
        "injuries_manual": injuries_manual,
        "diffidati_count": diffidati_count,
        "rigoristi_rank1_count": rigoristi_rank1_count,
        "fotmob_xi_covered": fotmob_xi_covered,
        "budget_asta": budget_asta,
        "num_squadre": num_squadre,
        "num_players": len(df),
    }
    return df, metadata
