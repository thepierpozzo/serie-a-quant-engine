"""Metriche read-only, catalogo indicatori, filtri e ordinamento per la vista Scout OLED."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from engine.coaches import attach_fia_column, format_fia_signed
from engine.ingestion import normalize_player_name_key
from engine.metrics import N_TOT, ROLE_ORDER, detect_current_matchday

SCOUT_INDICATOR_CATEGORIES: tuple[str, ...] = (
    "Principali",
    "Previsionali",
    "Valori di acquisto",
    "Stato attuale",
    "Prestazioni All Time",
)

SCOUT_INDICATOR_CATALOG: list[dict[str, Any]] = [
    # Principali
    {
        "key": "Overall",
        "category": "Principali",
        "label": "Overall",
        "short_label": "OVERALL",
        "col": "Overall",
        "description": "Indice overall assegnato al giocatore per la modalità Classic",
        "fmt": ".1f",
    },
    {
        "key": "Under/Over",
        "category": "Principali",
        "label": "Under/Over",
        "short_label": "U/O",
        "col": "Under/Over",
        "description": "Differenza tra FantaMedia reale e xFM attesa nella stagione corrente: FM - xFM",
        "fmt": "+.2f",
    },
    # Previsionali
    {
        "key": "xMV",
        "category": "Previsionali",
        "label": "xMV",
        "short_label": "xMV",
        "col": "xMV",
        "description": "Media Voto finale attesa",
        "fmt": ".2f",
    },
    {
        "key": "xFM",
        "category": "Previsionali",
        "label": "xFM",
        "short_label": "xFM",
        "col": "xFM",
        "description": "FantaMedia finale attesa",
        "fmt": ".2f",
    },
    {
        "key": "FIA",
        "category": "Previsionali",
        "label": "FIA",
        "short_label": "FIA",
        "col": "FIA",
        "description": "Impatto dell'allenatore sulla FantaMedia dei giocatori nel ruolo",
        "fmt": "fia",
    },
    {
        "key": "xPV",
        "category": "Previsionali",
        "label": "xPV",
        "short_label": "xPV",
        "col": "xPV",
        "description": "Partite a voto attese sull'intera stagione / proiezione su 38 giornate",
        "fmt": ".1f",
    },
    # Valori di acquisto
    {
        "key": "PCA",
        "category": "Valori di acquisto",
        "label": "PCA",
        "short_label": "PCA",
        "col": "PCA",
        "description": "Prezzo consigliato d'asta Classic stimato dal motore",
        "fmt": ".0f",
    },
    {
        "key": "PMA",
        "category": "Valori di acquisto",
        "label": "PMA",
        "short_label": "PMA",
        "col": "PMA",
        "description": "Quotazione / prezzo medio di riferimento Classic",
        "fmt": ".1f",
    },
    # Stato attuale
    {
        "key": "MV",
        "category": "Stato attuale",
        "label": "MV",
        "short_label": "MV",
        "col": "MV",
        "description": "Media dei Voti ottenuti nella stagione",
        "fmt": ".2f",
    },
    {
        "key": "FM",
        "category": "Stato attuale",
        "label": "FM",
        "short_label": "FM",
        "col": "FM",
        "description": "Media dei FantaVoti ottenuti nella stagione",
        "fmt": ".2f",
    },
    {
        "key": "MVnoB",
        "category": "Stato attuale",
        "label": "MVnoB",
        "short_label": "MVnoB",
        "col": "MVnoB",
        "description": "Media Voto nelle sole partite senza bonus/malus",
        "fmt": ".2f",
    },
    {
        "key": "PV",
        "category": "Stato attuale",
        "label": "PV",
        "short_label": "PV",
        "col": "PV",
        "description": "Partite a voto nella stagione",
        "fmt": ".0f",
    },
    {
        "key": "Forma",
        "category": "Stato attuale",
        "label": "Forma",
        "short_label": "FORMA",
        "col": "Forma",
        "description": "FantaMedia recente sulle ultime 5 giornate a voto",
        "fmt": ".2f",
    },
    {
        "key": "Trend",
        "category": "Stato attuale",
        "label": "Trend",
        "short_label": "TREND",
        "col": "Trend",
        "description": "Scostamento tra forma recente e FantaMedia stagionale: Forma - FM",
        "fmt": "+.2f",
    },
    # Prestazioni All Time
    {
        "key": "hMV",
        "category": "Prestazioni All Time",
        "label": "hMV",
        "short_label": "hMV",
        "col": "hMV",
        "description": "Media Voto storica nelle stagioni in Serie A",
        "fmt": ".2f",
    },
    {
        "key": "hFM",
        "category": "Prestazioni All Time",
        "label": "hFM",
        "short_label": "hFM",
        "col": "hFM",
        "description": "FantaMedia storica nelle stagioni in Serie A",
        "fmt": ".2f",
    },
]

SCOUT_INDICATOR_BY_KEY: dict[str, dict[str, Any]] = {
    item["key"]: item for item in SCOUT_INDICATOR_CATALOG
}

_REQUIRED_EMPTY_COLS: tuple[tuple[str, str], ...] = (
    ("Under/Over", "float64"),
    ("xMV", "float64"),
    ("FIA", "float64"),
    ("xPV", "float64"),
    ("PCA", "float64"),
    ("PMA", "float64"),
    ("MVnoB", "float64"),
    ("Forma", "float64"),
    ("Trend", "float64"),
    ("hMV", "float64"),
    ("hFM", "float64"),
    ("Slot", "int64"),
    ("Slot_label", "object"),
    ("PV_pct", "float64"),
    ("xPV_pct", "float64"),
)


def _clean_signed_zero(val: float, eps: float = 1e-6) -> float:
    return 0.0 if abs(val) < eps else val


def format_scout_indicator_value(val: Any, key: str) -> str:
    """Formatta un valore indicatore Scout evitando `NaN` e `'-0.00'`."""
    if val is None or (isinstance(val, (float, np.floating)) and np.isnan(val)):
        return "—"
    try:
        if pd.isna(val):
            return "—"
        num = float(val)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(num):
        return "—"

    if key == "FIA":
        return format_fia_signed(num)

    meta = SCOUT_INDICATOR_BY_KEY.get(key)
    fmt = str(meta["fmt"]) if meta else ".2f"
    if fmt == ".0f":
        return f"{int(round(num))}"
    if fmt.startswith("+"):
        num = _clean_signed_zero(num, eps=0.005)
        if num == 0.0:
            return "0.00"
        return format(num, fmt)
    return format(num, fmt)


def _numeric_col_or_nan(df: pd.DataFrame, col: str) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(np.nan, index=df.index, dtype=float)


def _first_valid_series(df: pd.DataFrame, candidates: Sequence[str], default: float = np.nan) -> pd.Series:
    result = pd.Series(np.nan, index=df.index, dtype=float)
    for col in candidates:
        if col in df.columns:
            result = result.fillna(pd.to_numeric(df[col], errors="coerce"))
    if not np.isnan(default):
        result = result.fillna(float(default))
    return result


def _prepare_id_and_name_keys(df: pd.DataFrame) -> tuple[pd.Series | None, pd.Series | None]:
    id_s: pd.Series | None = None
    if "Id" in df.columns:
        id_s = pd.to_numeric(df["Id"], errors="coerce")
    name_s: pd.Series | None = None
    if "Nome" in df.columns:
        name_s = df["Nome"].astype(str).map(normalize_player_name_key)
    return id_s, name_s


def _map_by_id_then_name(
    target_df: pd.DataFrame,
    by_id: pd.Series | None,
    by_name: pd.Series | None,
) -> pd.Series:
    mapped = pd.Series(np.nan, index=target_df.index, dtype=float)
    t_id, t_name = _prepare_id_and_name_keys(target_df)
    if by_id is not None and not by_id.empty and t_id is not None:
        mapped = t_id.map(by_id)
    if by_name is not None and not by_name.empty and t_name is not None:
        name_mapped = t_name.map(by_name)
        mapped = mapped.fillna(name_mapped)
    return mapped


def _compute_mvnob_series(out: pd.DataFrame, voti_df: pd.DataFrame | None) -> pd.Series:
    if voti_df is None or voti_df.empty or "Voto" not in voti_df.columns:
        return pd.Series(np.nan, index=out.index, dtype=float)

    vg = voti_df.copy()
    voto_num = pd.to_numeric(vg["Voto"], errors="coerce")
    valid_mask = voto_num.notna()
    if "ha_voto" in vg.columns:
        valid_mask = valid_mask & vg["ha_voto"].fillna(False).astype(bool)

    if "Fantavoto" in vg.columns:
        fv_num = pd.to_numeric(vg["Fantavoto"], errors="coerce")
        clean_mask = valid_mask & fv_num.notna() & ((fv_num - voto_num).abs() < 0.01)
    else:
        bonus_cols = [c for c in ("Gf", "Ass", "Rp", "R+", "R-", "Au", "Amm", "Esp", "Gs") if c in vg.columns]
        if not bonus_cols:
            return pd.Series(np.nan, index=out.index, dtype=float)
        clean_mask = valid_mask.copy()
        for col in bonus_cols:
            clean_mask = clean_mask & (pd.to_numeric(vg[col], errors="coerce").fillna(0.0).abs() < 1e-6)

    clean = vg.loc[clean_mask].copy()
    if clean.empty:
        return pd.Series(np.nan, index=out.index, dtype=float)
    clean["_voto"] = voto_num.loc[clean_mask].astype(float)
    v_id, v_name = _prepare_id_and_name_keys(clean)

    by_id: pd.Series | None = None
    if v_id is not None and v_id.notna().any():
        tmp = clean.loc[v_id.notna(), ["_voto"]].copy()
        tmp["_id"] = v_id.loc[v_id.notna()]
        by_id = tmp.groupby("_id")["_voto"].mean()

    by_name: pd.Series | None = None
    if v_name is not None:
        n_valid = v_name.astype(str).str.len() > 0
        if n_valid.any():
            tmp_n = clean.loc[n_valid, ["_voto"]].copy()
            tmp_n["_name_key"] = v_name.loc[n_valid]
            by_name = tmp_n.groupby("_name_key")["_voto"].mean()

    return _map_by_id_then_name(out, by_id, by_name).round(2)


def _compute_forma_last5_series(out: pd.DataFrame, voti_df: pd.DataFrame | None) -> pd.Series:
    if (
        voti_df is None
        or voti_df.empty
        or "G" not in voti_df.columns
        or "Fantavoto" not in voti_df.columns
    ):
        return pd.Series(np.nan, index=out.index, dtype=float)

    vg = voti_df.copy()
    vg["_g"] = pd.to_numeric(vg["G"], errors="coerce")
    vg["_fv"] = pd.to_numeric(vg["Fantavoto"], errors="coerce")
    valid = vg["_g"].notna() & vg["_fv"].notna()
    if "ha_voto" in vg.columns:
        valid = valid & vg["ha_voto"].fillna(False).astype(bool)
    vg = vg.loc[valid].sort_values("_g", kind="stable").copy()
    if vg.empty:
        return pd.Series(np.nan, index=out.index, dtype=float)

    v_id, v_name = _prepare_id_and_name_keys(vg)
    by_id: pd.Series | None = None
    if v_id is not None and v_id.notna().any():
        tmp = vg.loc[v_id.notna(), ["_g", "_fv"]].copy()
        tmp["_id"] = v_id.loc[v_id.notna()]
        last5_id = tmp.groupby("_id", sort=False).tail(5)
        by_id = last5_id.groupby("_id")["_fv"].mean()

    by_name: pd.Series | None = None
    if v_name is not None:
        n_valid = v_name.astype(str).str.len() > 0
        if n_valid.any():
            tmp_n = vg.loc[n_valid, ["_g", "_fv"]].copy()
            tmp_n["_name_key"] = v_name.loc[n_valid]
            last5_n = tmp_n.groupby("_name_key", sort=False).tail(5)
            by_name = last5_n.groupby("_name_key")["_fv"].mean()

    return _map_by_id_then_name(out, by_id, by_name).round(2)


def _compute_storico_means(
    out: pd.DataFrame,
    storico_df: pd.DataFrame | None,
    target_col: str,
    fallback_candidates: Sequence[str],
) -> pd.Series:
    existing = _numeric_col_or_nan(out, target_col)
    if storico_df is None or storico_df.empty:
        return existing

    src_col = next((c for c in fallback_candidates if c in storico_df.columns), None)
    if src_col is None:
        return existing

    st_work = storico_df.copy()
    st_work["_val"] = pd.to_numeric(st_work[src_col], errors="coerce")
    st_work = st_work.loc[st_work["_val"].notna()].copy()
    if st_work.empty:
        return existing

    if "PV" in st_work.columns:
        pv_w = pd.to_numeric(st_work["PV"], errors="coerce").fillna(0.0).clip(lower=0.0)
        st_work["_w"] = np.where(pv_w > 0.0, pv_w, 0.0)
    else:
        st_work["_w"] = 1.0

    def _agg_weighted(frame: pd.DataFrame, key_col: str) -> pd.Series:
        w_pos = frame[frame["_w"] > 0.0]
        if not w_pos.empty:
            num = (w_pos["_val"] * w_pos["_w"]).groupby(w_pos[key_col]).sum()
            den = w_pos["_w"].groupby(w_pos[key_col]).sum()
            weighted = (num / den).replace([np.inf, -np.inf], np.nan)
        else:
            weighted = pd.Series(dtype=float)
        simple = frame.groupby(key_col)["_val"].mean()
        return simple.where(~simple.index.isin(weighted.index), weighted.reindex(simple.index))

    s_id, s_name = _prepare_id_and_name_keys(st_work)
    by_id: pd.Series | None = None
    if s_id is not None and s_id.notna().any():
        tmp = st_work.loc[s_id.notna(), ["_val", "_w"]].copy()
        tmp["_id"] = s_id.loc[s_id.notna()]
        by_id = _agg_weighted(tmp, "_id")

    by_name: pd.Series | None = None
    if s_name is not None:
        n_valid = s_name.astype(str).str.len() > 0
        if n_valid.any():
            tmp_n = st_work.loc[n_valid, ["_val", "_w"]].copy()
            tmp_n["_name_key"] = s_name.loc[n_valid]
            by_name = _agg_weighted(tmp_n, "_name_key")

    from_hist = _map_by_id_then_name(out, by_id, by_name).round(2)
    return existing.fillna(from_hist)


def attach_scout_indicators(
    master_df: pd.DataFrame,
    voti_df: pd.DataFrame | None = None,
    storico_df: pd.DataFrame | None = None,
    league_size: int = 8,
    current_giornata: int | None = None,
) -> pd.DataFrame:
    """Arricchisce una copia di `master_df` con indicatori Scout read-only senza alterare `Overall`/`xFM`."""
    if master_df is None or master_df.empty:
        out_empty = pd.DataFrame() if master_df is None else master_df.copy()
        for col, dtype in _REQUIRED_EMPTY_COLS:
            if col not in out_empty.columns:
                out_empty[col] = pd.Series(dtype=dtype, index=out_empty.index)
        return out_empty

    out = master_df.copy()

    if current_giornata is not None and int(current_giornata) > 0:
        g_now = int(np.clip(int(current_giornata), 1, N_TOT))
    else:
        g_now = int(np.clip(detect_current_matchday(out, voti_df), 1, N_TOT))

    pv_s = _numeric_col_or_nan(out, "PV").fillna(0.0).clip(lower=0.0)
    mv_s = _numeric_col_or_nan(out, "MV").fillna(0.0)
    fm_s = _numeric_col_or_nan(out, "FM").fillna(0.0)
    out["PV"] = pv_s.round().astype(int)
    out["MV"] = mv_s
    out["FM"] = fm_s

    # Preserva Overall e xFM esistenti senza mai alterarne i valori
    if "xFM" not in out.columns:
        out["xFM"] = fm_s
    xfm_s = pd.to_numeric(out["xFM"], errors="coerce").fillna(fm_s)
    if "Overall" not in out.columns:
        out["Overall"] = 50.0
    ov_s = pd.to_numeric(out["Overall"], errors="coerce").fillna(50.0)

    # Under/Over (FM - xFM)
    existing_uo = _numeric_col_or_nan(out, "Under/Over")
    computed_uo = (fm_s - xfm_s).round(2)
    uo_s = existing_uo.fillna(computed_uo)
    out["Under/Over"] = uo_s.where(uo_s.abs() >= 1e-6, 0.0)

    # xMV (fallback MV)
    existing_xmv = _numeric_col_or_nan(out, "xMV")
    out["xMV"] = existing_xmv.fillna(mv_s)

    # FIA read-only tramite engine/coaches.py
    fia_attached = attach_fia_column(out)
    out["FIA"] = fia_attached["FIA"]

    # xPV (proiezione su 38 giornate)
    existing_xpv = _numeric_col_or_nan(out, "xPV")
    if "p_start_auto" in out.columns:
        p_start = pd.to_numeric(out["p_start_auto"], errors="coerce").fillna(
            (pv_s / float(max(g_now, 1))).clip(0.0, 1.0)
        ).clip(0.0, 1.0)
        fallback_xpv = (pv_s + float(N_TOT - g_now) * p_start).clip(0.0, float(N_TOT))
    else:
        fallback_xpv = (pv_s * (float(N_TOT) / float(max(g_now, 1)))).clip(0.0, float(N_TOT))
    xpv_s = existing_xpv.fillna(fallback_xpv).clip(0.0, float(N_TOT)).round(1)
    out["xPV"] = xpv_s

    # PCA & PMA
    out["PCA"] = _first_valid_series(
        out,
        ("PCA", "PCA Classic", "Prezzo Asta (cr)", "Prezzo_Target", "VGP", "Qt.A"),
        default=1.0,
    ).round(1)
    out["PMA"] = _first_valid_series(
        out,
        ("PMA", "PMA Classic", "Qt.A"),
        default=np.nan,
    ).round(1)

    # MVnoB vectorizzato su voti_df (NaN se non disponibile)
    out["MVnoB"] = _compute_mvnob_series(out, voti_df)

    # Salva eventuale indice 0-100 originale prima di esporre Forma su scala FM (ultime 5 gare)
    if "Forma" in out.columns and "Forma_idx" not in out.columns:
        out["Forma_idx"] = pd.to_numeric(out["Forma"], errors="coerce")

    forma_voti = _compute_forma_last5_series(out, voti_df)
    forma_raw = _numeric_col_or_nan(out, "Forma_grezza")
    if "Forma" in out.columns:
        forma_orig = pd.to_numeric(out["Forma"], errors="coerce")
        forma_orig_fm = forma_orig.where(forma_orig <= 20.0, np.nan)
    else:
        forma_orig_fm = pd.Series(np.nan, index=out.index, dtype=float)
    forma_s = forma_voti.fillna(forma_raw).fillna(forma_orig_fm).fillna(fm_s).round(2)
    out["Forma"] = forma_s

    trend_s = (forma_s - fm_s).round(2)
    out["Trend"] = trend_s.where(trend_s.abs() >= 1e-6, 0.0)

    # Prestazioni All Time (hMV / hFM)
    out["hMV"] = _compute_storico_means(out, storico_df, "hMV", ("hMV", "MV", "Mv"))
    out["hFM"] = _compute_storico_means(out, storico_df, "hFM", ("hFM", "FM", "Fm"))

    # Slot per ruolo (1..8, 9 = >8° Slot)
    safe_league_size = max(1, int(league_size))
    roles_s = out["R"].astype(str).str.strip().str.upper() if "R" in out.columns else pd.Series("C", index=out.index)
    names_s = out["Nome"].astype(str) if "Nome" in out.columns else pd.Series("", index=out.index)
    rank_df = pd.DataFrame(
        {
            "_role": roles_s,
            "_ov": ov_s,
            "_xfm": xfm_s,
            "_nome": names_s,
        },
        index=out.index,
    )
    rank_df = rank_df.sort_values(
        by=["_role", "_ov", "_xfm", "_nome"],
        ascending=[True, False, False, True],
        kind="stable",
    )
    rank_in_role = rank_df.groupby("_role", sort=False).cumcount() + 1
    slots_sorted = np.minimum(((rank_in_role.to_numpy() - 1) // safe_league_size) + 1, 9).astype(int)
    slot_series = pd.Series(slots_sorted, index=rank_df.index, dtype=int).reindex(out.index).fillna(9).astype(int)
    out["Slot"] = slot_series
    out["Slot_label"] = [f"{s} SLOT" if s <= 8 else ">8 SLOT" for s in slot_series.tolist()]

    # Percentuali presenze
    out["PV_pct"] = np.clip((pv_s / float(max(g_now, 1))) * 100.0, 0.0, 100.0).round(1)
    out["xPV_pct"] = np.clip((xpv_s / float(N_TOT)) * 100.0, 0.0, 100.0).round(1)

    return out


def filter_and_sort_scout_df(
    df: pd.DataFrame,
    *,
    roles: Sequence[str] | None = None,
    search: str = "",
    slots: Sequence[int] | None = None,
    teams: Sequence[str] | None = None,
    min_pv_pct: float = 0,
    min_xpv_pct: float = 0,
    min_fm: float = 0.0,
    min_xfm: float = 0.0,
    min_mvnob: float = 0.0,
    sort_by: str = "Overall",
    ascending: bool = False,
) -> pd.DataFrame:
    """Applica filtri combinati e ordinamento su DataFrame arricchito da `attach_scout_indicators`."""
    if df is None or df.empty:
        return pd.DataFrame() if df is None else df.copy()

    out = df.copy()

    if roles:
        role_set = {str(r).strip().upper() for r in roles if str(r).strip()}
        if role_set and "R" in out.columns:
            out = out[out["R"].astype(str).str.strip().str.upper().isin(role_set)]

    q = str(search or "").strip().lower()
    if q and "Nome" in out.columns:
        out = out[out["Nome"].astype(str).str.lower().str.contains(q, regex=False)]

    if slots and "Slot" in out.columns:
        slot_set = {int(s) for s in slots if 1 <= int(s) <= 9}
        if slot_set:
            out = out[pd.to_numeric(out["Slot"], errors="coerce").isin(slot_set)]

    if teams and "Squadra" in out.columns:
        team_set = {str(t).strip().lower() for t in teams if str(t).strip()}
        if team_set:
            out = out[out["Squadra"].astype(str).str.strip().str.lower().isin(team_set)]

    if float(min_pv_pct or 0.0) > 0.0 and "PV_pct" in out.columns:
        out = out[pd.to_numeric(out["PV_pct"], errors="coerce").fillna(-1.0) >= float(min_pv_pct)]

    if float(min_xpv_pct or 0.0) > 0.0 and "xPV_pct" in out.columns:
        out = out[pd.to_numeric(out["xPV_pct"], errors="coerce").fillna(-1.0) >= float(min_xpv_pct)]

    if float(min_fm or 0.0) > 0.0 and "FM" in out.columns:
        out = out[pd.to_numeric(out["FM"], errors="coerce").fillna(-1.0) >= float(min_fm)]

    if float(min_xfm or 0.0) > 0.0 and "xFM" in out.columns:
        out = out[pd.to_numeric(out["xFM"], errors="coerce").fillna(-1.0) >= float(min_xfm)]

    if float(min_mvnob or 0.0) > 0.0:
        if "MVnoB" in out.columns:
            mvnb = pd.to_numeric(out["MVnoB"], errors="coerce")
            out = out[mvnb.notna() & (mvnb >= float(min_mvnob))]
        else:
            out = out.iloc[0:0]

    meta = SCOUT_INDICATOR_BY_KEY.get(str(sort_by))
    sort_col = str(meta["col"]) if meta else "Overall"
    if sort_col not in out.columns:
        sort_col = "Overall" if "Overall" in out.columns else out.columns[0]

    tie_col = "xFM" if sort_col == "Overall" else "Overall"
    if tie_col in out.columns and tie_col != sort_col:
        out = out.sort_values(
            by=[sort_col, tie_col],
            ascending=[bool(ascending), False],
            na_position="last",
            kind="stable",
        )
    else:
        out = out.sort_values(
            by=[sort_col],
            ascending=[bool(ascending)],
            na_position="last",
            kind="stable",
        )

    return out.reset_index(drop=True)
