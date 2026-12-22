"""Arricchimento statistiche classiche e costruzione scheda giocatore / griglia presenze."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from engine.ingestion import canonical_team_name, normalize_player_name_key
from engine.injuries import STATO_DISPONIBILE, format_injury_badge, is_definitely_unavailable
from engine.lineup_optimizer import VALID_MODULES
from engine.metrics import N_TOT, PRIOR_SIGMA_FM, ROLE_ORDER, compute_availability_columns, detect_current_matchday
from engine.trade_engine import compute_perceived_value


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return default
    try:
        out = float(val)
        return out if np.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    return int(round(_safe_float(val, float(default))))


def _to_bool_or_none(val: Any) -> bool | None:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(int(val) != 0)
    s = str(val).strip().lower()
    if s in ("true", "1", "si", "sì", "yes", "y", "t"):
        return True
    if s in ("false", "0", "no", "n", "f"):
        return False
    return None


def _resolve_int_series(df: pd.DataFrame, candidates: tuple[str, ...]) -> pd.Series:
    for col in candidates:
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce").fillna(0).clip(lower=0).round().astype(int)
    return pd.Series(0, index=df.index, dtype=int)


def enrich_classic_stats_columns(
    df: pd.DataFrame,
    current_g: int | None = None,
) -> pd.DataFrame:
    """Assicura `giornate_giocate`, `pv_ratio`, `titolarita_pct` e colonne display classiche (`PV/G`, `Tit%`, `Gol`, `Ass`, `Amm`, `Esp`, `Gs`)."""
    out = df.copy()
    if out.empty:
        for col, dtype in (
            ("giornate_giocate", int),
            ("pv_ratio", float),
            ("titolarita_pct", float),
            ("PV/G", object),
            ("Tit%", float),
            ("Gol", int),
            ("Ass", int),
            ("Amm", int),
            ("Esp", int),
            ("Gs", int),
        ):
            if col not in out.columns:
                out[col] = pd.Series(dtype=dtype, index=out.index)
        return out

    if current_g is not None:
        g_now = int(np.clip(int(current_g), 1, N_TOT))
    elif "giornate_giocate" in out.columns:
        raw_g = pd.to_numeric(out["giornate_giocate"], errors="coerce").dropna()
        g_now = int(np.clip(int(raw_g.max()), 1, N_TOT)) if not raw_g.empty else detect_current_matchday(out)
    else:
        g_now = detect_current_matchday(out)

    if not {"giornate_giocate", "pv_ratio", "titolarita_pct"}.issubset(out.columns):
        avail_df = compute_availability_columns(out, current_g=g_now)
        for col in ("giornate_giocate", "pv_ratio", "titolarita_pct"):
            if col not in out.columns:
                out[col] = avail_df[col]

    pv_s = _resolve_int_series(out, ("PV", "Pv"))
    g_s = pd.to_numeric(out["giornate_giocate"], errors="coerce").fillna(g_now).clip(lower=1).astype(int)
    tit_s = pd.to_numeric(out["titolarita_pct"], errors="coerce").fillna(0.0).clip(0.0, 100.0).round(1)

    out["PV/G"] = [f"{int(p)}/{int(g)}" for p, g in zip(pv_s.to_numpy(), g_s.to_numpy())]
    out["Tit%"] = tit_s
    out["Gol"] = _resolve_int_series(out, ("Gf", "Gol", "goals"))
    out["Ass"] = _resolve_int_series(out, ("Ass", "Assist", "assists"))
    out["Amm"] = _resolve_int_series(out, ("Amm", "ammonizioni", "yellow_cards"))
    out["Esp"] = _resolve_int_series(out, ("Esp", "red_cards"))
    out["Gs"] = _resolve_int_series(out, ("Gs",))
    return out


def _detect_starter_mode(voti_df: pd.DataFrame) -> tuple[bool, str | None]:
    """Rileva se `voti_giornate_df` distingue esplicitamente Titolare vs Subentrato."""
    for col in ("titolare", "is_starter", "stato_presenza", "subentrato"):
        if col in voti_df.columns and voti_df[col].notna().any():
            return True, col
    return False, None


def _build_tooltip(g: int, status_label: str, row: Mapping[str, Any] | None) -> str:
    if row is None:
        return f"{g}a giornata: {status_label}"

    parts: list[str] = [f"{g}a giornata: {status_label}"]
    voto_raw = row.get("Voto")
    fv_raw = row.get("Fantavoto")
    if voto_raw is not None and pd.notna(voto_raw):
        parts.append(f"Voto {float(voto_raw):.1f}")
    elif str(row.get("Voto_raw", "")).strip():
        parts.append(f"Voto {str(row.get('Voto_raw')).strip()}")
    if fv_raw is not None and pd.notna(fv_raw):
        parts.append(f"FV {float(fv_raw):.1f}")

    bonus_bits: list[str] = []
    gf = _safe_int(row.get("Gf"), 0)
    ass = _safe_int(row.get("Ass"), 0)
    gs = _safe_int(row.get("Gs"), 0)
    amm = _safe_int(row.get("Amm"), 0)
    esp = _safe_int(row.get("Esp"), 0)
    au = _safe_int(row.get("Au"), 0)
    if gf > 0:
        bonus_bits.append(f"⚽ {gf}")
    if ass > 0:
        bonus_bits.append(f"👟 {ass}")
    if gs > 0:
        bonus_bits.append(f"GS {gs}")
    if amm > 0:
        bonus_bits.append(f"🟨 {amm}")
    if esp > 0:
        bonus_bits.append(f"🟥 {esp}")
    if au > 0:
        bonus_bits.append(f"AG {au}")
    if bonus_bits:
        parts.append(" ".join(bonus_bits))
    return " · ".join(parts)


def build_player_matchday_grid(
    player_row: Mapping[str, Any] | pd.Series,
    voti_giornate_df: pd.DataFrame | None = None,
    current_g: int | None = None,
) -> dict[str, Any]:
    """Costruisce la griglia presenze giornata per giornata (`1a..Na`) senza mai inventare dati.

    Se `voti_giornate_df` contiene colonne di titolarità (`titolare`, `is_starter`,
    `stato_presenza`, `subentrato`), usa i 3 stati: `Titolare` (green), `Subentrato` (blue),
    `Non ha giocato` (gray). Altrimenti usa il fallback onesto dai voti Excel:
    `A voto` (green), `S.V. / Subentrato` (blue), `Assente` (gray).
    """
    rec: Mapping[str, Any] = player_row.to_dict() if isinstance(player_row, pd.Series) else player_row
    nome = str(rec.get("Nome", "")).strip()
    pid_raw = rec.get("Id")
    pid = _safe_int(pid_raw, -1) if pid_raw is not None and pd.notna(pid_raw) else -1

    row_g = _safe_int(rec.get("giornate_giocate"), 0)
    if current_g is not None and current_g > 0:
        total_g = int(np.clip(int(current_g), 1, N_TOT))
    elif row_g > 0:
        total_g = int(np.clip(row_g, 1, N_TOT))
    else:
        total_g = 0

    if voti_giornate_df is None or voti_giornate_df.empty or "G" not in voti_giornate_df.columns:
        return {
            "has_data": False,
            "has_starter_split": False,
            "total_g": total_g,
            "cells": [],
            "counts": {"green": 0, "blue": 0, "gray": 0},
            "legend": {
                "green": "A voto",
                "blue": "S.V. / Subentrato",
                "gray": "Assente",
            },
        }

    vg = voti_giornate_df.copy()
    vg["_G"] = pd.to_numeric(vg["G"], errors="coerce")
    vg = vg.dropna(subset=["_G"]).copy()
    if vg.empty:
        return {
            "has_data": False,
            "has_starter_split": False,
            "total_g": total_g,
            "cells": [],
            "counts": {"green": 0, "blue": 0, "gray": 0},
            "legend": {
                "green": "A voto",
                "blue": "S.V. / Subentrato",
                "gray": "Assente",
            },
        }

    max_vg_g = int(np.clip(int(vg["_G"].max()), 1, N_TOT))
    total_g = max(total_g, max_vg_g)
    has_starter_split, starter_col = _detect_starter_mode(vg)

    # Match giocatore: Id -> Nome lower -> chiave normalizzata
    sub = pd.DataFrame()
    if pid > 0 and "Id" in vg.columns:
        id_num = pd.to_numeric(vg["Id"], errors="coerce")
        sub = vg[id_num == pid]
    if sub.empty and nome and "Nome" in vg.columns:
        sub = vg[vg["Nome"].astype(str).str.strip().str.lower() == nome.lower()]
    if sub.empty and nome and "Nome" in vg.columns:
        target_norm = normalize_player_name_key(nome)
        if target_norm:
            norm_s = vg["Nome"].astype(str).map(normalize_player_name_key)
            sub = vg[norm_s == target_norm]

    by_g: dict[int, dict[str, Any]] = {}
    if not sub.empty:
        sub_sorted = sub.sort_values("_G")
        for r in sub_sorted.to_dict(orient="records"):
            g_int = int(r["_G"])
            by_g[g_int] = r

    if has_starter_split:
        legend = {
            "green": "Titolare",
            "blue": "Subentrato",
            "gray": "Non ha giocato",
        }
    else:
        legend = {
            "green": "A voto",
            "blue": "S.V. / Subentrato",
            "gray": "Assente",
        }

    cells: list[dict[str, Any]] = []
    counts = {"green": 0, "blue": 0, "gray": 0}

    for g_idx in range(1, total_g + 1):
        row_g_data = by_g.get(g_idx)
        color_key = "gray"
        voto_val: float | None = None
        fv_val: float | None = None

        if row_g_data is not None:
            raw_v = row_g_data.get("Voto")
            raw_fv = row_g_data.get("Fantavoto")
            voto_val = float(raw_v) if raw_v is not None and pd.notna(raw_v) else None
            fv_val = float(raw_fv) if raw_fv is not None and pd.notna(raw_fv) else None

            if has_starter_split and starter_col is not None:
                raw_st = row_g_data.get(starter_col)
                if starter_col == "stato_presenza":
                    st_low = str(raw_st or "").strip().lower()
                    if "titol" in st_low or "start" in st_low:
                        color_key = "green"
                    elif "sub" in st_low or "bench" in st_low or "panch" in st_low:
                        color_key = "blue"
                    else:
                        color_key = "gray"
                elif starter_col == "subentrato":
                    sub_flag = _to_bool_or_none(raw_st)
                    ha_v = _to_bool_or_none(row_g_data.get("ha_voto"))
                    if sub_flag is True:
                        color_key = "blue"
                    elif sub_flag is False and (ha_v is not False):
                        color_key = "green"
                    else:
                        color_key = "gray"
                else:
                    st_flag = _to_bool_or_none(raw_st)
                    if st_flag is True:
                        color_key = "green"
                    elif st_flag is False:
                        is_sv_flag = _to_bool_or_none(row_g_data.get("is_sv"))
                        ha_v = _to_bool_or_none(row_g_data.get("ha_voto"))
                        if is_sv_flag is True or ha_v is True or voto_val is not None:
                            color_key = "blue"
                        else:
                            color_key = "gray"
                    else:
                        color_key = "gray"
            else:
                ha_v = _to_bool_or_none(row_g_data.get("ha_voto"))
                is_sv_flag = _to_bool_or_none(row_g_data.get("is_sv"))
                if ha_v is None:
                    ha_v = voto_val is not None
                if is_sv_flag is True:
                    color_key = "blue"
                elif ha_v is True:
                    color_key = "green"
                else:
                    color_key = "gray"

        status_label = legend[color_key]
        counts[color_key] += 1
        cells.append(
            {
                "g": g_idx,
                "label": f"{g_idx}a",
                "status": status_label,
                "color_key": color_key,
                "tooltip": _build_tooltip(g_idx, status_label, row_g_data),
                "voto": voto_val,
                "fantavoto": fv_val,
            }
        )

    return {
        "has_data": True,
        "has_starter_split": has_starter_split,
        "total_g": total_g,
        "cells": cells,
        "counts": counts,
        "legend": legend,
    }


def build_player_card_data(
    player_row: Mapping[str, Any] | pd.Series,
    voti_giornate_df: pd.DataFrame | None = None,
    current_g: int | None = None,
) -> dict[str, Any]:
    """Assembla i dati KPI 2×3 e la griglia presenze per la scheda giocatore compatta."""
    rec: Mapping[str, Any] = player_row.to_dict() if isinstance(player_row, pd.Series) else player_row
    nome = str(rec.get("Nome", "")).strip()
    ruolo = str(rec.get("R", "")).strip().upper()
    squadra = str(rec.get("Squadra", "")).strip()

    pv = _safe_int(rec.get("PV", rec.get("Pv", 0)), 0)
    raw_g = _safe_int(rec.get("giornate_giocate"), 0)
    if current_g is not None and current_g > 0:
        g_now = int(np.clip(int(current_g), 1, N_TOT))
    elif raw_g > 0:
        g_now = int(np.clip(raw_g, 1, N_TOT))
    else:
        g_now = max(pv, 1)

    if "titolarita_pct" in rec and rec.get("titolarita_pct") is not None and pd.notna(rec.get("titolarita_pct")):
        tit_pct = float(np.clip(_safe_float(rec.get("titolarita_pct"), 0.0), 0.0, 100.0))
    else:
        tmp_df = pd.DataFrame([dict(rec)])
        tit_pct = float(compute_availability_columns(tmp_df, current_g=g_now)["titolarita_pct"].iloc[0])

    grid = build_player_matchday_grid(rec, voti_giornate_df=voti_giornate_df, current_g=g_now)
    stato_i = str(rec.get("stato_infermeria", STATO_DISPONIBILE) or STATO_DISPONIBILE)
    stop_i = _safe_int(rec.get("giornate_stop"), 0)

    return {
        "nome": nome,
        "ruolo": ruolo,
        "squadra": squadra,
        "pv": pv,
        "giornate_giocate": g_now,
        "pv_label": f"{pv}/{g_now}",
        "titolarita_pct": round(tit_pct, 1),
        "gol": _safe_int(rec.get("Gf", rec.get("Gol", 0)), 0),
        "assist": _safe_int(rec.get("Ass", rec.get("Assist", 0)), 0),
        "gialli": _safe_int(rec.get("Amm", rec.get("ammonizioni", 0)), 0),
        "rossi": _safe_int(rec.get("Esp", 0), 0),
        "gs": _safe_int(rec.get("Gs", 0), 0),
        "overall": round(_safe_float(rec.get("Overall"), 0.0), 1),
        "fm": round(_safe_float(rec.get("FM", rec.get("Fm", 0.0)), 0.0), 2),
        "xfm": round(_safe_float(rec.get("xFM"), 0.0), 2),
        "mv": round(_safe_float(rec.get("MV", rec.get("Mv", 0.0)), 0.0), 2),
        "xmv": round(_safe_float(rec.get("xMV"), 0.0), 2),
        "titolarita_tag": str(rec.get("titolarita_tag", "") or ""),
        "rigorista_badge": str(rec.get("rigorista_badge", "") or ""),
        "infermeria_badge": format_injury_badge(stato_i, stop_i),
        "matchday_grid": grid,
    }


def _resolve_player_row(df: pd.DataFrame, player_name: str) -> pd.Series:
    """Risolve una riga giocatore per match esatto, case-insensitive o chiave normalizzata."""
    target = str(player_name or "").strip()
    if not target:
        raise ValueError("Il nome del giocatore non può essere vuoto.")

    names_s = df["Nome"].astype(str).str.strip()
    exact = df[names_s == target]
    if not exact.empty:
        return exact.iloc[0]

    low_match = df[names_s.str.lower() == target.lower()]
    if not low_match.empty:
        return low_match.iloc[0]

    target_key = normalize_player_name_key(target)
    if target_key:
        norm_match = df[names_s.map(normalize_player_name_key) == target_key]
        if not norm_match.empty:
            return norm_match.iloc[0]

    raise ValueError(f"Giocatore '{target}' non trovato nel listone.")


def _opt_float(row: Mapping[str, Any] | pd.Series, col: str) -> float | None:
    if col not in row:
        return None
    val = row[col]
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    try:
        out = float(val)
        return out if np.isfinite(out) else None
    except (TypeError, ValueError):
        return None


def compute_mv_no_bonus(
    voti_df: pd.DataFrame | None,
    player_name: str,
    squadra: str | None = None,
    player_id: int | None = None,
) -> float | None:
    """Calcola la Media Voto (`MVnoB`) nelle sole giornate a voto senza bonus/malus.

    Se `voti_df` contiene sia `Voto` che `Fantavoto`, seleziona le righe con
    `abs(Fantavoto - Voto) < 0.01`. Altrimenti verifica che le colonne evento
    (`Gf`, `Ass`, `Rp`, `R+`, `R-`, `Au`, `Amm`, `Esp`, `Gs`) siano tutte pari a `0`.
    Restituisce `None` se `voti_df` è assente o non ci sono partite idonee.
    """
    if voti_df is None or voti_df.empty or "Voto" not in voti_df.columns:
        return None

    work = voti_df.copy()
    mask = pd.Series(False, index=work.index)
    if player_id is not None and int(player_id) > 0 and "Id" in work.columns:
        ids = pd.to_numeric(work["Id"], errors="coerce").fillna(-1).astype(int)
        mask = mask | (ids == int(player_id))

    target_name = str(player_name or "").strip()
    if target_name and "Nome" in work.columns:
        names_s = work["Nome"].astype(str).str.strip()
        target_key = normalize_player_name_key(target_name)
        name_mask = names_s.str.lower() == target_name.lower()
        if target_key:
            name_mask = name_mask | (names_s.map(normalize_player_name_key) == target_key)
        mask = mask | name_mask

    sub = work[mask].copy()
    if sub.empty:
        return None

    if squadra and "Squadra" in sub.columns:
        sq_target = canonical_team_name(str(squadra).strip()).lower()
        sq_match = sub[
            sub["Squadra"].astype(str).map(lambda s: canonical_team_name(s.strip()).lower() == sq_target)
        ]
        if not sq_match.empty:
            sub = sq_match

    voto_num = pd.to_numeric(sub["Voto"], errors="coerce")
    valid_mask = voto_num.notna()
    if "ha_voto" in sub.columns:
        valid_mask = valid_mask & sub["ha_voto"].fillna(False).astype(bool)
    sub = sub[valid_mask].copy()
    if sub.empty:
        return None

    voto_num = pd.to_numeric(sub["Voto"], errors="coerce")
    if "Fantavoto" in sub.columns:
        fv_num = pd.to_numeric(sub["Fantavoto"], errors="coerce")
        clean_mask = fv_num.notna() & ((fv_num - voto_num).abs() < 0.01)
    else:
        bonus_cols = [c for c in ("Gf", "Ass", "Rp", "R+", "R-", "Au", "Amm", "Esp", "Gs") if c in sub.columns]
        if not bonus_cols:
            return None
        clean_mask = pd.Series(True, index=sub.index)
        for col in bonus_cols:
            clean_mask = clean_mask & (pd.to_numeric(sub[col], errors="coerce").fillna(0.0).abs() < 1e-6)

    eligible_voti = voto_num[clean_mask].dropna()
    if eligible_voti.empty:
        return None
    return round(float(eligible_voti.mean()), 2)


def _historical_fm_vs_opponent(
    voti_df: pd.DataFrame | None,
    player_name: str,
    opponent: str,
    player_id: int | None = None,
) -> float | None:
    """Calcola la media FM storica contro uno specifico avversario se presente in `voti_df`."""
    if voti_df is None or voti_df.empty or not opponent or opponent in ("—", "-"):
        return None
    opp_col = next((c for c in ("Avversario", "avversario", "Opponent", "opponent") if c in voti_df.columns), None)
    if opp_col is None or "Fantavoto" not in voti_df.columns:
        return None

    opp_clean = re.sub(r"^(?:vs\.?\s*|@\s*)", "", str(opponent).strip(), flags=re.IGNORECASE)
    opp_clean = re.sub(r"\s*\([CT]\)\s*$", "", opp_clean, flags=re.IGNORECASE).strip()
    if not opp_clean:
        return None
    opp_key = canonical_team_name(opp_clean).lower()

    work = voti_df.copy()
    p_mask = pd.Series(False, index=work.index)
    if player_id is not None and int(player_id) > 0 and "Id" in work.columns:
        p_mask = p_mask | (pd.to_numeric(work["Id"], errors="coerce").fillna(-1).astype(int) == int(player_id))
    if player_name and "Nome" in work.columns:
        t_key = normalize_player_name_key(player_name)
        p_mask = p_mask | (work["Nome"].astype(str).map(normalize_player_name_key) == t_key)

    sub = work[p_mask].copy()
    if sub.empty:
        return None
    o_mask = sub[opp_col].astype(str).map(lambda s: canonical_team_name(s.strip()).lower() == opp_key)
    sub = sub[o_mask]
    if sub.empty:
        return None
    fv = pd.to_numeric(sub["Fantavoto"], errors="coerce").dropna()
    return round(float(fv.mean()), 2) if not fv.empty else None


def compare_two_players(
    master_df: pd.DataFrame,
    player_a: str,
    player_b: str,
    voti_df: pd.DataFrame | None = None,
    calendario_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Confronta due giocatori 1 vs 1 restituendo card, righe simmetriche, metriche diff, radar e verdetto."""
    if master_df is None or master_df.empty or "Nome" not in master_df.columns:
        raise ValueError("Dataset listone vuoto o privo della colonna 'Nome'.")

    work_df = master_df.copy().reset_index(drop=True)
    current_g = detect_current_matchday(work_df, voti_df)
    work_df = enrich_classic_stats_columns(work_df, current_g=current_g)
    if "V_percepito" not in work_df.columns:
        work_df["V_percepito"] = compute_perceived_value(work_df)
    if "FIA" not in work_df.columns:
        from engine.coaches import attach_fia_column

        work_df = attach_fia_column(work_df)

    row_a = _resolve_player_row(work_df, player_a)
    row_b = _resolve_player_row(work_df, player_b)

    card_a = build_player_card_data(row_a, voti_giornate_df=voti_df, current_g=current_g)
    card_b = build_player_card_data(row_b, voti_giornate_df=voti_df, current_g=current_g)

    name_a = card_a["nome"]
    name_b = card_b["nome"]
    role_a = card_a["ruolo"]
    role_b = card_b["ruolo"]
    same_role = role_a == role_b
    has_gk = role_a == "P" or role_b == "P"

    def _winner_for(
        val_a: float | None,
        val_b: float | None,
        *,
        higher_is_better: bool = True,
        tol: float = 1e-6,
    ) -> tuple[str, str]:
        if val_a is None or val_b is None:
            return "nd", "N/D"
        diff = val_a - val_b
        if abs(diff) <= tol:
            return "tie", "Pari"
        a_wins = (diff > 0) if higher_is_better else (diff < 0)
        return ("A", name_a) if a_wins else ("B", name_b)

    def _add_metric(
        metrics_out: list[dict[str, Any]],
        key: str,
        label: str,
        val_a: float | None,
        val_b: float | None,
        *,
        display_a: str | None = None,
        display_b: str | None = None,
        fmt: str = ".2f",
        delta_fmt: str | None = None,
        delta_suffix: str = "",
        higher_is_better: bool = True,
        tol: float = 1e-6,
    ) -> None:
        disp_a = display_a if display_a is not None else (f"{val_a:{fmt}}" if val_a is not None else "—")
        disp_b = display_b if display_b is not None else (f"{val_b:{fmt}}" if val_b is not None else "—")
        if val_a is not None and val_b is not None:
            delta_val: float | None = round(float(val_a - val_b), 4)
            dfmt = delta_fmt if delta_fmt is not None else f"+{fmt}"
            delta_disp = f"{delta_val:{dfmt}}{delta_suffix}"
        else:
            delta_val = None
            delta_disp = "—"
        winner, winner_name = _winner_for(val_a, val_b, higher_is_better=higher_is_better, tol=tol)
        metrics_out.append(
            {
                "key": key,
                "label": label,
                "val_a": round(float(val_a), 4) if val_a is not None else None,
                "val_b": round(float(val_b), 4) if val_b is not None else None,
                "display_a": disp_a,
                "display_b": disp_b,
                "delta": delta_val,
                "delta_display": delta_disp,
                "higher_is_better": higher_is_better,
                "winner": winner,
                "winner_name": winner_name,
            }
        )

    forma_a = _opt_float(row_a, "Forma")
    forma_b = _opt_float(row_b, "Forma")
    forma_a_val = forma_a if forma_a is not None else 50.0
    forma_b_val = forma_b if forma_b is not None else 50.0

    sigma_a = _opt_float(row_a, "sigma_FM")
    sigma_b = _opt_float(row_b, "sigma_FM")
    sigma_a_val = sigma_a if sigma_a is not None else float(PRIOR_SIGMA_FM.get(role_a, 1.35))
    sigma_b_val = sigma_b if sigma_b is not None else float(PRIOR_SIGMA_FM.get(role_b, 1.35))

    vperc_a = _opt_float(row_a, "V_percepito")
    vperc_b = _opt_float(row_b, "V_percepito")
    vperc_a_val = vperc_a if vperc_a is not None else 0.0
    vperc_b_val = vperc_b if vperc_b is not None else 0.0

    metrics: list[dict[str, Any]] = []
    _add_metric(metrics, "Overall", "Overall", card_a["overall"], card_b["overall"], fmt=".1f", delta_fmt="+.1f", tol=0.05)
    _add_metric(metrics, "xFM", "xFM", card_a["xfm"], card_b["xfm"], fmt=".2f", delta_fmt="+.2f", tol=0.005)
    _add_metric(metrics, "FM", "FM", card_a["fm"], card_b["fm"], fmt=".2f", delta_fmt="+.2f", tol=0.005)
    _add_metric(metrics, "MV", "MV", card_a["mv"], card_b["mv"], fmt=".2f", delta_fmt="+.2f", tol=0.005)
    _add_metric(
        metrics,
        "PV/G",
        "PV/G",
        float(card_a["pv"]),
        float(card_b["pv"]),
        display_a=card_a["pv_label"],
        display_b=card_b["pv_label"],
        delta_fmt="+.0f",
        delta_suffix=" PV",
        tol=0.1,
    )
    _add_metric(
        metrics,
        "titolarita_pct",
        "Titolarità %",
        card_a["titolarita_pct"],
        card_b["titolarita_pct"],
        display_a=f"{card_a['titolarita_pct']:.1f}%",
        display_b=f"{card_b['titolarita_pct']:.1f}%",
        delta_fmt="+.1f",
        delta_suffix="%",
        tol=0.1,
    )
    _add_metric(
        metrics,
        "Gol",
        "Gol",
        float(card_a["gol"]),
        float(card_b["gol"]),
        display_a=str(card_a["gol"]),
        display_b=str(card_b["gol"]),
        delta_fmt="+.0f",
        tol=0.1,
    )
    _add_metric(
        metrics,
        "Assist",
        "Assist",
        float(card_a["assist"]),
        float(card_b["assist"]),
        display_a=str(card_a["assist"]),
        display_b=str(card_b["assist"]),
        delta_fmt="+.0f",
        tol=0.1,
    )

    if has_gk:
        _add_metric(
            metrics,
            "Gs",
            "Gol Subiti (Gs)",
            float(card_a["gs"]),
            float(card_b["gs"]),
            display_a=str(card_a["gs"]),
            display_b=str(card_b["gs"]),
            delta_fmt="+.0f",
            higher_is_better=False,
            tol=0.1,
        )
        if "xGA" in work_df.columns:
            xga_a = _opt_float(row_a, "xGA")
            xga_b = _opt_float(row_b, "xGA")
            if xga_a is not None or xga_b is not None:
                _add_metric(metrics, "xGA", "xGA", xga_a, xga_b, fmt=".2f", delta_fmt="+.2f", higher_is_better=False, tol=0.01)

    for adv_col, adv_label in (("xG", "xG"), ("xA", "xA")):
        if adv_col in work_df.columns:
            va = _opt_float(row_a, adv_col)
            vb = _opt_float(row_b, adv_col)
            if va is not None or vb is not None:
                _add_metric(metrics, adv_col, adv_label, va, vb, fmt=".2f", delta_fmt="+.2f", tol=0.01)

    _add_metric(metrics, "Forma", "Forma", forma_a_val, forma_b_val, fmt=".1f", delta_fmt="+.1f", tol=0.1)
    _add_metric(
        metrics,
        "sigma_FM",
        "Volatilità (σ FM)",
        sigma_a_val,
        sigma_b_val,
        fmt=".2f",
        delta_fmt="+.2f",
        higher_is_better=False,
        tol=0.01,
    )
    _add_metric(metrics, "V_percepito", "V_percepito", vperc_a_val, vperc_b_val, fmt=".1f", delta_fmt="+.1f", tol=0.1)

    if "Qt.A" in work_df.columns:
        qta_a = _opt_float(row_a, "Qt.A")
        qta_b = _opt_float(row_b, "Qt.A")
        if qta_a is not None or qta_b is not None:
            _add_metric(
                metrics,
                "Qt.A",
                "Qt.A",
                qta_a,
                qta_b,
                display_a=f"{int(round(qta_a))}" if qta_a is not None else "—",
                display_b=f"{int(round(qta_b))}" if qta_b is not None else "—",
                delta_fmt="+.0f",
                tol=0.1,
            )

    wins = {
        "A": sum(1 for m in metrics if m["winner"] == "A"),
        "B": sum(1 for m in metrics if m["winner"] == "B"),
        "tie": sum(1 for m in metrics if m["winner"] == "tie"),
    }

    # Profilo normalizzato 0-100 per radar chart
    active_xfm = pd.to_numeric(work_df.get("xFM"), errors="coerce") if "xFM" in work_df.columns else pd.Series(dtype=float)
    if "PV" in work_df.columns:
        active_xfm = active_xfm[pd.to_numeric(work_df["PV"], errors="coerce").fillna(0) > 0]
    active_xfm = active_xfm.dropna()
    if len(active_xfm) >= 2:
        xfm_lo = float(np.percentile(active_xfm, 5))
        xfm_hi = float(np.percentile(active_xfm, 99))
    else:
        xfm_lo, xfm_hi = 4.5, 9.0
    xfm_span = max(xfm_hi - xfm_lo, 0.5)

    def _norm_ov(val: float) -> float:
        return round(float(np.clip((val - 40.0) / 59.0 * 100.0, 0.0, 100.0)), 1)

    def _norm_xfm(val: float) -> float:
        return round(float(np.clip((val - xfm_lo) / xfm_span * 100.0, 0.0, 100.0)), 1)

    def _norm_constancy(sigma: float) -> float:
        return round(float(np.clip((2.8 - sigma) / (2.8 - 0.5) * 100.0, 0.0, 100.0)), 1)

    normalized_profile: list[dict[str, Any]] = [
        {"axis": "Overall", "a": _norm_ov(card_a["overall"]), "b": _norm_ov(card_b["overall"])},
        {"axis": "Rendimento (xFM)", "a": _norm_xfm(card_a["xfm"]), "b": _norm_xfm(card_b["xfm"])},
        {"axis": "Titolarità", "a": round(float(np.clip(card_a["titolarita_pct"], 0.0, 100.0)), 1), "b": round(float(np.clip(card_b["titolarita_pct"], 0.0, 100.0)), 1)},
        {"axis": "Forma", "a": round(float(np.clip(forma_a_val, 0.0, 100.0)), 1), "b": round(float(np.clip(forma_b_val, 0.0, 100.0)), 1)},
        {"axis": "Costanza", "a": _norm_constancy(sigma_a_val), "b": _norm_constancy(sigma_b_val)},
        {"axis": "Valore Mercato", "a": round(float(np.clip(vperc_a_val, 0.0, 100.0)), 1), "b": round(float(np.clip(vperc_b_val, 0.0, 100.0)), 1)},
    ]

    # Calcolo verdetto deterministico (Sicurezza, Upside, Complessivo)
    pv_ratio_a = float(np.clip(card_a["pv"] / float(max(card_a["giornate_giocate"], 1)), 0.0, 1.0))
    pv_ratio_b = float(np.clip(card_b["pv"] / float(max(card_b["giornate_giocate"], 1)), 0.0, 1.0))
    stato_a = str(row_a.get("stato_infermeria", STATO_DISPONIBILE) or STATO_DISPONIBILE)
    stato_b = str(row_b.get("stato_infermeria", STATO_DISPONIBILE) or STATO_DISPONIBILE)
    inj_pen_a = 0.0 if stato_a == STATO_DISPONIBILE else (6.0 if "dubbio" in stato_a.lower() else 18.0)
    inj_pen_b = 0.0 if stato_b == STATO_DISPONIBILE else (6.0 if "dubbio" in stato_b.lower() else 18.0)

    safety_a = 0.45 * card_a["titolarita_pct"] + 0.30 * (pv_ratio_a * 100.0) + 0.25 * _norm_constancy(sigma_a_val) - inj_pen_a
    safety_b = 0.45 * card_b["titolarita_pct"] + 0.30 * (pv_ratio_b * 100.0) + 0.25 * _norm_constancy(sigma_b_val) - inj_pen_b
    safety_winner, safety_winner_name = _winner_for(safety_a, safety_b, higher_is_better=True, tol=1.5)
    if safety_winner == "A":
        safety_text = (
            f"Vince **{name_a}** (Tit. {card_a['titolarita_pct']:.0f}% vs {card_b['titolarita_pct']:.0f}%, "
            f"PV {card_a['pv_label']} vs {card_b['pv_label']}, σ {sigma_a_val:.2f} vs {sigma_b_val:.2f})."
        )
    elif safety_winner == "B":
        safety_text = (
            f"Vince **{name_b}** (Tit. {card_b['titolarita_pct']:.0f}% vs {card_a['titolarita_pct']:.0f}%, "
            f"PV {card_b['pv_label']} vs {card_a['pv_label']}, σ {sigma_b_val:.2f} vs {sigma_a_val:.2f})."
        )
    else:
        safety_text = (
            f"Equilibrio sostanziale (Tit. {card_a['titolarita_pct']:.0f}% vs {card_b['titolarita_pct']:.0f}%, "
            f"σ {sigma_a_val:.2f} vs {sigma_b_val:.2f})."
        )

    def _upside_score(card: dict[str, Any], row: pd.Series, forma_v: float, role: str) -> float:
        pv_eff = max(float(card["pv"]), 1.0)
        base = 0.50 * _norm_xfm(card["xfm"]) + 0.20 * float(np.clip(forma_v, 0.0, 100.0))
        if role == "P":
            gs_rate = card["gs"] / pv_eff
            clean_bonus = float(np.clip((2.2 - gs_rate) / 1.8 * 100.0, 0.0, 100.0))
            return base + 0.30 * clean_bonus
        xg_val = _opt_float(row, "xG")
        xa_val = _opt_float(row, "xA")
        if xg_val is not None or xa_val is not None:
            exp_bonus_pg = (3.0 * (xg_val or 0.0) + (xa_val or 0.0)) / pv_eff
        else:
            exp_bonus_pg = (3.0 * card["gol"] + card["assist"]) / pv_eff
        bonus_score = float(np.clip(exp_bonus_pg / 2.2 * 100.0, 0.0, 100.0))
        return base + 0.30 * bonus_score

    upside_a = _upside_score(card_a, row_a, forma_a_val, role_a)
    upside_b = _upside_score(card_b, row_b, forma_b_val, role_b)
    upside_winner, upside_winner_name = _winner_for(upside_a, upside_b, higher_is_better=True, tol=1.5)
    if upside_winner == "A":
        upside_text = (
            f"Vince **{name_a}** (xFM {card_a['xfm']:.2f} vs {card_b['xfm']:.2f}, "
            f"Gol+Ass {card_a['gol']}+{card_a['assist']} vs {card_b['gol']}+{card_b['assist']}, Forma {forma_a_val:.0f} vs {forma_b_val:.0f})."
        )
    elif upside_winner == "B":
        upside_text = (
            f"Vince **{name_b}** (xFM {card_b['xfm']:.2f} vs {card_a['xfm']:.2f}, "
            f"Gol+Ass {card_b['gol']}+{card_b['assist']} vs {card_a['gol']}+{card_a['assist']}, Forma {forma_b_val:.0f} vs {forma_a_val:.0f})."
        )
    else:
        upside_text = (
            f"Potenziale bonus molto simile (xFM {card_a['xfm']:.2f} vs {card_b['xfm']:.2f}, "
            f"Forma {forma_a_val:.0f} vs {forma_b_val:.0f})."
        )

    total_a = 0.35 * _norm_ov(card_a["overall"]) + 0.30 * _norm_xfm(card_a["xfm"]) + 0.20 * safety_a + 0.15 * vperc_a_val
    total_b = 0.35 * _norm_ov(card_b["overall"]) + 0.30 * _norm_xfm(card_b["xfm"]) + 0.20 * safety_b + 0.15 * vperc_b_val
    overall_winner, overall_winner_name = _winner_for(total_a, total_b, higher_is_better=True, tol=1.2)
    if overall_winner == "A":
        overall_text = (
            f"Nel complesso è avanti **{name_a}** (OV {card_a['overall']:.1f} vs {card_b['overall']:.1f}, "
            f"xFM {card_a['xfm']:.2f} vs {card_b['xfm']:.2f}, {wins['A']}-{wins['B']} metriche)."
        )
    elif overall_winner == "B":
        overall_text = (
            f"Nel complesso è avanti **{name_b}** (OV {card_b['overall']:.1f} vs {card_a['overall']:.1f}, "
            f"xFM {card_b['xfm']:.2f} vs {card_a['xfm']:.2f}, {wins['B']}-{wins['A']} metriche)."
        )
    else:
        overall_text = (
            f"Confronto in sostanziale parità (OV {card_a['overall']:.1f} vs {card_b['overall']:.1f}, "
            f"{wins['A']}-{wins['B']} metriche)."
        )

    summary_parts: list[str] = []
    if safety_winner in ("A", "B"):
        summary_parts.append(f"Sicurezza/titolarità: {safety_winner_name}.")
    else:
        summary_parts.append("Sicurezza/titolarità: alla pari.")
    if upside_winner in ("A", "B"):
        summary_parts.append(f"Upside/bonus: {upside_winner_name}.")
    else:
        summary_parts.append("Upside/bonus: alla pari.")
    if overall_winner in ("A", "B"):
        summary_parts.append(f"Scelta complessiva: {overall_winner_name} ({max(wins['A'], wins['B'])}-{min(wins['A'], wins['B'])} metriche).")
    else:
        summary_parts.append(f"Scelta complessiva: testa a testa ({wins['A']}-{wins['B']} metriche).")
    if not same_role:
        summary_parts.append(
            f"Nota cross-ruolo ({role_a} vs {role_b}): Overall e Forma sono normalizzati intra-ruolo, "
            "mentre xFM/Gol/Assist vanno interpretati rispetto alla funzione tattica."
        )

    verdict: dict[str, Any] = {
        "safety_winner": safety_winner,
        "safety_winner_name": safety_winner_name,
        "safety_text": safety_text,
        "upside_winner": upside_winner,
        "upside_winner_name": upside_winner_name,
        "upside_text": upside_text,
        "overall_winner": overall_winner,
        "overall_winner_name": overall_winner_name,
        "overall_text": overall_text,
        "summary": " ".join(summary_parts),
    }

    # Arricchimento opzionale prossima giornata (calendario/matchup) e MVnoB
    from engine.coaches import format_fia_signed, normalize_fia_value

    matchup_a: dict[str, Any] = {}
    matchup_b: dict[str, Any] = {}
    if calendario_df is not None and not calendario_df.empty:
        from engine.matchup import enrich_with_matchup

        pair_df = pd.DataFrame([row_a.to_dict(), row_b.to_dict()]).reset_index(drop=True)
        enriched_pair = enrich_with_matchup(pair_df, calendario_df=calendario_df)
        if len(enriched_pair) >= 2:
            matchup_a = enriched_pair.iloc[0].to_dict()
            matchup_b = enriched_pair.iloc[1].to_dict()

    def _sym_row(
        label: str,
        val_a: float | None,
        val_b: float | None,
        disp_a: str,
        disp_b: str,
        *,
        higher_is_better: bool = True,
        tol: float = 1e-6,
        force_no_winner: bool = False,
    ) -> dict[str, Any]:
        if force_no_winner or val_a is None or val_b is None:
            w_code = "none"
        else:
            diff = val_a - val_b
            if abs(diff) <= tol:
                w_code = "tie"
            else:
                a_wins = (diff > 0) if higher_is_better else (diff < 0)
                w_code = "A" if a_wins else "B"
        return {"label": label, "val_a": disp_a, "val_b": disp_b, "winner": w_code}

    # Righe simmetriche "Prossima giornata"
    vs_a = str(matchup_a.get("avversario") or row_a.get("avversario") or "—").strip() or "—"
    vs_b = str(matchup_b.get("avversario") or row_b.get("avversario") or "—").strip() or "—"

    fva_a = _opt_float(matchup_a, "xFM_match") if matchup_a else _opt_float(row_a, "xFM_match")
    fva_b = _opt_float(matchup_b, "xFM_match") if matchup_b else _opt_float(row_b, "xFM_match")
    if fva_a is None:
        fva_a = float(card_a["xfm"])
    if fva_b is None:
        fva_b = float(card_b["xfm"])

    def _xtit_pct(m_row: dict[str, Any], raw_row: pd.Series, fallback_pct: float) -> float:
        for col in ("p_start_auto", "p_voto", "p_voto_auto"):
            v = _opt_float(m_row, col) if m_row else _opt_float(raw_row, col)
            if v is None:
                v = _opt_float(raw_row, col)
            if v is not None:
                return round(float(np.clip(v * 100.0, 0.0, 100.0)), 0)
        return round(float(np.clip(fallback_pct, 0.0, 100.0)), 0)

    xtit_a = _xtit_pct(matchup_a, row_a, float(card_a["titolarita_pct"]))
    xtit_b = _xtit_pct(matchup_b, row_b, float(card_b["titolarita_pct"]))

    fmvs_a = _historical_fm_vs_opponent(voti_df, name_a, vs_a, player_id=int(row_a.get("Id", 0) or 0) or None)
    fmvs_b = _historical_fm_vs_opponent(voti_df, name_b, vs_b, player_id=int(row_b.get("Id", 0) or 0) or None)
    if fmvs_a is None and matchup_a:
        mult_a = _opt_float(matchup_a, "moltiplicatore_auto") or _opt_float(matchup_a, "moltiplicatore_matchup")
        fmvs_a_disp = f"{mult_a:.2f}x" if mult_a is not None else "—"
        fmvs_a_cmp = mult_a
    else:
        fmvs_a_disp = f"{fmvs_a:.2f}" if fmvs_a is not None else "—"
        fmvs_a_cmp = fmvs_a

    if fmvs_b is None and matchup_b:
        mult_b = _opt_float(matchup_b, "moltiplicatore_auto") or _opt_float(matchup_b, "moltiplicatore_matchup")
        fmvs_b_disp = f"{mult_b:.2f}x" if mult_b is not None else "—"
        fmvs_b_cmp = mult_b
    else:
        fmvs_b_disp = f"{fmvs_b:.2f}" if fmvs_b is not None else "—"
        fmvs_b_cmp = fmvs_b

    next_matchday_rows: list[dict[str, Any]] = [
        _sym_row("VS", None, None, vs_a, vs_b, force_no_winner=True),
        _sym_row("FVA", fva_a, fva_b, f"{fva_a:.2f}", f"{fva_b:.2f}", tol=0.005),
        _sym_row("xTit", xtit_a, xtit_b, f"{xtit_a:.0f}%", f"{xtit_b:.0f}%", tol=0.5),
        _sym_row("FMvs", fmvs_a_cmp, fmvs_b_cmp, fmvs_a_disp, fmvs_b_disp, tol=0.005),
        _sym_row("Gol", float(card_a["gol"]), float(card_b["gol"]), str(card_a["gol"]), str(card_b["gol"]), tol=0.1),
        _sym_row("Assist", float(card_a["assist"]), float(card_b["assist"]), str(card_a["assist"]), str(card_b["assist"]), tol=0.1),
        _sym_row("Gialli", float(card_a["gialli"]), float(card_b["gialli"]), str(card_a["gialli"]), str(card_b["gialli"]), higher_is_better=False, tol=0.1),
        _sym_row("Rossi", float(card_a["rossi"]), float(card_b["rossi"]), str(card_a["rossi"]), str(card_b["rossi"]), higher_is_better=False, tol=0.1),
    ]

    # Righe simmetriche "Stagione"
    xmv_a = _opt_float(row_a, "xMV")
    xmv_b = _opt_float(row_b, "xMV")
    xmv_a_val = xmv_a if xmv_a is not None else float(card_a["mv"])
    xmv_b_val = xmv_b if xmv_b is not None else float(card_b["mv"])

    mvnob_a = compute_mv_no_bonus(
        voti_df,
        name_a,
        squadra=card_a["squadra"],
        player_id=int(row_a.get("Id", 0) or 0) or None,
    )
    mvnob_b = compute_mv_no_bonus(
        voti_df,
        name_b,
        squadra=card_b["squadra"],
        player_id=int(row_b.get("Id", 0) or 0) or None,
    )

    fia_a = normalize_fia_value(_opt_float(row_a, "FIA") or 0.0)
    fia_b = normalize_fia_value(_opt_float(row_b, "FIA") or 0.0)

    season_rows: list[dict[str, Any]] = [
        _sym_row("FM", card_a["fm"], card_b["fm"], f"{card_a['fm']:.2f}", f"{card_b['fm']:.2f}", tol=0.005),
        _sym_row("xFM", card_a["xfm"], card_b["xfm"], f"{card_a['xfm']:.2f}", f"{card_b['xfm']:.2f}", tol=0.005),
        _sym_row("MV", card_a["mv"], card_b["mv"], f"{card_a['mv']:.2f}", f"{card_b['mv']:.2f}", tol=0.005),
        _sym_row("xMV", xmv_a_val, xmv_b_val, f"{xmv_a_val:.2f}", f"{xmv_b_val:.2f}", tol=0.005),
        _sym_row(
            "MVnoB",
            mvnob_a,
            mvnob_b,
            f"{mvnob_a:.2f}" if mvnob_a is not None else "—",
            f"{mvnob_b:.2f}" if mvnob_b is not None else "—",
            tol=0.005,
        ),
        _sym_row("FIA", fia_a, fia_b, format_fia_signed(fia_a), format_fia_signed(fia_b), tol=0.005),
        _sym_row("PV/G", float(card_a["pv"]), float(card_b["pv"]), card_a["pv_label"], card_b["pv_label"], tol=0.1),
        _sym_row("% Titolarità", card_a["titolarita_pct"], card_b["titolarita_pct"], f"{card_a['titolarita_pct']:.0f}%", f"{card_b['titolarita_pct']:.0f}%", tol=0.5),
        _sym_row("Gol", float(card_a["gol"]), float(card_b["gol"]), str(card_a["gol"]), str(card_b["gol"]), tol=0.1),
        _sym_row("Assist", float(card_a["assist"]), float(card_b["assist"]), str(card_a["assist"]), str(card_b["assist"]), tol=0.1),
        _sym_row("Gialli", float(card_a["gialli"]), float(card_b["gialli"]), str(card_a["gialli"]), str(card_b["gialli"]), higher_is_better=False, tol=0.1),
        _sym_row("Rossi", float(card_a["rossi"]), float(card_b["rossi"]), str(card_a["rossi"]), str(card_b["rossi"]), higher_is_better=False, tol=0.1),
    ]

    return {
        "player_a": card_a,
        "player_b": card_b,
        "same_role": same_role,
        "metrics": metrics,
        "next_matchday_rows": next_matchday_rows,
        "season_rows": season_rows,
        "mv_no_bonus_a": mvnob_a,
        "mv_no_bonus_b": mvnob_b,
        "wins": wins,
        "normalized_profile": normalized_profile,
        "verdict": verdict,
    }


def _player_record_from_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Serializza una riga arricchita di `master_df` per card Scout e probabile XI."""
    ruolo = str(row.get("R", "") or "").strip().upper()
    pv = _safe_int(row.get("PV", row.get("Pv", 0)), 0)
    g_gioc = max(1, _safe_int(row.get("giornate_giocate", 1), 1))
    tit_pct = float(np.clip(_safe_float(row.get("titolarita_pct", 0.0), 0.0), 0.0, 100.0))
    stato_inf = str(row.get("stato_infermeria", STATO_DISPONIBILE) or STATO_DISPONIBILE).strip()
    stop_g = _safe_int(row.get("giornate_stop", 0), 0)
    is_unav = is_definitely_unavailable(stato_inf, stop_g)

    p_start_raw = row.get("p_start_auto")
    p_voto_raw = row.get("p_voto_auto")
    p_start = (
        float(np.clip(_safe_float(p_start_raw, tit_pct / 100.0), 0.0, 1.0))
        if p_start_raw is not None and pd.notna(p_start_raw)
        else float(np.clip(tit_pct / 100.0, 0.0, 1.0))
    )
    p_voto = (
        float(np.clip(_safe_float(p_voto_raw, tit_pct / 100.0), 0.0, 1.0))
        if p_voto_raw is not None and pd.notna(p_voto_raw)
        else float(np.clip(tit_pct / 100.0, 0.0, 1.0))
    )
    if is_unav:
        p_start = 0.0
        p_voto = 0.0

    xfm = _safe_float(row.get("xFM", 0.0), 0.0)
    fm = _safe_float(row.get("FM", 0.0), 0.0)
    under_over = _safe_float(row.get("Under/Over", fm - xfm), fm - xfm)

    return {
        "id": _safe_int(row.get("Id", 0), 0),
        "nome": str(row.get("Nome", "") or "").strip(),
        "ruolo": ruolo,
        "squadra": str(row.get("Squadra", "") or "").strip(),
        "overall": _safe_float(row.get("Overall", 0.0), 0.0),
        "xfm": xfm,
        "fm": fm,
        "mv": _safe_float(row.get("MV", 0.0), 0.0),
        "pv": pv,
        "giornate_giocate": g_gioc,
        "pv_label": str(row.get("PV/G") or f"{pv}/{g_gioc}"),
        "titolarita_pct": tit_pct,
        "p_start_auto": p_start,
        "p_voto_auto": p_voto,
        "gol": _safe_int(row.get("Gol", row.get("Gf", 0)), 0),
        "assist": _safe_int(row.get("Ass", row.get("Assist", 0)), 0),
        "amm": _safe_int(row.get("Amm", 0), 0),
        "esp": _safe_int(row.get("Esp", 0), 0),
        "gs": _safe_int(row.get("Gs", 0), 0),
        "qta": _safe_float(row.get("Qt.A", 0.0), 0.0),
        "forma": _safe_float(row.get("Forma", 0.0), 0.0),
        "trend": _safe_float(row.get("Trend", 0.0), 0.0),
        "under_over": under_over,
        "rigorista_badge": str(row.get("rigorista_badge", "") or "").strip(),
        "infermeria_badge": format_injury_badge(stato_inf, stop_g),
        "titolarita_tag": str(row.get("titolarita_tag", "") or "").strip(),
        "stato_infermeria": stato_inf,
        "is_unavailable": is_unav,
    }


def _match_team_name(raw: str, target_norm: str, target_canon: str) -> bool:
    s = str(raw or "").strip()
    if not s:
        return False
    if s.lower() == target_norm:
        return True
    return canonical_team_name(s).lower() == target_canon


def build_serie_a_team_profile(
    master_df: pd.DataFrame,
    team_name: str,
    calendario_df: pd.DataFrame | None = None,
    voti_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Costruisce un profilo read-only per una squadra di Serie A (Prossima, Rosa, Stagione).

    Non altera nessuna formula del motore: aggrega solo i dati reali presenti in
    `master_df`, `calendario_df` e `voti_df` (restituendo `None` per `clean_sheet`
    quando lo storico partita per partita non è disponibile).
    """
    target_raw = str(team_name or "").strip()
    if not target_raw:
        raise ValueError("Nome squadra vuoto.")

    target_norm = target_raw.lower()
    target_canon = canonical_team_name(target_raw).lower()

    if master_df is None or master_df.empty or "Squadra" not in master_df.columns:
        raise ValueError(f"Nessun dato disponibile per la squadra '{target_raw}'.")

    team_mask = master_df["Squadra"].astype(str).map(
        lambda s: _match_team_name(s, target_norm, target_canon)
    )
    team_raw_df = master_df[team_mask].copy()
    if team_raw_df.empty:
        raise ValueError(f"Squadra '{target_raw}' non trovata nel listone.")

    current_g = detect_current_matchday(master_df)
    team_df = enrich_classic_stats_columns(team_raw_df, current_g=current_g)
    display_team = str(team_df["Squadra"].dropna().iloc[0]).strip()

    # 1. Rosa raggruppata per ruolo (ordinata per Overall desc, xFM desc)
    roster_by_role: dict[str, list[dict[str, Any]]] = {r: [] for r in ROLE_ORDER}
    all_records: list[dict[str, Any]] = []
    sorted_df = team_df.sort_values(
        by=["Overall", "xFM"] if {"Overall", "xFM"}.issubset(team_df.columns) else ["Nome"],
        ascending=[False, False] if {"Overall", "xFM"}.issubset(team_df.columns) else [True],
    )
    for rec in sorted_df.to_dict(orient="records"):
        p_rec = _player_record_from_row(rec)
        all_records.append(p_rec)
        if p_rec["ruolo"] in roster_by_role:
            roster_by_role[p_rec["ruolo"]].append(p_rec)

    # 2. Probabile formazione (miglior modulo valido in VALID_MODULES sui titolari disponibili)
    def _starter_priority(p: dict[str, Any]) -> tuple[int, float, float, float]:
        avail_flag = 0 if p["is_unavailable"] else 1
        prob = p["p_start_auto"] if p["p_start_auto"] > 0 else p["p_voto_auto"]
        return (avail_flag, round(prob * 100.0 + p["xfm"] * 2.0, 4), p["p_start_auto"], p["xfm"])

    ranked_by_role: dict[str, list[dict[str, Any]]] = {
        r: sorted(roster_by_role[r], key=_starter_priority, reverse=True)
        for r in ROLE_ORDER
    }

    best_module = "4-3-3"
    best_starters: dict[str, list[dict[str, Any]]] = {r: [] for r in ROLE_ORDER}
    best_score = -1.0

    for mod_name, (n_p, n_d, n_c, n_a) in VALID_MODULES.items():
        req = {"P": n_p, "D": n_d, "C": n_c, "A": n_a}
        if any(len(ranked_by_role[r]) < req[r] for r in ROLE_ORDER):
            continue
        chosen = {r: ranked_by_role[r][: req[r]] for r in ROLE_ORDER}
        flat_chosen = [p for r in ROLE_ORDER for p in chosen[r]]
        avail_cnt = sum(1 for p in flat_chosen if not p["is_unavailable"])
        score = avail_cnt * 100.0 + sum(p["p_start_auto"] * 3.0 + p["xfm"] for p in flat_chosen)
        if score > best_score:
            best_score = score
            best_module = mod_name
            best_starters = chosen

    if best_score < 0.0:
        # Fallback parziale se la squadra ha pochi giocatori nel dataset filtrato
        req_fallback = {"P": 1, "D": 4, "C": 3, "A": 3}
        best_starters = {r: ranked_by_role[r][: req_fallback[r]] for r in ROLE_ORDER}

    flat_xi = [p for r in ROLE_ORDER for p in best_starters[r]]
    probable_xi: dict[str, Any] = {
        "module": best_module,
        "starters_by_role": best_starters,
        "total_xfm": round(sum(p["xfm"] for p in flat_xi), 2),
        "avg_titolarita_pct": round(
            float(np.mean([p["titolarita_pct"] for p in flat_xi])) if flat_xi else 0.0,
            1,
        ),
        "count": len(flat_xi),
    }

    # 3. Prossima partita da calendario_df (se disponibile)
    next_match: dict[str, Any] | None = None
    if (
        calendario_df is not None
        and not calendario_df.empty
        and {"Casa", "Trasferta"}.issubset(calendario_df.columns)
    ):
        for row in calendario_df.to_dict(orient="records"):
            casa = str(row.get("Casa", "") or "").strip()
            trasf = str(row.get("Trasferta", "") or "").strip()
            if _match_team_name(casa, target_norm, target_canon):
                lam_for = _safe_float(row.get("lambda_casa"), float("nan"))
                lam_ag = _safe_float(row.get("lambda_trasferta"), float("nan"))
                next_match = {
                    "giornata": _safe_int(row.get("Giornata", 0), 0) or None,
                    "opponent": trasf,
                    "is_home": True,
                    "venue_label": "Casa",
                    "data_ora": str(row.get("Data_Ora", "") or "").strip(),
                    "lambda_for": lam_for if np.isfinite(lam_for) else None,
                    "lambda_against": lam_ag if np.isfinite(lam_ag) else None,
                    "fonte": str(row.get("fonte", "") or "").strip(),
                }
                break
            if _match_team_name(trasf, target_norm, target_canon):
                lam_for = _safe_float(row.get("lambda_trasferta"), float("nan"))
                lam_ag = _safe_float(row.get("lambda_casa"), float("nan"))
                next_match = {
                    "giornata": _safe_int(row.get("Giornata", 0), 0) or None,
                    "opponent": casa,
                    "is_home": False,
                    "venue_label": "Trasferta",
                    "data_ora": str(row.get("Data_Ora", "") or "").strip(),
                    "lambda_for": lam_for if np.isfinite(lam_for) else None,
                    "lambda_against": lam_ag if np.isfinite(lam_ag) else None,
                    "fonte": str(row.get("fonte", "") or "").strip(),
                }
                break

    # 4. Statistiche stagione reali (mai inventate)
    g_series = pd.to_numeric(team_df["giornate_giocate"], errors="coerce").dropna()
    giornate_giocate = int(np.clip(int(g_series.max()), 1, N_TOT)) if not g_series.empty else max(1, current_g)
    gol_fatti = int(sum(p["gol"] for p in all_records))
    gk_records = roster_by_role["P"]
    gol_subiti = int(sum(p["gs"] for p in gk_records))

    active_players = [p for p in all_records if p["pv"] > 0]
    xfm_pool = active_players if active_players else all_records
    xfm_media = round(float(np.mean([p["xfm"] for p in xfm_pool])), 2) if xfm_pool else 0.0

    # Clean sheet solo se voti_df contiene realmente storico portieri per giornata con colonna Gs
    clean_sheet: int | None = None
    has_voti_history = False
    if voti_df is not None and not voti_df.empty and "G" in voti_df.columns and "Gs" in voti_df.columns:
        gk_ids = {p["id"] for p in gk_records if p["id"] > 0}
        gk_keys = {normalize_player_name_key(p["nome"]) for p in gk_records if p["nome"]}
        v_work = voti_df.copy()
        v_match = pd.Series(False, index=v_work.index)
        if "Id" in v_work.columns and gk_ids:
            v_ids = pd.to_numeric(v_work["Id"], errors="coerce").fillna(-1).astype(int)
            v_match = v_match | v_ids.isin(gk_ids)
        if "Nome" in v_work.columns and gk_keys:
            v_keys = v_work["Nome"].astype(str).map(normalize_player_name_key)
            v_match = v_match | v_keys.isin(gk_keys)
        gk_voti = v_work[v_match].copy()
        if "ha_voto" in gk_voti.columns:
            gk_voti = gk_voti[gk_voti["ha_voto"].fillna(False).astype(bool)]
        elif "Voto" in gk_voti.columns:
            gk_voti = gk_voti[pd.to_numeric(gk_voti["Voto"], errors="coerce").notna()]
        if not gk_voti.empty:
            has_voti_history = True
            gs_per_g = pd.to_numeric(gk_voti["Gs"], errors="coerce").fillna(0.0).groupby(gk_voti["G"]).sum()
            clean_sheet = int((gs_per_g == 0).sum())

    top_scorer_rec = max(all_records, key=lambda p: (p["gol"], p["xfm"]), default=None)
    top_overall_rec = max(all_records, key=lambda p: (p["overall"], p["xfm"]), default=None)

    season_stats: dict[str, Any] = {
        "giornate_giocate": giornate_giocate,
        "gol_fatti": gol_fatti,
        "gol_subiti": gol_subiti,
        "clean_sheet": clean_sheet,
        "gf_per_partita": round(gol_fatti / float(giornate_giocate), 2),
        "gs_per_partita": round(gol_subiti / float(giornate_giocate), 2),
        "xfm_media": xfm_media,
        "has_voti_history": has_voti_history,
        "roster_count": len(all_records),
        "top_scorer": (
            {"nome": top_scorer_rec["nome"], "gol": top_scorer_rec["gol"]}
            if top_scorer_rec is not None
            else None
        ),
        "top_overall": (
            {"nome": top_overall_rec["nome"], "overall": round(top_overall_rec["overall"], 1)}
            if top_overall_rec is not None
            else None
        ),
    }

    return {
        "team_name": display_team,
        "next_match": next_match,
        "probable_xi": probable_xi,
        "roster_by_role": roster_by_role,
        "season_stats": season_stats,
    }
