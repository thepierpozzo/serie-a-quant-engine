"""Arricchimento statistiche classiche e costruzione scheda giocatore / griglia presenze."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from engine.ingestion import normalize_player_name_key
from engine.injuries import STATO_DISPONIBILE, format_injury_badge
from engine.metrics import N_TOT, compute_availability_columns, detect_current_matchday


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
