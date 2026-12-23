"""Motore di Backtesting & Calibrazione Modello (`xFM` vs `FM`) — sola lettura.

Non muta mai `master_df` né altera alcuna formula in `engine/metrics.py`.
Convenzione segno: `Errore = FM - xFM`
- `bias > 0`: modello prudente / sottostima la FantaMedia reale;
- `bias < 0`: modello ottimista / sovrastima la FantaMedia reale.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

ROLE_ORDER: tuple[str, ...] = ("P", "D", "C", "A")
_ROLE_LABELS_IT: dict[str, str] = {
    "P": "Portieri",
    "D": "Difensori",
    "C": "Centrocampisti",
    "A": "Attaccanti",
}


def _clean_zero(val: float, digits: int = 3) -> float:
    out = round(float(val), digits)
    return 0.0 if abs(out) == 0.0 else out


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 2 or len(y) < 2:
        return None
    std_x = float(np.std(x))
    std_y = float(np.std(y))
    if std_x <= 1e-12 or std_y <= 1e-12:
        return None
    corr = float(np.corrcoef(x, y)[0, 1])
    if not math.isfinite(corr):
        return None
    return _clean_zero(corr, 3)


def _compute_group_stats(xfm: np.ndarray, fm: np.ndarray) -> dict[str, Any]:
    n = int(len(xfm))
    if n == 0:
        return {
            "n": 0,
            "mean_xfm": 0.0,
            "mean_fm": 0.0,
            "mae": 0.0,
            "rmse": 0.0,
            "bias": 0.0,
            "within_025_pct": 0.0,
            "within_050_pct": 0.0,
            "pearson_r": None,
        }
    err = fm - xfm
    abs_err = np.abs(err)
    return {
        "n": n,
        "mean_xfm": _clean_zero(float(np.mean(xfm)), 3),
        "mean_fm": _clean_zero(float(np.mean(fm)), 3),
        "mae": _clean_zero(float(np.mean(abs_err)), 3),
        "rmse": _clean_zero(float(np.sqrt(np.mean(err ** 2))), 3),
        "bias": _clean_zero(float(np.mean(err)), 3),
        "within_025_pct": _clean_zero(float(np.mean(abs_err <= 0.25) * 100.0), 1),
        "within_050_pct": _clean_zero(float(np.mean(abs_err <= 0.50) * 100.0), 1),
        "pearson_r": _safe_pearson(xfm, fm),
    }


def _empty_result(min_pv_used: int) -> dict[str, Any]:
    return {
        "overall": {
            "n_players": 0,
            "min_pv_used": int(min_pv_used),
            "mean_xfm": 0.0,
            "mean_fm": 0.0,
            "mae": 0.0,
            "rmse": 0.0,
            "bias": 0.0,
            "within_025_pct": 0.0,
            "within_050_pct": 0.0,
            "pearson_r": None,
        },
        "by_role": [],
        "by_tier": [],
        "top_overestimated": [],
        "top_underestimated": [],
        "scatter_df": pd.DataFrame(columns=["Nome", "R", "Squadra", "PV", "xFM", "FM", "Errore"]),
        "calibration_hint": "Campione insufficiente per valutare la calibrazione (xFM vs FM).",
    }


def _build_calibration_hint(
    overall: dict[str, Any],
    by_role: list[dict[str, Any]],
) -> str:
    n_tot = int(overall.get("n_players", 0))
    if n_tot == 0:
        return "Campione insufficiente per valutare la calibrazione (xFM vs FM)."

    bias_all = float(overall.get("bias", 0.0))
    mae_all = float(overall.get("mae", 0.0))

    # Cerca il ruolo con lo scostamento di bias più marcato (con campione >= 5)
    notable_roles = [r for r in by_role if int(r.get("n", 0)) >= 5 and abs(float(r.get("bias", 0.0))) >= 0.25]
    if notable_roles:
        worst = max(notable_roles, key=lambda r: abs(float(r.get("bias", 0.0))))
        r_lbl = _ROLE_LABELS_IT.get(str(worst["role"]), str(worst["role"]))
        w_bias = float(worst["bias"])
        dir_txt = "sottostima" if w_bias > 0 else "sovrastima"
        return (
            f"Leggera {dir_txt} su {r_lbl} (bias {w_bias:+.2f}); "
            f"calibrazione globale MAE {mae_all:.2f}, bias {bias_all:+.2f}."
        )

    if abs(bias_all) <= 0.12:
        return f"Modello ben calibrato (bias {bias_all:+.2f}, MAE {mae_all:.2f})."
    dir_all = "prudente (tende a sottostimare)" if bias_all > 0 else "ottimista (tende a sovrastimare)"
    return f"Modello leggermente {dir_all} la FM reale (bias {bias_all:+.2f}, MAE {mae_all:.2f})."


def compute_model_backtest(
    master_df: pd.DataFrame,
    *,
    min_pv: int = 5,
    top_outliers: int = 5,
) -> dict[str, Any]:
    """Calcola metriche di calibrazione e backtesting `xFM` vs `FM` su copia locale read-only."""
    req_min = max(1, int(min_pv))
    if master_df is None or master_df.empty:
        return _empty_result(req_min)

    fm_col = "FM" if "FM" in master_df.columns else ("Fm" if "Fm" in master_df.columns else None)
    pv_col = "PV" if "PV" in master_df.columns else ("Pv" if "Pv" in master_df.columns else None)
    if fm_col is None or "xFM" not in master_df.columns:
        return _empty_result(req_min)

    work = pd.DataFrame(index=master_df.index)
    work["Nome"] = master_df["Nome"].astype(str) if "Nome" in master_df.columns else [f"P{i}" for i in range(len(master_df))]
    work["R"] = (
        master_df["R"].astype(str).str.strip().str.upper()
        if "R" in master_df.columns
        else ""
    )
    work["Squadra"] = master_df["Squadra"].astype(str) if "Squadra" in master_df.columns else ""
    work["PV"] = (
        pd.to_numeric(master_df[pv_col], errors="coerce").fillna(0).astype(int)
        if pv_col is not None
        else 1
    )
    work["xFM"] = pd.to_numeric(master_df["xFM"], errors="coerce")
    work["FM"] = pd.to_numeric(master_df[fm_col], errors="coerce")

    valid_base = work[
        np.isfinite(work["xFM"])
        & np.isfinite(work["FM"])
        & (work["xFM"] > 0.0)
        & (work["FM"] > 0.0)
    ].copy()
    if valid_base.empty:
        return _empty_result(req_min)

    filtered = valid_base[valid_base["PV"] >= req_min].copy()
    min_pv_used = req_min
    if len(filtered) < 10:
        fb1 = valid_base[valid_base["PV"] >= 1].copy()
        if len(fb1) > len(filtered):
            filtered = fb1
            min_pv_used = 1
    if filtered.empty:
        filtered = valid_base.copy()
        min_pv_used = 0

    filtered["Errore"] = (filtered["FM"] - filtered["xFM"]).round(3)

    xfm_arr = filtered["xFM"].to_numpy(dtype=float)
    fm_arr = filtered["FM"].to_numpy(dtype=float)
    overall_stats = _compute_group_stats(xfm_arr, fm_arr)
    overall = {
        "n_players": overall_stats["n"],
        "min_pv_used": int(min_pv_used),
        **{k: v for k, v in overall_stats.items() if k != "n"},
    }

    by_role: list[dict[str, Any]] = []
    for role in ROLE_ORDER:
        grp = filtered[filtered["R"] == role]
        if grp.empty:
            continue
        gs = _compute_group_stats(
            grp["xFM"].to_numpy(dtype=float),
            grp["FM"].to_numpy(dtype=float),
        )
        by_role.append({"role": role, **gs})

    # Segmentazione qualitativa per fascia su xFM (Top / Titolari / Rotazione)
    q35 = float(np.percentile(xfm_arr, 35))
    q75 = float(np.percentile(xfm_arr, 75))
    tier_series = np.where(
        filtered["xFM"] >= q75,
        "Top",
        np.where(filtered["xFM"] >= q35, "Titolari", "Rotazione"),
    )
    filtered["_tier"] = tier_series

    by_tier: list[dict[str, Any]] = []
    for tier_name in ("Top", "Titolari", "Rotazione"):
        t_grp = filtered[filtered["_tier"] == tier_name]
        if t_grp.empty:
            continue
        ts = _compute_group_stats(
            t_grp["xFM"].to_numpy(dtype=float),
            t_grp["FM"].to_numpy(dtype=float),
        )
        by_tier.append(
            {
                "tier": tier_name,
                "n": ts["n"],
                "mae": ts["mae"],
                "bias": ts["bias"],
                "mean_xfm": ts["mean_xfm"],
                "mean_fm": ts["mean_fm"],
            }
        )

    out_cols = ["Nome", "R", "Squadra", "PV", "xFM", "FM", "Errore"]
    k_out = max(0, int(top_outliers))
    over_df = filtered.sort_values(by=["Errore", "Nome"], ascending=[True, True]).head(k_out)
    under_df = filtered.sort_values(by=["Errore", "Nome"], ascending=[False, True]).head(k_out)

    def _to_records(df_sub: pd.DataFrame) -> list[dict[str, Any]]:
        recs: list[dict[str, Any]] = []
        for r in df_sub[out_cols].to_dict(orient="records"):
            recs.append(
                {
                    "Nome": str(r["Nome"]),
                    "R": str(r["R"]),
                    "Squadra": str(r["Squadra"]),
                    "PV": int(r["PV"]),
                    "xFM": _clean_zero(float(r["xFM"]), 2),
                    "FM": _clean_zero(float(r["FM"]), 2),
                    "Errore": _clean_zero(float(r["Errore"]), 2),
                }
            )
        return recs

    scatter_df = filtered[out_cols].reset_index(drop=True).copy()
    scatter_df["xFM"] = scatter_df["xFM"].round(3)
    scatter_df["FM"] = scatter_df["FM"].round(3)
    scatter_df["Errore"] = scatter_df["Errore"].round(3)

    return {
        "overall": overall,
        "by_role": by_role,
        "by_tier": by_tier,
        "top_overestimated": _to_records(over_df),
        "top_underestimated": _to_records(under_df),
        "scatter_df": scatter_df,
        "calibration_hint": _build_calibration_hint(overall, by_role),
    }
