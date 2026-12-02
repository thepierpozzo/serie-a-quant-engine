"""Rigoristi automatici per le 20 squadre di Serie A, override manuali e calibrazione xFM."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from engine.ingestion import DATA_RAW_DIR, canonical_team_name

logger = logging.getLogger(__name__)

DEFAULT_RIGORISTI_PATH: Path = DATA_RAW_DIR / "rigoristi.csv"

RIGORISTI_COLS: tuple[str, ...] = ("Squadra", "rigorista_1", "rigorista_2", "fonte")

EXPECTED_PEN_RATE_RANK1: float = 0.14
EXPECTED_PEN_RATE_RANK2: float = 0.025
PENALTY_NET_VALUE: float = 2.0
PENALTY_ADJ_MAX_RANK1: float = 0.28
PENALTY_ADJ_MAX_RANK2: float = 0.05
PENALTY_OBS_SHRINK_PV: float = 4.0


def empty_penalty_takers_df() -> pd.DataFrame:
    """Restituisce un DataFrame rigoristi vuoto con schema canonico."""
    return pd.DataFrame(columns=list(RIGORISTI_COLS))


def _normalize_rigoristi_df(df: pd.DataFrame | None) -> pd.DataFrame:
    if df is None or df.empty:
        return empty_penalty_takers_df()

    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    for col in RIGORISTI_COLS:
        if col not in out.columns:
            out[col] = ""

    out = out[list(RIGORISTI_COLS)].copy()
    out["Squadra"] = out["Squadra"].astype("object").fillna("").astype(str).str.strip().map(canonical_team_name)
    out = out[out["Squadra"] != ""].copy()
    if out.empty:
        return empty_penalty_takers_df()

    out["rigorista_1"] = out["rigorista_1"].astype("object").fillna("").astype(str).str.strip()
    out["rigorista_2"] = out["rigorista_2"].astype("object").fillna("").astype(str).str.strip()
    # Evita duplicazione 1° == 2° rigorista
    dup_mask = (out["rigorista_1"] != "") & (out["rigorista_1"].str.lower() == out["rigorista_2"].str.lower())
    out.loc[dup_mask, "rigorista_2"] = ""

    out["fonte"] = out["fonte"].astype("object").fillna("auto").astype(str).str.strip().str.lower()
    out.loc[~out["fonte"].isin(["auto", "manual", "demo"]), "fonte"] = "auto"

    out["_is_manual"] = (out["fonte"] == "manual").astype(int)
    out["_sq_key"] = out["Squadra"].str.lower()
    out = (
        out.sort_values(by=["_is_manual"], ascending=[True])
        .drop_duplicates(subset=["_sq_key"], keep="last")
        .drop(columns=["_is_manual", "_sq_key"])
        .sort_values(by=["Squadra"], ascending=[True])
        .reset_index(drop=True)
    )
    return out


def infer_penalty_takers(master_df: pd.DataFrame) -> pd.DataFrame:
    """Deduce `rigorista_1` e `rigorista_2` per ciascuna squadra di Serie A.

    Logica gerarchica:
      1. Rigori calciati reali (`Rc` decrescente, poi tasso realizzazione `R+ / Rc`, poi `PV`, poi `xFM`).
      2. Per squadre con 0 rigori (o 1 solo tiratore noto), fallback sui giocatori di movimento
         offensivi (`A` / `C`) con alta titolarità e miglior combinazione `xG` / `Overall` / `xFM`.
    """
    if master_df is None or master_df.empty or "Squadra" not in master_df.columns:
        return empty_penalty_takers_df()

    work = master_df.copy()
    pv_col = "PV" if "PV" in work.columns else "Pv"
    work["_R"] = work["R"].astype(str).str.strip().str.upper()
    work["_Squadra"] = work["Squadra"].astype(str).str.strip().map(canonical_team_name)
    work["_PV"] = pd.to_numeric(work[pv_col], errors="coerce").fillna(0.0) if pv_col in work.columns else 0.0
    work["_Rc"] = pd.to_numeric(work["Rc"], errors="coerce").fillna(0.0) if "Rc" in work.columns else 0.0
    work["_Rplus"] = pd.to_numeric(work["R+"], errors="coerce").fillna(0.0) if "R+" in work.columns else 0.0
    work["_xG"] = pd.to_numeric(work["xG"], errors="coerce").fillna(0.0) if "xG" in work.columns else 0.0
    work["_Gf"] = pd.to_numeric(work["Gf"], errors="coerce").fillna(0.0) if "Gf" in work.columns else 0.0
    work["_Overall"] = pd.to_numeric(work["Overall"], errors="coerce").fillna(50.0) if "Overall" in work.columns else 50.0
    work["_xFM"] = (
        pd.to_numeric(work["xFM"], errors="coerce").fillna(5.5)
        if "xFM" in work.columns
        else (pd.to_numeric(work["FM"], errors="coerce").fillna(5.5) if "FM" in work.columns else 5.5)
    )
    work["_stop"] = (
        pd.to_numeric(work["giornate_stop"], errors="coerce").fillna(0).astype(int)
        if "giornate_stop" in work.columns
        else 0
    )

    outfield = work[work["_R"] != "P"].copy()
    if outfield.empty:
        return empty_penalty_takers_df()

    rows: list[dict[str, Any]] = []
    for team in sorted(outfield["_Squadra"].dropna().unique(), key=str.lower):
        sub = outfield[outfield["_Squadra"] == team].copy()
        if sub.empty:
            continue

        # 1. Tiratori con rigori realmente calciati in stagione
        takers_obs = sub[sub["_Rc"] > 0].copy()
        chosen: list[str] = []
        if not takers_obs.empty:
            takers_obs["_conv"] = np.where(takers_obs["_Rc"] > 0, takers_obs["_Rplus"] / takers_obs["_Rc"], 0.0)
            takers_obs["_avail_ok"] = (takers_obs["_stop"] < 12).astype(int)
            takers_obs = takers_obs.sort_values(
                by=["_Rc", "_conv", "_avail_ok", "_PV", "_xFM"],
                ascending=[False, False, False, False, False],
            )
            for nm in takers_obs["Nome"].astype(str).str.strip().tolist():
                if nm and nm not in chosen:
                    chosen.append(nm)
                if len(chosen) >= 2:
                    break

        # 2. Fallback offensivo (A / C ad alta titolarità e alto xG/Overall) per completare i 2 slot
        if len(chosen) < 2:
            rem = sub[~sub["Nome"].astype(str).str.strip().isin(chosen)].copy()
            off_rem = rem[rem["_R"].isin(["A", "C"])].copy()
            pool = off_rem if not off_rem.empty else rem
            if not pool.empty:
                role_bonus = np.where(pool["_R"] == "A", 1.25, np.where(pool["_R"] == "C", 0.70, 0.0))
                goal_sig = np.where(pool["_xG"] > 0.0, pool["_xG"], pool["_Gf"])
                max_pv_team = max(float(pool["_PV"].max()), 1.0)
                tit_rate = np.clip(pool["_PV"] / max_pv_team, 0.0, 1.0)
                avail_pen = np.where(pool["_stop"] >= 12, -5.0, np.where(pool["_stop"] >= 5, -1.5, 0.0))
                pool["_hier_score"] = (
                    role_bonus
                    + 0.45 * goal_sig
                    + 0.04 * (pool["_Overall"] - 50.0)
                    + 1.30 * tit_rate
                    + 0.25 * (pool["_xFM"] - 6.0)
                    + avail_pen
                )
                pool = pool.sort_values(by=["_hier_score", "_PV", "_xFM"], ascending=[False, False, False])
                for nm in pool["Nome"].astype(str).str.strip().tolist():
                    if nm and nm not in chosen:
                        chosen.append(nm)
                    if len(chosen) >= 2:
                        break

        rows.append(
            {
                "Squadra": team,
                "rigorista_1": chosen[0] if len(chosen) >= 1 else "",
                "rigorista_2": chosen[1] if len(chosen) >= 2 else "",
                "fonte": "auto",
            }
        )

    return _normalize_rigoristi_df(pd.DataFrame(rows, columns=list(RIGORISTI_COLS)))


def load_penalty_takers(csv_path: Path | str = DEFAULT_RIGORISTI_PATH) -> pd.DataFrame:
    """Carica `rigoristi.csv` (restituisce DataFrame vuoto se assente)."""
    path = Path(csv_path)
    if not path.exists():
        return empty_penalty_takers_df()
    try:
        raw = pd.read_csv(path)
    except Exception as exc:
        logger.warning("Impossibile leggere %s (%s): uso rigoristi auto.", path, exc)
        return empty_penalty_takers_df()
    return _normalize_rigoristi_df(raw)


def merge_penalty_takers_with_manual(
    inferred_df: pd.DataFrame,
    existing_csv_path: Path | str = DEFAULT_RIGORISTI_PATH,
) -> pd.DataFrame:
    """Fonde i rigoristi inferiti con eventuali override manuali (`fonte == 'manual'` vince sempre)."""
    existing = load_penalty_takers(existing_csv_path)
    manual_rows = existing[existing["fonte"] == "manual"].copy() if not existing.empty else empty_penalty_takers_df()
    manual_teams = {s.lower() for s in manual_rows["Squadra"].astype(str)} if not manual_rows.empty else set()

    auto_clean = _normalize_rigoristi_df(inferred_df)
    if not auto_clean.empty:
        auto_clean = auto_clean.copy()
        if manual_teams:
            auto_clean = auto_clean[~auto_clean["Squadra"].str.lower().isin(manual_teams)].copy()

    combined = pd.concat([auto_clean, manual_rows], ignore_index=True)
    return _normalize_rigoristi_df(combined)


def save_manual_penalty_override(
    squadra: str,
    rigorista_1: str,
    rigorista_2: str = "",
    csv_path: Path | str = DEFAULT_RIGORISTI_PATH,
) -> pd.DataFrame:
    """Salva o aggiorna un override manuale persistente per i rigoristi di una squadra (`fonte = 'manual'`)."""
    sq_clean = canonical_team_name(str(squadra).strip())
    if not sq_clean:
        raise ValueError("La squadra è obbligatoria per salvare un override rigoristi.")

    existing = load_penalty_takers(csv_path)
    if not existing.empty:
        existing = existing[existing["Squadra"].str.lower() != sq_clean.lower()].copy()

    new_row = pd.DataFrame(
        [
            {
                "Squadra": sq_clean,
                "rigorista_1": str(rigorista_1 or "").strip(),
                "rigorista_2": str(rigorista_2 or "").strip(),
                "fonte": "manual",
            }
        ],
        columns=list(RIGORISTI_COLS),
    )
    updated = _normalize_rigoristi_df(pd.concat([existing, new_row], ignore_index=True))
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    updated.to_csv(path, index=False)
    return updated


def resolve_penalty_takers(
    master_df: pd.DataFrame,
    csv_path: Path | str | None = DEFAULT_RIGORISTI_PATH,
    rigoristi_df: pd.DataFrame | None = None,
    save_csv: bool = False,
) -> pd.DataFrame:
    """Restituisce la tabella rigoristi finale combinando auto-inferenza + override manuali."""
    if rigoristi_df is not None:
        return _normalize_rigoristi_df(rigoristi_df)

    inferred = infer_penalty_takers(master_df)
    if csv_path is not None:
        merged = merge_penalty_takers_with_manual(inferred, existing_csv_path=csv_path)
        if save_csv and not merged.empty:
            out_file = Path(csv_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            merged.to_csv(out_file, index=False)
        return merged
    return inferred


def compute_penalty_adjustments(
    df: pd.DataFrame,
    rigoristi_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """Calcola `rigorista_rank` (`1`/`2`/`0`), `rigorista_badge` (`🎯 1°`/`🎯 2°`/`""`) e `penalty_xfm_adj`.

    Calibrazione anti-doppio conteggio:
      - `observed_pen_rate = (Rc / max(PV, 1)) * min(1, PV / 4)` (shrunk verso 0 se `PV < 4`).
      - Per `rank == 1`: `clip((0.14 - min(observed_pen_rate, 0.14)) * 2.0, 0.0, 0.28)`.
      - Per `rank == 2`: `clip((0.025 - min(observed_pen_rate, 0.025)) * 2.0, 0.0, 0.05)`.
    """
    n = len(df)
    ranks = np.zeros(n, dtype=int)
    badges: list[str] = [""] * n
    adjs = np.zeros(n, dtype=float)

    if df.empty or rigoristi_df is None or rigoristi_df.empty:
        return pd.DataFrame(
            {
                "rigorista_rank": ranks,
                "rigorista_badge": badges,
                "penalty_xfm_adj": adjs,
            },
            index=df.index,
        )

    rig_clean = _normalize_rigoristi_df(rigoristi_df)
    rank1_by_team: dict[str, str] = {}
    rank2_by_team: dict[str, str] = {}
    for rec in rig_clean.to_dict(orient="records"):
        sq_k = str(rec["Squadra"]).strip().lower()
        r1 = str(rec["rigorista_1"]).strip().lower()
        r2 = str(rec["rigorista_2"]).strip().lower()
        if sq_k:
            if r1:
                rank1_by_team[sq_k] = r1
            if r2:
                rank2_by_team[sq_k] = r2

    pv_col = "PV" if "PV" in df.columns else "Pv"
    pv_vals = pd.to_numeric(df[pv_col], errors="coerce").fillna(0.0).to_numpy(dtype=float) if pv_col in df.columns else np.zeros(n)
    rc_vals = pd.to_numeric(df["Rc"], errors="coerce").fillna(0.0).to_numpy(dtype=float) if "Rc" in df.columns else np.zeros(n)

    for idx, rec in enumerate(df[["Nome", "Squadra"]].to_dict(orient="records")):
        nm_k = str(rec["Nome"]).strip().lower()
        sq_k = canonical_team_name(str(rec.get("Squadra", "")).strip()).lower()
        rank = 0
        if rank1_by_team.get(sq_k) == nm_k:
            rank = 1
        elif rank2_by_team.get(sq_k) == nm_k:
            rank = 2

        if rank == 0:
            continue

        ranks[idx] = rank
        badges[idx] = "🎯 1°" if rank == 1 else "🎯 2°"

        pv_i = float(pv_vals[idx])
        rc_i = max(0.0, float(rc_vals[idx]))
        if pv_i > 0.0:
            raw_rate = rc_i / pv_i
            shrink = min(1.0, pv_i / PENALTY_OBS_SHRINK_PV)
            obs_rate = raw_rate * shrink
        else:
            obs_rate = 0.0

        if rank == 1:
            residual = EXPECTED_PEN_RATE_RANK1 - min(obs_rate, EXPECTED_PEN_RATE_RANK1)
            adjs[idx] = float(np.clip(residual * PENALTY_NET_VALUE, 0.0, PENALTY_ADJ_MAX_RANK1))
        else:
            residual = EXPECTED_PEN_RATE_RANK2 - min(obs_rate, EXPECTED_PEN_RATE_RANK2)
            adjs[idx] = float(np.clip(residual * PENALTY_NET_VALUE, 0.0, PENALTY_ADJ_MAX_RANK2))

    return pd.DataFrame(
        {
            "rigorista_rank": ranks,
            "rigorista_badge": badges,
            "penalty_xfm_adj": np.round(adjs, 4),
        },
        index=df.index,
    )
