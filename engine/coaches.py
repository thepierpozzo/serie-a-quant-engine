"""Dominio Allenatori Serie A e calcolo read-only del Fattore Impatto Allenatore (FIA) per ruolo."""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from engine.ingestion import canonical_team_name
from engine.metrics import ROLE_ORDER
from engine.player_profile import build_serie_a_team_profile

DEFAULT_COACHES_REGISTRY: dict[str, dict[str, Any]] = {
    "Atalanta": {
        "nome": "Maurizio Sarri",
        "modulo_preferito": "4-3-3",
        "nazionalita": "Italia",
        "eta": None,
    },
    "Bologna": {
        "nome": "Raffaele Palladino",
        "modulo_preferito": "3-4-2-1",
        "nazionalita": "Italia",
        "eta": None,
    },
    "Cagliari": {
        "nome": "Fabio Pisacane",
        "modulo_preferito": "4-2-3-1",
        "nazionalita": "Italia",
        "eta": None,
    },
    "Como": {
        "nome": "Cesc Fàbregas",
        "modulo_preferito": "4-2-3-1",
        "nazionalita": "Spagna",
        "eta": None,
    },
    "Empoli": {
        "nome": "Roberto D'Aversa",
        "modulo_preferito": "3-5-2",
        "nazionalita": "Italia",
        "eta": None,
    },
    "Fiorentina": {
        "nome": "Paolo Vanoli",
        "modulo_preferito": "3-5-2",
        "nazionalita": "Italia",
        "eta": None,
    },
    "Frosinone": {
        "nome": "Massimiliano Alvini",
        "modulo_preferito": "3-4-2-1",
        "nazionalita": "Italia",
        "eta": None,
    },
    "Genoa": {
        "nome": "Daniele De Rossi",
        "modulo_preferito": "3-5-2",
        "nazionalita": "Italia",
        "eta": None,
    },
    "Inter": {
        "nome": "Cristian Chivu",
        "modulo_preferito": "3-5-2",
        "nazionalita": "Romania",
        "eta": None,
    },
    "Juventus": {
        "nome": "Luciano Spalletti",
        "modulo_preferito": "4-2-3-1",
        "nazionalita": "Italia",
        "eta": None,
    },
    "Lazio": {
        "nome": "Gennaro Gattuso",
        "modulo_preferito": "4-3-3",
        "nazionalita": "Italia",
        "eta": None,
    },
    "Lecce": {
        "nome": "Eusebio Di Francesco",
        "modulo_preferito": "4-3-3",
        "nazionalita": "Italia",
        "eta": None,
    },
    "Milan": {
        "nome": "Rúben Amorim",
        "modulo_preferito": "3-4-2-1",
        "nazionalita": "Portogallo",
        "eta": None,
    },
    "Monza": {
        "nome": "Ivan Jurić",
        "modulo_preferito": "3-4-2-1",
        "nazionalita": "Croazia",
        "eta": None,
    },
    "Napoli": {
        "nome": "Massimiliano Allegri",
        "modulo_preferito": "4-3-3",
        "nazionalita": "Italia",
        "eta": None,
    },
    "Parma": {
        "nome": "Alberto Gilardino",
        "modulo_preferito": "3-5-2",
        "nazionalita": "Italia",
        "eta": None,
    },
    "Roma": {
        "nome": "Gian Piero Gasperini",
        "modulo_preferito": "3-4-2-1",
        "nazionalita": "Italia",
        "eta": None,
    },
    "Sassuolo": {
        "nome": "Roberto D'Aversa",
        "modulo_preferito": "4-3-3",
        "nazionalita": "Italia",
        "eta": None,
    },
    "Torino": {
        "nome": "Ignazio Abate",
        "modulo_preferito": "4-3-3",
        "nazionalita": "Italia",
        "eta": None,
    },
    "Udinese": {
        "nome": "Paolo Zanetti",
        "modulo_preferito": "3-5-2",
        "nazionalita": "Italia",
        "eta": None,
    },
    "Venezia": {
        "nome": "Davide Nicola",
        "modulo_preferito": "3-5-2",
        "nazionalita": "Italia",
        "eta": None,
    },
    "Verona": {
        "nome": "Paolo Zanetti",
        "modulo_preferito": "4-2-3-1",
        "nazionalita": "Italia",
        "eta": None,
    },
}

DEFAULT_FIA_SHRINKAGE_K: float = 15.0
DEFAULT_FIA_ZERO_EPS: float = 0.005


def normalize_fia_value(val: Any, eps: float = DEFAULT_FIA_ZERO_EPS) -> float:
    """Normalizza un valore `FIA` azzerando rumore numerico (`|val| < eps`) e `-0.0`."""
    try:
        num = float(val)
    except (TypeError, ValueError):
        return 0.0
    if not np.isfinite(num) or abs(num) < float(eps):
        return 0.0
    return float(num)


def format_fia_signed(val: Any, eps: float = DEFAULT_FIA_ZERO_EPS) -> str:
    """Formatta un valore `FIA` con segno evitando `'-0.00'` (restituisce `'0.00'` per valori neutri)."""
    norm = normalize_fia_value(val, eps=eps)
    if norm == 0.0:
        return "0.00"
    return f"{norm:+.2f}"


def _parse_season_sort_key(raw: Any) -> int:
    s = str(raw or "").strip()
    m = re.search(r"(\d{4})", s)
    return int(m.group(1)) if m else 0


def _clean_optional_str(val: Any) -> str | None:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    s = str(val).strip()
    return s if s and s.lower() not in ("nan", "none", "null") else None


def _clean_optional_int(val: Any) -> int | None:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    try:
        f = float(val)
        return int(round(f)) if np.isfinite(f) and f > 0 else None
    except (TypeError, ValueError):
        return None


def _detect_csv_separator(path: Path) -> str:
    try:
        first_line = path.read_text(encoding="utf-8", errors="ignore").splitlines()[0]
    except (OSError, IndexError):
        return ","
    return ";" if first_line.count(";") > first_line.count(",") else ","


def _canonical_key(team_name: str) -> str:
    return canonical_team_name(str(team_name or "").strip()).strip().lower()


def load_coaches_registry(
    coaches_map_path: Path | str | None = None,
) -> dict[str, dict[str, Any]]:
    """Carica l'anagrafica allenatori partendo dal fallback pubblico e sovrascrivendo con `coaches_map.csv` se presente."""
    registry: dict[str, dict[str, Any]] = copy.deepcopy(DEFAULT_COACHES_REGISTRY)
    if coaches_map_path is None:
        return registry

    path = Path(coaches_map_path)
    if not path.exists() or not path.is_file():
        return registry

    try:
        sep = _detect_csv_separator(path)
        cdf = pd.read_csv(path, sep=sep)
    except Exception:
        return registry

    if cdf.empty or "Squadra" not in cdf.columns or "Allenatore" not in cdf.columns:
        return registry

    work = cdf.copy()
    work["_team_clean"] = work["Squadra"].astype(str).str.strip()
    work["_team_key"] = work["_team_clean"].map(_canonical_key)
    work["_coach_clean"] = work["Allenatore"].fillna("").astype(str).str.strip()
    work = work[(work["_team_clean"] != "") & (work["_coach_clean"] != "")].copy()
    if work.empty:
        return registry

    if "Stagione" in work.columns:
        work["_season_num"] = work["Stagione"].map(_parse_season_sort_key)
        work = work.sort_values("_season_num", kind="stable")

    latest = work.drop_duplicates(subset=["_team_key"], keep="last")
    existing_by_key = {_canonical_key(k): k for k in registry}

    for row in latest.to_dict(orient="records"):
        t_key = str(row["_team_key"])
        reg_key = existing_by_key.get(t_key, canonical_team_name(str(row["_team_clean"])))
        base_entry = dict(
            registry.get(
                reg_key,
                {
                    "nome": "",
                    "modulo_preferito": None,
                    "nazionalita": None,
                    "eta": None,
                },
            )
        )
        base_entry["nome"] = str(row["_coach_clean"])
        if "modulo_preferito" in row:
            mod_opt = _clean_optional_str(row.get("modulo_preferito"))
            if mod_opt:
                base_entry["modulo_preferito"] = mod_opt
        if "nazionalita" in row:
            nat_opt = _clean_optional_str(row.get("nazionalita"))
            if nat_opt:
                base_entry["nazionalita"] = nat_opt
        if "eta" in row:
            age_opt = _clean_optional_int(row.get("eta"))
            if age_opt is not None:
                base_entry["eta"] = age_opt
        registry[reg_key] = base_entry
        existing_by_key[t_key] = reg_key

    return registry


def get_coach_metadata(
    team_name: str,
    coaches_registry: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Restituisce i metadati allenatore per una squadra, con fallback `'Allenatore <Squadra>'`."""
    team_clean = str(team_name or "").strip()
    reg = coaches_registry if coaches_registry is not None else DEFAULT_COACHES_REGISTRY
    if not team_clean:
        return {
            "nome": "Allenatore Sconosciuto",
            "squadra": "",
            "modulo_preferito": None,
            "nazionalita": None,
            "eta": None,
            "from_registry": False,
        }

    target_lower = team_clean.lower()
    target_canon = _canonical_key(team_clean)
    matched_entry: dict[str, Any] | None = None

    for k, entry in reg.items():
        if k.strip().lower() == target_lower or _canonical_key(k) == target_canon:
            matched_entry = entry
            break

    if matched_entry is None or not str(matched_entry.get("nome") or "").strip():
        return {
            "nome": f"Allenatore {team_clean}",
            "squadra": team_clean,
            "modulo_preferito": None,
            "nazionalita": None,
            "eta": None,
            "from_registry": False,
        }

    return {
        "nome": str(matched_entry["nome"]).strip(),
        "squadra": team_clean,
        "modulo_preferito": _clean_optional_str(matched_entry.get("modulo_preferito")),
        "nazionalita": _clean_optional_str(matched_entry.get("nazionalita")),
        "eta": _clean_optional_int(matched_entry.get("eta")),
        "from_registry": True,
    }


def _weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    w_sum = float(weights.sum())
    if w_sum <= 0.0:
        return 0.0
    return float((values * weights).sum() / w_sum)


def compute_coach_impact_by_role(
    master_df: pd.DataFrame,
    k: float = DEFAULT_FIA_SHRINKAGE_K,
) -> pd.DataFrame:
    """Calcola in modo read-only il Fattore Impatto Allenatore (`FIA`) per squadra e ruolo Classic.

    Per ogni ruolo `R` in `{"P", "D", "C", "A"}`:
      - Baseline di lega: media `FM` pesata per `PV` sui giocatori con `PV >= 3` (fallback `PV >= 1`).
      - Per squadra/ruolo: `FIA_R = (team_role_fm - league_role_fm) * (role_pv_sum / (role_pv_sum + k))`.
    Non modifica `master_df`, né altera `Overall` o `xFM`.
    """
    cols = [
        "Squadra",
        "FIA_P",
        "FIA_D",
        "FIA_C",
        "FIA_A",
        "FIA_totale",
        "pv_P",
        "pv_D",
        "pv_C",
        "pv_A",
        "rank_P",
        "rank_D",
        "rank_C",
        "rank_A",
        "rank_FIA",
    ]
    if (
        master_df is None
        or master_df.empty
        or not {"Squadra", "R", "FM", "PV"}.issubset(master_df.columns)
    ):
        return pd.DataFrame(columns=cols)

    shrink_k = max(0.0, float(k))
    work = master_df[["Squadra", "R", "FM", "PV"]].copy()
    work["Squadra"] = work["Squadra"].astype(str).str.strip()
    work["R"] = work["R"].astype(str).str.strip().str.upper()
    work["FM"] = pd.to_numeric(work["FM"], errors="coerce")
    work["PV"] = pd.to_numeric(work["PV"], errors="coerce").fillna(0.0).clip(lower=0.0)
    work = work[(work["Squadra"] != "") & work["R"].isin(ROLE_ORDER)].copy()
    if work.empty:
        return pd.DataFrame(columns=cols)

    # Baseline di lega per ruolo (PV >= 3, fallback PV >= 1)
    league_baselines: dict[str, float] = {}
    for role in ROLE_ORDER:
        r_all = work[(work["R"] == role) & work["FM"].notna() & (work["PV"] > 0.0)]
        r_base = r_all[r_all["PV"] >= 3.0]
        if r_base.empty:
            r_base = r_all[r_all["PV"] >= 1.0]
        if r_base.empty:
            r_base = r_all
        league_baselines[role] = _weighted_mean(r_base["FM"], r_base["PV"]) if not r_base.empty else 0.0

    teams = sorted(work["Squadra"].unique().tolist())
    records: list[dict[str, Any]] = []
    for team in teams:
        rec: dict[str, Any] = {"Squadra": team}
        role_vals: list[float] = []
        for role in ROLE_ORDER:
            grp = work[
                (work["Squadra"] == team)
                & (work["R"] == role)
                & work["FM"].notna()
                & (work["PV"] > 0.0)
            ]
            pv_sum = float(grp["PV"].sum()) if not grp.empty else 0.0
            if pv_sum > 0.0:
                team_fm = _weighted_mean(grp["FM"], grp["PV"])
                shrink = pv_sum / (pv_sum + shrink_k) if (pv_sum + shrink_k) > 0.0 else 0.0
                fia_val = (team_fm - league_baselines[role]) * shrink
            else:
                fia_val = 0.0
            rec[f"FIA_{role}"] = normalize_fia_value(round(float(fia_val), 4))
            rec[f"pv_{role}"] = int(round(pv_sum))
            role_vals.append(float(fia_val))
        rec["FIA_totale"] = normalize_fia_value(round(float(np.mean(role_vals)) if role_vals else 0.0, 4))
        records.append(rec)

    out = pd.DataFrame(records)
    for role in ROLE_ORDER:
        out[f"rank_{role}"] = out[f"FIA_{role}"].rank(method="min", ascending=False).astype(int)
    out["rank_FIA"] = out["FIA_totale"].rank(method="min", ascending=False).astype(int)
    out = out.sort_values(by=["FIA_totale", "Squadra"], ascending=[False, True]).reset_index(drop=True)
    return out[cols]


def attach_fia_column(
    master_df: pd.DataFrame,
    k: float = DEFAULT_FIA_SHRINKAGE_K,
) -> pd.DataFrame:
    """Restituisce una copia di `master_df` con colonna read-only `FIA` del ruolo nella squadra.

    Non altera `Overall`, `xFM` né altri campi del DataFrame originale.
    """
    if master_df is None:
        return pd.DataFrame()
    out = master_df.copy()
    if out.empty:
        out["FIA"] = pd.Series(dtype=float, index=out.index)
        return out

    fia_df = compute_coach_impact_by_role(out, k=k)
    lookup: dict[tuple[str, str], float] = {}
    for row in fia_df.to_dict(orient="records"):
        sq = str(row["Squadra"]).strip().lower()
        for role in ROLE_ORDER:
            lookup[(sq, role)] = normalize_fia_value(round(float(row[f"FIA_{role}"]), 2))

    if {"Squadra", "R"}.issubset(out.columns):
        out["FIA"] = [
            lookup.get((str(sq or "").strip().lower(), str(r or "").strip().upper()), 0.0)
            for sq, r in zip(out["Squadra"].tolist(), out["R"].tolist())
        ]
    else:
        out["FIA"] = 0.0
    return out


def build_coach_profile(
    master_df: pd.DataFrame,
    squad_name: str,
    coaches_registry: dict[str, dict[str, Any]] | None = None,
    calendario_df: pd.DataFrame | None = None,
    voti_df: pd.DataFrame | None = None,
    fia_df: pd.DataFrame | None = None,
    k: float = DEFAULT_FIA_SHRINKAGE_K,
) -> dict[str, Any]:
    """Costruisce il profilo completo allenatore riusando `build_serie_a_team_profile`."""
    team_profile = build_serie_a_team_profile(
        master_df=master_df,
        team_name=squad_name,
        calendario_df=calendario_df,
        voti_df=voti_df,
    )
    display_team = str(team_profile["team_name"])
    coach_meta = get_coach_metadata(display_team, coaches_registry=coaches_registry)

    fia_table = fia_df if (fia_df is not None and not fia_df.empty) else compute_coach_impact_by_role(master_df, k=k)
    total_coaches = int(len(fia_table))
    fia_by_role = {r: 0.0 for r in ROLE_ORDER}
    rank_by_role = {r: total_coaches or 1 for r in ROLE_ORDER}
    pv_by_role = {r: 0 for r in ROLE_ORDER}
    fia_totale = 0.0
    fia_rank = total_coaches or 1

    if not fia_table.empty and "Squadra" in fia_table.columns:
        target_l = display_team.strip().lower()
        target_c = _canonical_key(display_team)
        match_rows = fia_table[
            fia_table["Squadra"].astype(str).map(
                lambda s: s.strip().lower() == target_l or _canonical_key(s) == target_c
            )
        ]
        if not match_rows.empty:
            frow = match_rows.iloc[0]
            fia_by_role = {r: normalize_fia_value(round(float(frow.get(f"FIA_{r}", 0.0) or 0.0), 2)) for r in ROLE_ORDER}
            rank_by_role = {r: int(frow.get(f"rank_{r}", total_coaches) or total_coaches) for r in ROLE_ORDER}
            pv_by_role = {r: int(frow.get(f"pv_{r}", 0) or 0) for r in ROLE_ORDER}
            fia_totale = normalize_fia_value(round(float(frow.get("FIA_totale", 0.0) or 0.0), 2))
            fia_rank = int(frow.get("rank_FIA", total_coaches) or total_coaches)

    preferred_module = str(
        coach_meta.get("modulo_preferito") or team_profile["probable_xi"]["module"]
    )

    return {
        "coach": coach_meta,
        "preferred_module": preferred_module,
        "probable_xi": team_profile["probable_xi"],
        "season_stats": team_profile["season_stats"],
        "next_match": team_profile["next_match"],
        "fia": {
            "by_role": fia_by_role,
            "rank_by_role": rank_by_role,
            "pv_by_role": pv_by_role,
            "totale": fia_totale,
            "rank": fia_rank,
            "total_coaches": total_coaches,
            "k": float(k),
        },
    }
