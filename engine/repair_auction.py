"""Motore Asta di Riparazione: svincolati, consigli svincoli e prezzi max bid."""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from engine.ingestion import DATA_RAW_DIR, _normalize_team, canonical_team_name
from engine.injuries import (
    LONG_TERM_STOP_THRESHOLD,
    SEVERE_STOP_THRESHOLD,
    STATO_STAGIONE_FINITA,
    format_injury_badge,
    normalize_injury_status,
)
from engine.metrics import (
    N_TOT,
    ROLE_BUDGET_SHARE,
    ROLE_ORDER,
    VOR_EXPONENT,
    detect_current_matchday,
)

CLASSIC_SLOTS: dict[str, int] = {"P": 3, "D": 8, "C": 8, "A": 6}
DEFAULT_LIVE_AUCTION_PATH: Path = DATA_RAW_DIR / "auction_live_state.json"

# Coppie di club Serie A con alternanza casa/trasferta strutturale (stesso stadio)
SERIE_A_STADIUM_PAIRS: dict[str, str] = {
    "inter": "milan",
    "milan": "inter",
    "roma": "lazio",
    "lazio": "roma",
    "juventus": "torino",
    "torino": "juventus",
}

REFUND_RULES: dict[str, str] = {
    "qta_100": "100% Quotazione Attuale (Qt.A)",
    "qta_50": "50% Quotazione Attuale (Qt.A)",
    "qti_100": "100% Quotazione Iniziale (Qt.I)",
    "fixed_1": "1 credito fisso",
}

VERDICT_CUT: str = "🔴 Da Svincolare"
VERDICT_EVAL: str = "🟡 Da Valutare"
VERDICT_KEEP: str = "🟢 Tenere"


def extract_all_rostered_names(rosters_dict: dict[str, Any] | None) -> set[str]:
    """Estrae l'insieme di tutti i nomi giocatore già presenti nelle squadre della lega."""
    if not rosters_dict or not isinstance(rosters_dict, dict):
        return set()

    rose_map = rosters_dict.get("rose", rosters_dict)
    if not isinstance(rose_map, dict):
        return set()

    names: set[str] = set()
    for players in rose_map.values():
        if not isinstance(players, list):
            continue
        for item in players:
            if isinstance(item, dict):
                nm = str(item.get("nome", "")).strip()
            else:
                nm = str(item).strip()
            if nm:
                names.add(nm)
    return names


def _extract_team_roster_entries(
    rosters_dict: dict[str, Any],
    team_name: str,
) -> list[dict[str, Any]]:
    """Restituisce `[{"nome": str, "costo": int}]` per una squadra della lega."""
    rose_map = rosters_dict.get("rose", rosters_dict)
    if not isinstance(rose_map, dict) or team_name not in rose_map:
        raise KeyError(f"Squadra '{team_name}' non trovata nelle rose della lega.")

    entries: list[dict[str, Any]] = []
    for item in rose_map[team_name]:
        if isinstance(item, dict):
            nm = str(item.get("nome", "")).strip()
            costo = int(item.get("costo", 0) or 0)
        else:
            nm = str(item).strip()
            costo = 0
        if nm:
            entries.append({"nome": nm, "costo": costo})
    return entries


def get_free_agents(
    master_df: pd.DataFrame,
    rosters_dict: dict[str, Any] | None = None,
    rostered_names: set[str] | None = None,
) -> pd.DataFrame:
    """Restituisce il DataFrame degli svincolati liberi escludendo tutti i giocatori nelle rose."""
    if master_df.empty:
        return master_df.copy()

    taken = set(rostered_names or set()) | extract_all_rostered_names(rosters_dict)
    if not taken:
        return master_df.copy().reset_index(drop=True)

    taken_lower = {n.strip().lower() for n in taken if n.strip()}
    mask_free = ~master_df["Nome"].astype(str).str.strip().str.lower().isin(taken_lower)
    return master_df.loc[mask_free].copy().reset_index(drop=True)


def scale_auction_prices(
    df: pd.DataFrame,
    budget_asta: int = 500,
    base_budget: int = 500,
    max_bid_premium: float = 0.15,
) -> pd.DataFrame:
    """Scala `PCA Classic` al budget asta desiderato e aggiunge `Prezzo Asta (cr)` e `Max Bid (+15%)`."""
    out = df.copy()
    scale = float(max(budget_asta, 1)) / float(max(base_budget, 1))
    pca_vals = (
        pd.to_numeric(out["PCA Classic"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if "PCA Classic" in out.columns
        else np.zeros(len(out), dtype=float)
    )
    scaled = np.round(pca_vals * scale, 1)
    max_bid = np.where(scaled > 0.0, np.round(scaled * (1.0 + max_bid_premium), 1), 0.0)
    out["Prezzo Asta (cr)"] = scaled
    out["Max Bid (+15%)"] = max_bid
    return out


def _find_col(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    cols_lower = {str(c).strip().lower(): str(c) for c in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return cand
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    return None


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return default
    try:
        out = float(val)
        return out if np.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def _resolve_qta_and_refund(
    row: dict[str, Any],
    qta_col: str | None,
    qti_col: str | None,
    refund_rule: str,
) -> tuple[int, int]:
    """Calcola `(qta_effettiva, crediti_recupero)` secondo `refund_rule` con fallback `PCA / 4`."""
    pca_val = max(0.0, _safe_float(row.get("PCA Classic"), 0.0))
    proxy_qt = max(1.0, float(round(pca_val / 4.0)))

    qta_raw = _safe_float(row.get(qta_col), float("nan")) if qta_col else float("nan")
    qti_raw = _safe_float(row.get(qti_col), float("nan")) if qti_col else float("nan")

    qta_val = qta_raw if (np.isfinite(qta_raw) and qta_raw > 0) else proxy_qt
    qti_val = qti_raw if (np.isfinite(qti_raw) and qti_raw > 0) else qta_val

    rule = str(refund_rule).strip().lower()
    if rule == "qta_100":
        refund = max(1, int(round(qta_val)))
    elif rule == "qta_50":
        refund = max(1, int(round(qta_val * 0.5)))
    elif rule == "qti_100":
        refund = max(1, int(round(qti_val)))
    elif rule == "fixed_1":
        refund = 1
    else:
        raise ValueError(f"Regola recupero non valida: {refund_rule!r}. Valori: {tuple(REFUND_RULES.keys())}")

    return int(round(qta_val)), refund


def recommend_cuts(
    team_name: str,
    master_df: pd.DataFrame,
    rosters_dict: dict[str, Any],
    refund_rule: str = "qta_100",
    min_keep_overall: float | None = None,
) -> pd.DataFrame:
    """Valuta tutti i giocatori della rosa e assegna `cut_score` (0–100), verdetto e motivazione."""
    if refund_rule not in REFUND_RULES:
        raise ValueError(f"Regola recupero non valida: {refund_rule!r}")

    entries = _extract_team_roster_entries(rosters_dict, team_name)
    free_agents = get_free_agents(master_df, rosters_dict)
    current_g = detect_current_matchday(master_df)
    rem_g = float(max(N_TOT - current_g, 1))

    qta_col = _find_col(master_df, ("Qt.A", "QtA", "Qt. A", "Quotazione Attuale"))
    qti_col = _find_col(master_df, ("Qt.I", "QtI", "Qt. I", "Quotazione Iniziale"))
    pv_col = "PV" if "PV" in master_df.columns else "Pv"

    # Indicizza master_df per nome (esatto e lowercase)
    master_lookup: dict[str, dict[str, Any]] = {}
    for rec in master_df.to_dict(orient="records"):
        nm = str(rec.get("Nome", "")).strip()
        if nm:
            master_lookup[nm] = rec
            master_lookup.setdefault(nm.lower(), rec)

    # Trova migliori svincolati schierabili per ruolo (PV >= 1, xPV >= 8 e non lungodegenti)
    best_fa_by_role: dict[str, dict[str, Any] | None] = {}
    for role in ROLE_ORDER:
        fa_r = free_agents[free_agents["R"] == role].copy()
        if fa_r.empty:
            best_fa_by_role[role] = None
            continue
        if "giornate_stop" in fa_r.columns:
            stop_fa = pd.to_numeric(fa_r["giornate_stop"], errors="coerce").fillna(0).astype(int)
            fa_r = fa_r[stop_fa < LONG_TERM_STOP_THRESHOLD].copy()
        if fa_r.empty:
            best_fa_by_role[role] = None
            continue
        pv_fa = pd.to_numeric(fa_r[pv_col], errors="coerce").fillna(0)
        xpv_fa = (
            pd.to_numeric(fa_r["xPV"], errors="coerce").fillna(0.0)
            if "xPV" in fa_r.columns
            else pv_fa.astype(float)
        )
        viable = fa_r[(pv_fa >= 1) & (xpv_fa >= min(8.0, max(3.0, 0.30 * rem_g)))]
        if viable.empty:
            viable = fa_r[pv_fa >= 1]
        if viable.empty:
            best_fa_by_role[role] = None
            continue
        viable = viable.sort_values(by=["Overall", "xFM"], ascending=[False, False])
        best_fa_by_role[role] = viable.iloc[0].to_dict()

    # Risolvi i giocatori della rosa con i loro dati master
    resolved_rows: list[dict[str, Any]] = []
    for ent in entries:
        nm = ent["nome"]
        row = master_lookup.get(nm) or master_lookup.get(nm.lower())
        if row is None:
            continue
        item = dict(row)
        item["_costo_asta"] = ent["costo"]
        resolved_rows.append(item)

    if not resolved_rows:
        return pd.DataFrame(
            columns=[
                "R",
                "Nome",
                "Squadra",
                "PV",
                "xPV",
                "Overall",
                "xFM",
                "PCA Classic",
                "Qt.A",
                "costo_asta",
                "crediti_recupero",
                "cut_score",
                "verdetto",
                "miglior_svincolato_ruolo",
                "delta_overall_upgrade",
                "delta_xfm_upgrade",
                "stato_infermeria",
                "giornate_stop",
                "infermeria_badge",
                "motivazione",
            ]
        )

    # Calcola ranking interno per ruolo nella rosa (1 = migliore del reparto, N = peggiore)
    by_role_sorted: dict[str, list[dict[str, Any]]] = {r: [] for r in ROLE_ORDER}
    for item in resolved_rows:
        r = str(item.get("R", "")).strip().upper()
        if r in by_role_sorted:
            by_role_sorted[r].append(item)

    rank_in_role: dict[str, tuple[int, int]] = {}
    for role, plist in by_role_sorted.items():
        plist.sort(key=lambda d: (_safe_float(d.get("Overall"), 50.0), _safe_float(d.get("xFM"), 5.0)), reverse=True)
        total_r = len(plist)
        for pos, p in enumerate(plist, start=1):
            rank_in_role[str(p["Nome"]).strip()] = (pos, total_r)

    out_rows: list[dict[str, Any]] = []
    for item in resolved_rows:
        nome = str(item["Nome"]).strip()
        role = str(item["R"]).strip().upper()
        squadra = str(item.get("Squadra", "")).strip()
        pv = int(_safe_float(item.get(pv_col), 0.0))
        xpv = _safe_float(item.get("xPV"), float(pv))
        overall = _safe_float(item.get("Overall"), 50.0)
        xfm = _safe_float(item.get("xFM"), 5.5)
        pca_val = max(0.0, _safe_float(item.get("PCA Classic"), 0.0))
        costo_asta = int(item.get("_costo_asta", 0))
        stato_inf = normalize_injury_status(item.get("stato_infermeria"))
        stop_g = max(0, int(round(_safe_float(item.get("giornate_stop"), 0.0))))
        motivo_stop = str(item.get("motivo_stop", item.get("motivo", "")) or "").strip()
        badge_inf = format_injury_badge(stato_inf, stop_g)
        is_severe_injury = (stato_inf == STATO_STAGIONE_FINITA) or (stop_g >= SEVERE_STOP_THRESHOLD)
        is_medium_injury = (not is_severe_injury) and (stop_g >= LONG_TERM_STOP_THRESHOLD)

        qta_disp, crediti_rec = _resolve_qta_and_refund(item, qta_col, qti_col, refund_rule)

        r_pos, r_tot = rank_in_role.get(nome, (1, 1))
        pos_frac = float(r_pos - 1) / float(max(r_tot - 1, 1))
        ov_weak = float(np.clip((75.0 - overall) / 22.0, 0.0, 1.0))
        comp_weak = 35.0 * (0.52 * pos_frac + 0.48 * ov_weak)

        # Perdita titolarità / infortunio lungo sulle giornate rimanenti
        xpv_rem = max(0.0, xpv - float(pv))
        avail_rate = float(np.clip(xpv_rem / rem_g, 0.0, 1.0))
        if pv == 0:
            comp_avail = 25.0
        else:
            comp_avail = 25.0 * float(np.clip((0.68 - avail_rate) / 0.50, 0.0, 1.0))

        # Upgrade disponibile dagli svincolati nello stesso ruolo
        best_fa = best_fa_by_role.get(role)
        if best_fa is not None:
            fa_name = str(best_fa["Nome"]).strip()
            fa_team = str(best_fa.get("Squadra", "")).strip()
            fa_ov = _safe_float(best_fa.get("Overall"), 50.0)
            fa_xfm = _safe_float(best_fa.get("xFM"), 5.5)
            delta_ov = round(fa_ov - overall, 1)
            delta_xfm = round(fa_xfm - xfm, 2)
            fa_label = f"{fa_name} ({fa_team}, Ov {fa_ov:.1f})"
        else:
            delta_ov = 0.0
            delta_xfm = 0.0
            fa_label = "—"

        comp_upgrade = 25.0 * float(np.clip(delta_ov / 12.0, 0.0, 1.0)) if delta_ov > 0 else 0.0

        # Convenienza economica: recupero alto rispetto al valore reale PCA (o costo d'asta gonfiato)
        fair_qt = max(1.0, pca_val / 4.0)
        econ_ratio = max(0.0, float(crediti_rec) - fair_qt) / float(max(crediti_rec, 5))
        comp_econ = 15.0 * float(np.clip(econ_ratio * 1.4, 0.0, 1.0))
        # Bonus leggero se un giocatore pagato caro all'asta è sceso sotto Ov 70 con PCA == 0
        if comp_econ < 6.0 and pca_val <= 0.1 and costo_asta >= 15 and overall < 72.0:
            comp_econ = max(comp_econ, 7.0)

        raw_score = comp_weak + comp_avail + comp_upgrade + comp_econ

        # Penalità esplicita per lungodegenti / stagione finita
        if is_severe_injury:
            raw_score = max(raw_score + 45.0, 74.0)
        elif is_medium_injury:
            raw_score = max(raw_score + 20.0, 45.0)

        # Protezione perni di reparto / soglia min_keep_overall (disattivata per lungodegenti gravi)
        if not is_severe_injury:
            if min_keep_overall is not None and overall >= float(min_keep_overall):
                raw_score = min(raw_score, 39.0)
            elif (not is_medium_injury) and r_pos == 1 and overall >= 80.0 and avail_rate >= 0.50:
                raw_score = min(raw_score, 35.0)

        cut_score = round(float(np.clip(raw_score, 0.0, 100.0)), 1)

        if cut_score >= 65.0:
            verdetto = VERDICT_CUT
        elif cut_score >= 40.0:
            verdetto = VERDICT_EVAL
        else:
            verdetto = VERDICT_KEEP

        # Motivazione testuale concisa e specifica
        reasons: list[str] = []
        if is_severe_injury:
            if stato_inf == STATO_STAGIONE_FINITA:
                reasons.append(f"Stagione finita ({motivo_stop})" if motivo_stop else "Stagione finita")
            else:
                reasons.append(
                    f"Lungo stop ({stop_g}g — {motivo_stop})" if motivo_stop else f"Lungo stop ({stop_g}g)"
                )
        elif is_medium_injury:
            reasons.append(
                f"Infortunio medio-lungo ({stop_g}g — {motivo_stop})"
                if motivo_stop
                else f"Infortunio medio-lungo ({stop_g}g)"
            )

        if verdetto == VERDICT_KEEP:
            if r_pos <= max(1, r_tot // 2):
                reasons.append(f"Titolare chiave ({r_pos}° {role} in rosa, Ov {overall:.1f})")
            else:
                reasons.append(f"Buon rendimento nel reparto (Ov {overall:.1f}, xPV {xpv:.0f})")
        else:
            if r_pos >= max(2, r_tot - 1):
                reasons.append(f"Slot basso ({r_pos}°/{r_tot} {role}, Ov {overall:.1f})")
            elif overall < 70.0:
                reasons.append(f"Rendimento sotto soglia (Ov {overall:.1f})")
            if pv == 0:
                reasons.append("0 presenze a voto")
            elif avail_rate < 0.55 and not (is_severe_injury or is_medium_injury):
                reasons.append(f"titolarità ridotta (PV {pv}, xPV {xpv:.1f})")
            if delta_ov >= 4.0 and best_fa is not None:
                reasons.append(f"upgrade +{delta_ov:.1f} Ov su svincolati")
            if comp_econ >= 7.0:
                reasons.append(f"buon recupero crediti ({crediti_rec} cr)")
            if not reasons:
                reasons.append(f"Profilo migliorabile (Ov {overall:.1f}, xFM {xfm:.2f})")

        out_rows.append(
            {
                "R": role,
                "Nome": nome,
                "Squadra": squadra,
                "PV": pv,
                "xPV": round(xpv, 1),
                "Overall": round(overall, 1),
                "xFM": round(xfm, 2),
                "PCA Classic": round(pca_val, 1),
                "Qt.A": qta_disp,
                "costo_asta": costo_asta,
                "crediti_recupero": crediti_rec,
                "cut_score": cut_score,
                "verdetto": verdetto,
                "miglior_svincolato_ruolo": fa_label,
                "delta_overall_upgrade": delta_ov,
                "delta_xfm_upgrade": delta_xfm,
                "stato_infermeria": stato_inf,
                "giornate_stop": stop_g,
                "infermeria_badge": badge_inf,
                "motivazione": "; ".join(reasons[:3]),
            }
        )

    result = pd.DataFrame(out_rows)
    return result.sort_values(
        by=["cut_score", "delta_overall_upgrade", "Overall"],
        ascending=[False, False, True],
    ).reset_index(drop=True)


def compute_repair_prices(
    free_agents_df: pd.DataFrame,
    my_budget_totale: float,
    avg_league_budget: float = 60.0,
    n_teams: int = 8,
    slots_per_team_avg: float = 3.0,
    exclude_injured_targets: bool = True,
) -> pd.DataFrame:
    """Calcola `prezzo_equo_riparazione`, `max_bid_riparazione` e `budget_share_pct` sugli svincolati.

    Ricalibra la scarsità per ruolo sul pool crediti stimato della lega
    (`pool = n_teams * avg_league_budget`) tramite VOR^1.35 sugli svincolati schierabili.
    Con `exclude_injured_targets=True` (default), esclude dai target d'acquisto consigliati
    i giocatori lungodegenti (`giornate_stop >= 4`).
    """
    if free_agents_df.empty:
        out = free_agents_df.copy()
        for col in ("Qt.A", "prezzo_equo_riparazione", "max_bid_riparazione", "budget_share_pct"):
            out[col] = pd.Series(dtype=float)
        out["infermeria_badge"] = pd.Series(dtype=str)
        return out

    df = free_agents_df.copy().reset_index(drop=True)
    stati_clean = (
        df["stato_infermeria"].map(normalize_injury_status)
        if "stato_infermeria" in df.columns
        else pd.Series(["Disponibile"] * len(df))
    )
    stops_clean = (
        pd.to_numeric(df["giornate_stop"], errors="coerce").fillna(0).clip(lower=0).round().astype(int)
        if "giornate_stop" in df.columns
        else pd.Series(np.zeros(len(df), dtype=int))
    )
    df["stato_infermeria"] = stati_clean.values
    df["giornate_stop"] = stops_clean.values
    df["infermeria_badge"] = [
        format_injury_badge(st, sp) for st, sp in zip(df["stato_infermeria"], df["giornate_stop"])
    ]

    if exclude_injured_targets:
        df = df[df["giornate_stop"] < LONG_TERM_STOP_THRESHOLD].copy().reset_index(drop=True)
        if df.empty:
            for col in ("Qt.A", "prezzo_equo_riparazione", "max_bid_riparazione", "budget_share_pct"):
                df[col] = pd.Series(dtype=float)
            return df
    pv_col = "PV" if "PV" in df.columns else "Pv"
    qta_col = _find_col(df, ("Qt.A", "QtA", "Qt. A", "Quotazione Attuale"))

    pv_arr = pd.to_numeric(df[pv_col], errors="coerce").fillna(0).to_numpy(dtype=float)
    xfm_arr = pd.to_numeric(df["xFM"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    xpv_arr = (
        pd.to_numeric(df["xPV"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if "xPV" in df.columns
        else pv_arr.copy()
    )
    pca_arr = (
        pd.to_numeric(df["PCA Classic"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if "PCA Classic" in df.columns
        else np.zeros(len(df), dtype=float)
    )
    roles_arr = df["R"].astype(str).str.strip().str.upper().to_numpy()

    if qta_col is not None:
        qta_arr = pd.to_numeric(df[qta_col], errors="coerce").to_numpy(dtype=float)
        proxy_qta = np.maximum(1.0, np.round(pca_arr / 4.0))
        qta_clean = np.where(np.isfinite(qta_arr) & (qta_arr > 0), np.round(qta_arr), proxy_qta).astype(int)
    else:
        qta_clean = np.maximum(1.0, np.round(pca_arr / 4.0)).astype(int)
    df["Qt.A"] = qta_clean

    # Valore stagionale coerente con PCA Classic
    availability = np.power(np.clip(xpv_arr, 0.0, float(N_TOT)) / float(N_TOT), 0.35)
    season_val = np.maximum(xfm_arr, 0.0) * availability

    n_teams_safe = max(int(n_teams), 1)
    avg_budget_safe = max(float(avg_league_budget), 1.0)
    total_pool = float(n_teams_safe) * avg_budget_safe
    slots_factor = float(np.clip(slots_per_team_avg / 3.0, 0.5, 2.0))
    top_cap_per_role = max(4, int(math.ceil(n_teams_safe * 1.5 * slots_factor)))

    # Calcola VOR intra-ruolo sugli svincolati realmente appetibili
    vor_by_role: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for role in ROLE_ORDER:
        role_idx = np.where(roles_arr == role)[0]
        if len(role_idx) == 0:
            continue

        # Seleziona candidati appetibili (xPV >= 8 e PV >= 1; fallback ai migliori del ruolo se pochi)
        eligible_mask = (xpv_arr[role_idx] >= 8.0) & (pv_arr[role_idx] >= 1.0)
        elig_idx = role_idx[eligible_mask]
        if len(elig_idx) < 2:
            elig_idx = role_idx[pv_arr[role_idx] >= 1.0]
        if len(elig_idx) == 0:
            continue

        elig_vals = season_val[elig_idx]
        order = np.argsort(elig_vals)[::-1]
        elig_idx = elig_idx[order]
        elig_vals = elig_vals[order]

        # Baseline di rimpiazzo tra gli svincolati del ruolo
        repl_pos = min(top_cap_per_role, len(elig_vals) - 1)
        repl_val = float(elig_vals[repl_pos])

        vor = np.maximum(0.0, elig_vals - repl_val)
        pos_mask = vor > 0.0
        if not np.any(pos_mask) and len(elig_vals) >= 1:
            # Se tutti uguali, dai un VOR minimo al miglior svincolato del ruolo
            vor = np.zeros_like(elig_vals)
            vor[0] = 0.5
            pos_mask = vor > 0.0

        vor_by_role[role] = (elig_idx[pos_mask], vor[pos_mask])

    share_sum = sum(ROLE_BUDGET_SHARE[r] for r in vor_by_role)
    fair_prices = np.ones(len(df), dtype=int)

    if share_sum > 0.0:
        for role, (target_idx, target_vor) in vor_by_role.items():
            n_pos = len(target_idx)
            role_pool = total_pool * (ROLE_BUDGET_SHARE[role] / share_sum)
            distributable = max(0.0, role_pool - float(n_pos))
            curved = np.power(target_vor, VOR_EXPONENT)
            curved_sum = float(np.sum(curved))
            if curved_sum > 0.0:
                raw_p = 1.0 + distributable * (curved / curved_sum)
            else:
                raw_p = np.ones(n_pos, dtype=float)
            fair_prices[target_idx] = np.maximum(1, np.rint(raw_p).astype(int))

    # Max bid (~ +20% sopra prezzo equo, cappato in modo sano rispetto al proprio budget)
    my_budget_safe = max(float(my_budget_totale), 0.0)
    budget_cap = max(1, int(round(0.90 * my_budget_safe))) if my_budget_safe > 0 else 10**9

    max_bids = np.ones(len(df), dtype=int)
    for i in range(len(df)):
        eq = int(fair_prices[i])
        if eq <= 1:
            mb = 1
        else:
            raw_mb = max(eq, int(round(eq * 1.20)))
            mb = max(eq, min(raw_mb, max(eq, budget_cap)))
        max_bids[i] = mb

    if my_budget_safe > 0:
        share_pct = np.round(100.0 * max_bids.astype(float) / my_budget_safe, 1)
    else:
        share_pct = np.zeros(len(df), dtype=float)

    df["prezzo_equo_riparazione"] = fair_prices
    df["max_bid_riparazione"] = max_bids
    df["budget_share_pct"] = share_pct

    return df.sort_values(
        by=["prezzo_equo_riparazione", "Overall", "xFM"],
        ascending=[False, False, False],
    ).reset_index(drop=True)


# ==============================================================================
# LIVE AUCTION WAR ROOM ENGINE (v3.0 — Classic 3P / 8D / 8C / 6A)
# ==============================================================================


def create_default_live_state(
    mode: str = "rosters",
    budget_asta: int = 500,
    rosters_dict: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Crea uno stato pulito per la sessione Asta Live (`mode`: `'rosters'` o `'scratch'`)."""
    clean_mode = "scratch" if str(mode).strip().lower() == "scratch" else "rosters"
    state: dict[str, Any] = {
        "mode": clean_mode,
        "budget_asta": max(1, int(budget_asta)),
        "picks": [],
        "watchlist": [],
    }
    if rosters_dict is not None:
        state["rosters_base"] = rosters_dict
    return state


def load_live_auction_state(
    path: Path | str = DEFAULT_LIVE_AUCTION_PATH,
    budget_asta: int = 500,
) -> dict[str, Any]:
    """Carica `auction_live_state.json` se presente, altrimenti inizializza stato vuoto."""
    file_path = Path(path)
    if not file_path.exists():
        return create_default_live_state(mode="rosters", budget_asta=budget_asta)

    try:
        raw = json.loads(file_path.read_text(encoding="utf-8"))
    except Exception:
        return create_default_live_state(mode="rosters", budget_asta=budget_asta)

    if not isinstance(raw, dict):
        return create_default_live_state(mode="rosters", budget_asta=budget_asta)

    mode = "scratch" if str(raw.get("mode", "rosters")).strip().lower() == "scratch" else "rosters"
    b_asta = max(1, int(_safe_float(raw.get("budget_asta"), float(budget_asta))))
    picks_raw = raw.get("picks", [])
    picks: list[dict[str, Any]] = []
    if isinstance(picks_raw, list):
        for p in picks_raw:
            if not isinstance(p, dict):
                continue
            pl = str(p.get("player", "")).strip()
            tm = str(p.get("team", "")).strip()
            rl = str(p.get("role", "")).strip().upper()
            pr = max(1, int(round(_safe_float(p.get("price"), 1.0))))
            pca_e = max(0.0, round(_safe_float(p.get("pca_est"), 1.0), 1))
            ts = str(p.get("timestamp", "")).strip()
            if pl and tm:
                picks.append(
                    {
                        "player": pl,
                        "role": rl,
                        "team": tm,
                        "price": pr,
                        "pca_est": pca_e,
                        "timestamp": ts,
                    }
                )

    wl_raw = raw.get("watchlist", [])
    watchlist: list[str] = []
    seen_wl: set[str] = set()
    if isinstance(wl_raw, list):
        for item in wl_raw:
            nm = str(item).strip()
            if nm and nm.lower() not in seen_wl:
                watchlist.append(nm)
                seen_wl.add(nm.lower())

    return {
        "mode": mode,
        "budget_asta": b_asta,
        "picks": picks,
        "watchlist": watchlist,
    }


def save_live_auction_state(
    state: dict[str, Any],
    path: Path | str = DEFAULT_LIVE_AUCTION_PATH,
) -> Path:
    """Salva lo stato Asta Live su disco (escludendo eventuali cache temporanee in memoria)."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "mode": "scratch" if str(state.get("mode", "rosters")).strip().lower() == "scratch" else "rosters",
        "budget_asta": max(1, int(_safe_float(state.get("budget_asta"), 500.0))),
        "picks": list(state.get("picks", [])),
        "watchlist": list(state.get("watchlist", [])),
    }
    file_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return file_path


def _lookup_master_player(master_df: pd.DataFrame, player_name: str) -> dict[str, Any] | None:
    if master_df.empty or "Nome" not in master_df.columns:
        return None
    target = str(player_name).strip()
    if not target:
        return None
    names_s = master_df["Nome"].astype(str).str.strip()
    exact = master_df[names_s == target]
    if not exact.empty:
        return exact.iloc[0].to_dict()
    ci = master_df[names_s.str.lower() == target.lower()]
    if not ci.empty:
        return ci.iloc[0].to_dict()
    return None


def build_live_rosters_snapshot(
    rosters_dict: dict[str, Any] | None,
    live_state: dict[str, Any] | None,
    master_df: pd.DataFrame,
) -> dict[str, Any]:
    """Combina `rosters.json` (o asta da zero) con gli acquisti live registrati in `live_state`."""
    state = live_state or create_default_live_state()
    base_rosters = rosters_dict if rosters_dict is not None else state.get("rosters_base")
    base_rosters = base_rosters if isinstance(base_rosters, dict) else {}

    mode = str(state.get("mode", "rosters")).strip().lower()
    budget_asta = max(
        1,
        int(
            _safe_float(
                state.get("budget_asta"),
                _safe_float(base_rosters.get("budget_asta"), 500.0),
            )
        ),
    )

    rose_src = base_rosters.get("rose", {})
    if not isinstance(rose_src, dict):
        rose_src = {}
    explicit_credits = (
        base_rosters.get("crediti_residui", {})
        if isinstance(base_rosters.get("crediti_residui"), dict)
        else {}
    )

    # Mappa ruolo da master_df per risolvere voci senza chiave 'ruolo'
    role_by_name: dict[str, str] = {}
    if not master_df.empty and {"Nome", "R"}.issubset(master_df.columns):
        for nm_raw, r_raw in zip(master_df["Nome"].astype(str), master_df["R"].astype(str)):
            k = nm_raw.strip()
            if k:
                role_by_name[k] = r_raw.strip().upper()
                role_by_name.setdefault(k.lower(), r_raw.strip().upper())

    live_rose: dict[str, list[dict[str, Any]]] = {}
    live_credits: dict[str, int] = {}
    taken_names: set[str] = set()

    for team_name, entries in rose_src.items():
        if mode == "scratch":
            live_rose[team_name] = []
            live_credits[team_name] = budget_asta
        else:
            copied: list[dict[str, Any]] = []
            spent = 0
            if isinstance(entries, list):
                for item in entries:
                    if isinstance(item, dict):
                        nm = str(item.get("nome", "")).strip()
                        c_val = max(0, int(round(_safe_float(item.get("costo"), 0.0))))
                        rl = str(item.get("ruolo", "")).strip().upper() or role_by_name.get(nm, role_by_name.get(nm.lower(), ""))
                    else:
                        nm = str(item).strip()
                        c_val = 0
                        rl = role_by_name.get(nm, role_by_name.get(nm.lower(), ""))
                    if nm:
                        copied.append({"nome": nm, "costo": c_val, "ruolo": rl})
                        spent += c_val
                        taken_names.add(nm)
            live_rose[team_name] = copied
            if team_name in explicit_credits:
                live_credits[team_name] = max(0, int(round(_safe_float(explicit_credits[team_name], 0.0))))
            else:
                live_credits[team_name] = max(0, budget_asta - spent)

    # Applica i pick live registrati in ordine cronologico
    for pick in state.get("picks", []):
        if not isinstance(pick, dict):
            continue
        pl = str(pick.get("player", "")).strip()
        tm = str(pick.get("team", "")).strip()
        pr = max(1, int(round(_safe_float(pick.get("price"), 1.0))))
        rl = str(pick.get("role", "")).strip().upper() or role_by_name.get(pl, role_by_name.get(pl.lower(), ""))
        if not pl or not tm:
            continue
        if tm not in live_rose:
            live_rose[tm] = []
            live_credits[tm] = budget_asta
        live_rose[tm].append({"nome": pl, "costo": pr, "ruolo": rl, "live": True})
        live_credits[tm] = max(0, int(live_credits[tm]) - pr)
        taken_names.add(pl)

    return {
        "mode": mode,
        "budget_asta": budget_asta,
        "rose": live_rose,
        "crediti_residui": live_credits,
        "taken_names": taken_names,
    }


def register_live_pick(
    live_state: dict[str, Any],
    player_name: str,
    team_name: str,
    price: int,
    master_df: pd.DataFrame,
    path: Path | str | None = None,
) -> dict[str, Any]:
    """Registra un acquisto live nello stato dell'asta (e salva su disco se `path` è passato)."""
    price_int = int(round(price))
    if price_int < 1:
        raise ValueError("Il prezzo d'asta deve essere almeno 1 credito.")

    row = _lookup_master_player(master_df, player_name)
    if row is None:
        raise ValueError(f"Giocatore '{player_name}' non trovato nel listone.")

    canon_name = str(row["Nome"]).strip()
    role = str(row.get("R", "")).strip().upper()
    budget_asta = max(1, int(_safe_float(live_state.get("budget_asta"), 500.0)))
    raw_pca = max(0.0, _safe_float(row.get("PCA Classic"), 0.0))
    pca_est = round(max(1.0, raw_pca * (float(budget_asta) / 500.0)), 1)

    new_state = dict(live_state)
    picks = list(new_state.get("picks", []))
    if any(str(p.get("player", "")).strip().lower() == canon_name.lower() for p in picks):
        raise ValueError(f"Il giocatore '{canon_name}' è già stato registrato in questa asta.")

    picks.append(
        {
            "player": canon_name,
            "role": role,
            "team": str(team_name).strip(),
            "price": price_int,
            "pca_est": pca_est,
            "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        }
    )
    new_state["picks"] = picks
    if path is not None:
        save_live_auction_state(new_state, path=path)
    return new_state


def undo_last_pick(
    live_state: dict[str, Any],
    path: Path | str | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Annulla l'ultima chiamata registrata ripristinando esattamente crediti e slot precedenti."""
    new_state = dict(live_state)
    picks = list(new_state.get("picks", []))
    if not picks:
        return new_state, None

    removed = picks.pop()
    new_state["picks"] = picks
    if path is not None:
        save_live_auction_state(new_state, path=path)
    return new_state, removed


def toggle_watchlist_player(
    live_state: dict[str, Any],
    player_name: str,
    path: Path | str | None = None,
) -> dict[str, Any]:
    """Aggiunge o rimuove un giocatore dalla watchlist dell'utente."""
    nm = str(player_name).strip()
    if not nm:
        return live_state
    new_state = dict(live_state)
    wl = list(new_state.get("watchlist", []))
    existing_idx = next((i for i, x in enumerate(wl) if x.strip().lower() == nm.lower()), None)
    if existing_idx is not None:
        wl.pop(existing_idx)
    else:
        wl.append(nm)
    new_state["watchlist"] = wl
    if path is not None:
        save_live_auction_state(new_state, path=path)
    return new_state


def compute_opponents_radar(
    rosters_dict: dict[str, Any] | None,
    master_df: pd.DataFrame,
    live_state: dict[str, Any] | None = None,
    slot_targets: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Calcola crediti residui, slot mancanti `P/D/C/A` e `max_bid_assoluto` reale per ogni squadra.

    Regole Classic:
      - `max_bid_assoluto = max(0, crediti_residui - (slot_totali_mancanti - 1))` (0 se rosa completa)
      - `max_bid_<ruolo> = 0` se la squadra ha già completato quel reparto (`miss_<ruolo> == 0`).
    """
    targets = dict(CLASSIC_SLOTS) if slot_targets is None else {r: max(0, int(slot_targets.get(r, CLASSIC_SLOTS[r]))) for r in ROLE_ORDER}
    snap = build_live_rosters_snapshot(rosters_dict, live_state, master_df)
    live_rose: dict[str, list[dict[str, Any]]] = snap["rose"]
    live_credits: dict[str, int] = snap["crediti_residui"]

    rows: list[dict[str, Any]] = []
    for team_name, entries in live_rose.items():
        counts = {r: 0 for r in ROLE_ORDER}
        for ent in entries:
            rl = str(ent.get("ruolo", "")).strip().upper()
            if rl in counts:
                counts[rl] += 1

        miss = {r: max(0, targets[r] - counts[r]) for r in ROLE_ORDER}
        total_miss = sum(miss.values())
        cred = max(0, int(live_credits.get(team_name, 0)))

        if total_miss <= 0:
            max_bid_abs = 0
            cr_per_slot = 0.0
        else:
            max_bid_abs = max(0, cred - (total_miss - 1))
            cr_per_slot = round(float(cred) / float(total_miss), 2)

        rows.append(
            {
                "Squadra": team_name,
                "crediti_residui": cred,
                "miss_P": miss["P"],
                "miss_D": miss["D"],
                "miss_C": miss["C"],
                "miss_A": miss["A"],
                "slot_totali_mancanti": total_miss,
                "max_bid_assoluto": max_bid_abs,
                "max_bid_P": max_bid_abs if miss["P"] > 0 else 0,
                "max_bid_D": max_bid_abs if miss["D"] > 0 else 0,
                "max_bid_C": max_bid_abs if miss["C"] > 0 else 0,
                "max_bid_A": max_bid_abs if miss["A"] > 0 else 0,
                "cr_per_slot": cr_per_slot,
            }
        )

    cols = [
        "Squadra",
        "crediti_residui",
        "miss_P",
        "miss_D",
        "miss_C",
        "miss_A",
        "slot_totali_mancanti",
        "max_bid_assoluto",
        "max_bid_P",
        "max_bid_D",
        "max_bid_C",
        "max_bid_A",
        "cr_per_slot",
    ]
    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows)[cols].sort_values(
        by=["max_bid_assoluto", "crediti_residui"],
        ascending=[False, False],
    ).reset_index(drop=True)


def compute_live_inflation_and_prices(
    master_df: pd.DataFrame,
    rosters_dict: dict[str, Any] | None,
    live_state: dict[str, Any] | None = None,
    user_team: str | None = None,
    slot_targets: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Calcola `inflation_index`, `liquidity_ratio`, `pca_live` e `max_bid_recommended` sugli svincolati."""
    state = live_state or create_default_live_state()
    snap = build_live_rosters_snapshot(rosters_dict, state, master_df)
    radar_df = compute_opponents_radar(rosters_dict, master_df, state, slot_targets=slot_targets)

    picks = list(state.get("picks", []))
    n_picks = len(picks)
    if n_picks < 2:
        inflation_index = 1.0
    else:
        sum_real = float(sum(max(1.0, _safe_float(p.get("price"), 1.0)) for p in picks))
        sum_est = float(sum(max(1.0, _safe_float(p.get("pca_est"), 1.0)) for p in picks))
        raw_inf = sum_real / max(sum_est, 1.0)
        # Smorzamento bayesiano per evitare sbalzi eccessivi sulle prime chiamate
        w_obs = float(n_picks) / float(n_picks + 3.0)
        inflation_index = round(float(np.clip(w_obs * raw_inf + (1.0 - w_obs) * 1.0, 0.55, 1.85)), 3)

    fa_df = get_free_agents(master_df, rostered_names=snap["taken_names"])
    budget_asta = max(1, int(snap["budget_asta"]))
    scale = float(budget_asta) / 500.0

    if not fa_df.empty:
        pca_raw = (
            pd.to_numeric(fa_df["PCA Classic"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            if "PCA Classic" in fa_df.columns
            else np.zeros(len(fa_df), dtype=float)
        )
        pca_pre = np.round(np.maximum(0.0, pca_raw * scale), 1)
    else:
        pca_pre = np.array([], dtype=float)

    total_rem_credits = int(radar_df["crediti_residui"].sum()) if not radar_df.empty else 0
    total_rem_slots = int(radar_df["slot_totali_mancanti"].sum()) if not radar_df.empty else 0

    # Stima pool PCA residuo sui migliori svincolati che coprono gli slot mancanti per ruolo
    total_rem_pca_pool = 0.0
    if not fa_df.empty and total_rem_slots > 0:
        for role in ROLE_ORDER:
            miss_r = int(radar_df[f"miss_{role}"].sum()) if (not radar_df.empty and f"miss_{role}" in radar_df.columns) else 0
            if miss_r <= 0:
                continue
            r_mask = fa_df["R"].astype(str).str.strip().str.upper().to_numpy() == role
            r_pcas = np.sort(np.maximum(1.0, pca_pre[r_mask]))[::-1]
            total_rem_pca_pool += float(r_pcas[:miss_r].sum())

    if total_rem_slots <= 0 or total_rem_pca_pool <= 0.0:
        liquidity_ratio = 1.0
    else:
        liquidity_ratio = round(
            float(np.clip(float(total_rem_credits) / max(total_rem_pca_pool, 1.0), 0.55, 1.85)),
            3,
        )

    live_factor = round(0.5 * inflation_index + 0.5 * liquidity_ratio, 3)

    # Estrai info utente dal radar per calibrare max_bid_recommended
    user_row: dict[str, Any] | None = None
    if user_team and not radar_df.empty:
        u_match = radar_df[radar_df["Squadra"] == user_team]
        if not u_match.empty:
            user_row = u_match.iloc[0].to_dict()

    fa_live = fa_df.copy()
    if not fa_live.empty:
        pca_live = np.where(pca_pre > 0.0, np.round(np.maximum(1.0, pca_pre * live_factor), 1), 1.0)
        fa_live["pca_pre_asta"] = pca_pre
        fa_live["pca_live"] = pca_live

        max_bid_rec = np.ones(len(fa_live), dtype=int)
        roles_arr = fa_live["R"].astype(str).str.strip().str.upper().to_numpy()
        for i in range(len(fa_live)):
            r_i = roles_arr[i]
            base_rec = max(1, int(round(float(pca_live[i]) * 1.15)))
            if user_row is not None:
                u_total_miss = int(user_row.get("slot_totali_mancanti", 0))
                u_cred = int(user_row.get("crediti_residui", 0))
                if u_total_miss > 0:
                    u_max_r = int(user_row.get(f"max_bid_{r_i}", 0))
                    max_bid_rec[i] = 0 if u_max_r <= 0 else min(base_rec, u_max_r)
                else:
                    # Modalità pre-taglio con rose a 25: cap comunque al credito residuo
                    max_bid_rec[i] = min(base_rec, u_cred) if u_cred > 0 else 0
            else:
                max_bid_rec[i] = base_rec

        fa_live["max_bid_recommended"] = max_bid_rec
        fa_live = fa_live.sort_values(
            by=["pca_live", "Overall", "xFM"],
            ascending=[False, False, False],
        ).reset_index(drop=True)
    else:
        for col in ("pca_pre_asta", "pca_live", "max_bid_recommended"):
            fa_live[col] = pd.Series(dtype=float)

    return {
        "inflation_index": inflation_index,
        "liquidity_ratio": liquidity_ratio,
        "live_factor": live_factor,
        "n_picks": n_picks,
        "total_remaining_credits": total_rem_credits,
        "total_remaining_pca_pool": round(total_rem_pca_pool, 1),
        "radar_df": radar_df,
        "free_agents_live_df": fa_live,
    }


def evaluate_live_bid_alert(
    player_name: str,
    current_bid: int,
    user_team: str,
    master_df: pd.DataFrame,
    live_state: dict[str, Any],
    rosters_dict: dict[str, Any] | None = None,
    slot_targets: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Valuta una chiamata live in corso restituendo semaforo (`Occasione`, `Rilancio +1`, `Lascia`) e rivali."""
    bid = max(0, int(round(current_bid)))
    live_calc = compute_live_inflation_and_prices(
        master_df=master_df,
        rosters_dict=rosters_dict,
        live_state=live_state,
        user_team=user_team,
        slot_targets=slot_targets,
    )
    fa_live: pd.DataFrame = live_calc["free_agents_live_df"]
    radar_df: pd.DataFrame = live_calc["radar_df"]

    row_dict: dict[str, Any] | None = None
    if not fa_live.empty:
        m = fa_live[fa_live["Nome"].astype(str).str.strip().str.lower() == str(player_name).strip().lower()]
        if not m.empty:
            row_dict = m.iloc[0].to_dict()

    if row_dict is None:
        base_row = _lookup_master_player(master_df, player_name)
        if base_row is None:
            return {
                "signal": "UNKNOWN",
                "label": "⚪ Giocatore non trovato",
                "severity": "🟡",
                "reason": f"'{player_name}' non presente nel listone.",
                "pca_live": 0.0,
                "max_bid_recommended": 0,
                "rivals_able_to_bid": [],
            }
        scale = float(max(1, int(_safe_float(live_state.get("budget_asta"), 500.0)))) / 500.0
        pca_live = round(max(1.0, _safe_float(base_row.get("PCA Classic"), 0.0) * scale * live_calc["live_factor"]), 1)
        row_dict = dict(base_row)
        row_dict["pca_live"] = pca_live
        row_dict["max_bid_recommended"] = max(1, int(round(pca_live * 1.15)))

    role = str(row_dict.get("R", "")).strip().upper()
    pca_live = float(row_dict.get("pca_live", 1.0))
    max_bid_rec = int(row_dict.get("max_bid_recommended", 1))
    xfm = _safe_float(row_dict.get("xFM"), 6.0)
    is_pen = int(_safe_float(row_dict.get("rigorista_ordine"), 0.0)) == 1
    tit_tag = str(row_dict.get("titolarita_tag", "") or "")

    user_max_role = max_bid_rec
    user_miss_role = 1
    rivals_able: list[dict[str, Any]] = []
    tactical_targets: list[str] = []

    if not radar_df.empty and f"max_bid_{role}" in radar_df.columns:
        u_rows = radar_df[radar_df["Squadra"] == user_team]
        if not u_rows.empty:
            u_rec = u_rows.iloc[0].to_dict()
            user_miss_role = int(u_rec.get(f"miss_{role}", 0))
            if int(u_rec.get("slot_totali_mancanti", 0)) > 0:
                user_max_role = int(u_rec.get(f"max_bid_{role}", 0))

        next_bid = bid + 1
        for rec in radar_df.to_dict(orient="records"):
            sq = str(rec["Squadra"])
            if sq == user_team:
                continue
            r_max = int(rec.get(f"max_bid_{role}", 0))
            r_miss = int(rec.get(f"miss_{role}", 0))
            if r_miss <= 0 or r_max <= bid:
                continue
            r_cred = int(rec["crediti_residui"])
            r_tot_miss = int(rec["slot_totali_mancanti"])
            post_slots = max(1, r_tot_miss - 1)
            post_cr_per_slot = (r_cred - next_bid) / float(post_slots)
            rivals_able.append(
                {
                    "Squadra": sq,
                    "crediti_residui": r_cred,
                    "miss_ruolo": r_miss,
                    "max_bid_ruolo": r_max,
                    "post_cr_slot": round(post_cr_per_slot, 2),
                }
            )
            if r_max <= next_bid or post_cr_per_slot < 1.5:
                tactical_targets.append(sq)

    next_bid = bid + 1
    if user_max_role <= 0 and user_miss_role == 0 and not radar_df.empty:
        signal = "STOP"
        label = "🛑 LASCIA / REPARTO COMPLETO"
        severity = "🔴"
        reason = f"Hai già completato tutti gli slot del ruolo {role}."
    elif bid > max_bid_rec or bid > pca_live * 1.20:
        signal = "STOP"
        label = "🛑 LASCIA / SOVRAPPREZZO"
        severity = "🔴"
        reason = (
            f"Offerta ({bid} cr) sopra la soglia consigliata "
            f"(PCA Live {pca_live:.1f} cr · Max Bid {max_bid_rec} cr)."
        )
    elif bid < pca_live * 0.85:
        extras: list[str] = []
        if is_pen:
            extras.append("🎯 rigorista")
        if xfm >= 7.0:
            extras.append(f"alto xFM {xfm:.2f}")
        if tit_tag:
            extras.append(tit_tag)
        extra_str = f" ({', '.join(extras)})" if extras else ""
        signal = "BARGAIN"
        label = "🟢 AFFARE / OCCASIONE"
        severity = "🟢"
        reason = (
            f"Offerta ({bid} cr) nettamente sotto il PCA Live ({pca_live:.1f} cr, "
            f"-{(1.0 - bid / max(pca_live, 1.0)) * 100.0:.0f}%){extra_str}."
        )
    elif tactical_targets and next_bid <= max_bid_rec and next_bid <= pca_live * 1.15:
        signal = "TACTICAL_RAISE"
        label = "⚡ RILANCIO TATTICO (+1)"
        severity = "🟡"
        reason = (
            f"Rilanciare a {next_bid} cr mette sotto pressione {', '.join(tactical_targets[:2])} "
            f"(< 1.5 cr/slot o esclusione dal ruolo {role})."
        )
    else:
        signal = "FAIR"
        label = "🔵 PREZZO EQUO"
        severity = "🟢"
        reason = (
            f"Offerta ({bid} cr) in linea con PCA Live ({pca_live:.1f} cr) e entro il tuo Max Bid ({max_bid_rec} cr)."
        )

    return {
        "player": str(row_dict.get("Nome", player_name)),
        "role": role,
        "current_bid": bid,
        "next_bid": next_bid,
        "pca_live": round(pca_live, 1),
        "max_bid_recommended": max_bid_rec,
        "signal": signal,
        "label": label,
        "severity": severity,
        "reason": reason,
        "rivals_able_to_bid": rivals_able,
        "inflation_index": live_calc["inflation_index"],
        "liquidity_ratio": live_calc["liquidity_ratio"],
    }


def _compute_gk_alternation_score(
    club_a: str,
    club_b: str,
    calendario_df: pd.DataFrame | None = None,
) -> tuple[str, float]:
    """Valuta l'abbinamento casa/trasferta tra due portieri (stessa squadra, stadio condiviso o calendario)."""
    na = _normalize_team(canonical_team_name(club_a))
    nb = _normalize_team(canonical_team_name(club_b))
    if not na or not nb:
        return "", 0.0
    if na == nb:
        return f"🧤 Coppia {club_a} (titolare/riserva)", 1.0
    if SERIE_A_STADIUM_PAIRS.get(na) == nb:
        return f"🏟️ Griglia 100% alternata con {club_a}", 0.98

    if calendario_df is not None and not calendario_df.empty and {"Casa", "Trasferta"}.issubset(calendario_df.columns):
        home_by_round: dict[int, set[str]] = {}
        for idx, rec in enumerate(calendario_df.to_dict(orient="records")):
            g = int(_safe_float(rec.get("Giornata"), float(idx // 10 + 1)))
            h_n = _normalize_team(canonical_team_name(str(rec.get("Casa", ""))))
            home_by_round.setdefault(g, set()).add(h_n)
        if len(home_by_round) >= 4:
            alt = sum(1 for homes in home_by_round.values() if (na in homes) != (nb in homes))
            rate = alt / float(len(home_by_round))
            if rate >= 0.70:
                return f"🏠 Griglia {rate * 100:.0f}% alternata con {club_a}", rate
    return "", 0.0


def get_live_synergies_and_plan_b(
    user_team: str,
    master_df: pd.DataFrame,
    rosters_dict: dict[str, Any] | None,
    live_state: dict[str, Any],
    calendario_df: pd.DataFrame | None = None,
    slot_targets: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Calcola incastri rosa (griglia portieri + bilanciamento D/C/A) e Piano B automatico su Watchlist."""
    live_calc = compute_live_inflation_and_prices(
        master_df=master_df,
        rosters_dict=rosters_dict,
        live_state=live_state,
        user_team=user_team,
        slot_targets=slot_targets,
    )
    snap = build_live_rosters_snapshot(rosters_dict, live_state, master_df)
    fa_live: pd.DataFrame = live_calc["free_agents_live_df"]
    radar_df: pd.DataFrame = live_calc["radar_df"]

    # Costruisci mappa club e titolarità della rosa live dell'utente
    master_by_lower: dict[str, dict[str, Any]] = {}
    for rec in master_df.to_dict(orient="records"):
        nm = str(rec.get("Nome", "")).strip()
        if nm:
            master_by_lower[nm.lower()] = rec

    my_entries = snap["rose"].get(user_team, [])
    my_clubs_by_role: dict[str, list[str]] = {r: [] for r in ROLE_ORDER}
    my_pvoto_by_role: dict[str, list[float]] = {r: [] for r in ROLE_ORDER}
    my_names_lower: set[str] = set()

    for ent in my_entries:
        nm = str(ent.get("nome", "")).strip()
        my_names_lower.add(nm.lower())
        mrec = master_by_lower.get(nm.lower())
        if mrec is None:
            continue
        rl = str(mrec.get("R", "")).strip().upper()
        if rl in my_clubs_by_role:
            my_clubs_by_role[rl].append(str(mrec.get("Squadra", "")).strip())
            pv_auto = _safe_float(mrec.get("p_voto_auto"), float("nan"))
            if not np.isfinite(pv_auto):
                pv_auto = min(0.95, _safe_float(mrec.get("PV"), 0.0) / 13.0)
            my_pvoto_by_role[rl].append(pv_auto)

    # 1. Incastri per ogni svincolato rimasto
    synergies: dict[str, str] = {}
    if not fa_live.empty:
        for rec in fa_live.to_dict(orient="records"):
            nm = str(rec.get("Nome", "")).strip()
            rl = str(rec.get("R", "")).strip().upper()
            club = str(rec.get("Squadra", "")).strip()
            tag = ""

            if rl == "P" and my_clubs_by_role["P"]:
                best_lbl, best_sc = "", 0.0
                for my_gk_club in my_clubs_by_role["P"]:
                    lbl, sc = _compute_gk_alternation_score(my_gk_club, club, calendario_df=calendario_df)
                    if sc > best_sc:
                        best_lbl, best_sc = lbl, sc
                tag = best_lbl or "🧤 Alternativa porta"
            elif rl in ("D", "C", "A"):
                avg_pv = float(np.mean(my_pvoto_by_role[rl])) if my_pvoto_by_role[rl] else 0.70
                cand_pv = _safe_float(rec.get("p_voto_auto"), float("nan"))
                if not np.isfinite(cand_pv):
                    cand_pv = min(0.95, _safe_float(rec.get("PV"), 0.0) / 13.0)
                is_pen = int(_safe_float(rec.get("rigorista_ordine"), 0.0)) == 1
                uo = _safe_float(rec.get("Under/Over"), 0.0)

                if is_pen:
                    tag = "🎯 Rigorista titolare"
                elif avg_pv < 0.78 and cand_pv >= 0.85:
                    tag = "🛡️ Alza titolarità reparto"
                elif uo <= -0.25 and cand_pv >= 0.65:
                    tag = "📈 Buy-Low da rilancio"
                elif club and club not in my_clubs_by_role[rl]:
                    tag = "✨ Diversifica club"
                else:
                    tag = "⚖️ Rotazione reparto"
            synergies[nm] = tag

    # 2. Watchlist & Piano B Automatico
    watchlist = list(live_state.get("watchlist", []))
    picks_by_lower: dict[str, dict[str, Any]] = {
        str(p.get("player", "")).strip().lower(): p for p in live_state.get("picks", [])
    }

    # Mappa proprietario attuale (inclusi giocatori già nelle rose base)
    owner_by_lower: dict[str, str] = {}
    for sq, entries in snap["rose"].items():
        for ent in entries:
            owner_by_lower[str(ent.get("nome", "")).strip().lower()] = sq

    user_miss_map: dict[str, int] = {r: 1 for r in ROLE_ORDER}
    if not radar_df.empty:
        u_r = radar_df[radar_df["Squadra"] == user_team]
        if not u_r.empty:
            user_miss_map = {r: int(u_r.iloc[0].get(f"miss_{r}", 0)) for r in ROLE_ORDER}

    active_watchlist: list[dict[str, Any]] = []
    acquired_watchlist: list[dict[str, Any]] = []
    plan_b_alerts: list[dict[str, Any]] = []

    fa_by_lower: dict[str, dict[str, Any]] = {}
    if not fa_live.empty:
        for rec in fa_live.to_dict(orient="records"):
            fa_by_lower[str(rec.get("Nome", "")).strip().lower()] = rec

    budget_asta = max(1, int(snap["budget_asta"]))
    scale = float(budget_asta) / 500.0

    for target_nm in watchlist:
        t_low = target_nm.strip().lower()
        if t_low in my_names_lower:
            p_info = picks_by_lower.get(t_low)
            acquired_watchlist.append(
                {
                    "player": target_nm,
                    "price": int(p_info["price"]) if p_info else 0,
                }
            )
            continue

        if t_low in fa_by_lower:
            frec = fa_by_lower[t_low]
            active_watchlist.append(
                {
                    "player": str(frec["Nome"]),
                    "role": str(frec["R"]),
                    "team": str(frec.get("Squadra", "")),
                    "Overall": round(_safe_float(frec.get("Overall"), 60.0), 1),
                    "pca_live": float(frec.get("pca_live", 1.0)),
                    "max_bid_recommended": int(frec.get("max_bid_recommended", 1)),
                    "synergy": synergies.get(str(frec["Nome"]), ""),
                }
            )
            continue

        # Target perso! Acquistato da un avversario -> genera Piano B Automatico
        taken_by = owner_by_lower.get(t_low, "Avversario")
        pick_info = picks_by_lower.get(t_low)
        mrec = master_by_lower.get(t_low, {})
        t_role = str((pick_info or {}).get("role") or mrec.get("R", "")).strip().upper()
        t_ov = _safe_float(mrec.get("Overall"), 70.0)
        t_pca_est = _safe_float(
            (pick_info or {}).get("pca_est"),
            max(1.0, _safe_float(mrec.get("PCA Classic"), 1.0) * scale),
        )
        paid_price = int((pick_info or {}).get("price", round(t_pca_est)))
        budget_freed = max(1, int(round(t_pca_est * live_calc["live_factor"])))

        # Trova Top 3 sostituti stesso ruolo ancora svincolati con Overall/PCA simile
        subs: list[dict[str, Any]] = []
        if not fa_live.empty and t_role in ROLE_ORDER:
            cand_df = fa_live[fa_live["R"].astype(str).str.strip().str.upper() == t_role].copy()
            if "giornate_stop" in cand_df.columns:
                stops = pd.to_numeric(cand_df["giornate_stop"], errors="coerce").fillna(0).astype(int)
                healthy = cand_df[stops < LONG_TERM_STOP_THRESHOLD]
                if not healthy.empty:
                    cand_df = healthy
            if not cand_df.empty:
                ov_s = pd.to_numeric(cand_df["Overall"], errors="coerce").fillna(60.0)
                pca_s = pd.to_numeric(cand_df["pca_live"], errors="coerce").fillna(1.0)
                xfm_s = pd.to_numeric(cand_df["xFM"], errors="coerce").fillna(6.0)
                # Vicinanza di fascia + qualità assoluta
                cand_df["_planb_score"] = (
                    ov_s * 1.1
                    + xfm_s * 3.0
                    - (ov_s - t_ov).abs() * 0.85
                    - (pca_s - t_pca_est).abs() * 0.15
                )
                top3 = cand_df.sort_values("_planb_score", ascending=False).head(3)
                for srec in top3.to_dict(orient="records"):
                    s_nm = str(srec["Nome"])
                    subs.append(
                        {
                            "Nome": s_nm,
                            "Squadra": str(srec.get("Squadra", "")),
                            "Overall": round(_safe_float(srec.get("Overall"), 60.0), 1),
                            "xFM": round(_safe_float(srec.get("xFM"), 6.0), 2),
                            "pca_live": float(srec.get("pca_live", 1.0)),
                            "max_bid_recommended": int(srec.get("max_bid_recommended", 1)),
                            "sinergia": synergies.get(s_nm, ""),
                        }
                    )

        # Redistribuzione del budget liberato sui reparti ancora scoperti dell'utente
        uncovered = {r: user_miss_map.get(r, 0) for r in ROLE_ORDER if user_miss_map.get(r, 0) > 0}
        redistributed: dict[str, int] = {}
        if uncovered:
            w_tot = sum(ROLE_BUDGET_SHARE[r] * cnt for r, cnt in uncovered.items())
            for r, cnt in uncovered.items():
                share = (ROLE_BUDGET_SHARE[r] * cnt) / max(w_tot, 1e-6)
                redistributed[r] = max(1, int(round(budget_freed * share)))
        else:
            redistributed[t_role or "A"] = budget_freed

        plan_b_alerts.append(
            {
                "lost_player": str(mrec.get("Nome") or target_nm),
                "role": t_role,
                "taken_by": taken_by,
                "paid_price": paid_price,
                "budget_freed": budget_freed,
                "substitutes": subs,
                "redistributed_budget": redistributed,
            }
        )

    return {
        "synergies_by_player": synergies,
        "active_watchlist": active_watchlist,
        "acquired_watchlist": acquired_watchlist,
        "plan_b_alerts": plan_b_alerts,
    }
