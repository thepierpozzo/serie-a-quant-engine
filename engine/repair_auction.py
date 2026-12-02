"""Motore Asta di Riparazione: svincolati, consigli svincoli e prezzi max bid."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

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
