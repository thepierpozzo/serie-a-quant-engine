"""Motore Asta Dinamico (Asta da 0 & Riparazione) con persistenza atomica anti-crash."""

from __future__ import annotations

import copy
import datetime as dt
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from engine.ingestion import DATA_ROSTERS_DIR
from engine.metrics import ROLE_ORDER
from engine.roster_importer import slugify_league_name

AUCTION_STATE_PREFIX: str = "auction_state_"
DEFAULT_CLASSIC_SLOTS: dict[str, int] = {"P": 3, "D": 8, "C": 8, "A": 6}
DEFAULT_ROLE_BUDGET_WEIGHTS: dict[str, float] = {
    "P": 0.08,
    "D": 0.14,
    "C": 0.28,
    "A": 0.50,
}


def get_auction_state_path(
    league_slug: str,
    rosters_dir: Path | str = DATA_ROSTERS_DIR,
) -> Path:
    """Restituisce il percorso canonico `rosters_dir/auction_state_<slug>.json`."""
    safe_slug = slugify_league_name(league_slug)
    return Path(rosters_dir) / f"{AUCTION_STATE_PREFIX}{safe_slug}.json"


def create_scratch_auction_state(
    league_slug: str,
    team_name: str,
    initial_budget: int = 500,
    n_teams: int = 8,
    target_slots: dict[str, int] | None = None,
    role_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Crea lo stato iniziale per una sessione di Asta da 0."""
    budget = max(1, int(initial_budget))
    slots = dict(DEFAULT_CLASSIC_SLOTS)
    if target_slots:
        for r in ROLE_ORDER:
            if r in target_slots:
                slots[r] = max(0, int(target_slots[r]))
    weights = dict(DEFAULT_ROLE_BUDGET_WEIGHTS)
    if role_weights:
        for r in ROLE_ORDER:
            if r in role_weights:
                weights[r] = max(0.0, float(role_weights[r]))
    w_sum = sum(weights.values()) or 1.0
    weights = {r: weights[r] / w_sum for r in ROLE_ORDER}

    return {
        "mode": "scratch",
        "league_slug": slugify_league_name(league_slug),
        "team_name": str(team_name or "Squadra 1").strip(),
        "initial_budget": budget,
        "remaining_credits": budget,
        "n_teams": max(2, int(n_teams)),
        "target_slots": slots,
        "role_weights": weights,
        "picks": [],
        "passed": [],
        "actions_log": [],
        "called_count": 0,
        "completed": False,
        "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }


def save_auction_state(state: dict[str, Any], path: Path | str) -> Path:
    """Salvataggio atomico anti-crash (file temporaneo nella stessa cartella + `os.replace`)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = copy.deepcopy(state)
    payload["updated_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    encoded = json.dumps(payload, ensure_ascii=False, indent=2)

    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.stem}_",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except Exception:
        try:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target


def load_auction_state(path: Path | str) -> dict[str, Any] | None:
    """Carica lo stato salvato se presente e valido; altrimenti restituisce `None`."""
    target = Path(path)
    if not target.exists() or not target.is_file():
        return None
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return None
        return raw
    except Exception:
        return None


def clear_auction_state(path: Path | str) -> bool:
    """Rimuove il file di stato asta se esiste."""
    target = Path(path)
    if target.exists():
        target.unlink()
        return True
    return False


def _total_slots_remaining(state: dict[str, Any]) -> tuple[dict[str, int], dict[str, int], int]:
    targets = {r: int(state.get("target_slots", DEFAULT_CLASSIC_SLOTS).get(r, DEFAULT_CLASSIC_SLOTS[r])) for r in ROLE_ORDER}
    counts = {r: 0 for r in ROLE_ORDER}
    for p in state.get("picks", []):
        r = str(p.get("ruolo") or p.get("R") or "").strip().upper()
        if r in counts:
            counts[r] += 1
    rem_by_role = {r: max(0, targets[r] - counts[r]) for r in ROLE_ORDER}
    return targets, counts, sum(rem_by_role.values())


def record_scratch_pick(
    state: dict[str, Any],
    player_info: Mapping[str, Any],
    price: int,
) -> dict[str, Any]:
    """Registra un acquisto in modo non-mutante aggiornando crediti residui e stato."""
    updated = copy.deepcopy(state)
    cost = max(1, int(price))
    name = str(player_info.get("nome") or player_info.get("Nome") or "").strip()
    role = str(player_info.get("ruolo") or player_info.get("R") or "").strip().upper()
    if not name or role not in ROLE_ORDER:
        raise ValueError("Giocatore o ruolo non valido per la registrazione dell'acquisto.")

    existing_names = {str(p.get("nome", "")).strip().lower() for p in updated.get("picks", [])}
    if name.lower() in existing_names:
        raise ValueError(f"'{name}' è già presente nella rosa dell'asta.")

    rem = int(updated.get("remaining_credits", updated.get("initial_budget", 500)))
    if cost > rem:
        raise ValueError(f"Prezzo ({cost} cr) superiore ai crediti residui ({rem} cr).")

    pick_entry = {
        "nome": name,
        "ruolo": role,
        "squadra_serie_a": str(player_info.get("squadra_serie_a") or player_info.get("Squadra") or "").strip(),
        "id_fantacalcio": int(player_info.get("id_fantacalcio") or player_info.get("Id") or 0),
        "costo": cost,
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    updated.setdefault("picks", []).append(pick_entry)
    updated["remaining_credits"] = rem - cost
    updated["called_count"] = int(updated.get("called_count", 0)) + 1
    updated.setdefault("actions_log", []).append({"type": "pick", "nome": name, "ruolo": role, "costo": cost})

    _, _, total_rem_after = _total_slots_remaining(updated)
    updated["completed"] = total_rem_after == 0
    updated["updated_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    return updated


def record_scratch_pass(
    state: dict[str, Any],
    player_name: str,
    role: str = "",
) -> dict[str, Any]:
    """Registra un giocatore lasciato/passato in modo non-mutante."""
    updated = copy.deepcopy(state)
    clean_name = str(player_name or "").strip()
    if not clean_name:
        return updated
    passed_list = list(updated.get("passed", []))
    if clean_name.lower() not in {str(x).strip().lower() for x in passed_list}:
        passed_list.append(clean_name)
    updated["passed"] = passed_list
    updated["called_count"] = int(updated.get("called_count", 0)) + 1
    updated.setdefault("actions_log", []).append(
        {"type": "pass", "nome": clean_name, "ruolo": str(role or "").strip().upper(), "costo": 0}
    )
    updated["updated_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    return updated


def undo_last_scratch_action(state: dict[str, Any]) -> dict[str, Any]:
    """Annulla l'ultima azione (`pick` o `pass`) ripristinando crediti e slot."""
    updated = copy.deepcopy(state)
    log = list(updated.get("actions_log", []))
    if not log:
        return updated
    last = log.pop()
    updated["actions_log"] = log
    updated["called_count"] = max(0, int(updated.get("called_count", 0)) - 1)
    act_type = str(last.get("type", ""))
    target_name = str(last.get("nome", "")).strip().lower()

    if act_type == "pick":
        picks = list(updated.get("picks", []))
        for idx in range(len(picks) - 1, -1, -1):
            if str(picks[idx].get("nome", "")).strip().lower() == target_name:
                removed = picks.pop(idx)
                updated["remaining_credits"] = int(updated.get("remaining_credits", 0)) + int(removed.get("costo", 0))
                break
        updated["picks"] = picks
    elif act_type == "pass":
        passed = list(updated.get("passed", []))
        for idx in range(len(passed) - 1, -1, -1):
            if str(passed[idx]).strip().lower() == target_name:
                passed.pop(idx)
                break
        updated["passed"] = passed

    _, _, total_rem = _total_slots_remaining(updated)
    updated["completed"] = total_rem == 0
    updated["updated_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    return updated


def sync_auction_picks_to_rosters(
    rosters_data: dict[str, Any],
    team_name: str,
    picks: list[dict[str, Any]],
    remaining_credits: int,
) -> dict[str, Any]:
    """Sincronizza la rosa della squadra con i `picks` dell'Asta da 0 (copia non-mutante)."""
    updated = copy.deepcopy(rosters_data)
    rose = updated.setdefault("rose", {})
    if team_name not in rose:
        rose[team_name] = []
    rose[team_name] = [
        {
            "nome": str(p.get("nome", "")).strip(),
            "costo": int(p.get("costo", 1) or 1),
            "id_fantacalcio": int(p.get("id_fantacalcio", 0) or 0),
            "ruolo": str(p.get("ruolo", "")).strip().upper(),
            "squadra_serie_a": str(p.get("squadra_serie_a", "")).strip(),
        }
        for p in picks
    ]
    credits_map = updated.setdefault("crediti_residui", {})
    credits_map[team_name] = max(0, int(remaining_credits))
    updated["source_updated_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    return updated


def identify_role_top_players(
    master_df: pd.DataFrame,
    role: str,
    top_pct: float = 0.15,
) -> set[str]:
    """Identifica i Top Player del ruolo (top `top_pct` per `Overall`/`xFM`, minimo 3 se presenti)."""
    if master_df.empty or "R" not in master_df.columns or "Nome" not in master_df.columns:
        return set()
    r_key = str(role or "").strip().upper()
    sub = master_df[master_df["R"].astype(str).str.strip().str.upper() == r_key].copy()
    if sub.empty:
        return set()
    sort_cols = [c for c in ("Overall", "xFM") if c in sub.columns]
    if sort_cols:
        sub = sub.sort_values(by=sort_cols, ascending=[False] * len(sort_cols))
    n_top = max(min(3, len(sub)), int(math.ceil(len(sub) * max(0.01, float(top_pct)))))
    return {str(nm).strip().lower() for nm in sub.head(n_top)["Nome"].astype(str).tolist()}


def compute_dynamic_max_bid(
    player_row: Mapping[str, Any] | pd.Series,
    master_df: pd.DataFrame,
    auction_state: dict[str, Any],
) -> dict[str, Any]:
    """Calcola in tempo reale `fair_value`, `dynamic_max_bid` e `hard_cap` per Asta da 0.

    Include:
      1. Hard cap invalicabile per completare la rosa almeno a 1 cr/slot;
      2. Carryover di surplus/deficit dai reparti già completati o sotto/sopra target;
      3. Boost Top Player (+15%..+25%) se nella rosa manca ancora un Top di quel ruolo.
    """
    player_name = str(player_row.get("Nome") or player_row.get("nome") or "—").strip()
    role = str(player_row.get("R") or player_row.get("ruolo") or "A").strip().upper()
    if role not in ROLE_ORDER:
        role = "A"

    initial_budget = max(1, int(auction_state.get("initial_budget", 500)))
    remaining_credits = max(0, int(auction_state.get("remaining_credits", initial_budget)))
    weights_raw = auction_state.get("role_weights") or DEFAULT_ROLE_BUDGET_WEIGHTS
    w_sum = sum(float(weights_raw.get(r, DEFAULT_ROLE_BUDGET_WEIGHTS[r])) for r in ROLE_ORDER) or 1.0
    weights = {r: float(weights_raw.get(r, DEFAULT_ROLE_BUDGET_WEIGHTS[r])) / w_sum for r in ROLE_ORDER}

    targets, counts, total_rem_slots = _total_slots_remaining(auction_state)
    rem_in_role = max(0, targets[role] - counts[role])
    open_roles = [r for r in ROLE_ORDER if targets[r] > counts[r]]

    if rem_in_role <= 0 or total_rem_slots <= 0:
        return {
            "player_name": player_name,
            "role": role,
            "is_top_player": False,
            "top_in_role": 0,
            "fair_value": 0,
            "dynamic_max_bid": 0,
            "hard_cap": 0,
            "role_budget_remaining": 0,
            "surplus_delta": 0,
            "top_boost_delta": 0,
            "reasons": [f"Reparto {role} già completo ({counts[role]}/{targets[role]})"],
        }

    # 1. Hard Cap invalicabile (1 cr per ogni altro slot rimanente)
    hard_cap = max(1, remaining_credits - max(0, total_rem_slots - 1))

    # Spesa attuale per reparto
    spent_by_role = {r: 0 for r in ROLE_ORDER}
    picks = auction_state.get("picks", [])
    for p in picks:
        pr = str(p.get("ruolo") or p.get("R") or "").strip().upper()
        if pr in spent_by_role:
            spent_by_role[pr] += max(0, int(p.get("costo", 0) or 0))

    # 2. Surplus / deficit carryover dai reparti
    target_by_role = {r: initial_budget * weights[r] for r in ROLE_ORDER}
    net_surplus = 0.0
    for r in ROLE_ORDER:
        if r == role:
            continue
        if counts[r] >= targets[r]:
            # Reparto completato: tutto il risparmio/sforamento va nel pool
            net_surplus += target_by_role[r] - spent_by_role[r]
        elif counts[r] > 0:
            # Reparto in corso: stima pro-rata
            expected_so_far = target_by_role[r] * (counts[r] / max(1, targets[r]))
            net_surplus += expected_so_far - spent_by_role[r]

    open_weight_sum = sum(weights[r] for r in open_roles) or 1.0
    role_surplus_share = net_surplus * (weights[role] / open_weight_sum)
    role_budget_remaining = max(
        float(rem_in_role),
        target_by_role[role] - spent_by_role[role] + role_surplus_share,
    )
    role_budget_remaining = min(role_budget_remaining, float(hard_cap + max(0, rem_in_role - 1)))

    # Base Fair Value dal listone (`PCA Classic` scalato al budget iniziale)
    raw_pca = player_row.get("PCA Classic")
    fair_base = 0.0
    if raw_pca is not None and pd.notna(raw_pca):
        try:
            fair_base = float(raw_pca) * (initial_budget / 500.0)
        except (TypeError, ValueError):
            fair_base = 0.0
    if fair_base <= 0.5:
        avg_slot = target_by_role[role] / max(1, targets[role])
        ov_val = float(player_row.get("Overall", 65.0) or 65.0)
        scale = max(0.35, min(3.2, (ov_val - 40.0) / 30.0))
        fair_base = max(1.0, avg_slot * scale)

    fair_value = max(1, min(hard_cap, int(round(fair_base))))

    # Aggiustamento dinamico basato su surplus/deficit
    surplus_ratio = role_surplus_share / max(target_by_role[role], 1.0)
    surplus_adj_factor = max(-0.30, min(0.35, surplus_ratio))
    surplus_delta = int(round(fair_base * surplus_adj_factor))

    # 3. Boost Top Player mancante nel ruolo
    top_set = identify_role_top_players(master_df, role, top_pct=0.15)
    is_top = player_name.lower() in top_set
    top_in_role = sum(
        1
        for p in picks
        if str(p.get("ruolo") or "").strip().upper() == role
        and str(p.get("nome") or "").strip().lower() in top_set
    )

    top_boost_delta = 0
    if is_top and top_in_role == 0 and rem_in_role >= 1:
        # Boost mirato tra +15% e +25% (più alto se hai ancora quasi tutti gli slot liberi nel ruolo)
        urgency = min(1.0, rem_in_role / max(1.0, float(targets[role])))
        boost_pct = 0.15 + 0.10 * urgency
        top_boost_delta = max(1, int(round(fair_base * boost_pct)))

    raw_max = fair_base * 1.12 + surplus_delta + top_boost_delta
    # Rispetta il budget residuo del reparto tranne eventuale margine top
    role_cap = role_budget_remaining - max(0, rem_in_role - 1)
    if is_top and top_in_role == 0:
        role_cap = max(role_cap, role_budget_remaining * 0.85)
    effective_max = min(float(hard_cap), max(1.0, min(raw_max, max(fair_base * 0.85, role_cap))))
    dynamic_max_bid = max(1, min(hard_cap, int(round(effective_max))))

    reasons: list[str] = []
    if surplus_delta > 0:
        reasons.append(f"+{surplus_delta} cr surplus reparti precedenti")
    elif surplus_delta < 0:
        reasons.append(f"{surplus_delta} cr deficit reparti precedenti")
    if top_boost_delta > 0:
        pct_lbl = int(round((top_boost_delta / max(fair_base, 1.0)) * 100.0))
        reasons.append(f"+{pct_lbl}% boost Top {role} mancante")
    elif is_top and top_in_role > 0:
        reasons.append(f"Hai già {top_in_role} Top {role} in rosa")
    reasons.append(f"Hard cap: {hard_cap} cr")

    return {
        "player_name": player_name,
        "role": role,
        "is_top_player": bool(is_top),
        "top_in_role": int(top_in_role),
        "fair_value": int(fair_value),
        "dynamic_max_bid": int(dynamic_max_bid),
        "hard_cap": int(hard_cap),
        "role_budget_remaining": int(round(role_budget_remaining)),
        "surplus_delta": int(surplus_delta),
        "top_boost_delta": int(top_boost_delta),
        "reasons": reasons,
    }


def evaluate_live_bid(
    current_price: int,
    dynamic_result: dict[str, Any],
) -> dict[str, Any]:
    """Valuta il prezzo corrente rispetto al risultato di `compute_dynamic_max_bid`."""
    price = max(0, int(current_price))
    fair_v = int(dynamic_result.get("fair_value", 0))
    max_b = int(dynamic_result.get("dynamic_max_bid", 0))
    hard_c = int(dynamic_result.get("hard_cap", 0))

    if price > hard_c or (max_b > 0 and price > int(round(max_b * 1.10))):
        status, tone = "FUORI BUDGET", "rose"
    elif price > max_b:
        status, tone = "AL LIMITE", "amber"
    elif price <= max(1, int(round(fair_v * 0.92))):
        status, tone = "AFFARE", "emerald"
    else:
        status, tone = "IN TARGET", "cyan"

    return {
        "status": status,
        "tone": tone,
        "price": price,
        "fair_value": fair_v,
        "dynamic_max_bid": max_b,
        "hard_cap": hard_c,
        "delta_vs_max": max_b - price,
        "reasons": list(dynamic_result.get("reasons") or []),
    }


def compute_repair_budget(
    base_credits: int,
    cut_players: list[str],
    manual_refunds: dict[str, int] | None = None,
    default_refunds: dict[str, int] | None = None,
    manual_remaining_credits: int | None = None,
) -> dict[str, Any]:
    """Calcola il budget totale dell'Asta di Riparazione con rimborsi manuali e override diretto."""
    clean_base = max(0, int(base_credits))
    m_ref = manual_refunds or {}
    d_ref = default_refunds or {}

    refund_breakdown: dict[str, int] = {}
    for nm in cut_players:
        key = str(nm).strip()
        if not key:
            continue
        if key in m_ref:
            val = max(0, int(m_ref[key]))
        else:
            val = max(0, int(d_ref.get(key, 1)))
        refund_breakdown[key] = val

    total_refunds = int(sum(refund_breakdown.values()))
    computed_total = clean_base + total_refunds
    override_active = manual_remaining_credits is not None
    total_budget = max(0, int(manual_remaining_credits)) if override_active else computed_total

    return {
        "base_credits": clean_base,
        "refund_breakdown": refund_breakdown,
        "total_refunds": total_refunds,
        "computed_total": computed_total,
        "total_budget": total_budget,
        "override_active": override_active,
        "n_cuts": len(refund_breakdown),
    }
