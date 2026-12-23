"""Motore pure-Python read-only per l'hub `Momentum & Occasioni` (Classic)."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import pandas as pd

from engine.ingestion import normalize_player_name_key
from engine.scout_metrics import attach_scout_indicators, format_scout_indicator_value

VALID_MOMENTUM_SCOPES: tuple[str, ...] = ("all", "my_team", "free_agents", "opponents")


def default_min_pv_for_matchday(current_giornata: int | None) -> int:
    """Calcola la soglia predefinita di presenze minime (`PV`) scalata sulla giornata corrente."""
    g_val = int(current_giornata) if (current_giornata is not None and int(current_giornata) > 0) else 10
    return max(3, min(5, int(g_val * 0.3)))


def _extract_rosters_map(league_rosters: Mapping[str, Any] | None) -> dict[str, list[Any]]:
    if not isinstance(league_rosters, Mapping) or not league_rosters:
        return {}
    raw_rose = league_rosters.get("rose")
    if isinstance(raw_rose, Mapping):
        return {
            str(team).strip(): list(players or [])
            for team, players in raw_rose.items()
            if str(team).strip()
        }
    out: dict[str, list[Any]] = {}
    for team, players in league_rosters.items():
        if isinstance(players, list):
            t_name = str(team).strip()
            if t_name:
                out[t_name] = list(players)
    return out


def resolve_player_ownership(
    df: pd.DataFrame,
    league_rosters: Mapping[str, Any] | None,
    active_team: str | None,
) -> pd.Series:
    """Etichetta ogni giocatore con possesso lega: `ALL`, `MY_TEAM`, `FREE_AGENT` o `OWNED:<team>`."""
    if df is None or df.empty:
        return pd.Series(dtype=object)

    rosters_map = _extract_rosters_map(league_rosters)
    if not rosters_map or not any(len(players) > 0 for players in rosters_map.values()):
        return pd.Series("ALL", index=df.index, dtype=object)

    active_l = str(active_team or "").strip().lower()
    by_exact_lower: dict[str, str] = {}
    by_norm_key: dict[str, str] = {}

    for team_name, players in rosters_map.items():
        tag = "MY_TEAM" if (active_l and team_name.lower() == active_l) else f"OWNED:{team_name}"
        for entry in players:
            raw_name = entry.get("nome") if isinstance(entry, Mapping) else entry
            p_name = str(raw_name or "").strip()
            if not p_name:
                continue
            by_exact_lower[p_name.lower()] = tag
            norm_k = normalize_player_name_key(p_name)
            if norm_k and norm_k not in by_norm_key:
                by_norm_key[norm_k] = tag

    names_s = df["Nome"].astype(str) if "Nome" in df.columns else pd.Series("", index=df.index)
    labels: list[str] = []
    for raw_nm in names_s.tolist():
        nm_clean = str(raw_nm or "").strip()
        if not nm_clean:
            labels.append("FREE_AGENT")
            continue
        tag = by_exact_lower.get(nm_clean.lower())
        if tag is None:
            tag = by_norm_key.get(normalize_player_name_key(nm_clean))
        labels.append(tag if tag is not None else "FREE_AGENT")

    return pd.Series(labels, index=df.index, dtype=object)


def _apply_scope_filter(df: pd.DataFrame, scope: str) -> pd.DataFrame:
    if df.empty or "ownership" not in df.columns:
        return df
    sc = str(scope or "all").strip().lower()
    if sc == "my_team":
        return df[df["ownership"] == "MY_TEAM"]
    if sc == "free_agents":
        return df[df["ownership"] == "FREE_AGENT"]
    if sc == "opponents":
        return df[df["ownership"].astype(str).str.startswith("OWNED:")]
    return df


def _safe_sort_slice(
    df: pd.DataFrame,
    sort_cols: Sequence[str],
    ascending: Sequence[bool],
    top_n: int,
) -> pd.DataFrame:
    if df.empty:
        return df.iloc[0:0].copy()
    valid_pairs = [(c, a) for c, a in zip(sort_cols, ascending) if c in df.columns]
    if not valid_pairs:
        return df.head(max(0, int(top_n))).reset_index(drop=True)
    cols = [c for c, _ in valid_pairs]
    ascs = [a for _, a in valid_pairs]
    return (
        df.sort_values(by=cols, ascending=ascs, na_position="last", kind="stable")
        .head(max(0, int(top_n)))
        .reset_index(drop=True)
    )


def build_momentum_boards(
    master_df: pd.DataFrame,
    voti_df: pd.DataFrame | None = None,
    storico_df: pd.DataFrame | None = None,
    *,
    current_giornata: int | None = None,
    league_rosters: Mapping[str, Any] | None = None,
    active_team: str | None = None,
    roles: Sequence[str] | None = None,
    scope: str = "all",
    min_pv: int | None = None,
    top_n: int = 15,
) -> dict[str, Any]:
    """Costruisce le 4 classifiche azionabili (`in_fiamme`, `buy_low`, `sell_high`, `in_calo`)."""
    def_min_pv = default_min_pv_for_matchday(current_giornata)
    safe_top_n = max(1, int(top_n))
    norm_scope = str(scope or "all").strip().lower()
    if norm_scope not in VALID_MOMENTUM_SCOPES:
        norm_scope = "all"

    if master_df is None or master_df.empty:
        empty = pd.DataFrame()
        return {
            "meta": {
                "min_pv_used": int(min_pv) if min_pv is not None else def_min_pv,
                "default_min_pv": def_min_pv,
                "total_eligible": 0,
                "has_league": False,
                "scope": norm_scope,
                "current_giornata": int(current_giornata) if current_giornata else 0,
            },
            "in_fiamme": empty.copy(),
            "buy_low": empty.copy(),
            "sell_high": empty.copy(),
            "in_calo": empty.copy(),
        }

    enriched = attach_scout_indicators(
        master_df,
        voti_df=voti_df,
        storico_df=storico_df,
        current_giornata=current_giornata,
    )
    ownership = resolve_player_ownership(enriched, league_rosters, active_team)
    enriched["ownership"] = ownership
    has_league = not bool((ownership == "ALL").all())

    pool = enriched
    if roles:
        role_set = {str(r).strip().upper() for r in roles if str(r).strip()}
        if role_set and "R" in pool.columns:
            pool = pool[pool["R"].astype(str).str.strip().str.upper().isin(role_set)]

    pool = _apply_scope_filter(pool, norm_scope)

    pv_num = pd.to_numeric(pool["PV"], errors="coerce").fillna(0.0) if "PV" in pool.columns else pd.Series(0.0, index=pool.index)
    if min_pv is None:
        used_min_pv = def_min_pv
        elig = pool[pv_num >= float(used_min_pv)]
        if elig.empty and not pool.empty:
            used_min_pv = 1
            elig = pool[pv_num >= 1.0]
        if elig.empty and not pool.empty:
            used_min_pv = 0
            elig = pool
    else:
        used_min_pv = max(0, int(min_pv))
        elig = pool[pv_num >= float(used_min_pv)]

    # 1. In Fiamme: forma recente alta, privilegia Trend >= 0
    if not elig.empty and "Forma" in elig.columns:
        forma_ok = elig[pd.to_numeric(elig["Forma"], errors="coerce").notna()]
        trend_pos = (
            forma_ok[pd.to_numeric(forma_ok["Trend"], errors="coerce").fillna(-1.0) >= 0.0]
            if "Trend" in forma_ok.columns
            else forma_ok
        )
        src_hot = trend_pos if not trend_pos.empty else forma_ok
        in_fiamme = _safe_sort_slice(
            src_hot,
            ("Forma", "Trend", "FM", "Overall"),
            (False, False, False, False),
            safe_top_n,
        )
    else:
        in_fiamme = elig.iloc[0:0].copy()

    # 2. Buy-Low: Under/Over (FM - xFM) negativo
    if not elig.empty and "Under/Over" in elig.columns:
        uo_ok = elig[pd.to_numeric(elig["Under/Over"], errors="coerce").notna()]
        uo_neg = uo_ok[pd.to_numeric(uo_ok["Under/Over"], errors="coerce") < 0.0]
        src_buy = uo_neg if not uo_neg.empty else uo_ok
        buy_low = _safe_sort_slice(
            src_buy,
            ("Under/Over", "xFM", "Overall"),
            (True, False, False),
            safe_top_n,
        )
    else:
        buy_low = elig.iloc[0:0].copy()

    # 3. Sell-High: Under/Over (FM - xFM) positivo
    if not elig.empty and "Under/Over" in elig.columns:
        uo_ok = elig[pd.to_numeric(elig["Under/Over"], errors="coerce").notna()]
        uo_pos = uo_ok[pd.to_numeric(uo_ok["Under/Over"], errors="coerce") > 0.0]
        src_sell = uo_pos if not uo_pos.empty else uo_ok
        sell_high = _safe_sort_slice(
            src_sell,
            ("Under/Over", "FM", "Overall"),
            (False, False, False),
            safe_top_n,
        )
    else:
        sell_high = elig.iloc[0:0].copy()

    # 4. In Calo: Trend (Forma - FM) negativo
    if not elig.empty and "Trend" in elig.columns:
        tr_ok = elig[pd.to_numeric(elig["Trend"], errors="coerce").notna()]
        tr_neg = tr_ok[pd.to_numeric(tr_ok["Trend"], errors="coerce") < 0.0]
        src_cold = tr_neg if not tr_neg.empty else tr_ok
        in_calo = _safe_sort_slice(
            src_cold,
            ("Trend", "Forma", "FM"),
            (True, True, True),
            safe_top_n,
        )
    else:
        in_calo = elig.iloc[0:0].copy()

    return {
        "meta": {
            "min_pv_used": int(used_min_pv),
            "default_min_pv": int(def_min_pv),
            "total_eligible": int(len(elig)),
            "has_league": bool(has_league),
            "scope": norm_scope,
            "current_giornata": int(current_giornata) if current_giornata else 0,
        },
        "in_fiamme": in_fiamme,
        "buy_low": buy_low,
        "sell_high": sell_high,
        "in_calo": in_calo,
    }


def compute_momentum_highlights(boards: Mapping[str, Any]) -> dict[str, dict[str, Any] | None]:
    """Estrae il `#1` di ciascuna delle 4 classifiche Momentum per l'anteprima in Home."""
    specs = (
        ("in_fiamme", "Forma", "FORMA", "Forma"),
        ("buy_low", "Under/Over", "GAP", "Under/Over"),
        ("sell_high", "Under/Over", "GAP", "Under/Over"),
        ("in_calo", "Trend", "TREND", "Trend"),
    )
    out: dict[str, dict[str, Any] | None] = {}
    for board_key, col_name, metric_label, fmt_key in specs:
        board_df = boards.get(board_key) if isinstance(boards, Mapping) else None
        if not isinstance(board_df, pd.DataFrame) or board_df.empty:
            out[board_key] = None
            continue
        top = board_df.iloc[0]
        raw_val = top.get(col_name)
        out[board_key] = {
            "nome": str(top.get("Nome", "—")),
            "ruolo": str(top.get("R", "")).strip().upper(),
            "squadra": str(top.get("Squadra", "—")),
            "metric_label": metric_label,
            "metric_value": format_scout_indicator_value(raw_val, fmt_key),
            "raw_value": float(raw_val) if pd.notna(raw_val) else None,
        }
    return out
