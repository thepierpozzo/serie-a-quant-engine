"""Motore Scambi 'Accettabili' a Impatto Marginale per Serie A Quant Engine (Classic)."""

from __future__ import annotations

import bisect
import itertools
import math
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd

from engine.ingestion import DEFAULT_ROSTER_JSON_PATH
from engine.injuries import (
    LONG_TERM_STOP_THRESHOLD,
    format_injury_badge,
    normalize_injury_status,
)
from engine.lineup_optimizer import (
    evaluate_roster_strength_fast,
    extract_team_player_names,
    load_roster_file,
)
from engine.metrics import N_TOT

ROLE_TO_IDX: dict[str, int] = {"P": 0, "D": 1, "C": 2, "A": 3}

DEFAULT_MIN_DELTA_USER: float = 0.40
DEFAULT_MIN_DELTA_OPP: float = -0.35
DEFAULT_MIN_PERCEIVED_EQUITY: float = -0.05
DEFAULT_MAX_PERCEIVED_EQUITY: float = 0.20


def compute_perceived_value(listone_df: pd.DataFrame) -> pd.Series:
    """Calcola il Valore Percepito dal mercato (`V_percepito`, scala 0–100).

    Normalizza globalmente le 4 componenti su scala `0–100` (usando `PCA Classic`
    come fallback quando `PMA Classic` è `NaN`) e applica i pesi da specifica:
      `0.45 * FM + 0.25 * PMA_o_PCA + 0.20 * Forma + 0.10 * hFM`.
    """
    if listone_df.empty:
        return pd.Series(dtype=float, name="V_percepito")

    pv_col = "PV" if "PV" in listone_df.columns else "Pv"
    fm_col = "FM" if "FM" in listone_df.columns else "Fm"

    pv = pd.to_numeric(listone_df[pv_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    fm = pd.to_numeric(listone_df[fm_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    hfm = (
        pd.to_numeric(listone_df["hFM"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if "hFM" in listone_df.columns
        else fm.copy()
    )
    forma = (
        pd.to_numeric(listone_df["Forma"], errors="coerce").fillna(50.0).to_numpy(dtype=float)
        if "Forma" in listone_df.columns
        else np.full(len(listone_df), 50.0)
    )

    pma = (
        pd.to_numeric(listone_df["PMA Classic"], errors="coerce").to_numpy(dtype=float)
        if "PMA Classic" in listone_df.columns
        else np.full(len(listone_df), np.nan)
    )
    pca = (
        pd.to_numeric(listone_df["PCA Classic"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if "PCA Classic" in listone_df.columns
        else np.zeros(len(listone_df), dtype=float)
    )
    pma_or_pca = np.where(np.isfinite(pma), pma, pca)

    # 1. FM normalizzata 0-100 sui giocatori attivi (PV > 0 -> 0 per PV == 0)
    active_fm = fm[pv > 0]
    if len(active_fm) >= 2:
        fm_low = float(np.percentile(active_fm, 5))
        fm_high = float(np.max(active_fm))
    elif len(active_fm) == 1:
        fm_low, fm_high = 4.0, max(float(active_fm[0]), 6.0)
    else:
        fm_low, fm_high = 4.0, 9.0

    fm_span = max(fm_high - fm_low, 1e-6)
    fm_norm = np.where(
        pv > 0,
        np.clip((fm - fm_low) / fm_span * 100.0, 0.0, 100.0),
        0.0,
    )

    # 2. PMA / PCA normalizzata globalmente 0-100
    max_price = float(np.nanmax(pma_or_pca)) if len(pma_or_pca) > 0 else 0.0
    if max_price > 0.0:
        price_norm = np.clip((pma_or_pca / max_price) * 100.0, 0.0, 100.0)
    else:
        price_norm = np.zeros(len(listone_df), dtype=float)

    # 3. Forma già in 0-100
    forma_norm = np.clip(forma, 0.0, 100.0)

    # 4. hFM normalizzata globalmente 0-100
    hfm_low = float(np.percentile(hfm, 5)) if len(hfm) >= 2 else 4.0
    hfm_high = float(np.max(hfm)) if len(hfm) >= 1 else 9.0
    hfm_span = max(hfm_high - hfm_low, 1e-6)
    hfm_norm = np.clip((hfm - hfm_low) / hfm_span * 100.0, 0.0, 100.0)

    v_perc = 0.45 * fm_norm + 0.25 * price_norm + 0.20 * forma_norm + 0.10 * hfm_norm
    return pd.Series(np.round(np.clip(v_perc, 0.0, 100.0), 2), index=listone_df.index, name="V_percepito")


def compute_acceptability_index(
    delta_opp: float,
    perceived_equity_ratio: float,
) -> float:
    """Calcola `Indice_Accettabilita` (0–100) premiando win-win ed equità percepita."""
    # Componente guadagno reale avversario (0–55): sigmoide centrata attorno a 0.05
    opp_score = 55.0 / (1.0 + math.exp(-3.2 * (delta_opp - 0.05)))

    # Componente equità percepita a favore dell'avversario (0–45)
    eq_norm = min(1.0, max(0.0, (perceived_equity_ratio - (-0.05)) / 0.25))
    eq_score = 8.0 + 37.0 * (eq_norm ** 0.75)

    return round(min(100.0, max(0.0, opp_score + eq_score)), 1)


def _build_player_index(listone_df: pd.DataFrame) -> tuple[
    list[dict[str, Any]],
    list[tuple[int, float, float, float, float]],
    dict[str, int],
    dict[str, int],
]:
    """Costruisce strutture indicizzate ad alte prestazioni dal master listone."""
    df = listone_df.copy().reset_index(drop=True)
    v_perc_series = (
        pd.to_numeric(df["V_percepito"], errors="coerce").fillna(0.0)
        if "V_percepito" in df.columns
        else compute_perceived_value(df)
    )
    df["V_percepito"] = v_perc_series

    fm_col = "FM" if "FM" in df.columns else "Fm"

    player_meta: list[dict[str, Any]] = []
    # Tupla veloce per giocatore: (role_idx, rel, xfm, xmv, v_perc)
    fast_tuples: list[tuple[int, float, float, float, float]] = []
    exact_lookup: dict[str, int] = {}
    lower_lookup: dict[str, int] = {}

    for idx, row in enumerate(df.to_dict(orient="records")):
        nome = str(row["Nome"]).strip()
        role = str(row["R"]).strip().upper()
        r_idx = ROLE_TO_IDX.get(role, -1)
        xpv = float(row.get("xPV", 0.0))
        rel = min(1.0, max(0.0, xpv / float(N_TOT)))
        xfm = float(row.get("xFM", 0.0))
        xmv = float(row.get("xMV", 6.0))
        fm = float(row.get(fm_col, 0.0))
        v_perc = float(row["V_percepito"])

        stato_i = normalize_injury_status(row.get("stato_infermeria"))
        raw_stop = row.get("giornate_stop", 0)
        stop_i = (
            max(0, int(round(float(raw_stop))))
            if raw_stop is not None and pd.notna(raw_stop)
            else 0
        )

        player_meta.append(
            {
                "idx": idx,
                "nome": nome,
                "ruolo": role,
                "squadra": str(row.get("Squadra", "")).strip(),
                "xFM": round(xfm, 3),
                "FM": round(fm, 2),
                "xMV": round(xmv, 3),
                "xPV": round(xpv, 1),
                "V_percepito": round(v_perc, 2),
                "stato_infermeria": stato_i,
                "giornate_stop": stop_i,
                "infermeria_badge": format_injury_badge(stato_i, stop_i),
            }
        )
        fast_tuples.append((r_idx, rel, xfm, xmv, v_perc))

        if nome not in exact_lookup:
            exact_lookup[nome] = idx
        lower_key = nome.lower()
        if lower_key not in lower_lookup:
            lower_lookup[lower_key] = idx

    return player_meta, fast_tuples, exact_lookup, lower_lookup


def _roster_indices_to_buckets(
    roster_indices: Sequence[int],
    fast_tuples: list[tuple[int, float, float, float, float]],
) -> tuple[
    list[tuple[float, float, float, int]],
    list[tuple[float, float, float, int]],
    list[tuple[float, float, float, int]],
    list[tuple[float, float, float, int]],
]:
    buckets: tuple[
        list[tuple[float, float, float, int]],
        list[tuple[float, float, float, int]],
        list[tuple[float, float, float, int]],
        list[tuple[float, float, float, int]],
    ] = ([], [], [], [])
    for pid in roster_indices:
        r_idx, rel, xfm, xmv, _ = fast_tuples[pid]
        if 0 <= r_idx <= 3:
            buckets[r_idx].append((rel, xfm, xmv, pid))
    return buckets


def _swap_buckets(
    base_buckets: tuple[
        list[tuple[float, float, float, int]],
        list[tuple[float, float, float, int]],
        list[tuple[float, float, float, int]],
        list[tuple[float, float, float, int]],
    ],
    out_ids: Sequence[int],
    in_ids: Sequence[int],
    fast_tuples: list[tuple[int, float, float, float, float]],
) -> tuple[
    list[tuple[float, float, float, int]],
    list[tuple[float, float, float, int]],
    list[tuple[float, float, float, int]],
    list[tuple[float, float, float, int]],
]:
    """Crea una copia leggera dei 4 bucket di ruolo applicando lo scambio out_ids -> in_ids."""
    affected_roles = {fast_tuples[i][0] for i in out_ids} | {fast_tuples[i][0] for i in in_ids}
    out_set = set(out_ids)
    new_list: list[list[tuple[float, float, float, int]]] = [
        list(base_buckets[r]) if r in affected_roles else base_buckets[r]
        for r in range(4)
    ]
    for r in affected_roles:
        new_list[r] = [entry for entry in new_list[r] if entry[3] not in out_set]
    for pid in in_ids:
        r_idx, rel, xfm, xmv, _ = fast_tuples[pid]
        if 0 <= r_idx <= 3:
            new_list[r_idx].append((rel, xfm, xmv, pid))
    return (new_list[0], new_list[1], new_list[2], new_list[3])


def _format_lineup_snapshot(
    v_reale: float,
    modulo: str,
    bonus_mod: float,
    starter_id_tuple: tuple[list[int], list[int], list[int], list[int]],
    player_meta: list[dict[str, Any]],
) -> dict[str, Any]:
    all_ids = (
        starter_id_tuple[0]
        + starter_id_tuple[1]
        + starter_id_tuple[2]
        + starter_id_tuple[3]
    )
    return {
        "modulo": modulo,
        "V_reale": round(v_reale, 3),
        "bonus_modificatore": round(bonus_mod, 3),
        "titolari": [
            {
                "nome": player_meta[i]["nome"],
                "ruolo": player_meta[i]["ruolo"],
                "xFM": player_meta[i]["xFM"],
            }
            for i in all_ids
        ],
    }


def find_acceptable_trades(
    listone_df: pd.DataFrame,
    roster_data: dict[str, Any] | None = None,
    roster_path: Path | str = DEFAULT_ROSTER_JSON_PATH,
    squadra_utente: str | None = None,
    avversario_filter: str | None = None,
    modificatore_difesa: bool | None = None,
    trade_types: Sequence[Literal["1x1", "2x2"]] = ("1x1", "2x2"),
    min_delta_user: float = DEFAULT_MIN_DELTA_USER,
    min_delta_opp: float = DEFAULT_MIN_DELTA_OPP,
    min_perceived_equity: float = DEFAULT_MIN_PERCEIVED_EQUITY,
    max_perceived_equity: float = DEFAULT_MAX_PERCEIVED_EQUITY,
    top_n: int = 15,
    deduplicate_filler_2x2: bool = True,
    exclude_long_term_injured: bool = True,
) -> list[dict[str, Any]]:
    """Trova gli scambi `1x1` e `2x2` accettabili a impatto marginale per `squadra_utente`.

    Preserva rigorosamente le quote ruolo Classic (`3P, 8D, 8C, 6A`) per entrambe le
    squadre (stesso multiset di ruoli scambiati) e filtra per guadagno reale utente,
    sostenibilità reale avversario ed equità percepita dal mercato.
    """
    league = roster_data if roster_data is not None else load_roster_file(roster_path)
    rose: dict[str, Any] = league.get("rose", {})
    user_team = squadra_utente or league.get("squadra_utente")
    if not user_team or user_team not in rose:
        raise KeyError(f"Squadra utente '{user_team}' non trovata nella lega.")

    use_mod = (
        bool(league.get("modificatore_difesa", True))
        if modificatore_difesa is None
        else bool(modificatore_difesa)
    )

    player_meta, fast_tuples, exact_lookup, lower_lookup = _build_player_index(listone_df)

    def _resolve_team_ids(team_name: str) -> list[int]:
        names = extract_team_player_names(league, team_name)
        ids: list[int] = []
        seen: set[int] = set()
        for nm in names:
            idx = exact_lookup.get(nm)
            if idx is None:
                idx = lower_lookup.get(nm.lower())
            if idx is not None and idx not in seen:
                ids.append(idx)
                seen.add(idx)
        return ids

    user_ids = _resolve_team_ids(user_team)
    user_buckets = _roster_indices_to_buckets(user_ids, fast_tuples)
    user_base_v, user_base_mod, user_base_bonus, user_base_starters = evaluate_roster_strength_fast(
        user_buckets, modificatore_difesa=use_mod
    )
    user_before_snap = _format_lineup_snapshot(
        user_base_v, user_base_mod, user_base_bonus, user_base_starters, player_meta
    )

    # Pre-raggruppa i giocatori utente per ruolo (per 1x1) e per coppia di ruoli (per 2x2)
    user_by_role: dict[int, list[int]] = {r: [] for r in range(4)}
    for uid in user_ids:
        r_idx = fast_tuples[uid][0]
        if 0 <= r_idx <= 3:
            user_by_role[r_idx].append(uid)

    user_pairs_by_sig: dict[tuple[int, int], list[tuple[int, int, float]]] = {}
    if "2x2" in trade_types:
        for u1, u2 in itertools.combinations(user_ids, 2):
            r1, r2 = fast_tuples[u1][0], fast_tuples[u2][0]
            if r1 < 0 or r2 < 0:
                continue
            sig = (r1, r2) if r1 <= r2 else (r2, r1)
            v_out = fast_tuples[u1][4] + fast_tuples[u2][4]
            user_pairs_by_sig.setdefault(sig, []).append((u1, u2, v_out))

    raw_candidates: list[dict[str, Any]] = []
    # Mappa dei 1x1 accettabili per evitare 2x2 con puro riempitivo a impatto nullo
    valid_1x1_lookup: dict[tuple[str, int, int], tuple[float, float]] = {}

    low_factor = 1.0 / (1.0 + max_perceived_equity)
    high_factor = 1.0 / max(1.0 + min_perceived_equity, 1e-6)

    for opp_team in rose.keys():
        if opp_team == user_team:
            continue
        if avversario_filter and opp_team != avversario_filter:
            continue
        opp_ids = _resolve_team_ids(opp_team)
        if len(opp_ids) < 11:
            continue

        opp_buckets = _roster_indices_to_buckets(opp_ids, fast_tuples)
        opp_base_v, opp_base_mod, opp_base_bonus, opp_base_starters = evaluate_roster_strength_fast(
            opp_buckets, modificatore_difesa=use_mod
        )
        opp_before_snap = _format_lineup_snapshot(
            opp_base_v, opp_base_mod, opp_base_bonus, opp_base_starters, player_meta
        )

        # --- SCAMBI 1x1 (stesso ruolo) ---
        if "1x1" in trade_types:
            opp_by_role: dict[int, list[int]] = {r: [] for r in range(4)}
            for oid in opp_ids:
                if exclude_long_term_injured and player_meta[oid]["giornate_stop"] >= LONG_TERM_STOP_THRESHOLD:
                    continue
                r_idx = fast_tuples[oid][0]
                if 0 <= r_idx <= 3:
                    opp_by_role[r_idx].append(oid)

            for r_idx in range(4):
                u_role_list = user_by_role[r_idx]
                o_role_list = opp_by_role[r_idx]
                for uid in u_role_list:
                    v_out = fast_tuples[uid][4]
                    for oid in o_role_list:
                        if uid == oid:
                            continue
                        v_in = fast_tuples[oid][4]
                        if v_in <= 1e-6:
                            continue
                        eq = (v_out - v_in) / v_in
                        if eq < min_perceived_equity or eq > max_perceived_equity:
                            continue

                        u_new_b = _swap_buckets(user_buckets, (uid,), (oid,), fast_tuples)
                        u_new_v, u_new_mod, u_new_bonus, u_new_st = evaluate_roster_strength_fast(
                            u_new_b, modificatore_difesa=use_mod
                        )
                        delta_u = u_new_v - user_base_v
                        if delta_u < min_delta_user:
                            continue

                        o_new_b = _swap_buckets(opp_buckets, (oid,), (uid,), fast_tuples)
                        o_new_v, o_new_mod, o_new_bonus, o_new_st = evaluate_roster_strength_fast(
                            o_new_b, modificatore_difesa=use_mod
                        )
                        delta_o = o_new_v - opp_base_v
                        if delta_o < min_delta_opp:
                            continue

                        valid_1x1_lookup[(opp_team, uid, oid)] = (delta_u, delta_o)
                        acc = compute_acceptability_index(delta_o, eq)
                        rank_score = delta_u * (0.50 + 0.50 * (acc / 100.0))

                        raw_candidates.append(
                            {
                                "tipo": "1x1",
                                "avversario": opp_team,
                                "out_ids": (uid,),
                                "in_ids": (oid,),
                                "Delta_V_reale_utente": round(delta_u, 3),
                                "Delta_V_reale_avversario": round(delta_o, 3),
                                "Delta_V_percepito_pct": round(eq * 100.0, 1),
                                "Indice_Accettabilita": acc,
                                "_rank_score": rank_score,
                                "_user_before": user_before_snap,
                                "_user_after_raw": (u_new_v, u_new_mod, u_new_bonus, u_new_st),
                                "_opp_before": opp_before_snap,
                                "_opp_after_raw": (o_new_v, o_new_mod, o_new_bonus, o_new_st),
                            }
                        )

        # --- SCAMBI 2x2 (stesso multiset di ruoli) con pre-filtro bisect su equità percepita ---
        if "2x2" in trade_types:
            opp_eligible_2x2 = (
                [oid for oid in opp_ids if player_meta[oid]["giornate_stop"] < LONG_TERM_STOP_THRESHOLD]
                if exclude_long_term_injured
                else opp_ids
            )
            opp_pairs_by_sig: dict[tuple[int, int], list[tuple[float, int, int]]] = {}
            for o1, o2 in itertools.combinations(opp_eligible_2x2, 2):
                r1, r2 = fast_tuples[o1][0], fast_tuples[o2][0]
                if r1 < 0 or r2 < 0:
                    continue
                sig = (r1, r2) if r1 <= r2 else (r2, r1)
                v_in = fast_tuples[o1][4] + fast_tuples[o2][4]
                if v_in > 1e-6:
                    opp_pairs_by_sig.setdefault(sig, []).append((v_in, o1, o2))

            # Ordina per v_in per consentire slicing O(log N) con bisect
            opp_keys_by_sig: dict[tuple[int, int], list[float]] = {}
            for sig, pair_list in opp_pairs_by_sig.items():
                pair_list.sort(key=lambda item: item[0])
                opp_keys_by_sig[sig] = [item[0] for item in pair_list]

            for sig, u_pairs in user_pairs_by_sig.items():
                o_pairs = opp_pairs_by_sig.get(sig)
                if not o_pairs:
                    continue
                o_keys = opp_keys_by_sig[sig]

                for u1, u2, v_out in u_pairs:
                    if v_out <= 1e-6:
                        continue
                    v_in_min = v_out * low_factor
                    v_in_max = v_out * high_factor
                    lo = bisect.bisect_left(o_keys, v_in_min)
                    hi = bisect.bisect_right(o_keys, v_in_max)
                    if lo >= hi:
                        continue

                    for pos in range(lo, hi):
                        v_in, o1, o2 = o_pairs[pos]
                        if u1 == o1 or u1 == o2 or u2 == o1 or u2 == o2:
                            continue
                        eq = (v_out - v_in) / v_in
                        if eq < min_perceived_equity or eq > max_perceived_equity:
                            continue

                        u_new_b = _swap_buckets(user_buckets, (u1, u2), (o1, o2), fast_tuples)
                        u_new_v, u_new_mod, u_new_bonus, u_new_st = evaluate_roster_strength_fast(
                            u_new_b, modificatore_difesa=use_mod
                        )
                        delta_u = u_new_v - user_base_v
                        if delta_u < min_delta_user:
                            continue

                        o_new_b = _swap_buckets(opp_buckets, (o1, o2), (u1, u2), fast_tuples)
                        o_new_v, o_new_mod, o_new_bonus, o_new_st = evaluate_roster_strength_fast(
                            o_new_b, modificatore_difesa=use_mod
                        )
                        delta_o = o_new_v - opp_base_v
                        if delta_o < min_delta_opp:
                            continue

                        # Evita 2x2 che sono solo un 1x1 già valido + una coppia di riserve a impatto ~0
                        if deduplicate_filler_2x2 and valid_1x1_lookup:
                            is_filler = False
                            for ua, oa in ((u1, o1), (u1, o2), (u2, o1), (u2, o2)):
                                sub = valid_1x1_lookup.get((opp_team, ua, oa))
                                if sub is not None:
                                    sub_du, sub_do = sub
                                    if abs(delta_u - sub_du) < 0.05 and abs(delta_o - sub_do) < 0.05:
                                        is_filler = True
                                        break
                            if is_filler:
                                continue

                        acc = compute_acceptability_index(delta_o, eq)
                        rank_score = delta_u * (0.50 + 0.50 * (acc / 100.0))

                        raw_candidates.append(
                            {
                                "tipo": "2x2",
                                "avversario": opp_team,
                                "out_ids": (u1, u2),
                                "in_ids": (o1, o2),
                                "Delta_V_reale_utente": round(delta_u, 3),
                                "Delta_V_reale_avversario": round(delta_o, 3),
                                "Delta_V_percepito_pct": round(eq * 100.0, 1),
                                "Indice_Accettabilita": acc,
                                "_rank_score": rank_score,
                                "_user_before": user_before_snap,
                                "_user_after_raw": (u_new_v, u_new_mod, u_new_bonus, u_new_st),
                                "_opp_before": opp_before_snap,
                                "_opp_after_raw": (o_new_v, o_new_mod, o_new_bonus, o_new_st),
                            }
                        )

    raw_candidates.sort(
        key=lambda c: (c["_rank_score"], c["Delta_V_reale_utente"], c["Indice_Accettabilita"]),
        reverse=True,
    )

    results: list[dict[str, Any]] = []
    for cand in raw_candidates[:top_n]:
        u_after = _format_lineup_snapshot(*cand["_user_after_raw"], player_meta)
        o_after = _format_lineup_snapshot(*cand["_opp_after_raw"], player_meta)
        results.append(
            {
                "tipo": cand["tipo"],
                "avversario": cand["avversario"],
                "ceduti": [player_meta[i] for i in cand["out_ids"]],
                "ricevuti": [player_meta[i] for i in cand["in_ids"]],
                "Delta_V_reale_utente": cand["Delta_V_reale_utente"],
                "Delta_V_reale_avversario": cand["Delta_V_reale_avversario"],
                "Delta_V_percepito_pct": cand["Delta_V_percepito_pct"],
                "Indice_Accettabilita": cand["Indice_Accettabilita"],
                "titolari_utente_prima": cand["_user_before"],
                "titolari_utente_dopo": u_after,
                "titolari_avversario_prima": cand["_opp_before"],
                "titolari_avversario_dopo": o_after,
            }
        )

    return results


def simulate_manual_trade(
    listone_df: pd.DataFrame,
    roster_data: dict[str, Any],
    squadra_utente: str,
    avversario: str,
    ceduti_names: Sequence[str],
    ricevuti_names: Sequence[str],
    modificatore_difesa: bool | None = None,
) -> dict[str, Any]:
    """Simula uno scambio manuale `1x1` o `2x2` verificando i vincoli di ruolo Classic."""
    if not ceduti_names or not ricevuti_names:
        return {"valido": False, "errore": "Seleziona almeno un giocatore da cedere e uno da ricevere."}
    if len(ceduti_names) != len(ricevuti_names) or len(ceduti_names) > 2:
        return {"valido": False, "errore": "Seleziona lo stesso numero di giocatori (1x1 oppure 2x2)."}
    if squadra_utente == avversario:
        return {"valido": False, "errore": "La squadra avversaria deve essere diversa dalla squadra attiva."}

    use_mod = (
        bool(roster_data.get("modificatore_difesa", True))
        if modificatore_difesa is None
        else bool(modificatore_difesa)
    )
    player_meta, fast_tuples, exact_lookup, lower_lookup = _build_player_index(listone_df)

    def _lookup_id(nm: str) -> int | None:
        key = str(nm).strip()
        idx = exact_lookup.get(key)
        return idx if idx is not None else lower_lookup.get(key.lower())

    def _resolve_ids(names: Sequence[str]) -> list[int]:
        ids: list[int] = []
        seen: set[int] = set()
        for nm in names:
            idx = _lookup_id(nm)
            if idx is not None and idx not in seen:
                ids.append(idx)
                seen.add(idx)
        return ids

    user_ids = _resolve_ids(extract_team_player_names(roster_data, squadra_utente))
    opp_ids = _resolve_ids(extract_team_player_names(roster_data, avversario))
    out_ids = _resolve_ids(ceduti_names)
    in_ids = _resolve_ids(ricevuti_names)

    if len(out_ids) != len(ceduti_names) or len(in_ids) != len(ricevuti_names):
        return {"valido": False, "errore": "Uno o più giocatori selezionati non sono presenti nel listone."}
    if not set(out_ids).issubset(set(user_ids)):
        return {"valido": False, "errore": "I giocatori ceduti devono appartenere alla squadra attiva."}
    if not set(in_ids).issubset(set(opp_ids)):
        return {"valido": False, "errore": "I giocatori ricevuti devono appartenere alla squadra avversaria."}

    out_roles = sorted(fast_tuples[i][0] for i in out_ids)
    in_roles = sorted(fast_tuples[i][0] for i in in_ids)
    if out_roles != in_roles:
        out_r_str = "+".join(player_meta[i]["ruolo"] for i in out_ids)
        in_r_str = "+".join(player_meta[i]["ruolo"] for i in in_ids)
        return {
            "valido": False,
            "errore": f"Quote ruoli Classic non preservate: cedi ({out_r_str}) ma ricevi ({in_r_str}).",
        }

    u_buckets = _roster_indices_to_buckets(user_ids, fast_tuples)
    o_buckets = _roster_indices_to_buckets(opp_ids, fast_tuples)

    u_base = evaluate_roster_strength_fast(u_buckets, modificatore_difesa=use_mod)
    o_base = evaluate_roster_strength_fast(o_buckets, modificatore_difesa=use_mod)

    u_after_b = _swap_buckets(u_buckets, out_ids, in_ids, fast_tuples)
    o_after_b = _swap_buckets(o_buckets, in_ids, out_ids, fast_tuples)

    u_after = evaluate_roster_strength_fast(u_after_b, modificatore_difesa=use_mod)
    o_after = evaluate_roster_strength_fast(o_after_b, modificatore_difesa=use_mod)

    delta_u = u_after[0] - u_base[0]
    delta_o = o_after[0] - o_base[0]

    v_out = sum(fast_tuples[i][4] for i in out_ids)
    v_in = sum(fast_tuples[i][4] for i in in_ids)
    eq = (v_out - v_in) / max(v_in, 1e-6)
    acc = compute_acceptability_index(delta_o, eq)

    return {
        "valido": True,
        "errore": None,
        "tipo": f"{len(out_ids)}x{len(in_ids)}",
        "avversario": avversario,
        "ceduti": [player_meta[i] for i in out_ids],
        "ricevuti": [player_meta[i] for i in in_ids],
        "Delta_V_reale_utente": round(delta_u, 3),
        "Delta_V_reale_avversario": round(delta_o, 3),
        "Delta_V_percepito_pct": round(eq * 100.0, 1),
        "Indice_Accettabilita": acc,
        "titolari_utente_prima": _format_lineup_snapshot(*u_base, player_meta),
        "titolari_utente_dopo": _format_lineup_snapshot(*u_after, player_meta),
        "titolari_avversario_prima": _format_lineup_snapshot(*o_base, player_meta),
        "titolari_avversario_dopo": _format_lineup_snapshot(*o_after, player_meta),
    }
