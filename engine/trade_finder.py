"""Cercatore Automatico di Scambi Win-Win (Classic P/D/C/A) per Serie A Quant Engine.

Modulo pure-Python, deterministico, veloce (< 0.5s su leghe da 8-10 squadre) e read-only:
- non muta mai `master_df` né `rosters`;
- applica invarianza rigorosa del numero di giocatori per ruolo sia negli scambi 1v1 sia nei 2v2 incrociati;
- calcola bisogni posizionali (`SURPLUS` / `BALANCED` / `NEED`) rispetto alla mediana di lega;
- genera spiegazione sintetica e pitch WhatsApp in italiano naturale pronto da copiare.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

CLASSIC_ROLES: tuple[str, ...] = ("P", "D", "C", "A")
_ROLE_TO_IDX: dict[str, int] = {"P": 0, "D": 1, "C": 2, "A": 3}

STARTER_SLOTS_BY_ROLE: dict[str, int] = {"P": 1, "D": 3, "C": 3, "A": 3}

CLASSIC_XI_MODULES: dict[str, tuple[int, int, int, int]] = {
    "3-4-3": (1, 3, 4, 3),
    "3-5-2": (1, 3, 5, 2),
    "4-3-3": (1, 4, 3, 3),
    "4-4-2": (1, 4, 4, 2),
    "4-3-1-2": (1, 4, 4, 2),
    "5-3-2": (1, 5, 3, 2),
    "5-4-1": (1, 5, 4, 1),
}

ROLE_LABELS_IT: dict[str, str] = {
    "P": "porta",
    "D": "difesa",
    "C": "centrocampo",
    "A": "attacco",
}
ROLE_ART_LABELS_IT: dict[str, str] = {
    "P": "la porta",
    "D": "la difesa",
    "C": "il centrocampo",
    "A": "l'attacco",
}

_ALLOWED_TRADE_MODES: tuple[str, ...] = ("all", "2v2", "1v1")
_EMPTY_SLOT_PAD_SCORE: float = 4.5
_MAX_REL_VALUE_GAP: float = 0.25


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        out = float(val)
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def _extract_rose_map(rosters: Mapping[str, Any]) -> dict[str, list[str]]:
    """Estrae una mappa `{squadra: [nomi_giocatori]}` senza mutare il dict in ingresso."""
    raw_rose = rosters.get("rose") if isinstance(rosters, Mapping) and "rose" in rosters else rosters
    if not isinstance(raw_rose, Mapping):
        return {}

    rose_map: dict[str, list[str]] = {}
    for team_name, entries in raw_rose.items():
        t_clean = str(team_name).strip()
        if not t_clean:
            continue
        names: list[str] = []
        if isinstance(entries, Sequence) and not isinstance(entries, (str, bytes)):
            for item in entries:
                if isinstance(item, Mapping):
                    nm = str(item.get("nome", item.get("Nome", ""))).strip()
                else:
                    nm = str(item).strip()
                if nm:
                    names.append(nm)
        rose_map[t_clean] = names
    return rose_map


def _resolve_score_from_fields(xfm: float, fm: float, overall: float) -> float:
    if xfm > 0.0:
        return xfm
    if fm > 0.0:
        return fm
    if overall > 0.0:
        return overall / 12.0
    return 5.5


def build_player_lookup(master_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Costruisce un indice veloce read-only `{nome: metadati}` dal DataFrame master."""
    if master_df is None or master_df.empty or "Nome" not in master_df.columns:
        return {}

    has_xfm = "xFM" in master_df.columns
    has_fm = "FM" in master_df.columns or "Fm" in master_df.columns
    fm_col = "FM" if "FM" in master_df.columns else ("Fm" if "Fm" in master_df.columns else None)
    has_ov = "Overall" in master_df.columns
    has_pv = "PV" in master_df.columns or "Pv" in master_df.columns
    pv_col = "PV" if "PV" in master_df.columns else ("Pv" if "Pv" in master_df.columns else None)
    has_squad = "Squadra" in master_df.columns
    has_role = "R" in master_df.columns
    has_inj = "stato_infermeria" in master_df.columns
    has_stop = "giornate_stop" in master_df.columns

    lookup: dict[str, dict[str, Any]] = {}
    for rec in master_df.to_dict(orient="records"):
        nome = str(rec.get("Nome", "")).strip()
        if not nome or nome in lookup:
            continue
        ruolo = str(rec.get("R", "")).strip().upper() if has_role else ""
        squadra = str(rec.get("Squadra", "")).strip() if has_squad else ""
        xfm = _safe_float(rec.get("xFM"), 0.0) if has_xfm else 0.0
        fm = _safe_float(rec.get(fm_col), 0.0) if (has_fm and fm_col is not None) else 0.0
        overall = _safe_float(rec.get("Overall"), 0.0) if has_ov else 0.0
        pv = int(round(max(0.0, _safe_float(rec.get(pv_col), 0.0)))) if (has_pv and pv_col is not None) else 0
        stato_inj = str(rec.get("stato_infermeria", "Disponibile") or "Disponibile").strip() if has_inj else "Disponibile"
        giornate_stop = int(round(max(0.0, _safe_float(rec.get("giornate_stop"), 0.0)))) if has_stop else 0

        score = _resolve_score_from_fields(xfm, fm, overall)
        fm_eff = fm if fm > 0.0 else score
        xfm_eff = xfm if xfm > 0.0 else score
        ov_eff = overall if overall > 0.0 else 65.0
        market_val = 0.45 * fm_eff + 0.40 * xfm_eff + 0.15 * (ov_eff / 10.0)

        lookup[nome] = {
            "nome": nome,
            "ruolo": ruolo,
            "R": ruolo,
            "squadra": squadra,
            "xFM": round(xfm_eff, 4),
            "FM": round(fm_eff, 4),
            "Overall": round(ov_eff, 2),
            "PV": pv,
            "has_pv": has_pv,
            "score": round(score, 4),
            "market_val": round(market_val, 4),
            "stato_infermeria": stato_inj,
            "giornate_stop": giornate_stop,
        }
    return lookup


def _lookup_player_record(
    name: str,
    player_lookup: Mapping[str, Mapping[str, Any]],
    lower_lookup: Mapping[str, Mapping[str, Any]] | None = None,
) -> Mapping[str, Any] | None:
    clean = str(name).strip()
    rec = player_lookup.get(clean)
    if rec is not None:
        return rec
    if lower_lookup is not None:
        return lower_lookup.get(clean.lower())
    return None


def _entry_role_and_score(entry: Mapping[str, Any]) -> tuple[str, float]:
    role = str(entry.get("ruolo") or entry.get("R") or "").strip().upper()
    if "score" in entry and entry["score"] is not None:
        sc = _safe_float(entry["score"], 0.0)
        if sc > 0.0:
            return role, sc
    xfm = _safe_float(entry.get("xFM", entry.get("xfm")), 0.0)
    fm = _safe_float(entry.get("FM", entry.get("fm")), 0.0)
    ov = _safe_float(entry.get("Overall", entry.get("overall")), 0.0)
    return role, _resolve_score_from_fields(xfm, fm, ov)


def _fast_xi_from_buckets(
    buckets: tuple[list[float], list[float], list[float], list[float]],
) -> tuple[float, str]:
    """Valuta istantaneamente il miglior XI Classic dai 4 bucket di punteggi per ruolo."""
    b0, b1, b2, b3 = buckets
    l0, l1, l2, l3 = len(b0), len(b1), len(b2), len(b3)

    # Prefix sums sui valori ordinati decrescenti
    s0 = sorted(b0, reverse=True)
    s1 = sorted(b1, reverse=True)
    s2 = sorted(b2, reverse=True)
    s3 = sorted(b3, reverse=True)

    p0 = [0.0]
    acc = 0.0
    for v in s0:
        acc += v
        p0.append(acc)
    p1 = [0.0]
    acc = 0.0
    for v in s1:
        acc += v
        p1.append(acc)
    p2 = [0.0]
    acc = 0.0
    for v in s2:
        acc += v
        p2.append(acc)
    p3 = [0.0]
    acc = 0.0
    for v in s3:
        acc += v
        p3.append(acc)

    best_score = -1.0
    best_mod = ""
    for mod_name, (n_p, n_d, n_c, n_a) in CLASSIC_XI_MODULES.items():
        if l0 >= n_p and l1 >= n_d and l2 >= n_c and l3 >= n_a:
            tot = p0[n_p] + p1[n_d] + p2[n_c] + p3[n_a]
            if tot > best_score + 1e-9:
                best_score = tot
                best_mod = mod_name

    if best_mod:
        return round(best_score, 4), best_mod

    # Fallback se la rosa incompleta non copre alcun modulo Classic
    fb = p0[min(l0, 1)] + p1[min(l1, 4)] + p2[min(l2, 4)] + p3[min(l3, 2)]
    return round(fb, 4), "4-4-2"


def fast_best_xi_xfm(
    roster_players: Sequence[str],
    player_lookup: Mapping[str, Mapping[str, Any]],
) -> tuple[float, str]:
    """Calcola velocemente `(xfm_totale_xi, modulo_migliore)` sui moduli Classic validi."""
    buckets: tuple[list[float], list[float], list[float], list[float]] = ([], [], [], [])
    lower_cache: dict[str, Mapping[str, Any]] | None = None

    for raw_name in roster_players:
        rec = player_lookup.get(str(raw_name).strip())
        if rec is None:
            if lower_cache is None:
                lower_cache = {str(k).strip().lower(): v for k, v in player_lookup.items()}
            rec = lower_cache.get(str(raw_name).strip().lower())
        if rec is None:
            continue
        role, sc = _entry_role_and_score(rec)
        r_idx = _ROLE_TO_IDX.get(role, -1)
        if 0 <= r_idx <= 3:
            buckets[r_idx].append(sc)

    return _fast_xi_from_buckets(buckets)


def analyze_team_positional_needs(
    rosters: dict[str, Any],
    master_df: pd.DataFrame,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Analizza forza titolare, profondità e bisogni (`SURPLUS`/`BALANCED`/`NEED`) per squadra e ruolo."""
    rose_map = _extract_rose_map(rosters)
    if not rose_map:
        return {}

    lookup = build_player_lookup(master_df)
    lower_lookup = {k.lower(): v for k, v in lookup.items()}

    raw_stats: dict[str, dict[str, dict[str, Any]]] = {}
    role_tops: dict[str, list[float]] = {r: [] for r in CLASSIC_ROLES}
    role_benches: dict[str, list[float]] = {r: [] for r in CLASSIC_ROLES}

    for team_name, p_names in rose_map.items():
        by_role: dict[str, list[float]] = {r: [] for r in CLASSIC_ROLES}
        for nm in p_names:
            rec = _lookup_player_record(nm, lookup, lower_lookup)
            if rec is None:
                continue
            r = str(rec["ruolo"])
            if r in by_role:
                by_role[r].append(float(rec["score"]))

        t_dict: dict[str, dict[str, Any]] = {}
        for r in CLASSIC_ROLES:
            scores = sorted(by_role[r], reverse=True)
            k = STARTER_SLOTS_BY_ROLE[r]
            if len(scores) >= k:
                top_score = float(sum(scores[:k]) / k)
            else:
                padded = scores + [_EMPTY_SLOT_PAD_SCORE] * (k - len(scores))
                top_score = float(sum(padded) / k)

            bench_scores = scores[k:]
            bench_score = float(sum(bench_scores[:2]) / len(bench_scores[:2])) if bench_scores else 0.0
            role_tops[r].append(top_score)
            role_benches[r].append(bench_score)
            t_dict[r] = {
                "top_score": top_score,
                "bench_score": bench_score,
                "depth_count": len(bench_scores),
                "count": len(scores),
                "required_starters": k,
            }
        raw_stats[team_name] = t_dict

    league_medians: dict[str, float] = {
        r: (float(np.median(vals)) if vals else 6.0)
        for r, vals in role_tops.items()
    }
    bench_medians: dict[str, float] = {
        r: (float(np.median(vals)) if vals else 5.5)
        for r, vals in role_benches.items()
    }

    needs_out: dict[str, dict[str, dict[str, Any]]] = {}
    for team_name, t_dict in raw_stats.items():
        team_out: dict[str, dict[str, Any]] = {}
        for r in CLASSIC_ROLES:
            st = t_dict[r]
            med = league_medians[r]
            b_med = bench_medians[r]
            delta = round(st["top_score"] - med, 3)
            depth = int(st["depth_count"])
            count = int(st["count"])
            k = int(st["required_starters"])
            b_sc = float(st["bench_score"])

            if count < k or delta <= -0.15:
                status = "NEED"
            elif (
                (delta >= 0.15 and depth >= 1 and (b_sc >= b_med - 0.10 or delta >= 0.30))
                or (delta >= 0.05 and depth >= 2 and b_sc >= b_med + 0.20)
            ):
                status = "SURPLUS"
            else:
                status = "BALANCED"

            team_out[r] = {
                "status": status,
                "delta_vs_league": delta,
                "top_score": round(st["top_score"], 3),
                "bench_score": round(b_sc, 3),
                "league_median": round(med, 3),
                "count": count,
            }
        needs_out[team_name] = team_out

    return needs_out


def _swap_score_buckets(
    buckets: tuple[list[float], list[float], list[float], list[float]],
    give_players: Sequence[dict[str, Any]],
    receive_players: Sequence[dict[str, Any]],
) -> tuple[list[float], list[float], list[float], list[float]]:
    """Crea una copia leggera dei bucket sostituendo i punteggi ceduti con quelli ricevuti."""
    new_b: list[list[float]] = [list(buckets[0]), list(buckets[1]), list(buckets[2]), list(buckets[3])]
    for p in give_players:
        r_idx = _ROLE_TO_IDX.get(str(p["ruolo"]), -1)
        if 0 <= r_idx <= 3:
            target = float(p["score"])
            # Rimozione del valore corrispondente (tolleranza float)
            lst = new_b[r_idx]
            for i, val in enumerate(lst):
                if abs(val - target) <= 1e-9:
                    lst.pop(i)
                    break
    for p in receive_players:
        r_idx = _ROLE_TO_IDX.get(str(p["ruolo"]), -1)
        if 0 <= r_idx <= 3:
            new_b[r_idx].append(float(p["score"]))
    return (new_b[0], new_b[1], new_b[2], new_b[3])


def _format_names_list(players: Sequence[Mapping[str, Any]]) -> str:
    names = [str(p["nome"]) for p in players]
    if len(names) == 1:
        return names[0]
    return " + ".join(names)


def _build_reason_and_pitch(
    *,
    my_team: str,
    opponent: str,
    trade_type: str,
    give: list[dict[str, Any]],
    receive: list[dict[str, Any]],
    my_xi_delta: float,
    opp_xi_delta: float,
    primary_upgrade_role: str,
    opp_upgrade_role: str,
    my_needs: Mapping[str, Mapping[str, Any]],
    opp_needs: Mapping[str, Mapping[str, Any]],
) -> tuple[str, str]:
    my_status_in = str(my_needs.get(primary_upgrade_role, {}).get("status", "BALANCED"))
    my_status_out = str(my_needs.get(opp_upgrade_role, {}).get("status", "BALANCED"))
    opp_status_in = str(opp_needs.get(opp_upgrade_role, {}).get("status", "BALANCED"))

    give_str = _format_names_list(give)
    rec_str = _format_names_list(receive)

    if trade_type == "2v2":
        if my_status_out == "SURPLUS" and my_status_in == "NEED":
            lead = f"Trasformi surplus in {opp_upgrade_role} in upgrade titolare in {primary_upgrade_role}"
        elif my_status_out == "SURPLUS":
            lead = f"Monetizzi profondità in {opp_upgrade_role} per rinforzare {primary_upgrade_role} (+{my_xi_delta:.2f} xFM)"
        elif my_status_in == "NEED":
            lead = f"Copri il bisogno in {primary_upgrade_role} cedendo {opp_upgrade_role} (+{my_xi_delta:.2f} xFM)"
        else:
            lead = f"Incrocio equilibrato {opp_upgrade_role}+{primary_upgrade_role} (+{my_xi_delta:.2f} xFM sul tuo XI)"
    else:
        out_p = give[0]
        in_p = receive[0]
        if float(out_p["FM"]) > float(in_p["FM"]) + 0.05:
            lead = (
                f"Sfrutti la FM alta di {out_p['nome']} ({out_p['FM']:.2f}) per prendere "
                f"{in_p['nome']} con xFM superiore (+{my_xi_delta:.2f} sul tuo XI)"
            )
        else:
            lead = f"Upgrade mirato in {primary_upgrade_role}: {in_p['nome']} porta +{my_xi_delta:.2f} xFM al tuo XI"

    if opp_xi_delta > 0.0:
        tail = f"; anche {opponent} sale di +{opp_xi_delta:.2f} xFM."
    elif opp_xi_delta >= -0.15:
        tail = f"; impatto quasi neutro per {opponent} ({opp_xi_delta:+.2f} xFM)."
    else:
        tail = f"; per {opponent} {opp_xi_delta:+.2f} xFM ma fit posizionale interessante."
    reason = f"{lead}{tail}"

    opp_rep_it = ROLE_LABELS_IT.get(opp_upgrade_role, opp_upgrade_role)
    my_rep_art_it = ROLE_ART_LABELS_IT.get(primary_upgrade_role, primary_upgrade_role)
    if trade_type == "2v2":
        opp_hook = (
            f"visto che ti serve un rinforzo in {opp_rep_it}, "
            if opp_status_in == "NEED"
            else f"ti dà una mano in {opp_rep_it} mentre io copro {my_rep_art_it}, "
        )
        if opp_xi_delta > 0.0:
            benefit = f"a entrambi migliora l'undici titolare (a te circa +{opp_xi_delta:.2f} di media attesa a giornata)."
        else:
            benefit = "bilanciamo bene i reparti e ci conviene a entrambi sulla stagione."
        whatsapp_pitch = (
            f"Ciao! Ti propongo uno scambio 2x2 tra {my_team} e {opponent}: "
            f"io ti do {give_str} per {rec_str}. "
            f"{opp_hook.capitalize()}{benefit} Che ne pensi?"
        )
    else:
        out_p = give[0]
        in_p = receive[0]
        fm_hint = (
            f"sta girando benissimo finora ({out_p['FM']:.2f} FM) "
            if float(out_p["FM"]) >= float(in_p["FM"])
            else "si integra bene nella tua rosa "
        )
        whatsapp_pitch = (
            f"Ciao! Ti andrebbe di valutare uno scambio secco in {opp_rep_it}? "
            f"Ti propongo {out_p['nome']} per {in_p['nome']}: {out_p['nome']} {fm_hint}"
            f"e secondo me è uno scambio equilibrato per entrambi. Fammi sapere!"
        )

    return reason, whatsapp_pitch


def _evaluate_and_score_candidate(
    *,
    opponent: str,
    trade_type: str,
    give: list[dict[str, Any]],
    receive: list[dict[str, Any]],
    my_buckets: tuple[list[float], list[float], list[float], list[float]],
    opp_buckets: tuple[list[float], list[float], list[float], list[float]],
    base_my_xi: float,
    base_opp_xi: float,
    primary_upgrade_role: str,
    opp_upgrade_role: str,
    my_needs: Mapping[str, Mapping[str, Any]],
    opp_needs: Mapping[str, Mapping[str, Any]],
    only_win_win: bool,
    min_my_gain: float,
    max_opp_loss: float,
) -> dict[str, Any] | None:
    # Invarianza rigorosa del numero di giocatori per ruolo
    if Counter(p["ruolo"] for p in give) != Counter(p["ruolo"] for p in receive):
        return None

    out_mval = sum(float(p["market_val"]) for p in give)
    in_mval = sum(float(p["market_val"]) for p in receive)
    avg_mval = max(1.0, 0.5 * (in_mval + out_mval))
    rel_gap = abs(in_mval - out_mval) / avg_mval
    if rel_gap > _MAX_REL_VALUE_GAP:
        return None

    new_my_buckets = _swap_score_buckets(my_buckets, give, receive)
    new_opp_buckets = _swap_score_buckets(opp_buckets, receive, give)
    new_my_xi, new_my_mod = _fast_xi_from_buckets(new_my_buckets)
    new_opp_xi, new_opp_mod = _fast_xi_from_buckets(new_opp_buckets)

    my_xi_delta = round(new_my_xi - base_my_xi, 3)
    opp_xi_delta = round(new_opp_xi - base_opp_xi, 3)

    if my_xi_delta < float(min_my_gain):
        return None
    min_opp_allowed = 0.01 if only_win_win else -abs(float(max_opp_loss))
    if opp_xi_delta < min_opp_allowed:
        return None

    fairness_score = round(max(0.0, min(100.0, 100.0 - rel_gap * 280.0)), 1)
    my_pts = min(34.0, max(0.0, my_xi_delta * 30.0))
    if opp_xi_delta > 0.0:
        opp_pts = 28.0 + min(14.0, opp_xi_delta * 25.0)
    else:
        opp_pts = max(0.0, 18.0 + opp_xi_delta * 45.0)
    fair_pts = 0.20 * fairness_score

    fit_raw = 0.0
    if str(my_needs.get(primary_upgrade_role, {}).get("status")) == "NEED":
        fit_raw += 4.0
    if trade_type == "2v2" and str(my_needs.get(opp_upgrade_role, {}).get("status")) == "SURPLUS":
        fit_raw += 4.0
    if str(opp_needs.get(opp_upgrade_role, {}).get("status")) == "NEED":
        fit_raw += 4.0
    fit_pts = min(10.0, fit_raw)

    win_win_score = round(min(100.0, max(0.0, my_pts + opp_pts + fair_pts + fit_pts)), 1)
    if my_xi_delta > 0.0 and opp_xi_delta > 0.0:
        tag = "WIN-WIN"
    elif my_xi_delta > 0.0 and opp_xi_delta >= -0.15:
        tag = "UPGRADE XI"
    else:
        tag = "OPPORTUNITÀ"

    return {
        "opponent": opponent,
        "trade_type": trade_type,
        "tag": tag,
        "give": give,
        "receive": receive,
        "give_names": [str(p["nome"]) for p in give],
        "receive_names": [str(p["nome"]) for p in receive],
        "primary_upgrade_role": primary_upgrade_role,
        "opp_upgrade_role": opp_upgrade_role,
        "my_xi_before": round(base_my_xi, 3),
        "my_xi_after": round(new_my_xi, 3),
        "my_module_after": new_my_mod,
        "my_xi_delta": my_xi_delta,
        "opp_xi_before": round(base_opp_xi, 3),
        "opp_xi_after": round(new_opp_xi, 3),
        "opp_module_after": new_opp_mod,
        "opp_xi_delta": opp_xi_delta,
        "value_gap": round(in_mval - out_mval, 3),
        "fairness_score": fairness_score,
        "win_win_score": win_win_score,
        "reason": "",
        "whatsapp_pitch": "",
    }


def _player_public_dict(p: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "nome": str(p["nome"]),
        "ruolo": str(p["ruolo"]),
        "squadra": str(p["squadra"]),
        "xFM": round(float(p["xFM"]), 2),
        "FM": round(float(p["FM"]), 2),
        "Overall": round(float(p["Overall"]), 1),
        "PV": int(p["PV"]),
        "score": round(float(p["score"]), 3),
        "market_val": round(float(p["market_val"]), 3),
    }


def find_win_win_trades(
    rosters: dict[str, Any],
    my_team: str,
    master_df: pd.DataFrame,
    *,
    trade_mode: str = "all",
    target_role: str | None = None,
    opponent_filter: str | None = None,
    only_win_win: bool = False,
    min_my_gain: float = 0.05,
    max_opp_loss: float = 0.35,
    top_n: int = 12,
    excluded_out_players: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Scansiona la lega alla ricerca di scambi 2v2 incrociati e 1v1 win-win."""
    mode_norm = str(trade_mode or "all").strip().lower()
    if mode_norm not in _ALLOWED_TRADE_MODES:
        raise ValueError(f"trade_mode non valido: {trade_mode!r}. Valori ammessi: {_ALLOWED_TRADE_MODES}")

    role_norm: str | None = None
    if target_role is not None and str(target_role).strip():
        r_cand = str(target_role).strip().upper()
        if r_cand not in CLASSIC_ROLES:
            raise ValueError(f"target_role non valido: {target_role!r}. Valori ammessi: {CLASSIC_ROLES}")
        role_norm = r_cand

    league_needs = analyze_team_positional_needs(rosters, master_df)
    my_needs = league_needs.get(my_team, {})
    rose_map = _extract_rose_map(rosters)

    if my_team not in rose_map or len(rose_map) < 2:
        return {
            "my_needs": my_needs,
            "league_needs": league_needs,
            "proposals": [],
            "scanned_opponents": 0,
        }

    if opponent_filter is not None and str(opponent_filter).strip():
        opp_name = str(opponent_filter).strip()
        opponents = [opp_name] if (opp_name in rose_map and opp_name != my_team) else []
    else:
        opponents = sorted(t for t in rose_map.keys() if t != my_team)

    if not opponents:
        return {
            "my_needs": my_needs,
            "league_needs": league_needs,
            "proposals": [],
            "scanned_opponents": 0,
        }

    lookup = build_player_lookup(master_df)
    lower_lookup = {k.lower(): v for k, v in lookup.items()}
    excluded_low = {str(nm).strip().lower() for nm in (excluded_out_players or []) if str(nm).strip()}
    dataset_has_pv = bool(lookup) and any(bool(v.get("has_pv")) and int(v.get("PV", 0)) > 0 for v in lookup.values())

    def _build_team_data(
        t_name: str,
        apply_excluded: bool = False,
    ) -> tuple[
        dict[str, list[dict[str, Any]]],
        dict[str, list[dict[str, Any]]],
        tuple[list[float], list[float], list[float], list[float]],
        float,
    ]:
        by_role_all: dict[str, list[dict[str, Any]]] = {r: [] for r in CLASSIC_ROLES}
        by_role_trade: dict[str, list[dict[str, Any]]] = {r: [] for r in CLASSIC_ROLES}
        buckets: tuple[list[float], list[float], list[float], list[float]] = ([], [], [], [])
        seen_names: set[str] = set()

        for nm in rose_map.get(t_name, []):
            rec = _lookup_player_record(nm, lookup, lower_lookup)
            if rec is None:
                continue
            canon = str(rec["nome"])
            if canon.lower() in seen_names:
                continue
            seen_names.add(canon.lower())
            r = str(rec["ruolo"])
            if r not in by_role_all:
                continue
            p_dict = _player_public_dict(rec)
            # Evita che giocatori con PV == 0 o lungodegenti falsino l'XI base o vengano proposti come upgrade
            pv_val = int(rec.get("PV", 0))
            stop_val = int(rec.get("giornate_stop", 0))
            is_unplayed = dataset_has_pv and pv_val <= 0
            is_long_injured = stop_val >= 4
            if is_unplayed:
                p_dict["score"] = min(float(p_dict["score"]), 5.0)
            by_role_all[r].append(p_dict)
            buckets[_ROLE_TO_IDX[r]].append(float(p_dict["score"]))
            if not (apply_excluded and canon.lower() in excluded_low) and not is_unplayed and not is_long_injured:
                by_role_trade[r].append(p_dict)

        for r in CLASSIC_ROLES:
            by_role_all[r].sort(key=lambda x: (-x["score"], x["nome"]))
            by_role_trade[r].sort(key=lambda x: (-x["score"], x["nome"]))
        base_xi, _ = _fast_xi_from_buckets(buckets)
        return by_role_all, by_role_trade, buckets, base_xi

    _, my_trade_by_role, my_buckets, base_my_xi = _build_team_data(my_team, apply_excluded=True)

    candidates: list[dict[str, Any]] = []
    role_pairs = list(itertools.combinations(CLASSIC_ROLES, 2))
    limit_2v2_by_role = {"P": 3, "D": 5, "C": 5, "A": 5}
    limit_1v1_by_role = {"P": 4, "D": 6, "C": 6, "A": 6}

    for opp in opponents:
        _, opp_trade_by_role, opp_buckets, base_opp_xi = _build_team_data(opp, apply_excluded=False)
        opp_needs = league_needs.get(opp, {})

        # 1. Scambi 2v2 incrociati (ruoli diversi r1, r2)
        if mode_norm in ("all", "2v2"):
            for r1, r2 in role_pairs:
                lim1 = limit_2v2_by_role[r1]
                lim2 = limit_2v2_by_role[r2]
                my_r1 = my_trade_by_role[r1][:lim1]
                opp_r1 = opp_trade_by_role[r1][:lim1]
                my_r2 = my_trade_by_role[r2][:lim2]
                opp_r2 = opp_trade_by_role[r2][:lim2]
                if not (my_r1 and opp_r1 and my_r2 and opp_r2):
                    continue

                # Direzione A: cedo r1 migliore -> ricevo r2 migliore (upgrade mio in r2)
                if role_norm is None or role_norm == r2:
                    pairs_r1_give = [
                        (mp, op) for mp in my_r1 for op in opp_r1 if mp["score"] > op["score"] + 0.05
                    ]
                    pairs_r2_rec = [
                        (mp, op) for mp in my_r2 for op in opp_r2 if op["score"] > mp["score"] + 0.05
                    ]
                    # Limita combinazioni esplosive mantenendo le più promettenti
                    pairs_r1_give.sort(key=lambda pair: -(pair[0]["score"] - pair[1]["score"]))
                    pairs_r2_rec.sort(key=lambda pair: -(pair[1]["score"] - pair[0]["score"]))
                    for mp1, op1 in pairs_r1_give[:10]:
                        for mp2, op2 in pairs_r2_rec[:10]:
                            cand = _evaluate_and_score_candidate(
                                opponent=opp,
                                trade_type="2v2",
                                give=[mp1, mp2],
                                receive=[op1, op2],
                                my_buckets=my_buckets,
                                opp_buckets=opp_buckets,
                                base_my_xi=base_my_xi,
                                base_opp_xi=base_opp_xi,
                                primary_upgrade_role=r2,
                                opp_upgrade_role=r1,
                                my_needs=my_needs,
                                opp_needs=opp_needs,
                                only_win_win=only_win_win,
                                min_my_gain=min_my_gain,
                                max_opp_loss=max_opp_loss,
                            )
                            if cand is not None:
                                candidates.append(cand)

                # Direzione B: cedo r2 migliore -> ricevo r1 migliore (upgrade mio in r1)
                if role_norm is None or role_norm == r1:
                    pairs_r2_give = [
                        (mp, op) for mp in my_r2 for op in opp_r2 if mp["score"] > op["score"] + 0.05
                    ]
                    pairs_r1_rec = [
                        (mp, op) for mp in my_r1 for op in opp_r1 if op["score"] > mp["score"] + 0.05
                    ]
                    pairs_r2_give.sort(key=lambda pair: -(pair[0]["score"] - pair[1]["score"]))
                    pairs_r1_rec.sort(key=lambda pair: -(pair[1]["score"] - pair[0]["score"]))
                    for mp2, op2 in pairs_r2_give[:10]:
                        for mp1, op1 in pairs_r1_rec[:10]:
                            cand = _evaluate_and_score_candidate(
                                opponent=opp,
                                trade_type="2v2",
                                give=[mp1, mp2],
                                receive=[op1, op2],
                                my_buckets=my_buckets,
                                opp_buckets=opp_buckets,
                                base_my_xi=base_my_xi,
                                base_opp_xi=base_opp_xi,
                                primary_upgrade_role=r1,
                                opp_upgrade_role=r2,
                                my_needs=my_needs,
                                opp_needs=opp_needs,
                                only_win_win=only_win_win,
                                min_my_gain=min_my_gain,
                                max_opp_loss=max_opp_loss,
                            )
                            if cand is not None:
                                candidates.append(cand)

        # 2. Scambi 1v1 stesso ruolo (asimmetrie xFM vs FM)
        if mode_norm in ("all", "1v1"):
            roles_1v1 = (role_norm,) if role_norm is not None else CLASSIC_ROLES
            for r in roles_1v1:
                lim = limit_1v1_by_role[r]
                my_r = my_trade_by_role[r][:lim]
                opp_r = opp_trade_by_role[r][:lim]
                for mp in my_r:
                    for op in opp_r:
                        if op["score"] <= mp["score"] + 0.05:
                            continue
                        if mp["FM"] < op["FM"] - 0.35:
                            continue
                        cand = _evaluate_and_score_candidate(
                            opponent=opp,
                            trade_type="1v1",
                            give=[mp],
                            receive=[op],
                            my_buckets=my_buckets,
                            opp_buckets=opp_buckets,
                            base_my_xi=base_my_xi,
                            base_opp_xi=base_opp_xi,
                            primary_upgrade_role=r,
                            opp_upgrade_role=r,
                            my_needs=my_needs,
                            opp_needs=opp_needs,
                            only_win_win=only_win_win,
                            min_my_gain=min_my_gain,
                            max_opp_loss=max_opp_loss,
                        )
                        if cand is not None:
                            candidates.append(cand)

    # Ordinamento deterministico
    candidates.sort(
        key=lambda c: (
            -float(c["win_win_score"]),
            -(float(c["my_xi_delta"]) + float(c["opp_xi_delta"])),
            str(c["opponent"]),
            tuple(c["give_names"]),
            tuple(c["receive_names"]),
        )
    )

    # Deduplica per (avversario, giocatore chiave ricevuto) + cap 2 per (avversario, giocatore chiave ceduto)
    deduped: list[dict[str, Any]] = []
    seen_in: set[tuple[str, str]] = set()
    out_counts: Counter[tuple[str, str]] = Counter()
    limit_n = max(0, int(top_n))

    for cand in candidates:
        primary_in = next(
            (p["nome"] for p in cand["receive"] if p["ruolo"] == cand["primary_upgrade_role"]),
            cand["receive_names"][0],
        )
        primary_out = next(
            (p["nome"] for p in cand["give"] if p["ruolo"] == cand["opp_upgrade_role"]),
            cand["give_names"][0],
        )
        in_key = (str(cand["opponent"]), primary_in)
        out_key = (str(cand["opponent"]), primary_out)
        if in_key in seen_in:
            continue
        if out_counts[out_key] >= 2:
            continue
        seen_in.add(in_key)
        out_counts[out_key] += 1

        reason, pitch = _build_reason_and_pitch(
            my_team=my_team,
            opponent=str(cand["opponent"]),
            trade_type=str(cand["trade_type"]),
            give=cand["give"],
            receive=cand["receive"],
            my_xi_delta=float(cand["my_xi_delta"]),
            opp_xi_delta=float(cand["opp_xi_delta"]),
            primary_upgrade_role=str(cand["primary_upgrade_role"]),
            opp_upgrade_role=str(cand["opp_upgrade_role"]),
            my_needs=my_needs,
            opp_needs=league_needs.get(str(cand["opponent"]), {}),
        )
        cand["reason"] = reason
        cand["whatsapp_pitch"] = pitch
        deduped.append(cand)
        if len(deduped) >= limit_n:
            break

    return {
        "my_needs": my_needs,
        "league_needs": league_needs,
        "proposals": deduped,
        "scanned_opponents": len(opponents),
    }
