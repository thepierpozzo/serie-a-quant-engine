"""Ottimizzatore formazione weekend e valutazione forza reale di rosa (Classic)."""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm

from engine.ingestion import DATA_ROSTERS_DIR, DEFAULT_ROSTER_JSON_PATH
from engine.injuries import (
    format_injury_badge,
    is_definitely_unavailable,
    normalize_injury_status,
)
from engine.matchup import enrich_with_matchup
from engine.metrics import N_TOT, PRIOR_SIGMA_FM, PRIOR_SIGMA_MV, ROLE_ORDER
from engine.monte_carlo import (
    CAPTAIN_RULES,
    DEFAULT_CAPTAIN_RULE,
    DEFAULT_N_SIM,
    DEFAULT_SEED,
    SWITCH_MIN_DELTA_POINTS,
    compute_captain_bonus_matrix,
    recommend_best_switch,
    recommend_captain_and_vice,
    simulate_lineup_monte_carlo,
)

VALID_STRATEGIES: tuple[str, ...] = ("balanced", "safe", "upside")

VALID_MODULES: dict[str, tuple[int, int, int, int]] = {
    "3-4-3": (1, 3, 4, 3),
    "3-5-2": (1, 3, 5, 2),
    "4-3-3": (1, 4, 3, 3),
    "4-4-2": (1, 4, 4, 2),
    "4-5-1": (1, 4, 5, 1),
    "5-3-2": (1, 5, 3, 2),
    "5-4-1": (1, 5, 4, 1),
}

MODIFICATORE_SIGMA: float = 0.35
RISK_P_VOTO_THRESHOLD: float = 0.70
MIN_AVAILABLE_P_VOTO: float = 0.01
RESERVE_WEIGHT: float = 0.15
ROLE_SUB_BASELINE: tuple[float, float, float, float] = (4.50, 5.50, 5.50, 5.50)
_SQRT2: float = math.sqrt(2.0)


def _is_player_unavailable(player: dict[str, Any]) -> bool:
    """Restituisce True se il giocatore è indisponibile (infortunato certo, squalificato o p_voto <= 0.01)."""
    if bool(player.get("is_injured", False)):
        return True
    if is_definitely_unavailable(player.get("stato_infermeria"), player.get("giornate_stop", 0)):
        return True
    return float(player.get("p_voto", 0.0)) <= MIN_AVAILABLE_P_VOTO


def _bench_sort_key(
    player: dict[str, Any],
    score_key: str,
    prob_key: str,
) -> tuple[int, float, float, float]:
    """Ordina prima i panchinari disponibili per contributo atteso, poi gli indisponibili in coda."""
    avail_flag = 0 if _is_player_unavailable(player) else 1
    p_val = float(player[prob_key])
    sc_val = float(player[score_key])
    return (avail_flag, p_val * sc_val, p_val, sc_val)


def _count_unavailable_starters(lineup_dict: dict[str, Any]) -> int:
    """Conta quanti titolari nella formazione sono indisponibili."""
    return sum(1 for t in lineup_dict.get("titolari", []) if _is_player_unavailable(t))


def list_roster_files(rosters_dir: Path | str = DATA_ROSTERS_DIR) -> list[Path]:
    """Restituisce l'elenco ordinato dei file JSON di lega in `data/rosters/` (esclude file di servizio)."""
    dir_path = Path(rosters_dir)
    if not dir_path.exists():
        return []
    excluded = {"watchlists.json", "live_auction_state.json", "user_profile.json"}
    return sorted(
        f
        for f in dir_path.glob("*.json")
        if not f.name.startswith(".")
        and f.name.lower() not in excluded
        and not f.name.lower().startswith("auction_state_")
    )


def load_roster_file(path: Path | str = DEFAULT_ROSTER_JSON_PATH) -> dict[str, Any]:
    """Carica un file lega JSON da `data/rosters/*.json`."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"File rosa non trovato: {file_path}")
    data = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "rose" not in data:
        raise ValueError(f"Formato file rosa non valido: {file_path}")
    return data


def save_roster_file(
    payload: dict[str, Any],
    path: Path | str = DEFAULT_ROSTER_JSON_PATH,
) -> Path:
    """Salva un file lega JSON in `data/rosters/`."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return file_path


def extract_team_player_names(
    roster_data: dict[str, Any],
    team_name: str | None = None,
) -> list[str]:
    """Estrae i nomi dei giocatori di una squadra da un payload lega JSON.

    Supporta sia liste di dizionari (`[{"nome": "..."}]`) sia liste di stringhe.
    """
    rose = roster_data.get("rose", {})
    target = team_name or roster_data.get("squadra_utente")
    if not target or target not in rose:
        raise KeyError(f"Squadra '{target}' non trovata nelle rose della lega.")

    raw_players = rose[target]
    names: list[str] = []
    for item in raw_players:
        if isinstance(item, dict):
            nome = str(item.get("nome", "")).strip()
        else:
            nome = str(item).strip()
        if nome:
            names.append(nome)
    return names


def compute_defense_modifier_bonus(
    gk_xmv: float,
    def_xmvs: Sequence[float],
    sigma: float = MODIFICATORE_SIGMA,
) -> tuple[float, float | None]:
    """Stima il bonus atteso del Modificatore Difesa Classic tramite `scipy.stats.norm`.

    Richiede almeno 4 difensori titolari; calcola la media di portiere + 3 migliori
    difensori e integra le soglie `+1` (>= 6.0), `+3` (>= 6.5), `+6` (>= 7.0).

    Returns:
        (bonus_atteso, media_modificatore) — `(0.0, None)` se meno di 4 difensori.
    """
    if len(def_xmvs) < 4:
        return 0.0, None

    top3_def = sorted((float(v) for v in def_xmvs), reverse=True)[:3]
    mu = (float(gk_xmv) + sum(top3_def)) / 4.0

    if sigma <= 0.0:
        if mu >= 7.0:
            return 6.0, mu
        if mu >= 6.5:
            return 3.0, mu
        if mu >= 6.0:
            return 1.0, mu
        return 0.0, mu

    p_60 = float(norm.sf(6.0, loc=mu, scale=sigma))
    p_65 = float(norm.sf(6.5, loc=mu, scale=sigma))
    p_70 = float(norm.sf(7.0, loc=mu, scale=sigma))
    # 1*(p60-p65) + 3*(p65-p70) + 6*p70 == 1*p60 + 2*p65 + 3*p70
    bonus = 1.0 * p_60 + 2.0 * p_65 + 3.0 * p_70
    return float(bonus), float(mu)


def _defense_modifier_fast(gk_xmv: float, def_xmvs: Sequence[float], sigma: float = MODIFICATORE_SIGMA) -> float:
    """Versione rapida equivalente (via `math.erfc`) per la ricerca intensiva negli scambi."""
    if len(def_xmvs) < 4:
        return 0.0
    # Trova i 3 migliori xMV senza allocazioni pesanti
    top3 = sorted(def_xmvs, reverse=True)[:3]
    mu = (gk_xmv + top3[0] + top3[1] + top3[2]) * 0.25
    inv_denom = 1.0 / (sigma * _SQRT2)
    p_60 = 0.5 * math.erfc((6.0 - mu) * inv_denom)
    p_65 = 0.5 * math.erfc((6.5 - mu) * inv_denom)
    p_70 = 0.5 * math.erfc((7.0 - mu) * inv_denom)
    return 1.0 * p_60 + 2.0 * p_65 + 3.0 * p_70


def _resolve_roster_df(
    player_names: Sequence[str],
    listone_df: pd.DataFrame,
) -> pd.DataFrame:
    """Incrocia una lista di nomi giocatore con il listone (match esatto o case-insensitive)."""
    if not player_names or listone_df.empty:
        return listone_df.iloc[0:0].copy()

    exact_idx: dict[str, int] = {}
    lower_idx: dict[str, int] = {}
    for pos, nome in enumerate(listone_df["Nome"].astype(str)):
        key = nome.strip()
        if key not in exact_idx:
            exact_idx[key] = pos
        lkey = key.lower()
        if lkey not in lower_idx:
            lower_idx[lkey] = pos

    matched_positions: list[int] = []
    seen_positions: set[int] = set()
    for raw_name in player_names:
        key = str(raw_name).strip()
        pos = exact_idx.get(key)
        if pos is None:
            pos = lower_idx.get(key.lower())
        if pos is not None and pos not in seen_positions:
            matched_positions.append(pos)
            seen_positions.add(pos)

    return listone_df.iloc[matched_positions].copy().reset_index(drop=True)


def _compute_role_contributions(
    starters: list[dict[str, Any]],
    bench: list[dict[str, Any]],
    score_key: str,
    prob_key: str,
) -> tuple[list[float], list[str | None], list[float]]:
    """Calcola il contributo atteso di ogni titolare assegnando coperture distinte dalla panchina.

    I titolari con `p_voto < 1.0` sono ordinati per rischio crescente di assenza (`p_voto`
    crescente) e ricevono in ordine i panchinari disponibili distinti (`bench[0]`, `bench[1]`, ...)
    così nessuno stesso panchinaro può essere contato due volte per due titolari diversi.
    """
    avail_bench = [
        b
        for b in bench
        if (not _is_player_unavailable(b)) and float(b[prob_key]) > MIN_AVAILABLE_P_VOTO
    ]
    n_st = len(starters)
    contribs = [0.0] * n_st
    cover_names: list[str | None] = [None] * n_st
    cover_probs = [0.0] * n_st

    # Indici dei titolari ordinati per p_voto crescente (chi rischia di più assorbe il 1° cambio)
    risk_order = sorted(range(n_st), key=lambda idx: starters[idx][prob_key])
    bench_cursor = 0
    for idx in risk_order:
        s = starters[idx]
        p = s[prob_key]
        if p >= 1.0 - 1e-9:
            contribs[idx] = s[score_key]
            if avail_bench:
                cover_names[idx] = avail_bench[0]["nome"]
                cover_probs[idx] = avail_bench[0][prob_key]
        else:
            if bench_cursor < len(avail_bench):
                sub = avail_bench[bench_cursor]
                b_cov = sub[prob_key] * sub[score_key]
                cover_names[idx] = sub["nome"]
                cover_probs[idx] = sub[prob_key]
                bench_cursor += 1
            else:
                b_cov = 0.0
            contribs[idx] = p * s[score_key] + (1.0 - p) * b_cov

    return contribs, cover_names, cover_probs


def _starter_selection_score(
    starter: dict[str, Any],
    contrib: float,
    strategy: str,
    cover_p_voto: float = 0.0,
) -> float:
    """Calcola lo score di selezione per un titolare secondo la strategia scelta."""
    penalty = -100.0 if _is_player_unavailable(starter) else 0.0
    if strategy == "safe":
        uncovered_risk = (1.0 - float(starter["p_voto"])) * (1.0 - float(cover_p_voto))
        return penalty + contrib - 0.30 * float(starter["sigma_FM"]) - 1.20 * uncovered_risk
    if strategy == "upside":
        return penalty + contrib + 0.30 * float(starter["sigma_FM"]) * float(starter["p_voto"])
    return penalty + contrib


def _player_sort_key(
    player: dict[str, Any],
    score_key: str,
    prob_key: str,
    strategy: str,
    role_bench_cover: float = 0.0,
) -> tuple[float, float, float]:
    base = float(player[prob_key]) * float(player[score_key])
    if strategy == "safe":
        uncovered = (1.0 - float(player[prob_key])) * (1.0 - float(role_bench_cover))
        primary = base - 0.30 * float(player["sigma_FM"]) - 1.20 * uncovered
    elif strategy == "upside":
        primary = base + 0.30 * float(player["sigma_FM"]) * float(player[prob_key])
    else:
        primary = base
    if _is_player_unavailable(player):
        primary -= 100.0
    return (primary, float(player[prob_key]), float(player[score_key]))


def _select_best_role_split(
    players: list[dict[str, Any]],
    k: int,
    score_key: str,
    prob_key: str,
    strategy: str = "balanced",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float, list[float], list[str | None], list[float]]:
    """Sceglie `k` titolari e ordina la panchina per un ruolo (senza modificatore).

    Esclude rigorosamente i giocatori indisponibili dai candidati titolari; li usa solo
    come ultima risorsa se non ci sono abbastanza giocatori disponibili nel ruolo.
    """
    available = [p for p in players if not _is_player_unavailable(p)]
    unavailable = [p for p in players if _is_player_unavailable(p)]
    unav_sorted = sorted(
        unavailable,
        key=lambda p: (float(p[prob_key]), float(p[score_key]), float(p.get("Overall", 0.0))),
        reverse=True,
    )

    if len(available) < k:
        avail_ordered = sorted(
            available,
            key=lambda p: _player_sort_key(p, score_key, prob_key, strategy, role_bench_cover=0.0),
            reverse=True,
        )
        needed = k - len(avail_ordered)
        starters = avail_ordered + unav_sorted[:needed]
        bench = unav_sorted[needed:]
        contribs, cov_names, cov_probs = _compute_role_contributions(
            starters, bench, score_key, prob_key
        )
        return starters, bench, float(sum(contribs)), contribs, cov_names, cov_probs

    p_sorted = sorted((float(p[prob_key]) for p in available), reverse=True)
    role_bench_cover = p_sorted[k] if len(p_sorted) > k else 0.0

    ordered = sorted(
        available,
        key=lambda p: _player_sort_key(p, score_key, prob_key, strategy, role_bench_cover=role_bench_cover),
        reverse=True,
    )
    starters = ordered[:k]
    avail_bench = ordered[k:]

    # Per piccoli gruppi (<= 10), verifica anche combinazioni sul solo pool disponibile
    if len(ordered) <= 10 and k < len(ordered):
        best_val = -1e18
        best_split: tuple[
            list[dict[str, Any]],
            list[dict[str, Any]],
            list[float],
            list[str | None],
            list[float],
        ] | None = None
        for comb in itertools.combinations(range(len(ordered)), k):
            comb_set = set(comb)
            cand_starters = [ordered[i] for i in comb]
            cand_avail_bench = [ordered[i] for i in range(len(ordered)) if i not in comb_set]
            cand_avail_bench.sort(
                key=lambda p: _bench_sort_key(p, score_key, prob_key),
                reverse=True,
            )
            cand_bench = cand_avail_bench + unav_sorted
            contribs, cov_names, cov_probs = _compute_role_contributions(
                cand_starters, cand_bench, score_key, prob_key
            )
            tie_break = 1e-5 * sum(s[prob_key] for s in cand_starters)
            obj = sum(
                _starter_selection_score(s, c, strategy, cover_p_voto=cp)
                for s, c, cp in zip(cand_starters, contribs, cov_probs)
            ) + tie_break
            if obj > best_val:
                best_val = obj
                best_split = (cand_starters, cand_bench, contribs, cov_names, cov_probs)
        if best_split is not None:
            starters, bench, contribs, cov_names, cov_probs = best_split
            return starters, bench, float(sum(contribs)), contribs, cov_names, cov_probs

    avail_bench.sort(
        key=lambda p: _bench_sort_key(p, score_key, prob_key),
        reverse=True,
    )
    bench = avail_bench + unav_sorted
    contribs, cov_names, cov_probs = _compute_role_contributions(
        starters, bench, score_key, prob_key
    )
    return starters, bench, float(sum(contribs)), contribs, cov_names, cov_probs


def _build_module_lineup(
    mod_name: str,
    counts: tuple[int, int, int, int],
    by_role: dict[str, list[dict[str, Any]]],
    modificatore_difesa: bool,
    selection_strategy: str,
    output_strategy: str,
) -> dict[str, Any]:
    """Costruisce la migliore formazione per un singolo modulo secondo `selection_strategy`."""
    n_p, n_d, n_c, n_a = counts

    c_starters, c_bench, c_score, c_contribs, c_cov_n, c_cov_p = _select_best_role_split(
        by_role["C"], n_c, score_key="xFM_match", prob_key="p_voto", strategy=selection_strategy
    )
    a_starters, a_bench, a_score, a_contribs, a_cov_n, a_cov_p = _select_best_role_split(
        by_role["A"], n_a, score_key="xFM_match", prob_key="p_voto", strategy=selection_strategy
    )

    use_mod = modificatore_difesa and n_d >= 4
    if not use_mod:
        p_starters, p_bench, p_score, p_contribs, p_cov_n, p_cov_p = _select_best_role_split(
            by_role["P"], n_p, score_key="xFM_match", prob_key="p_voto", strategy=selection_strategy
        )
        d_starters, d_bench, d_score, d_contribs, d_cov_n, d_cov_p = _select_best_role_split(
            by_role["D"], n_d, score_key="xFM_match", prob_key="p_voto", strategy=selection_strategy
        )
        mod_bonus, mod_avg = 0.0, None
    else:
        p_all = by_role["P"]
        p_avail = [x for x in p_all if not _is_player_unavailable(x)]
        p_unav = sorted(
            [x for x in p_all if _is_player_unavailable(x)],
            key=lambda x: (float(x["p_voto"]), float(x["xFM_match"]), float(x.get("Overall", 0.0))),
            reverse=True,
        )
        d_all = by_role["D"]
        d_avail = [x for x in d_all if not _is_player_unavailable(x)]
        d_unav = sorted(
            [x for x in d_all if _is_player_unavailable(x)],
            key=lambda x: (float(x["p_voto"]), float(x["xFM_match"]), float(x.get("Overall", 0.0))),
            reverse=True,
        )

        if len(p_avail) >= n_p:
            p_probs_sorted = sorted((float(x["p_voto"]) for x in p_avail), reverse=True)
            p_cov_est = p_probs_sorted[n_p] if len(p_probs_sorted) > n_p else 0.0
            p_ordered = sorted(
                p_avail,
                key=lambda x: (_player_sort_key(x, "xFM_match", "p_voto", selection_strategy, role_bench_cover=p_cov_est), x["xMV"]),
                reverse=True,
            )[:5]
            p_ord_ids = {id(x) for x in p_ordered}
            p_extra_bench = [x for x in p_avail if id(x) not in p_ord_ids] + p_unav
        else:
            p_ordered = p_unav[:n_p]
            p_extra_bench = p_unav[n_p:]

        best_pd_total = -1e18
        best_pd_state: tuple[Any, ...] | None = None
        d_candidates: list[tuple[Any, ...]] = []

        if len(d_avail) >= n_d:
            d_probs_sorted = sorted((float(x["p_voto"]) for x in d_avail), reverse=True)
            d_cov_est = d_probs_sorted[n_d] if len(d_probs_sorted) > n_d else 0.0
            d_ordered = sorted(
                d_avail,
                key=lambda x: (_player_sort_key(x, "xFM_match", "p_voto", selection_strategy, role_bench_cover=d_cov_est), x["xMV"]),
                reverse=True,
            )[:10]
            d_ord_ids = {id(x) for x in d_ordered}
            d_extra_bench = [x for x in d_avail if id(x) not in d_ord_ids] + d_unav

            for d_comb in itertools.combinations(range(len(d_ordered)), n_d):
                d_set = set(d_comb)
                d_st = [d_ordered[i] for i in d_comb]
                d_bn = [d_ordered[i] for i in range(len(d_ordered)) if i not in d_set] + list(d_extra_bench)
                d_bn.sort(key=lambda x: _bench_sort_key(x, "xFM_match", "p_voto"), reverse=True)
                d_c, d_cn, d_cp = _compute_role_contributions(d_st, d_bn, "xFM_match", "p_voto")
                d_obj = sum(
                    _starter_selection_score(s, c, selection_strategy, cover_p_voto=cp)
                    for s, c, cp in zip(d_st, d_c, d_cp)
                )
                d_xmvs = [s["xMV"] for s in d_st]
                d_candidates.append((d_st, d_bn, d_c, d_cn, d_cp, sum(d_c), d_obj, d_xmvs))
        else:
            d_avail_ord = sorted(
                d_avail,
                key=lambda x: (_player_sort_key(x, "xFM_match", "p_voto", selection_strategy, role_bench_cover=0.0), x["xMV"]),
                reverse=True,
            )
            needed_d = n_d - len(d_avail_ord)
            d_st = d_avail_ord + d_unav[:needed_d]
            d_bn = list(d_unav[needed_d:])
            d_bn.sort(key=lambda x: _bench_sort_key(x, "xFM_match", "p_voto"), reverse=True)
            d_c, d_cn, d_cp = _compute_role_contributions(d_st, d_bn, "xFM_match", "p_voto")
            d_obj = sum(
                _starter_selection_score(s, c, selection_strategy, cover_p_voto=cp)
                for s, c, cp in zip(d_st, d_c, d_cp)
            )
            d_xmvs = [s["xMV"] for s in d_st]
            d_candidates.append((d_st, d_bn, d_c, d_cn, d_cp, sum(d_c), d_obj, d_xmvs))

        for p_idx in range(len(p_ordered)):
            p_st = [p_ordered[p_idx]]
            p_bn = [p_ordered[j] for j in range(len(p_ordered)) if j != p_idx] + list(p_extra_bench)
            p_bn.sort(key=lambda x: _bench_sort_key(x, "xFM_match", "p_voto"), reverse=True)
            p_c, p_cn, p_cp = _compute_role_contributions(p_st, p_bn, "xFM_match", "p_voto")
            p_sc = p_c[0]
            p_obj = _starter_selection_score(p_st[0], p_sc, selection_strategy, cover_p_voto=p_cp[0])
            gk_xmv = p_st[0]["xMV"]
            gk_avail = not _is_player_unavailable(p_st[0])

            for d_st, d_bn, d_c, d_cn, d_cp, d_sc, d_obj, d_xmvs in d_candidates:
                avail_d_count = sum(1 for s in d_st if not _is_player_unavailable(s))
                if gk_avail and avail_d_count >= 4:
                    bonus, avg_mod = compute_defense_modifier_bonus(gk_xmv, d_xmvs)
                else:
                    bonus, avg_mod = 0.0, None
                tie_b = 1e-5 * (p_st[0]["p_voto"] + sum(s["p_voto"] for s in d_st))
                tot_pd = p_obj + d_obj + bonus + tie_b
                if tot_pd > best_pd_total:
                    best_pd_total = tot_pd
                    best_pd_state = (
                        p_st, p_bn, p_sc, p_c, p_cn, p_cp,
                        d_st, d_bn, d_sc, d_c, d_cn, d_cp,
                        bonus, avg_mod,
                    )

        assert best_pd_state is not None
        (
            p_starters, p_bench, p_score, p_contribs, p_cov_n, p_cov_p,
            d_starters, d_bench, d_score, d_contribs, d_cov_n, d_cov_p,
            mod_bonus, mod_avg,
        ) = best_pd_state

    base_score = p_score + d_score + c_score + a_score
    total_score = base_score + mod_bonus

    role_bundles = [
        ("P", p_starters, p_bench, p_contribs, p_cov_n, p_cov_p),
        ("D", d_starters, d_bench, d_contribs, d_cov_n, d_cov_p),
        ("C", c_starters, c_bench, c_contribs, c_cov_n, c_cov_p),
        ("A", a_starters, a_bench, a_contribs, a_cov_n, a_cov_p),
    ]

    titolari_list: list[dict[str, Any]] = []
    panchina_by_role: dict[str, list[dict[str, Any]]] = {}
    alerts: list[dict[str, Any]] = []

    for role, st_list, bn_list, c_list, cov_n_list, cov_p_list in role_bundles:
        panchina_by_role[role] = [
            {
                "nome": b["nome"],
                "ruolo": role,
                "squadra": b["squadra"],
                "avversario": b["avversario"],
                "xFM_match": round(b["xFM_match"], 3),
                "xMV": round(b["xMV"], 3),
                "p_voto": round(b["p_voto"], 3),
                "p_start": round(b["p_start"], 3),
                "sigma_FM": round(b["sigma_FM"], 3),
                "sigma_MV": round(b["sigma_MV"], 3),
                "moltiplicatore_auto": round(b["moltiplicatore_auto"], 3),
                "moltiplicatore_matchup": round(b["moltiplicatore_matchup"], 3),
                "stato_infermeria": b["stato_infermeria"],
                "giornate_stop": b["giornate_stop"],
                "infermeria_badge": b["infermeria_badge"],
            }
            for b in bn_list
        ]
        for s, contrib, sub_name, sub_pvoto in zip(st_list, c_list, cov_n_list, cov_p_list):
            entry = {
                "nome": s["nome"],
                "ruolo": role,
                "squadra": s["squadra"],
                "avversario": s["avversario"],
                "xFM_match": round(s["xFM_match"], 3),
                "xMV": round(s["xMV"], 3),
                "p_voto": round(s["p_voto"], 3),
                "p_start": round(s["p_start"], 3),
                "sigma_FM": round(s["sigma_FM"], 3),
                "sigma_MV": round(s["sigma_MV"], 3),
                "moltiplicatore_auto": round(s["moltiplicatore_auto"], 3),
                "moltiplicatore_matchup": round(s["moltiplicatore_matchup"], 3),
                "stato_infermeria": s["stato_infermeria"],
                "giornate_stop": s["giornate_stop"],
                "infermeria_badge": s["infermeria_badge"],
                "contributo_atteso": round(contrib, 3),
                "primo_panchinaro": sub_name,
            }
            titolari_list.append(entry)
            if s["p_voto"] < RISK_P_VOTO_THRESHOLD:
                alerts.append(
                    {
                        "nome": s["nome"],
                        "ruolo": role,
                        "squadra": s["squadra"],
                        "p_voto": round(s["p_voto"], 3),
                        "copertura_panchina": sub_name,
                        "p_voto_panchina": round(sub_pvoto, 3),
                    }
                )

    panchina_ordinata: list[dict[str, Any]] = []
    for role in ROLE_ORDER:
        panchina_ordinata.extend(panchina_by_role[role])

    return {
        "modulo": mod_name,
        "titolari": titolari_list,
        "panchina": panchina_by_role,
        "panchina_ordinata": panchina_ordinata,
        "punteggio_atteso": round(total_score, 3),
        "punteggio_base": round(base_score, 3),
        "bonus_modificatore": round(mod_bonus, 3),
        "media_modificatore": round(mod_avg, 3) if mod_avg is not None else None,
        "alert_rischio": alerts,
        "strategy": output_strategy,
    }


def optimize_weekend_lineup(
    player_names: Sequence[str],
    listone_df: pd.DataFrame,
    modificatore_difesa: bool = True,
    calendario_df: pd.DataFrame | None = None,
    probabili_override: dict[str, float] | None = None,
    p_start_override: dict[str, float] | None = None,
    multiplier_override: dict[str, float | str | None] | None = None,
    current_g: int | None = None,
    strategy: str = "balanced",
    run_monte_carlo: bool = False,
    n_sim: int = DEFAULT_N_SIM,
    seed: int = DEFAULT_SEED,
    use_captain: bool = False,
    captain_name: str | None = None,
    vice_captain_name: str | None = None,
    captain_rule: str = DEFAULT_CAPTAIN_RULE,
    use_switch: bool = False,
    switch_pair: tuple[str, str] | None = None,
) -> dict[str, Any]:
    """Calcola la miglior formazione weekend Classic su tutti i 7 moduli validi.

    Supporta le strategie `"balanced"` (media), `"safe"` (pavimento / `prob_66`) e
    `"upside"` (soffitto / `prob_72`–`prob_78`) con simulazione Monte Carlo vettorizzata,
    più supporto opzionale a Capitano/Vicecapitano (`use_captain`) e Switch (`use_switch`).
    """
    strategy_clean = str(strategy).strip().lower()
    if strategy_clean not in VALID_STRATEGIES:
        raise ValueError(f"Strategia non valida: {strategy!r}. Valori ammessi: {VALID_STRATEGIES}")

    needs_matchup = (
        "xFM_match" not in listone_df.columns
        or "p_voto" not in listone_df.columns
        or calendario_df is not None
        or probabili_override is not None
        or p_start_override is not None
        or multiplier_override is not None
    )
    enriched = (
        enrich_with_matchup(
            listone_df,
            calendario_df=calendario_df,
            probabili_override=probabili_override,
            p_start_override=p_start_override,
            multiplier_override=multiplier_override,
            current_g=current_g,
        )
        if needs_matchup
        else listone_df
    )

    roster_df = _resolve_roster_df(player_names, enriched)
    if roster_df.empty:
        raise ValueError("Nessun giocatore della rosa trovato nel listone.")

    by_role: dict[str, list[dict[str, Any]]] = {r: [] for r in ROLE_ORDER}
    forced_zero_names: set[str] = set()
    for row in roster_df.to_dict(orient="records"):
        role = str(row["R"]).strip().upper()
        if role not in by_role:
            continue
        raw_sfm = row.get("sigma_FM")
        raw_smv = row.get("sigma_MV")
        sigma_fm = (
            float(raw_sfm)
            if raw_sfm is not None and pd.notna(raw_sfm) and np.isfinite(float(raw_sfm))
            else PRIOR_SIGMA_FM.get(role, 1.35)
        )
        sigma_mv = (
            float(raw_smv)
            if raw_smv is not None and pd.notna(raw_smv) and np.isfinite(float(raw_smv))
            else PRIOR_SIGMA_MV.get(role, 0.55)
        )
        stato_i = normalize_injury_status(row.get("stato_infermeria"))
        raw_stop = row.get("giornate_stop", 0)
        stop_i = (
            max(0, int(round(float(raw_stop))))
            if raw_stop is not None and pd.notna(raw_stop)
            else 0
        )
        badge_i = str(row.get("infermeria_badge") or format_injury_badge(stato_i, stop_i))
        raw_inj = row.get("is_injured", False)
        is_inj_flag = bool(raw_inj) if pd.notna(raw_inj) else False
        nome_clean = str(row["Nome"]).strip()

        if is_inj_flag or is_definitely_unavailable(stato_i, stop_i):
            p_voto_val = 0.0
            p_start_val = 0.0
            forced_zero_names.add(nome_clean)
        else:
            p_voto_val = float(row.get("p_voto", 0.0))
            raw_ps = row.get("p_start", row.get("p_start_auto"))
            p_start_val = (
                float(np.clip(min(float(raw_ps), p_voto_val), 0.0, 1.0))
                if raw_ps is not None and pd.notna(raw_ps) and np.isfinite(float(raw_ps))
                else min(p_voto_val, p_voto_val * (0.85 if p_voto_val >= 0.75 else 0.65))
            )

        by_role[role].append(
            {
                "nome": nome_clean,
                "ruolo": role,
                "squadra": str(row.get("Squadra", "")).strip(),
                "avversario": str(row.get("avversario", row.get("Avversario", "—"))).strip() or "—",
                "xFM": float(row.get("xFM", 0.0)),
                "xFM_match": float(row.get("xFM_match", row.get("xFM", 0.0))),
                "xMV": float(row.get("xMV", 6.0)),
                "p_voto": p_voto_val,
                "p_start": p_start_val,
                "moltiplicatore_auto": float(row.get("moltiplicatore_auto", row.get("moltiplicatore_matchup", 1.0))),
                "moltiplicatore_matchup": float(row.get("moltiplicatore_matchup", 1.0)),
                "sigma_FM": max(0.0, sigma_fm),
                "sigma_MV": max(0.0, sigma_mv),
                "Forma": float(row.get("Forma", 50.0)),
                "Overall": float(row.get("Overall", 60.0)),
                "stato_infermeria": stato_i,
                "giornate_stop": stop_i,
                "infermeria_badge": badge_i,
                "is_injured": is_inj_flag,
            }
        )

    if forced_zero_names:
        zero_mask = roster_df["Nome"].astype(str).str.strip().isin(forced_zero_names)
        for col_z in ("p_voto", "p_start"):
            if col_z in roster_df.columns:
                roster_df.loc[zero_mask, col_z] = 0.0

    evaluated_modules: list[dict[str, Any]] = []
    should_run_mc = bool(run_monte_carlo) or strategy_clean in ("safe", "upside")

    for mod_name, counts in VALID_MODULES.items():
        n_p, n_d, n_c, n_a = counts
        if (
            len(by_role["P"]) < n_p
            or len(by_role["D"]) < n_d
            or len(by_role["C"]) < n_c
            or len(by_role["A"]) < n_a
        ):
            continue

        if strategy_clean == "safe":
            # Confronta via Monte Carlo la variante low-variance/low-risk e la formazione balanced
            # garantendo matematicamente prob_66(safe) >= prob_66(balanced) a parità di seed.
            cand_safe = _build_module_lineup(
                mod_name, counts, by_role, modificatore_difesa,
                selection_strategy="safe", output_strategy="safe",
            )
            cand_bal = _build_module_lineup(
                mod_name, counts, by_role, modificatore_difesa,
                selection_strategy="balanced", output_strategy="safe",
            )
            cand_safe["monte_carlo"] = simulate_lineup_monte_carlo(
                lineup_dict=cand_safe,
                roster_df=roster_df,
                modificatore_difesa=modificatore_difesa,
                n_sim=n_sim,
                seed=seed,
            )
            safe_names = {t["nome"] for t in cand_safe["titolari"]}
            bal_names = {t["nome"] for t in cand_bal["titolari"]}
            if safe_names != bal_names:
                cand_bal["monte_carlo"] = simulate_lineup_monte_carlo(
                    lineup_dict=cand_bal,
                    roster_df=roster_df,
                    modificatore_difesa=modificatore_difesa,
                    n_sim=n_sim,
                    seed=seed,
                )
                key_safe = (
                    -_count_unavailable_starters(cand_safe),
                    cand_safe["monte_carlo"]["prob_66"],
                    cand_safe["monte_carlo"]["p10"],
                    -cand_safe["monte_carlo"]["std"],
                )
                key_bal = (
                    -_count_unavailable_starters(cand_bal),
                    cand_bal["monte_carlo"]["prob_66"],
                    cand_bal["monte_carlo"]["p10"],
                    -cand_bal["monte_carlo"]["std"],
                )
                chosen = cand_safe if key_safe >= key_bal else cand_bal
            else:
                chosen = cand_safe
            evaluated_modules.append(chosen)
        else:
            mod_res = _build_module_lineup(
                mod_name, counts, by_role, modificatore_difesa,
                selection_strategy=strategy_clean, output_strategy=strategy_clean,
            )
            if should_run_mc:
                mod_res["monte_carlo"] = simulate_lineup_monte_carlo(
                    lineup_dict=mod_res,
                    roster_df=roster_df,
                    modificatore_difesa=modificatore_difesa,
                    n_sim=n_sim,
                    seed=seed,
                )
            evaluated_modules.append(mod_res)

    if not evaluated_modules:
        raise ValueError("La rosa non dispone di abbastanza giocatori per alcun modulo Classic valido.")

    if strategy_clean == "safe":
        evaluated_modules.sort(
            key=lambda m: (
                -_count_unavailable_starters(m),
                m["monte_carlo"]["prob_66"],
                m["monte_carlo"]["p10"],
                m["punteggio_atteso"],
            ),
            reverse=True,
        )
    elif strategy_clean == "upside":
        evaluated_modules.sort(
            key=lambda m: (
                -_count_unavailable_starters(m),
                0.45 * m["monte_carlo"]["prob_72"] + 0.55 * m["monte_carlo"]["prob_78"],
                m["monte_carlo"]["p90"],
                m["punteggio_atteso"],
            ),
            reverse=True,
        )
    else:
        evaluated_modules.sort(
            key=lambda m: (-_count_unavailable_starters(m), m["punteggio_atteso"]),
            reverse=True,
        )

    best = evaluated_modules[0]
    classifica: list[dict[str, Any]] = []
    for m in evaluated_modules:
        row_c: dict[str, Any] = {
            "modulo": m["modulo"],
            "punteggio_atteso": m["punteggio_atteso"],
            "punteggio_base": m["punteggio_base"],
            "bonus_modificatore": m["bonus_modificatore"],
            "media_modificatore": m["media_modificatore"],
        }
        if "monte_carlo" in m:
            mc = m["monte_carlo"]
            row_c.update(
                {
                    "mc_mean": mc["mean"],
                    "mc_std": mc["std"],
                    "p10": mc["p10"],
                    "p90": mc["p90"],
                    "prob_66": mc["prob_66"],
                    "prob_72": mc["prob_72"],
                    "prob_78": mc["prob_78"],
                    "prob_84": mc["prob_84"],
                    "expected_goals": mc["expected_goals"],
                    "prob_in_10": mc["prob_in_10"],
                }
            )
        classifica.append(row_c)

    best["classifica_moduli"] = classifica
    best["moduli_dettaglio"] = {m["modulo"]: dict(m) for m in evaluated_modules}

    # Estensione opzionale Switch e Capitano/Vicecapitano sul miglior XI (retrocompatibilità 100% se False)
    if use_switch or use_captain:
        starter_names_set = {t["nome"] for t in best["titolari"]}
        bench_by_role_names = {
            r: {b["nome"] for b in best["panchina"].get(r, [])} for r in ROLE_ORDER
        }
        starter_role_map = {t["nome"]: t["ruolo"] for t in best["titolari"]}

        effective_switch_pair: tuple[str, str] | None = None
        if use_switch:
            sw_rec = recommend_best_switch(
                lineup_df=best,
                bench_df=roster_df,
                modificatore_difesa=modificatore_difesa,
                n_sim=n_sim,
                seed=seed,
            )
            best["switch_recommendation"] = sw_rec
            if (
                switch_pair is not None
                and len(switch_pair) == 2
                and switch_pair[0] in starter_names_set
                and switch_pair[1] in bench_by_role_names.get(starter_role_map.get(switch_pair[0], ""), set())
            ):
                effective_switch_pair = (str(switch_pair[0]), str(switch_pair[1]))
            else:
                effective_switch_pair = sw_rec["switch_pair"]
            best["active_switch_pair"] = effective_switch_pair

        effective_captain: str | None = None
        effective_vice: str | None = None
        if use_captain:
            cap_rec = recommend_captain_and_vice(
                lineup_df=best,
                bench_df=roster_df,
                captain_rule=captain_rule,
                modificatore_difesa=modificatore_difesa,
                n_sim=n_sim,
                seed=seed,
                use_switch=bool(use_switch and effective_switch_pair is not None),
                switch_pair=effective_switch_pair,
            )
            best["captain_recommendation"] = cap_rec
            effective_captain = captain_name if (captain_name in starter_names_set) else cap_rec["best_captain"]
            if vice_captain_name in starter_names_set and vice_captain_name != effective_captain:
                effective_vice = vice_captain_name
            elif cap_rec["best_vice"] != effective_captain:
                effective_vice = cap_rec["best_vice"]
            else:
                effective_vice = next(
                    (t["nome"] for t in best["titolari"] if t["nome"] != effective_captain),
                    None,
                )
            best["active_captain"] = effective_captain
            best["active_vice_captain"] = effective_vice
            best["captain_rule"] = captain_rule

        if should_run_mc or use_switch or use_captain:
            best["monte_carlo"] = simulate_lineup_monte_carlo(
                lineup_dict=best,
                roster_df=roster_df,
                modificatore_difesa=modificatore_difesa,
                n_sim=n_sim,
                seed=seed,
                use_switch=bool(use_switch and effective_switch_pair is not None),
                switch_pair=effective_switch_pair,
                use_captain=bool(use_captain),
                captain_name=effective_captain,
                vice_captain_name=effective_vice,
                captain_rule=captain_rule,
            )

    return best


optimize_lineup = optimize_weekend_lineup


def evaluate_roster_strength_fast(
    players_by_role: tuple[
        list[tuple[float, float, float, int]],
        list[tuple[float, float, float, int]],
        list[tuple[float, float, float, int]],
        list[tuple[float, float, float, int]],
    ],
    modificatore_difesa: bool = True,
) -> tuple[float, str, float, tuple[list[int], list[int], list[int], list[int]]]:
    """Valutazione ultra-rapida del Valore Reale di Rosa (`V_reale`) per il motore scambi.

    Ogni elemento in `players_by_role[r]` è una tupla `(eff_score, xfm, xmv, player_idx)`
    dove `eff_score = rel * xfm` e `rel = min(1.0, xPV / 38.0)`,
    oppure usiamo `(rel, xfm, xmv, player_idx)`.
    Qui convenzione esatta: `(rel, xfm, xmv, player_idx)`.

    Formula:
      - Per ogni titolare del modulo: `rel * xFM + (1 - rel) * sub_floor(ruolo, xFM)`
        (monotona crescente sia in `xFM` sia in `xPV / 38`, senza doppio conteggio della panchina)
      - + `bonus_modificatore` (se `modificatore_difesa` e `nD >= 4`)
      - + `0.15 * sum(bench1_rel * bench1_xFM)` sulle migliori 4 riserve (1 per reparto)

    Returns:
        (v_reale, best_modulo, best_mod_bonus, (p_ids, d_ids, c_ids, a_ids))
    """
    p_list, d_list, c_list, a_list = players_by_role
    n_p_avail, n_d_avail, n_c_avail, n_a_avail = len(p_list), len(d_list), len(c_list), len(a_list)

    def _starter_val(entry: tuple[float, float, float, int], r_idx: int) -> float:
        rel, xfm, _, _ = entry
        sub_floor = min(0.90 * xfm, ROLE_SUB_BASELINE[r_idx])
        return rel * xfm + (1.0 - rel) * sub_floor

    # Ordina ciascun reparto per valore stagionale da titolare decrescente
    p_sorted = sorted(p_list, key=lambda x: _starter_val(x, 0), reverse=True)
    d_sorted = sorted(d_list, key=lambda x: _starter_val(x, 1), reverse=True)
    c_sorted = sorted(c_list, key=lambda x: _starter_val(x, 2), reverse=True)
    a_sorted = sorted(a_list, key=lambda x: _starter_val(x, 3), reverse=True)

    # Precalcola score ruolo per k titolari (per P, C, A, e D senza mod)
    def _role_score(
        sorted_role: list[tuple[float, float, float, int]], k: int, r_idx: int
    ) -> tuple[float, float, list[int]]:
        total = 0.0
        ids: list[int] = []
        for i in range(k):
            total += _starter_val(sorted_role[i], r_idx)
            ids.append(sorted_role[i][3])
        bench1_eff = (
            sorted_role[k][0] * sorted_role[k][1] if len(sorted_role) > k else 0.0
        )
        return total, bench1_eff, ids

    # Pre-cache per C (3,4,5) e A (1,2,3)
    c_cache = {k: _role_score(c_sorted, k, 2) for k in (3, 4, 5) if n_c_avail >= k}
    a_cache = {k: _role_score(a_sorted, k, 3) for k in (1, 2, 3) if n_a_avail >= k}

    best_v = -1e9
    best_mod = ""
    best_bonus = 0.0
    best_ids: tuple[list[int], list[int], list[int], list[int]] = ([], [], [], [])

    if n_p_avail < 1:
        return 0.0, "", 0.0, best_ids

    p_score_std, p_res_std, p_ids_std = _role_score(p_sorted, 1, 0)

    # Variante D orientata al modificatore (solo se modificatore_difesa=True e >= 4 D)
    d_sorted_mod = (
        sorted(d_list, key=lambda x: _starter_val(x, 1) + 0.55 * x[2], reverse=True)
        if modificatore_difesa and n_d_avail >= 4
        else d_sorted
    )

    for mod_name, (_, n_d, n_c, n_a) in VALID_MODULES.items():
        if n_d_avail < n_d or n_c not in c_cache or n_a not in a_cache:
            continue

        c_sc, c_res, c_ids = c_cache[n_c]
        a_sc, a_res, a_ids = a_cache[n_a]
        ca_total = c_sc + a_sc + RESERVE_WEIGHT * (c_res + a_res)

        if not (modificatore_difesa and n_d >= 4):
            d_sc, d_res, d_ids = _role_score(d_sorted, n_d, 1)
            v = p_score_std + d_sc + RESERVE_WEIGHT * (p_res_std + d_res) + ca_total
            if v > best_v:
                best_v = v
                best_mod = mod_name
                best_bonus = 0.0
                best_ids = (p_ids_std, d_ids, c_ids, a_ids)
        else:
            # Valuta i 2 ordinamenti principali dei difensori × top 2 portieri
            d_variants = [d_sorted]
            if d_sorted_mod[:n_d] != d_sorted[:n_d]:
                d_variants.append(d_sorted_mod)

            p_choices = min(n_p_avail, 2)
            for p_i in range(p_choices):
                p_st = p_sorted[p_i]
                p_bn_eff = 0.0
                for j in range(n_p_avail):
                    if j != p_i:
                        p_bn_eff = p_sorted[j][0] * p_sorted[j][1]
                        break
                p_sc = _starter_val(p_st, 0)
                gk_xmv = p_st[2]

                for d_var in d_variants:
                    d_sc, d_res, d_ids = _role_score(d_var, n_d, 1)
                    def_xmvs = [d_var[i][2] for i in range(n_d)]
                    bonus = _defense_modifier_fast(gk_xmv, def_xmvs)
                    v = p_sc + d_sc + bonus + RESERVE_WEIGHT * (p_bn_eff + d_res) + ca_total
                    if v > best_v:
                        best_v = v
                        best_mod = mod_name
                        best_bonus = bonus
                        best_ids = ([p_st[3]], d_ids, c_ids, a_ids)

    return best_v, best_mod, best_bonus, best_ids


def evaluate_roster_strength(
    player_names: Sequence[str],
    listone_df: pd.DataFrame,
    modificatore_difesa: bool = True,
) -> dict[str, Any]:
    """Calcola il Valore Reale di Rosa (`V_reale`) stagionale per il motore scambi.

    Usa `xFM`, `xMV`, fattore affidabilità `xPV / 38`, modificatore difesa opzionale
    e peso `0.15` sulle migliori 4 riserve (1 per reparto se disponibili).

    Returns:
        Dizionario con `V_reale`, `modulo`, `bonus_modificatore`, `titolari` (lista nomi).
    """
    roster_df = _resolve_roster_df(player_names, listone_df)
    if roster_df.empty:
        return {
            "V_reale": 0.0,
            "modulo": "",
            "bonus_modificatore": 0.0,
            "titolari": [],
        }

    role_map = {"P": 0, "D": 1, "C": 2, "A": 3}
    buckets: tuple[
        list[tuple[float, float, float, int]],
        list[tuple[float, float, float, int]],
        list[tuple[float, float, float, int]],
        list[tuple[float, float, float, int]],
    ] = ([], [], [], [])
    names_by_idx: list[str] = []

    for idx, row in enumerate(roster_df.to_dict(orient="records")):
        r_idx = role_map.get(str(row["R"]).strip().upper())
        names_by_idx.append(str(row["Nome"]).strip())
        if r_idx is None:
            continue
        xpv = float(row.get("xPV", 0.0))
        rel = min(1.0, max(0.0, xpv / float(N_TOT)))
        xfm = float(row.get("xFM", 0.0))
        xmv = float(row.get("xMV", 6.0))
        buckets[r_idx].append((rel, xfm, xmv, idx))

    v_reale, best_mod, best_bonus, (p_ids, d_ids, c_ids, a_ids) = evaluate_roster_strength_fast(
        buckets, modificatore_difesa=modificatore_difesa
    )
    starter_names = [names_by_idx[i] for i in (p_ids + d_ids + c_ids + a_ids)]

    return {
        "V_reale": round(float(v_reale), 4),
        "modulo": best_mod,
        "bonus_modificatore": round(float(best_bonus), 4),
        "titolari": starter_names,
    }


def compute_league_department_summary(
    roster_data: dict[str, Any],
    listone_df: pd.DataFrame,
    modificatore_difesa: bool | None = None,
) -> dict[str, Any]:
    """Calcola riepilogo per reparti (`P`, `D`, `C`, `A`), `V_reale`, media e best di lega.

    Usa i top titolari di reparto (`1 P`, `4 D`, `4 C`, `3 A`) per l'indice forza radar
    così le riserve a `PV == 0` non distorcono il confronto tra squadre.
    """
    use_mod = (
        bool(roster_data.get("modificatore_difesa", True))
        if modificatore_difesa is None
        else bool(modificatore_difesa)
    )
    starter_quota = {"P": 1, "D": 4, "C": 4, "A": 3}
    rose = roster_data.get("rose", {})

    teams_summary: dict[str, dict[str, Any]] = {}
    all_rostered: set[str] = set()
    radar_by_role: dict[str, list[tuple[str, float]]] = {r: [] for r in ROLE_ORDER}

    for team_name in rose.keys():
        names = extract_team_player_names(roster_data, team_name)
        all_rostered.update(names)
        team_df = _resolve_roster_df(names, listone_df)
        strength = evaluate_roster_strength(names, listone_df, modificatore_difesa=use_mod)

        dept_stats: dict[str, dict[str, float]] = {}
        for role in ROLE_ORDER:
            sub = team_df[team_df["R"] == role].sort_values("Overall", ascending=False)
            if sub.empty:
                dept_stats[role] = {
                    "count": 0,
                    "Overall": 0.0,
                    "Overall_titolari": 0.0,
                    "xFM": 0.0,
                    "FM": 0.0,
                    "Under/Over": 0.0,
                }
                continue

            top_k = sub.head(starter_quota[role])
            active_sub = sub[sub["PV"] > 0] if "PV" in sub.columns else sub
            fm_mean = float(active_sub["FM"].mean()) if not active_sub.empty else 0.0
            uo_mean = float(active_sub["Under/Over"].mean()) if (not active_sub.empty and "Under/Over" in active_sub.columns) else 0.0
            ov_tit = float(top_k["Overall"].mean())

            dept_stats[role] = {
                "count": int(len(sub)),
                "Overall": round(float(sub["Overall"].mean()), 1),
                "Overall_titolari": round(ov_tit, 1),
                "xFM": round(float(sub["xFM"].mean()), 2),
                "FM": round(fm_mean, 2),
                "Under/Over": round(uo_mean, 2),
            }
            radar_by_role[role].append((team_name, ov_tit))

        teams_summary[team_name] = {
            "V_reale": round(float(strength["V_reale"]), 2),
            "modulo": strength["modulo"],
            "bonus_modificatore": round(float(strength["bonus_modificatore"]), 2),
            "reparti": dept_stats,
        }

    league_avg: dict[str, float] = {}
    league_best: dict[str, dict[str, Any]] = {}
    for role in ROLE_ORDER:
        entries = radar_by_role[role]
        if entries:
            league_avg[role] = round(float(np.mean([v for _, v in entries])), 1)
            best_team, best_val = max(entries, key=lambda kv: kv[1])
            league_best[role] = {"squadra": best_team, "valore": round(float(best_val), 1)}
        else:
            league_avg[role] = 0.0
            league_best[role] = {"squadra": "-", "valore": 0.0}

    return {
        "teams": teams_summary,
        "league_avg": league_avg,
        "league_best": league_best,
        "all_rostered_names": all_rostered,
    }
