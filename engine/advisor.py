"""Motore Consigli Quantitativi — Alert pre-giornata, Start/Sit G+1 e Buy-Low/Sell-High."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import pandas as pd

from engine.injuries import STATO_DISPONIBILE, STATO_IN_DUBBIO, STATO_SQUALIFICATO
from engine.lineup_optimizer import extract_team_player_names
from engine.matchup import enrich_with_matchup
from engine.metrics import detect_current_matchday
from engine.probabili import TREND_DOWN, TREND_UP


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return default
    try:
        v = float(val)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _ensure_advisor_columns(
    master_df: pd.DataFrame,
    calendario_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Garantisce la presenza delle colonne matchup/probabili/infermeria/rigoristi senza crash."""
    if master_df.empty:
        return master_df.copy()

    df = master_df.copy()
    if "moltiplicatore_auto" not in df.columns or "avversario" not in df.columns or calendario_df is not None:
        df = enrich_with_matchup(df, calendario_df=calendario_df)

    pv_col = "PV" if "PV" in df.columns else "Pv"
    if "PV" not in df.columns and pv_col in df.columns:
        df["PV"] = pd.to_numeric(df[pv_col], errors="coerce").fillna(0).astype(int)
    else:
        df["PV"] = pd.to_numeric(df.get("PV", 0), errors="coerce").fillna(0).astype(int)

    if "p_voto_auto" not in df.columns:
        df["p_voto_auto"] = pd.to_numeric(df.get("p_voto", 0.0), errors="coerce").fillna(0.0)
    else:
        df["p_voto_auto"] = pd.to_numeric(df["p_voto_auto"], errors="coerce").fillna(0.0)

    if "stato_infermeria" not in df.columns:
        df["stato_infermeria"] = STATO_DISPONIBILE
    if "giornate_stop" not in df.columns:
        df["giornate_stop"] = 0
    else:
        df["giornate_stop"] = pd.to_numeric(df["giornate_stop"], errors="coerce").fillna(0).astype(int)

    if "diffidato" not in df.columns:
        amm_s = pd.to_numeric(df.get("ammonizioni", df.get("Amm", 0)), errors="coerce").fillna(0).astype(int)
        df["diffidato"] = amm_s.isin([4, 9, 14])
    else:
        df["diffidato"] = df["diffidato"].astype(bool)

    if "rigorista_rank" not in df.columns:
        df["rigorista_rank"] = 0
    else:
        df["rigorista_rank"] = pd.to_numeric(df["rigorista_rank"], errors="coerce").fillna(0).astype(int)
    if "rigorista_badge" not in df.columns:
        df["rigorista_badge"] = np.where(df["rigorista_rank"] == 1, "🎯 1°", np.where(df["rigorista_rank"] == 2, "🎯 2°", ""))
    if "trend_titolarita" not in df.columns:
        df["trend_titolarita"] = "➡️ Stabile"
    if "Forma" not in df.columns:
        df["Forma"] = 50.0
    if "Under/Over" not in df.columns:
        df["Under/Over"] = pd.to_numeric(df.get("FM", 0.0), errors="coerce").fillna(0.0) - pd.to_numeric(df.get("xFM", 0.0), errors="coerce").fillna(0.0)

    return df


def build_roster_alerts(
    team_name: str,
    master_df: pd.DataFrame,
    rosters_dict: dict[str, Any],
    lineup_result: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Genera alert mirati pre-giornata per la rosa selezionata (`🔴` critico, `🟡` attenzione, `🟢` ok)."""
    df = _ensure_advisor_columns(master_df)
    player_names = extract_team_player_names(rosters_dict, team_name)
    names_lower = {n.strip().lower() for n in player_names}
    roster_df = df[df["Nome"].astype(str).str.strip().str.lower().isin(names_lower)].copy()

    alerts: list[dict[str, Any]] = []
    if roster_df.empty:
        return [
            {
                "severity": "🟡",
                "category": "Rosa",
                "title": "Nessun giocatore abbinato",
                "detail": f"Impossibile trovare i giocatori di {team_name} nel master listone.",
                "players": [],
            }
        ]

    # 1. Squalificati e infortunati indisponibili (giornate_stop >= 1)
    unav = roster_df[roster_df["giornate_stop"] >= 1].sort_values("giornate_stop", ascending=False)
    if not unav.empty:
        squal = unav[unav["stato_infermeria"] == STATO_SQUALIFICATO]
        inj = unav[unav["stato_infermeria"] != STATO_SQUALIFICATO]
        if not squal.empty:
            p_list = [f"{r['Nome']} ({r['R']}, {r['Squadra']})" for r in squal.to_dict(orient="records")]
            alerts.append(
                {
                    "severity": "🔴",
                    "category": "Squalifiche",
                    "title": f"{len(squal)} squalificat{'o' if len(squal) == 1 else 'i'} per la prossima giornata",
                    "detail": ", ".join(p_list) + " — `p_voto` azzerata automaticamente in formazione.",
                    "players": squal["Nome"].astype(str).tolist(),
                }
            )
        if not inj.empty:
            p_list = [
                f"{r['Nome']} ({r['R']}, stop {int(r['giornate_stop'])}g)"
                for r in inj.to_dict(orient="records")
            ]
            alerts.append(
                {
                    "severity": "🔴",
                    "category": "Infermeria",
                    "title": f"{len(inj)} infortunat{'o' if len(inj) == 1 else 'i'} indisponibil{'e' if len(inj) == 1 else 'i'}",
                    "detail": ", ".join(p_list) + ".",
                    "players": inj["Nome"].astype(str).tolist(),
                }
            )

    # 2. Giocatori In dubbio
    doubt = roster_df[roster_df["stato_infermeria"] == STATO_IN_DUBBIO]
    if not doubt.empty:
        p_list = [f"{r['Nome']} ({r['R']}, {r['Squadra']})" for r in doubt.to_dict(orient="records")]
        alerts.append(
            {
                "severity": "🟡",
                "category": "In dubbio",
                "title": f"{len(doubt)} giocator{'e' if len(doubt) == 1 else 'i'} in dubbio (`p_voto ≤ 0.35`)",
                "detail": ", ".join(p_list) + " — verifica copertura in panchina prima della consegna.",
                "players": doubt["Nome"].astype(str).tolist(),
            }
        )

    # Identifica titolari se lineup_result è disponibile
    starter_names_lower: set[str] = set()
    bench_names_lower: set[str] = set()
    if isinstance(lineup_result, dict):
        starter_names_lower = {
            str(p.get("nome", "")).strip().lower() for p in lineup_result.get("titolari", [])
        }
        bench_names_lower = {
            str(p.get("nome", "")).strip().lower() for p in lineup_result.get("panchina_ordinata", [])
        }

    # 3. Diffidati schierati titolari (o titolari chiave se lineup_result assente)
    diff_df = roster_df[roster_df["diffidato"] & (roster_df["giornate_stop"] == 0)]
    if starter_names_lower:
        diff_starters = diff_df[diff_df["Nome"].astype(str).str.strip().str.lower().isin(starter_names_lower)]
    else:
        diff_starters = diff_df[diff_df["p_voto_auto"] >= 0.65]

    if not diff_starters.empty:
        p_list = [
            f"{r['Nome']} ({r['R']}, {int(_safe_float(r.get('ammonizioni', r.get('Amm', 4)), 4))} gialli)"
            for r in diff_starters.to_dict(orient="records")
        ]
        alerts.append(
            {
                "severity": "🟡",
                "category": "Diffidati",
                "title": f"{len(diff_starters)} diffidat{'o' if len(diff_starters) == 1 else 'i'} nell'XI titolare",
                "detail": ", ".join(p_list) + " — al prossimo giallo scatterà la squalifica automatica.",
                "players": diff_starters["Nome"].astype(str).tolist(),
            }
        )

    # 4. Rigoristi 1° rimasti in panchina (sani e schierabili)
    if bench_names_lower:
        pen_bench = roster_df[
            (roster_df["rigorista_rank"] == 1)
            & (roster_df["giornate_stop"] == 0)
            & (roster_df["stato_infermeria"] != STATO_IN_DUBBIO)
            & (roster_df["p_voto_auto"] >= 0.50)
            & (roster_df["Nome"].astype(str).str.strip().str.lower().isin(bench_names_lower))
        ]
        if not pen_bench.empty:
            p_list = [
                f"{r['Nome']} ({r['R']}, {r['Squadra']} · xFM {float(r['xFM']):.2f})"
                for r in pen_bench.to_dict(orient="records")
            ]
            alerts.append(
                {
                    "severity": "🟡",
                    "category": "Rigoristi",
                    "title": f"Rigorista 1° in panchina ({len(pen_bench)})",
                    "detail": ", ".join(p_list) + " — valuta l'inserimento se cerchi upside da rigore.",
                    "players": pen_bench["Nome"].astype(str).tolist(),
                }
            )

    # 5. Allerta Modificatore Difesa (< 4 difensori sani con p_voto_auto >= 0.70)
    use_mod = bool(rosters_dict.get("modificatore_difesa", True))
    healthy_defs = roster_df[
        (roster_df["R"] == "D")
        & (roster_df["giornate_stop"] == 0)
        & (roster_df["stato_infermeria"] != STATO_IN_DUBBIO)
        & (roster_df["p_voto_auto"] >= 0.70)
    ]
    if use_mod and len(healthy_defs) < 4:
        sev = "🔴" if len(healthy_defs) < 3 else "🟡"
        alerts.append(
            {
                "severity": sev,
                "category": "Modificatore Difesa",
                "title": f"Allerta Modificatore Difesa: solo {len(healthy_defs)} difensori titolari sicuri",
                "detail": (
                    "Servono almeno 4 difensori sani con `p_voto_auto ≥ 0.70` per schierare la difesa a 4 "
                    "in sicurezza senza rischiare di giocare senza modificatore."
                ),
                "players": healthy_defs["Nome"].astype(str).tolist(),
            }
        )

    # 6. Giocatori chiave in forte calo di titolarità
    falling = roster_df[
        (roster_df["trend_titolarita"] == TREND_DOWN)
        & (roster_df["giornate_stop"] == 0)
        & (pd.to_numeric(roster_df.get("Overall", 60.0), errors="coerce").fillna(60.0) >= 65.0)
    ]
    if not falling.empty:
        p_list = [
            f"{r['Nome']} ({r['R']}, p_rec {float(r.get('p_voto_recente', 0.0))*100:.0f}%)"
            for r in falling.to_dict(orient="records")
        ]
        alerts.append(
            {
                "severity": "🟡",
                "category": "Calo Titolarità",
                "title": f"{len(falling)} giocator{'e' if len(falling) == 1 else 'i'} in calo di minutaggio recente",
                "detail": ", ".join(p_list) + " — presenze nelle ultime 5G nettamente sotto la media stagionale.",
                "players": falling["Nome"].astype(str).tolist(),
            }
        )

    if not alerts:
        alerts.append(
            {
                "severity": "🟢",
                "category": "Stato Rosa",
                "title": "Nessuna criticità pre-giornata rilevata",
                "detail": f"Rosa {team_name} in salute: nessun indisponibile, nessun diffidato a rischio e Modificatore Difesa coperto.",
                "players": [],
            }
        )

    prio = {"🔴": 0, "🟡": 1, "🟢": 2}
    alerts.sort(key=lambda a: prio.get(a["severity"], 9))
    return alerts


def get_matchday_starts(
    master_df: pd.DataFrame,
    team_players: Sequence[str] | None = None,
    top_n: int = 8,
    calendario_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Seleziona i migliori profili *Start / Scommesse* della giornata G+1 con motivazione sintetica."""
    df = _ensure_advisor_columns(master_df, calendario_df=calendario_df)
    if df.empty:
        return pd.DataFrame()

    if team_players is not None:
        allowed = {str(n).strip().lower() for n in team_players}
        df = df[df["Nome"].astype(str).str.strip().str.lower().isin(allowed)].copy()

    # Esclude sempre indisponibili, in dubbio, in calo titolarità e matchup ostici (garantisce disgiunzione da Sit)
    base_mask = (
        (df["PV"] >= 2)
        & (df["giornate_stop"] == 0)
        & (df["stato_infermeria"] != STATO_IN_DUBBIO)
        & (df["trend_titolarita"] != TREND_DOWN)
        & (df["p_voto_auto"] >= 0.65)
        & (df["moltiplicatore_auto"] > 0.96)
    )
    pool = df[base_mask].copy()
    if pool.empty:
        return pd.DataFrame(
            columns=["R", "Nome", "Squadra", "Partita", "Mult.", "xFM", "Forma", "p_voto_auto", "Rigorista", "start_score", "motivazione"]
        )

    # Priorità ai matchup chiaramente favorevoli (>= 1.04), con fallback morbido se il pool (es. singola rosa) è stretto
    fav_pool = pool[pool["moltiplicatore_auto"] >= 1.04].copy()
    if len(fav_pool) >= min(3, max(1, top_n // 2)):
        cand = fav_pool
    else:
        cand = pool[pool["moltiplicatore_auto"] >= 1.00].copy()
        if cand.empty:
            cand = pool.copy()

    mult = pd.to_numeric(cand["moltiplicatore_auto"], errors="coerce").fillna(1.0)
    forma = pd.to_numeric(cand["Forma"], errors="coerce").fillna(50.0)
    xfm = pd.to_numeric(cand["xFM"], errors="coerce").fillna(6.0)
    p_auto = pd.to_numeric(cand["p_voto_auto"], errors="coerce").fillna(0.7)
    pen_boost = np.where(cand["rigorista_rank"] == 1, 0.35, np.where(cand["rigorista_rank"] == 2, 0.08, 0.0))
    trend_boost = np.where(cand["trend_titolarita"] == TREND_UP, 0.15, 0.0)

    cand["start_score"] = np.round(
        (xfm * mult)
        + 0.015 * (forma - 50.0)
        + 0.40 * p_auto
        + 4.0 * np.maximum(0.0, mult - 1.0)
        + pen_boost
        + trend_boost,
        3,
    )

    cand = cand.sort_values(by=["start_score", "xFM"], ascending=[False, False]).head(int(top_n)).copy()

    motivazioni: list[str] = []
    for r in cand.to_dict(orient="records"):
        parts: list[str] = []
        m_val = float(r["moltiplicatore_auto"])
        opp = str(r.get("avversario", "—"))
        if m_val >= 1.04:
            parts.append(f"Matchup favorevole (×{m_val:.2f} {opp})")
        elif opp != "—":
            parts.append(f"Matchup {opp} (×{m_val:.2f})")
        f_val = float(r["Forma"])
        if f_val >= 70.0:
            parts.append(f"Forma hot ({f_val:.0f})")
        if int(r["rigorista_rank"]) == 1:
            parts.append("🎯 1° rigorista")
        elif int(r["rigorista_rank"]) == 2:
            parts.append("🎯 2° rigorista")
        if str(r.get("trend_titolarita")) == TREND_UP:
            parts.append("titolarità in crescita")
        if not parts:
            parts.append(f"Alta affidabilità (xFM {float(r['xFM']):.2f}, p={float(r['p_voto_auto']):.0%})")
        motivazioni.append(" · ".join(parts[:3]))

    return pd.DataFrame(
        {
            "R": cand["R"].astype(str).values,
            "Nome": cand["Nome"].astype(str).values,
            "Squadra": cand["Squadra"].astype(str).values,
            "Partita": cand["avversario"].astype(str).values,
            "Mult.": cand["moltiplicatore_auto"].round(3).values,
            "xFM": cand["xFM"].round(2).values,
            "Forma": cand["Forma"].round(1).values,
            "p_voto_auto": cand["p_voto_auto"].round(2).values,
            "Rigorista": cand["rigorista_badge"].astype(str).values,
            "start_score": cand["start_score"].values,
            "motivazione": motivazioni,
        }
    )


def get_matchday_sits(
    master_df: pd.DataFrame,
    team_players: Sequence[str] | None = None,
    top_n: int = 8,
    calendario_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Seleziona i profili *Trappole / Da Evitare* della giornata G+1 con motivazione sintetica."""
    df = _ensure_advisor_columns(master_df, calendario_df=calendario_df)
    if df.empty:
        return pd.DataFrame()

    if team_players is not None:
        allowed = {str(n).strip().lower() for n in team_players}
        df = df[df["Nome"].astype(str).str.strip().str.lower().isin(allowed)].copy()

    # Solo giocatori potenzialmente schierabili (chi ha giornate_stop >= 1 è già negli Alert Out)
    pool = df[(df["PV"] >= 2) & (df["giornate_stop"] == 0)].copy()
    if pool.empty:
        return pd.DataFrame(
            columns=["R", "Nome", "Squadra", "Partita", "Mult.", "xFM", "Under/Over", "p_voto_auto", "sit_score", "motivazione"]
        )

    mult = pd.to_numeric(pool["moltiplicatore_auto"], errors="coerce").fillna(1.0)
    uo = pd.to_numeric(pool["Under/Over"], errors="coerce").fillna(0.0)
    is_doubt = pool["stato_infermeria"] == STATO_IN_DUBBIO
    is_falling = pool["trend_titolarita"] == TREND_DOWN
    is_tough = mult <= 0.94
    is_overperf_trap = (uo >= 0.60) & (mult <= 0.99)

    trap_mask = is_doubt | is_falling | is_tough | is_overperf_trap
    # Esclude eventuali giocatori che rientrerebbero nei forti Start (mult >= 1.04 e sani e non in calo)
    cand = pool[trap_mask].copy()
    if cand.empty:
        return pd.DataFrame(
            columns=["R", "Nome", "Squadra", "Partita", "Mult.", "xFM", "Under/Over", "p_voto_auto", "sit_score", "motivazione"]
        )

    c_mult = pd.to_numeric(cand["moltiplicatore_auto"], errors="coerce").fillna(1.0)
    c_uo = pd.to_numeric(cand["Under/Over"], errors="coerce").fillna(0.0)
    c_ov = pd.to_numeric(cand.get("Overall", 60.0), errors="coerce").fillna(60.0)
    c_doubt = (cand["stato_infermeria"] == STATO_IN_DUBBIO).astype(float)
    c_fall = (cand["trend_titolarita"] == TREND_DOWN).astype(float)
    c_tough = np.maximum(0.0, 1.0 - c_mult) * 20.0
    c_overperf = np.maximum(0.0, c_uo - 0.45) * 1.5

    # Pesa anche Overall così segnala trappole rilevanti (giocatori che si sarebbe tentati di schierare)
    cand["sit_score"] = np.round(
        2.5 * c_doubt + 1.8 * c_fall + c_tough + c_overperf + 0.025 * np.maximum(0.0, c_ov - 55.0),
        3,
    )
    cand = cand.sort_values(by=["sit_score", "Overall"], ascending=[False, False]).head(int(top_n)).copy()

    motivazioni: list[str] = []
    for r in cand.to_dict(orient="records"):
        parts: list[str] = []
        if str(r.get("stato_infermeria")) == STATO_IN_DUBBIO:
            parts.append("⚠️ In dubbio (`p_voto ≤ 0.35`)")
        m_val = float(r["moltiplicatore_auto"])
        opp = str(r.get("avversario", "—"))
        if m_val <= 0.94:
            parts.append(f"Matchup ostico (×{m_val:.2f} {opp})")
        if str(r.get("trend_titolarita")) == TREND_DOWN:
            parts.append("📉 Titolarità in calo")
        uo_val = float(r["Under/Over"])
        if uo_val >= 0.60 and m_val <= 0.99:
            parts.append(f"Overperforming ({uo_val:+.2f}) vs avversario solido")
        motivazioni.append(" · ".join(parts[:3]))

    return pd.DataFrame(
        {
            "R": cand["R"].astype(str).values,
            "Nome": cand["Nome"].astype(str).values,
            "Squadra": cand["Squadra"].astype(str).values,
            "Partita": cand["avversario"].astype(str).values,
            "Mult.": cand["moltiplicatore_auto"].round(3).values,
            "xFM": cand["xFM"].round(2).values,
            "Under/Over": cand["Under/Over"].round(2).values,
            "p_voto_auto": cand["p_voto_auto"].round(2).values,
            "sit_score": cand["sit_score"].values,
            "motivazione": motivazioni,
        }
    )


def get_buy_low_sell_high(
    master_df: pd.DataFrame,
    min_pv: int = 5,
    top_n: int = 8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Restituisce `(buy_low_df, sell_high_df)` per scambi strategici.

    - **Buy-Low**: giocatori sani (`giornate_stop == 0`, non in dubbio), `PV >= min_pv`,
      `p_voto_auto >= 0.65`, con `Under/Over < 0` (`xFM - FM` più alto).
    - **Sell-High**: giocatori con `PV >= min_pv` e `Under/Over > 0` (`FM - xFM` più alto).
    """
    df = _ensure_advisor_columns(master_df)
    cols = ["R", "Nome", "Squadra", "PV", "FM", "xFM", "Under/Over", "Overall", "p_voto_auto", "motivazione"]
    if df.empty:
        return pd.DataFrame(columns=cols), pd.DataFrame(columns=cols)

    active = df[df["PV"] >= int(min_pv)].copy()

    # Buy-Low: sani, titolari affidabili, sfortunati (Under/Over < 0)
    bl_pool = active[
        (active["giornate_stop"] == 0)
        & (active["stato_infermeria"] != STATO_IN_DUBBIO)
        & (active["p_voto_auto"] >= 0.65)
        & (active["Under/Over"] < 0.0)
    ].sort_values(by=["Under/Over", "xFM"], ascending=[True, False]).head(int(top_n)).copy()

    bl_mot = [
        f"Sotto la propria xFM di {abs(float(r['Under/Over'])):.2f} pt/g (titolare {float(r['p_voto_auto']):.0%})"
        + (" · 🎯 rigorista" if int(r["rigorista_rank"]) == 1 else "")
        for r in bl_pool.to_dict(orient="records")
    ]
    buy_low_df = pd.DataFrame(
        {
            "R": bl_pool["R"].astype(str).values,
            "Nome": bl_pool["Nome"].astype(str).values,
            "Squadra": bl_pool["Squadra"].astype(str).values,
            "PV": bl_pool["PV"].astype(int).values,
            "FM": bl_pool["FM"].round(2).values,
            "xFM": bl_pool["xFM"].round(2).values,
            "Under/Over": bl_pool["Under/Over"].round(2).values,
            "Overall": bl_pool["Overall"].round(1).values,
            "p_voto_auto": bl_pool["p_voto_auto"].round(2).values,
            "motivazione": bl_mot,
        }
    )

    # Sell-High: forte overperformance (Under/Over > 0) su campione affidabile (>= max(min_pv, 45% G))
    if "giornate_giocate" in df.columns:
        raw_g = pd.to_numeric(df["giornate_giocate"], errors="coerce").dropna()
        g_now = int(raw_g.max()) if not raw_g.empty else detect_current_matchday(df)
    else:
        g_now = detect_current_matchday(df)
    sh_min_pv = max(int(min_pv), int(math.ceil(0.45 * max(g_now, 1))))
    sh_pool = df[(df["PV"] >= sh_min_pv) & (df["Under/Over"] > 0.0)].sort_values(
        by=["Under/Over", "FM"], ascending=[False, False]
    ).head(int(top_n)).copy()

    sh_mot = [
        f"Sopra la propria xFM di +{float(r['Under/Over']):.2f} pt/g — picco di mercato cedibile"
        for r in sh_pool.to_dict(orient="records")
    ]
    sell_high_df = pd.DataFrame(
        {
            "R": sh_pool["R"].astype(str).values,
            "Nome": sh_pool["Nome"].astype(str).values,
            "Squadra": sh_pool["Squadra"].astype(str).values,
            "PV": sh_pool["PV"].astype(int).values,
            "FM": sh_pool["FM"].round(2).values,
            "xFM": sh_pool["xFM"].round(2).values,
            "Under/Over": sh_pool["Under/Over"].round(2).values,
            "Overall": sh_pool["Overall"].round(1).values,
            "p_voto_auto": sh_pool["p_voto_auto"].round(2).values,
            "motivazione": sh_mot,
        }
    )

    return buy_low_df, sell_high_df
