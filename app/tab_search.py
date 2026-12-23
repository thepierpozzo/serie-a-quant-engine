"""Tab `Cerca`: ricerca globale su giocatori, squadre Serie A e allenatori."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import streamlit as st

from app.app_context import AppContext, go_to_tab
from app.player_card import render_player_card
from app.ui_theme import build_scout_player_row_html, render_empty_state, render_scout_player_list
from engine.coaches import attach_fia_column, get_coach_metadata, load_coaches_registry
from engine.ingestion import DEFAULT_VOTI_DIR, load_voti_giornate
from engine.metrics import DEFAULT_COACHES_MAP_PATH
from engine.player_profile import enrich_classic_stats_columns

MAX_PLAYER_RESULTS = 8
MAX_CLUB_RESULTS = 6


@st.cache_data(show_spinner=False)
def _load_voti_cached(voti_dir_str: str) -> pd.DataFrame:
    try:
        return load_voti_giornate(voti_dir_str)
    except Exception:
        return pd.DataFrame()


def _open_team(team: str) -> None:
    go_to_tab(
        "Scout",
        pending_scout_view="Squadre",
        team_explorer_search="",
        team_explorer_select=team,
    )


def _open_coach(team: str) -> None:
    go_to_tab(
        "Scout",
        pending_scout_view="Allenatori",
        coach_explorer_search="",
        coach_explorer_select=team,
    )


def _fmt(row: dict[str, Any], key: str, spec: str = ".2f") -> str:
    try:
        val = float(row.get(key))
    except (TypeError, ValueError):
        return "—"
    return "—" if pd.isna(val) else format(val, spec)


def render_tab_search(ctx: AppContext) -> None:
    query = st.text_input(
        "Cerca",
        placeholder="Cerca giocatori, squadre o allenatori...",
        key="global_search_q",
        label_visibility="collapsed",
    )
    q = query.strip().lower()
    if len(q) < 2:
        render_empty_state(
            "",
            "Cerca in tutto il listone",
            "Scrivi almeno 2 lettere: troverai giocatori, club Serie A e allenatori.",
        )
        return

    work_df = enrich_classic_stats_columns(ctx.master_df.copy(), current_g=ctx.current_g)
    work_df = attach_fia_column(work_df)

    name_mask = work_df["Nome"].astype(str).str.lower().str.contains(q, regex=False)
    players = (
        work_df[name_mask].sort_values("Overall", ascending=False).head(MAX_PLAYER_RESULTS).reset_index(drop=True)
    )

    all_teams = sorted({str(t).strip() for t in work_df["Squadra"].dropna().astype(str) if str(t).strip()})
    clubs = [t for t in all_teams if q in t.lower()][:MAX_CLUB_RESULTS]

    registry = load_coaches_registry(coaches_map_path=None if ctx.is_demo_mode else DEFAULT_COACHES_MAP_PATH)
    coach_hits: list[tuple[str, str]] = []
    for team in all_teams:
        meta = get_coach_metadata(team, coaches_registry=registry)
        if q in str(meta["nome"]).lower() or q in team.lower():
            coach_hits.append((str(meta["nome"]), team))
    coach_hits = coach_hits[:MAX_CLUB_RESULTS]

    if players.empty and not clubs and not coach_hits:
        render_empty_state("", "Nessun risultato", "Prova con un altro nome o con meno lettere.")
        return

    if not players.empty:
        st.markdown('<div class="q-home-section-title">Giocatori</div>', unsafe_allow_html=True)
        rows_html = []
        for rec in players.to_dict(orient="records"):
            rows_html.append(
                build_scout_player_row_html(
                    nome=str(rec.get("Nome", "")),
                    ruolo=str(rec.get("R", "")),
                    squadra=str(rec.get("Squadra", "")),
                    stat1_label="xFM",
                    stat1_val=_fmt(rec, "xFM"),
                    stat2_label="FM",
                    stat2_val=_fmt(rec, "FM"),
                    main_val=_fmt(rec, "Overall", ".1f"),
                    main_label="OVERALL",
                )
            )
        render_scout_player_list(rows_html)

        names = players["Nome"].astype(str).tolist()
        if st.session_state.get("global_search_player") not in names:
            st.session_state["global_search_player"] = names[0]
        picked = st.selectbox("Apri scheda giocatore", options=names, key="global_search_player")
        sel_row = players[players["Nome"].astype(str) == picked].iloc[0]
        voti_df = pd.DataFrame() if ctx.is_demo_mode else _load_voti_cached(str(DEFAULT_VOTI_DIR))
        render_player_card(sel_row, voti_giornate_df=voti_df, current_g=ctx.current_g)

    if clubs:
        st.markdown('<div class="q-home-section-title">Squadre</div>', unsafe_allow_html=True)
        cols = st.columns(min(3, len(clubs)))
        for i, team in enumerate(clubs):
            with cols[i % len(cols)]:
                st.button(team, key=f"search_team_{i}", width="stretch", on_click=_open_team, args=(team,))

    if coach_hits:
        st.markdown('<div class="q-home-section-title">Allenatori</div>', unsafe_allow_html=True)
        cols = st.columns(min(3, len(coach_hits)))
        for i, (coach, team) in enumerate(coach_hits):
            with cols[i % len(cols)]:
                st.button(
                    f"{coach} · {team}",
                    key=f"search_coach_{i}",
                    width="stretch",
                    on_click=_open_coach,
                    args=(team,),
                )
