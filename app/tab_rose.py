"""Tab `Rose`: Analisi Rose, Formazione & MC, Componi / Modifica Lega."""

from __future__ import annotations

import streamlit as st

from app.app_context import VIEW_ROSE_BUILDER, AppContext
from app.tab_lineup import render_tab_lineup
from app.tab_rosters import render_tab_rosters

ROSE_VIEW_ANALYSIS = "Analisi Rose"
ROSE_VIEW_LINEUP = "Formazione & MC"
ROSE_VIEW_BUILDER = "Componi / Modifica Lega"
ROSE_VIEWS: list[str] = [ROSE_VIEW_ANALYSIS, ROSE_VIEW_LINEUP, ROSE_VIEW_BUILDER]


def render_tab_rose(ctx: AppContext) -> None:
    pending = st.session_state.pop("pending_rosters_view", None)
    if pending is not None:
        st.session_state["rose_view_mode"] = (
            ROSE_VIEW_BUILDER if pending == VIEW_ROSE_BUILDER else ROSE_VIEW_ANALYSIS
        )
    view = st.radio(
        "Vista Rose",
        options=ROSE_VIEWS,
        index=0,
        horizontal=True,
        key="rose_view_mode",
        label_visibility="collapsed",
    )

    slot = st.empty()
    slug = {ROSE_VIEW_ANALYSIS: "analysis", ROSE_VIEW_LINEUP: "lineup", ROSE_VIEW_BUILDER: "builder"}[view]
    with slot.container(key=f"rose_slot_{slug}"):
        if view == ROSE_VIEW_LINEUP:
            render_tab_lineup(
                master_df=ctx.master_df,
                roster_data=ctx.roster_data,
                active_team=ctx.active_team,
                modificatore_difesa=ctx.modificatore_difesa,
                calendario_path=ctx.calendario_path,
                is_demo_mode=ctx.is_demo_mode,
            )
        else:
            render_tab_rosters(
                master_df=ctx.master_df,
                roster_data=ctx.roster_data,
                roster_path=ctx.selected_roster_path,
                active_team=ctx.active_team,
                league_summary=ctx.league_summary,
                on_rosters_changed=ctx.clear_caches,
                is_demo_mode=ctx.is_demo_mode,
                all_roster_files=ctx.roster_files,
                can_save_first_live_league=ctx.can_save_first_live_league,
                forced_view="builder" if view == ROSE_VIEW_BUILDER else "overview",
            )
