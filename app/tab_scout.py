"""Tab `Scout`: Calciatori, Squadre, Allenatori, Infermeria, Advisor."""

from __future__ import annotations

import streamlit as st

from app.app_context import AppContext
from app.tab_advisor import render_tab_advisor
from app.tab_injuries import render_tab_injuries
from app.tab_listone import render_tab_listone

SCOUT_VIEWS: list[str] = ["Calciatori", "Squadre", "Allenatori", "Infermeria", "Advisor"]


def render_tab_scout(ctx: AppContext) -> None:
    pending = st.session_state.pop("pending_scout_view", None)
    if pending in SCOUT_VIEWS:
        st.session_state["scout_view_mode"] = pending
    view = st.radio(
        "Vista Scout",
        options=SCOUT_VIEWS,
        index=0,
        horizontal=True,
        key="scout_view_mode",
        label_visibility="collapsed",
    )

    slot = st.empty()
    with slot.container(key=f"scout_slot_{view.lower()}"):
        if view == "Infermeria":
            render_tab_injuries(
                master_df=ctx.master_df,
                roster_data=ctx.roster_data,
                active_team=ctx.active_team,
                all_rostered_names=ctx.league_summary["all_rostered_names"],
                infortuni_path=ctx.infortuni_path,
                parquet_path=None if ctx.is_demo_mode else ctx.parquet_path,
                is_demo_mode=ctx.is_demo_mode,
                on_data_updated=ctx.clear_caches,
            )
        elif view == "Advisor":
            render_tab_advisor(
                master_df=ctx.master_df,
                roster_data=ctx.roster_data,
                active_team=ctx.active_team,
                modificatore_difesa=ctx.modificatore_difesa,
                calendario_path=ctx.calendario_path,
                rigoristi_path=ctx.rigoristi_path,
                parquet_path=None if ctx.is_demo_mode else ctx.parquet_path,
                is_demo_mode=ctx.is_demo_mode,
                on_data_updated=ctx.clear_caches,
            )
        else:
            render_tab_listone(
                master_df=ctx.master_df,
                all_rostered_names=ctx.league_summary["all_rostered_names"],
                default_budget=int(ctx.roster_data.get("budget_asta", 500)),
                changelog_path=ctx.changelog_path,
                is_demo_mode=ctx.is_demo_mode,
                calendario_path=ctx.calendario_path,
                only_view=view,
            )
