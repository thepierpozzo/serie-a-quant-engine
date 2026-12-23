"""Tab `Scout` OLED v5.0 Fase 4: selettore listone (`Calciatori` / `Allenatori` / `Squadre`) + utility."""

from __future__ import annotations

import html

import streamlit as st

from app.app_context import AppContext, open_momentum
from app.tab_advisor import render_tab_advisor
from app.tab_calendar import render_calendar_view
from app.tab_injuries import render_tab_injuries
from app.tab_listone import render_tab_listone

SCOUT_LISTONE_OPTIONS: list[str] = ["Calciatori", "Allenatori", "Squadre", "Calendario"]
SCOUT_UTILITY_OPTIONS: tuple[str, ...] = ("Infermeria", "Advisor")


def _clear_utility_view() -> None:
    st.session_state["scout_utility_view"] = None


def _open_utility_view(name: str) -> None:
    st.session_state["scout_utility_view"] = name


def _open_settings() -> None:
    st.session_state["show_settings"] = True


def render_tab_scout(ctx: AppContext) -> None:
    pending = st.session_state.pop("pending_scout_view", None)
    if pending in SCOUT_LISTONE_OPTIONS:
        st.session_state["scout_listone_select"] = pending
        st.session_state["scout_utility_view"] = None
    elif pending in SCOUT_UTILITY_OPTIONS:
        st.session_state["scout_utility_view"] = pending

    if st.session_state.get("scout_listone_select") not in SCOUT_LISTONE_OPTIONS:
        st.session_state["scout_listone_select"] = "Calciatori"

    utility_view = st.session_state.get("scout_utility_view")
    if utility_view not in SCOUT_UTILITY_OPTIONS:
        utility_view = None

    # Header OLED compatto: selettore listone a sinistra, pillole Momentum/Infermeria/Advisor + ⚙️ a destra
    c_sel, c_gap, c_mom, c_inf, c_adv, c_gear = st.columns(
        [1.65, 1.35, 1.25, 0.95, 0.85, 0.45],
        vertical_alignment="center",
    )
    _ = c_gap
    with c_sel:
        listone_choice = st.selectbox(
            "Scegli il listone",
            options=SCOUT_LISTONE_OPTIONS,
            key="scout_listone_select",
            label_visibility="collapsed",
            on_change=_clear_utility_view,
        )
    with c_mom:
        st.button(
            "🔥 Momentum",
            key="scout_open_momentum_btn",
            width="stretch",
            on_click=open_momentum,
            args=("scout",),
        )
    with c_inf:
        st.button(
            "Infermeria",
            key="scout_open_infermeria_btn",
            type="primary" if utility_view == "Infermeria" else "secondary",
            width="stretch",
            on_click=_open_utility_view,
            args=("Infermeria",),
        )
    with c_adv:
        st.button(
            "Advisor",
            key="scout_open_advisor_btn",
            type="primary" if utility_view == "Advisor" else "secondary",
            width="stretch",
            on_click=_open_utility_view,
            args=("Advisor",),
        )
    with c_gear:
        st.button(
            "⚙️",
            key="scout_settings_btn",
            help="Impostazioni",
            on_click=_open_settings,
        )

    mode_lbl = "DEMO" if ctx.is_demo_mode else "AGGIORNATO"
    st.markdown(
        '<div class="q-scout-hdr-meta">'
        '<span class="q-classic-pill-blue">CLASSIC</span>'
        f"<span>{html.escape(mode_lbl)} &middot; G{int(ctx.current_g)}</span>"
        "</div>",
        unsafe_allow_html=True,
    )

    league_size = max(4, len(ctx.roster_data.get("rose", {}) or {}) or 8)
    slot_key = f"scout_slot_{(utility_view or listone_choice).lower()}"
    slot = st.empty()
    with slot.container(key=slot_key):
        if utility_view in SCOUT_UTILITY_OPTIONS:
            st.button(
                "← Torna a Scout",
                key="scout_back_from_utility_btn",
                on_click=_clear_utility_view,
            )
            if utility_view == "Infermeria":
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
            else:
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
        elif listone_choice == "Calendario":
            render_calendar_view(ctx)
        else:
            render_tab_listone(
                master_df=ctx.master_df,
                all_rostered_names=ctx.league_summary["all_rostered_names"],
                default_budget=int(ctx.roster_data.get("budget_asta", 500)),
                changelog_path=ctx.changelog_path,
                is_demo_mode=ctx.is_demo_mode,
                calendario_path=ctx.calendario_path,
                only_view=listone_choice,
                current_g=int(ctx.current_g),
                league_size=league_size,
            )
