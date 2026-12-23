"""Home Hub OLED: profilo, citazione del giorno, Strumenti e Le tue rose."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import streamlit as st

from app.app_context import AppContext, check_freshness_cached, go_to_tab, open_momentum, open_rose_view
from app.session_profile import register_league_use, update_manager_name
from app.tab_listone import render_tab_listone
from app.tab_repair import render_tab_repair
from app.tab_trades import render_tab_trades
from app.ui_theme import render_empty_state
from engine.ingestion import DEFAULT_VOTI_DIR, load_voti_giornate
from engine.momentum import build_momentum_boards, compute_momentum_highlights
from engine.user_profile import get_top_used_leagues, pick_random_quote


@st.cache_data(show_spinner=False)
def _load_voti_for_home(voti_dir_str: str) -> pd.DataFrame:
    try:
        return load_voti_giornate(voti_dir_str)
    except Exception:
        return pd.DataFrame()


def _open_setup_wizard() -> None:
    st.session_state["open_setup_wizard"] = True


def _render_update_banner(ctx: AppContext) -> None:
    if ctx.is_demo_mode or ctx.force_demo_env:
        return
    try:
        fresh = check_freshness_cached(str(ctx.data_dir / "raw"), int(ctx.current_g))
    except Exception:
        return
    if fresh.get("status") != "missing_votes" and not fresh.get("internal_gaps"):
        return
    msg = html.escape(str(fresh.get("message") or "Sono disponibili nuove giornate di voti."))
    c_msg, c_btn = st.columns([4.6, 1.4], vertical_alignment="center")
    with c_msg:
        st.markdown(
            '<div class="q-update-banner">'
            '<div class="q-update-banner-title">Aggiornamento voti disponibile</div>'
            f'<p class="q-update-banner-msg">{msg}</p>'
            "</div>",
            unsafe_allow_html=True,
        )
    with c_btn:
        st.button(
            "Carica voti ora",
            key="home_load_voti_btn",
            type="primary",
            width="stretch",
            on_click=_open_setup_wizard,
        )

TOOLS: list[dict[str, str]] = [
    {"slug": "asta", "title": "Asta Live", "sub": "War Room, Max Bid e tagli consigliati", "ico": "AL"},
    {"slug": "scambia", "title": "Scambia", "sub": "Radar proposte e simulatore", "ico": "SC"},
    {"slug": "osservati", "title": "Osservati", "sub": "Le tue liste di giocatori", "ico": "OS"},
    {"slug": "confronta", "title": "Confronta", "sub": "Confronto diretto 1 vs 1", "ico": "VS"},
]
TOOL_TITLES: dict[str, str] = {t["slug"]: t["title"] for t in TOOLS}


def _open_tool(slug: str) -> None:
    st.session_state["home_tool"] = slug
    st.session_state["show_settings"] = False


def _open_settings() -> None:
    st.session_state["show_settings"] = True


def _activate_league(stem: str, is_demo: bool) -> None:
    register_league_use(is_demo, stem)
    st.session_state["pending_league_select"] = stem
    st.session_state["pending_team_reset"] = True
    open_rose_view(screen="detail", detail_tab="formazione")


def _save_name_from_prompt(is_demo: bool) -> None:
    name = str(st.session_state.get("home_name_input", "") or "").strip()
    if name:
        update_manager_name(is_demo, name)


def _render_name_prompt(ctx: AppContext) -> None:
    if ctx.force_demo_env or str(ctx.profile.get("manager_name") or "").strip():
        return
    with st.container(border=True, key="name_prompt_card"):
        st.markdown(
            '<div class="q-name-prompt-title">Come ti chiami, Mister?</div>'
            '<div class="q-name-prompt-sub">Il nome resta salvato solo in locale su questo computer.</div>',
            unsafe_allow_html=True,
        )
        c_in, c_btn = st.columns([4, 1.2], vertical_alignment="bottom")
        with c_in:
            st.text_input(
                "Nome Fantallenatore",
                placeholder="Il tuo nome",
                key="home_name_input",
                label_visibility="collapsed",
            )
        with c_btn:
            st.button(
                "Salva nome",
                key="home_save_name_btn",
                width="stretch",
                on_click=_save_name_from_prompt,
                args=(ctx.is_demo_mode,),
            )


def _render_header(ctx: AppContext) -> None:
    name = ctx.manager_name
    initial = html.escape((name[:1] or "F").upper())
    badge = "Demo Mode" if ctx.is_demo_mode else f"Live · G{int(ctx.current_g)}"
    c_id, c_gear = st.columns([8, 1], vertical_alignment="center")
    with c_id:
        st.markdown(
            '<div class="q-home-header">'
            f'<div class="q-home-avatar">{initial}</div>'
            "<div>"
            f'<div class="q-home-name">{html.escape(name)}</div>'
            f'<span class="q-home-sub">{html.escape(badge)}</span>'
            "</div></div>",
            unsafe_allow_html=True,
        )
    with c_gear:
        st.button("⚙️", key="home_settings_btn", help="Impostazioni", on_click=_open_settings)


def _render_quote() -> None:
    quote = st.session_state.get("home_quote")
    if not (isinstance(quote, tuple) and len(quote) == 2):
        quote = pick_random_quote()
        st.session_state["home_quote"] = quote
    text, author = quote
    st.markdown(
        '<div class="q-quote">'
        f'<div class="q-quote-text">“{html.escape(str(text))}”</div>'
        f'<div class="q-quote-author">— {html.escape(str(author))}</div>'
        "</div>",
        unsafe_allow_html=True,
    )


def _render_tools() -> None:
    st.markdown('<div class="q-home-section-title">Strumenti</div>', unsafe_allow_html=True)
    cols = st.columns(len(TOOLS))
    for col, tool in zip(cols, TOOLS):
        with col:
            with st.container(key=f"tool_card_{tool['slug']}"):
                st.markdown(
                    '<div class="q-home-card">'
                    f'<div class="q-home-card-ico">{html.escape(tool["ico"])}</div>'
                    f'<div class="q-home-card-title">{html.escape(tool["title"])}</div>'
                    f'<div class="q-home-card-sub">{html.escape(tool["sub"])}</div>'
                    "</div>",
                    unsafe_allow_html=True,
                )
                st.button(
                    tool["title"],
                    key=f"tool_{tool['slug']}",
                    width="stretch",
                    on_click=_open_tool,
                    args=(tool["slug"],),
                )


def render_my_rosters_section(
    leagues: list[dict[str, Any]],
    profile: dict[str, Any],
    is_demo: bool,
) -> None:
    """Sezione `Le tue rose`: top 3 leghe più usate oppure stato vuoto con `+ Inserisci`."""
    c_title, c_all = st.columns([5, 1.4], vertical_alignment="center")
    with c_title:
        st.markdown('<div class="q-home-section-title">Le tue rose</div>', unsafe_allow_html=True)
    if len(leagues) > 1:
        with c_all:
            st.button(
                "Mostra tutte ›",
                key="home_show_all_btn",
                type="tertiary",
                on_click=open_rose_view,
                kwargs={"screen": "hub"},
            )

    if not leagues:
        render_empty_state(
            "",
            "Nessuna rosa ancora",
            "Inserisci la tua prima lega per analizzare rosa, formazione e scambi.",
        )
        _, c_mid, _ = st.columns([1, 1, 1])
        with c_mid:
            st.button(
                "+ Inserisci",
                key="home_add_league_btn",
                type="primary",
                width="stretch",
                on_click=open_rose_view,
                kwargs={"builder": True},
            )
        return

    by_stem = {str(lg["stem"]): lg for lg in leagues}
    top = get_top_used_leagues(list(by_stem.keys()), profile, limit=3)
    cols = st.columns(3)
    for col, stem in zip(cols, top):
        lg = by_stem[stem]
        badge_active = " q-home-badge-active" if lg.get("is_active") else ""
        with col:
            with st.container(key=f"league_card_{stem}"):
                st.markdown(
                    '<div class="q-home-card q-home-league-card">'
                    '<div class="q-home-league-top">'
                    f'<span class="q-home-badge{badge_active}">CLASSIC</span>'
                    f'<span class="q-home-badge">{int(lg.get("players", 0))}</span>'
                    "</div>"
                    f'<div class="q-home-league-team">{html.escape(str(lg.get("team") or "—"))}</div>'
                    f'<div class="q-home-league-name">{html.escape(str(lg.get("league_name") or stem))}</div>'
                    "</div>",
                    unsafe_allow_html=True,
                )
                st.button(
                    str(lg.get("league_name") or stem),
                    key=f"home_league_{stem}",
                    width="stretch",
                    on_click=_activate_league,
                    args=(stem, is_demo),
                )


def _render_tool_page(ctx: AppContext, tool: str) -> None:
    c_back, c_title = st.columns([1.2, 6], vertical_alignment="center")
    with c_back:
        st.button("← Home", key="home_tool_back_btn", on_click=go_to_tab, args=("Home",))
    with c_title:
        st.markdown(f'<div class="q-home-name">{html.escape(TOOL_TITLES.get(tool, tool))}</div>', unsafe_allow_html=True)

    slot = st.empty()
    with slot.container(key=f"home_tool_slot_{tool}"):
        if tool == "asta":
            render_tab_repair(
                master_df=ctx.master_df,
                roster_data=ctx.roster_data,
                active_team=ctx.active_team,
                is_demo_mode=ctx.is_demo_mode,
                calendario_path=ctx.calendario_path,
                roster_path=ctx.selected_roster_path,
                on_rosters_changed=ctx.clear_caches,
                league_slug=ctx.league_stem,
            )
        elif tool == "scambia":
            render_tab_trades(
                master_df=ctx.master_df,
                roster_data=ctx.roster_data,
                active_team=ctx.active_team,
                modificatore_difesa=ctx.modificatore_difesa,
                calendario_path=ctx.calendario_path,
                roster_path=ctx.selected_roster_path,
                is_demo_mode=ctx.is_demo_mode,
                on_rosters_changed=ctx.clear_caches,
            )
        else:
            render_tab_listone(
                master_df=ctx.master_df,
                all_rostered_names=ctx.league_summary["all_rostered_names"],
                default_budget=int(ctx.roster_data.get("budget_asta", 500)),
                changelog_path=ctx.changelog_path,
                is_demo_mode=ctx.is_demo_mode,
                calendario_path=ctx.calendario_path,
                only_view="Osservati" if tool == "osservati" else "Confronto 1 vs 1",
            )


def _render_momentum_card(ctx: AppContext) -> None:
    """Card orizzontale compatta OLED `🔥 Momentum & Occasioni` con 2 micro-badge live."""
    voti_df = pd.DataFrame() if ctx.is_demo_mode else _load_voti_for_home(str(DEFAULT_VOTI_DIR))
    boards = build_momentum_boards(
        ctx.master_df,
        voti_df=voti_df,
        current_giornata=ctx.current_g,
        league_rosters=ctx.roster_data,
        active_team=ctx.active_team,
        top_n=3,
    )
    hl = compute_momentum_highlights(boards)
    badges: list[str] = []
    hot = hl.get("in_fiamme")
    if hot:
        badges.append(
            f'<span class="q-momentum-badge-hot">🔥 In fiamme: {html.escape(hot["nome"])} ({html.escape(hot["metric_value"])})</span>'
        )
    buy = hl.get("buy_low")
    if buy:
        badges.append(
            f'<span class="q-momentum-badge-buy">💎 Buy-Low: {html.escape(buy["nome"])} ({html.escape(buy["metric_value"])})</span>'
        )

    c_card, c_btn = st.columns([5.2, 1.0], vertical_alignment="center")
    with c_card:
        st.markdown(
            '<div class="q-momentum-home-card">'
            "<div>"
            '<div class="q-momentum-home-title">🔥 Momentum &amp; Occasioni</div>'
            '<div class="q-momentum-home-sub">In Fiamme, Buy-Low, Sell-High e In Calo sulla tua lega</div>'
            "</div>"
            f'<div class="q-momentum-home-badges">{"".join(badges)}</div>'
            "</div>",
            unsafe_allow_html=True,
        )
    with c_btn:
        st.button(
            "Apri ›",
            key="home_open_momentum_btn",
            width="stretch",
            on_click=open_momentum,
            args=("home",),
        )


def render_home(ctx: AppContext) -> None:
    """Schermata Home (default all'avvio)."""
    tool = st.session_state.get("home_tool")
    if tool in TOOL_TITLES:
        _render_tool_page(ctx, str(tool))
        return

    _render_name_prompt(ctx)
    _render_header(ctx)
    _render_quote()
    _render_update_banner(ctx)
    _render_tools()
    st.markdown('<div style="height:0.45rem;"></div>', unsafe_allow_html=True)
    _render_momentum_card(ctx)
    render_my_rosters_section(ctx.leagues, ctx.profile, ctx.is_demo_mode)
