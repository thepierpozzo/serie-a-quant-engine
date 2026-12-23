"""Tab `Rose` v5.0 Fase 2: Hub `Le mie squadre` -> Dettaglio (`Formazione` | `Rosa` | `Analisi Lega`)."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from app.app_context import VIEW_ROSE_BUILDER, VIEW_ROSE_OVERVIEW, AppContext, go_to_tab
from app.session_profile import register_league_use
from engine.ingestion import DATA_ROSTERS_DIR
from engine.live_auction import create_scratch_auction_state, get_auction_state_path, save_auction_state
from engine.lineup_optimizer import extract_team_player_names
from app.tab_lineup import render_tab_lineup
from app.tab_rosters import (
    render_league_analysis_view,
    render_manual_league_builder_view,
    render_team_roster_view,
)
from app.ui_theme import build_shield_svg, render_empty_state
from engine.user_profile import get_top_used_leagues


def _open_league_detail(stem: str, is_demo: bool) -> None:
    register_league_use(is_demo, stem)
    st.session_state["pending_league_select"] = stem
    st.session_state["pending_team_reset"] = True
    st.session_state["rose_screen"] = "detail"
    st.session_state["rose_detail_tab"] = "formazione"


def _open_new_league_builder() -> None:
    st.session_state.pop("manual_league_draft", None)
    st.session_state.pop("mb_quick_edit_mode", None)
    st.session_state["rose_screen"] = "builder"


def _back_to_hub() -> None:
    st.session_state["rose_screen"] = "hub"


def _render_add_tile() -> None:
    with st.container(key="rose_tile_add_new"):
        st.markdown(
            '<div class="q-my-team-tile q-my-team-tile-add">'
            '<div class="q-my-team-tile-plus">+</div>'
            '<div class="q-my-team-tile-team">Aggiungi</div>'
            '<div class="q-my-team-tile-league">Nuova lega Classic</div>'
            "</div>",
            unsafe_allow_html=True,
        )
        st.button(
            "+ Aggiungi",
            key="rose_hub_add_league_btn",
            width="stretch",
            on_click=_open_new_league_builder,
        )


def render_my_teams_hub(
    leagues: list[dict[str, Any]],
    profile: dict[str, Any],
    is_demo: bool,
) -> None:
    """Hub `Le mie squadre`: Hero Card centrata + griglia 2 colonne equal-height + `+ Aggiungi`."""
    st.markdown('<div class="q-home-name">Le mie squadre</div>', unsafe_allow_html=True)

    if not leagues:
        render_empty_state(
            "",
            "Nessuna squadra configurata",
            "Crea la tua prima lega Classic o importa un Excel per sbloccare Formazione, Rosa e Analisi.",
        )
        c_l, c_mid, c_r = st.columns([1, 1.4, 1])
        _ = (c_l, c_r)
        with c_mid:
            _render_add_tile()
        return

    by_stem = {str(lg["stem"]): lg for lg in leagues}
    ordered_stems = get_top_used_leagues(list(by_stem.keys()), profile, limit=len(by_stem))
    hero_stem = ordered_stems[0]
    hero = by_stem[hero_stem]
    other_stems = ordered_stems[1:]

    hero_team = html.escape(str(hero.get("team") or "—"))
    hero_league = html.escape(str(hero.get("league_name") or hero_stem))
    hero_players = int(hero.get("players", 0) or 0)
    shield_lg = build_shield_svg(accent="#38BDF8", size=34)

    with st.container(key=f"rose_hero_{hero_stem}"):
        st.markdown(
            '<div class="q-my-teams-star" aria-hidden="true">★</div>'
            '<div class="q-my-teams-hero">'
            '<div class="q-my-teams-hero-top">'
            '<span class="q-classic-pill-blue">CLASSIC</span>'
            "</div>"
            f'<div class="q-shield-badge">{shield_lg}</div>'
            f'<div class="q-my-teams-hero-team">{hero_team}</div>'
            f'<div class="q-my-teams-hero-league">{hero_league}</div>'
            f'<div class="q-my-teams-hero-meta">{hero_players} giocatori in rosa</div>'
            "</div>",
            unsafe_allow_html=True,
        )
        st.button(
            str(hero.get("team") or hero_stem),
            key=f"rose_hero_btn_{hero_stem}",
            width="stretch",
            on_click=_open_league_detail,
            args=(hero_stem, is_demo),
        )

    # Griglia 2 colonne equal-height sotto la Hero Card: altre leghe + `+ Aggiungi`
    tile_items: list[tuple[str, dict[str, Any] | None]] = [(s, by_stem[s]) for s in other_stems]
    tile_items.append(("__add__", None))
    shield_sm = build_shield_svg(accent="#22C55E", size=26)

    for i in range(0, len(tile_items), 2):
        pair = tile_items[i : i + 2]
        cols = st.columns(2)
        for col, (stem, lg) in zip(cols, pair):
            with col:
                if lg is None:
                    _render_add_tile()
                else:
                    t_nm = html.escape(str(lg.get("team") or "—"))
                    l_nm = html.escape(str(lg.get("league_name") or stem))
                    with st.container(key=f"rose_tile_{stem}"):
                        st.markdown(
                            '<div class="q-my-team-tile">'
                            '<div class="q-my-team-tile-top">'
                            '<span class="q-classic-pill-blue">CLASSIC</span>'
                            "</div>"
                            f'<div class="q-shield-badge q-shield-badge-sm">{shield_sm}</div>'
                            f'<div class="q-my-team-tile-team">{t_nm}</div>'
                            f'<div class="q-my-team-tile-league">{l_nm}</div>'
                            "</div>",
                            unsafe_allow_html=True,
                        )
                        st.button(
                            str(lg.get("team") or stem),
                            key=f"rose_tile_btn_{stem}",
                            width="stretch",
                            on_click=_open_league_detail,
                            args=(stem, is_demo),
                        )


def render_tab_rose(ctx: AppContext) -> None:
    """Router della tab `Rose`: `hub` (`Le mie squadre`), `detail` (3 viste) o `builder`."""
    pending = st.session_state.pop("pending_rosters_view", None)
    if pending == VIEW_ROSE_BUILDER:
        st.session_state["rose_screen"] = "builder"
    elif pending == VIEW_ROSE_OVERVIEW:
        st.session_state["rose_screen"] = "detail"
        st.session_state["rose_detail_tab"] = "rosa"

    screen = str(st.session_state.get("rose_screen") or "hub")

    if screen == "builder":
        st.button("← Le mie squadre", key="rose_builder_back_btn", on_click=_back_to_hub)
        render_manual_league_builder_view(
            master_df=ctx.master_df,
            roster_data=ctx.roster_data,
            roster_path=ctx.selected_roster_path,
            on_rosters_changed=ctx.clear_caches,
            is_demo_mode=ctx.is_demo_mode,
            all_roster_files=ctx.roster_files,
            can_save_first_live_league=ctx.can_save_first_live_league,
        )
        return

    if screen != "detail":
        render_my_teams_hub(ctx.leagues, ctx.profile, ctx.is_demo_mode)
        return

    # ── Dettaglio Squadra ───────────────────────────────────────────────────
    next_g = min(int(ctx.current_g) + 1, 38)
    league_name = str(
        ctx.roster_data.get("nome_lega")
        or ctx.roster_data.get("league_name")
        or ctx.league_stem
    )
    c_back, c_title = st.columns([1.8, 5.2], vertical_alignment="center")
    with c_back:
        st.button("← Le mie squadre", key="rose_back_to_hub_btn", on_click=_back_to_hub)
    with c_title:
        st.markdown(
            '<div class="q-team-detail-hdr">'
            f'<span class="q-team-detail-name">{html.escape(ctx.active_team)}</span>'
            '<span class="q-classic-pill-blue">CLASSIC</span>'
            f'<span class="q-team-detail-meta">{html.escape(league_name)}</span>'
            "</div>",
            unsafe_allow_html=True,
        )

    opt_form = f"Formazione {next_g}ª"
    opt_rosa = "Rosa"
    opt_lega = "Analisi Lega"
    tab_options = [opt_form, opt_rosa, opt_lega]

    pending_detail = st.session_state.pop("rose_detail_tab", None)
    if pending_detail == "rosa":
        st.session_state["rose_detail_radio"] = opt_rosa
    elif pending_detail == "analisi":
        st.session_state["rose_detail_radio"] = opt_lega
    elif pending_detail == "formazione" or st.session_state.get("rose_detail_radio") not in tab_options:
        st.session_state["rose_detail_radio"] = opt_form

    # Se la squadra attiva è vuota (0 giocatori), mostra il bivio chiaro
    if len(extract_team_player_names(ctx.roster_data, ctx.active_team)) == 0:
        st.markdown("#### La tua squadra è ancora vuota")
        bv1, bv2 = st.columns(2)
        with bv1:
            st.markdown(
                '<div class="q-bivio-card">'
                '<div class="q-bivio-card-title">✏️ Inserisci rosa manualmente</div>'
                '<p class="q-bivio-card-sub">Apri il compositore guidato per aggiungere i giocatori già presenti in rosa.</p>'
                "</div>",
                unsafe_allow_html=True,
            )
            if st.button("Inserisci rosa manualmente", key="rose_empty_manual_btn", width="stretch"):
                st.session_state["rose_screen"] = "builder"
                st.rerun()
        with bv2:
            st.markdown(
                '<div class="q-bivio-card">'
                '<div class="q-bivio-card-title">🔨 Vai all\'Asta da 0</div>'
                '<p class="q-bivio-card-sub">Avvia subito l\'asta live con salvataggio atomico e analizzatore Max Bid dinamico.</p>'
                "</div>",
                unsafe_allow_html=True,
            )
            if st.button("Vai all'Asta da 0", key="rose_empty_scratch_btn", type="primary", width="stretch"):
                s_state = create_scratch_auction_state(
                    league_slug=ctx.league_stem,
                    team_name=ctx.active_team,
                    initial_budget=int(ctx.roster_data.get("budget_asta", 500) or 500),
                    n_teams=max(2, len(ctx.roster_data.get("rose", {}))),
                )
                if ctx.is_demo_mode:
                    st.session_state[f"demo_scratch_state_{ctx.league_stem}_{ctx.active_team}"] = s_state
                else:
                    save_auction_state(s_state, get_auction_state_path(ctx.league_stem, DATA_ROSTERS_DIR))
                go_to_tab("Home", home_tool="asta")
                st.rerun()
        st.divider()

    selected_detail = st.radio(
        "Sezione Squadra",
        options=tab_options,
        horizontal=True,
        key="rose_detail_radio",
        label_visibility="collapsed",
    )

    slot = st.empty()
    slug = "formazione" if selected_detail == opt_form else ("rosa" if selected_detail == opt_rosa else "analisi")
    with slot.container(key=f"rose_detail_slot_{slug}"):
        if selected_detail == opt_form:
            render_tab_lineup(
                master_df=ctx.master_df,
                roster_data=ctx.roster_data,
                active_team=ctx.active_team,
                modificatore_difesa=ctx.modificatore_difesa,
                calendario_path=ctx.calendario_path,
                is_demo_mode=ctx.is_demo_mode,
                next_g=next_g,
                show_header=False,
                infortuni_path=ctx.infortuni_path,
            )
        elif selected_detail == opt_rosa:
            render_team_roster_view(
                master_df=ctx.master_df,
                roster_data=ctx.roster_data,
                roster_path=ctx.selected_roster_path,
                active_team=ctx.active_team,
                on_rosters_changed=ctx.clear_caches,
                is_demo_mode=ctx.is_demo_mode,
            )
        else:
            render_league_analysis_view(
                master_df=ctx.master_df,
                roster_data=ctx.roster_data,
                roster_path=ctx.selected_roster_path,
                active_team=ctx.active_team,
                league_summary=ctx.league_summary,
                on_rosters_changed=ctx.clear_caches,
                is_demo_mode=ctx.is_demo_mode,
            )
