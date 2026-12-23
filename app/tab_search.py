"""Tab `Ricerca` OLED v5.0 Fase 5: ricerca globale unificata con azioni rapide."""

from __future__ import annotations

import datetime as dt
import html
from typing import Any

import pandas as pd
import streamlit as st

from app.app_context import AppContext, go_to_tab
from app.player_card import render_player_card
from app.ui_theme import (
    ROLE_NAMES_PLURAL,
    build_scout_player_row_html,
    render_empty_state,
    render_scout_player_list,
)
from engine.coaches import attach_fia_column, format_fia_signed, load_coaches_registry, normalize_fia_value
from engine.global_search import search_global_entities
from engine.ingestion import DEFAULT_VOTI_DIR, load_voti_giornate
from engine.metrics import DEFAULT_COACHES_MAP_PATH
from engine.player_profile import enrich_classic_stats_columns
from engine.watchlists import (
    DEFAULT_WATCHLISTS_PATH,
    add_player_to_watchlist,
    create_empty_watchlists,
    create_watchlist,
    load_watchlists,
    save_watchlists,
)

MAX_RECENT_SEARCHES = 5
MAX_PLAYER_RESULTS = 24
MAX_CLUB_RESULTS = 6
MAX_COACH_RESULTS = 6

_MAGNIFIER_SVG = (
    '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" '
    'xmlns="http://www.w3.org/2000/svg">'
    '<circle cx="11" cy="11" r="7.5" stroke="#38BDF8" stroke-width="2"/>'
    '<path d="m20 20-3.8-3.8" stroke="#38BDF8" stroke-width="2" stroke-linecap="round"/>'
    "</svg>"
)


@st.cache_data(show_spinner=False)
def _load_voti_cached(voti_dir_str: str) -> pd.DataFrame:
    try:
        return load_voti_giornate(voti_dir_str)
    except Exception:
        return pd.DataFrame()


def _open_settings() -> None:
    st.session_state["show_settings"] = True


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


def _apply_recent_query(term: str) -> None:
    st.session_state["pending_global_search_q"] = term


def _clear_recent_queries() -> None:
    st.session_state["recent_searches"] = []


def _record_recent_query(query: str) -> None:
    q = str(query or "").strip()
    if len(q) < 2:
        return
    existing = [str(x) for x in (st.session_state.get("recent_searches") or []) if str(x).strip()]
    updated = [q] + [x for x in existing if x.lower() != q.lower()]
    st.session_state["recent_searches"] = updated[:MAX_RECENT_SEARCHES]


def _add_player_to_watchlists(player_name: str, is_demo: bool) -> str:
    """Aggiunge `player_name` alla prima lista `Osservati` (crea `Preferiti` se vuota)."""
    if is_demo:
        if "demo_watchlists" not in st.session_state:
            st.session_state["demo_watchlists"] = create_empty_watchlists()
        wl_data = st.session_state["demo_watchlists"]
    else:
        wl_data = load_watchlists(DEFAULT_WATCHLISTS_PATH)

    list_names = list(wl_data.get("lists", {}).keys())
    if not list_names:
        target_list = "Preferiti"
        wl_data = create_watchlist(wl_data, target_list)
    else:
        target_list = list_names[0]

    updated = add_player_to_watchlist(wl_data, target_list, player_name)
    if is_demo:
        st.session_state["demo_watchlists"] = updated
    else:
        save_watchlists(updated, path=DEFAULT_WATCHLISTS_PATH)
    return target_list


def _open_compare_player(player_name: str) -> None:
    st.session_state["cmp_role_filter"] = "Tutti"
    st.session_state["cmp_player_a"] = player_name
    go_to_tab("Home", home_tool="confronta")


def _focus_player_profile(player_name: str) -> None:
    st.session_state["search_focused_player"] = player_name


def _clear_focused_player() -> None:
    st.session_state["search_focused_player"] = None


def _fmt(row: dict[str, Any], key: str, spec: str = ".2f") -> str:
    try:
        val = float(row.get(key))
    except (TypeError, ValueError):
        return "—"
    return "—" if pd.isna(val) else format(val, spec)


def _format_header_timestamp(ctx: AppContext) -> str:
    if not ctx.is_demo_mode and ctx.parquet_path.exists():
        ts = dt.datetime.fromtimestamp(ctx.parquet_path.stat().st_mtime)
        return f"Aggiornato al {ts.strftime('%d/%m')} ore {ts.strftime('%H.%M')}"
    return f"Aggiornato · G{int(ctx.current_g)}"


def _render_section_header(title: str, count: int, extra_pill: str = "") -> None:
    extra_html = (
        f'<span class="q-home-badge">{html.escape(extra_pill)}</span>'
        if extra_pill
        else ""
    )
    st.markdown(
        '<div class="q-search-sec-head">'
        f'<span class="q-search-sec-title">{html.escape(title)}</span>'
        f'<span class="q-search-count-pill">{int(count)}</span>'
        f"{extra_html}"
        "</div>",
        unsafe_allow_html=True,
    )


def render_tab_search(ctx: AppContext) -> None:
    """Renderizza la tab `Ricerca` OLED minimalista."""
    updated_txt = _format_header_timestamp(ctx)
    c_hdr, c_gear = st.columns([8, 1], vertical_alignment="center")
    with c_hdr:
        st.markdown(
            '<div class="q-search-header-row">'
            '<span class="q-search-title">Ricerca</span>'
            '<span class="q-search-divider">|</span>'
            f'<span class="q-search-updated">{html.escape(updated_txt)}</span>'
            "</div>"
            '<div class="q-search-badge-row">'
            '<span class="q-classic-pill-blue">CLASSIC</span>'
            "</div>",
            unsafe_allow_html=True,
        )
    with c_gear:
        st.button("⚙️", key="search_settings_btn", help="Impostazioni", on_click=_open_settings)

    pending_q = st.session_state.pop("pending_global_search_q", None)
    if pending_q is not None:
        st.session_state["global_search_q"] = str(pending_q)

    with st.container(key="search_bar_wrap"):
        query = st.text_input(
            "Cerca",
            placeholder="Cerca giocatori, squadre, ruoli...",
            key="global_search_q",
            label_visibility="collapsed",
        )

    q_clean = str(query or "").strip()
    prev_q = str(st.session_state.get("_search_last_q") or "")
    if q_clean != prev_q:
        st.session_state["_search_last_q"] = q_clean
        st.session_state["search_focused_player"] = None

    # ── Stato vuoto ─────────────────────────────────────────────────────────
    if not q_clean:
        st.session_state["search_focused_player"] = None
        st.markdown(
            '<div class="q-search-empty-card">'
            f'<div class="q-search-empty-icon">{_MAGNIFIER_SVG}</div>'
            '<div class="q-search-empty-title">Trova chi cerchi, con i dati che contano</div>'
            '<p class="q-search-empty-sub">'
            "Cerca per nome, squadra o ruolo e accedi a profili completi: "
            "fantamedia, media voto, presenze e rendimento aggiornato giornata dopo giornata."
            "</p>"
            "</div>",
            unsafe_allow_html=True,
        )

        recents = [str(x) for x in (st.session_state.get("recent_searches") or []) if str(x).strip()]
        if recents:
            r_hdr, r_clr = st.columns([5, 1], vertical_alignment="center")
            with r_hdr:
                st.markdown('<div class="q-home-section-title">Ricerche recenti</div>', unsafe_allow_html=True)
            with r_clr:
                st.button(
                    "Pulisci",
                    key="clear_recent_searches_btn",
                    width="stretch",
                    on_click=_clear_recent_queries,
                )
            p_cols = st.columns(min(5, len(recents)))
            for idx, term in enumerate(recents[:MAX_RECENT_SEARCHES]):
                with p_cols[idx % len(p_cols)]:
                    st.button(
                        term,
                        key=f"recent_search_btn_{idx}",
                        width="stretch",
                        on_click=_apply_recent_query,
                        args=(term,),
                    )
        return

    # ── Stato risultati ─────────────────────────────────────────────────────
    _record_recent_query(q_clean)
    work_df = enrich_classic_stats_columns(ctx.master_df.copy(), current_g=ctx.current_g)
    work_df = attach_fia_column(work_df)
    voti_df = pd.DataFrame() if ctx.is_demo_mode else _load_voti_cached(str(DEFAULT_VOTI_DIR))

    # Profilo completo inline con rientro ai risultati
    focused_name = str(st.session_state.get("search_focused_player") or "").strip()
    if focused_name and "Nome" in work_df.columns:
        hit_df = work_df[work_df["Nome"].astype(str) == focused_name]
        if not hit_df.empty:
            st.button(
                "← Torna ai risultati",
                key="search_back_to_results_btn",
                on_click=_clear_focused_player,
            )
            render_player_card(hit_df.iloc[0], voti_giornate_df=voti_df, current_g=ctx.current_g)
            a_cmp, a_wl = st.columns(2)
            with a_cmp:
                st.button(
                    "Confronta 1 vs 1",
                    key="search_detail_compare_btn",
                    width="stretch",
                    on_click=_open_compare_player,
                    args=(focused_name,),
                )
            with a_wl:
                if st.button("+ Osservati", key="search_detail_watchlist_btn", width="stretch"):
                    wl_name = _add_player_to_watchlists(focused_name, ctx.is_demo_mode)
                    st.toast(f"{focused_name} aggiunto a '{wl_name}'.")
            return
        st.session_state["search_focused_player"] = None

    registry = load_coaches_registry(
        coaches_map_path=None if ctx.is_demo_mode else DEFAULT_COACHES_MAP_PATH
    )
    res = search_global_entities(
        query=q_clean,
        master_df=work_df,
        coaches_registry=registry,
        limit_players=MAX_PLAYER_RESULTS,
        limit_teams=MAX_CLUB_RESULTS,
        limit_coaches=MAX_COACH_RESULTS,
    )
    players: pd.DataFrame = res["players"]
    clubs: list[str] = res["teams"]
    coaches: list[dict[str, Any]] = res["coaches"]
    matched_role: str | None = res["matched_role"]

    if players.empty and not clubs and not coaches:
        render_empty_state(
            "",
            f"Nessun risultato per '{q_clean}'",
            "Prova con un altro nome, una squadra Serie A o un ruolo (es. attaccanti, portieri).",
        )
        return

    # 1. Calciatori
    if not players.empty:
        role_hint = ROLE_NAMES_PLURAL.get(matched_role, "") if matched_role else ""
        _render_section_header("Calciatori", len(players), extra_pill=role_hint)

        names = players["Nome"].astype(str).tolist()
        if st.session_state.get("global_search_player") not in names:
            st.session_state["global_search_player"] = names[0]

        c_sel, c_prof, c_cmp, c_wl = st.columns([2.4, 1.15, 1.15, 1.0], vertical_alignment="center")
        with c_sel:
            picked = st.selectbox(
                "Giocatore",
                options=names,
                key="global_search_player",
                label_visibility="collapsed",
            )
        with c_prof:
            st.button(
                "Profilo completo",
                key="search_open_profile_btn",
                type="primary",
                width="stretch",
                on_click=_focus_player_profile,
                args=(picked,),
            )
        with c_cmp:
            st.button(
                "Confronta 1 vs 1",
                key="search_compare_player_btn",
                width="stretch",
                on_click=_open_compare_player,
                args=(picked,),
            )
        with c_wl:
            if st.button("+ Osservati", key="search_add_watchlist_btn", width="stretch"):
                wl_name = _add_player_to_watchlists(str(picked), ctx.is_demo_mode)
                st.toast(f"{picked} aggiunto a '{wl_name}'.")

        rows_html: list[str] = []
        for rec in players.to_dict(orient="records"):
            pv_val = int(round(float(rec.get("PV", 0) or 0)))
            rows_html.append(
                build_scout_player_row_html(
                    nome=str(rec.get("Nome", "")),
                    ruolo=str(rec.get("R", "")),
                    squadra=str(rec.get("Squadra", "")),
                    stat1_label="FM",
                    stat1_val=_fmt(rec, "FM"),
                    stat2_label="MV",
                    stat2_val=_fmt(rec, "MV"),
                    main_val=_fmt(rec, "Overall", ".1f"),
                    main_label="OVERALL",
                    badges=[f"PV {pv_val}"],
                    is_selected=(str(rec.get("Nome", "")) == str(picked)),
                )
            )
        render_scout_player_list(rows_html)

    # 2. Squadre
    if clubs:
        _render_section_header("Squadre", len(clubs))
        cols = st.columns(min(3, len(clubs)))
        for i, team in enumerate(clubs):
            with cols[i % len(cols)]:
                st.markdown(
                    '<div class="q-search-entity-card">'
                    '<div class="q-search-entity-main">'
                    f'<div class="q-search-entity-name">{html.escape(team)}</div>'
                    '<div class="q-search-entity-sub">Club Serie A</div>'
                    "</div>"
                    '<span class="q-classic-pill-blue">CLUB</span>'
                    "</div>",
                    unsafe_allow_html=True,
                )
                st.button(
                    f"Apri {team}",
                    key=f"search_team_{i}",
                    width="stretch",
                    on_click=_open_team,
                    args=(team,),
                )

    # 3. Allenatori
    if coaches:
        _render_section_header("Allenatori", len(coaches))
        cols = st.columns(min(3, len(coaches)))
        for i, c_info in enumerate(coaches):
            c_name = str(c_info.get("coach_name") or "—")
            c_team = str(c_info.get("team") or "—")
            c_mod = str(c_info.get("module") or "—")
            fia_val = normalize_fia_value(c_info.get("fia", 0.0))
            fia_txt = format_fia_signed(fia_val)
            fia_color = "#22C55E" if fia_val >= 0.05 else ("#EF4444" if fia_val <= -0.05 else "#9CA3AF")
            with cols[i % len(cols)]:
                st.markdown(
                    '<div class="q-search-entity-card">'
                    '<div class="q-search-entity-main">'
                    f'<div class="q-search-entity-name">{html.escape(c_name)}</div>'
                    f'<div class="q-search-entity-sub">{html.escape(c_team)} &middot; {html.escape(c_mod)}</div>'
                    "</div>"
                    f'<span class="q-search-entity-fia" style="color:{fia_color};">FIA {html.escape(fia_txt)}</span>'
                    "</div>",
                    unsafe_allow_html=True,
                )
                st.button(
                    f"Apri {c_name}",
                    key=f"search_coach_{i}",
                    width="stretch",
                    on_click=_open_coach,
                    args=(c_team,),
                )
