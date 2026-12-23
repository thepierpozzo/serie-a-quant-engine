"""Vista OLED `🔥 Momentum & Occasioni` v5.1 Fase 1 (In Fiamme / Buy-Low / Sell-High / In Calo)."""

from __future__ import annotations

import html
from typing import Any, Callable

import pandas as pd
import streamlit as st

from app.app_context import AppContext, go_to_tab
from app.player_card import render_player_card
from app.ui_theme import (
    build_momentum_player_row_html,
    render_empty_state,
    render_scout_player_list,
)
from engine.ingestion import DEFAULT_VOTI_DIR, load_voti_giornate
from engine.momentum import build_momentum_boards, default_min_pv_for_matchday
from engine.player_profile import enrich_classic_stats_columns
from engine.scout_metrics import format_scout_indicator_value
from engine.watchlists import (
    DEFAULT_WATCHLISTS_PATH,
    add_player_to_watchlist,
    create_empty_watchlists,
    create_watchlist,
    load_watchlists,
    save_watchlists,
)

MOMENTUM_TABS: list[str] = [
    "🔥 In Fiamme",
    "💎 Buy-Low",
    "📈 Sell-High",
    "❄️ In Calo",
]
_TAB_TO_KEY: dict[str, str] = {
    "🔥 In Fiamme": "in_fiamme",
    "💎 Buy-Low": "buy_low",
    "📈 Sell-High": "sell_high",
    "❄️ In Calo": "in_calo",
}
_TAB_CAPTIONS: dict[str, str] = {
    "in_fiamme": "Giocatori al top della forma recente (ultime 5 gare a voto) con trend positivo rispetto alla loro media stagionale.",
    "buy_low": "Giocatori con FantaMedia reale sotto la `xFM` attesa: potenziali occasioni sottovalutate sul mercato scambi.",
    "sell_high": "Giocatori che stanno overperformando la loro `xFM` attesa: finestra ideale per monetizzare al picco.",
    "in_calo": "Giocatori con forma recente inferiore alla FantaMedia stagionale: segnali di flessione da monitorare.",
}
_SCOPE_PILL_TO_KEY: dict[str, str] = {
    "Tutti": "all",
    "Mia Rosa": "my_team",
    "Svincolati": "free_agents",
    "Avversari": "opponents",
}


@st.cache_data(show_spinner=False)
def _load_voti_cached(voti_dir_str: str) -> pd.DataFrame:
    try:
        return load_voti_giornate(voti_dir_str)
    except Exception:
        return pd.DataFrame()


def _open_settings() -> None:
    st.session_state["show_settings"] = True


def _focus_player(player_name: str) -> None:
    st.session_state["momentum_focused_player"] = player_name


def _clear_focused_player() -> None:
    st.session_state["momentum_focused_player"] = None


def _open_compare(player_name: str) -> None:
    st.session_state["show_momentum"] = False
    st.session_state["cmp_role_filter"] = "Tutti"
    st.session_state["cmp_player_a"] = player_name
    go_to_tab("Home", home_tool="confronta")


def _open_trade() -> None:
    st.session_state["show_momentum"] = False
    go_to_tab("Home", home_tool="scambia")


def _add_to_watchlist(player_name: str, is_demo: bool) -> str:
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


def _signed_tone(val: Any) -> str:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return "muted"
    if pd.isna(num) or abs(num) < 0.005:
        return "muted"
    return "emerald" if num > 0 else "rose"


def _row_boxes(rec: dict[str, Any], board_key: str) -> tuple[tuple[str, str, str], tuple[str, str, str], tuple[str, str, str]]:
    if board_key in ("in_fiamme", "in_calo"):
        forma_txt = format_scout_indicator_value(rec.get("Forma"), "Forma")
        trend_raw = rec.get("Trend")
        trend_txt = format_scout_indicator_value(trend_raw, "Trend")
        fm_txt = format_scout_indicator_value(rec.get("FM"), "FM")
        return (
            ("FORMA", forma_txt, "white"),
            ("TREND", trend_txt, _signed_tone(trend_raw)),
            ("FM", fm_txt, "white"),
        )
    fm_txt = format_scout_indicator_value(rec.get("FM"), "FM")
    xfm_txt = format_scout_indicator_value(rec.get("xFM"), "xFM")
    gap_raw = rec.get("Under/Over")
    gap_txt = format_scout_indicator_value(gap_raw, "Under/Over")
    gap_tone = "emerald" if board_key == "buy_low" else ("amber" if float(gap_raw or 0.0) < 0.45 else "rose")
    return (
        ("FM", fm_txt, "white"),
        ("xFM", xfm_txt, "white"),
        ("GAP", gap_txt, gap_tone),
    )


def render_momentum_view(
    ctx: AppContext,
    back_label: str,
    on_back: Callable[[], None],
) -> None:
    """Renderizza la schermata OLED `Momentum & Occasioni`."""
    c_back, c_title, c_gear = st.columns([1.8, 5.2, 0.8], vertical_alignment="center")
    with c_back:
        st.button(f"← {back_label}", key="momentum_back_btn", on_click=on_back)
    with c_title:
        st.markdown(
            '<div class="q-search-header-row">'
            '<span class="q-search-title">Momentum &amp; Occasioni</span>'
            "</div>"
            '<div class="q-search-badge-row" style="margin-bottom:0;">'
            '<span class="q-classic-pill-blue">CLASSIC</span>'
            f'<span class="q-search-updated" style="margin-left:0.45rem;">G{int(ctx.current_g)}</span>'
            "</div>",
            unsafe_allow_html=True,
        )
    with c_gear:
        st.button("⚙️", key="momentum_settings_btn", help="Impostazioni", on_click=_open_settings)

    voti_df = pd.DataFrame() if ctx.is_demo_mode else _load_voti_cached(str(DEFAULT_VOTI_DIR))

    # Vista inline Profilo completo
    focused = str(st.session_state.get("momentum_focused_player") or "").strip()
    if focused and "Nome" in ctx.master_df.columns:
        enriched_one = enrich_classic_stats_columns(ctx.master_df.copy(), current_g=ctx.current_g)
        hit = enriched_one[enriched_one["Nome"].astype(str) == focused]
        if not hit.empty:
            st.button(
                "← Torna a Momentum",
                key="momentum_back_from_profile_btn",
                on_click=_clear_focused_player,
            )
            render_player_card(hit.iloc[0], voti_giornate_df=voti_df, current_g=ctx.current_g)
            a1, a2, a3 = st.columns(3)
            with a1:
                st.button(
                    "Confronta 1 vs 1",
                    key="momentum_detail_compare_btn",
                    width="stretch",
                    on_click=_open_compare,
                    args=(focused,),
                )
            with a2:
                if st.button("+ Osservati", key="momentum_detail_watchlist_btn", width="stretch"):
                    wl_name = _add_to_watchlist(focused, ctx.is_demo_mode)
                    st.toast(f"{focused} aggiunto a '{wl_name}'.")
            with a3:
                st.button(
                    "Simula Scambio",
                    key="momentum_detail_trade_btn",
                    width="stretch",
                    on_click=_open_trade,
                )
            return
        st.session_state["momentum_focused_player"] = None

    has_league = bool(ctx.roster_data and ctx.roster_data.get("rose"))
    default_pv = default_min_pv_for_matchday(ctx.current_g)

    if has_league:
        f_role, f_scope, f_pv = st.columns([1.8, 2.2, 1.05], vertical_alignment="bottom")
    else:
        f_role, f_pv = st.columns([3.5, 1.2], vertical_alignment="bottom")
        f_scope = None

    with f_role:
        role_pick = st.pills(
            "Ruolo",
            options=["Tutti", "P", "D", "C", "A"],
            selection_mode="single",
            default="Tutti",
            key="momentum_role_pill",
        )
    scope_pick = "Tutti"
    if f_scope is not None:
        with f_scope:
            scope_pick = (
                st.pills(
                    "Ambito rosa",
                    options=list(_SCOPE_PILL_TO_KEY.keys()),
                    selection_mode="single",
                    default="Tutti",
                    key="momentum_scope_pill",
                )
                or "Tutti"
            )
    with f_pv:
        min_pv_val = int(
            st.number_input(
                "Min. presenze (PV)",
                min_value=0,
                max_value=max(1, int(ctx.current_g)),
                value=min(default_pv, max(1, int(ctx.current_g))),
                step=1,
                key="momentum_min_pv",
            )
        )

    roles_arg = [str(role_pick)] if (role_pick and role_pick != "Tutti") else None
    scope_arg = _SCOPE_PILL_TO_KEY.get(str(scope_pick), "all")

    boards = build_momentum_boards(
        ctx.master_df,
        voti_df=voti_df,
        current_giornata=ctx.current_g,
        league_rosters=ctx.roster_data,
        active_team=ctx.active_team,
        roles=roles_arg,
        scope=scope_arg,
        min_pv=min_pv_val,
        top_n=15,
    )

    tab_label = st.radio(
        "Classifica Momentum",
        options=MOMENTUM_TABS,
        index=0,
        horizontal=True,
        key="momentum_board_tab",
        label_visibility="collapsed",
    )
    board_key = _TAB_TO_KEY.get(str(tab_label), "in_fiamme")
    st.caption(_TAB_CAPTIONS[board_key])

    board_df: pd.DataFrame = boards[board_key]
    slot = st.empty()
    with slot.container(key=f"momentum_slot_{board_key}"):
        if board_df.empty:
            render_empty_state(
                "",
                "Nessun giocatore con i filtri attuali",
                "Prova ad abbassare `Min. presenze (PV)` o cambiare ruolo / ambito rosa.",
            )
            return

        names = board_df["Nome"].astype(str).tolist()
        if st.session_state.get("momentum_selected_player") not in names:
            st.session_state["momentum_selected_player"] = names[0]

        picked = st.selectbox(
            "Giocatore selezionato",
            options=names,
            key="momentum_selected_player",
            label_visibility="collapsed",
        )
        c_prof, c_cmp, c_wl, c_trd = st.columns(4, vertical_alignment="center")
        with c_prof:
            st.button(
                "Profilo completo",
                key="momentum_open_profile_btn",
                type="primary",
                width="stretch",
                on_click=_focus_player,
                args=(picked,),
            )
        with c_cmp:
            st.button(
                "Confronta 1 vs 1",
                key="momentum_compare_btn",
                width="stretch",
                on_click=_open_compare,
                args=(picked,),
            )
        with c_wl:
            if st.button("+ Osservati", key="momentum_watchlist_btn", width="stretch"):
                wl_name = _add_to_watchlist(str(picked), ctx.is_demo_mode)
                st.toast(f"{picked} aggiunto a '{wl_name}'.")
        with c_trd:
            st.button(
                "Simula Scambio",
                key="momentum_trade_btn",
                width="stretch",
                on_click=_open_trade,
            )

        rows_html: list[str] = []
        for rec in board_df.to_dict(orient="records"):
            b1, b2, b3 = _row_boxes(rec, board_key)
            pv_int = int(round(float(rec.get("PV", 0) or 0)))
            rows_html.append(
                build_momentum_player_row_html(
                    nome=str(rec.get("Nome", "—")),
                    ruolo=str(rec.get("R", "")),
                    squadra=str(rec.get("Squadra", "—")),
                    ownership=str(rec.get("ownership", "ALL")),
                    box1=b1,
                    box2=b2,
                    box3=b3,
                    is_selected=(str(rec.get("Nome", "")) == str(picked)),
                    pv_val=pv_int,
                )
            )
        render_scout_player_list(rows_html)
