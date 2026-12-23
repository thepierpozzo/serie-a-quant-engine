"""Tab 1 — Listone OLED Scout (Calciatori / Squadre / Allenatori / Confronto 1 vs 1)."""

from __future__ import annotations

import html
import math
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.player_card import render_player_card, render_player_card_from_data
from app.ui_theme import (
    ROLE_COLORS,
    build_coach_row_html,
    build_scout_player_row_html,
    render_alert_card,
    render_coach_header,
    render_coach_list,
    render_dark_tactical_pitch,
    render_empty_state,
    render_fia_role_grid,
    render_module_hero_card,
    render_oled_kpi_grid,
    render_role_group_header,
    render_scout_player_list,
    render_symmetric_compare_rows,
    style_plotly_figure,
)
from engine.coaches import (
    attach_fia_column,
    build_coach_profile,
    compute_coach_impact_by_role,
    format_fia_signed,
    get_coach_metadata,
    load_coaches_registry,
)
from engine.watchlists import (
    DEFAULT_WATCHLISTS_PATH,
    add_player_to_watchlist,
    create_empty_watchlists,
    create_watchlist,
    delete_watchlist,
    get_watchlist_players,
    load_watchlists,
    remove_player_from_watchlist,
    save_watchlists,
)
from engine.ingestion import DEFAULT_VOTI_DIR, load_voti_giornate
from engine.injuries import STATO_DISPONIBILE, format_injury_badge
from engine.listone_changelog import (
    CHANGE_EXIT,
    CHANGE_NEW,
    CHANGE_PRICE_DOWN,
    CHANGE_PRICE_UP,
    CHANGE_TEAM,
    DEFAULT_CHANGELOG_PATH,
    compute_player_role_rank,
    get_player_matchday_trend,
    load_listone_changelog,
)
from engine.matchup import DEFAULT_CALENDARIO_PATH, load_calendario_quote
from engine.metrics import (
    DEFAULT_COACHES_MAP_PATH,
    ROLE_ORDER,
    compute_listone_bugs,
    detect_current_matchday,
)
from engine.player_profile import (
    build_serie_a_team_profile,
    compare_two_players,
    enrich_classic_stats_columns,
)
from engine.repair_auction import scale_auction_prices

SCOUT_PAGE_SIZE: int = 25

LISTONE_COMPACT_COLS: list[str] = [
    "R",
    "Nome",
    "Squadra",
    "Infermeria",
    "Badge",
    "Overall",
    "Prezzo Asta (cr)",
    "xFM",
    "FM",
    "PV/G",
    "Tit%",
    "Gol",
    "Ass",
    "Under/Over",
]

LISTONE_DISPLAY_COLS: list[str] = [
    "R",
    "Nome",
    "Squadra",
    "Titolarità",
    "Infermeria",
    "Rigorista",
    "Badge",
    "Diff.",
    "Overall",
    "Prezzo Asta (cr)",
    "Max Bid (+15%)",
    "xFM",
    "FM",
    "PV/G",
    "Tit%",
    "Gol",
    "Ass",
    "Amm",
    "Esp",
    "Gs",
    "Under/Over",
    "xMV",
    "MV",
    "xPV",
    "Forma",
    "Trend",
    "FIA",
    "hMV",
    "hFM",
    "PMA Classic",
]

QUICK_TAG_OPTIONS: tuple[str, ...] = (
    "🎯 Rigoristi",
    "⚡ Bug di Listone",
    "💎 Occasioni",
    "🟨 Diffidati",
    "🏥 Infortunati/Squalificati",
)

SORT_OPTIONS: dict[str, tuple[str, bool, str]] = {
    "Overall": ("Overall", False, "OVERALL"),
    "xFM": ("xFM", False, "xFM"),
    "FM": ("FM", False, "FM"),
    "MV": ("MV", False, "MV"),
    "Forma": ("Forma", False, "FORMA"),
    "Trend": ("Trend", False, "TREND"),
    "Under/Over-perf": ("Under/Over", True, "BUY/SELL"),
    "FIA": ("FIA", False, "FIA"),
}

SCOUT_STAT_CHOICES: tuple[str, ...] = (
    "FM",
    "Gol/Ass",
    "PV/G",
    "Tit%",
    "Qt.A",
    "xFM",
    "MV",
    "Trend",
    "FIA",
)


@st.cache_data(show_spinner=False)
def _load_voti_giornate_cached(voti_dir_str: str) -> pd.DataFrame:
    vdir = Path(voti_dir_str)
    if not vdir.exists() or not any(vdir.glob("*.xlsx")):
        return pd.DataFrame()
    try:
        return load_voti_giornate(vdir)
    except Exception:
        return pd.DataFrame()


def _style_under_over(val: Any) -> str:
    if pd.isna(val):
        return ""
    v = float(val)
    if v <= -0.35:
        return "background-color: rgba(34, 197, 94, 0.22); color: #86EFAC; font-weight: 700;"
    if v < -0.10:
        return "background-color: rgba(34, 197, 94, 0.12); color: #BBF7D0;"
    if v >= 0.45:
        return "background-color: rgba(239, 68, 68, 0.22); color: #FCA5A5; font-weight: 700;"
    if v > 0.15:
        return "background-color: rgba(217, 155, 38, 0.14); color: #FCD34D;"
    return ""


def _style_trend(val: Any) -> str:
    if pd.isna(val):
        return ""
    v = float(val)
    if v >= 0.50:
        return "color: #86EFAC; font-weight: 700;"
    if v <= -0.50:
        return "color: #FCA5A5; font-weight: 700;"
    return ""


def _format_scout_stat(row: dict[str, Any], stat_key: str) -> tuple[str, str]:
    ruolo = str(row.get("R", "") or "").strip().upper()
    if stat_key == "FM":
        return "FM", f"{float(row.get('FM', 0.0) or 0.0):.2f}"
    if stat_key == "xFM":
        return "xFM", f"{float(row.get('xFM', 0.0) or 0.0):.2f}"
    if stat_key == "MV":
        return "MV", f"{float(row.get('MV', 0.0) or 0.0):.2f}"
    if stat_key == "PV/G":
        return "PV", str(row.get("PV/G") or f"{int(row.get('PV', 0) or 0)}/{int(row.get('giornate_giocate', 1) or 1)}")
    if stat_key == "Tit%":
        return "TIT%", f"{float(row.get('Tit%', row.get('titolarita_pct', 0.0)) or 0.0):.0f}%"
    if stat_key == "Qt.A":
        qta = float(row.get("Qt.A", 0.0) or 0.0)
        return "QT.A", f"{qta:.0f}" if abs(qta - round(qta)) < 1e-6 else f"{qta:.1f}"
    if stat_key == "Trend":
        return "TREND", f"{float(row.get('Trend', 0.0) or 0.0):+.2f}"
    if stat_key == "FIA":
        return "FIA", format_fia_signed(row.get("FIA", 0.0) or 0.0)
    # Gol/Ass (portieri -> Gs)
    if ruolo == "P":
        return "GS", str(int(row.get("Gs", 0) or 0))
    return "G/A", f"{int(row.get('Gol', 0) or 0)}/{int(row.get('Ass', 0) or 0)}"


def _format_main_metric(row: dict[str, Any], sort_col: str, main_lbl: str) -> tuple[str, str]:
    if sort_col == "Overall":
        return f"{float(row.get('Overall', 0.0) or 0.0):.1f}", main_lbl
    if sort_col in ("xFM", "FM", "MV"):
        return f"{float(row.get(sort_col, 0.0) or 0.0):.2f}", main_lbl
    if sort_col == "Forma":
        return f"{float(row.get('Forma', 0.0) or 0.0):.1f}", main_lbl
    if sort_col == "FIA":
        return format_fia_signed(row.get("FIA", 0.0) or 0.0), main_lbl
    if sort_col in ("Trend", "Under/Over"):
        return f"{float(row.get(sort_col, 0.0) or 0.0):+.2f}", main_lbl
    return f"{float(row.get('Overall', 0.0) or 0.0):.1f}", "OVERALL"


def _row_mini_badges(row: dict[str, Any]) -> list[str]:
    badges: list[str] = []
    if str(row.get("Rigorista", "") or "").strip():
        badges.append("RIG")
    if "Bug" in str(row.get("Badge", "") or ""):
        badges.append("BUG")
    if str(row.get("Diff.", "") or "").strip():
        badges.append("DIFF")
    st_inf = str(row.get("stato_infermeria", STATO_DISPONIBILE) or STATO_DISPONIBILE)
    if st_inf != STATO_DISPONIBILE:
        badges.append("IND")
    return badges[:3]


def _render_role_dot_legend() -> None:
    parts = [
        f'<span class="q-role-badge-pill"><span class="q-role-dot" style="background:{ROLE_COLORS[r]};"></span>{r}</span>'
        for r in ROLE_ORDER
    ]
    st.markdown(f'<div class="q-role-filter-legend">{"".join(parts)}</div>', unsafe_allow_html=True)


def _render_player_comparison_view(
    work_df: pd.DataFrame,
    current_g: int,
    is_demo_mode: bool,
    calendario_path: Path | str = DEFAULT_CALENDARIO_PATH,
) -> None:
    """Renderizza la vista Confronto 1 vs 1 OLED (`Prossima giornata` | `Stagione` + `MVnoB`)."""
    _ = current_g
    st.subheader("Confronto Diretto 1 vs 1")

    if work_df.empty or len(work_df) < 2:
        render_empty_state(
            "",
            "Giocatori insufficienti per il confronto",
            "Servono almeno 2 giocatori nel listone per avviare il confronto diretto.",
        )
        return

    c_role, c_a, c_b = st.columns([0.85, 1.55, 1.55])
    with c_role:
        cmp_role = st.selectbox(
            "Filtra ruolo (opz.)",
            options=["Tutti", *ROLE_ORDER],
            index=0,
            key="cmp_role_filter",
        )

    pool_df = work_df.copy()
    if cmp_role != "Tutti" and "R" in pool_df.columns:
        pool_df = pool_df[pool_df["R"].astype(str).str.strip().str.upper() == cmp_role]
    if len(pool_df) < 2:
        pool_df = work_df.copy()
        st.info("Meno di 2 giocatori nel ruolo filtrato: mostro l'intero listone.")

    pool_df = pool_df.sort_values(by=["Overall", "xFM"], ascending=[False, False]).reset_index(drop=True)
    options_names = pool_df["Nome"].astype(str).tolist()
    labels_by_name: dict[str, str] = {}
    for rec in pool_df[["Nome", "R", "Squadra", "Overall"]].to_dict(orient="records"):
        nm = str(rec["Nome"])
        labels_by_name[nm] = f"[{rec['R']}] {nm} ({rec['Squadra']} · OV {float(rec['Overall']):.1f})"

    if st.session_state.get("cmp_player_a") not in options_names:
        st.session_state["cmp_player_a"] = options_names[0]
    if st.session_state.get("cmp_player_b") not in options_names:
        st.session_state["cmp_player_b"] = options_names[1] if len(options_names) > 1 else options_names[0]

    with c_a:
        sel_a = st.selectbox(
            "Giocatore A",
            options=options_names,
            format_func=lambda nm: labels_by_name.get(nm, nm),
            key="cmp_player_a",
        )
    with c_b:
        sel_b = st.selectbox(
            "Giocatore B",
            options=options_names,
            format_func=lambda nm: labels_by_name.get(nm, nm),
            key="cmp_player_b",
        )

    voti_df = (
        pd.DataFrame()
        if is_demo_mode
        else _load_voti_giornate_cached(str(DEFAULT_VOTI_DIR))
    )
    calendario_df = load_calendario_quote(calendario_path)
    cmp_res = compare_two_players(
        work_df,
        player_a=sel_a,
        player_b=sel_b,
        voti_df=voti_df,
        calendario_df=calendario_df,
    )
    card_a = cmp_res["player_a"]
    card_b = cmp_res["player_b"]
    verdict = cmp_res["verdict"]
    wins = cmp_res["wins"]

    if not cmp_res["same_role"]:
        st.info(
            f"Confronto cross-ruolo ({card_a['ruolo']} vs {card_b['ruolo']}): "
            "Overall e Forma sono normalizzati intra-ruolo; xFM, Gol, Assist e Gs riflettono ruoli diversi."
        )

    # 1. Sotto-selettore simmetrico: Prossima giornata | Stagione
    cmp_subview = st.radio(
        "Orizzonte confronto",
        options=["Prossima giornata", "Stagione"],
        index=0,
        horizontal=True,
        key="cmp_subview_mode",
        label_visibility="collapsed",
    )
    cmp_slug = "next" if cmp_subview == "Prossima giornata" else "season"
    cmp_slot = st.empty()
    with cmp_slot.container(key=f"cmp_subview_slot_{cmp_slug}"):
        if cmp_subview == "Prossima giornata":
            render_symmetric_compare_rows(
                cmp_res["next_matchday_rows"],
                name_a=card_a["nome"],
                name_b=card_b["nome"],
            )
            st.caption("`FVA`: xFM aggiustata per il turno · `xTit`: probabilità di voto/titolarità · `FMvs`: media FM vs avversario (o moltiplicatore matchup).")
        else:
            render_symmetric_compare_rows(
                cmp_res["season_rows"],
                name_a=card_a["nome"],
                name_b=card_b["nome"],
            )
            if cmp_res.get("mv_no_bonus_a") is None and cmp_res.get("mv_no_bonus_b") is None:
                st.caption("`MVnoB` è disponibile quando sono presenti i voti reali giornata per giornata in `voti_giornate/`.")

    # 2. Griglia KPI Verdetto OLED
    render_oled_kpi_grid(
        [
            {
                "label": "Titolarità & Sicurezza",
                "value": str(verdict["safety_winner_name"]),
                "sub": str(verdict["safety_text"]).replace("**", ""),
            },
            {
                "label": "Upside & Bonus",
                "value": str(verdict["upside_winner_name"]),
                "sub": str(verdict["upside_text"]).replace("**", ""),
            },
            {
                "label": "Verdetto Complessivo",
                "value": str(verdict["overall_winner_name"]),
                "sub": f"Metriche vinte: {wins['A']} - {wins['B']} ({wins['tie']} pari)",
            },
        ],
        cols=3,
    )
    render_alert_card(
        severity="ok" if verdict["overall_winner"] in ("A", "B") else "warning",
        title=f"Verdetto 1 vs 1 — {card_a['nome']} vs {card_b['nome']}",
        detail=str(verdict["summary"]),
    )

    # 3. Dettagli completi (Schede, Radar e Tabella Diff) in expander pulito
    with st.expander("Schede Giocatore, Radar & Diff Completo", expanded=False):
        col_card_a, col_card_b = st.columns(2)
        with col_card_a:
            render_player_card_from_data(card_a)
        with col_card_b:
            render_player_card_from_data(card_b)

        col_chart, col_diff = st.columns([1.0, 1.32])
        with col_chart:
            st.markdown("#### Profilo Comparativo (0–100)")
            prof = cmp_res["normalized_profile"]
            cats = [str(item["axis"]) for item in prof]
            vals_a = [float(item["a"]) for item in prof]
            vals_b = [float(item["b"]) for item in prof]
            cats_closed = cats + [cats[0]]

            fig_cmp = go.Figure()
            fig_cmp.add_trace(
                go.Scatterpolar(
                    r=vals_a + [vals_a[0]],
                    theta=cats_closed,
                    fill="toself",
                    name=card_a["nome"],
                    line={"color": "#22C55E", "width": 2.6},
                    fillcolor="rgba(34, 197, 94, 0.20)",
                )
            )
            fig_cmp.add_trace(
                go.Scatterpolar(
                    r=vals_b + [vals_b[0]],
                    theta=cats_closed,
                    fill="toself",
                    name=card_b["nome"],
                    line={"color": "#3B82F6", "width": 2.6},
                    fillcolor="rgba(59, 130, 246, 0.20)",
                )
            )
            fig_cmp.update_layout(
                polar={"radialaxis": {"visible": True, "range": [0, 100], "nticks": 4}},
                margin={"l": 76, "r": 76, "t": 34, "b": 56},
                legend={"orientation": "h", "yanchor": "top", "y": -0.14, "xanchor": "center", "x": 0.5},
            )
            style_plotly_figure(fig_cmp, height=400)
            st.plotly_chart(fig_cmp, width="stretch")

        with col_diff:
            st.markdown("#### Diff Metrica per Metrica")
            name_a = card_a["nome"]
            name_b = card_b["nome"]
            diff_rows = [
                {
                    "Metrica": m["label"],
                    name_a: m["display_a"],
                    name_b: m["display_b"],
                    "Δ": m["delta_display"],
                    "Vincitore": (
                        str(m["winner_name"])
                        if m["winner"] in ("A", "B")
                        else ("Pari" if m["winner"] == "tie" else "N/D")
                    ),
                }
                for m in cmp_res["metrics"]
            ]
            diff_df = pd.DataFrame(diff_rows)

            def _highlight_winner(row: pd.Series) -> list[str]:
                w = str(row["Vincitore"])
                styles = [""] * len(row)
                if w == name_a:
                    styles[1] = "background-color: rgba(34, 197, 94, 0.16); color: #86EFAC; font-weight: 700;"
                    styles[4] = "color: #86EFAC; font-weight: 700;"
                elif w == name_b:
                    styles[2] = "background-color: rgba(59, 130, 246, 0.16); color: #93C5FD; font-weight: 700;"
                    styles[4] = "color: #93C5FD; font-weight: 700;"
                return styles

            styled_diff = diff_df.style.apply(_highlight_winner, axis=1)
            st.dataframe(styled_diff, hide_index=True, height=460, width="stretch")
            st.caption(
                f"Nota: `Volatilità (σ FM)`{', `Gol Subiti (Gs)`' if card_a['ruolo'] == 'P' or card_b['ruolo'] == 'P' else ''} "
                "premia il valore più basso (maggiore costanza / meno gol subiti)."
            )


def _render_watchlists_view(
    work_df: pd.DataFrame,
    is_demo_mode: bool,
) -> None:
    """Renderizza la sotto-vista `Osservati` con liste multiple personalizzabili OLED."""
    st.subheader("Liste Osservati")

    if is_demo_mode:
        if "demo_watchlists" not in st.session_state:
            st.session_state["demo_watchlists"] = create_empty_watchlists()
        wl_data: dict[str, Any] = st.session_state["demo_watchlists"]
    else:
        wl_data = load_watchlists(DEFAULT_WATCHLISTS_PATH)

    def _persist(updated: dict[str, Any]) -> None:
        if is_demo_mode:
            st.session_state["demo_watchlists"] = updated
        else:
            save_watchlists(updated, path=DEFAULT_WATCHLISTS_PATH)

    c_new, c_btn = st.columns([2.6, 1.0])
    with c_new:
        new_list_name = st.text_input(
            "Nuova lista osservati",
            placeholder="Es. Target Scambi, Scommesse, Rigoristi...",
            key="wl_new_list_name",
        )
    with c_btn:
        st.markdown('<div class="q-btn-spacer"></div>', unsafe_allow_html=True)
        if st.button("Crea lista", type="primary", key="wl_create_btn", width="stretch"):
            try:
                updated = create_watchlist(wl_data, new_list_name)
                _persist(updated)
                st.session_state["wl_active_list_select"] = new_list_name.strip()
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

    list_names = list(wl_data.get("lists", {}).keys())
    if not list_names:
        render_empty_state(
            "",
            "Nessuna lista",
            "Aggiungi una lista osservati per iniziare.",
        )
        return

    if st.session_state.get("wl_active_list_select") not in list_names:
        st.session_state["wl_active_list_select"] = list_names[0]

    s_col, d_col = st.columns([2.6, 1.0])
    with s_col:
        active_list = st.selectbox(
            "Lista attiva",
            options=list_names,
            key="wl_active_list_select",
        )
    with d_col:
        st.markdown('<div class="q-btn-spacer"></div>', unsafe_allow_html=True)
        if st.button("Elimina lista", key="wl_delete_list_btn", width="stretch"):
            updated = delete_watchlist(wl_data, active_list)
            _persist(updated)
            st.session_state.pop("wl_active_list_select", None)
            st.rerun()

    current_players = get_watchlist_players(wl_data, active_list)
    current_lower = {nm.lower() for nm in current_players}

    all_opts_df = work_df.sort_values(by=["Overall", "xFM"], ascending=[False, False]) if not work_df.empty else work_df
    add_candidates = [
        str(nm)
        for nm in all_opts_df["Nome"].astype(str).tolist()
        if str(nm).strip().lower() not in current_lower
    ] if (not all_opts_df.empty and "Nome" in all_opts_df.columns) else []

    a_sel_col, a_btn_col = st.columns([2.6, 1.0])
    with a_sel_col:
        to_add = st.selectbox(
            "Aggiungi giocatore alla lista",
            options=add_candidates if add_candidates else ["—"],
            disabled=not bool(add_candidates),
            key="wl_add_player_select",
        )
    with a_btn_col:
        st.markdown('<div class="q-btn-spacer"></div>', unsafe_allow_html=True)
        if st.button("Aggiungi", key="wl_add_player_btn", disabled=not bool(add_candidates), width="stretch"):
            try:
                updated = add_player_to_watchlist(wl_data, active_list, str(to_add))
                _persist(updated)
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

    if current_players:
        r_sel_col, r_btn_col = st.columns([2.6, 1.0])
        with r_sel_col:
            to_remove = st.selectbox(
                "Rimuovi giocatore dalla lista",
                options=current_players,
                key="wl_remove_player_select",
            )
        with r_btn_col:
            st.markdown('<div class="q-btn-spacer"></div>', unsafe_allow_html=True)
            if st.button("Rimuovi", key="wl_remove_player_btn", width="stretch"):
                updated = remove_player_from_watchlist(wl_data, active_list, str(to_remove))
                _persist(updated)
                st.rerun()

        matched_df = work_df[work_df["Nome"].astype(str).str.lower().isin(current_lower)].copy()
        if not matched_df.empty:
            matched_df = matched_df.sort_values(by=["Overall", "xFM"], ascending=[False, False])
            rows_html = [
                build_scout_player_row_html(
                    nome=str(rec.get("Nome", "—")),
                    ruolo=str(rec.get("R", "")),
                    squadra=str(rec.get("Squadra", "—")),
                    stat1_label="xFM",
                    stat1_val=f"{float(rec.get('xFM', 0.0) or 0.0):.2f}",
                    stat2_label="FIA",
                    stat2_val=format_fia_signed(rec.get("FIA", 0.0) or 0.0),
                    main_val=f"{float(rec.get('Overall', 0.0) or 0.0):.1f}",
                    main_label="OVERALL",
                    badges=_row_mini_badges(rec),
                )
                for rec in matched_df.to_dict(orient="records")
            ]
            render_scout_player_list(rows_html)
        else:
            render_empty_state("", "Giocatori non trovati nel listone", "I giocatori salvati non compaiono nel listone attivo.")
    else:
        render_empty_state("", "Lista vuota", f"Aggiungi un giocatore a '{active_list}' usando il selettore qui sopra.")


def _render_teams_explorer_view(
    work_df: pd.DataFrame,
    calendario_path: Path | str,
    is_demo_mode: bool,
    coaches_registry: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Renderizza l'esploratore Squadre Serie A (Prossima / Rosa / Stagione)."""
    st.subheader("Squadre Serie A")

    all_teams = sorted(
        {str(t).strip() for t in work_df["Squadra"].dropna().astype(str).tolist() if str(t).strip()}
    ) if (not work_df.empty and "Squadra" in work_df.columns) else []

    if not all_teams:
        render_empty_state("", "Nessuna squadra disponibile", "Il listone attivo non contiene squadre Serie A.")
        return

    t_search_col, t_sel_col = st.columns([1.2, 1.8])
    with t_search_col:
        team_q = st.text_input(
            "Cerca squadra",
            placeholder="Es. Inter, Milan, Napoli...",
            key="team_explorer_search",
        )
    filtered_teams = [t for t in all_teams if team_q.strip().lower() in t.lower()] if team_q.strip() else all_teams
    if not filtered_teams:
        render_empty_state("", "Nessuna squadra trovata", "Prova a modificare il testo di ricerca.")
        return

    if st.session_state.get("team_explorer_select") not in filtered_teams:
        st.session_state["team_explorer_select"] = filtered_teams[0]

    with t_sel_col:
        selected_team = st.selectbox(
            f"Seleziona club ({len(filtered_teams)} / {len(all_teams)})",
            options=filtered_teams,
            key="team_explorer_select",
        )

    # Mini griglia OLED dei club filtrati (solo overview pulita)
    with st.expander(f"Elenco completo club ({len(filtered_teams)})", expanded=False):
        team_cards_html: list[str] = []
        for tm in filtered_teams:
            sub = work_df[work_df["Squadra"].astype(str).str.strip() == tm]
            cnt = len(sub)
            avg_xfm = float(pd.to_numeric(sub["xFM"], errors="coerce").fillna(0.0).mean()) if cnt else 0.0
            top_nm = str(sub.sort_values("Overall", ascending=False).iloc[0]["Nome"]) if cnt else "—"
            border_style = "border-color: rgba(255,255,255,0.28);" if tm == selected_team else ""
            team_cards_html.append(
                f'<div class="q-team-card" style="{border_style}">'
                "<div>"
                f'<div class="q-team-card-title">{html.escape(tm)}</div>'
                f'<div class="q-team-card-sub">{cnt} gioc. · Top: {html.escape(top_nm)}</div>'
                "</div>"
                f'<div class="q-scout-main-box" style="min-width:68px;">'
                f'<div class="q-scout-main-val" style="font-size:0.86rem;">{avg_xfm:.2f}</div>'
                '<div class="q-scout-main-lbl">xFM MED</div>'
                "</div>"
                "</div>"
            )
        st.markdown(
            f'<div style="display:grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap:0.5rem;">'
            f'{"".join(team_cards_html)}</div>',
            unsafe_allow_html=True,
        )

    calendario_df = load_calendario_quote(calendario_path)
    voti_df = (
        pd.DataFrame()
        if is_demo_mode
        else _load_voti_giornate_cached(str(DEFAULT_VOTI_DIR))
    )
    profile = build_serie_a_team_profile(
        master_df=work_df,
        team_name=selected_team,
        calendario_df=calendario_df,
        voti_df=voti_df,
    )

    stats = profile["season_stats"]
    pxi = profile["probable_xi"]
    coach_meta = get_coach_metadata(profile["team_name"], coaches_registry=coaches_registry)
    st.markdown(
        f'<div class="q-role-group-head" style="margin-top:0.4rem;">'
        f'<div class="q-role-group-title" style="font-size:1.08rem;">{html.escape(profile["team_name"])}</div>'
        f'<span class="q-role-group-count">All. {html.escape(coach_meta["nome"])} · {stats["roster_count"]} giocatori · {pxi["module"]}</span>'
        f"</div>",
        unsafe_allow_html=True,
    )

    sub_view = st.radio(
        "Dettaglio squadra",
        options=["Prossima", "Rosa", "Stagione"],
        index=0,
        horizontal=True,
        key="team_detail_subview",
        label_visibility="collapsed",
    )

    sub_slot = st.empty()
    with sub_slot.container(key=f"team_subview_slot_{sub_view}"):
        if sub_view == "Prossima":
            nm_info = profile.get("next_match")
            c_match, c_pitch = st.columns([1.08, 1.22])
            with c_match:
                if nm_info:
                    g_txt = f"Giornata {nm_info['giornata']}" if nm_info.get("giornata") else "Prossima Giornata"
                    venue = str(nm_info.get("venue_label", "—"))
                    opp = str(nm_info.get("opponent", "—"))
                    dt_str = str(nm_info.get("data_ora", "") or "Data da confermare")
                    lam_parts: list[str] = []
                    if nm_info.get("lambda_for") is not None:
                        lam_parts.append(f"xG {nm_info['lambda_for']:.2f}")
                    if nm_info.get("lambda_against") is not None:
                        lam_parts.append(f"xGA {nm_info['lambda_against']:.2f}")
                    fonte_str = str(nm_info.get("fonte", "") or "").strip()
                    meta_txt = " · ".join([dt_str, *lam_parts, fonte_str] if fonte_str else [dt_str, *lam_parts])
                    st.markdown(
                        '<div class="q-match-banner">'
                        f'<div class="q-match-kicker">{html.escape(g_txt)} · {html.escape(venue)}</div>'
                        f'<div class="q-match-title">{html.escape(profile["team_name"])} vs {html.escape(opp)}</div>'
                        f'<div class="q-match-meta">{html.escape(meta_txt)}</div>'
                        "</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    render_empty_state(
                        "",
                        "Prossima partita non disponibile",
                        "Nessuna gara trovata per questa squadra nel calendario matchup attivo.",
                    )

                render_oled_kpi_grid(
                    [
                        {"label": "Modulo", "value": str(pxi["module"])},
                        {"label": "xFM XI", "value": f"{float(pxi['total_xfm']):.1f}"},
                        {"label": "Tit. Media", "value": f"{float(pxi['avg_titolarita_pct']):.0f}%"},
                    ],
                    cols=3,
                )

                top_sc = stats.get("top_scorer")
                top_ov = stats.get("top_overall")
                render_oled_kpi_grid(
                    [
                        {
                            "label": "Top Overall",
                            "value": f"{top_ov['overall']:.1f}" if top_ov else "—",
                            "sub": str(top_ov["nome"]) if top_ov else "",
                        },
                        {
                            "label": "Capocannoniere",
                            "value": str(top_sc["gol"]) if top_sc else "—",
                            "sub": str(top_sc["nome"]) if top_sc else "",
                        },
                    ],
                    cols=2,
                )

            with c_pitch:
                render_dark_tactical_pitch(
                    starters_by_role=pxi["starters_by_role"],
                    subtitle=f"xFM TOT {float(pxi['total_xfm']):.2f}",
                    formation_str=str(pxi["module"]),
                    total_xfm=float(pxi["total_xfm"]),
                )

        elif sub_view == "Rosa":
            roster_by_role = profile["roster_by_role"]
            for role_code in ROLE_ORDER:
                players = roster_by_role.get(role_code, [])
                if not players:
                    continue
                render_role_group_header(role_code, len(players))
                rows_html: list[str] = []
                for p in players:
                    badges: list[str] = []
                    if p.get("rigorista_badge"):
                        badges.append("RIG")
                    if p.get("is_unavailable"):
                        badges.append("IND")
                    rows_html.append(
                        build_scout_player_row_html(
                            nome=str(p["nome"]),
                            ruolo=str(p["ruolo"]),
                            squadra=str(p["squadra"]),
                            stat1_label="xFM",
                            stat1_val=f"{float(p['xfm']):.2f}",
                            stat2_label="TIT%",
                            stat2_val=f"{float(p['titolarita_pct']):.0f}%",
                            main_val=f"{float(p['overall']):.1f}",
                            main_label="OVERALL",
                            badges=badges,
                        )
                    )
                render_scout_player_list(rows_html)

        else:  # Stagione
            cs_val = stats["clean_sheet"]
            render_oled_kpi_grid(
                [
                    {"label": "Gol fatti", "value": str(stats["gol_fatti"]), "sub": f"{stats['giornate_giocate']} giornate"},
                    {"label": "Gol subiti", "value": str(stats["gol_subiti"]), "sub": "Somma Gs portieri"},
                    {
                        "label": "Clean sheet",
                        "value": str(cs_val) if cs_val is not None else "—",
                        "sub": "Da voti reali" if cs_val is not None else "Storico voti assente",
                    },
                    {"label": "GF / partita", "value": f"{float(stats['gf_per_partita']):.2f}"},
                    {"label": "GS / partita", "value": f"{float(stats['gs_per_partita']):.2f}"},
                    {"label": "xFM media", "value": f"{float(stats['xfm_media']):.2f}", "sub": "Giocatori con PV > 0"},
                ],
                cols=3,
            )
            if not stats.get("has_voti_history"):
                st.caption(
                    "Nota: i Clean Sheet sono mostrati solo quando sono presenti i voti reali giornata per giornata "
                    "in `voti_giornate/` (in Demo Mode non vengono inventati valori)."
                )


def _render_coaches_explorer_view(
    work_df: pd.DataFrame,
    coaches_registry: dict[str, dict[str, Any]],
    calendario_path: Path | str,
    is_demo_mode: bool,
) -> None:
    """Renderizza la vista Allenatori OLED Dark Scout (Stagione / Impatto & Statistiche)."""
    st.subheader("Allenatori Serie A")

    all_teams = (
        sorted({str(t).strip() for t in work_df["Squadra"].dropna().astype(str).tolist() if str(t).strip()})
        if (not work_df.empty and "Squadra" in work_df.columns)
        else []
    )
    if not all_teams:
        render_empty_state("", "Nessun allenatore disponibile", "Il listone attivo non contiene squadre Serie A.")
        return

    fia_df = compute_coach_impact_by_role(work_df)
    fia_lookup: dict[str, float] = {
        str(r["Squadra"]).strip().lower(): float(r["FIA_totale"])
        for r in fia_df.to_dict(orient="records")
    }

    entries: list[dict[str, Any]] = []
    for team in all_teams:
        meta = get_coach_metadata(team, coaches_registry=coaches_registry)
        entries.append(
            {
                "squadra": team,
                "nome": meta["nome"],
                "modulo": meta.get("modulo_preferito") or "—",
                "fia_totale": fia_lookup.get(team.strip().lower(), 0.0),
            }
        )
    entries.sort(key=lambda e: (e["nome"].lower(), e["squadra"].lower()))

    c_search, c_sel = st.columns([1.2, 1.8])
    with c_search:
        coach_q = st.text_input(
            "Cerca allenatori",
            placeholder="Es. Allegri, Gasperini, Inter...",
            key="coach_explorer_search",
        )

    q_clean = coach_q.strip().lower()
    filtered_entries = (
        [e for e in entries if q_clean in e["nome"].lower() or q_clean in e["squadra"].lower()]
        if q_clean
        else entries
    )
    if not filtered_entries:
        render_empty_state("", "Nessun allenatore trovato", "Prova a modificare il testo di ricerca.")
        return

    team_opts = [e["squadra"] for e in filtered_entries]
    label_by_team = {e["squadra"]: f"{e['nome']} ({e['squadra']})" for e in filtered_entries}
    if st.session_state.get("coach_explorer_select") not in team_opts:
        st.session_state["coach_explorer_select"] = team_opts[0]

    with c_sel:
        selected_team = st.selectbox(
            f"Seleziona allenatore ({len(filtered_entries)} / {len(entries)})",
            options=team_opts,
            format_func=lambda tm: label_by_team.get(tm, tm),
            key="coach_explorer_select",
        )

    rows_html = [
        build_coach_row_html(
            coach_name=e["nome"],
            team_name=e["squadra"],
            module_str=e["modulo"],
            fia_totale=e["fia_totale"],
            is_selected=(e["squadra"] == selected_team),
        )
        for e in filtered_entries
    ]
    render_coach_list(rows_html)

    calendario_df = load_calendario_quote(calendario_path)
    voti_df = (
        pd.DataFrame()
        if is_demo_mode
        else _load_voti_giornate_cached(str(DEFAULT_VOTI_DIR))
    )
    profile = build_coach_profile(
        master_df=work_df,
        squad_name=selected_team,
        coaches_registry=coaches_registry,
        calendario_df=calendario_df,
        voti_df=voti_df,
        fia_df=fia_df,
    )
    c_meta = profile["coach"]
    pxi = profile["probable_xi"]
    stats = profile["season_stats"]
    fia_info = profile["fia"]

    render_coach_header(
        coach_name=c_meta["nome"],
        team_name=c_meta["squadra"],
        module_str=profile["preferred_module"],
        fia_totale=fia_info["totale"],
        fia_rank=fia_info["rank"],
        total_coaches=fia_info["total_coaches"],
        nationality=c_meta.get("nazionalita"),
        age=c_meta.get("eta"),
    )

    sub_view = st.radio(
        "Dettaglio allenatore",
        options=["Stagione", "Impatto & Statistiche"],
        index=0,
        horizontal=True,
        key="coach_detail_subview",
        label_visibility="collapsed",
    )
    sub_slug = "stats" if sub_view == "Impatto & Statistiche" else "season"
    sub_slot = st.empty()
    with sub_slot.container(key=f"coach_subview_slot_{sub_slug}"):
        if sub_view == "Stagione":
            st.markdown("#### Formazione tipo")
            st.caption(
                f"{profile['preferred_module']} | xFM totale squadra: {float(pxi['total_xfm']):.2f}"
            )
            render_dark_tactical_pitch(
                starters_by_role=pxi["starters_by_role"],
                subtitle=f"xFM TOT {float(pxi['total_xfm']):.2f}",
                formation_str=str(profile["preferred_module"]),
                total_xfm=float(pxi["total_xfm"]),
            )
        else:
            render_module_hero_card(profile["preferred_module"], label="Modulo più utilizzato")
            render_oled_kpi_grid(
                [
                    {"label": "GF stagionali", "value": str(stats["gol_fatti"]), "sub": f"{stats['giornate_giocate']} giornate"},
                    {"label": "GS stagionali", "value": str(stats["gol_subiti"]), "sub": "Somma Gs portieri"},
                    {"label": "GF medi/partita", "value": f"{float(stats['gf_per_partita']):.2f}"},
                    {"label": "GS medi/partita", "value": f"{float(stats['gs_per_partita']):.2f}"},
                ],
                cols=2,
            )
            st.markdown("#### Fattore Impatto Allenatore (FIA)")
            render_fia_role_grid(
                fia_by_role=fia_info["by_role"],
                rank_by_role=fia_info["rank_by_role"],
                total_coaches=fia_info["total_coaches"],
            )
            st.caption(
                "Come leggere il `FIA`: misura lo scostamento medio di `FM` del reparto rispetto alla media "
                "della lega (pesato per `PV` con shrinkage bayesiano `k = 15`). Valori positivi (verde) "
                "indicano un contesto tattico che valorizza quel ruolo; valori negativi (rosso) un rendimento "
                "sotto la baseline. Indice puramente descrittivo: non modifica `Overall` né `xFM`."
            )


def _render_players_view(
    work_df: pd.DataFrame,
    master_df: pd.DataFrame,
    all_rostered_names: set[str],
    default_budget: int,
    changelog_path: Path | str | None,
    is_demo_mode: bool,
    current_g: int,
) -> None:
    """Renderizza la vista Calciatori (Scout Mode OLED / Tabella) in isolamento DOM."""
    # ------------------------------------------------------------------
    # Vista Calciatori (Scout Mode OLED) — layout 2 righe anti-clipping
    # ------------------------------------------------------------------
    _render_role_dot_legend()

    c_search, c_role, c_sort = st.columns([2.0, 0.9, 1.15])
    with c_search:
        search_query = st.text_input(
            "Cerca giocatore",
            placeholder="Nome giocatore...",
            key="listone_search",
        )
    with c_role:
        role_filter = st.selectbox(
            "Ruolo",
            options=["Tutti", *ROLE_ORDER],
            index=0,
            key="listone_role_filter",
        )
    with c_sort:
        sort_choice = st.selectbox(
            "Ordina per",
            options=list(SORT_OPTIONS.keys()),
            index=0,
            key="listone_sort_by",
            help="Under/Over-perf ordina dal valore più basso (migliori Buy-Low). FIA ordina per impatto allenatore sul ruolo.",
        )

    f1, f2, f3, f4 = st.columns([1.0, 1.0, 1.25, 1.2])
    with f1:
        stat_1_choice = st.selectbox(
            "Stat 1",
            options=list(SCOUT_STAT_CHOICES),
            index=0,  # FM
            key="scout_stat_1",
        )
    with f2:
        stat_2_choice = st.selectbox(
            "Stat 2",
            options=list(SCOUT_STAT_CHOICES),
            index=1,  # Gol/Ass
            key="scout_stat_2",
        )
    with f3:
        league_status = st.selectbox(
            "Stato Lega",
            options=["Tutti", "🟢 Solo Svincolati", "🔒 Già nelle Rose"],
            index=0,
            disabled=not bool(all_rostered_names),
            key="listone_league_status",
        )
    with f4:
        teams_list = ["Tutte"] + sorted(work_df["Squadra"].dropna().astype(str).unique().tolist())
        team_filter = st.selectbox(
            "Squadra",
            options=teams_list,
            index=0,
            key="listone_team_filter",
        )

    quick_tags = st.multiselect(
        "Tag Rapidi",
        options=list(QUICK_TAG_OPTIONS),
        default=[],
        placeholder="Filtra per Rigoristi, Bug di Listone, Occasioni, Diffidati...",
        key="listone_quick_tags",
    )

    # Pre-calcolo prezzi scalati + filtri numerici in expander compatto
    default_budget_val = int(default_budget) if default_budget > 0 else 500
    budget_asta = int(st.session_state.get("listone_budget_asta", default_budget_val))
    work_df_preview = scale_auction_prices(work_df, budget_asta=budget_asta, base_budget=500)
    max_pca_scaled = max(10, int(round(float(work_df_preview["Prezzo Asta (cr)"].max() or 100))))

    with st.expander("Filtri avanzati (PV minime, Budget Asta, Fascia Prezzo)", expanded=False):
        a1, a2, a3 = st.columns([1.0, 1.0, 1.5])
        with a1:
            max_pv = int(work_df["PV"].max()) if not work_df.empty else 13
            min_pv = st.slider(
                "PV minime",
                min_value=0,
                max_value=max(max_pv, 1),
                value=0,
                key="listone_min_pv",
            )
        with a2:
            budget_asta = int(
                st.number_input(
                    "Budget Asta Lega",
                    min_value=100,
                    max_value=2000,
                    value=default_budget_val,
                    step=50,
                    help="Scala dinamicamente Prezzo Asta (PCA Classic) e Max Bid (+15%).",
                    key="listone_budget_asta",
                )
            )
        with a3:
            price_range = st.slider(
                "Fascia Prezzo (PCA cr)",
                min_value=0,
                max_value=max_pca_scaled,
                value=(0, max_pca_scaled),
                step=1,
                key="listone_price_range",
            )

    work_df = scale_auction_prices(work_df, budget_asta=int(budget_asta), base_budget=500)

    # Applicazione filtri
    filtered = work_df.copy()
    rostered_lower = {n.strip().lower() for n in all_rostered_names if n.strip()}
    if rostered_lower:
        in_roster_mask = filtered["Nome"].astype(str).str.strip().str.lower().isin(rostered_lower)
        if league_status == "🟢 Solo Svincolati":
            filtered = filtered[~in_roster_mask]
        elif league_status == "🔒 Già nelle Rose":
            filtered = filtered[in_roster_mask]

    if role_filter != "Tutti":
        filtered = filtered[filtered["R"] == role_filter]
    if team_filter != "Tutte":
        filtered = filtered[filtered["Squadra"] == team_filter]
    if search_query.strip():
        q = search_query.strip().lower()
        filtered = filtered[filtered["Nome"].astype(str).str.lower().str.contains(q, regex=False)]
    if min_pv > 0:
        filtered = filtered[filtered["PV"] >= min_pv]

    p_lo, p_hi = price_range
    if p_lo > 0 or p_hi < max_pca_scaled:
        filtered = filtered[
            (filtered["Prezzo Asta (cr)"] >= float(p_lo))
            & (filtered["Prezzo Asta (cr)"] <= float(p_hi))
        ]

    # Colonne display badge
    if "stato_infermeria" in filtered.columns:
        stops_s = filtered["giornate_stop"] if "giornate_stop" in filtered.columns else [0] * len(filtered)
        filtered["Infermeria"] = [
            format_injury_badge(st_i, sp_i)
            for st_i, sp_i in zip(filtered["stato_infermeria"], stops_s)
        ]
    else:
        filtered["Infermeria"] = "OK"
    filtered["Titolarità"] = (
        filtered["titolarita_tag"].astype(str)
        if "titolarita_tag" in filtered.columns
        else "—"
    )
    filtered["Rigorista"] = (
        filtered["rigorista_badge"].fillna("").astype(str)
        if "rigorista_badge" in filtered.columns
        else ""
    )
    filtered["Badge"] = filtered["bug_badge"].fillna("").astype(str)
    filtered["Diff."] = (
        filtered["diffidato"].astype(bool).map(lambda d: "DIFF" if d else "")
        if "diffidato" in filtered.columns
        else ""
    )

    if quick_tags and not filtered.empty:
        tag_mask = pd.Series(False, index=filtered.index)
        if "🎯 Rigoristi" in quick_tags:
            tag_mask = tag_mask | (filtered["Rigorista"].astype(str).str.strip() != "")
        if "⚡ Bug di Listone" in quick_tags:
            tag_mask = tag_mask | filtered["Badge"].astype(str).str.contains("⚡ Bug", regex=False)
        if "💎 Occasioni" in quick_tags:
            tag_mask = tag_mask | (
                filtered["Badge"].astype(str).str.contains("💎", regex=False)
                | (
                    (pd.to_numeric(filtered["Under/Over"], errors="coerce").fillna(0.0) <= -0.35)
                    & (pd.to_numeric(filtered["PV"], errors="coerce").fillna(0) >= 4)
                )
            )
        if "🟨 Diffidati" in quick_tags:
            tag_mask = tag_mask | (filtered["Diff."].astype(str).str.strip() != "")
        if "🏥 Infortunati/Squalificati" in quick_tags and "stato_infermeria" in filtered.columns:
            tag_mask = tag_mask | (filtered["stato_infermeria"].astype(str) != STATO_DISPONIBILE)
        filtered = filtered[tag_mask]

    sort_col, sort_asc, main_lbl = SORT_OPTIONS[sort_choice]
    if sort_col not in filtered.columns:
        sort_col, sort_asc, main_lbl = "Overall", False, "OVERALL"
    filtered = filtered.sort_values(
        by=[sort_col, "Overall"] if sort_col != "Overall" else ["Overall", "xFM"],
        ascending=[sort_asc, False] if sort_col != "Overall" else [False, False],
        na_position="last",
    ).reset_index(drop=True)

    # KPI riepilogativi OLED
    pen_cnt = int((filtered["Rigorista"].astype(str).str.strip() != "").sum()) if not filtered.empty else 0
    bug_cnt = int(filtered["Badge"].astype(str).str.contains("⚡ Bug", regex=False).sum()) if not filtered.empty else 0
    val_cnt = int(filtered["Badge"].astype(str).str.contains("💎", regex=False).sum()) if not filtered.empty else 0
    if not filtered.empty:
        top_ov = filtered.sort_values("Overall", ascending=False).iloc[0]
        top_xfm = filtered.sort_values("xFM", ascending=False).iloc[0]
        top_ov_val = f"{float(top_ov['Overall']):.1f}"
        top_ov_sub = f"{top_ov['Nome']} ({top_ov['Squadra']})"
        top_xfm_val = f"{float(top_xfm['xFM']):.2f}"
        top_xfm_sub = f"{top_xfm['Nome']} ({top_xfm['Squadra']})"
    else:
        top_ov_val, top_ov_sub = "—", "Nessun giocatore"
        top_xfm_val, top_xfm_sub = "—", "Nessun giocatore"

    render_oled_kpi_grid(
        [
            {"label": "Giocatori Filtrati", "value": f"{len(filtered)}", "sub": f"su {len(master_df)} · Budget {budget_asta} cr"},
            {"label": "Top Overall", "value": top_ov_val, "sub": top_ov_sub},
            {"label": "Top xFM", "value": top_xfm_val, "sub": top_xfm_sub},
            {"label": "Bug / Valore", "value": f"{bug_cnt} / {val_cnt}", "sub": f"{pen_cnt} rigoristi"},
        ],
        cols=4,
    )

    if filtered.empty:
        render_empty_state(
            "",
            "Nessun giocatore trovato",
            "Prova ad allargare i filtri su ruolo, stato lega, tag rapidi o fascia prezzo.",
        )
    else:
        available_cols = [
            c
            for c in LISTONE_DISPLAY_COLS
            if c in filtered.columns and (c != "Gs" or role_filter in ("Tutti", "P"))
        ]
        export_df = filtered[available_cols].copy()
        csv_bytes = export_df.to_csv(index=False).encode("utf-8")

        mode_col, extra_col, exp_col = st.columns([1.85, 1.15, 0.95])
        with mode_col:
            display_mode = st.radio(
                "Modalità visualizzazione",
                options=["Vista Card Scout", "Vista Tabella"],
                index=0,
                horizontal=True,
                key="listone_display_mode",
                label_visibility="collapsed",
            )
        with extra_col:
            show_all_cols = False
            if display_mode == "Vista Tabella":
                show_all_cols = st.toggle(
                    "Tutte le colonne",
                    value=False,
                    key="listone_show_all_cols",
                )
            else:
                st.caption(f"Ordinato per **{sort_choice}** · {SCOUT_PAGE_SIZE} per pagina")
        with exp_col:
            st.download_button(
                "Esporta CSV",
                data=csv_bytes,
                file_name="listone_filtrato.csv",
                mime="text/csv",
                key="listone_export_csv_btn",
                width="stretch",
            )

        if display_mode == "Vista Card Scout":
            total_rows = len(filtered)
            total_pages = max(1, math.ceil(total_rows / SCOUT_PAGE_SIZE))
            cur_page = int(st.session_state.get("scout_page_num", 1))
            if cur_page < 1 or cur_page > total_pages:
                cur_page = 1
                st.session_state["scout_page_num"] = 1

            start_idx = (cur_page - 1) * SCOUT_PAGE_SIZE
            end_idx = min(start_idx + SCOUT_PAGE_SIZE, total_rows)
            page_df = filtered.iloc[start_idx:end_idx]

            selected_focus = str(st.session_state.get("listone_trend_player", "") or "")
            rows_html: list[str] = []
            for rec in page_df.to_dict(orient="records"):
                s1_lbl, s1_val = _format_scout_stat(rec, stat_1_choice)
                s2_lbl, s2_val = _format_scout_stat(rec, stat_2_choice)
                m_val, m_lbl = _format_main_metric(rec, sort_col, main_lbl)
                rows_html.append(
                    build_scout_player_row_html(
                        nome=str(rec.get("Nome", "—")),
                        ruolo=str(rec.get("R", "")),
                        squadra=str(rec.get("Squadra", "—")),
                        stat1_label=s1_lbl,
                        stat1_val=s1_val,
                        stat2_label=s2_lbl,
                        stat2_val=s2_val,
                        main_val=m_val,
                        main_label=m_lbl,
                        badges=_row_mini_badges(rec),
                        is_selected=(str(rec.get("Nome", "")) == selected_focus),
                    )
                )
            render_scout_player_list(rows_html)

            if total_pages > 1:
                p_prev, p_info, p_next = st.columns([0.95, 2.1, 0.95])
                with p_prev:
                    if st.button("← Prec.", key="scout_prev_page", disabled=(cur_page <= 1), width="stretch"):
                        st.session_state["scout_page_num"] = cur_page - 1
                        st.rerun()
                with p_info:
                    st.markdown(
                        f'<div style="text-align:center; font-size:0.78rem; color:#8B92A0; padding-top:0.45rem;">'
                        f"Pagina <strong style='color:#FFFFFF;'>{cur_page}</strong> / {total_pages} "
                        f"({start_idx + 1}–{end_idx} di {total_rows})"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                with p_next:
                    if st.button("Succ. →", key="scout_next_page", disabled=(cur_page >= total_pages), width="stretch"):
                        st.session_state["scout_page_num"] = cur_page + 1
                        st.rerun()
        else:
            compact_cols = [c for c in LISTONE_COMPACT_COLS if c in filtered.columns]
            if role_filter == "P":
                compact_cols = ["Gs" if c == "Gol" else c for c in compact_cols if c != "Ass"]
                compact_cols = [c for c in compact_cols if c in filtered.columns]
            table_source_cols = available_cols if show_all_cols else compact_cols
            table_df = filtered[table_source_cols].copy()

            style_format_all = {
                "Prezzo Asta (cr)": "{:.1f}",
                "Max Bid (+15%)": "{:.1f}",
                "xFM": "{:.2f}",
                "FM": "{:.2f}",
                "Under/Over": "{:+.2f}",
                "xMV": "{:.2f}",
                "MV": "{:.2f}",
                "xPV": "{:.1f}",
                "Trend": "{:+.2f}",
                "FIA": "{:+.2f}",
                "hMV": "{:.2f}",
                "hFM": "{:.2f}",
                "PMA Classic": "{:.1f}",
            }
            style_fmt = {k: v for k, v in style_format_all.items() if k in table_df.columns}
            styled = table_df.style
            if "Under/Over" in table_df.columns:
                styled = styled.map(_style_under_over, subset=["Under/Over"])
            if "Trend" in table_df.columns:
                styled = styled.map(_style_trend, subset=["Trend"])
            styled = styled.format(style_fmt, na_rep="-")

            st.dataframe(
                styled,
                hide_index=True,
                height=460,
                width="stretch",
                column_config={
                    "R": st.column_config.TextColumn("R", width="small"),
                    "Badge": st.column_config.TextColumn("Segnale"),
                    "Overall": st.column_config.ProgressColumn("Overall", min_value=40.0, max_value=99.0, format="%.1f"),
                    "Prezzo Asta (cr)": st.column_config.NumberColumn("Prezzo Asta"),
                    "Max Bid (+15%)": st.column_config.NumberColumn("Max Bid"),
                    "Under/Over": st.column_config.NumberColumn("Buy/Sell Δ"),
                    "PV/G": st.column_config.TextColumn("PV"),
                    "Tit%": st.column_config.NumberColumn("Tit%", format="%.0f%%"),
                    "Gol": st.column_config.NumberColumn("Gol", format="%d"),
                    "Ass": st.column_config.NumberColumn("Ass", format="%d"),
                    "Amm": st.column_config.NumberColumn("Amm", format="%d"),
                    "Esp": st.column_config.NumberColumn("Esp", format="%d"),
                    "Gs": st.column_config.NumberColumn("Gs", format="%d"),
                    "xPV": st.column_config.NumberColumn("Pres. Attese"),
                    "Forma": st.column_config.ProgressColumn("Forma", min_value=0.0, max_value=100.0, format="%.1f"),
                    "FIA": st.column_config.NumberColumn("Impatto Allen."),
                    "hMV": st.column_config.NumberColumn("Storico MV"),
                    "hFM": st.column_config.NumberColumn("Storico FM"),
                    "PMA Classic": st.column_config.NumberColumn("PMA"),
                },
            )

        # ------------------------------------------------------------------
        # Player Card OLED + Trend Stagionale Giocatore & Ranking di Ruolo
        # ------------------------------------------------------------------
        st.divider()
        st.markdown("### Trend Stagionale Giocatore & Ranking di Ruolo")
        trend_opts = filtered["Nome"].astype(str).tolist()
        if st.session_state.get("listone_trend_player") not in trend_opts:
            st.session_state["listone_trend_player"] = trend_opts[0]
        t_sel_col, t_info_col = st.columns([1.35, 2.25])
        with t_sel_col:
            selected_player_nm = st.selectbox(
                "Apri scheda giocatore",
                options=trend_opts,
                key="listone_trend_player",
            )
        sel_row = filtered[filtered["Nome"].astype(str) == selected_player_nm].iloc[0]
        rank_pos, rank_tot, role_plural = compute_player_role_rank(work_df, selected_player_nm)

        with t_info_col:
            render_oled_kpi_grid(
                [
                    {"label": "Ranking di Ruolo", "value": f"#{rank_pos}/{rank_tot}", "sub": role_plural},
                    {"label": "Overall", "value": f"{float(sel_row['Overall']):.1f}", "sub": f"xFM {float(sel_row['xFM']):.2f} · FM {float(sel_row['FM']):.2f}"},
                    {"label": "Trend", "value": f"{float(sel_row.get('Trend', 0.0)):+.2f}", "sub": str(sel_row.get("Titolarità") or "—")},
                ],
                cols=3,
            )

        voti_df = (
            pd.DataFrame()
            if is_demo_mode
            else _load_voti_giornate_cached(str(DEFAULT_VOTI_DIR))
        )
        render_player_card(sel_row, voti_giornate_df=voti_df, current_g=current_g)
        trend_df, is_real_trend = get_player_matchday_trend(
            sel_row,
            voti_giornate_df=voti_df,
            current_g=current_g,
        )
        if trend_df.empty:
            render_empty_state(
                "",
                f"Nessuna presenza a voto per {selected_player_nm}",
                "Il giocatore ha 0 presenze a voto nella stagione corrente.",
            )
        else:
            fig_trend = go.Figure()
            fig_trend.add_trace(
                go.Scatter(
                    x=trend_df["G"],
                    y=trend_df["Voto"],
                    mode="lines+markers",
                    name="Voto Puro",
                    line={"color": "#3B82F6", "width": 2.4},
                    marker={"size": 7, "color": "#3B82F6"},
                )
            )
            fig_trend.add_trace(
                go.Scatter(
                    x=trend_df["G"],
                    y=trend_df["Fantavoto"],
                    mode="lines+markers",
                    name="Fantavoto",
                    line={"color": "#22C55E", "width": 2.6},
                    marker={"size": 7, "color": "#22C55E"},
                )
            )
            fig_trend.add_hline(
                y=6.0,
                line_dash="dot",
                line_color="rgba(139, 146, 160, 0.45)",
                annotation_text="6.0",
                annotation_font_color="#8B92A0",
            )
            fig_trend.update_layout(
                xaxis_title="Giornata Serie A",
                yaxis_title="Voto / Fantavoto",
                margin={"l": 20, "r": 20, "t": 24, "b": 20},
                legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
            )
            style_plotly_figure(fig_trend, height=295)
            st.plotly_chart(fig_trend, width="stretch")
            st.caption(
                "Fonte serie storica: voti reali `voti_giornate/`."
                if is_real_trend
                else "Fonte serie storica: simulazione coerente con `MV`, `FM`, `Trend` e volatilità (Demo Mode / voti giornata non presenti)."
            )

        with st.expander("Analisi Grafica Buy-Low / Sell-High (xFM vs FM)", expanded=False):
            scatter_df = filtered[filtered["PV"] > 0].copy()
            if scatter_df.empty:
                render_empty_state(
                    "",
                    "Nessun giocatore con presenze a voto",
                    "Imposta PV minime o filtri differenti per visualizzare lo scatter xFM vs FM.",
                )
            else:
                min_axis = float(min(scatter_df["xFM"].min(), scatter_df["FM"].min())) - 0.3
                max_axis = float(max(scatter_df["xFM"].max(), scatter_df["FM"].max())) + 0.3

                fig = go.Figure()
                fig.add_trace(
                    go.Scatter(
                        x=[min_axis, max_axis],
                        y=[min_axis, max_axis],
                        mode="lines",
                        name="FM = xFM",
                        line={"color": "#525866", "dash": "dash", "width": 1.5},
                        hoverinfo="skip",
                    )
                )

                for role in ROLE_ORDER:
                    sub = scatter_df[scatter_df["R"] == role]
                    if sub.empty:
                        continue
                    custom = sub[["Nome", "Squadra", "Overall", "Under/Over", "PV", "Prezzo Asta (cr)"]].to_numpy()
                    fig.add_trace(
                        go.Scatter(
                            x=sub["xFM"],
                            y=sub["FM"],
                            mode="markers",
                            name=f"Ruolo {role}",
                            marker={
                                "size": 9,
                                "color": ROLE_COLORS[role],
                                "opacity": 0.90,
                                "line": {"width": 0.7, "color": "#000000"},
                            },
                            customdata=custom,
                            hovertemplate=(
                                "<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
                                "xFM: %{x:.2f} | FM: %{y:.2f}<br>"
                                "Overall: %{customdata[2]:.1f} | Under/Over: %{customdata[3]:+.2f} | PV: %{customdata[4]}<br>"
                                "Prezzo Asta: %{customdata[5]:.1f} cr"
                                "<extra></extra>"
                            ),
                        )
                    )

                fig.add_annotation(
                    x=max_axis - 0.15,
                    y=min_axis + 0.25,
                    text="BUY-LOW (sfortunati)",
                    showarrow=False,
                    xanchor="right",
                    font={"color": "#22C55E", "size": 11},
                )
                fig.add_annotation(
                    x=min_axis + 0.15,
                    y=max_axis - 0.25,
                    text="SELL-HIGH (overperforming)",
                    showarrow=False,
                    xanchor="left",
                    font={"color": "#EF4444", "size": 11},
                )
                fig.update_layout(
                    xaxis_title="xFM (FantaMedia Attesa)",
                    yaxis_title="FM (FantaMedia Reale)",
                    margin={"l": 20, "r": 20, "t": 28, "b": 20},
                    legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
                )
                style_plotly_figure(fig, height=430)
                st.plotly_chart(fig, width="stretch")

    # ------------------------------------------------------------------
    # Expander Storico Variazioni Listone (Changelog)
    # ------------------------------------------------------------------
    st.divider()
    cl_df = load_listone_changelog(changelog_path) if changelog_path is not None else pd.DataFrame()
    with st.expander(f"Storico Variazioni Listone ({len(cl_df)} eventi)", expanded=False):
        if cl_df.empty:
            render_empty_state(
                "",
                "Nessuna variazione registrata",
                "Lo storico si popola automaticamente ad ogni aggiornamento settimanale (`weekly_update.py`).",
            )
        else:
            cl_c1, cl_c2 = st.columns([1.4, 1.0])
            with cl_c1:
                cl_type_filter = st.selectbox(
                    "Filtra tipo variazione",
                    options=[
                        "Tutte",
                        "Nuovi Arrivi",
                        "Uscite",
                        "Cambi Quotazione",
                        "Cambi Squadra",
                    ],
                    index=0,
                    key="listone_changelog_type_filter",
                )
            with cl_c2:
                dates_opts = ["Tutte"] + sorted(cl_df["data"].dropna().astype(str).unique().tolist(), reverse=True)
                cl_date_filter = st.selectbox(
                    "Filtra data",
                    options=dates_opts,
                    index=0,
                    key="listone_changelog_date_filter",
                )

            cl_view = cl_df.copy()
            if cl_type_filter == "Nuovi Arrivi":
                cl_view = cl_view[cl_view["tipo_variazione"] == CHANGE_NEW]
            elif cl_type_filter == "Uscite":
                cl_view = cl_view[cl_view["tipo_variazione"] == CHANGE_EXIT]
            elif cl_type_filter == "Cambi Quotazione":
                cl_view = cl_view[cl_view["tipo_variazione"].isin([CHANGE_PRICE_UP, CHANGE_PRICE_DOWN])]
            elif cl_type_filter == "Cambi Squadra":
                cl_view = cl_view[cl_view["tipo_variazione"] == CHANGE_TEAM]

            if cl_date_filter != "Tutte":
                cl_view = cl_view[cl_view["data"].astype(str) == cl_date_filter]

            if cl_view.empty:
                render_empty_state(
                    "",
                    "Nessuna variazione per i filtri selezionati",
                    "Prova a selezionare 'Tutte' su tipo variazione o data.",
                )
            else:
                cl_disp = cl_view.rename(
                    columns={
                        "data": "Data",
                        "giornata": "G",
                        "tipo_variazione": "Variazione",
                        "dettaglio": "Dettaglio",
                        "delta_num": "Delta",
                    }
                )
                st.dataframe(
                    cl_disp,
                    hide_index=True,
                    height=280,
                    width="stretch",
                    column_config={
                        "Delta": st.column_config.NumberColumn("Delta", format="%+.2f"),
                    },
                )


def render_tab_listone(
    master_df: pd.DataFrame,
    all_rostered_names: set[str],
    default_budget: int = 500,
    changelog_path: Path | str | None = DEFAULT_CHANGELOG_PATH,
    is_demo_mode: bool = False,
    calendario_path: Path | str = DEFAULT_CALENDARIO_PATH,
    only_view: str | None = None,
) -> None:
    """Renderizza le viste Listone OLED: Calciatori, Squadre, Allenatori, Osservati, Confronto 1 vs 1.

    Con `only_view` valorizzato (es. dalla navigazione v5.0) mostra direttamente quella vista
    senza il selettore interno.
    """
    view_players = "Calciatori"
    view_teams = "Squadre"
    view_coaches = "Allenatori"
    view_watchlists = "Osservati"
    view_compare = "Confronto 1 vs 1"
    all_views = [view_players, view_teams, view_coaches, view_watchlists, view_compare]
    if only_view in all_views:
        selected_view = str(only_view)
    else:
        selected_view = st.radio(
            "Vista Listone",
            options=all_views,
            index=0,
            horizontal=True,
            key="listone_view_mode",
            label_visibility="collapsed",
        )

    work_df = master_df.copy()
    current_g = detect_current_matchday(work_df)
    work_df = enrich_classic_stats_columns(work_df, current_g=current_g)
    work_df = attach_fia_column(work_df)
    if "bug_badge" not in work_df.columns:
        work_df["bug_badge"] = compute_listone_bugs(work_df)
    else:
        work_df["bug_badge"] = work_df["bug_badge"].fillna("").astype(str)

    coaches_registry = load_coaches_registry(
        coaches_map_path=None if is_demo_mode else DEFAULT_COACHES_MAP_PATH
    )

    if selected_view == view_compare:
        view_slug = "cmp"
    elif selected_view == view_teams:
        view_slug = "teams"
    elif selected_view == view_coaches:
        view_slug = "coaches"
    elif selected_view == view_watchlists:
        view_slug = "watchlists"
    else:
        view_slug = "players"

    view_slot = st.empty()
    with view_slot.container(key=f"listone_view_slot_{view_slug}"):
        if selected_view == view_compare:
            _render_player_comparison_view(
                work_df=work_df,
                current_g=current_g,
                is_demo_mode=is_demo_mode,
                calendario_path=calendario_path,
            )
        elif selected_view == view_watchlists:
            _render_watchlists_view(work_df=work_df, is_demo_mode=is_demo_mode)
        elif selected_view == view_teams:
            _render_teams_explorer_view(
                work_df=work_df,
                calendario_path=calendario_path,
                is_demo_mode=is_demo_mode,
                coaches_registry=coaches_registry,
            )
        elif selected_view == view_coaches:
            _render_coaches_explorer_view(
                work_df=work_df,
                coaches_registry=coaches_registry,
                calendario_path=calendario_path,
                is_demo_mode=is_demo_mode,
            )
        else:
            _render_players_view(
                work_df=work_df,
                master_df=master_df,
                all_rostered_names=all_rostered_names,
                default_budget=default_budget,
                changelog_path=changelog_path,
                is_demo_mode=is_demo_mode,
                current_g=current_g,
            )
