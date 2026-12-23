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
from engine.share_cards import render_compare_share_png
from engine.scout_metrics import (
    SCOUT_INDICATOR_BY_KEY,
    SCOUT_INDICATOR_CATALOG,
    SCOUT_INDICATOR_CATEGORIES,
    attach_scout_indicators,
    filter_and_sort_scout_df,
    format_scout_indicator_value,
)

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
    ch_title, ch_png = st.columns([4.6, 1.5], vertical_alignment="center")
    with ch_title:
        st.subheader("Confronto Diretto 1 vs 1")
    with ch_png:
        cmp_png_slot = st.empty()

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
    active_cmp_rows = cmp_res["next_matchday_rows"] if cmp_subview == "Prossima giornata" else cmp_res["season_rows"]
    safe_a = "".join(ch for ch in str(card_a["nome"]).lower().replace(" ", "_") if ch.isalnum() or ch == "_")[:24] or "a"
    safe_b = "".join(ch for ch in str(card_b["nome"]).lower().replace(" ", "_") if ch.isalnum() or ch == "_")[:24] or "b"
    cmp_png_bytes = render_compare_share_png(
        player_a=card_a,
        player_b=card_b,
        mode_label=str(cmp_subview),
        rows=active_cmp_rows,
    )
    with cmp_png_slot:
        st.download_button(
            "📤 Condividi PNG",
            data=cmp_png_bytes,
            file_name=f"confronto_{safe_a}_vs_{safe_b}.png",
            mime="image/png",
            key="compare_share_png_btn",
            width="stretch",
        )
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


_SCOUT_SLOT_LABELS: list[str] = [
    "Tutti",
    "1° Slot",
    "2° Slot",
    "3° Slot",
    "4° Slot",
    "5° Slot",
    "6° Slot",
    "7° Slot",
    "8° Slot",
    ">8° Slot",
]
_SCOUT_SLOT_TO_INT: dict[str, int] = {
    "1° Slot": 1,
    "2° Slot": 2,
    "3° Slot": 3,
    "4° Slot": 4,
    "5° Slot": 5,
    "6° Slot": 6,
    "7° Slot": 7,
    "8° Slot": 8,
    ">8° Slot": 9,
}
_SCOUT_PCT_OPTIONS: list[str] = ["Tutti", ">25%", ">50%", ">75%"]
_SCOUT_PCT_TO_VAL: dict[str, float] = {"Tutti": 0.0, ">25%": 25.0, ">50%": 50.0, ">75%": 75.0}
_SCOUT_SCORE_OPTIONS: list[str] = [
    "Tutti",
    ">5.50",
    ">5.75",
    ">6.00",
    ">6.25",
    ">6.50",
    ">6.75",
    ">7.00",
]
_SCOUT_SCORE_TO_VAL: dict[str, float] = {
    "Tutti": 0.0,
    ">5.50": 5.50,
    ">5.75": 5.75,
    ">6.00": 6.00,
    ">6.25": 6.25,
    ">6.50": 6.50,
    ">6.75": 6.75,
    ">7.00": 7.00,
}


def _default_applied_scout_filters() -> dict[str, Any]:
    return {
        "slots": [],
        "teams": [],
        "min_pv_pct": 0.0,
        "min_xpv_pct": 0.0,
        "min_fm": 0.0,
        "min_xfm": 0.0,
        "min_mvnob": 0.0,
    }


def _count_active_scout_filters(applied: dict[str, Any]) -> int:
    cnt = 0
    if applied.get("slots"):
        cnt += 1
    if applied.get("teams"):
        cnt += 1
    for k in ("min_pv_pct", "min_xpv_pct", "min_fm", "min_xfm", "min_mvnob"):
        if float(applied.get(k, 0.0) or 0.0) > 0.0:
            cnt += 1
    return cnt


def _toggle_scout_role(role_code: str) -> None:
    cur = list(st.session_state.get("scout_roles_selected") or [])
    if role_code in cur:
        cur.remove(role_code)
    else:
        cur.append(role_code)
    st.session_state["scout_roles_selected"] = cur
    st.session_state["scout_page_num"] = 1


def _toggle_scout_sort_dir() -> None:
    st.session_state["scout_sort_asc"] = not bool(st.session_state.get("scout_sort_asc", False))
    st.session_state["scout_page_num"] = 1


def _toggle_scout_filters_drawer() -> None:
    opening = not bool(st.session_state.get("scout_show_filters", False))
    st.session_state["scout_show_filters"] = opening
    if opening:
        st.session_state["scout_show_indicators"] = False
        applied = dict(st.session_state.get("scout_applied_filters") or _default_applied_scout_filters())
        st.session_state["scout_draft_teams"] = list(applied.get("teams") or [])
        slots_int = list(applied.get("slots") or [])
        int_to_lbl = {v: k for k, v in _SCOUT_SLOT_TO_INT.items()}
        slot_lbls = [int_to_lbl[s] for s in slots_int if s in int_to_lbl] or ["Tutti"]
        st.session_state["scout_flt_slots_pills"] = slot_lbls
        st.session_state["scout_flt_slots_prev"] = list(slot_lbls)


def _toggle_scout_indicators_drawer() -> None:
    opening = not bool(st.session_state.get("scout_show_indicators", False))
    st.session_state["scout_show_indicators"] = opening
    if opening:
        st.session_state["scout_show_filters"] = False
        st.session_state["scout_draft_indicators"] = list(st.session_state.get("scout_card_indicators") or [])[:2]


def _on_scout_slots_pills_change() -> None:
    cur = list(st.session_state.get("scout_flt_slots_pills") or [])
    prev = list(st.session_state.get("scout_flt_slots_prev") or ["Tutti"])
    if not cur:
        nxt = ["Tutti"]
    elif "Tutti" in cur and len(cur) > 1:
        nxt = ["Tutti"] if "Tutti" not in prev else [x for x in cur if x != "Tutti"]
    else:
        nxt = cur
    st.session_state["scout_flt_slots_pills"] = nxt
    st.session_state["scout_flt_slots_prev"] = list(nxt)


def _toggle_scout_draft_team(team_name: str | None) -> None:
    if team_name is None:
        st.session_state["scout_draft_teams"] = []
        return
    cur = list(st.session_state.get("scout_draft_teams") or [])
    if team_name in cur:
        cur.remove(team_name)
    else:
        cur.append(team_name)
    st.session_state["scout_draft_teams"] = cur


def _toggle_scout_draft_indicator(ind_key: str) -> None:
    cur = list(st.session_state.get("scout_draft_indicators") or [])
    if ind_key in cur:
        cur.remove(ind_key)
    elif len(cur) < 2:
        cur.append(ind_key)
    else:
        cur = [cur[-1], ind_key]
    st.session_state["scout_draft_indicators"] = cur


def _apply_scout_filters() -> None:
    slot_pills = list(st.session_state.get("scout_flt_slots_pills") or ["Tutti"])
    slots_int = [
        _SCOUT_SLOT_TO_INT[lbl]
        for lbl in slot_pills
        if lbl in _SCOUT_SLOT_TO_INT
    ] if "Tutti" not in slot_pills else []

    pv_lbl = str(st.session_state.get("scout_flt_pv_pills") or "Tutti")
    xpv_lbl = str(st.session_state.get("scout_flt_xpv_pills") or "Tutti")
    fm_lbl = str(st.session_state.get("scout_flt_fm_pills") or "Tutti")
    xfm_lbl = str(st.session_state.get("scout_flt_xfm_pills") or "Tutti")
    mvnob_lbl = str(st.session_state.get("scout_flt_mvnob_pills") or "Tutti")

    st.session_state["scout_applied_filters"] = {
        "slots": slots_int,
        "teams": list(st.session_state.get("scout_draft_teams") or []),
        "min_pv_pct": _SCOUT_PCT_TO_VAL.get(pv_lbl, 0.0),
        "min_xpv_pct": _SCOUT_PCT_TO_VAL.get(xpv_lbl, 0.0),
        "min_fm": _SCOUT_SCORE_TO_VAL.get(fm_lbl, 0.0),
        "min_xfm": _SCOUT_SCORE_TO_VAL.get(xfm_lbl, 0.0),
        "min_mvnob": _SCOUT_SCORE_TO_VAL.get(mvnob_lbl, 0.0),
    }
    st.session_state["scout_show_filters"] = False
    st.session_state["scout_page_num"] = 1


def _reset_scout_filters() -> None:
    st.session_state["scout_applied_filters"] = _default_applied_scout_filters()
    st.session_state["scout_draft_teams"] = []
    st.session_state["scout_flt_slots_pills"] = ["Tutti"]
    st.session_state["scout_flt_slots_prev"] = ["Tutti"]
    st.session_state["scout_flt_pv_pills"] = "Tutti"
    st.session_state["scout_flt_xpv_pills"] = "Tutti"
    st.session_state["scout_flt_fm_pills"] = "Tutti"
    st.session_state["scout_flt_xfm_pills"] = "Tutti"
    st.session_state["scout_flt_mvnob_pills"] = "Tutti"
    st.session_state["scout_page_num"] = 1


def _apply_scout_indicators() -> None:
    st.session_state["scout_card_indicators"] = list(st.session_state.get("scout_draft_indicators") or [])[:2]
    st.session_state["scout_show_indicators"] = False


def _clear_scout_indicators() -> None:
    st.session_state["scout_draft_indicators"] = []
    st.session_state["scout_card_indicators"] = []


def _render_players_view(
    work_df: pd.DataFrame,
    master_df: pd.DataFrame,
    all_rostered_names: set[str],
    default_budget: int,
    changelog_path: Path | str | None,
    is_demo_mode: bool,
    current_g: int,
    league_size: int = 8,
) -> None:
    """Renderizza la vista Calciatori OLED Scout v5.0 Fase 4 (`Filtra`, `Ordinamento`, `Indicatori card`)."""
    # Inizializzazione stato filtri e indicatori
    if "scout_roles_selected" not in st.session_state:
        st.session_state["scout_roles_selected"] = []
    if "scout_sort_asc" not in st.session_state:
        st.session_state["scout_sort_asc"] = False
    if "scout_applied_filters" not in st.session_state:
        st.session_state["scout_applied_filters"] = _default_applied_scout_filters()
    if "scout_card_indicators" not in st.session_state:
        st.session_state["scout_card_indicators"] = []
    if "scout_draft_indicators" not in st.session_state:
        st.session_state["scout_draft_indicators"] = list(st.session_state["scout_card_indicators"])
    if "scout_draft_teams" not in st.session_state:
        st.session_state["scout_draft_teams"] = list(st.session_state["scout_applied_filters"].get("teams") or [])
    if "scout_show_filters" not in st.session_state:
        st.session_state["scout_show_filters"] = False
    if "scout_show_indicators" not in st.session_state:
        st.session_state["scout_show_indicators"] = False

    voti_df = (
        pd.DataFrame()
        if is_demo_mode
        else _load_voti_giornate_cached(str(DEFAULT_VOTI_DIR))
    )

    default_budget_val = int(default_budget) if default_budget > 0 else 500
    budget_asta = int(st.session_state.get("listone_budget_asta", default_budget_val))
    scaled_work = scale_auction_prices(work_df, budget_asta=budget_asta, base_budget=500)
    scout_df = attach_scout_indicators(
        scaled_work,
        voti_df=voti_df,
        league_size=league_size,
        current_giornata=current_g,
    )
    if "Prezzo Asta (cr)" in scaled_work.columns:
        scout_df["PCA"] = pd.to_numeric(scaled_work["Prezzo Asta (cr)"], errors="coerce").round(1)

    applied_filters: dict[str, Any] = dict(st.session_state["scout_applied_filters"])
    n_active_flt = _count_active_scout_filters(applied_filters)

    # ── Riga 1: Cerca giocatori + Filtra ────────────────────────────────────
    c_search, c_flt = st.columns([4.2, 1.15], vertical_alignment="center")
    with c_search:
        search_query = st.text_input(
            "Cerca giocatori",
            placeholder="Cerca giocatori...",
            key="scout_search_q",
            label_visibility="collapsed",
        )
    with c_flt:
        flt_label = f"Filtra ({n_active_flt})" if n_active_flt > 0 else "Filtra"
        st.button(
            flt_label,
            key="scout_toggle_filters_btn",
            type="primary" if (n_active_flt > 0 or st.session_state["scout_show_filters"]) else "secondary",
            width="stretch",
            on_click=_toggle_scout_filters_drawer,
        )

    # ── Riga 2: Toggle ruolo P/D/C/A + Ordinamento descrittivo + Direzione ──
    selected_roles: list[str] = list(st.session_state.get("scout_roles_selected") or [])
    sort_keys = [item["key"] for item in SCOUT_INDICATOR_CATALOG]
    if st.session_state.get("scout_sort_by") not in sort_keys:
        st.session_state["scout_sort_by"] = "Overall"

    r_cols = st.columns([0.48, 0.48, 0.48, 0.48, 2.6, 0.56], vertical_alignment="center")
    for idx, r_code in enumerate(ROLE_ORDER):
        with r_cols[idx]:
            with st.container(key=f"scout_role_btn_{r_code}"):
                st.button(
                    r_code,
                    key=f"scout_role_toggle_{r_code}",
                    type="primary" if r_code in selected_roles else "secondary",
                    width="stretch",
                    on_click=_toggle_scout_role,
                    args=(r_code,),
                )
    with r_cols[4]:
        sort_choice = st.selectbox(
            "Ordinamento",
            options=sort_keys,
            format_func=lambda k: f"{SCOUT_INDICATOR_BY_KEY[k]['label']} — {SCOUT_INDICATOR_BY_KEY[k]['category']}",
            key="scout_sort_by",
            label_visibility="collapsed",
        )
    with r_cols[5]:
        sort_asc = bool(st.session_state.get("scout_sort_asc", False))
        st.button(
            "↑" if sort_asc else "↓",
            key="scout_sort_dir_btn",
            help="Inverti direzione ordinamento",
            width="stretch",
            on_click=_toggle_scout_sort_dir,
        )

    sort_meta = SCOUT_INDICATOR_BY_KEY.get(sort_choice, SCOUT_INDICATOR_BY_KEY["Overall"])
    st.caption(f"**{sort_meta['label']}**: {sort_meta['description']}")

    # ── Drawer OLED: Filtra ─────────────────────────────────────────────────
    if st.session_state.get("scout_show_filters", False):
        with st.container(key="scout_filters_drawer"):
            st.markdown(
                '<div class="q-scout-drawer">'
                '<div class="q-scout-drawer-title">Filtra calciatori</div>'
                '<div class="q-scout-drawer-sub">Affina la lista per slot, squadra, presenze e soglie di rendimento. Premi Applica per aggiornare.</div>'
                "</div>",
                unsafe_allow_html=True,
            )
            st.markdown('<div class="q-scout-filter-lbl">Filtra per slot</div>', unsafe_allow_html=True)
            if "scout_flt_slots_pills" not in st.session_state:
                st.session_state["scout_flt_slots_pills"] = ["Tutti"]
            if "scout_flt_slots_prev" not in st.session_state:
                st.session_state["scout_flt_slots_prev"] = list(st.session_state["scout_flt_slots_pills"])
            st.pills(
                "Filtra per slot",
                options=_SCOUT_SLOT_LABELS,
                selection_mode="multi",
                key="scout_flt_slots_pills",
                label_visibility="collapsed",
                on_change=_on_scout_slots_pills_change,
            )

            st.markdown('<div class="q-scout-filter-lbl">Filtra per squadra</div>', unsafe_allow_html=True)
            all_teams = sorted(
                {str(t).strip() for t in scout_df["Squadra"].dropna().astype(str).tolist() if str(t).strip()}
            ) if ("Squadra" in scout_df.columns and not scout_df.empty) else []
            draft_teams: list[str] = list(st.session_state.get("scout_draft_teams") or [])
            team_entries: list[tuple[str, str | None]] = [("Tutti", None)] + [(tm, tm) for tm in all_teams]
            for i in range(0, len(team_entries), 3):
                t_row = st.columns(3)
                for col_i, (lbl, val) in enumerate(team_entries[i : i + 3]):
                    is_on = (len(draft_teams) == 0) if val is None else (val in draft_teams)
                    btn_key = "scout_flt_team_all" if val is None else f"scout_flt_team_{i + col_i - 1}"
                    with t_row[col_i]:
                        st.button(
                            lbl,
                            key=btn_key,
                            type="primary" if is_on else "secondary",
                            width="stretch",
                            on_click=_toggle_scout_draft_team,
                            args=(val,),
                        )

            st.markdown('<div class="q-scout-filter-lbl">PV (% partite a voto)</div>', unsafe_allow_html=True)
            if "scout_flt_pv_pills" not in st.session_state:
                st.session_state["scout_flt_pv_pills"] = "Tutti"
            st.pills(
                "PV %",
                options=_SCOUT_PCT_OPTIONS,
                selection_mode="single",
                key="scout_flt_pv_pills",
                label_visibility="collapsed",
            )

            st.markdown('<div class="q-scout-filter-lbl">xPV (% presenze attese su 38)</div>', unsafe_allow_html=True)
            if "scout_flt_xpv_pills" not in st.session_state:
                st.session_state["scout_flt_xpv_pills"] = "Tutti"
            st.pills(
                "xPV %",
                options=_SCOUT_PCT_OPTIONS,
                selection_mode="single",
                key="scout_flt_xpv_pills",
                label_visibility="collapsed",
            )

            st.markdown('<div class="q-scout-filter-lbl">FantaMedia</div>', unsafe_allow_html=True)
            if "scout_flt_fm_pills" not in st.session_state:
                st.session_state["scout_flt_fm_pills"] = "Tutti"
            st.pills(
                "FantaMedia minima",
                options=_SCOUT_SCORE_OPTIONS,
                selection_mode="single",
                key="scout_flt_fm_pills",
                label_visibility="collapsed",
            )

            st.markdown('<div class="q-scout-filter-lbl">xFM</div>', unsafe_allow_html=True)
            if "scout_flt_xfm_pills" not in st.session_state:
                st.session_state["scout_flt_xfm_pills"] = "Tutti"
            st.pills(
                "xFM minima",
                options=_SCOUT_SCORE_OPTIONS,
                selection_mode="single",
                key="scout_flt_xfm_pills",
                label_visibility="collapsed",
            )

            st.markdown('<div class="q-scout-filter-lbl">MVnoB</div>', unsafe_allow_html=True)
            if "scout_flt_mvnob_pills" not in st.session_state:
                st.session_state["scout_flt_mvnob_pills"] = "Tutti"
            st.pills(
                "MVnoB minima",
                options=_SCOUT_SCORE_OPTIONS,
                selection_mode="single",
                key="scout_flt_mvnob_pills",
                label_visibility="collapsed",
            )

            fa_col, fr_col = st.columns([3.0, 1.0])
            with fa_col:
                st.button(
                    "Applica",
                    key="scout_filters_apply_btn",
                    type="primary",
                    width="stretch",
                    on_click=_apply_scout_filters,
                )
            with fr_col:
                st.button(
                    "Reset filtri",
                    key="scout_filters_reset_btn",
                    width="stretch",
                    on_click=_reset_scout_filters,
                )

    # ── Applicazione filtri e ordinamento ───────────────────────────────────
    filtered = filter_and_sort_scout_df(
        scout_df,
        roles=selected_roles or None,
        search=search_query,
        slots=applied_filters.get("slots") or None,
        teams=applied_filters.get("teams") or None,
        min_pv_pct=float(applied_filters.get("min_pv_pct", 0.0) or 0.0),
        min_xpv_pct=float(applied_filters.get("min_xpv_pct", 0.0) or 0.0),
        min_fm=float(applied_filters.get("min_fm", 0.0) or 0.0),
        min_xfm=float(applied_filters.get("min_xfm", 0.0) or 0.0),
        min_mvnob=float(applied_filters.get("min_mvnob", 0.0) or 0.0),
        sort_by=sort_choice,
        ascending=sort_asc,
    )

    # Stato lega & budget avanzato compatto
    active_indicators: list[str] = list(st.session_state.get("scout_card_indicators") or [])[:2]
    b_ind, b_st, b_mode, b_csv = st.columns([1.65, 1.35, 1.65, 0.90], vertical_alignment="center")
    with b_ind:
        st.button(
            f"+ Indicatori card ({len(active_indicators)}/2)",
            key="scout_toggle_indicators_btn",
            type="primary" if st.session_state.get("scout_show_indicators", False) else "secondary",
            width="stretch",
            on_click=_toggle_scout_indicators_drawer,
        )
    with b_st:
        league_status = st.selectbox(
            "Stato Lega",
            options=["Tutti", "🟢 Solo Svincolati", "🔒 Già nelle Rose"],
            index=0,
            disabled=not bool(all_rostered_names),
            key="listone_league_status",
            label_visibility="collapsed",
        )
    with b_mode:
        display_mode = st.radio(
            "Modalità visualizzazione",
            options=["Vista Card Scout", "Vista Tabella"],
            index=0,
            horizontal=True,
            key="listone_display_mode",
            label_visibility="collapsed",
        )
    with b_csv:
        csv_placeholder = st.empty()

    rostered_lower = {n.strip().lower() for n in all_rostered_names if n.strip()}
    if rostered_lower and not filtered.empty:
        in_roster_mask = filtered["Nome"].astype(str).str.strip().str.lower().isin(rostered_lower)
        if league_status == "🟢 Solo Svincolati":
            filtered = filtered[~in_roster_mask].reset_index(drop=True)
        elif league_status == "🔒 Già nelle Rose":
            filtered = filtered[in_roster_mask].reset_index(drop=True)

    # Colonne display badge (per tabella, card ed expander)
    if not filtered.empty:
        if "stato_infermeria" in filtered.columns:
            stops_s = filtered["giornate_stop"] if "giornate_stop" in filtered.columns else [0] * len(filtered)
            filtered["Infermeria"] = [
                format_injury_badge(st_i, sp_i)
                for st_i, sp_i in zip(filtered["stato_infermeria"], stops_s)
            ]
        else:
            filtered["Infermeria"] = "OK"
        filtered["Titolarità"] = (
            filtered["titolarita_tag"].astype(str) if "titolarita_tag" in filtered.columns else "—"
        )
        filtered["Rigorista"] = (
            filtered["rigorista_badge"].fillna("").astype(str) if "rigorista_badge" in filtered.columns else ""
        )
        filtered["Badge"] = (
            filtered["bug_badge"].fillna("").astype(str) if "bug_badge" in filtered.columns else ""
        )
        filtered["Diff."] = (
            filtered["diffidato"].astype(bool).map(lambda d: "DIFF" if d else "")
            if "diffidato" in filtered.columns
            else ""
        )

    # ── Drawer OLED: Aggiungi indicatore (5 categorie, max 2 slot) ──────────
    if st.session_state.get("scout_show_indicators", False):
        draft_inds: list[str] = list(st.session_state.get("scout_draft_indicators") or [])[:2]
        top_preview_row = filtered.iloc[0].to_dict() if not filtered.empty else {}
        with st.container(key="scout_indicators_drawer"):
            st.markdown(
                '<div class="q-scout-drawer">'
                '<div class="q-scout-drawer-title">Aggiungi indicatore</div>'
                f'<div class="q-scout-drawer-sub">Seleziona fino a 2 indicatori extra da mostrare sulle card giocatore ({len(draft_inds)}/2 attivi). '
                'Tutti gli indicatori sono sbloccati.</div>'
                "</div>",
                unsafe_allow_html=True,
            )
            for cat in SCOUT_INDICATOR_CATEGORIES:
                cat_items = [it for it in SCOUT_INDICATOR_CATALOG if it["category"] == cat]
                st.markdown(f'<div class="q-ind-cat-title">{html.escape(cat)}</div>', unsafe_allow_html=True)
                for idx in range(0, len(cat_items), 2):
                    pair = cat_items[idx : idx + 2]
                    i_cols = st.columns(2)
                    for col_i, item in enumerate(pair):
                        ikey = str(item["key"])
                        is_sel = ikey in draft_inds
                        slot_idx = (draft_inds.index(ikey) + 1) if is_sel else 0
                        prev_val = format_scout_indicator_value(top_preview_row.get(item["col"]), ikey)
                        active_cls = " q-ind-card-active" if is_sel else ""
                        slot_tag = f'<span class="q-ind-slot-tag">SLOT {slot_idx}</span>' if is_sel else ""
                        with i_cols[col_i]:
                            with st.container(key=f"ind_card_{ikey.replace('/', '_')}"):
                                st.markdown(
                                    f'<div class="q-ind-card{active_cls}">'
                                    '<div class="q-ind-top">'
                                    f'<span><span class="q-ind-code">{html.escape(item["label"])}</span> {slot_tag}</span>'
                                    f'<span class="q-ind-val">{html.escape(prev_val)}</span>'
                                    "</div>"
                                    f'<div class="q-ind-desc">{html.escape(item["description"])}</div>'
                                    "</div>",
                                    unsafe_allow_html=True,
                                )
                                st.button(
                                    item["label"],
                                    key=f"ind_btn_{ikey.replace('/', '_')}",
                                    width="stretch",
                                    on_click=_toggle_scout_draft_indicator,
                                    args=(ikey,),
                                )
            ia_col, ic_col = st.columns([3.0, 1.0])
            with ia_col:
                st.button(
                    "Aggiorna",
                    key="scout_indicators_apply_btn",
                    type="primary",
                    width="stretch",
                    on_click=_apply_scout_indicators,
                )
            with ic_col:
                st.button(
                    "Svuota slot",
                    key="scout_indicators_clear_btn",
                    width="stretch",
                    on_click=_clear_scout_indicators,
                )

    # Pillole informative compatte su slot/filtri attivi
    active_chips: list[str] = []
    if applied_filters.get("slots"):
        int_to_lbl = {v: k for k, v in _SCOUT_SLOT_TO_INT.items()}
        active_chips.append("Slot: " + ", ".join(int_to_lbl.get(s, str(s)) for s in applied_filters["slots"]))
    if applied_filters.get("teams"):
        active_chips.append("Squadre: " + ", ".join(applied_filters["teams"][:3]) + ("..." if len(applied_filters["teams"]) > 3 else ""))
    if float(applied_filters.get("min_pv_pct", 0.0) or 0.0) > 0:
        active_chips.append(f"PV ≥ {int(applied_filters['min_pv_pct'])}%")
    if float(applied_filters.get("min_xpv_pct", 0.0) or 0.0) > 0:
        active_chips.append(f"xPV ≥ {int(applied_filters['min_xpv_pct'])}%")
    for fk, flbl in (("min_fm", "FM"), ("min_xfm", "xFM"), ("min_mvnob", "MVnoB")):
        if float(applied_filters.get(fk, 0.0) or 0.0) > 0:
            active_chips.append(f"{flbl} ≥ {float(applied_filters[fk]):.2f}")
    if active_chips:
        st.caption("Filtri attivi: " + " · ".join(active_chips))

    # Expander opzionale Budget Asta
    with st.expander("Budget Asta & Tag Rapidi", expanded=False):
        eb1, eb2 = st.columns([1.0, 2.0])
        with eb1:
            st.number_input(
                "Budget Asta Lega",
                min_value=100,
                max_value=2000,
                value=default_budget_val,
                step=50,
                help="Scala dinamicamente Prezzo Asta (PCA Classic) e Max Bid (+15%).",
                key="listone_budget_asta",
            )
        with eb2:
            quick_tags = st.multiselect(
                "Tag Rapidi",
                options=list(QUICK_TAG_OPTIONS),
                default=[],
                placeholder="Filtra per Rigoristi, Bug di Listone, Occasioni, Diffidati...",
                key="listone_quick_tags",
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
        filtered = filtered[tag_mask].reset_index(drop=True)

    # Export CSV nella barra superiore
    role_filter_single = selected_roles[0] if len(selected_roles) == 1 else "Tutti"
    available_cols = [
        c
        for c in LISTONE_DISPLAY_COLS
        if c in filtered.columns and (c != "Gs" or role_filter_single in ("Tutti", "P"))
    ]
    export_df = filtered[available_cols].copy() if not filtered.empty else pd.DataFrame(columns=available_cols)
    csv_bytes = export_df.to_csv(index=False).encode("utf-8")
    with csv_placeholder:
        st.download_button(
            "CSV",
            data=csv_bytes,
            file_name="listone_filtrato.csv",
            mime="text/csv",
            key="listone_export_csv_btn",
            width="stretch",
        )

    # KPI riepilogativi OLED compatti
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
    pen_cnt = int((filtered["Rigorista"].astype(str).str.strip() != "").sum()) if not filtered.empty else 0
    bug_cnt = int(filtered["Badge"].astype(str).str.contains("⚡ Bug", regex=False).sum()) if not filtered.empty else 0
    val_cnt = int(filtered["Badge"].astype(str).str.contains("💎", regex=False).sum()) if not filtered.empty else 0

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
            "Prova ad allargare i filtri su ruolo, slot, squadra o soglie di rendimento.",
        )
    else:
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
            slot1_key = active_indicators[0] if len(active_indicators) >= 1 else None
            slot2_key = active_indicators[1] if len(active_indicators) >= 2 else None
            main_col = str(sort_meta["col"])
            main_lbl = str(sort_meta["short_label"])

            for role_code in ROLE_ORDER:
                grp_df = page_df[page_df["R"].astype(str).str.strip().str.upper() == role_code]
                if grp_df.empty:
                    continue
                render_role_group_header(role_code, len(grp_df))
                rows_html: list[str] = []
                for rec in grp_df.to_dict(orient="records"):
                    if slot1_key:
                        s1_meta = SCOUT_INDICATOR_BY_KEY[slot1_key]
                        s1_lbl = str(s1_meta["short_label"])
                        s1_val = format_scout_indicator_value(rec.get(s1_meta["col"]), slot1_key)
                        s1_empty = False
                    else:
                        s1_lbl, s1_val, s1_empty = "AGGIUNGI", "+", True

                    if slot2_key:
                        s2_meta = SCOUT_INDICATOR_BY_KEY[slot2_key]
                        s2_lbl = str(s2_meta["short_label"])
                        s2_val = format_scout_indicator_value(rec.get(s2_meta["col"]), slot2_key)
                        s2_empty = False
                    else:
                        s2_lbl, s2_val, s2_empty = "AGGIUNGI", "+", True

                    m_val = format_scout_indicator_value(rec.get(main_col), sort_choice)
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
                            main_label=main_lbl,
                            badges=_row_mini_badges(rec),
                            is_selected=(str(rec.get("Nome", "")) == selected_focus),
                            slot_badge=str(rec.get("Slot_label", "") or ""),
                            stat1_empty=s1_empty,
                            stat2_empty=s2_empty,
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
            show_all_cols = st.toggle(
                "Tutte le colonne",
                value=False,
                key="listone_show_all_cols",
            )
            compact_cols = [c for c in LISTONE_COMPACT_COLS if c in filtered.columns]
            if role_filter_single == "P":
                compact_cols = ["Gs" if c == "Gol" else c for c in compact_cols if c != "Ass"]
                compact_cols = [c for c in compact_cols if c in filtered.columns]
            extra_cols = [c for c in ("Slot_label", "MVnoB", "PV_pct", "xPV_pct") if c in filtered.columns]
            table_source_cols = (available_cols + extra_cols) if show_all_cols else compact_cols
            table_source_cols = list(dict.fromkeys(table_source_cols))
            table_df = filtered[table_source_cols].copy()

            style_format_all = {
                "Prezzo Asta (cr)": "{:.1f}",
                "Max Bid (+15%)": "{:.1f}",
                "xFM": "{:.2f}",
                "FM": "{:.2f}",
                "Under/Over": "{:+.2f}",
                "xMV": "{:.2f}",
                "MV": "{:.2f}",
                "MVnoB": "{:.2f}",
                "xPV": "{:.1f}",
                "Forma": "{:.2f}",
                "Trend": "{:+.2f}",
                "FIA": "{:+.2f}",
                "hMV": "{:.2f}",
                "hFM": "{:.2f}",
                "PMA Classic": "{:.1f}",
                "PV_pct": "{:.0f}%",
                "xPV_pct": "{:.0f}%",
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
                    "Slot_label": st.column_config.TextColumn("Slot"),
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
                    "Forma": st.column_config.NumberColumn("Forma (ult.5)"),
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
                    {"label": "Ranking di Ruolo", "value": f"#{rank_pos}/{rank_tot}", "sub": f"{role_plural} · {sel_row.get('Slot_label', '')}"},
                    {"label": "Overall", "value": f"{float(sel_row['Overall']):.1f}", "sub": f"xFM {float(sel_row['xFM']):.2f} · FM {float(sel_row['FM']):.2f}"},
                    {"label": "Trend", "value": f"{float(sel_row.get('Trend', 0.0)):+.2f}", "sub": str(sel_row.get("Titolarità") or "—")},
                ],
                cols=3,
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
    current_g: int | None = None,
    league_size: int = 8,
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
    resolved_g = int(current_g) if (current_g is not None and int(current_g) > 0) else detect_current_matchday(work_df)
    work_df = enrich_classic_stats_columns(work_df, current_g=resolved_g)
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
                current_g=resolved_g,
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
                current_g=resolved_g,
                league_size=league_size,
            )
