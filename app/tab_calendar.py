"""Vista OLED `Calendario FDR & Griglia Portieri` v5.1 Fase 2."""

from __future__ import annotations

import html
import io
from typing import Any

import pandas as pd
import streamlit as st

from app.app_context import AppContext
from app.ui_theme import render_empty_state, render_oled_kpi_grid
from engine.fixtures_fdr import (
    build_fdr_matrix,
    evaluate_gk_combination,
    load_or_build_schedule,
    rank_gk_pairings,
)
from engine.lineup_optimizer import extract_team_player_names

_CALENDAR_TABS: list[str] = ["🗓️ Matrice FDR", "🧤 Griglia Portieri"]
_HORIZON_OPTIONS: list[str] = ["Prossime 5", "Prossime 8", "Prossime 10"]
_HORIZON_TO_INT: dict[str, int] = {"Prossime 5": 5, "Prossime 8": 8, "Prossime 10": 10}

_SOURCE_LABELS: dict[str, str] = {
    "calendario_locale": "Calendario locale",
    "fotmob_live": "Calendario FotMob Live",
    "fallback_demo": "Calendario sintetico (Demo Mode offline)",
    "fallback_ibrido": "Prossima giornata locale + calendario proiettato offline",
    "fallback_locale": "Calendario round-robin proiettato offline",
}


@st.cache_data(ttl=21600, show_spinner=False)
def _get_schedule_cached(
    master_teams_sig: str,
    start_giornata: int,
    horizon: int,
    calendario_path_str: str,
    is_demo_mode: bool,
    fetch_online: bool,
    master_df_json: str,
) -> tuple[pd.DataFrame, str]:
    _ = master_teams_sig
    mdf = pd.read_json(io.StringIO(master_df_json)) if master_df_json else pd.DataFrame()
    return load_or_build_schedule(
        mdf,
        start_giornata=start_giornata,
        horizon=horizon,
        calendario_path=calendario_path_str or None,
        is_demo_mode=is_demo_mode,
        fetch_online=fetch_online,
    )


def _extract_roster_clubs(ctx: AppContext, *, only_gk: bool = False) -> list[str]:
    names = extract_team_player_names(ctx.roster_data, ctx.active_team)
    if not names or ctx.master_df.empty:
        return []
    names_l = {str(n).strip().lower() for n in names if str(n).strip()}
    sub = ctx.master_df[ctx.master_df["Nome"].astype(str).str.strip().str.lower().isin(names_l)]
    if only_gk and "R" in sub.columns:
        sub = sub[sub["R"].astype(str).str.strip().str.upper() == "P"]
    if "Squadra" not in sub.columns or sub.empty:
        return []
    return sorted({str(t).strip() for t in sub["Squadra"].dropna().astype(str).tolist() if str(t).strip()})


def _render_fdr_summary_card(title: str, items: list[dict[str, Any]], *, is_easy: bool) -> None:
    cls = "q-fdr-summary-card q-fdr-summary-easy" if is_easy else "q-fdr-summary-card q-fdr-summary-hard"
    val_color = "#86EFAC" if is_easy else "#FCA5A5"
    rows_html = []
    for item in items:
        rows_html.append(
            '<div class="q-fdr-summary-row">'
            f'<span class="q-fdr-summary-team">{html.escape(str(item["team"]))}</span>'
            f'<span class="q-fdr-summary-val" style="color:{val_color};">'
            f'FDR {float(item["avg_fdr"]):.2f} &middot; {int(item["home_count"])}C</span>'
            "</div>"
        )
    st.markdown(
        f'<div class="{cls}">'
        f'<div class="q-fdr-summary-title">{html.escape(title)}</div>'
        f'{"".join(rows_html)}'
        "</div>",
        unsafe_allow_html=True,
    )


def _render_fdr_matrix_table(matrix: dict[str, Any]) -> None:
    giornate: list[int] = matrix.get("giornate") or []
    rows: list[dict[str, Any]] = matrix.get("rows") or []
    if not rows or not giornate:
        render_empty_state("", "Calendario non disponibile", "Nessuna partita trovata per i filtri selezionati.")
        return

    th_cells = ['<th class="q-fdr-col-team">Squadra</th>', "<th>Media</th>"] + [
        f"<th>G{int(g)}</th>" for g in giornate
    ]
    body_rows: list[str] = []
    for r in rows:
        tds = [
            f'<td class="q-fdr-col-team">{html.escape(str(r["team"]))}</td>',
            f'<td class="q-fdr-col-avg">{float(r["avg_fdr"]):.2f}</td>',
        ]
        for cell in r["cells"]:
            fdr = max(1, min(5, int(cell.get("fdr", 3))))
            lbl = html.escape(str(cell.get("label", "—")))
            opp = html.escape(str(cell.get("opponent", "—")))
            venue = "Casa" if cell.get("is_home") else "Trasferta"
            tip = html.escape(f"G{int(cell['giornata'])}: {opp} ({venue}) · FDR {fdr}")
            tds.append(f'<td class="q-fdr-cell q-fdr-{fdr}" title="{tip}">{lbl}</td>')
        body_rows.append(f"<tr>{''.join(tds)}</tr>")

    legend_html = (
        '<div class="q-fdr-legend">'
        '<span>Difficoltà:</span>'
        '<span class="q-fdr-legend-item"><span class="q-fdr-swatch q-fdr-1"></span>1 Facilissima</span>'
        '<span class="q-fdr-legend-item"><span class="q-fdr-swatch q-fdr-2"></span>2 Facile</span>'
        '<span class="q-fdr-legend-item"><span class="q-fdr-swatch q-fdr-3"></span>3 Media</span>'
        '<span class="q-fdr-legend-item"><span class="q-fdr-swatch q-fdr-4"></span>4 Difficile</span>'
        '<span class="q-fdr-legend-item"><span class="q-fdr-swatch q-fdr-5"></span>5 Durissima</span>'
        "</div>"
    )
    st.markdown(legend_html, unsafe_allow_html=True)
    st.markdown(
        '<div class="q-fdr-scroll-wrap">'
        '<table class="q-fdr-table">'
        f'<thead><tr>{"".join(th_cells)}</tr></thead>'
        f'<tbody>{"".join(body_rows)}</tbody>'
        "</table></div>",
        unsafe_allow_html=True,
    )


def _render_gk_combo_card(ev: dict[str, Any], *, hero: bool = False, title_prefix: str = "") -> None:
    teams_lbl = " + ".join(str(t) for t in ev.get("teams") or [])
    if title_prefix:
        teams_lbl = f"{title_prefix}{teams_lbl}"
    score = float(ev.get("compatibility_score", 0.0) or 0.0)
    home_cnt = int(ev.get("home_coverage_count", 0) or 0)
    horizon = int(ev.get("horizon", 0) or 0)
    home_pct = float(ev.get("home_coverage_pct", 0.0) or 0.0)
    avg_fdr = float(ev.get("avg_best_fdr", 3.0) or 3.0)
    hard_cnt = int(ev.get("hard_matches_count", 0) or 0)

    chips_html: list[str] = []
    for rnd in ev.get("round_by_round") or []:
        fdr = max(1, min(5, int(rnd.get("fdr", 3))))
        g_num = int(rnd["giornata"])
        t_sh = html.escape(str(rnd.get("team_short", "")))
        o_sh = html.escape(str(rnd.get("opponent_short", "")))
        v_tag = "C" if rnd.get("is_home") else "T"
        tip = html.escape(f"G{g_num}: {rnd['team']} vs {rnd['opponent']} ({v_tag}) · FDR {fdr}")
        chips_html.append(
            f'<span class="q-gk-chip q-fdr-{fdr}" title="{tip}">G{g_num} {t_sh} ({v_tag} {o_sh})</span>'
        )

    card_cls = "q-gk-card q-gk-card-hero" if hero else "q-gk-card"
    score_color = "#86EFAC" if score >= 75.0 else ("#FDE68A" if score >= 55.0 else "#FCA5A5")
    st.markdown(
        f'<div class="{card_cls}">'
        '<div class="q-gk-head">'
        f'<span class="q-gk-teams">{html.escape(teams_lbl)}</span>'
        f'<span class="q-gk-score-pill" style="color:{score_color};">Compat. {score:.0f}/100</span>'
        "</div>"
        '<div class="q-gk-bar">'
        f'<div class="q-gk-bar-fill" style="width:{max(0.0, min(100.0, score)):.1f}%;"></div>'
        "</div>"
        '<div class="q-gk-metrics">'
        f'<span>Casa coperte: <strong>{home_cnt}/{horizon} ({home_pct:.0f}%)</strong></span>'
        f'<span>FDR medio: <strong>{avg_fdr:.2f}</strong></span>'
        f'<span>Turni duri (≥4): <strong>{hard_cnt}</strong></span>'
        "</div>"
        f'<div class="q-gk-strip">{"".join(chips_html)}</div>'
        "</div>",
        unsafe_allow_html=True,
    )


def render_calendar_view(ctx: AppContext) -> None:
    """Renderizza la vista OLED `Calendario FDR & Griglia Portieri`."""
    start_g = min(int(ctx.current_g) + 1, 38)
    teams_all = (
        sorted({str(t).strip() for t in ctx.master_df["Squadra"].dropna().astype(str).tolist() if str(t).strip()})
        if (not ctx.master_df.empty and "Squadra" in ctx.master_df.columns)
        else []
    )
    if not teams_all:
        render_empty_state("", "Nessun club disponibile", "Il listone attivo non contiene squadre Serie A.")
        return

    cal_sub = st.radio(
        "Sezione Calendario",
        options=_CALENDAR_TABS,
        index=0,
        horizontal=True,
        key="calendar_subview_tab",
        label_visibility="collapsed",
    )

    # Pre-caricamento offline-safe fino a 10 giornate (cache 6h in Live, istantaneo in Demo)
    slim_cols = [c for c in ("Squadra", "Overall", "xFM") if c in ctx.master_df.columns]
    slim_json = ctx.master_df[slim_cols].to_json(orient="records")
    teams_sig = ",".join(teams_all)
    schedule_df, sched_source = _get_schedule_cached(
        master_teams_sig=teams_sig,
        start_giornata=start_g,
        horizon=10,
        calendario_path_str=str(ctx.calendario_path) if ctx.calendario_path else "",
        is_demo_mode=bool(ctx.is_demo_mode),
        fetch_online=(not ctx.is_demo_mode and not ctx.force_demo_env),
        master_df_json=slim_json,
    )
    source_txt = _SOURCE_LABELS.get(sched_source, sched_source)
    has_league = bool(ctx.roster_data and ctx.roster_data.get("rose"))

    if cal_sub == "🗓️ Matrice FDR":
        c_hor, c_scope = st.columns([2.2, 2.2], vertical_alignment="bottom")
        with c_hor:
            hor_lbl = (
                st.pills(
                    "Orizzonte giornate",
                    options=_HORIZON_OPTIONS,
                    selection_mode="single",
                    default="Prossime 5",
                    key="calendar_fdr_horizon_pill",
                )
                or "Prossime 5"
            )
        horizon = _HORIZON_TO_INT.get(str(hor_lbl), 5)

        teams_filter: list[str] | None = None
        if has_league:
            with c_scope:
                scope_lbl = (
                    st.pills(
                        "Squadre",
                        options=["Tutte le squadre", "Solo squadre nella mia rosa"],
                        selection_mode="single",
                        default="Tutte le squadre",
                        key="calendar_fdr_scope_pill",
                    )
                    or "Tutte le squadre"
                )
            if scope_lbl == "Solo squadre nella mia rosa":
                teams_filter = _extract_roster_clubs(ctx, only_gk=False)

        matrix = build_fdr_matrix(
            schedule_df=schedule_df,
            master_df=ctx.master_df,
            start_giornata=start_g,
            horizon=horizon,
            teams_filter=teams_filter,
        )

        sc1, sc2 = st.columns(2)
        with sc1:
            _render_fdr_summary_card("Top 5 Calendari più facili", matrix["easiest"], is_easy=True)
        with sc2:
            _render_fdr_summary_card("Top 5 Calendari più duri", matrix["hardest"], is_easy=False)

        _render_fdr_matrix_table(matrix)
        st.caption(f"Sorgente: {source_txt} · Periodo: G{matrix['giornate'][0]}–G{matrix['giornate'][-1] if matrix['giornate'] else start_g}.")
        return

    # ── Vista 2: 🧤 Griglia Portieri ────────────────────────────────────────
    hor_lbl_gk = (
        st.pills(
            "Orizzonte analisi portieri",
            options=_HORIZON_OPTIONS,
            selection_mode="single",
            default="Prossime 10",
            key="calendar_gk_horizon_pill",
        )
        or "Prossime 10"
    )
    gk_horizon = _HORIZON_TO_INT.get(str(hor_lbl_gk), 10)

    # Box "I tuoi Portieri"
    if has_league:
        my_gk_clubs = _extract_roster_clubs(ctx, only_gk=True)
        if my_gk_clubs:
            st.markdown('<div class="q-home-section-title">I tuoi Portieri</div>', unsafe_allow_html=True)
            if len(my_gk_clubs) >= 2:
                ev_my = evaluate_gk_combination(
                    my_gk_clubs[:3],
                    schedule_df=schedule_df,
                    master_df=ctx.master_df,
                    start_giornata=start_g,
                    horizon=gk_horizon,
                )
                render_oled_kpi_grid(
                    [
                        {"label": "Compatibilità", "value": f"{ev_my['compatibility_score']:.0f}/100"},
                        {"label": "In casa coperte", "value": f"{ev_my['home_coverage_count']}/{ev_my['horizon']}", "sub": f"{ev_my['home_coverage_pct']:.0f}%"},
                        {"label": "FDR medio schierabile", "value": f"{ev_my['avg_best_fdr']:.2f}", "sub": f"{ev_my['hard_matches_count']} turni ≥4"},
                    ],
                    cols=3,
                )
                _render_gk_combo_card(ev_my, hero=True, title_prefix="La tua porta: ")
            else:
                st.caption(f"Hai portieri solo del club **{my_gk_clubs[0]}**. Ecco i Top 3 partner consigliati:")
                best3 = rank_gk_pairings(
                    schedule_df=schedule_df,
                    master_df=ctx.master_df,
                    start_giornata=start_g,
                    horizon=gk_horizon,
                    anchor_team=my_gk_clubs[0],
                    top_n=3,
                )
                for ev in best3:
                    _render_gk_combo_card(ev, hero=True)

    # Trova Partner Portiere
    st.markdown('<div class="q-home-section-title">Trova Partner Portiere</div>', unsafe_allow_html=True)
    p1, p2 = st.columns([2.2, 1.4], vertical_alignment="bottom")
    with p1:
        if st.session_state.get("calendar_gk_anchor_select") not in teams_all:
            st.session_state["calendar_gk_anchor_select"] = teams_all[0]
        anchor_team = st.selectbox(
            "Scegli squadra base",
            options=teams_all,
            key="calendar_gk_anchor_select",
        )
    with p2:
        partner_lowcost = st.toggle(
            "Solo Low-Cost (escludi Big)",
            value=False,
            key="calendar_gk_partner_lowcost",
        )
    partners = rank_gk_pairings(
        schedule_df=schedule_df,
        master_df=ctx.master_df,
        start_giornata=start_g,
        horizon=gk_horizon,
        anchor_team=anchor_team,
        exclude_top_teams=partner_lowcost,
        top_n=5,
    )
    if partners:
        for idx, ev in enumerate(partners, start=1):
            _render_gk_combo_card(ev, title_prefix=f"#{idx} · ")
    else:
        render_empty_state("", "Nessun partner disponibile", "Prova a disattivare il filtro `Solo Low-Cost`.")

    # Classifica Top 10 Coppie Serie A
    st.markdown('<div class="q-home-section-title">Classifica Top 10 Coppie Serie A</div>', unsafe_allow_html=True)
    top10_lowcost = st.toggle(
        "Solo Low-Cost (escludi Big)",
        value=False,
        key="calendar_gk_top10_lowcost",
    )
    top10 = rank_gk_pairings(
        schedule_df=schedule_df,
        master_df=ctx.master_df,
        start_giornata=start_g,
        horizon=gk_horizon,
        anchor_team=None,
        exclude_top_teams=top10_lowcost,
        top_n=10,
    )
    for idx, ev in enumerate(top10, start=1):
        _render_gk_combo_card(ev, title_prefix=f"#{idx} · ")
    st.caption(f"Sorgente: {source_txt} · Orizzonte: {gk_horizon} giornate a partire da G{start_g}.")
