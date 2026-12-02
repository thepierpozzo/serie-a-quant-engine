"""Tab 1 — Listone Dinamico, Prezzo d'Asta scalabile e grafico Buy-Low / Sell-High."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.ui_theme import (
    ROLE_COLORS,
    ROLE_PILL_LABELS,
    render_empty_state,
    render_kpi_row,
    style_plotly_figure,
)
from engine.injuries import STATO_DISPONIBILE, format_injury_badge
from engine.metrics import ROLE_ORDER
from engine.repair_auction import get_free_agents, scale_auction_prices

LISTONE_DISPLAY_COLS: list[str] = [
    "R",
    "Nome",
    "Squadra",
    "Titolarità",
    "Infermeria",
    "Rigorista",
    "Diff.",
    "Overall",
    "Prezzo Asta (cr)",
    "Max Bid (+15%)",
    "xFM",
    "FM",
    "Under/Over",
    "xMV",
    "MV",
    "PV",
    "xPV",
    "Forma",
    "Trend",
    "FIA",
    "hMV",
    "hFM",
    "PMA Classic",
]


def _style_under_over(val: Any) -> str:
    if pd.isna(val):
        return ""
    v = float(val)
    if v <= -0.35:
        return "background-color: rgba(16, 185, 129, 0.24); color: #6EE7B7; font-weight: 700;"
    if v < -0.10:
        return "background-color: rgba(16, 185, 129, 0.12); color: #A7F3D0;"
    if v >= 0.45:
        return "background-color: rgba(244, 63, 94, 0.24); color: #FDA4AF; font-weight: 700;"
    if v > 0.15:
        return "background-color: rgba(245, 158, 11, 0.14); color: #FCD34D;"
    return ""


def _style_trend(val: Any) -> str:
    if pd.isna(val):
        return ""
    v = float(val)
    if v >= 0.50:
        return "color: #34D399; font-weight: 700;"
    if v <= -0.50:
        return "color: #FB7185; font-weight: 700;"
    return ""


def render_tab_listone(
    master_df: pd.DataFrame,
    all_rostered_names: set[str],
    default_budget: int = 500,
) -> None:
    """Renderizza la Tab 1: filtri, prezzo d'asta scalabile, tabella dinamica e scatter xFM vs FM."""
    st.subheader("Listone Dinamico Classic")

    # Filtri rapidi in alto + Budget Asta Lega
    c1, c2, c3, c4, c5, c6 = st.columns([0.9, 1.2, 1.4, 1.1, 1.1, 1.3])
    with c1:
        role_filter = st.selectbox(
            "Ruolo",
            options=["Tutti", *ROLE_ORDER],
            index=0,
            key="listone_role_filter",
        )
    with c2:
        teams_list = ["Tutte"] + sorted(master_df["Squadra"].dropna().astype(str).unique().tolist())
        team_filter = st.selectbox(
            "Squadra Serie A",
            options=teams_list,
            index=0,
            key="listone_team_filter",
        )
    with c3:
        search_query = st.text_input(
            "Cerca giocatore",
            placeholder="Es. Dimarco, Pulisic, Malen...",
            key="listone_search",
        )
    with c4:
        max_pv = int(master_df["PV"].max()) if not master_df.empty else 13
        min_pv = st.slider(
            "PV minime",
            min_value=0,
            max_value=max(max_pv, 1),
            value=0,
            key="listone_min_pv",
        )
    with c5:
        budget_asta = st.number_input(
            "Budget Asta Lega",
            min_value=100,
            max_value=2000,
            value=int(default_budget) if default_budget > 0 else 500,
            step=50,
            help="Scala dinamicamente Prezzo Asta (PCA Classic) e Max Bid (+15%).",
            key="listone_budget_asta",
        )
    with c6:
        st.write("")
        only_free = st.checkbox(
            "Mostra solo svincolati",
            value=False,
            disabled=not bool(all_rostered_names),
            help="Nasconde tutti i giocatori già presenti nelle 8 squadre della lega attiva.",
            key="listone_only_free",
        )

    filtered = (
        get_free_agents(master_df, rostered_names=all_rostered_names)
        if (only_free and all_rostered_names)
        else master_df.copy()
    )
    if role_filter != "Tutti":
        filtered = filtered[filtered["R"] == role_filter]
    if team_filter != "Tutte":
        filtered = filtered[filtered["Squadra"] == team_filter]
    if search_query.strip():
        q = search_query.strip().lower()
        filtered = filtered[filtered["Nome"].astype(str).str.lower().str.contains(q, regex=False)]
    if min_pv > 0:
        filtered = filtered[filtered["PV"] >= min_pv]

    filtered = scale_auction_prices(filtered, budget_asta=int(budget_asta), base_budget=500)
    if "stato_infermeria" in filtered.columns:
        stops_s = filtered["giornate_stop"] if "giornate_stop" in filtered.columns else [0] * len(filtered)
        filtered["Infermeria"] = [
            format_injury_badge(st_i, sp_i)
            for st_i, sp_i in zip(filtered["stato_infermeria"], stops_s)
        ]
    else:
        filtered["Infermeria"] = "✅"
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
    filtered["Diff."] = (
        filtered["diffidato"].astype(bool).map(lambda d: "🟨" if d else "")
        if "diffidato" in filtered.columns
        else ""
    )
    filtered = filtered.sort_values(by=["Overall", "xFM"], ascending=[False, False]).reset_index(drop=True)

    # KPI riepilogativi sul sottoinsieme filtrato
    pen_cnt = int((filtered["Rigorista"].astype(str).str.strip() != "").sum()) if not filtered.empty else 0
    diff_cnt = int((filtered["Diff."].astype(str).str.strip() != "").sum()) if not filtered.empty else 0
    inj_cnt = (
        int((filtered["stato_infermeria"].astype(str) != STATO_DISPONIBILE).sum())
        if (not filtered.empty and "stato_infermeria" in filtered.columns)
        else 0
    )
    if not filtered.empty:
        top_ov = filtered.iloc[0]
        top_xfm = filtered.sort_values("xFM", ascending=False).iloc[0]
        top_ov_val = f"{float(top_ov['Overall']):.1f}"
        top_ov_delta = f"{top_ov['Nome']} ({top_ov['Squadra']})"
        top_xfm_val = f"{float(top_xfm['xFM']):.2f}"
        top_xfm_delta = f"{top_xfm['Nome']} ({top_xfm['Squadra']})"
    else:
        top_ov_val, top_ov_delta = "—", "Nessun giocatore"
        top_xfm_val, top_xfm_delta = "—", "Nessun giocatore"

    render_kpi_row(
        [
            {
                "label": "Giocatori Filtrati",
                "value": f"{len(filtered)} / {len(master_df)}",
                "delta": f"Prezzi su budget {int(budget_asta)} cr" + (" · Solo svincolati" if only_free else ""),
                "accent": "cyan",
            },
            {
                "label": "Top Overall",
                "value": top_ov_val,
                "delta": top_ov_delta,
                "accent": "emerald",
            },
            {
                "label": "Top xFM",
                "value": top_xfm_val,
                "delta": top_xfm_delta,
                "accent": "amber",
            },
            {
                "label": "Rigoristi & Disciplina",
                "value": f"🎯 {pen_cnt} · 🟨 {diff_cnt}",
                "delta": f"🏥 {inj_cnt} indisp./dubbio",
                "accent": "rose" if inj_cnt > 0 else "slate",
            },
        ]
    )

    if filtered.empty:
        render_empty_state(
            "🔍",
            "Nessun giocatore trovato",
            "Prova ad allargare i filtri su ruolo, squadra Serie A, presenze minime o svincolati.",
        )
        return

    st.caption(
        "Legenda: 🎯 Rigorista · 🟨 Diffidato · 🏥 Infermeria · "
        "**Buy/Sell Δ** verde = Buy-Low (sfortunato), rosso = Sell-High (overperforming)."
    )

    available_cols = [c for c in LISTONE_DISPLAY_COLS if c in filtered.columns]
    table_df = filtered[available_cols].copy()
    if "R" in table_df.columns:
        table_df["R"] = table_df["R"].astype(str).map(lambda r: ROLE_PILL_LABELS.get(r, r))

    styled = (
        table_df.style
        .map(_style_under_over, subset=["Under/Over"])
        .map(_style_trend, subset=["Trend"])
        .format(
            {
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
            },
            na_rep="-",
        )
    )

    st.dataframe(
        styled,
        hide_index=True,
        height=450,
        width="stretch",
        column_config={
            "R": st.column_config.TextColumn("Ruolo", width="small"),
            "Overall": st.column_config.ProgressColumn(
                "Overall",
                min_value=40.0,
                max_value=99.0,
                format="%.1f",
                help="Indice Algo Classic 40–99",
            ),
            "Prezzo Asta (cr)": st.column_config.NumberColumn(
                "Prezzo Asta",
                help=f"PCA Classic scalato su budget {int(budget_asta)} crediti",
            ),
            "Max Bid (+15%)": st.column_config.NumberColumn(
                "Max Bid",
                help="Tetto massimo consigliato (+15% sopra Prezzo Asta)",
            ),
            "Under/Over": st.column_config.NumberColumn("Buy/Sell Δ", help="FM - xFM (negativo = Buy-Low)"),
            "PV": st.column_config.NumberColumn("Presenze", format="%d"),
            "xPV": st.column_config.NumberColumn("Pres. Attese", help="Presenze attese su 38 giornate"),
            "Forma": st.column_config.ProgressColumn(
                "Forma",
                min_value=0.0,
                max_value=100.0,
                format="%.1f",
                help="EMA ultime 5 partite (0–100 intra-ruolo)",
            ),
            "FIA": st.column_config.NumberColumn("Impatto Allen.", help="Fattore Impatto Allenatore"),
            "hMV": st.column_config.NumberColumn("Storico MV"),
            "hFM": st.column_config.NumberColumn("Storico FM"),
            "PMA Classic": st.column_config.NumberColumn("PMA", help="Prezzo Medio Aste"),
        },
    )

    # Grafico Plotly Scatter xFM vs FM con bisettrice FM = xFM
    st.markdown("### Analisi Buy-Low / Sell-High (`xFM` vs `FM`)")
    scatter_df = filtered[filtered["PV"] > 0].copy()
    if scatter_df.empty:
        render_empty_state(
            "📈",
            "Nessun giocatore con presenze a voto",
            "Imposta PV minime o filtri differenti per visualizzare lo scatter xFM vs FM.",
        )
        return

    min_axis = float(min(scatter_df["xFM"].min(), scatter_df["FM"].min())) - 0.3
    max_axis = float(max(scatter_df["xFM"].max(), scatter_df["FM"].max())) + 0.3

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[min_axis, max_axis],
            y=[min_axis, max_axis],
            mode="lines",
            name="FM = xFM (Equilibrio)",
            line={"color": "#64748B", "dash": "dash", "width": 1.6},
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
                    "opacity": 0.88,
                    "line": {"width": 0.8, "color": "#0B0F19"},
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
        text="Sotto la bisettrice → BUY-LOW (sfortunati)",
        showarrow=False,
        xanchor="right",
        font={"color": "#34D399", "size": 12},
    )
    fig.add_annotation(
        x=min_axis + 0.15,
        y=max_axis - 0.25,
        text="Sopra la bisettrice → SELL-HIGH (overperforming)",
        showarrow=False,
        xanchor="left",
        font={"color": "#FB7185", "size": 12},
    )
    fig.update_layout(
        xaxis_title="xFM (FantaMedia Attesa)",
        yaxis_title="FM (FantaMedia Reale)",
        margin={"l": 20, "r": 20, "t": 30, "b": 20},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
    )
    style_plotly_figure(fig, height=470)
    st.plotly_chart(fig, width="stretch")
