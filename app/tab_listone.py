"""Tab 1 — Listone Dinamico, Prezzo d'Asta scalabile e grafico Buy-Low / Sell-High."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from engine.injuries import format_injury_badge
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

ROLE_COLORS: dict[str, str] = {
    "P": "#f59e0b",
    "D": "#22c55e",
    "C": "#3b82f6",
    "A": "#ef4444",
}


def _style_under_over(val: Any) -> str:
    if pd.isna(val):
        return ""
    v = float(val)
    if v <= -0.35:
        return "background-color: rgba(34, 197, 94, 0.28); color: #166534; font-weight: 600;"
    if v < -0.10:
        return "background-color: rgba(34, 197, 94, 0.12);"
    if v >= 0.45:
        return "background-color: rgba(239, 68, 68, 0.25); color: #991b1b; font-weight: 600;"
    if v > 0.15:
        return "background-color: rgba(249, 115, 22, 0.15);"
    return ""


def _style_trend(val: Any) -> str:
    if pd.isna(val):
        return ""
    v = float(val)
    if v >= 0.50:
        return "color: #15803d; font-weight: 600;"
    if v <= -0.50:
        return "color: #b91c1c; font-weight: 600;"
    return ""


def _style_forma(val: Any) -> str:
    if pd.isna(val):
        return ""
    v = float(val)
    if v >= 75.0:
        return "background-color: rgba(34, 197, 94, 0.20); font-weight: 600;"
    if v <= 30.0:
        return "background-color: rgba(239, 68, 68, 0.16);"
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

    st.caption(
        f"Visualizzati **{len(filtered)}** giocatori su {len(master_df)} "
        f"• Prezzi scalati su budget **{int(budget_asta)} cr** "
        "• `Under/Over` verde = **Buy-Low** (sfortunato), rosso = **Sell-High** (overperforming)."
    )

    available_cols = [c for c in LISTONE_DISPLAY_COLS if c in filtered.columns]
    table_df = filtered[available_cols]

    styled = (
        table_df.style
        .map(_style_under_over, subset=["Under/Over"])
        .map(_style_forma, subset=["Forma"])
        .map(_style_trend, subset=["Trend"])
        .format(
            {
                "Overall": "{:.1f}",
                "Prezzo Asta (cr)": "{:.1f}",
                "Max Bid (+15%)": "{:.1f}",
                "xFM": "{:.2f}",
                "FM": "{:.2f}",
                "Under/Over": "{:+.2f}",
                "xMV": "{:.2f}",
                "MV": "{:.2f}",
                "xPV": "{:.1f}",
                "Forma": "{:.1f}",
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
        height=440,
        column_config={
            "Overall": st.column_config.NumberColumn("Overall", help="Indice Algo Classico 40–99"),
            "Prezzo Asta (cr)": st.column_config.NumberColumn(
                "Prezzo Asta (cr)",
                help=f"PCA Classic scalato su budget {int(budget_asta)} crediti",
            ),
            "Max Bid (+15%)": st.column_config.NumberColumn(
                "Max Bid (+15%)",
                help="Tetto massimo consigliato (+15% sopra Prezzo Asta)",
            ),
            "Under/Over": st.column_config.NumberColumn("Under/Over", help="FM - xFM (negativo = Buy-Low)"),
            "Forma": st.column_config.NumberColumn("Forma", help="EMA ultime 5 partite (0–100 intra-ruolo)"),
            "PMA Classic": st.column_config.NumberColumn("PMA Classic", help="Prezzo Medio Aste"),
        },
    )

    # Grafico Plotly Scatter xFM vs FM con bisettrice FM = xFM
    st.markdown("### Analisi Buy-Low / Sell-High (`xFM` vs `FM`)")
    scatter_df = filtered[filtered["PV"] > 0].copy()
    if scatter_df.empty:
        st.info("Nessun giocatore con `PV > 0` corrisponde ai filtri attuali per il grafico.")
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
            line={"color": "#64748b", "dash": "dash", "width": 1.5},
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
                    "opacity": 0.82,
                    "line": {"width": 0.6, "color": "#0f172a"},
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
        font={"color": "#15803d", "size": 12},
    )
    fig.add_annotation(
        x=min_axis + 0.15,
        y=max_axis - 0.25,
        text="Sopra la bisettrice → SELL-HIGH (overperforming)",
        showarrow=False,
        xanchor="left",
        font={"color": "#b91c1c", "size": 12},
    )
    fig.update_layout(
        xaxis_title="xFM (FantaMedia Attesa)",
        yaxis_title="FM (FantaMedia Reale)",
        height=470,
        margin={"l": 20, "r": 20, "t": 30, "b": 20},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
    )
    st.plotly_chart(fig)
