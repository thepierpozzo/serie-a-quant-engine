"""Tab 5 — Asta di Riparazione (Svincoli Consigliati & Target Svincolati)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from app.ui_theme import ROLE_PILL_LABELS, render_empty_state, render_kpi_row
from engine.metrics import ROLE_ORDER
from engine.repair_auction import (
    REFUND_RULES,
    VERDICT_CUT,
    compute_repair_prices,
    get_free_agents,
    recommend_cuts,
)


def _style_max_bid(_val: Any) -> str:
    return "background-color: rgba(16, 185, 129, 0.18); color: #6EE7B7; font-weight: 700;"


def render_tab_repair(
    master_df: pd.DataFrame,
    roster_data: dict[str, Any],
    active_team: str,
) -> None:
    """Renderizza la Tab 5: consigli svincoli interattivi + prezzi asta di riparazione sugli svincolati."""
    st.subheader("🏷️ Asta di Riparazione — Svincoli & Target Svincolati")

    teams_available = list(roster_data.get("rose", {}).keys())
    if not teams_available:
        st.warning("Nessuna rosa disponibile nella lega attiva.")
        return

    default_idx = teams_available.index(active_team) if active_team in teams_available else 0
    n_teams = max(len(teams_available), 1)

    # Controlli superiori
    c1, c2, c3, c4 = st.columns([1.3, 1.0, 1.1, 1.6])
    with c1:
        selected_team = st.selectbox(
            "Squadra",
            options=teams_available,
            index=default_idx,
            key="repair_team_select",
        )
    with c2:
        crediti_residui = st.number_input(
            "Crediti residui attuali",
            min_value=0,
            max_value=2000,
            value=30,
            step=5,
            key="repair_crediti_residui",
        )
    with c3:
        avg_league_budget = st.number_input(
            "Budget medio stimato avversari",
            min_value=10,
            max_value=1000,
            value=60,
            step=5,
            help="Crediti medi stimati a disposizione di ogni squadra all'asta di riparazione.",
            key="repair_avg_league_budget",
        )
    with c4:
        refund_labels = {label: code for code, label in REFUND_RULES.items()}
        selected_refund_label = st.selectbox(
            "Regola recupero svincoli",
            options=list(refund_labels.keys()),
            index=0,
            key="repair_refund_rule",
        )
        refund_rule = refund_labels[str(selected_refund_label)]

    # Sezione A — Consigliati da Svincolare
    st.markdown(f"### Sezione A — Consigliati da Svincolare ({selected_team})")
    cuts_df = recommend_cuts(
        team_name=selected_team,
        master_df=master_df,
        rosters_dict=roster_data,
        refund_rule=refund_rule,
    )

    if cuts_df.empty:
        render_empty_state(
            "🔨",
            "Nessun giocatore trovato in rosa",
            "Impossibile calcolare i consigli di svincolo per la squadra selezionata.",
        )
        return

    editor_cuts = pd.DataFrame(
        {
            "Svincola?": (cuts_df["verdetto"] == VERDICT_CUT).values,
            "Ruolo": cuts_df["R"].astype(str).values,
            "Nome": cuts_df["Nome"].astype(str).values,
            "Squadra": cuts_df["Squadra"].astype(str).values,
            "Infermeria": cuts_df["infermeria_badge"].astype(str).values,
            "PV": cuts_df["PV"].astype(int).values,
            "Overall": cuts_df["Overall"].round(1).values,
            "xFM": cuts_df["xFM"].round(2).values,
            "Qt.A": cuts_df["Qt.A"].astype(int).values,
            "Crediti Recupero": cuts_df["crediti_recupero"].astype(int).values,
            "Cut Score": cuts_df["cut_score"].round(1).values,
            "Verdetto": cuts_df["verdetto"].astype(str).values,
            "Miglior Svincolato": cuts_df["miglior_svincolato_ruolo"].astype(str).values,
            "Motivazione": cuts_df["motivazione"].astype(str).values,
        }
    )

    edited_cuts = st.data_editor(
        editor_cuts,
        hide_index=True,
        disabled=[
            "Ruolo",
            "Nome",
            "Squadra",
            "Infermeria",
            "PV",
            "Overall",
            "xFM",
            "Qt.A",
            "Crediti Recupero",
            "Cut Score",
            "Verdetto",
            "Miglior Svincolato",
            "Motivazione",
        ],
        column_config={
            "Svincola?": st.column_config.CheckboxColumn(
                "Svincola?",
                help="Spunta i giocatori che intendi tagliare per aggiornare budget e ruoli target.",
            ),
            "Overall": st.column_config.ProgressColumn(
                "Overall",
                min_value=40.0,
                max_value=99.0,
                format="%.1f",
            ),
            "Cut Score": st.column_config.ProgressColumn(
                "Cut Score",
                min_value=0.0,
                max_value=100.0,
                format="%.1f",
                help="Indice 0–100: più alto = più consigliato da svincolare.",
            ),
            "Crediti Recupero": st.column_config.NumberColumn("Recupero", format="+%d cr"),
        },
        height=420,
        width="stretch",
        key=f"repair_cuts_editor_{selected_team}_{refund_rule}",
    )

    selected_cuts = edited_cuts[edited_cuts["Svincola?"].astype(bool)]
    n_cuts_total = int(len(selected_cuts))
    cuts_by_role = {
        r: int((selected_cuts["Ruolo"] == r).sum())
        for r in ROLE_ORDER
    }
    role_breakdown_str = " / ".join(f"{cuts_by_role[r]}{r}" for r in ROLE_ORDER)
    crediti_recuperati = int(selected_cuts["Crediti Recupero"].sum()) if n_cuts_total > 0 else 0
    budget_totale = int(crediti_residui) + crediti_recuperati

    render_kpi_row(
        [
            {
                "label": "Giocatori da Svincolare",
                "value": f"{n_cuts_total}",
                "delta": role_breakdown_str,
                "accent": "rose" if n_cuts_total > 0 else "slate",
            },
            {
                "label": "Crediti Recuperati",
                "value": f"+{crediti_recuperati} cr",
                "delta": f"Regola: {selected_refund_label}",
                "accent": "cyan",
            },
            {
                "label": "Budget Totale Riparazione",
                "value": f"{budget_totale} cr",
                "delta": f"{int(crediti_residui)} residui + {crediti_recuperati} tagli",
                "accent": "emerald",
            },
            {
                "label": "Pool Stimato Lega",
                "value": f"{int(n_teams * avg_league_budget)} cr",
                "delta": f"{n_teams} squadre × {int(avg_league_budget)} cr",
                "accent": "amber",
            },
        ]
    )

    st.divider()

    # Sezione B — Target Svincolati & Prezzi Asta di Riparazione
    st.markdown("### Sezione B — Target Svincolati & A quanti crediti comprarli")

    f1, f2, f3, f4 = st.columns([1.0, 1.3, 1.3, 1.4])
    with f1:
        fa_role_filter = st.selectbox(
            "Filtra ruolo svincolati",
            options=["Tutti", *ROLE_ORDER],
            index=0,
            key="repair_fa_role_filter",
        )
    with f2:
        st.write("")
        only_cut_roles = st.checkbox(
            "Solo ruoli in cui svincolo",
            value=False,
            disabled=(n_cuts_total == 0),
            key="repair_only_cut_roles",
        )
    with f3:
        st.write("")
        exclude_injured_targets = st.checkbox(
            "Escludi lungodegenti (≥4g)",
            value=True,
            key="repair_exclude_injured_targets",
        )
    with f4:
        fa_search = st.text_input(
            "Cerca svincolato",
            placeholder="Nome o squadra...",
            key="repair_fa_search",
        )

    free_agents = get_free_agents(master_df, rosters_dict=roster_data)
    repair_prices_df = compute_repair_prices(
        free_agents_df=free_agents,
        my_budget_totale=float(budget_totale),
        avg_league_budget=float(avg_league_budget),
        n_teams=n_teams,
        slots_per_team_avg=max(2.0, float(n_cuts_total) if n_cuts_total > 0 else 3.0),
        exclude_injured_targets=exclude_injured_targets,
    )

    fa_view = repair_prices_df.copy()
    if fa_role_filter != "Tutti":
        fa_view = fa_view[fa_view["R"] == fa_role_filter]
    if only_cut_roles and n_cuts_total > 0:
        active_cut_roles = {r for r, cnt in cuts_by_role.items() if cnt > 0}
        fa_view = fa_view[fa_view["R"].isin(active_cut_roles)]
    if fa_search.strip():
        q = fa_search.strip().lower()
        fa_view = fa_view[
            fa_view["Nome"].astype(str).str.lower().str.contains(q, regex=False)
            | fa_view["Squadra"].astype(str).str.lower().str.contains(q, regex=False)
        ]

    fa_view = fa_view.sort_values(
        by=["max_bid_riparazione", "Overall", "xFM"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    st.caption(
        f"Svincolati liberi nella lega: **{len(fa_view)}** (su {len(free_agents)} totali) "
        f"• Colonna evidenziata: **Max Bid Riparazione** calibrata sul tuo budget."
    )

    if fa_view.empty:
        render_empty_state(
            "🏷️",
            "Nessuno svincolato corrisponde ai filtri",
            "Modifica il ruolo, la ricerca testuale o disattiva il filtro sui ruoli in cui svincoli.",
        )
        return

    disp_df = pd.DataFrame(
        {
            "Ruolo": fa_view["R"].astype(str).map(lambda r: ROLE_PILL_LABELS.get(r, r)),
            "Nome": fa_view["Nome"].astype(str),
            "Squadra": fa_view["Squadra"].astype(str),
            "Infermeria": fa_view["infermeria_badge"].astype(str),
            "PV": fa_view["PV"].astype(int),
            "Overall": fa_view["Overall"].round(1),
            "xFM": fa_view["xFM"].round(2),
            "Under/Over": fa_view["Under/Over"].round(2),
            "Qt.A": fa_view["Qt.A"].astype(int),
            "Prezzo Asta Base (500 cr)": fa_view["PCA Classic"].round(1),
            "Prezzo Equo Riparazione (cr)": fa_view["prezzo_equo_riparazione"].astype(int),
            "Max Bid Riparazione (cr)": fa_view["max_bid_riparazione"].astype(int),
            "% Tuo Budget": fa_view["budget_share_pct"].round(1),
        }
    )

    styled_disp = disp_df.style.map(_style_max_bid, subset=["Max Bid Riparazione (cr)"])

    st.dataframe(
        styled_disp,
        hide_index=True,
        height=440,
        width="stretch",
        column_config={
            "Overall": st.column_config.ProgressColumn("Overall", min_value=40.0, max_value=99.0, format="%.1f"),
            "xFM": st.column_config.NumberColumn("xFM", format="%.2f"),
            "Under/Over": st.column_config.NumberColumn("Buy/Sell Δ", format="%+.2f"),
            "Prezzo Asta Base (500 cr)": st.column_config.NumberColumn("Base Asta (500 cr)", format="%.1f"),
            "Prezzo Equo Riparazione (cr)": st.column_config.NumberColumn(
                "Prezzo Equo (cr)",
                format="%d cr",
                help="Prezzo target ricalibrato sugli svincolati e sul pool riparazione della lega.",
            ),
            "Max Bid Riparazione (cr)": st.column_config.NumberColumn(
                "Max Bid Riparazione (cr)",
                format="%d cr",
                help="Tetto massimo consigliato (~ +20% sopra il prezzo equo, calibrato sul tuo budget).",
            ),
            "% Tuo Budget": st.column_config.NumberColumn("% Tuo Budget", format="%.1f%%"),
        },
    )
