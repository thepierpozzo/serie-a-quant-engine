"""Tab 2 — Multi-Rosa, Radar Lega e gestione file JSON/Excel."""

from __future__ import annotations

import re
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from engine.ingestion import DATA_ROSTERS_DIR, parse_rose_lega
from engine.lineup_optimizer import extract_team_player_names, save_roster_file
from engine.metrics import ROLE_ORDER

ROLE_NAMES: dict[str, str] = {
    "P": "Portieri (P)",
    "D": "Difensori (D)",
    "C": "Centrocampisti (C)",
    "A": "Attaccanti (A)",
}


def _slugify_filename(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip().lower()).strip("_")
    return slug or "nuova_lega"


def render_tab_rosters(
    master_df: pd.DataFrame,
    roster_data: dict[str, Any],
    roster_path: Path,
    active_team: str,
    league_summary: dict[str, Any],
    on_rosters_changed: Any,
) -> None:
    """Renderizza la Tab 2: reparti rosa attiva, radar lega e gestione multi-rosa."""
    st.subheader(f"Analisi Rosa — {active_team}")

    team_info = league_summary["teams"].get(active_team, {})
    reparti_info = team_info.get("reparti", {})

    # KPI riepilogativi squadra attiva
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Valore Reale Rosa (V_reale)", f"{team_info.get('V_reale', 0.0):.2f} pt/g")
    k2.metric("Modulo Stagionale Ottimale", team_info.get("modulo", "-") or "-")
    k3.metric("Bonus Modificatore Atteso", f"+{team_info.get('bonus_modificatore', 0.0):.2f}")
    k4.metric("Squadre nella Lega", str(len(roster_data.get("rose", {}))))

    # Confronto radar + tabella riepilogo reparti
    col_radar, col_summary = st.columns([1.15, 1.0])

    with col_radar:
        st.markdown("#### Radar Forza Reparti (vs Media e Migliore di Lega)")
        categories = [ROLE_NAMES[r] for r in ROLE_ORDER]
        team_vals = [reparti_info.get(r, {}).get("Overall_titolari", 0.0) for r in ROLE_ORDER]
        avg_vals = [league_summary["league_avg"].get(r, 0.0) for r in ROLE_ORDER]
        best_vals = [league_summary["league_best"].get(r, {}).get("valore", 0.0) for r in ROLE_ORDER]
        best_labels = [league_summary["league_best"].get(r, {}).get("squadra", "-") for r in ROLE_ORDER]

        # Chiude il poligono radar ripetendo il primo punto
        cat_closed = categories + [categories[0]]
        fig = go.Figure()
        fig.add_trace(
            go.Scatterpolar(
                r=best_vals + [best_vals[0]],
                theta=cat_closed,
                name="Miglior Reparto Lega",
                line={"color": "#22c55e", "dash": "dot", "width": 2},
                hovertext=[f"Best: {sq} ({val:.1f})" for sq, val in zip(best_labels, best_vals)]
                + [f"Best: {best_labels[0]} ({best_vals[0]:.1f})"],
                hoverinfo="text+theta",
            )
        )
        fig.add_trace(
            go.Scatterpolar(
                r=avg_vals + [avg_vals[0]],
                theta=cat_closed,
                name="Media Lega",
                line={"color": "#94a3b8", "dash": "dash", "width": 2},
            )
        )
        fig.add_trace(
            go.Scatterpolar(
                r=team_vals + [team_vals[0]],
                theta=cat_closed,
                fill="toself",
                name=active_team,
                line={"color": "#2563eb", "width": 3},
                fillcolor="rgba(37, 99, 235, 0.22)",
            )
        )
        fig.update_layout(
            polar={"radialaxis": {"visible": True, "range": [45, 98]}},
            height=390,
            margin={"l": 45, "r": 45, "t": 30, "b": 25},
            legend={"orientation": "h", "yanchor": "bottom", "y": -0.18, "xanchor": "center", "x": 0.5},
        )
        st.plotly_chart(fig)

    with col_summary:
        st.markdown("#### Sintesi Reparti & Classifica V_reale Lega")
        rep_rows = []
        for role in ROLE_ORDER:
            d = reparti_info.get(role, {})
            best_r = league_summary["league_best"].get(role, {})
            rep_rows.append(
                {
                    "Reparto": role,
                    "Gioc.": d.get("count", 0),
                    "Overall Tit.": d.get("Overall_titolari", 0.0),
                    "Media Lega": league_summary["league_avg"].get(role, 0.0),
                    "Best Lega": f"{best_r.get('valore', 0.0):.1f} ({best_r.get('squadra', '-')})",
                    "xFM": d.get("xFM", 0.0),
                    "FM": d.get("FM", 0.0),
                    "Under/Over": d.get("Under/Over", 0.0),
                }
            )
        st.dataframe(pd.DataFrame(rep_rows), hide_index=True)

        ranking_rows = [
            {
                "Squadra": sq,
                "V_reale": info["V_reale"],
                "Modulo": info["modulo"],
                "Mod. Difesa": info["bonus_modificatore"],
            }
            for sq, info in league_summary["teams"].items()
        ]
        ranking_df = pd.DataFrame(ranking_rows).sort_values("V_reale", ascending=False).reset_index(drop=True)
        st.dataframe(ranking_df, hide_index=True, height=230)

    # Rosa attiva divisa per reparti
    st.markdown(f"#### Dettaglio Rosa `{active_team}` per Reparto")
    active_names = extract_team_player_names(roster_data, active_team)
    active_set_lower = {n.strip().lower() for n in active_names}
    roster_df = master_df[
        master_df["Nome"].astype(str).str.strip().str.lower().isin(active_set_lower)
    ].copy()

    # Mappa costo d'asta dal JSON
    cost_map: dict[str, int] = {}
    for item in roster_data["rose"].get(active_team, []):
        if isinstance(item, dict):
            cost_map[str(item.get("nome", "")).strip().lower()] = int(item.get("costo", 0))
    roster_df["Costo"] = roster_df["Nome"].astype(str).str.strip().str.lower().map(cost_map).fillna(0).astype(int)

    detail_cols = ["Nome", "Squadra", "Costo", "Overall", "xFM", "FM", "Under/Over", "PV", "xPV", "Forma", "PCA Classic"]
    c_left, c_right = st.columns(2)
    for idx, role in enumerate(ROLE_ORDER):
        target_col = c_left if idx % 2 == 0 else c_right
        with target_col:
            sub = roster_df[roster_df["R"] == role].sort_values("Overall", ascending=False)
            st.markdown(f"**{ROLE_NAMES[role]}** ({len(sub)})")
            cols_present = [c for c in detail_cols if c in sub.columns]
            st.dataframe(sub[cols_present], hide_index=True)

    st.divider()
    st.markdown("### Gestione Multi-Rosa")
    col_excel, col_manual = st.columns(2)

    # 1. Aggiungi nuova lega da Excel
    with col_excel:
        st.markdown("#### Aggiungi nuova lega da Excel")
        with st.form("upload_excel_league_form"):
            new_league_name = st.text_input("Nome nuova lega", placeholder="Es. Lega Amici 2026")
            new_budget = st.number_input("Budget asta", min_value=100, max_value=2000, value=500, step=50)
            new_mod = st.checkbox("Modificatore Difesa attivo", value=True)
            uploaded_xlsx = st.file_uploader(
                "Carica file Excel rose (stile Leghe Fantacalcio)",
                type=["xlsx"],
            )
            submit_xlsx = st.form_submit_button("Importa lega da Excel")

        if submit_xlsx:
            if uploaded_xlsx is None:
                st.error("Carica prima un file `.xlsx`.")
            elif not new_league_name.strip():
                st.error("Inserisci un nome per la nuova lega.")
            else:
                try:
                    with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
                        tmp.write(uploaded_xlsx.getvalue())
                        tmp_path = Path(tmp.name)
                    out_path = DATA_ROSTERS_DIR / f"{_slugify_filename(new_league_name)}.json"
                    payload = parse_rose_lega(
                        path=tmp_path,
                        output_path=out_path,
                        nome_lega=new_league_name.strip(),
                        budget_asta=int(new_budget),
                        modificatore_difesa=bool(new_mod),
                        listone_df=master_df,
                    )
                    tmp_path.unlink(missing_ok=True)
                    on_rosters_changed()
                    st.success(
                        f"Lega **{payload['nome_lega']}** importata ({len(payload['rose'])} squadre) "
                        f"in `{out_path.name}`!"
                    )
                except Exception as exc:
                    st.error(f"Errore importazione Excel: {exc}")

    # 2. Crea / Modifica rosa manuale e impostazioni lega
    with col_manual:
        st.markdown("#### Impostazioni Lega Corrente / Rosa Manuale")
        with st.form("edit_current_league_settings"):
            teams_in_league = list(roster_data.get("rose", {}).keys())
            cur_user = roster_data.get("squadra_utente")
            cur_idx = teams_in_league.index(cur_user) if cur_user in teams_in_league else 0
            selected_default_team = st.selectbox("Squadra utente predefinita", teams_in_league, index=cur_idx)
            edit_budget = st.number_input(
                "Budget asta lega",
                min_value=100,
                max_value=2000,
                value=int(roster_data.get("budget_asta", 500)),
                step=50,
            )
            edit_mod = st.checkbox(
                "Modificatore Difesa (salva su JSON)",
                value=bool(roster_data.get("modificatore_difesa", True)),
            )
            save_settings = st.form_submit_button("Aggiorna impostazioni lega corrente")

        if save_settings:
            updated = dict(roster_data)
            updated["squadra_utente"] = selected_default_team
            updated["budget_asta"] = int(edit_budget)
            updated["modificatore_difesa"] = bool(edit_mod)
            save_roster_file(updated, roster_path)
            on_rosters_changed()
            st.success(f"Impostazioni salvate in `{roster_path.name}`.")

        with st.expander("Crea o modifica una rosa manuale nel file lega corrente"):
            manual_team_name = st.text_input(
                "Nome squadra (esistente per sovrascrivere, nuovo per aggiungere)",
                value=active_team,
                key="manual_roster_team_name",
            )
            existing_names = (
                extract_team_player_names(roster_data, manual_team_name)
                if manual_team_name in roster_data.get("rose", {})
                else []
            )
            existing_set = set(existing_names)

            selected_by_role: dict[str, list[str]] = {}
            for role in ROLE_ORDER:
                opts = master_df[master_df["R"] == role]["Nome"].astype(str).tolist()
                defaults = [n for n in opts if n in existing_set]
                selected_by_role[role] = st.multiselect(
                    f"Seleziona {ROLE_NAMES[role]}",
                    options=opts,
                    default=defaults,
                    key=f"manual_select_{role}",
                )

            if st.button("Salva rosa manuale", key="save_manual_roster_btn"):
                if not manual_team_name.strip():
                    st.error("Inserisci un nome squadra valido.")
                else:
                    chosen_names = [
                        nm for role in ROLE_ORDER for nm in selected_by_role[role]
                    ]
                    lookup = master_df.set_index("Nome")[["Id", "R", "Squadra"]].to_dict(orient="index")
                    entries = []
                    for nm in chosen_names:
                        meta = lookup.get(nm, {})
                        entries.append(
                            {
                                "nome": nm,
                                "costo": cost_map.get(nm.lower(), 1),
                                "id_fantacalcio": int(meta.get("Id", 0)),
                                "ruolo": str(meta.get("R", "")),
                                "squadra_serie_a": str(meta.get("Squadra", "")),
                            }
                        )
                    updated = dict(roster_data)
                    updated_rose = dict(updated.get("rose", {}))
                    updated_rose[manual_team_name.strip()] = entries
                    updated["rose"] = updated_rose
                    save_roster_file(updated, roster_path)
                    on_rosters_changed()
                    st.success(
                        f"Rosa **{manual_team_name.strip()}** ({len(entries)} giocatori) salvata in `{roster_path.name}`."
                    )
