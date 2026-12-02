"""Tab 3 — Ottimizzatore Formazione Weekend e Simulazione Monte Carlo."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from engine.lineup_optimizer import extract_team_player_names, optimize_weekend_lineup
from engine.matchup import (
    DEFAULT_CALENDARIO_PATH,
    MATCHUP_AUTO_LABEL,
    MATCHUP_DIFFICULTY_PRESETS,
    enrich_with_matchup,
    get_calendario_metadata,
    load_calendario_quote,
    load_matchup_preset_labels,
    save_probabili_weekend,
)
from engine.metrics import ROLE_ORDER

STRATEGY_OPTIONS: dict[str, str] = {
    "Bilanciato (Media)": "balanced",
    "Safe (Pavimento / >= 66)": "safe",
    "Upside (Soffitto / >= 72-78)": "upside",
}


def render_tab_lineup(
    master_df: pd.DataFrame,
    roster_data: dict[str, Any],
    active_team: str,
    modificatore_difesa: bool,
    calendario_path: Path | str = DEFAULT_CALENDARIO_PATH,
) -> None:
    """Renderizza la Tab 3: calendario matchup, editor weekend, strategia, miglior 11 e Monte Carlo."""
    st.subheader(f"Formazione Weekend — {active_team}")

    calendario_df = load_calendario_quote(calendario_path)
    cal_meta = get_calendario_metadata(calendario_df)

    if cal_meta["disponibile"]:
        g_label = f"Giornata {cal_meta['giornata']}" if cal_meta["giornata"] is not None else "Prossima Giornata"
        st.info(
            f"📅 **Matchup {g_label} — {cal_meta['fonte']}** "
            f"({cal_meta['num_partite']} partite caricate, moltiplicatori ruolo-specifici automatici attivi)"
        )
        if {"Casa", "Trasferta"}.issubset(calendario_df.columns):
            with st.expander(f"Calendario & Gol Attesi {g_label}"):
                disp_cols = [
                    c
                    for c in (
                        "Data_Ora",
                        "Casa",
                        "Trasferta",
                        "lambda_casa",
                        "lambda_trasferta",
                        "quota_1",
                        "quota_X",
                        "quota_2",
                        "quota_over25",
                        "fonte",
                    )
                    if c in calendario_df.columns
                ]
                cal_view = calendario_df[disp_cols].copy()
                for qcol in ("quota_1", "quota_X", "quota_2", "quota_over25"):
                    if qcol in cal_view.columns and cal_view[qcol].isna().all():
                        cal_view = cal_view.drop(columns=[qcol])
                cal_view = cal_view.rename(
                    columns={
                        "Data_Ora": "Data/Ora",
                        "lambda_casa": "xG Casa",
                        "lambda_trasferta": "xG Trasferta",
                        "quota_1": "1",
                        "quota_X": "X",
                        "quota_2": "2",
                        "quota_over25": "Over 2.5",
                        "fonte": "Fonte",
                    }
                )
                st.dataframe(cal_view, hide_index=True)
    else:
        st.caption(
            "Nessun calendario matchup caricato (`data/raw/calendario_quote.csv` assente): "
            "moltiplicatore automatico neutro (`1.00`)."
        )

    player_names = extract_team_player_names(roster_data, active_team)
    base_enriched = enrich_with_matchup(master_df, calendario_df=calendario_df)
    saved_presets = load_matchup_preset_labels()
    saved_presets_lower = {k.lower(): v for k, v in saved_presets.items()}

    names_lower = {n.strip().lower() for n in player_names}
    roster_view = base_enriched[
        base_enriched["Nome"].astype(str).str.strip().str.lower().isin(names_lower)
    ].copy()

    role_rank = {r: i for i, r in enumerate(ROLE_ORDER)}
    roster_view["_rk"] = roster_view["R"].map(role_rank)
    roster_view = roster_view.sort_values(["_rk", "Overall"], ascending=[True, False]).drop(columns=["_rk"])

    initial_presets: list[str] = []
    for nm in roster_view["Nome"].astype(str).values:
        nm_clean = nm.strip()
        preset = saved_presets.get(nm_clean) or saved_presets_lower.get(nm_clean.lower()) or MATCHUP_AUTO_LABEL
        initial_presets.append(preset if preset in MATCHUP_DIFFICULTY_PRESETS else MATCHUP_AUTO_LABEL)

    rig_col = (
        roster_view["rigorista_badge"].fillna("").astype(str).values
        if "rigorista_badge" in roster_view.columns
        else [""] * len(roster_view)
    )
    diff_col = (
        roster_view["diffidato"].astype(bool).map(lambda d: "🟨" if d else "").values
        if "diffidato" in roster_view.columns
        else [""] * len(roster_view)
    )
    tit_col = (
        roster_view["titolarita_tag"].astype(str).values
        if "titolarita_tag" in roster_view.columns
        else ["—"] * len(roster_view)
    )

    editor_df = pd.DataFrame(
        {
            "R": roster_view["R"].astype(str).values,
            "Nome": roster_view["Nome"].astype(str).values,
            "Squadra": roster_view["Squadra"].astype(str).values,
            "Titolarità": tit_col,
            "Infermeria": roster_view["infermeria_badge"].astype(str).values,
            "Rig.": rig_col,
            "Diff.": diff_col,
            "Partita": roster_view["avversario"].astype(str).values,
            "xFM": roster_view["xFM"].round(2).values,
            "xMV": roster_view["xMV"].round(2).values,
            "Mult. Auto": roster_view["moltiplicatore_auto"].round(3).values,
            "p_voto": roster_view["p_voto"].round(2).values,
            "Difficoltà matchup": initial_presets,
        }
    )

    st.markdown("#### Impostazioni Weekend (modifica `p_voto` o sovrascrivi il matchup automatico)")
    edited_df = st.data_editor(
        editor_df,
        hide_index=True,
        disabled=["R", "Nome", "Squadra", "Titolarità", "Infermeria", "Rig.", "Diff.", "Partita", "xFM", "xMV", "Mult. Auto"],
        column_config={
            "Mult. Auto": st.column_config.NumberColumn(
                "Mult. Auto",
                format="%.3f",
                help="Moltiplicatore ruolo-specifico calcolato automaticamente da FotMob / quote.",
            ),
            "p_voto": st.column_config.NumberColumn(
                "p_voto",
                min_value=0.0,
                max_value=1.0,
                step=0.05,
                format="%.2f",
                help="Probabilità di andare a voto (0.00 = indisponibile, 1.00 = titolare certo)",
            ),
            "Difficoltà matchup": st.column_config.SelectboxColumn(
                "Difficoltà matchup",
                options=list(MATCHUP_DIFFICULTY_PRESETS.keys()),
                required=True,
                help="Auto usa Mult. Auto; seleziona un preset per forzare un override manuale.",
            ),
        },
        height=380,
        key=f"weekend_editor_{active_team}",
    )

    probabili_override: dict[str, float] = {}
    multiplier_override: dict[str, float | None] = {}
    preset_overrides: dict[str, str] = {}
    for row in edited_df.to_dict(orient="records"):
        nm = str(row["Nome"]).strip()
        probabili_override[nm] = float(row["p_voto"])
        preset_label = str(row["Difficoltà matchup"]).strip()
        preset_overrides[nm] = preset_label
        multiplier_override[nm] = MATCHUP_DIFFICULTY_PRESETS.get(preset_label, None)

    col_btn, col_info = st.columns([1.2, 3.0])
    with col_btn:
        if st.button("Salva impostazioni weekend", key=f"save_weekend_btn_{active_team}"):
            saved_path = save_probabili_weekend(
                probabili_override,
                matchup_overrides=preset_overrides,
            )
            st.success(f"Impostazioni weekend salvate in `{saved_path.name}`.")
    with col_info:
        st.caption(
            "Le modifiche in tabella aggiornano immediatamente il calcolo della formazione qui sotto. "
            "Lascia `Auto` per usare il moltiplicatore calcolato dal calendario."
        )

    st.divider()
    strategy_label = st.radio(
        "Profilo strategico formazione",
        options=list(STRATEGY_OPTIONS.keys()),
        index=0,
        horizontal=True,
        key=f"lineup_strategy_{active_team}",
    )
    selected_strategy = STRATEGY_OPTIONS[str(strategy_label)]

    # Esegue l'ottimizzatore + simulazione Monte Carlo (10.000 scenari, seed fisso 42)
    result = optimize_weekend_lineup(
        player_names=player_names,
        listone_df=master_df,
        modificatore_difesa=modificatore_difesa,
        calendario_df=calendario_df,
        probabili_override=probabili_override,
        multiplier_override=multiplier_override,
        strategy=selected_strategy,
        run_monte_carlo=True,
        n_sim=10_000,
        seed=42,
    )

    # KPI in alto
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Modulo Consigliato", result["modulo"])
    k2.metric("Punteggio Atteso Totale", f"{result['punteggio_atteso']:.2f}")
    k3.metric("Punteggio Base (11)", f"{result['punteggio_base']:.2f}")
    mod_delta = (
        f"Media xMV: {result['media_modificatore']:.2f}"
        if result["media_modificatore"] is not None
        else "Non attivo (< 4 D)"
    )
    k4.metric("Bonus Modificatore Difesa", f"+{result['bonus_modificatore']:.2f}", delta=mod_delta)

    # Alert titolari a rischio (p_voto < 0.70)
    if result["alert_rischio"]:
        alert_lines = [
            f"- **{a['nome']}** ({a['ruolo']}, {a['squadra']}): `p_voto = {a['p_voto']:.2f}` → "
            + (
                f"copertura panchina: **{a['copertura_panchina']}** (`p = {a['p_voto_panchina']:.2f}`)"
                if a["copertura_panchina"]
                else "**NESSUNA COPERTURA IN PANCHINA (rischio in 10!)**"
            )
            for a in result["alert_rischio"]
        ]
        st.warning("Titolari a rischio voto (`p_voto < 0.70`):\n" + "\n".join(alert_lines))

    # Tabelle 11 Titolari e Panchina Ordinata
    col_st, col_bn = st.columns([1.55, 1.0])
    with col_st:
        st.markdown(f"#### 11 Titolari ({result['modulo']})")
        tit_df = pd.DataFrame(result["titolari"])[
            [
                "ruolo",
                "nome",
                "squadra",
                "avversario",
                "moltiplicatore_matchup",
                "xFM_match",
                "xMV",
                "p_voto",
                "contributo_atteso",
                "primo_panchinaro",
            ]
        ].rename(
            columns={
                "ruolo": "R",
                "nome": "Nome",
                "squadra": "Squadra",
                "avversario": "Partita",
                "moltiplicatore_matchup": "Mult.",
                "xFM_match": "xFM Match",
                "contributo_atteso": "Contributo",
                "primo_panchinaro": "1° Panchinaro",
            }
        )
        st.dataframe(tit_df, hide_index=True, height=425)

    with col_bn:
        st.markdown("#### Panchina Ordinata per Priorità")
        bn_df = pd.DataFrame(result["panchina_ordinata"])[
            ["ruolo", "nome", "squadra", "avversario", "xFM_match", "xMV", "p_voto"]
        ].rename(
            columns={
                "ruolo": "R",
                "nome": "Nome",
                "squadra": "Squadra",
                "avversario": "Partita",
                "xFM_match": "xFM Match",
            }
        )
        st.dataframe(bn_df, hide_index=True, height=425)

    # Sezione Simulazione Monte Carlo (10.000 scenari)
    mc = result.get("monte_carlo")
    if isinstance(mc, dict):
        st.divider()
        st.markdown(f"#### 🎲 Simulazione Monte Carlo ({mc['n_sim']:,} scenari — {result['modulo']})")

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Gol Attesi", f"{mc['expected_goals']:.2f}")
        m2.metric("P(≥ 66 · 1+ gol)", f"{mc['prob_66'] * 100:.1f}%")
        m3.metric("P(≥ 72 · 2+ gol)", f"{mc['prob_72'] * 100:.1f}%")
        m4.metric("P(≥ 78 · 3+ gol)", f"{mc['prob_78'] * 100:.1f}%")
        m5.metric("Range P10–P90", f"{mc['p10']:.1f} – {mc['p90']:.1f}")
        m6.metric("Rischio in 10", f"{mc['prob_in_10'] * 100:.1f}%")

        # Istogramma densità punteggi con soglie Classic
        fig_mc = go.Figure()
        fig_mc.add_trace(
            go.Histogram(
                x=mc["scores"],
                nbinsx=55,
                histnorm="probability density",
                marker_color="rgba(37, 99, 235, 0.55)",
                marker_line_color="rgba(37, 99, 235, 0.85)",
                marker_line_width=0.6,
                name="Distribuzione punteggi",
                hovertemplate="Punteggio: %{x:.1f}<br>Densità: %{y:.4f}<extra></extra>",
            )
        )

        thresholds: list[tuple[float, str, str]] = [
            (66.0, "66 (1 gol)", "#16a34a"),
            (72.0, "72 (2 gol)", "#0284c7"),
            (78.0, "78 (3 gol)", "#9333ea"),
        ]
        if float(mc["p90"]) >= 80.0:
            thresholds.append((84.0, "84 (4 gol)", "#dc2626"))

        for x_val, label, color in thresholds:
            fig_mc.add_vline(
                x=x_val,
                line_width=1.8,
                line_dash="dash",
                line_color=color,
                annotation_text=label,
                annotation_position="top",
                annotation_font_color=color,
            )

        fig_mc.add_vline(
            x=float(mc["mean"]),
            line_width=2.2,
            line_color="#111827",
            annotation_text=f"Media {mc['mean']:.2f}",
            annotation_position="bottom right",
        )

        fig_mc.update_layout(
            height=340,
            margin={"l": 20, "r": 20, "t": 35, "b": 25},
            xaxis_title="Punteggio Totale Fantacalcio",
            yaxis_title="Densità",
            showlegend=False,
        )
        st.plotly_chart(fig_mc)

    # Tabella comparativa dei 7 moduli Classic arricchita con metriche Monte Carlo
    st.markdown("#### Confronto Tutti i 7 Moduli Classic (Analitico + Monte Carlo)")
    mod_df = pd.DataFrame(result["classifica_moduli"])
    if "mc_mean" in mod_df.columns:
        comp_df = pd.DataFrame(
            {
                "Modulo": mod_df["modulo"],
                "Atteso": mod_df["punteggio_atteso"].round(2),
                "Media MC": mod_df["mc_mean"].round(2),
                "Dev.Std": mod_df["mc_std"].round(2),
                "P10": mod_df["p10"].round(1),
                "P90": mod_df["p90"].round(1),
                "P(>=66)": (mod_df["prob_66"] * 100.0).round(1).map(lambda v: f"{v:.1f}%"),
                "P(>=72)": (mod_df["prob_72"] * 100.0).round(1).map(lambda v: f"{v:.1f}%"),
                "P(>=78)": (mod_df["prob_78"] * 100.0).round(1).map(lambda v: f"{v:.1f}%"),
                "Gol Attesi": mod_df["expected_goals"].round(2),
            }
        )
        st.dataframe(comp_df, hide_index=True)

    # Grafico a barre Plotly: confronto punteggio base + modificatore
    fig = px.bar(
        mod_df,
        x="modulo",
        y=["punteggio_base", "bonus_modificatore"],
        labels={"value": "Punteggio Atteso", "modulo": "Modulo", "variable": "Componente"},
        color_discrete_map={
            "punteggio_base": "#2563eb",
            "bonus_modificatore": "#22c55e",
        },
        text_auto=".2f",
    )
    fig.update_layout(
        barmode="stack",
        height=330,
        margin={"l": 20, "r": 20, "t": 20, "b": 20},
        yaxis_range=[max(0.0, float(mod_df["punteggio_base"].min()) - 4.0), float(mod_df["punteggio_atteso"].max()) + 2.5],
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
    )
    st.plotly_chart(fig)
