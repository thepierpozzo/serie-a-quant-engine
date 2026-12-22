"""Tab 7 — Consigli Quantitativi (Alert pre-giornata, Start/Sit G+1, Buy-Low/Sell-High e Rigoristi)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import pandas as pd
import streamlit as st

from app.ui_theme import (
    ROLE_PILL_LABELS,
    render_alert_card,
    render_empty_state,
    render_kpi_row,
)
from engine.advisor import (
    build_roster_alerts,
    get_buy_low_sell_high,
    get_matchday_sits,
    get_matchday_starts,
)
from engine.lineup_optimizer import extract_team_player_names, optimize_weekend_lineup
from engine.matchup import DEFAULT_CALENDARIO_PATH, load_calendario_quote
from engine.metrics import detect_current_matchday, recompute_metrics_after_penalty_update
from engine.penalties import (
    DEFAULT_RIGORISTI_PATH,
    resolve_penalty_takers,
    save_manual_penalty_override,
)


def _merge_penalty_override_in_memory(
    base_rig_df: pd.DataFrame,
    squadra: str,
    rigorista_1: str,
    rigorista_2: str,
) -> pd.DataFrame:
    out = base_rig_df.copy()
    if not out.empty and "Squadra" in out.columns:
        out = out[out["Squadra"].astype(str).str.strip().str.lower() != squadra.strip().lower()].copy()
    new_row = pd.DataFrame(
        [
            {
                "Squadra": squadra.strip(),
                "rigorista_1": rigorista_1.strip(),
                "rigorista_2": rigorista_2.strip(),
                "fonte": "manual",
            }
        ]
    )
    return pd.concat([out, new_row], ignore_index=True).sort_values("Squadra").reset_index(drop=True)


def render_tab_advisor(
    master_df: pd.DataFrame,
    roster_data: dict[str, Any],
    active_team: str,
    modificatore_difesa: bool,
    calendario_path: Path | str = DEFAULT_CALENDARIO_PATH,
    rigoristi_path: Path | str = DEFAULT_RIGORISTI_PATH,
    parquet_path: Path | str | None = None,
    is_demo_mode: bool = False,
    on_data_updated: Callable[[], None] | None = None,
) -> None:
    """Renderizza la Tab 7: alert rosa, Start/Sit G+1, Buy-Low/Sell-High e gerarchia rigoristi."""
    st.subheader("💡 Consigli Quantitativi Pre-Giornata & Mercato")

    teams_available = list(roster_data.get("rose", {}).keys())
    if not teams_available:
        st.warning("Nessuna rosa disponibile nella lega attiva.")
        return

    default_idx = teams_available.index(active_team) if active_team in teams_available else 0

    c_top1, c_top2 = st.columns([1.4, 1.8])
    with c_top1:
        selected_team = st.selectbox(
            "Squadra analizzata",
            options=teams_available,
            index=default_idx,
            key="advisor_team_select",
        )
    with c_top2:
        st.write("")
        only_my_roster = st.toggle(
            "Filtra Start/Sit solo sulla mia rosa",
            value=False,
            key="advisor_filter_my_roster",
        )

    calendario_df = load_calendario_quote(calendario_path)
    team_players = extract_team_player_names(roster_data, selected_team)

    # Calcolo rapido miglior XI (senza Monte Carlo) per alert su diffidati titolari e rigoristi in panchina
    lineup_res: dict[str, Any] | None = None
    try:
        lineup_res = optimize_weekend_lineup(
            player_names=team_players,
            listone_df=master_df,
            modificatore_difesa=modificatore_difesa,
            calendario_df=calendario_df,
            strategy="balanced",
            run_monte_carlo=False,
        )
    except Exception:
        lineup_res = None

    # Calcolo alert, Start/Sit e Buy-Low/Sell-High per i KPI di testa e le sezioni
    alerts = build_roster_alerts(
        team_name=selected_team,
        master_df=master_df,
        rosters_dict=roster_data,
        lineup_result=lineup_res,
    )
    scope_players = team_players if only_my_roster else None
    starts_df = get_matchday_starts(
        master_df=master_df,
        team_players=scope_players,
        top_n=8,
        calendario_df=calendario_df,
    )
    sits_df = get_matchday_sits(
        master_df=master_df,
        team_players=scope_players,
        top_n=8,
        calendario_df=calendario_df,
    )
    buy_low_df, sell_high_df = get_buy_low_sell_high(master_df=master_df, min_pv=5, top_n=8)

    n_crit = sum(1 for a in alerts if a["severity"] == "🔴")
    n_warn = sum(1 for a in alerts if a["severity"] == "🟡")
    top_start_lbl = str(starts_df.iloc[0]["Nome"]) if not starts_df.empty else "—"
    top_start_sub = (
        f"{starts_df.iloc[0]['Squadra']} · Mult. {float(starts_df.iloc[0]['Mult.']):.2f}"
        if not starts_df.empty
        else "Nessun profilo"
    )
    top_bl_lbl = str(buy_low_df.iloc[0]["Nome"]) if not buy_low_df.empty else "—"
    top_bl_sub = (
        f"Δ {float(buy_low_df.iloc[0]['Under/Over']):+.2f} (xFM {float(buy_low_df.iloc[0]['xFM']):.2f})"
        if not buy_low_df.empty
        else "Nessun profilo"
    )
    render_kpi_row(
        [
            {
                "label": "Alert Critici",
                "value": str(n_crit),
                "delta": "Rosa ok" if n_crit == 0 else "Intervento richiesto",
                "accent": "emerald" if n_crit == 0 else "rose",
            },
            {
                "label": "Alert Attenzione",
                "value": str(n_warn),
                "delta": "Diffidati / ballottaggi",
                "accent": "amber" if n_warn > 0 else "slate",
            },
            {
                "label": "Top Start G+1",
                "value": top_start_lbl,
                "delta": top_start_sub,
                "accent": "emerald",
            },
            {
                "label": "Top Buy-Low",
                "value": top_bl_lbl,
                "delta": top_bl_sub,
                "accent": "cyan",
            },
        ]
    )

    # 1. Blocco Alert Pre-Giornata
    st.markdown(f"### 🚨 Alert Pre-Giornata — {selected_team}")
    for alert in alerts:
        render_alert_card(
            severity=str(alert["severity"]),
            title=str(alert["title"]),
            detail=str(alert["detail"]),
            category=str(alert.get("category", "") or "") or None,
        )

    st.divider()

    # 2. Start & Scommesse vs Trappole & Da Evitare (G+1)
    col_st, col_si = st.columns(2)
    with col_st:
        st.markdown("### Start G+1")
        st.caption("Migliori profili per matchup e forma attesa.")
        if starts_df.empty:
            render_empty_state(
                "🔥",
                "Nessun profilo Start rilevato",
                "Disattiva il filtro 'solo sulla mia rosa' per visualizzare i migliori profili di tutta la Serie A.",
            )
        else:
            st_disp = starts_df[["R", "Nome", "Partita", "Mult.", "xFM", "Forma", "motivazione"]].copy()
            st_disp["R"] = st_disp["R"].astype(str).map(lambda r: ROLE_PILL_LABELS.get(r, r))
            st_disp = st_disp.rename(columns={"motivazione": "Motivo"})
            st.dataframe(
                st_disp,
                hide_index=True,
                height=320,
                width="stretch",
                column_config={
                    "R": st.column_config.TextColumn("R", width="small"),
                    "Mult.": st.column_config.NumberColumn("Mult.", format="%.2f", width="small"),
                    "xFM": st.column_config.NumberColumn("xFM", format="%.2f", width="small"),
                    "Forma": st.column_config.ProgressColumn("Forma", min_value=0.0, max_value=100.0, format="%.0f", width="small"),
                    "Motivo": st.column_config.TextColumn("Motivo", width="medium"),
                },
            )

    with col_si:
        st.markdown("### Trappole G+1")
        st.caption("Profili da evitare per matchup o regressione.")
        if sits_df.empty:
            render_empty_state(
                "✅",
                "Nessuna trappola rilevata",
                "Non risultano profili ad alto rischio matchup/regressione con i filtri attuali.",
            )
        else:
            si_disp = sits_df[["R", "Nome", "Mult.", "xFM", "Under/Over", "Partita", "motivazione"]].copy()
            si_disp["R"] = si_disp["R"].astype(str).map(lambda r: ROLE_PILL_LABELS.get(r, r))
            si_disp = si_disp.rename(columns={"Under/Over": "Δ", "motivazione": "Motivo"})
            st.dataframe(
                si_disp,
                hide_index=True,
                height=320,
                width="stretch",
                column_config={
                    "R": st.column_config.TextColumn("R", width="small"),
                    "Mult.": st.column_config.NumberColumn("Mult.", format="%.2f", width="small"),
                    "xFM": st.column_config.NumberColumn("xFM", format="%.2f", width="small"),
                    "Δ": st.column_config.NumberColumn("Δ", format="%+.2f", width="small"),
                    "Motivo": st.column_config.TextColumn("Motivo", width="medium"),
                },
            )

    st.divider()

    # 3. Mercato Scambi: Buy-Low vs Sell-High
    st.markdown("### Mercato Scambi: Buy-Low vs Sell-High")

    col_bl, col_sh = st.columns(2)
    with col_bl:
        st.markdown("#### 🟢 Top Buy-Low")
        st.caption("Sotto gli attesi xG/xA: possibili acquisti a sconto.")
        if buy_low_df.empty:
            render_empty_state(
                "🟢",
                "Nessun profilo Buy-Low idoneo",
                "Servono almeno 5 presenze a voto con resa reale inferiore agli xG/xA attesi.",
            )
        else:
            bl_disp = buy_low_df[["R", "Nome", "xFM", "FM", "Under/Over", "PV", "motivazione"]].copy()
            bl_disp["R"] = bl_disp["R"].astype(str).map(lambda r: ROLE_PILL_LABELS.get(r, r))
            bl_disp = bl_disp.rename(columns={"Under/Over": "Δ", "motivazione": "Motivo"})
            st.dataframe(
                bl_disp,
                hide_index=True,
                height=310,
                width="stretch",
                column_config={
                    "R": st.column_config.TextColumn("R", width="small"),
                    "xFM": st.column_config.NumberColumn("xFM", format="%.2f", width="small"),
                    "FM": st.column_config.NumberColumn("FM", format="%.2f", width="small"),
                    "Δ": st.column_config.NumberColumn("Δ", format="%+.2f", width="small"),
                    "PV": st.column_config.NumberColumn("PV", format="%d", width="small"),
                    "Motivo": st.column_config.TextColumn("Motivo", width="medium"),
                },
            )

    with col_sh:
        st.markdown("#### 🔴 Top Sell-High")
        st.caption("Sopra gli attesi xG/xA: possibili cessioni al picco.")
        if sell_high_df.empty:
            render_empty_state(
                "🔴",
                "Nessun profilo Sell-High trovato",
                "Nessun giocatore mostra al momento una sovraperformance estrema rispetto agli attesi.",
            )
        else:
            sh_disp = sell_high_df[["R", "Nome", "xFM", "FM", "Under/Over", "PV", "motivazione"]].copy()
            sh_disp["R"] = sh_disp["R"].astype(str).map(lambda r: ROLE_PILL_LABELS.get(r, r))
            sh_disp = sh_disp.rename(columns={"Under/Over": "Δ", "motivazione": "Motivo"})
            st.dataframe(
                sh_disp,
                hide_index=True,
                height=310,
                width="stretch",
                column_config={
                    "R": st.column_config.TextColumn("R", width="small"),
                    "xFM": st.column_config.NumberColumn("xFM", format="%.2f", width="small"),
                    "FM": st.column_config.NumberColumn("FM", format="%.2f", width="small"),
                    "Δ": st.column_config.NumberColumn("Δ", format="%+.2f", width="small"),
                    "PV": st.column_config.NumberColumn("PV", format="%d", width="small"),
                    "Motivo": st.column_config.TextColumn("Motivo", width="medium"),
                },
            )

    st.divider()

    # 4. Expander Gerarchia Rigoristi (20 squadre) + Override Manuale
    with st.expander("🎯 Gerarchia Rigoristi (20 squadre) & Override Manuale"):
        if is_demo_mode:
            st.caption(
                "🧪 **Demo Mode**: gli override manuali dei rigoristi aggiornano la sessione corrente "
                "senza modificare i file in `data/demo/`."
            )
            base_rig = st.session_state.get("demo_rigoristi_df")
            if base_rig is None:
                base_rig = resolve_penalty_takers(master_df, csv_path=rigoristi_path, save_csv=False)
        else:
            st.caption(
                "Gerarchia dedotta automaticamente da `Rc` / `R+` e potenziale offensivo, "
                "con priorità assoluta agli override manuali salvati in `data/raw/rigoristi.csv`."
            )
            base_rig = resolve_penalty_takers(master_df, csv_path=rigoristi_path, save_csv=False)

        if not base_rig.empty:
            st.dataframe(
                base_rig.rename(
                    columns={
                        "rigorista_1": "🎯 1° Rigorista",
                        "rigorista_2": "🎯 2° Rigorista",
                        "fonte": "Fonte",
                    }
                ),
                hide_index=True,
                height=300,
            )

        clubs = sorted(master_df["Squadra"].dropna().astype(str).unique().tolist(), key=str.lower)
        if clubs:
            r1, r2, r3 = st.columns([1.0, 1.3, 1.3])
            with r1:
                sel_club = st.selectbox("Squadra Serie A", options=clubs, index=0, key="pen_override_club")

            club_players = (
                master_df[(master_df["Squadra"] == sel_club) & (master_df["R"] != "P")]
                .sort_values(by=["Overall", "xFM"], ascending=[False, False])["Nome"]
                .astype(str)
                .tolist()
            )
            curr_row = base_rig[base_rig["Squadra"] == sel_club]
            curr_p1 = str(curr_row.iloc[0]["rigorista_1"]) if not curr_row.empty else ""
            curr_p2 = str(curr_row.iloc[0]["rigorista_2"]) if not curr_row.empty else ""

            opts_p1 = ["—"] + club_players
            opts_p2 = ["—"] + club_players
            idx_p1 = opts_p1.index(curr_p1) if curr_p1 in opts_p1 else 0
            idx_p2 = opts_p2.index(curr_p2) if curr_p2 in opts_p2 else 0

            with r2:
                new_p1 = st.selectbox("1° Rigorista", options=opts_p1, index=idx_p1, key=f"pen_p1_{sel_club}")
            with r3:
                new_p2 = st.selectbox("2° Rigorista", options=opts_p2, index=idx_p2, key=f"pen_p2_{sel_club}")

            if st.button("Salva Rigoristi e Ricalcola", type="primary", key="pen_override_save_btn"):
                p1_clean = "" if new_p1 == "—" else str(new_p1)
                p2_clean = "" if (new_p2 == "—" or new_p2 == new_p1) else str(new_p2)
                current_g = detect_current_matchday(master_df)
                budget_asta = int(roster_data.get("budget_asta", 500) or 500)
                n_teams = max(len(roster_data.get("rose", {})), 1)

                if is_demo_mode:
                    updated_rig = _merge_penalty_override_in_memory(base_rig, sel_club, p1_clean, p2_clean)
                    st.session_state["demo_rigoristi_df"] = updated_rig
                    st.success(f"Rigoristi Demo aggiornati per **{sel_club}**: 1° `{p1_clean or '—'}`, 2° `{p2_clean or '—'}`.")
                    st.rerun()
                else:
                    updated_rig = save_manual_penalty_override(
                        squadra=sel_club,
                        rigorista_1=p1_clean,
                        rigorista_2=p2_clean,
                        csv_path=rigoristi_path,
                    )
                    recomputed = recompute_metrics_after_penalty_update(
                        master_df=master_df,
                        rigoristi_df=updated_rig,
                        current_g=current_g,
                        budget_asta=budget_asta,
                        num_squadre=n_teams,
                    )
                    if parquet_path is not None:
                        pq_file = Path(parquet_path)
                        pq_file.parent.mkdir(parents=True, exist_ok=True)
                        recomputed.to_parquet(pq_file, index=False)
                    if on_data_updated is not None:
                        on_data_updated()
                    st.success(
                        f"Rigoristi salvati per **{sel_club}** (`1° {p1_clean or '—'}`, `2° {p2_clean or '—'}`) e `xFM` ricalcolata."
                    )
                    st.rerun()
