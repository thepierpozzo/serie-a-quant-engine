"""Tab 7 — Consigli Quantitativi (Alert pre-giornata, Start/Sit G+1, Buy-Low/Sell-High e Rigoristi)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import pandas as pd
import streamlit as st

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

    # 1. Blocco Alert Pre-Giornata
    st.markdown(f"### 🚨 Alert Pre-Giornata — {selected_team}")
    alerts = build_roster_alerts(
        team_name=selected_team,
        master_df=master_df,
        rosters_dict=roster_data,
        lineup_result=lineup_res,
    )
    for alert in alerts:
        sev = alert["severity"]
        msg = f"{sev} **{alert['title']}** — {alert['detail']}"
        if sev == "🔴":
            st.error(msg)
        elif sev == "🟡":
            st.warning(msg)
        else:
            st.success(msg)

    st.divider()

    # 2. Start & Scommesse vs Trappole & Da Evitare (G+1)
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

    col_st, col_si = st.columns(2)
    with col_st:
        st.markdown("### 🔥 Start & Scommesse G+1")
        if starts_df.empty:
            st.info("Nessun profilo Start rilevato con i filtri attuali.")
        else:
            st.dataframe(
                starts_df[["R", "Nome", "Squadra", "Partita", "Mult.", "xFM", "Forma", "Rigorista", "motivazione"]].rename(
                    columns={"motivazione": "Motivazione"}
                ),
                hide_index=True,
                height=320,
            )

    with col_si:
        st.markdown("### ⚠️ Trappole & Da Evitare G+1")
        if sits_df.empty:
            st.info("Nessuna trappola rilevata con i filtri attuali.")
        else:
            st.dataframe(
                sits_df[["R", "Nome", "Squadra", "Partita", "Mult.", "xFM", "Under/Over", "motivazione"]].rename(
                    columns={"motivazione": "Motivazione"}
                ),
                hide_index=True,
                height=320,
            )

    st.divider()

    # 3. Mercato Scambi: Buy-Low vs Sell-High
    st.markdown("### 📈 Mercato Scambi: Buy-Low vs Sell-High")
    buy_low_df, sell_high_df = get_buy_low_sell_high(master_df=master_df, min_pv=5, top_n=8)

    col_bl, col_sh = st.columns(2)
    with col_bl:
        st.markdown("#### 🟢 Top Buy-Low (Sfortunati da acquistare)")
        if buy_low_df.empty:
            st.info("Nessun profilo Buy-Low idoneo trovato.")
        else:
            st.dataframe(
                buy_low_df[["R", "Nome", "Squadra", "PV", "FM", "xFM", "Under/Over", "motivazione"]].rename(
                    columns={"motivazione": "Motivazione"}
                ),
                hide_index=True,
                height=310,
                column_config={
                    "Under/Over": st.column_config.NumberColumn("Under/Over", format="%+.2f"),
                },
            )

    with col_sh:
        st.markdown("#### 🔴 Top Sell-High (Al picco da cedere)")
        if sell_high_df.empty:
            st.info("Nessun profilo Sell-High trovato.")
        else:
            st.dataframe(
                sell_high_df[["R", "Nome", "Squadra", "PV", "FM", "xFM", "Under/Over", "motivazione"]].rename(
                    columns={"motivazione": "Motivazione"}
                ),
                hide_index=True,
                height=310,
                column_config={
                    "Under/Over": st.column_config.NumberColumn("Under/Over", format="%+.2f"),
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
