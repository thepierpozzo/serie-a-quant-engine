"""Tab 5 — Asta di Riparazione (Pianificazione Pre-Asta & Live Auction War Room)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from app.ui_theme import (
    ROLE_PILL_LABELS,
    render_alert_card,
    render_auction_role_pills,
    render_empty_state,
    render_kpi_row,
    render_oled_kpi_grid,
    style_highlight_emerald,
)
from engine.matchup import DEFAULT_CALENDARIO_PATH, load_calendario_quote
from engine.metrics import ROLE_ORDER
from engine.repair_auction import (
    CLASSIC_SLOTS,
    DEFAULT_LIVE_AUCTION_PATH,
    REFUND_RULES,
    VERDICT_CUT,
    compute_live_inflation_and_prices,
    compute_repair_prices,
    create_default_live_state,
    evaluate_live_bid_alert,
    get_free_agents,
    get_live_synergies_and_plan_b,
    load_live_auction_state,
    recommend_cuts,
    register_live_pick,
    save_live_auction_state,
    toggle_watchlist_player,
    undo_last_pick,
)


def _render_pre_auction_planner(
    master_df: pd.DataFrame,
    roster_data: dict[str, Any],
    active_team: str,
    teams_available: list[str],
) -> None:
    """Sezione Pianificazione Pre-Asta: svincoli consigliati + prezzi asta di riparazione."""
    default_idx = teams_available.index(active_team) if active_team in teams_available else 0
    n_teams = max(len(teams_available), 1)

    c1, c2, c3, c4 = st.columns([1.15, 0.95, 1.0, 1.9])
    with c1:
        selected_team = st.selectbox(
            "Squadra",
            options=teams_available,
            index=default_idx,
            key="repair_team_select",
        )
    with c2:
        crediti_residui = st.number_input(
            "Crediti residui",
            min_value=0,
            max_value=2000,
            value=30,
            step=5,
            key="repair_crediti_residui",
        )
    with c3:
        avg_league_budget = st.number_input(
            "Budget medio riv.",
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
            "Recupero svincoli",
            options=list(refund_labels.keys()),
            index=0,
            key="repair_refund_rule",
        )
        refund_rule = refund_labels[str(selected_refund_label)]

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
            "R": cuts_df["R"].astype(str).values,
            "Nome": cuts_df["Nome"].astype(str).values,
            "Inf.": cuts_df["infermeria_badge"].astype(str).values,
            "OV": cuts_df["Overall"].round(1).values,
            "xFM": cuts_df["xFM"].round(2).values,
            "Recupero": cuts_df["crediti_recupero"].astype(int).values,
            "Cut Score": cuts_df["cut_score"].round(1).values,
            "Verdetto": cuts_df["verdetto"].astype(str).values,
            "Motivazione": cuts_df["motivazione"].astype(str).values,
        }
    )

    edited_cuts = st.data_editor(
        editor_cuts,
        hide_index=True,
        disabled=[
            "R",
            "Nome",
            "Inf.",
            "OV",
            "xFM",
            "Recupero",
            "Cut Score",
            "Verdetto",
            "Motivazione",
        ],
        column_config={
            "Svincola?": st.column_config.CheckboxColumn(
                "Svincola?",
                help="Spunta i giocatori che intendi tagliare per aggiornare budget e ruoli target.",
            ),
            "R": st.column_config.TextColumn("R", width="small"),
            "OV": st.column_config.ProgressColumn(
                "OV",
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
            "Recupero": st.column_config.NumberColumn("Rec.", format="+%d cr"),
        },
        height=400,
        width="stretch",
        key=f"repair_cuts_editor_{selected_team}_{refund_rule}",
    )

    selected_cuts = edited_cuts[edited_cuts["Svincola?"].astype(bool)]
    n_cuts_total = int(len(selected_cuts))
    cuts_by_role = {r: int((selected_cuts["R"] == r).sum()) for r in ROLE_ORDER}
    role_breakdown_str = " / ".join(f"{cuts_by_role[r]}{r}" for r in ROLE_ORDER)
    crediti_recuperati = int(selected_cuts["Recupero"].sum()) if n_cuts_total > 0 else 0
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
            "R": fa_view["R"].astype(str).map(lambda r: ROLE_PILL_LABELS.get(r, r)),
            "Nome": fa_view["Nome"].astype(str),
            "Squadra": fa_view["Squadra"].astype(str),
            "Inf.": fa_view["infermeria_badge"].astype(str),
            "OV": fa_view["Overall"].round(1),
            "xFM": fa_view["xFM"].round(2),
            "Prezzo Equo": fa_view["prezzo_equo_riparazione"].astype(int),
            "Max Bid": fa_view["max_bid_riparazione"].astype(int),
            "% Budg.": fa_view["budget_share_pct"].round(1),
            "PV": fa_view["PV"].astype(int),
            "Δ": fa_view["Under/Over"].round(2),
            "Qt.A": fa_view["Qt.A"].astype(int),
        }
    )

    styled_disp = disp_df.style.map(style_highlight_emerald, subset=["Max Bid"])
    st.dataframe(
        styled_disp,
        hide_index=True,
        height=430,
        width="stretch",
        column_config={
            "R": st.column_config.TextColumn("R", width="small"),
            "OV": st.column_config.ProgressColumn("OV", min_value=40.0, max_value=99.0, format="%.1f"),
            "xFM": st.column_config.NumberColumn("xFM", format="%.2f"),
            "Prezzo Equo": st.column_config.NumberColumn(
                "Prezzo Equo",
                format="%d cr",
                help="Prezzo target ricalibrato sugli svincolati e sul pool riparazione della lega.",
            ),
            "Max Bid": st.column_config.NumberColumn(
                "Max Bid",
                format="%d cr",
                help="Tetto massimo consigliato (~ +20% sopra il prezzo equo, calibrato sul tuo budget).",
            ),
            "% Budg.": st.column_config.NumberColumn("% Budg.", format="%.1f%%"),
            "Δ": st.column_config.NumberColumn("Buy/Sell Δ", format="%+.2f"),
        },
    )


def _render_live_war_room(
    master_df: pd.DataFrame,
    roster_data: dict[str, Any],
    active_team: str,
    teams_available: list[str],
    is_demo_mode: bool,
    calendario_path: Path | str = DEFAULT_CALENDARIO_PATH,
) -> None:
    """Sezione Live Auction War Room: plancia ultra-rapida per asta Classic in tempo reale."""
    budget_default = int(roster_data.get("budget_asta", 500) or 500)
    state_ss_key = "demo_live_auction_state" if is_demo_mode else "local_live_auction_state"
    persist_path: Path | None = None if is_demo_mode else DEFAULT_LIVE_AUCTION_PATH

    if state_ss_key not in st.session_state:
        if is_demo_mode:
            st.session_state[state_ss_key] = create_default_live_state(
                mode="scratch",
                budget_asta=budget_default,
            )
        else:
            st.session_state[state_ss_key] = load_live_auction_state(
                path=DEFAULT_LIVE_AUCTION_PATH,
                budget_asta=budget_default,
            )

    live_state: dict[str, Any] = st.session_state[state_ss_key]

    # Controlli sessione compatti (Modalità Riparazione vs Asta da Zero + Reset)
    with st.expander("⚙️ Configurazione Sessione Asta Live (Riparazione / Da Zero / Reset)", expanded=False):
        if is_demo_mode:
            st.caption("🧪 **Demo Mode**: lo stato dell'asta live è salvato solo in memoria di sessione.")
        else:
            st.caption("💾 Stato salvato automaticamente in `data/raw/auction_live_state.json`.")
        mode_labels = {
            "rosters": "Da rose attuali (Riparazione)",
            "scratch": "Da zero (3P-8D-8C-6A)",
        }
        cur_mode = "scratch" if live_state.get("mode") == "scratch" else "rosters"
        chosen_mode = st.radio(
            "Base di partenza",
            options=list(mode_labels.keys()),
            format_func=lambda k: mode_labels[k],
            index=0 if cur_mode == "rosters" else 1,
            horizontal=True,
            key="live_auction_base_mode",
        )
        sc2, sc3 = st.columns([1.0, 1.45])
        with sc2:
            chosen_budget = st.number_input(
                "Budget asta (cr)",
                min_value=100,
                max_value=2000,
                value=int(live_state.get("budget_asta", budget_default)),
                step=50,
                key="live_auction_budget_input",
            )
        with sc3:
            st.markdown('<div class="q-btn-spacer"></div>', unsafe_allow_html=True)
            if st.button("Applica / Reset Asta Live", key="live_reset_btn", width="stretch"):
                fresh = create_default_live_state(mode=str(chosen_mode), budget_asta=int(chosen_budget))
                fresh["passed"] = []
                fresh["setup_n_teams"] = int(st.session_state.get("live_setup_n_teams", len(teams_available) if len(teams_available) in (8, 10, 12) else 8))
                fresh["setup_platform"] = str(st.session_state.get("live_setup_platform", "Fantacalcio.it"))
                st.session_state[state_ss_key] = fresh
                if persist_path is not None:
                    save_live_auction_state(fresh, path=persist_path)
                st.rerun()

        # Preset rapidi OLED (Numero squadre, Piattaforma, Crediti iniziali)
        pc1, pc2, pc3 = st.columns([0.9, 1.55, 0.95])
        with pc1:
            n_teams_def = len(teams_available) if len(teams_available) in (8, 10, 12) else 8
            setup_n_teams = st.radio(
                "Numero squadre",
                options=[8, 10, 12],
                index=[8, 10, 12].index(int(live_state.get("setup_n_teams", n_teams_def)) if int(live_state.get("setup_n_teams", n_teams_def)) in (8, 10, 12) else 0),
                horizontal=True,
                key="live_setup_n_teams",
            )
        with pc2:
            plat_opts = ["Fantacalcio.it", "FantaMaster"]
            cur_plat = str(live_state.get("setup_platform", "Fantacalcio.it"))
            setup_platform = st.radio(
                "Piattaforma",
                options=plat_opts,
                index=plat_opts.index(cur_plat) if cur_plat in plat_opts else 0,
                horizontal=True,
                key="live_setup_platform",
            )
        with pc3:
            cred_opts = [250, 350, 500]
            cur_bud = int(live_state.get("budget_asta", budget_default))
            setup_cred = st.radio(
                "Crediti iniziali",
                options=cred_opts,
                index=cred_opts.index(cur_bud) if cur_bud in cred_opts else 2,
                horizontal=True,
                key="live_setup_credits",
            )
        if int(setup_cred) != int(chosen_budget) and int(setup_cred) != int(live_state.get("budget_asta", budget_default)):
            chosen_budget = int(setup_cred)

        if (
            chosen_mode != cur_mode
            or int(chosen_budget) != int(live_state.get("budget_asta", budget_default))
            or int(setup_n_teams) != int(live_state.get("setup_n_teams", n_teams_def))
            or str(setup_platform) != str(live_state.get("setup_platform", "Fantacalcio.it"))
        ):
            live_state = dict(live_state)
            live_state["mode"] = str(chosen_mode)
            live_state["budget_asta"] = int(chosen_budget)
            live_state["setup_n_teams"] = int(setup_n_teams)
            live_state["setup_platform"] = str(setup_platform)
            st.session_state[state_ss_key] = live_state
            if persist_path is not None:
                save_live_auction_state(live_state, path=persist_path)

    # Calcolo inflazione, prezzi live e radar avversari
    live_data = compute_live_inflation_and_prices(
        master_df=master_df,
        rosters_dict=roster_data,
        live_state=live_state,
        user_team=active_team,
    )
    radar_df: pd.DataFrame = live_data["radar_df"]
    fa_live_df: pd.DataFrame = live_data["free_agents_live_df"]
    calendario_df = load_calendario_quote(calendario_path)

    syn_plan = get_live_synergies_and_plan_b(
        user_team=active_team,
        master_df=master_df,
        rosters_dict=roster_data,
        live_state=live_state,
        calendario_df=calendario_df,
    )
    synergies_map: dict[str, str] = syn_plan["synergies_by_player"]

    # ------------------------------------------------------------------
    # KPI Live Superiori
    # ------------------------------------------------------------------
    inf_idx = float(live_data["inflation_index"])
    liq_idx = float(live_data["liquidity_ratio"])
    n_picks = int(live_data["n_picks"])
    if inf_idx >= 1.05:
        inf_status_word = "Rialzo"
        inf_accent = "rose"
    elif inf_idx <= 0.95:
        inf_status_word = "Sconto"
        inf_accent = "emerald"
    else:
        inf_status_word = "In linea"
        inf_accent = "cyan"

    u_rows = radar_df[radar_df["Squadra"] == active_team] if not radar_df.empty else pd.DataFrame()
    if not u_rows.empty:
        u_rec = u_rows.iloc[0]
        u_cred = int(u_rec["crediti_residui"])
        u_max_bid = int(u_rec["max_bid_assoluto"])
        u_cr_slot = float(u_rec["cr_per_slot"])
        u_miss_p = int(u_rec["miss_P"])
        u_miss_d = int(u_rec["miss_D"])
        u_miss_c = int(u_rec["miss_C"])
        u_miss_a = int(u_rec["miss_A"])
        u_tot_miss = int(u_rec["slot_totali_mancanti"])
    else:
        u_cred, u_max_bid, u_cr_slot, u_tot_miss = 0, 0, 0.0, 25
        u_miss_p, u_miss_d, u_miss_c, u_miss_a = 3, 8, 8, 6

    u_role_counts = {
        "P": max(0, CLASSIC_SLOTS["P"] - u_miss_p),
        "D": max(0, CLASSIC_SLOTS["D"] - u_miss_d),
        "C": max(0, CLASSIC_SLOTS["C"] - u_miss_c),
        "A": max(0, CLASSIC_SLOTS["A"] - u_miss_a),
    }
    u_owned_total = sum(u_role_counts.values())
    budget_init = int(live_state.get("budget_asta", budget_default))
    passed_list: list[str] = list(live_state.get("passed", []))
    n_passed = len(passed_list)
    n_called = n_picks + n_passed

    # HUD OLED Compatto (4 KPI + griglia 2×2 pillole progresso reparto)
    render_oled_kpi_grid(
        [
            {
                "label": "Crediti",
                "value": f"{u_cred}/{budget_init}",
                "sub": f"Max Bid {u_max_bid} cr · {u_cr_slot:.1f} cr/slot",
            },
            {
                "label": "Chiamati",
                "value": str(n_called),
                "sub": f"{n_picks} assegnati · {inf_idx:.2f}x {inf_status_word}",
            },
            {
                "label": "Presi",
                "value": f"{u_owned_total}/25",
                "sub": f"{u_tot_miss} slot mancanti ({active_team})",
            },
            {
                "label": "Lasciati",
                "value": str(n_passed),
                "sub": f"Liq. {liq_idx:.2f}x",
            },
        ],
        cols=4,
    )
    render_auction_role_pills(u_role_counts, targets_by_role=CLASSIC_SLOTS)

    # ------------------------------------------------------------------
    # Barra Input Rapida (< 3 secondi)
    # ------------------------------------------------------------------
    st.markdown("#### ⚡ Registrazione Rapida Chiamata")
    if fa_live_df.empty:
        render_empty_state("🏁", "Nessuno svincolato rimasto", "Tutti i giocatori del listone sono stati assegnati.")
    else:
        fa_records = fa_live_df.to_dict(orient="records")
        wl_lower = {w.strip().lower() for w in live_state.get("watchlist", [])}
        fa_label_to_name: dict[str, str] = {}
        fa_name_to_pca: dict[str, int] = {}
        for rec in fa_records:
            nm = str(rec["Nome"]).strip()
            rl = str(rec["R"]).strip()
            sq = str(rec.get("Squadra", "")).strip()[:3].upper()
            pca_l = float(rec.get("pca_live", 1.0))
            star_prefix = "⭐ " if nm.lower() in wl_lower else ""
            lbl = f"{star_prefix}[{rl}] {nm} ({sq} · PCA Live {pca_l:.0f})"
            fa_label_to_name[lbl] = nm
            fa_name_to_pca[nm] = max(1, int(round(pca_l)))

        fa_labels = list(fa_label_to_name.keys())
        b1, b2, b3 = st.columns([2.4, 0.9, 1.3])
        with b1:
            sel_fa_lbl = st.selectbox(
                "Giocatore svincolato",
                options=fa_labels,
                index=0,
                key="live_quick_player_select",
            )
            sel_fa_name = fa_label_to_name[str(sel_fa_lbl)]
        with b2:
            quick_price = st.number_input(
                "Prezzo (cr)",
                min_value=1,
                max_value=2000,
                value=fa_name_to_pca.get(sel_fa_name, 1),
                step=1,
                key="live_quick_price_input",
            )
        with b3:
            buyer_default_idx = teams_available.index(active_team) if active_team in teams_available else 0
            buyer_team = st.selectbox(
                "Squadra acquirente",
                options=teams_available,
                index=buyer_default_idx,
                key="live_quick_buyer_select",
            )

        a1, a2, a3, a4 = st.columns([1.45, 0.95, 0.95, 0.95])
        with a1:
            if st.button("✅ Registra Acquisto", type="primary", key="live_register_pick_btn", width="stretch"):
                try:
                    updated_state = register_live_pick(
                        live_state=live_state,
                        player_name=sel_fa_name,
                        team_name=str(buyer_team),
                        price=int(quick_price),
                        master_df=master_df,
                        path=persist_path,
                    )
                    st.session_state[state_ss_key] = updated_state
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
        with a2:
            if st.button("⏭️ Lascia", key="live_pass_player_btn", width="stretch"):
                updated_state = dict(live_state)
                cur_passed = list(updated_state.get("passed", []))
                if sel_fa_name not in cur_passed:
                    cur_passed.append(sel_fa_name)
                updated_state["passed"] = cur_passed
                st.session_state[state_ss_key] = updated_state
                if persist_path is not None:
                    save_live_auction_state(updated_state, path=persist_path)
                st.toast(f"Lasciato: {sel_fa_name}")
                st.rerun()
        with a3:
            if st.button(
                "↩️ Annulla Ultima",
                key="live_undo_pick_btn",
                disabled=(n_picks == 0),
                width="stretch",
            ):
                updated_state, removed = undo_last_pick(live_state, path=persist_path)
                st.session_state[state_ss_key] = updated_state
                if removed:
                    st.toast(f"Annullato: {removed['player']} ({removed['team']} · {removed['price']} cr)")
                st.rerun()
        with a4:
            in_wl = sel_fa_name.lower() in wl_lower
            wl_btn_lbl = "★ In Watchlist" if in_wl else "⭐ Watchlist"
            if st.button(wl_btn_lbl, key="live_toggle_watchlist_btn", width="stretch"):
                updated_state = toggle_watchlist_player(live_state, sel_fa_name, path=persist_path)
                st.session_state[state_ss_key] = updated_state
                st.rerun()

        # ------------------------------------------------------------------
        # Simulatore Chiamata in Corso (Semaforo Live + Rivali)
        # ------------------------------------------------------------------
        st.markdown("#### 🚦 Simulatore Chiamata in Corso")
        s1, s2 = st.columns([2.2, 1.0])
        with s1:
            sim_lbl = st.selectbox(
                "Giocatore attualmente all'asta",
                options=fa_labels,
                index=0,
                key="live_sim_player_select",
            )
            sim_player_name = fa_label_to_name[str(sim_lbl)]
        with s2:
            sim_bid = st.number_input(
                "Offerta attuale (cr)",
                min_value=1,
                max_value=2000,
                value=max(1, int(round(fa_name_to_pca.get(sim_player_name, 1) * 0.8))),
                step=1,
                key="live_sim_bid_input",
            )

        alert = evaluate_live_bid_alert(
            player_name=sim_player_name,
            current_bid=int(sim_bid),
            user_team=active_team,
            master_df=master_df,
            live_state=live_state,
            rosters_dict=roster_data,
        )
        col_al, col_riv = st.columns([1.35, 1.0])
        with col_al:
            render_alert_card(
                severity=str(alert["severity"]),
                title=f"{alert['label']} — {alert['player']} ({alert['role']})",
                detail=(
                    f"{alert['reason']} | PCA Live: {alert['pca_live']:.1f} cr · "
                    f"Max Bid Consigliato: {alert['max_bid_recommended']} cr."
                ),
                category="Semaforo Live",
            )
        with col_riv:
            rivals = alert.get("rivals_able_to_bid") or []
            if rivals:
                st.caption(f"Rivali che possono ancora rilanciare su **{alert['role']}** (> {int(sim_bid)} cr):")
                st.dataframe(
                    pd.DataFrame(rivals).rename(
                        columns={
                            "crediti_residui": "Crediti",
                            "miss_ruolo": f"Slot {alert['role']}",
                            "max_bid_ruolo": "Max Bid",
                            "post_cr_slot": "Post cr/slot",
                        }
                    ),
                    hide_index=True,
                    height=155,
                    width="stretch",
                )
            else:
                st.caption(f"✅ Nessun avversario può superare **{int(sim_bid)} cr** nel ruolo **{alert['role']}**.")

    st.divider()

    # ------------------------------------------------------------------
    # 3 Blocchi Fissi a Colpo d'Occhio
    # ------------------------------------------------------------------
    # Blocco 1 (Radar Avversari) + Blocco 3 (Watchlist & Piano B) affiancati sopra, Blocco 2 (Svincolati) a tutta larghezza
    col_rad, col_wl = st.columns([1.15, 1.0])

    with col_rad:
        st.markdown("#### 📡 1. Radar Avversari & Max Bid Reale")
        if radar_df.empty:
            render_empty_state("📡", "Radar non disponibile", "Nessuna squadra configurata nella lega.")
        else:
            rad_disp = pd.DataFrame(
                {
                    "Squadra": radar_df["Squadra"],
                    "Cred.": radar_df["crediti_residui"].astype(int),
                    "Slot P/D/C/A": [
                        f"{int(r['miss_P'])}/{int(r['miss_D'])}/{int(r['miss_C'])}/{int(r['miss_A'])}"
                        for r in radar_df.to_dict(orient="records")
                    ],
                    "Manc.": radar_df["slot_totali_mancanti"].astype(int),
                    "Max Bid": radar_df["max_bid_assoluto"].astype(int),
                    "cr/sl": radar_df["cr_per_slot"].round(1),
                }
            )
            st.dataframe(
                rad_disp.style.map(style_highlight_emerald, subset=["Max Bid"]),
                hide_index=True,
                height=310,
                width="stretch",
                column_config={
                    "Cred.": st.column_config.NumberColumn("Cred.", format="%d"),
                    "Max Bid": st.column_config.NumberColumn("Max Bid", format="%d cr"),
                    "cr/sl": st.column_config.NumberColumn("cr/sl", format="%.1f"),
                },
            )

    with col_wl:
        st.markdown("#### ⭐ 3. Watchlist & Piano B Automatico")
        plan_b_alerts = syn_plan["plan_b_alerts"]
        active_wl = syn_plan["active_watchlist"]
        acquired_wl = syn_plan["acquired_watchlist"]

        if plan_b_alerts:
            for pb in plan_b_alerts:
                redist_str = ", ".join(f"{r}: +{cr} cr" for r, cr in pb["redistributed_budget"].items())
                render_alert_card(
                    severity="🔴",
                    title=f"Target perso: {pb['lost_player']} ({pb['role']}) → {pb['taken_by']} ({pb['paid_price']} cr)",
                    detail=f"Budget liberato: ~{pb['budget_freed']} cr · Redistribuzione reparti: {redist_str}",
                    category="Piano B Automatico",
                )
                if pb["substitutes"]:
                    st.dataframe(
                        pd.DataFrame(pb["substitutes"]).rename(
                            columns={
                                "pca_live": "PCA Live",
                                "max_bid_recommended": "Max Bid",
                                "sinergia": "Incastro",
                            }
                        ),
                        hide_index=True,
                        height=140,
                        width="stretch",
                    )

        if active_wl:
            st.caption("Obiettivi Watchlist ancora svincolati:")
            wl_df = pd.DataFrame(active_wl).rename(
                columns={
                    "player": "Giocatore",
                    "role": "Ruolo",
                    "team": "Squadra",
                    "pca_live": "PCA Live",
                    "max_bid_recommended": "Max Bid",
                    "synergy": "Incastro",
                }
            )
            wl_df["Ruolo"] = wl_df["Ruolo"].astype(str).map(lambda r: ROLE_PILL_LABELS.get(r, r))
            st.dataframe(wl_df, hide_index=True, height=180, width="stretch")
        elif not plan_b_alerts and not acquired_wl:
            render_empty_state(
                "⭐",
                "Watchlist vuota",
                "Seleziona un obiettivo nella barra rapida sopra e premi '⭐ Watchlist' per attivare il Piano B automatico.",
            )

        if acquired_wl:
            ac_str = ", ".join(f"**{a['player']}** ({a['price']} cr)" for a in acquired_wl)
            st.success(f"✅ Target già acquistati da {active_team}: {ac_str}")

    # Blocco 2 — Migliori Svincolati & Occasioni (Prezzi Live Dinamici + Sinergie)
    st.markdown("#### 💎 2. Migliori Svincolati & Occasioni (Prezzi Live Dinamici)")
    lf1, lf2 = st.columns([1.0, 2.0])
    with lf1:
        live_role_filter = st.selectbox(
            "Ruolo svincolati live",
            options=["Tutti", *ROLE_ORDER],
            index=0,
            key="live_fa_role_filter",
        )
    with lf2:
        live_search = st.text_input(
            "Filtra svincolato live",
            placeholder="Nome o squadra...",
            key="live_fa_search",
        )

    view_live = fa_live_df.copy()
    if not view_live.empty:
        if live_role_filter != "Tutti":
            view_live = view_live[view_live["R"] == live_role_filter]
        if live_search.strip():
            q = live_search.strip().lower()
            view_live = view_live[
                view_live["Nome"].astype(str).str.lower().str.contains(q, regex=False)
                | view_live["Squadra"].astype(str).str.lower().str.contains(q, regex=False)
            ]

    if view_live.empty:
        render_empty_state("💎", "Nessuno svincolato trovato", "Modifica il ruolo o il testo di ricerca.")
    else:
        rig_vals = (
            view_live["rigorista_badge"].fillna("").astype(str)
            if "rigorista_badge" in view_live.columns
            else [""] * len(view_live)
        )
        tit_vals = (
            view_live["titolarita_tag"].fillna("—").astype(str)
            if "titolarita_tag" in view_live.columns
            else ["—"] * len(view_live)
        )
        fa_disp = pd.DataFrame(
            {
                "R": view_live["R"].astype(str).map(lambda r: ROLE_PILL_LABELS.get(r, r)),
                "Nome": view_live["Nome"].astype(str),
                "Squadra": view_live["Squadra"].astype(str),
                "Titolarità": tit_vals,
                "OV": pd.to_numeric(view_live["Overall"], errors="coerce").fillna(50.0).round(1),
                "xFM": pd.to_numeric(view_live["xFM"], errors="coerce").fillna(5.5).round(2),
                "PCA Live": view_live["pca_live"].round(1),
                "Max Bid": view_live["max_bid_recommended"].astype(int),
                "Incastro": [synergies_map.get(str(nm), "") for nm in view_live["Nome"].astype(str)],
            }
        )
        st.dataframe(
            fa_disp.style.map(style_highlight_emerald, subset=["PCA Live"]),
            hide_index=True,
            height=380,
            width="stretch",
            column_config={
                "R": st.column_config.TextColumn("R", width="small"),
                "OV": st.column_config.ProgressColumn("OV", min_value=40.0, max_value=99.0, format="%.1f"),
                "xFM": st.column_config.NumberColumn("xFM", format="%.2f"),
                "PCA Live": st.column_config.NumberColumn("PCA Live", format="%.1f"),
                "Max Bid": st.column_config.NumberColumn("Max Bid", format="%d cr"),
            },
        )

    # Storico chiamate live (compatto in expander)
    if live_state.get("picks"):
        with st.expander(f"📜 Storico Chiamate Registrate ({len(live_state['picks'])})", expanded=False):
            hist_df = pd.DataFrame(list(reversed(live_state["picks"]))).rename(
                columns={
                    "player": "Giocatore",
                    "role": "Ruolo",
                    "team": "Squadra Acquirente",
                    "price": "Prezzo (cr)",
                    "pca_est": "PCA Stimato",
                    "timestamp": "Orario (UTC)",
                }
            )
            st.dataframe(hist_df, hide_index=True, height=220, width="stretch")


def render_tab_repair(
    master_df: pd.DataFrame,
    roster_data: dict[str, Any],
    active_team: str,
    is_demo_mode: bool = False,
    calendario_path: Path | str = DEFAULT_CALENDARIO_PATH,
) -> None:
    """Renderizza la Tab 5: selettore tra Pianificazione Pre-Asta e Live Auction War Room."""
    st.subheader("🔨 Asta di Riparazione & Live Auction War Room")

    teams_available = list(roster_data.get("rose", {}).keys())
    if not teams_available:
        st.warning("Nessuna rosa disponibile nella lega attiva.")
        return

    view_pre = "📋 Pianificazione Pre-Asta"
    view_live = "⚡ Live Auction War Room"
    selected_view = st.radio(
        "Modalità Asta",
        options=[view_pre, view_live],
        index=0,
        horizontal=True,
        key="repair_view_mode",
    )

    if selected_view == view_pre:
        _render_pre_auction_planner(
            master_df=master_df,
            roster_data=roster_data,
            active_team=active_team,
            teams_available=teams_available,
        )
    else:
        _render_live_war_room(
            master_df=master_df,
            roster_data=roster_data,
            active_team=active_team,
            teams_available=teams_available,
            is_demo_mode=is_demo_mode,
            calendario_path=calendario_path,
        )
