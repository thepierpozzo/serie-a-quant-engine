"""Asta Live v5.0 Fase 3: routing netto tra `Asta da 0` (dinamica anti-crash) e `Asta di Riparazione`."""

from __future__ import annotations

import copy
import html
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import streamlit as st

from app.app_context import open_rose_view
from app.ui_theme import (
    ROLE_PILL_LABELS,
    build_opponents_table_html,
    build_scout_player_row_html,
    render_auction_role_pills,
    render_empty_state,
    render_oled_kpi_grid,
    render_scout_player_list,
)
from engine.ingestion import DATA_ROSTERS_DIR
from engine.lineup_optimizer import extract_team_player_names
from engine.live_auction import (
    DEFAULT_CLASSIC_SLOTS,
    DEFAULT_ROLE_BUDGET_WEIGHTS,
    compute_dynamic_max_bid,
    compute_opponent_hard_cap,
    compute_repair_budget,
    create_scratch_auction_state,
    ensure_opponents_initialized,
    evaluate_live_bid,
    get_auction_state_path,
    load_auction_state,
    record_opponent_pick,
    record_scratch_pass,
    record_scratch_pick,
    save_auction_state,
    sync_auction_picks_to_rosters,
    undo_last_scratch_action,
    update_opponent_credits_manual,
)
from engine.matchup import DEFAULT_CALENDARIO_PATH
from engine.metrics import ROLE_ORDER
from engine.repair_auction import (
    compute_repair_prices,
    get_free_agents,
    recommend_cuts,
)
from engine.roster_importer import save_rosters_with_backup, slugify_league_name
from engine.trade_engine import compute_team_remaining_credits


def _persist_scratch_state(
    state: dict[str, Any],
    *,
    is_demo_mode: bool,
    ss_key: str,
    state_path: Path | None,
    roster_data: dict[str, Any],
    active_team: str,
    roster_path: Path | None,
    on_rosters_changed: Callable[[], None] | None,
) -> None:
    """Salva atomicamente lo stato asta e sincronizza la rosa della lega."""
    st.session_state[ss_key] = state
    if not is_demo_mode and state_path is not None:
        save_auction_state(state, state_path)

    synced = sync_auction_picks_to_rosters(
        rosters_data=roster_data,
        team_name=active_team,
        picks=list(state.get("picks", [])),
        remaining_credits=int(state.get("remaining_credits", 0)),
    )
    if is_demo_mode:
        st.session_state["demo_roster_override"] = synced
    elif roster_path is not None:
        save_rosters_with_backup(synced, target_path=roster_path)
        if on_rosters_changed is not None:
            on_rosters_changed()


def _render_analyzer_card(player_row: pd.Series, eval_res: dict[str, Any]) -> None:
    nome = html.escape(str(player_row.get("Nome", "—")))
    ruolo = html.escape(str(player_row.get("R", "?")))
    squadra = html.escape(str(player_row.get("Squadra", "—")))
    tone = str(eval_res.get("tone", "cyan"))
    status_lbl = html.escape(str(eval_res.get("status", "IN TARGET")))
    fair_v = int(eval_res.get("fair_value", 0))
    max_b = int(eval_res.get("dynamic_max_bid", 0))
    hard_c = int(eval_res.get("hard_cap", 0))
    accent_map = {"emerald": "#22C55E", "cyan": "#3B82F6", "amber": "#D99B26", "rose": "#EF4444"}
    border_c = accent_map.get(tone, "#3B82F6")
    chips = "".join(
        f'<span class="q-analyzer-chip">{html.escape(str(r))}</span>'
        for r in eval_res.get("reasons", [])
    )

    tc = eval_res.get("table_context")
    table_bar_html = ""
    if isinstance(tc, dict):
        pos = str(tc.get("table_position", "HEAD_TO_HEAD")).upper()
        if pos == "CHIP_LEADER":
            tp_cls, tp_lbl = "q-tp-badge-leader", "👑 CHIP LEADER"
        elif pos == "CHALLENGER":
            tp_cls, tp_lbl = "q-tp-badge-challenger", "⚠️ INSEGUITORE"
        else:
            tp_cls, tp_lbl = "q-tp-badge-h2h", "⚔️ TESTA A TESTA"
        open_cnt = int(tc.get("rivals_open_count", 0) or 0)
        ko_bid = tc.get("knockout_bid")
        ko_html = f'<span class="q-tp-knockout">Knockout: {int(ko_bid)} cr</span>' if ko_bid is not None else ""
        note_html = html.escape(str(tc.get("tactical_note", "") or ""))
        table_bar_html = (
            '<div class="q-table-power-bar">'
            '<div class="q-table-power-top">'
            '<div class="q-table-power-left">'
            f'<span class="q-tp-badge {tp_cls}">{tp_lbl}</span>'
            f'<span class="q-tp-meta">Rivali aperti in {ruolo}: {open_cnt}</span>'
            "</div>"
            f"{ko_html}"
            "</div>"
            f'<div class="q-tp-note">{note_html}</div>'
            "</div>"
        )

    st.markdown(
        '<div class="q-auction-analyzer">'
        '<div class="q-analyzer-head">'
        "<div>"
        f'<div class="q-analyzer-player">{nome}</div>'
        f'<div class="q-analyzer-sub">{ruolo} &middot; {squadra}</div>'
        "</div>"
        f'<span class="q-sem-pill q-sem-{tone}">{status_lbl}</span>'
        "</div>"
        '<div class="q-analyzer-metrics">'
        '<div class="q-analyzer-box">'
        f'<div class="q-analyzer-val">{fair_v} cr</div>'
        '<div class="q-analyzer-lbl">Valore Equo</div>'
        "</div>"
        f'<div class="q-analyzer-box q-analyzer-box-main" style="border-color:{border_c};">'
        f'<div class="q-analyzer-val q-analyzer-val-big" style="color:{border_c};">{max_b} cr</div>'
        '<div class="q-analyzer-lbl">Max Bid Dinamica</div>'
        "</div>"
        '<div class="q-analyzer-box">'
        f'<div class="q-analyzer-val">{hard_c} cr</div>'
        '<div class="q-analyzer-lbl">Hard Cap</div>'
        "</div>"
        "</div>"
        f'<div class="q-analyzer-reasons">{chips}</div>'
        f"{table_bar_html}"
        "</div>",
        unsafe_allow_html=True,
    )


def _render_scratch_auction_view(
    master_df: pd.DataFrame,
    roster_data: dict[str, Any],
    active_team: str,
    league_slug: str,
    state: dict[str, Any],
    ss_key: str,
    state_path: Path | None,
    roster_path: Path | None,
    is_demo_mode: bool,
    on_rosters_changed: Callable[[], None] | None,
) -> None:
    """Vista pulita `Asta da 0` con analizzatore Max Bid dinamico e salvataggio atomico."""
    saved_cls = "q-saved-pill q-saved-pill-demo" if is_demo_mode else "q-saved-pill"
    saved_txt = "🧪 Salvata in sessione Demo" if is_demo_mode else "💾 Salvata in locale"

    c_hdr, c_badge = st.columns([3.8, 1.8], vertical_alignment="center")
    with c_hdr:
        st.markdown(f"### Asta da 0 — {html.escape(active_team)}")
    with c_badge:
        st.markdown(f'<div style="text-align:right;"><span class="{saved_cls}">{saved_txt}</span></div>', unsafe_allow_html=True)

    init_bud = int(state.get("initial_budget", roster_data.get("budget_asta", 500)))
    rem_cred = int(state.get("remaining_credits", init_bud))
    picks = list(state.get("picks", []))
    passed = list(state.get("passed", []))
    opps_map = dict(state.get("opponents", {}) or {})
    taken_by_others_set = {str(x).strip().lower() for x in (state.get("taken_by_others", []) or []) if str(x).strip()}
    for o_entry in opps_map.values():
        if isinstance(o_entry, dict):
            for pk in o_entry.get("picks", []) or []:
                p_nm = str(pk.get("player") or "").strip().lower()
                if p_nm:
                    taken_by_others_set.add(p_nm)
    called = int(state.get("called_count", len(picks) + len(passed) + len(taken_by_others_set)))
    targets = {r: int(state.get("target_slots", DEFAULT_CLASSIC_SLOTS).get(r, DEFAULT_CLASSIC_SLOTS[r])) for r in ROLE_ORDER}
    total_target = sum(targets.values()) or 25

    left_sub = f"{len(taken_by_others_set)} ad avversari" if taken_by_others_set else "Giocatori passati"
    render_oled_kpi_grid(
        [
            {"label": "Crediti", "value": f"{rem_cred}/{init_bud}", "sub": f"Spesi {init_bud - rem_cred} cr"},
            {"label": "Presi", "value": f"{len(picks)}/{total_target}", "sub": f"Mancano {max(0, total_target - len(picks))}"},
            {"label": "Chiamati", "value": str(called), "sub": "Totale chiamate"},
            {"label": "Lasciati", "value": str(len(passed)), "sub": left_sub},
        ],
        cols=4,
    )

    counts_by_role = {r: 0 for r in ROLE_ORDER}
    spent_by_role = {r: 0 for r in ROLE_ORDER}
    for p in picks:
        pr = str(p.get("ruolo") or "").strip().upper()
        if pr in counts_by_role:
            counts_by_role[pr] += 1
            spent_by_role[pr] += int(p.get("costo", 0) or 0)
    render_auction_role_pills(counts_by_role, targets)

    weights = state.get("role_weights") or DEFAULT_ROLE_BUDGET_WEIGHTS
    role_bud_chips = " · ".join(
        f"**{r}**: ~{max(0, int(round(init_bud * float(weights.get(r, DEFAULT_ROLE_BUDGET_WEIGHTS[r])))) - spent_by_role[r])} cr"
        for r in ROLE_ORDER
    )
    st.caption(f"Budget residuo stimato per reparto — {role_bud_chips}")

    # Pool giocatori disponibili (esclude i tuoi presi, i passati e gli acquistati dagli avversari)
    picked_lower = {str(p.get("nome", "")).strip().lower() for p in picks}
    passed_lower = {str(x).strip().lower() for x in passed}
    unavailable_lower = picked_lower | taken_by_others_set
    pool_df = master_df[~master_df["Nome"].astype(str).str.strip().str.lower().isin(unavailable_lower)].copy()

    fc1, fc2 = st.columns([0.9, 2.6], vertical_alignment="bottom")
    with fc1:
        call_role = st.selectbox("Ruolo", options=["Tutti", *ROLE_ORDER], index=0, key="scratch_call_role")
    if call_role != "Tutti":
        pool_df = pool_df[pool_df["R"].astype(str).str.upper() == call_role]
    pool_df = pool_df[~pool_df["Nome"].astype(str).str.strip().str.lower().isin(passed_lower)]
    pool_df = pool_df.sort_values(by=["Overall", "xFM"], ascending=[False, False]).reset_index(drop=True)

    focus_role = "A" if call_role == "Tutti" else str(call_role)
    total_rem_slots = max(0, total_target - len(picks))
    my_hard_cap = 0 if total_rem_slots <= 0 else max(1, rem_cred - max(0, total_rem_slots - 1))
    max_opp_rem = max(
        (int(o.get("remaining_credits", 0) or 0) for o in opps_map.values() if isinstance(o, dict)),
        default=0,
    )
    bid_input_max = max(1, rem_cred, max_opp_rem)

    if pool_df.empty:
        render_empty_state("", "Nessun giocatore disponibile", "Cambia filtro ruolo o annulla l'ultima azione.")
    else:
        opts = pool_df["Nome"].astype(str).tolist()
        if st.session_state.get("scratch_called_player") not in opts:
            st.session_state["scratch_called_player"] = opts[0]
        with fc2:
            called_name = st.selectbox(
                "Giocatore chiamato",
                options=opts,
                key="scratch_called_player",
            )
        p_row = pool_df[pool_df["Nome"].astype(str) == called_name].iloc[0]
        focus_role = str(p_row["R"]).strip().upper()
        dyn = compute_dynamic_max_bid(p_row, master_df, state)
        my_hard_cap = int(dyn.get("hard_cap", my_hard_cap))

        default_price = max(1, min(max(1, dyn["hard_cap"]), dyn["fair_value"])) if dyn["hard_cap"] > 0 else 1
        bid_price = int(
            st.number_input(
                "Prezzo di chiusura / offerta attuale (cr)",
                min_value=1,
                max_value=bid_input_max,
                value=min(default_price, bid_input_max),
                step=1,
                key="scratch_bid_price",
            )
        )
        ev = evaluate_live_bid(bid_price, dyn)
        _render_analyzer_card(p_row, ev)

        b1, b2, b3 = st.columns([1.4, 1.4, 1.0])
        with b1:
            can_buy = rem_cred >= bid_price and counts_by_role.get(focus_role, 0) < targets.get(focus_role, 0)
            if st.button("✅ Preso (salva)", key="scratch_buy_btn", type="primary", width="stretch", disabled=not can_buy):
                new_state = record_scratch_pick(
                    state,
                    {
                        "nome": str(p_row["Nome"]),
                        "ruolo": focus_role,
                        "squadra_serie_a": str(p_row.get("Squadra", "")),
                        "id_fantacalcio": int(p_row.get("Id", 0) or 0),
                    },
                    bid_price,
                )
                _persist_scratch_state(
                    new_state,
                    is_demo_mode=is_demo_mode,
                    ss_key=ss_key,
                    state_path=state_path,
                    roster_data=roster_data,
                    active_team=active_team,
                    roster_path=roster_path,
                    on_rosters_changed=on_rosters_changed,
                )
                st.toast(f"Preso {p_row['Nome']} a {bid_price} cr (salvato)!")
                st.rerun()
        with b2:
            if st.button("⏭️ Lascia (salva)", key="scratch_pass_btn", width="stretch"):
                new_state = record_scratch_pass(state, str(p_row["Nome"]), focus_role)
                _persist_scratch_state(
                    new_state,
                    is_demo_mode=is_demo_mode,
                    ss_key=ss_key,
                    state_path=state_path,
                    roster_data=roster_data,
                    active_team=active_team,
                    roster_path=roster_path,
                    on_rosters_changed=on_rosters_changed,
                )
                st.toast(f"Lasciato {p_row['Nome']} (salvato).")
                st.rerun()
        with b3:
            if st.button(
                "↩️ Annulla ultimo",
                key="scratch_undo_btn",
                width="stretch",
                disabled=not state.get("actions_log"),
            ):
                new_state = undo_last_scratch_action(state)
                _persist_scratch_state(
                    new_state,
                    is_demo_mode=is_demo_mode,
                    ss_key=ss_key,
                    state_path=state_path,
                    roster_data=roster_data,
                    active_team=active_team,
                    roster_path=roster_path,
                    on_rosters_changed=on_rosters_changed,
                )
                st.toast("Ultima azione annullata.")
                st.rerun()

        # Azione rapida: Assegna ad Avversario
        opp_infos = [
            compute_opponent_hard_cap(o_entry, targets)
            for o_entry in opps_map.values()
            if isinstance(o_entry, dict)
        ]
        opp_infos.sort(
            key=lambda x: (
                0 if int(x["slots_left_by_role"].get(focus_role, 0)) > 0 else 1,
                -int(x["hard_cap"]),
                str(x["name"]),
            )
        )
        if opp_infos:
            opp_names_sorted = [str(o["name"]) for o in opp_infos]
            opp_labels = {
                str(o["name"]): (
                    f"{o['name']} ({o['remaining_credits']} cr · {focus_role} rim. {o['slots_left_by_role'].get(focus_role, 0)})"
                    if int(o["slots_left_by_role"].get(focus_role, 0)) > 0
                    else f"{o['name']} ({o['remaining_credits']} cr · {focus_role} pieno)"
                )
                for o in opp_infos
            }
            opp_select_key = f"scratch_assign_opp_select_{called}_{focus_role}"
            if st.session_state.get(opp_select_key) not in opp_names_sorted:
                st.session_state[opp_select_key] = opp_names_sorted[0]
            oa1, oa2 = st.columns([2.4, 1.4], vertical_alignment="bottom")
            with oa1:
                assigned_opp = st.selectbox(
                    "🏷️ Assegna ad Avversario",
                    options=opp_names_sorted,
                    format_func=lambda nm: opp_labels.get(nm, nm),
                    key=opp_select_key,
                )
            with oa2:
                if st.button(
                    "🏷️ Preso da Avversario",
                    key="scratch_opp_buy_btn",
                    width="stretch",
                ):
                    try:
                        new_state = record_opponent_pick(
                            state,
                            opponent_name=str(assigned_opp),
                            player_name=str(p_row["Nome"]),
                            role=focus_role,
                            club=str(p_row.get("Squadra", "")),
                            price=bid_price,
                        )
                        _persist_scratch_state(
                            new_state,
                            is_demo_mode=is_demo_mode,
                            ss_key=ss_key,
                            state_path=state_path,
                            roster_data=roster_data,
                            active_team=active_team,
                            roster_path=roster_path,
                            on_rosters_changed=on_rosters_changed,
                        )
                        st.toast(f"{p_row['Nome']} assegnato a {assigned_opp} ({bid_price} cr).")
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))

    # Tabellone Avversari OLED
    with st.expander("🏟️ Tabellone Avversari", expanded=True):
        st.markdown(
            build_opponents_table_html(state, focus_role=focus_role, my_hard_cap=my_hard_cap),
            unsafe_allow_html=True,
        )
        st.caption(
            f"Colonna **{focus_role}*** = slot rimasti nel ruolo del giocatore chiamato. "
            "In rosso con `!` i rivali con Hard Cap superiore al tuo ancora aperti su quel reparto."
        )
        if opps_map:
            with st.expander("✏️ Correggi crediti / rinomina avversario", expanded=False):
                opp_keys = list(opps_map.keys())
                ed1, ed2, ed3 = st.columns([1.4, 1.0, 1.3])
                with ed1:
                    edit_opp = st.selectbox("Avversario", options=opp_keys, key="scratch_edit_opp_name")
                cur_opp_cr = int((opps_map.get(edit_opp) or {}).get("remaining_credits", 0) or 0)
                with ed2:
                    edit_credits = int(
                        st.number_input(
                            "Crediti residui",
                            min_value=0,
                            max_value=5000,
                            value=max(0, cur_opp_cr),
                            step=1,
                            key=f"scratch_edit_opp_cr_{slugify_league_name(str(edit_opp))}",
                        )
                    )
                with ed3:
                    edit_new_name = st.text_input(
                        "Nuovo nome (opz.)",
                        value=str(edit_opp),
                        key=f"scratch_edit_opp_lbl_{slugify_league_name(str(edit_opp))}",
                    )
                if st.button("Salva modifica avversario", key="scratch_save_opp_edit_btn"):
                    try:
                        new_state = update_opponent_credits_manual(
                            state,
                            opponent_name=str(edit_opp),
                            new_credits=edit_credits,
                            new_name=edit_new_name,
                        )
                        _persist_scratch_state(
                            new_state,
                            is_demo_mode=is_demo_mode,
                            ss_key=ss_key,
                            state_path=state_path,
                            roster_data=roster_data,
                            active_team=active_team,
                            roster_path=roster_path,
                            on_rosters_changed=on_rosters_changed,
                        )
                        st.toast("Avversario aggiornato!")
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))

    with st.expander(f"La mia rosa presa finora ({len(picks)})", expanded=False):
        if not picks:
            st.caption("Nessun giocatore ancora acquistato.")
        else:
            st.dataframe(
                pd.DataFrame(picks)[["ruolo", "nome", "squadra_serie_a", "costo"]].rename(
                    columns={"ruolo": "R", "nome": "Giocatore", "squadra_serie_a": "Squadra", "costo": "Cr"}
                ),
                hide_index=True,
                width="stretch",
            )

    with st.expander("Consigliati per ruolo", expanded=False):
        rec_role = st.selectbox("Filtra consigli", options=list(ROLE_ORDER), index=3, key="scratch_rec_role")
        rec_df = pool_df[pool_df["R"].astype(str).str.upper() == rec_role].head(8) if not pool_df.empty else pd.DataFrame()
        if rec_df.empty:
            st.caption("Nessun giocatore disponibile nel ruolo.")
        else:
            rows_html = []
            for rec in rec_df.to_dict(orient="records"):
                d_rec = compute_dynamic_max_bid(rec, master_df, state)
                rows_html.append(
                    build_scout_player_row_html(
                        nome=str(rec.get("Nome", "")),
                        ruolo=str(rec.get("R", rec_role)),
                        squadra=str(rec.get("Squadra", "")),
                        stat1_label="EQUO",
                        stat1_val=f"{d_rec['fair_value']} cr",
                        stat2_label="MAX BID",
                        stat2_val=f"{d_rec['dynamic_max_bid']} cr",
                        main_val=f"{float(rec.get('Overall', 0.0) or 0.0):.1f}",
                        main_label="OVERALL",
                        badges=["TOP"] if d_rec["is_top_player"] else None,
                    )
                )
            render_scout_player_list(rows_html)


def _render_repair_auction_view(
    master_df: pd.DataFrame,
    roster_data: dict[str, Any],
    active_team: str,
    teams_available: list[str],
    league_slug: str,
    roster_path: Path | None,
    is_demo_mode: bool,
    on_rosters_changed: Callable[[], None] | None,
) -> None:
    """Vista pulita `Asta di Riparazione` con crediti manuali, rimborsi per taglio e target live."""
    c_hdr, c_new = st.columns([3.8, 1.8], vertical_alignment="center")
    with c_hdr:
        st.markdown(f"### Asta di Riparazione — {html.escape(active_team)}")
    with c_new:
        st.button(
            "+ Nuova Lega per Asta da 0",
            key="repair_new_scratch_league_btn",
            width="stretch",
            on_click=open_rose_view,
            kwargs={"builder": True},
        )

    # Stato crediti residui e undo riparazione in sessione
    undo_key = f"repair_undo_stack_{league_slug}_{active_team}"
    auto_credits = int(compute_team_remaining_credits(roster_data, active_team))

    # ── Pannello Budget & Crediti Manuali (sempre visibile) ────────────────
    st.markdown('<div class="q-home-section-title">Budget & Crediti Manuali</div>', unsafe_allow_html=True)
    b_c1, b_c2, b_c3 = st.columns([1.4, 1.2, 1.4], vertical_alignment="bottom")
    with b_c1:
        base_credits = int(
            st.number_input(
                "Crediti residui attuali",
                min_value=0,
                max_value=5000,
                value=max(0, auto_credits),
                step=1,
                key=f"repair_base_credits_{active_team}",
            )
        )
    with b_c2:
        override_on = st.checkbox(
            "Override manuale totale",
            value=False,
            key=f"repair_override_toggle_{active_team}",
        )
    with b_c3:
        manual_total_val: int | None = None
        if override_on:
            manual_total_val = int(
                st.number_input(
                    "Budget totale manuale (cr)",
                    min_value=0,
                    max_value=5000,
                    value=max(0, base_credits),
                    step=1,
                    key=f"repair_manual_total_{active_team}",
                )
            )
        else:
            avg_league_budget = int(
                st.number_input(
                    "Budget medio rivali (cr)",
                    min_value=10,
                    max_value=1000,
                    value=60,
                    step=5,
                    key=f"repair_avg_league_budget_{active_team}",
                )
            )
    if override_on:
        avg_league_budget = 60

    # Salvataggio rapido modifica manuale crediti residui nello stato della lega
    if base_credits != auto_credits:
        if st.button("Salva crediti residui", key=f"repair_save_credits_{active_team}"):
            upd_r = copy.deepcopy(roster_data)
            upd_r.setdefault("crediti_residui", {})[active_team] = base_credits
            if is_demo_mode:
                st.session_state["demo_roster_override"] = upd_r
            elif roster_path is not None:
                save_rosters_with_backup(upd_r, target_path=roster_path)
                if on_rosters_changed is not None:
                    on_rosters_changed()
            st.toast("Crediti residui aggiornati.")
            st.rerun()

    # Tagli & Crediti Recuperati manuali per singolo giocatore
    team_entries = roster_data.get("rose", {}).get(active_team, [])
    roster_names = extract_team_player_names(roster_data, active_team)
    cost_lookup: dict[str, int] = {}
    for item in team_entries:
        if isinstance(item, dict):
            cost_lookup[str(item.get("nome", "")).strip().lower()] = max(0, int(item.get("costo", 0) or 0))

    qta_lookup: dict[str, int] = {}
    if "Qt.A" in master_df.columns:
        for r in master_df[["Nome", "Qt.A"]].to_dict(orient="records"):
            qta_lookup[str(r["Nome"]).strip().lower()] = max(0, int(round(float(r["Qt.A"] or 0))))

    default_refunds: dict[str, int] = {
        nm: qta_lookup.get(nm.lower(), cost_lookup.get(nm.lower(), 1))
        for nm in roster_names
    }

    selected_cuts = st.multiselect(
        "Tagli & Crediti Recuperati (seleziona i giocatori da tagliare)",
        options=roster_names,
        default=[],
        key=f"repair_cuts_multiselect_{active_team}",
    )

    manual_refunds: dict[str, int] = {}
    if selected_cuts:
        ref_cols = st.columns(min(3, len(selected_cuts)))
        for idx, nm in enumerate(selected_cuts):
            with ref_cols[idx % len(ref_cols)]:
                manual_refunds[nm] = int(
                    st.number_input(
                        f"Rimborso {nm} (cr)",
                        min_value=0,
                        max_value=2000,
                        value=max(0, int(default_refunds.get(nm, 1))),
                        step=1,
                        key=f"repair_refund_{active_team}_{slugify_league_name(nm)}",
                    )
                )

    budget_info = compute_repair_budget(
        base_credits=base_credits,
        cut_players=selected_cuts,
        manual_refunds=manual_refunds,
        default_refunds=default_refunds,
        manual_remaining_credits=manual_total_val,
    )

    tot_budget = int(budget_info["total_budget"])
    tot_sub = (
        "Override manuale attivo"
        if budget_info["override_active"]
        else f"{budget_info['base_credits']} base + {budget_info['total_refunds']} tagli"
    )
    render_oled_kpi_grid(
        [
            {"label": "Crediti Base", "value": f"{budget_info['base_credits']} cr", "sub": "Residui attuali"},
            {"label": "Recuperati Tagli", "value": f"+{budget_info['total_refunds']} cr", "sub": f"{budget_info['n_cuts']} tagli"},
            {"label": "Budget Totale Asta", "value": f"{tot_budget} cr", "sub": tot_sub},
            {"label": "Slot da Coprire", "value": str(budget_info["n_cuts"]), "sub": f"{len(teams_available)} squadre"},
        ],
        cols=4,
    )

    with st.expander("Consigliati da svincolare", expanded=False):
        cuts_df = recommend_cuts(team_name=active_team, master_df=master_df, rosters_dict=roster_data, refund_rule="qta_100")
        if cuts_df.empty:
            st.caption("Nessun consiglio disponibile.")
        else:
            st.dataframe(
                cuts_df[["R", "Nome", "infermeria_badge", "Overall", "crediti_recupero", "cut_score", "verdetto"]].rename(
                    columns={"infermeria_badge": "Inf.", "crediti_recupero": "Rec.", "cut_score": "Score", "verdetto": "Verdetto"}
                ),
                hide_index=True,
                width="stretch",
            )

    # ── Target Svincolati & Acquisto Live ──────────────────────────────────
    st.markdown('<div class="q-home-section-title">Target Svincolati & Acquisto Live</div>', unsafe_allow_html=True)
    free_agents = get_free_agents(master_df, rosters_dict=roster_data)
    repair_prices = compute_repair_prices(
        free_agents_df=free_agents,
        my_budget_totale=float(tot_budget),
        avg_league_budget=float(avg_league_budget),
        n_teams=max(1, len(teams_available)),
        slots_per_team_avg=max(2.0, float(budget_info["n_cuts"]) if budget_info["n_cuts"] > 0 else 3.0),
        exclude_injured_targets=True,
    )

    f1, f2 = st.columns([1.0, 2.2])
    with f1:
        fa_role = st.selectbox("Filtra ruolo", options=["Tutti", *ROLE_ORDER], index=0, key="repair_fa_role_v5")
    with f2:
        fa_q = st.text_input("Cerca svincolato", placeholder="Nome o squadra...", key="repair_fa_search_v5")

    fa_view = repair_prices.copy()
    if fa_role != "Tutti":
        fa_view = fa_view[fa_view["R"] == fa_role]
    if fa_q.strip():
        ql = fa_q.strip().lower()
        fa_view = fa_view[
            fa_view["Nome"].astype(str).str.lower().str.contains(ql, regex=False)
            | fa_view["Squadra"].astype(str).str.lower().str.contains(ql, regex=False)
        ]
    fa_view = fa_view.sort_values(by=["max_bid_riparazione", "Overall"], ascending=[False, False]).reset_index(drop=True)

    if fa_view.empty:
        render_empty_state("", "Nessuno svincolato trovato", "Modifica i filtri di ricerca.")
        return

    rows_html = []
    for rec in fa_view.head(15).to_dict(orient="records"):
        rows_html.append(
            build_scout_player_row_html(
                nome=str(rec.get("Nome", "")),
                ruolo=str(rec.get("R", "")),
                squadra=str(rec.get("Squadra", "")),
                stat1_label="EQUO",
                stat1_val=f"{int(rec.get('prezzo_equo_riparazione', 0))} cr",
                stat2_label="MAX BID",
                stat2_val=f"{int(rec.get('max_bid_riparazione', 0))} cr",
                main_val=f"{float(rec.get('Overall', 0.0) or 0.0):.1f}",
                main_label="OVERALL",
            )
        )
    render_scout_player_list(rows_html)

    st.divider()
    buy_opts = fa_view["Nome"].astype(str).tolist()
    a1, a2, a3, a4 = st.columns([2.2, 1.0, 1.3, 1.0], vertical_alignment="bottom")
    with a1:
        buy_name = st.selectbox("Acquista svincolato", options=buy_opts, key="repair_buy_player_select")
    with a2:
        buy_price = int(
            st.number_input(
                "Prezzo (cr)",
                min_value=1,
                max_value=max(1, tot_budget) if tot_budget > 0 else 1,
                value=1,
                step=1,
                key="repair_buy_price",
            )
        )
    with a3:
        if st.button("✅ Conferma Acquisto (salva)", key="repair_buy_btn", type="primary", width="stretch", disabled=tot_budget < buy_price):
            stack = list(st.session_state.get(undo_key, []))
            stack.append(copy.deepcopy(roster_data))
            st.session_state[undo_key] = stack

            upd_r = copy.deepcopy(roster_data)
            target_row = fa_view[fa_view["Nome"].astype(str) == buy_name].iloc[0]
            upd_r.setdefault("rose", {}).setdefault(active_team, []).append(
                {
                    "nome": str(target_row["Nome"]),
                    "costo": buy_price,
                    "id_fantacalcio": int(target_row.get("Id", 0) or 0),
                    "ruolo": str(target_row.get("R", "")),
                    "squadra_serie_a": str(target_row.get("Squadra", "")),
                }
            )
            upd_r.setdefault("crediti_residui", {})[active_team] = max(0, tot_budget - buy_price)
            if selected_cuts:
                cut_low = {c.strip().lower() for c in selected_cuts}
                upd_r["rose"][active_team] = [
                    p for p in upd_r["rose"][active_team]
                    if str(p.get("nome", "")).strip().lower() not in cut_low
                ]
            if is_demo_mode:
                st.session_state["demo_roster_override"] = upd_r
            elif roster_path is not None:
                save_rosters_with_backup(upd_r, target_path=roster_path)
                if on_rosters_changed is not None:
                    on_rosters_changed()
            st.toast(f"Acquistato {buy_name} a {buy_price} cr (salvato)!")
            st.rerun()
    with a4:
        undo_stack = list(st.session_state.get(undo_key, []))
        if st.button("↩️ Annulla", key="repair_undo_btn", width="stretch", disabled=not undo_stack):
            prev = undo_stack.pop()
            st.session_state[undo_key] = undo_stack
            if is_demo_mode:
                st.session_state["demo_roster_override"] = prev
            elif roster_path is not None:
                save_rosters_with_backup(prev, target_path=roster_path)
                if on_rosters_changed is not None:
                    on_rosters_changed()
            st.toast("Ultima operazione annullata.")
            st.rerun()

    if selected_cuts:
        if st.button("Applica solo tagli selezionati", key="repair_apply_cuts_btn", width="stretch"):
            stack = list(st.session_state.get(undo_key, []))
            stack.append(copy.deepcopy(roster_data))
            st.session_state[undo_key] = stack

            upd_r = copy.deepcopy(roster_data)
            cut_low = {c.strip().lower() for c in selected_cuts}
            upd_r["rose"][active_team] = [
                p for p in upd_r.get("rose", {}).get(active_team, [])
                if str(p.get("nome", "")).strip().lower() not in cut_low
            ]
            upd_r.setdefault("crediti_residui", {})[active_team] = tot_budget
            if is_demo_mode:
                st.session_state["demo_roster_override"] = upd_r
            elif roster_path is not None:
                save_rosters_with_backup(upd_r, target_path=roster_path)
                if on_rosters_changed is not None:
                    on_rosters_changed()
            st.toast(f"Applicati {len(selected_cuts)} tagli (crediti aggiornati a {tot_budget} cr).")
            st.rerun()


def render_tab_repair(
    master_df: pd.DataFrame,
    roster_data: dict[str, Any],
    active_team: str,
    is_demo_mode: bool = False,
    calendario_path: Path | str = DEFAULT_CALENDARIO_PATH,
    roster_path: Path | None = None,
    on_rosters_changed: Callable[[], None] | None = None,
    league_slug: str | None = None,
) -> None:
    """Router netto `Asta Live`: apre `Asta da 0` se squadra vuota/sessione attiva, altrimenti `Riparazione`."""
    _ = calendario_path
    teams_available = list(roster_data.get("rose", {}).keys())
    if not teams_available:
        st.warning("Nessuna rosa disponibile nella lega attiva.")
        return

    slug = slugify_league_name(
        league_slug or (roster_path.stem if roster_path is not None else str(roster_data.get("nome_lega") or "lega"))
    )
    ss_key = f"demo_scratch_state_{slug}_{active_team}" if is_demo_mode else f"live_scratch_state_{slug}_{active_team}"
    state_path: Path | None = None if is_demo_mode else get_auction_state_path(slug, DATA_ROSTERS_DIR)

    saved_state: dict[str, Any] | None = st.session_state.get(ss_key)
    if saved_state is None and state_path is not None:
        saved_state = load_auction_state(state_path)
        if saved_state is not None:
            st.session_state[ss_key] = saved_state

    n_players = len(extract_team_player_names(roster_data, active_team))
    is_scratch = n_players == 0 or (
        isinstance(saved_state, dict)
        and saved_state.get("mode") == "scratch"
        and not bool(saved_state.get("completed", False))
        and saved_state.get("team_name") == active_team
    )

    if is_scratch:
        opp_names = [t for t in teams_available if t != active_team]
        if saved_state is None or saved_state.get("team_name") != active_team:
            saved_state = create_scratch_auction_state(
                league_slug=slug,
                team_name=active_team,
                initial_budget=int(roster_data.get("budget_asta", 500) or 500),
                n_teams=max(2, len(teams_available)),
                opponent_names=opp_names,
            )
        else:
            saved_state = ensure_opponents_initialized(saved_state, opponent_names=opp_names)
        st.session_state[ss_key] = saved_state
        _render_scratch_auction_view(
            master_df=master_df,
            roster_data=roster_data,
            active_team=active_team,
            league_slug=slug,
            state=saved_state,
            ss_key=ss_key,
            state_path=state_path,
            roster_path=roster_path,
            is_demo_mode=is_demo_mode,
            on_rosters_changed=on_rosters_changed,
        )
    else:
        _render_repair_auction_view(
            master_df=master_df,
            roster_data=roster_data,
            active_team=active_team,
            teams_available=teams_available,
            league_slug=slug,
            roster_path=roster_path,
            is_demo_mode=is_demo_mode,
            on_rosters_changed=on_rosters_changed,
        )
