"""Tab 4 — Analizzatore Scambi a Lungo Termine, Controproposte e Simulatore Manuale."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Callable, Literal

import pandas as pd
import streamlit as st

from app.ui_theme import (
    ROLE_PILL_LABELS,
    build_team_needs_strip_html,
    build_trade_proposal_card_html,
    render_btn_spacer,
    render_empty_state,
    render_kpi_row,
)
from engine.injuries import STATO_DISPONIBILE, format_injury_badge
from engine.lineup_optimizer import extract_team_player_names
from engine.matchup import DEFAULT_CALENDARIO_PATH
from engine.metrics import ROLE_ORDER
from engine.roster_importer import (
    apply_trade_to_rosters,
    get_team_untouchables,
    save_rosters_with_backup,
    set_team_untouchables,
    slugify_league_name,
)
from engine.trade_engine import (
    DEFAULT_MAX_ANCHOR_GAP,
    compute_team_remaining_credits,
    evaluate_trade,
    find_acceptable_trades,
    get_structural_best_xi,
    suggest_counter_offers,
)
from engine.trade_finder import find_win_win_trades

TRADES_VIEW_AUTO: str = "🔍 Scova Scambi (Auto)"
TRADES_VIEW_MANUAL: str = "⚖️ Simula Scambio Manuale"


def _open_proposal_in_simulator(
    opponent: str,
    give_names: list[str],
    receive_names: list[str],
) -> None:
    """Imposta il prefill pendente e passa alla vista del simulatore manuale."""
    st.session_state["pending_trades_main_subview"] = TRADES_VIEW_MANUAL
    st.session_state["pending_manual_trade_prefill"] = {
        "opp": str(opponent),
        "out": [str(n) for n in give_names],
        "in": [str(n) for n in receive_names],
    }


def _render_auto_trade_finder(
    master_df: pd.DataFrame,
    roster_data: dict[str, Any],
    active_team: str,
    opponents: list[str],
    excluded_out_players: list[str],
) -> None:
    """Renderizza la sotto-vista OLED `🔍 Scova Scambi (Auto)`."""
    if not opponents:
        render_empty_state(
            "🔍",
            "Servono almeno 2 squadre nella lega",
            "Aggiungi almeno una squadra avversaria per attivare lo scanner automatico di scambi win-win.",
        )
        return

    # Barra filtri compatta
    f1, f2 = st.columns([1.25, 1.35])
    with f1:
        type_choice = st.pills(
            "Tipo",
            options=["Tutti", "2 vs 2 Incrociato", "1 vs 1"],
            default="Tutti",
            selection_mode="single",
            key="trade_finder_type_pill",
        )
    with f2:
        role_choice = st.pills(
            "Rinforza reparto",
            options=["Qualsiasi", "P", "D", "C", "A"],
            default="Qualsiasi",
            selection_mode="single",
            key="trade_finder_role_pill",
        )

    f3, f4 = st.columns([1.4, 1.2], vertical_alignment="center")
    with f3:
        opp_choice = st.selectbox(
            "Avversario",
            options=["Tutte le squadre", *opponents],
            index=0,
            key="trade_finder_opp_select",
        )
    with f4:
        render_btn_spacer()
        only_ww = st.toggle(
            "Solo veri Win-Win (entrambi salgono)",
            value=False,
            key="trade_finder_only_winwin",
        )

    mode_map = {"Tutti": "all", "2 vs 2 Incrociato": "2v2", "1 vs 1": "1v1"}
    trade_mode = mode_map.get(str(type_choice or "Tutti"), "all")
    target_role = None if (not role_choice or str(role_choice) == "Qualsiasi") else str(role_choice)
    opp_filter = None if (not opp_choice or str(opp_choice) == "Tutte le squadre") else str(opp_choice)

    result = find_win_win_trades(
        rosters=roster_data,
        my_team=active_team,
        master_df=master_df,
        trade_mode=trade_mode,
        target_role=target_role,
        opponent_filter=opp_filter,
        only_win_win=bool(only_ww),
        top_n=12,
        excluded_out_players=excluded_out_players or None,
    )

    st.markdown("#### Mappa Reparti Tua Rosa")
    st.markdown(build_team_needs_strip_html(result.get("my_needs", {})), unsafe_allow_html=True)

    proposals = result.get("proposals", [])
    scanned = int(result.get("scanned_opponents", 0) or 0)
    if not proposals:
        render_empty_state(
            "⚖️",
            "Nessuna proposta trovata con questi filtri",
            "Prova a disattivare 'Solo veri Win-Win', selezionare 'Qualsiasi' reparto o ampliare la ricerca a tutte le squadre.",
        )
        return

    st.caption(
        f"Trovate **{len(proposals)}** proposte (scansionate **{scanned}** squadre avversarie"
        + (f", esclusi {len(excluded_out_players)} intoccabili)." if excluded_out_players else ").")
    )

    for idx, prop in enumerate(proposals, 1):
        st.markdown(
            build_trade_proposal_card_html(prop, active_team=active_team),
            unsafe_allow_html=True,
        )
        act_col, wa_col = st.columns([1.35, 2.25])
        with act_col:
            st.button(
                "⚖️ Apri nel Simulatore",
                key=f"tf_open_sim_{idx}",
                type="primary",
                width="stretch",
                on_click=_open_proposal_in_simulator,
                args=(
                    str(prop["opponent"]),
                    list(prop["give_names"]),
                    list(prop["receive_names"]),
                ),
            )
        with wa_col:
            with st.expander("💬 Messaggio pronto per WhatsApp", expanded=False):
                st.code(str(prop.get("whatsapp_pitch", "")), language=None, wrap_lines=True)


def _player_label_with_badge(player: dict[str, Any]) -> str:
    base = f"{player['nome']} ({player['ruolo']})"
    stato = str(player.get("stato_infermeria", STATO_DISPONIBILE))
    if stato != STATO_DISPONIBILE:
        badge = str(player.get("infermeria_badge") or format_injury_badge(stato, player.get("giornate_stop", 0)))
        return f"{base} {badge}"
    return base


def _format_credit_tag(credit_delta: int) -> str:
    if credit_delta < 0:
        return f" + {-credit_delta} cr"
    if credit_delta > 0:
        return f" (ricevi +{credit_delta} cr)"
    return ""


def _render_trade_comparison_box(
    ceduti: list[dict[str, Any]],
    ricevuti: list[dict[str, Any]],
    active_team: str,
    avversario: str,
    credit_delta: int = 0,
) -> None:
    def _render_side(players: list[dict[str, Any]], cash_amt: int) -> str:
        lines: list[str] = []
        for p in players:
            role_pill = ROLE_PILL_LABELS.get(str(p.get("ruolo", "")), str(p.get("ruolo", "")))
            nm = html.escape(str(p.get("nome", "")))
            xfm = float(p.get("xFM", 0.0) or 0.0)
            fm = float(p.get("FM", 0.0) or 0.0)
            ov = float(p.get("Overall", 0.0) or 0.0)
            pv_g = html.escape(str(p.get("PV/G") or f"{int(p.get('PV', 0) or 0)}/{int(p.get('giornate_giocate', 1) or 1)}"))
            tit_pct = float(p.get("titolarita_pct", 0.0) or 0.0)
            gf = int(p.get("Gf", 0) or 0)
            ass = int(p.get("Ass", 0) or 0)
            amm = int(p.get("Amm", 0) or 0)
            esp = int(p.get("Esp", 0) or 0)
            gs = int(p.get("Gs", 0) or 0)
            sos = float(p.get("sos_mult_6g", 1.0) or 1.0)
            bonus_txt = (
                f"GS {gs} · 🟨{amm} 🟥{esp}"
                if str(p.get("ruolo", "")).upper() == "P"
                else f"⚽{gf} 👟{ass} 🟨{amm} 🟥{esp}"
            )
            stato = str(p.get("stato_infermeria", STATO_DISPONIBILE))
            badge = (
                f" {html.escape(str(p.get('infermeria_badge') or format_injury_badge(stato, p.get('giornate_stop', 0))))}"
                if stato != STATO_DISPONIBILE
                else ""
            )
            lines.append(
                f'<div class="q-trade-player-row">'
                f'<div class="q-trade-player">{html.escape(role_pill)} {nm}{badge}</div>'
                f'<div class="q-trade-player-meta">'
                f'xFM {xfm:.2f} · FM {fm:.2f} · PV {pv_g} · Tit {tit_pct:.0f}% · {bonus_txt} · OV {ov:.1f}'
                f'</div>'
                f'</div>'
            )
        if cash_amt > 0:
            lines.append(
                f'<div class="q-trade-cash">💰 +{cash_amt} cr conguaglio</div>'
            )
        return "".join(lines)

    cash_out = -credit_delta if credit_delta < 0 else 0
    cash_in = credit_delta if credit_delta > 0 else 0

    st.markdown(
        f"""
<div class="q-trade-box">
  <div>
    <div class="q-trade-side-label" style="color:#FB7185;">Cedi ({html.escape(active_team)})</div>
    {_render_side(ceduti, cash_out)}
  </div>
  <div style="font-size:1.25rem; color:#94A3B8; font-weight:700;">⇄</div>
  <div>
    <div class="q-trade-side-label" style="color:#34D399;">Ricevi ({html.escape(avversario)})</div>
    {_render_side(ricevuti, cash_in)}
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )


def _format_trade_lineup_compare(
    label: str,
    before: dict[str, Any],
    after: dict[str, Any],
) -> None:
    xi_b = float(before.get("xi_score", before.get("V_reale", 0.0)))
    xi_a = float(after.get("xi_score", after.get("V_reale", 0.0)))
    st.markdown(
        f"**{label}** (`{before['modulo']}` → `{after['modulo']}` | "
        f"Best-11: `{xi_b:.2f}` → **`{xi_a:.2f}`**)"
    )

    def _clean_tit_df(snap: dict[str, Any]) -> pd.DataFrame:
        df = pd.DataFrame(snap.get("titolari", []))
        if df.empty:
            return df
        if "ruolo" in df.columns:
            df["ruolo"] = df["ruolo"].astype(str).map(lambda r: ROLE_PILL_LABELS.get(r, r))
        cols = [
            c
            for c in ("ruolo", "nome", "xFM", "FM", "PV/G", "Tit%", "Gol", "Ass", "Amm", "Esp", "Gs", "sos_mult_6g", "Overall")
            if c in df.columns
        ]
        return df[cols].rename(
            columns={
                "ruolo": "Ruolo",
                "nome": "Giocatore",
                "xFM": "xFM",
                "FM": "FM",
                "PV/G": "PV/G",
                "Tit%": "Tit%",
                "Gol": "Gol",
                "Ass": "Ass",
                "Amm": "Amm",
                "Esp": "Esp",
                "Gs": "Gs",
                "sos_mult_6g": "SoS 6G",
                "Overall": "Overall",
            }
        )

    c1, c2 = st.columns(2)
    with c1:
        st.caption("Prima")
        st.dataframe(_clean_tit_df(before), hide_index=True, height=250, width="stretch")
    with c2:
        st.caption("Dopo")
        st.dataframe(_clean_tit_df(after), hide_index=True, height=250, width="stretch")


def _render_trade_card_body(
    tr: dict[str, Any],
    active_team: str,
) -> None:
    """Renderizza il corpo completo di una card scambio (pacchetto, KPI, campetto diff, motivazione)."""
    c_delta = int(tr.get("credit_delta", 0) or 0)
    _render_trade_comparison_box(
        ceduti=tr["ceduti"],
        ricevuti=tr["ricevuti"],
        active_team=active_team,
        avversario=tr["avversario"],
        credit_delta=c_delta,
    )

    d_xi_u = float(tr.get("delta_xi_user", tr.get("Delta_V_reale_utente", 0.0)))
    d_xi_o = float(tr.get("delta_xi_opp", tr.get("Delta_V_reale_avversario", 0.0)))
    sos_e = float(tr.get("sos_edge", 0.0))
    acc = float(tr.get("Indice_Accettabilita", 0.0))
    perc_pct = float(tr.get("Delta_V_percepito_pct", 0.0))
    slot_d = float(tr.get("slot_value_delta", 0.0))

    render_kpi_row(
        [
            {
                "label": "Δ Best-11 (Tu)",
                "value": f"{d_xi_u:+.2f} pt/g",
                "delta": f"ΔV rosa {tr['Delta_V_reale_utente']:+.2f}",
                "accent": "emerald" if d_xi_u > 0 else "rose",
            },
            {
                "label": "Δ Best-11 (Avv.)",
                "value": f"{d_xi_o:+.2f} pt/g",
                "delta": "Rinforza reparto carente" if tr.get("opp_weak_dept_upgrade") else f"ΔV rosa {tr['Delta_V_reale_avversario']:+.2f}",
                "accent": "cyan" if d_xi_o >= 0 else "amber",
            },
            {
                "label": "SoS 6G (Edge)",
                "value": f"{sos_e:+.3f}",
                "delta": f"Slot Δ {slot_d:+.1f} · Gap OV {float(tr.get('anchor_gap', 0.0)):.1f}",
                "accent": "emerald" if sos_e > 0.003 else ("rose" if sos_e < -0.003 else "slate"),
            },
            {
                "label": "Accettabilità",
                "value": f"{acc:.1f} / 100",
                "delta": f"Equità perc. {perc_pct:+.1f}%",
                "accent": "emerald" if acc >= 68 else "amber",
            },
        ]
    )

    xi_in = tr.get("xi_in_user") or []
    xi_out = tr.get("xi_out_user") or []
    diff_bits: list[str] = []
    if xi_in:
        diff_bits.append(f"🟢 **Entra nel tuo Best-11**: {', '.join(xi_in)}")
    if xi_out:
        diff_bits.append(f"🔴 **Esce dal tuo Best-11**: {', '.join(xi_out)}")
    if diff_bits:
        st.markdown(" &nbsp;|&nbsp; ".join(diff_bits))
    if tr.get("rationale"):
        st.caption(f"💡 {tr['rationale']}")

    with st.expander("📋 Confronto 11 Titolari Prima / Dopo", expanded=False):
        col_u, col_o = st.columns(2)
        with col_u:
            _format_trade_lineup_compare(
                active_team, tr["titolari_utente_prima"], tr["titolari_utente_dopo"]
            )
        with col_o:
            _format_trade_lineup_compare(
                tr["avversario"], tr["titolari_avversario_prima"], tr["titolari_avversario_dopo"]
            )


def _render_apply_trade_flow(
    trade_id: str,
    roster_data: dict[str, Any],
    team_a: str,
    players_from_a: list[str],
    team_b: str,
    players_from_b: list[str],
    credit_delta: int,
    roster_path: Path | str | None,
    is_demo_mode: bool,
    on_rosters_changed: Callable[[], None] | None,
    demo_untouch_key: str,
    widget_untouch_key: str,
) -> None:
    """Flusso esplicito a 2 clic anti-errore per applicare uno scambio alle rose."""
    confirm_state_key = "pending_trade_apply_id"
    pending_id = st.session_state.get(confirm_state_key)
    credits_a_to_b = -int(credit_delta)  # trade_engine: <0 utente paga | apply_trade: >0 team_a versa a team_b

    st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
    if pending_id != trade_id:
        if st.button(
            "🤝 Conferma e Applica alle Rose",
            key=f"trade_arm_apply_{trade_id}",
            width="stretch",
        ):
            st.session_state[confirm_state_key] = trade_id
            st.rerun()
        return

    cur_a = compute_team_remaining_credits(roster_data, team_a)
    cur_b = compute_team_remaining_credits(roster_data, team_b)
    new_a = cur_a - credits_a_to_b
    new_b = cur_b + credits_a_to_b

    if credits_a_to_b > 0:
        credit_line = (
            f"💰 **Conguaglio crediti**: `{team_a}` versa **`{credits_a_to_b} cr`** a `{team_b}` "
            f"(`{team_a}`: {cur_a} → **{new_a} cr** · `{team_b}`: {cur_b} → **{new_b} cr**)"
        )
    elif credits_a_to_b < 0:
        amt = -credits_a_to_b
        credit_line = (
            f"💰 **Conguaglio crediti**: `{team_b}` versa **`{amt} cr`** a `{team_a}` "
            f"(`{team_a}`: {cur_a} → **{new_a} cr** · `{team_b}`: {cur_b} → **{new_b} cr**)"
        )
    else:
        credit_line = "💰 **Conguaglio crediti**: nessun trasferimento crediti."

    dest_note = (
        "🧪 **Demo Mode**: la modifica aggiorna solo la sessione corrente (`demo_roster_override`), senza scrivere su disco."
        if is_demo_mode
        else f"💾 **Live Mode**: la modifica verrà salvata su `{Path(roster_path).name if roster_path else 'file lega'}` con backup `.bak` automatico."
    )

    with st.container(border=True):
        st.warning(
            "**Conferma definitiva scambio** — Verifica con attenzione prima di applicare:\n\n"
            f"- 🔴 **Esce da `{team_a}` → `{team_b}`**: {', '.join(players_from_a)}\n"
            f"- 🟢 **Esce da `{team_b}` → `{team_a}`**: {', '.join(players_from_b)}\n"
            f"- {credit_line}\n\n"
            f"{dest_note}"
        )
        c_ok, c_cancel = st.columns([1.4, 1.0])
        with c_ok:
            if st.button(
                "✅ Conferma Definitiva Scambio",
                type="primary",
                key=f"trade_commit_apply_{trade_id}",
                width="stretch",
            ):
                try:
                    updated_rosters = apply_trade_to_rosters(
                        rosters_data=roster_data,
                        team_a=team_a,
                        players_from_a=players_from_a,
                        team_b=team_b,
                        players_from_b=players_from_b,
                        credits_a_to_b=credits_a_to_b,
                    )
                except ValueError as exc:
                    st.error(f"Impossibile applicare lo scambio: {exc}")
                    return

                if is_demo_mode:
                    st.session_state["demo_roster_override"] = updated_rosters
                    if demo_untouch_key in st.session_state:
                        ceded_low = {nm.strip().lower() for nm in players_from_a}
                        st.session_state[demo_untouch_key] = [
                            nm
                            for nm in st.session_state[demo_untouch_key]
                            if str(nm).strip().lower() not in ceded_low
                        ]
                    toast_msg = (
                        f"🧪 Scambio applicato in Demo Mode: "
                        f"{', '.join(players_from_a)} ⇄ {', '.join(players_from_b)}!"
                    )
                else:
                    if roster_path is None:
                        st.error("Percorso file lega non disponibile per il salvataggio.")
                        return
                    _, bak_path = save_rosters_with_backup(updated_rosters, target_path=roster_path)
                    if on_rosters_changed is not None:
                        on_rosters_changed()
                    bak_suffix = f" (backup: {bak_path.name})" if bak_path is not None else ""
                    toast_msg = (
                        f"✅ Scambio salvato in {Path(roster_path).name}{bak_suffix}: "
                        f"{', '.join(players_from_a)} ⇄ {', '.join(players_from_b)}!"
                    )

                st.session_state.pop(widget_untouch_key, None)
                st.session_state.pop(confirm_state_key, None)
                st.session_state.pop(f"trade_results_{team_a}", None)
                st.session_state.pop(f"counter_offers_{team_a}", None)
                st.session_state.pop(f"manual_trade_sim_{team_a}", None)
                st.session_state.pop("manual_trade_out", None)
                st.session_state.pop("manual_trade_in", None)
                st.session_state["pending_league_toast"] = toast_msg
                st.rerun()
        with c_cancel:
            if st.button(
                "❌ Annulla",
                key=f"trade_cancel_apply_{trade_id}",
                width="stretch",
            ):
                st.session_state.pop(confirm_state_key, None)
                st.rerun()


def render_tab_trades(
    master_df: pd.DataFrame,
    roster_data: dict[str, Any],
    active_team: str,
    modificatore_difesa: bool,
    calendario_path: Path | str = DEFAULT_CALENDARIO_PATH,
    roster_path: Path | str | None = None,
    is_demo_mode: bool = False,
    on_rosters_changed: Callable[[], None] | None = None,
) -> None:
    """Renderizza la Tab 4: Baseline XI strutturale, Intoccabili, Scambi Automatici, Controproposte e Simulatore."""
    st.subheader(f"🔄 Analizzatore Scambi a Lungo Termine — {active_team}")

    opponents = [sq for sq in roster_data.get("rose", {}).keys() if sq != active_team]
    if not opponents:
        render_empty_state(
            "🔄",
            "Nessuna squadra avversaria disponibile",
            "Aggiungi almeno un'altra squadra nella lega attiva per analizzare proposte di scambio.",
        )
        return

    # Switch OLED sottolineato a 2 viste (pop pending BEFORE widget instantiation)
    pending_subview = st.session_state.pop("pending_trades_main_subview", None)
    if pending_subview in (TRADES_VIEW_AUTO, TRADES_VIEW_MANUAL):
        st.session_state["trades_main_subview"] = pending_subview

    selected_trades_view = st.radio(
        "Sezione Scambi",
        options=[TRADES_VIEW_AUTO, TRADES_VIEW_MANUAL],
        index=1,
        horizontal=True,
        label_visibility="collapsed",
        key="trades_main_subview",
    )

    # Preparazione dati Intoccabili condivisi tra Scanner Auto e Simulatore
    role_lookup_global = dict(zip(master_df["Nome"].astype(str), master_df["R"].astype(str)))
    ov_lookup_global = dict(
        zip(
            master_df["Nome"].astype(str),
            pd.to_numeric(master_df["Overall"], errors="coerce").fillna(60.0),
        )
    )
    user_roster_sorted = sorted(
        extract_team_player_names(roster_data, active_team),
        key=lambda nm: (-float(ov_lookup_global.get(nm, 0.0)), nm.lower()),
    )
    league_slug = slugify_league_name(
        str(roster_data.get("nome_lega") or roster_data.get("league_name") or (Path(roster_path).stem if roster_path else "lega"))
    )
    team_slug = slugify_league_name(active_team)
    demo_untouch_key = f"demo_intoccabili_{league_slug}_{team_slug}"
    widget_untouch_key = f"trade_untouchables_{league_slug}_{team_slug}"

    if is_demo_mode:
        saved_untouch = list(st.session_state.get(demo_untouch_key, []))
    else:
        saved_untouch = get_team_untouchables(roster_data, active_team)
    saved_untouch = [nm for nm in saved_untouch if nm in user_roster_sorted]

    if selected_trades_view == TRADES_VIEW_AUTO:
        _render_auto_trade_finder(
            master_df=master_df,
            roster_data=roster_data,
            active_team=active_team,
            opponents=opponents,
            excluded_out_players=saved_untouch,
        )
        return

    # ------------------------------------------------------------------
    # Vista B — Simulatore Manuale (con prefill da Scova Scambi)
    # ------------------------------------------------------------------
    user_rem_credits = compute_team_remaining_credits(roster_data, active_team)
    manual_sim_key = f"manual_trade_sim_{active_team}"
    prefill = st.session_state.pop("pending_manual_trade_prefill", None)
    prefill_notice: str | None = None
    if isinstance(prefill, dict):
        pf_opp = str(prefill.get("opp", ""))
        if pf_opp in opponents:
            pf_user_set = set(extract_team_player_names(roster_data, active_team))
            pf_opp_set = set(extract_team_player_names(roster_data, pf_opp))
            pf_out = [nm for nm in prefill.get("out", []) if nm in pf_user_set][:2]
            pf_in = [nm for nm in prefill.get("in", []) if nm in pf_opp_set][:2]
            st.session_state["manual_trade_opp"] = pf_opp
            st.session_state["manual_trade_out"] = pf_out
            st.session_state["manual_trade_in"] = pf_in
            st.session_state[f"manual_trade_credit_delta_{active_team}_{pf_opp}"] = 0
            if pf_out and pf_in:
                pf_sim = evaluate_trade(
                    listone_df=master_df,
                    roster_data=roster_data,
                    squadra_utente=active_team,
                    avversario=pf_opp,
                    ceduti_names=pf_out,
                    ricevuti_names=pf_in,
                    modificatore_difesa=modificatore_difesa,
                    credit_delta=0,
                    calendario_path=calendario_path,
                )
                pf_sig = (active_team, pf_opp, tuple(pf_out), tuple(pf_in), 0)
                st.session_state[manual_sim_key] = (pf_sig, pf_sim)
                prefill_notice = (
                    f"Proposta precaricata da Scova Scambi: **{', '.join(pf_out)}** "
                    f"⇄ **{', '.join(pf_in)}** ({pf_opp})."
                )

    st.markdown("### 🧪 Simula Scambio Manuale")
    if prefill_notice:
        st.info(prefill_notice)

    ms1, ms2 = st.columns([1.4, 1.6])
    with ms1:
        manual_opp = st.selectbox(
            "Seleziona squadra avversaria per la simulazione",
            options=opponents,
            index=0,
            key="manual_trade_opp",
        )
    opp_rem_credits = compute_team_remaining_credits(roster_data, manual_opp)
    with ms2:
        min_cr_slider = -max(0, user_rem_credits)
        max_cr_slider = max(0, opp_rem_credits)
        if min_cr_slider < max_cr_slider:
            manual_credit_delta = st.slider(
                f"Conguaglio crediti (negativo = paghi tu [max {user_rem_credits}], positivo = ricevi [max {opp_rem_credits}])",
                min_value=int(min_cr_slider),
                max_value=int(max_cr_slider),
                value=0,
                step=1,
                key=f"manual_trade_credit_delta_{active_team}_{manual_opp}",
            )
        else:
            manual_credit_delta = 0
            st.caption("Nessun credito residuo disponibile per conguagli tra queste due squadre.")

    user_players = extract_team_player_names(roster_data, active_team)
    opp_players = extract_team_player_names(roster_data, manual_opp)

    role_lookup = dict(zip(master_df["Nome"].astype(str), master_df["R"].astype(str)))
    badge_lookup: dict[str, str] = {}
    if "stato_infermeria" in master_df.columns:
        stops_s = master_df["giornate_stop"] if "giornate_stop" in master_df.columns else [0] * len(master_df)
        for nm_k, st_k, sp_k in zip(master_df["Nome"].astype(str), master_df["stato_infermeria"], stops_s):
            if str(st_k) != STATO_DISPONIBILE:
                badge_lookup[nm_k] = format_injury_badge(st_k, sp_k)

    def _fmt_player(nm: str) -> str:
        badge = badge_lookup.get(nm, "")
        suffix = f" {badge}" if badge else ""
        return f"[{role_lookup.get(nm, '?')}] {nm}{suffix}"

    m1, m2 = st.columns(2)
    with m1:
        ceduti_sel = st.multiselect(
            f"Giocatori da cedere ({active_team}, max 2)",
            options=user_players,
            format_func=_fmt_player,
            max_selections=2,
            key="manual_trade_out",
        )
    with m2:
        ricevuti_sel = st.multiselect(
            f"Giocatori da ricevere ({manual_opp}, max 2)",
            options=opp_players,
            format_func=_fmt_player,
            max_selections=2,
            key="manual_trade_in",
        )

    manual_signature = (
        active_team,
        manual_opp,
        tuple(ceduti_sel),
        tuple(ricevuti_sel),
        int(manual_credit_delta),
    )

    if st.button("Valuta Scambio Manuale", type="primary", key="eval_manual_trade_btn"):
        sim = evaluate_trade(
            listone_df=master_df,
            roster_data=roster_data,
            squadra_utente=active_team,
            avversario=manual_opp,
            ceduti_names=ceduti_sel,
            ricevuti_names=ricevuti_sel,
            modificatore_difesa=modificatore_difesa,
            credit_delta=int(manual_credit_delta),
            calendario_path=calendario_path,
        )
        st.session_state[manual_sim_key] = (manual_signature, sim)
        if st.session_state.get("pending_trade_apply_id") == "manual":
            st.session_state.pop("pending_trade_apply_id", None)

    stored_manual = st.session_state.get(manual_sim_key)
    if stored_manual is not None:
        stored_sig, sim = stored_manual
        if stored_sig == manual_signature:
            if not sim["valido"]:
                st.error(sim["errore"])
            else:
                if not sim.get("anchor_gap_ok", True):
                    st.warning(
                        f"⚠️ **Protezione Top Player**: gap Overall tra i migliori giocatori del pacchetto = "
                        f"`{sim['anchor_gap']:.1f}` (> `{DEFAULT_MAX_ANCHOR_GAP:.1f}`). Proposta difficilmente accettabile."
                    )
                _render_trade_card_body(sim, active_team=active_team)
                _render_apply_trade_flow(
                    trade_id="manual",
                    roster_data=roster_data,
                    team_a=active_team,
                    players_from_a=[str(p["nome"]) for p in sim["ceduti"]],
                    team_b=str(sim["avversario"]),
                    players_from_b=[str(p["nome"]) for p in sim["ricevuti"]],
                    credit_delta=int(sim.get("credit_delta", 0) or 0),
                    roster_path=roster_path,
                    is_demo_mode=is_demo_mode,
                    on_rosters_changed=on_rosters_changed,
                    demo_untouch_key=demo_untouch_key,
                    widget_untouch_key=widget_untouch_key,
                )
        elif st.session_state.get("pending_trade_apply_id") == "manual":
            st.session_state.pop("pending_trade_apply_id", None)

    st.divider()

    # ------------------------------------------------------------------
    # Sezione 1 — Baseline Campetto: XI Titolare Strutturale
    # ------------------------------------------------------------------
    st.markdown("### 🏛️ XI Titolare Strutturale (Orizzonte Stagionale)")
    st.caption(
        "Valutato su xFM stagionale, titolarità e calendario prossime 6 giornate — "
        "indipendente da singola partita o stop brevi."
    )

    baseline = get_structural_best_xi(
        listone_df=master_df,
        roster_data=roster_data,
        team_name=active_team,
        modificatore_difesa=modificatore_difesa,
        calendario_path=calendario_path,
    )
    user_rem_credits = int(baseline["crediti_residui"])

    render_kpi_row(
        [
            {
                "label": "Modulo Strutturale",
                "value": str(baseline["modulo"] or "—"),
                "delta": f"Modificatore {'ON' if modificatore_difesa else 'OFF'} (+{baseline['bonus_modificatore']:.2f})",
                "accent": "emerald",
            },
            {
                "label": "Best-11 Strutturale",
                "value": f"{baseline['xi_score']:.2f} pt/g",
                "delta": f"Valore rosa V_reale: {baseline['V_reale']:.2f}",
                "accent": "cyan",
            },
            {
                "label": "SoS Medio 6G",
                "value": f"{baseline['sos_media_6g']:.3f}",
                "delta": "Calendario prossime 6 giornate",
                "accent": "emerald" if baseline["sos_media_6g"] > 1.003 else ("rose" if baseline["sos_media_6g"] < 0.997 else "slate"),
            },
            {
                "label": "Crediti Residui",
                "value": f"{user_rem_credits} cr",
                "delta": "Disponibili per conguagli",
                "accent": "amber",
            },
        ]
    )

    base_df = baseline["titolari_df"].copy()
    if not base_df.empty:
        base_df["Ruolo"] = base_df["Ruolo"].astype(str).map(lambda r: ROLE_PILL_LABELS.get(r, r))
        base_cols = [
            c
            for c in (
                "Giocatore", "Ruolo", "Squadra", "xFM Stagionale", "FM",
                "PV/G", "Tit%", "Gol", "Ass", "Amm", "Esp", "Gs",
                "SoS 6G", "Overall", "Titolarità", "Infermeria",
            )
            if c in base_df.columns
        ]
        st.dataframe(
            base_df[base_cols],
            hide_index=True,
            height=330,
            width="stretch",
            column_config={
                "xFM Stagionale": st.column_config.NumberColumn("xFM Stagionale", format="%.2f"),
                "FM": st.column_config.NumberColumn("FM", format="%.2f"),
                "PV/G": st.column_config.TextColumn("PV"),
                "Tit%": st.column_config.NumberColumn("Tit%", format="%.0f%%"),
                "Gol": st.column_config.NumberColumn("Gol", format="%d"),
                "Ass": st.column_config.NumberColumn("Ass", format="%d"),
                "Amm": st.column_config.NumberColumn("Amm", format="%d"),
                "Esp": st.column_config.NumberColumn("Esp", format="%d"),
                "Gs": st.column_config.NumberColumn("Gs", format="%d"),
                "SoS 6G": st.column_config.NumberColumn("SoS 6G", format="%.3f"),
                "Overall": st.column_config.ProgressColumn("Overall", min_value=40.0, max_value=99.0, format="%.1f"),
            },
        )

    st.divider()

    # ------------------------------------------------------------------
    # Sezione 1B — Giocatori Intoccabili (esclusi dalle uscite)
    # ------------------------------------------------------------------
    u_col_sel, u_col_btn = st.columns([3.2, 1.1])
    with u_col_sel:
        selected_untouchables = st.multiselect(
            "🔒 Giocatori Intoccabili (non proporre in uscita)",
            options=user_roster_sorted,
            default=saved_untouch,
            format_func=lambda nm: f"[{role_lookup_global.get(nm, '?')}] {nm} (OV {float(ov_lookup_global.get(nm, 60.0)):.1f})",
            placeholder="Seleziona i tuoi intoccabili da escludere dagli scambi proposti...",
            key=widget_untouch_key,
        )
    if is_demo_mode:
        st.session_state[demo_untouch_key] = list(selected_untouchables)
    with u_col_btn:
        render_btn_spacer()
        if not is_demo_mode and roster_path is not None:
            if st.button(
                "💾 Salva Intoccabili",
                key=f"save_untouchables_btn_{league_slug}_{team_slug}",
                width="stretch",
            ):
                updated_rosters = set_team_untouchables(roster_data, active_team, selected_untouchables)
                save_rosters_with_backup(updated_rosters, target_path=roster_path)
                if on_rosters_changed is not None:
                    on_rosters_changed()
                st.toast(f"Salvati {len(selected_untouchables)} intoccabili per {active_team}.")
                st.rerun()
        elif is_demo_mode:
            st.caption("🧪 Salvati in sessione (Demo)")

    # ------------------------------------------------------------------
    # Sezione 2 — Modalità: Scambi Automatici vs Suggeritore Controproposte
    # ------------------------------------------------------------------
    mode_auto = "🔍 Migliori Scambi Automatici (1x1 / 2x2)"
    mode_counter = "🤝 Suggeritore Controproposte"
    selected_mode = st.radio(
        "Modalità di ricerca scambi",
        options=[mode_auto, mode_counter],
        index=0,
        horizontal=True,
        key=f"trade_mode_selector_{active_team}",
    )

    if selected_mode == mode_auto:
        c1, c2, c3, c4 = st.columns([0.9, 1.1, 1.2, 1.1])
        with c1:
            trade_mode = st.selectbox(
                "Tipo scambio",
                options=["Entrambi", "1x1", "2x2"],
                index=0,
                key="trade_type_select",
            )
        with c2:
            opp_filter_choice = st.selectbox(
                "Squadra avversaria",
                options=["Tutte", *opponents],
                index=0,
                key="trade_opp_select",
            )
        with c3:
            target_roles_sel = st.multiselect(
                "Reparto target (vuoto = tutti)",
                options=list(ROLE_ORDER),
                default=[],
                key="trade_target_roles",
            )
        with c4:
            min_delta_user = st.slider(
                "ΔV_reale Utente minimo",
                min_value=0.0,
                max_value=2.0,
                value=0.35,
                step=0.05,
                key="trade_min_delta_user",
            )

        c5, c6, c7, c8, c9 = st.columns([0.95, 1.15, 1.15, 1.05, 0.95])
        with c5:
            min_delta_opp = st.slider(
                "ΔV Avv. minimo",
                min_value=-1.0,
                max_value=0.5,
                value=-0.35,
                step=0.05,
                key="trade_min_delta_opp",
            )
        with c6:
            eq_range = st.slider(
                "Equità Percepita %",
                min_value=-25,
                max_value=40,
                value=(-5, 20),
                step=1,
                key="trade_equity_range",
            )
        with c7:
            render_btn_spacer()
            exclude_long_term = st.checkbox(
                "No stop ≥4g",
                value=True,
                help="Escludi giocatori lungodegenti con almeno 4 giornate di stop.",
                key="trade_exclude_long_term",
            )
        with c8:
            render_btn_spacer()
            allow_credits_auto = st.toggle(
                "Con crediti",
                value=False,
                help="Includi conguaglio crediti nelle proposte di scambio.",
                key="trade_allow_credits_auto",
            )
        with c9:
            render_btn_spacer()
            run_clicked = st.button("Analizza Scambi", type="primary", key="run_trades_btn", width="stretch")

        max_credit_auto = 30
        if allow_credits_auto:
            max_credit_auto = int(
                st.slider(
                    "Max conguaglio crediti (± cr)",
                    min_value=5,
                    max_value=max(30, min(150, max(user_rem_credits, 30))),
                    value=min(30, max(5, user_rem_credits)) if user_rem_credits >= 5 else 15,
                    step=5,
                    key="trade_max_credit_auto",
                )
            )

        state_key = f"trade_results_{active_team}"
        if run_clicked:
            trade_types: tuple[Literal["1x1", "2x2"], ...] = (
                ("1x1", "2x2")
                if trade_mode == "Entrambi"
                else (("1x1",) if trade_mode == "1x1" else ("2x2",))
            )
            opp_arg = None if opp_filter_choice == "Tutte" else opp_filter_choice
            with st.spinner("Scansione scambi strutturali in corso..."):
                results = find_acceptable_trades(
                    listone_df=master_df,
                    roster_data=roster_data,
                    squadra_utente=active_team,
                    avversario_filter=opp_arg,
                    modificatore_difesa=modificatore_difesa,
                    trade_types=trade_types,
                    min_delta_user=float(min_delta_user),
                    min_delta_opp=float(min_delta_opp),
                    min_perceived_equity=float(eq_range[0]) / 100.0,
                    max_perceived_equity=float(eq_range[1]) / 100.0,
                    top_n=15,
                    exclude_long_term_injured=exclude_long_term,
                    allow_credits=bool(allow_credits_auto),
                    max_credit_offer=int(max_credit_auto),
                    target_roles=target_roles_sel or None,
                    calendario_path=calendario_path,
                    excluded_out_players=selected_untouchables or None,
                )
            st.session_state[state_key] = results

        trades: list[dict[str, Any]] | None = st.session_state.get(state_key)
        if trades is None:
            render_empty_state(
                "🔍",
                "Pronto per la scansione scambi strutturali",
                "Imposta i filtri (reparto target, avversario, conguaglio crediti) e clicca 'Analizza Scambi'.",
            )
        elif not trades:
            render_empty_state(
                "⚖️",
                "Nessuno scambio trovato con le soglie attuali",
                "Prova ad abilitare il conguaglio crediti, allargare il range di equità percepita o ridurre ΔV_reale Utente minimo.",
            )
        else:
            st.success(f"Trovate **{len(trades)}** proposte strutturali accettabili (protette da Top Player gap ≤ {DEFAULT_MAX_ANCHOR_GAP:.1f}).")
            for idx, tr in enumerate(trades, 1):
                ced_str = " + ".join(_player_label_with_badge(p) for p in tr["ceduti"])
                ric_str = " + ".join(_player_label_with_badge(p) for p in tr["ricevuti"])
                cr_tag = _format_credit_tag(int(tr.get("credit_delta", 0) or 0))
                header = (
                    f"#{idx} [{tr['tipo']}] vs {tr['avversario']} · "
                    f"Δ XI {tr.get('delta_xi_user', tr['Delta_V_reale_utente']):+.2f} · "
                    f"Avv {tr.get('delta_xi_opp', tr['Delta_V_reale_avversario']):+.2f} · "
                    f"Accett. {tr['Indice_Accettabilita']:.0f}/100"
                    + (f" · {cr_tag.strip()}" if cr_tag.strip() else "")
                )
                with st.expander(header, expanded=(idx == 1)):
                    _render_trade_card_body(tr, active_team=active_team)
                    _render_apply_trade_flow(
                        trade_id=f"auto_{idx}",
                        roster_data=roster_data,
                        team_a=active_team,
                        players_from_a=[str(p["nome"]) for p in tr["ceduti"]],
                        team_b=str(tr["avversario"]),
                        players_from_b=[str(p["nome"]) for p in tr["ricevuti"]],
                        credit_delta=int(tr.get("credit_delta", 0) or 0),
                        roster_path=roster_path,
                        is_demo_mode=is_demo_mode,
                        on_rosters_changed=on_rosters_changed,
                        demo_untouch_key=demo_untouch_key,
                        widget_untouch_key=widget_untouch_key,
                    )

    else:
        # Modalità 2: Suggeritore Controproposte
        role_lookup = dict(zip(master_df["Nome"].astype(str), master_df["R"].astype(str)))
        ov_lookup = dict(zip(master_df["Nome"].astype(str), pd.to_numeric(master_df["Overall"], errors="coerce").fillna(60.0)))

        direction = st.radio(
            "Cosa vuoi fare?",
            options=["🎯 Acquista un giocatore avversario", "📤 Cedi un giocatore della tua rosa"],
            index=0,
            horizontal=True,
            key=f"counter_direction_{active_team}",
        )

        cc1, cc2, cc3, cc4 = st.columns([2.0, 1.0, 1.1, 1.0])
        if direction.startswith("🎯"):
            opp_player_opts: list[tuple[str, str]] = []
            for opp in opponents:
                for nm in extract_team_player_names(roster_data, opp):
                    opp_player_opts.append((nm, opp))
            opp_player_opts.sort(key=lambda item: float(ov_lookup.get(item[0], 0.0)), reverse=True)
            labels_map = {
                f"[{role_lookup.get(nm, '?')}] {nm} ({opp} · OV {float(ov_lookup.get(nm, 60.0)):.1f})": nm
                for nm, opp in opp_player_opts
            }
        else:
            my_players = sorted(
                extract_team_player_names(roster_data, active_team),
                key=lambda nm: float(ov_lookup.get(nm, 0.0)),
                reverse=True,
            )
            labels_map = {
                f"[{role_lookup.get(nm, '?')}] {nm} (OV {float(ov_lookup.get(nm, 60.0)):.1f})": nm
                for nm in my_players
            }

        with cc1:
            sel_target_label = st.selectbox(
                "Giocatore obiettivo",
                options=list(labels_map.keys()),
                index=0,
                key=f"counter_target_player_{active_team}_{direction[:2]}",
            )
            target_player_name = labels_map[str(sel_target_label)]
        with cc2:
            st.write("")
            allow_cr_counter = st.toggle(
                "Conguaglio crediti",
                value=True,
                key=f"counter_allow_credits_{active_team}",
            )
        with cc3:
            max_cr_counter = st.number_input(
                "Max crediti (±)",
                min_value=5,
                max_value=200,
                value=30,
                step=5,
                disabled=(not allow_cr_counter),
                key=f"counter_max_credits_{active_team}",
            )
        with cc4:
            st.write("")
            run_counter_btn = st.button(
                "Genera Controproposte",
                type="primary",
                key="run_counter_offers_btn",
                width="stretch",
            )

        counter_state_key = f"counter_offers_{active_team}"
        if run_counter_btn:
            with st.spinner(f"Ricerca controproposte per {target_player_name}..."):
                offers = suggest_counter_offers(
                    user_team=active_team,
                    target_player_name=target_player_name,
                    master_df=master_df,
                    rosters_dict=roster_data,
                    allow_credits=bool(allow_cr_counter),
                    max_credit_offer=int(max_cr_counter),
                    modificatore_difesa=modificatore_difesa,
                    calendario_path=calendario_path,
                    top_n=5,
                    excluded_out_players=selected_untouchables or None,
                )
            st.session_state[counter_state_key] = (target_player_name, offers)

        stored_counter = st.session_state.get(counter_state_key)
        if stored_counter is None:
            render_empty_state(
                "🤝",
                "Suggeritore Controproposte",
                "Scegli un giocatore di un'altra rosa da puntare (o uno tuo da cedere) e genera le 5 controproposte più equilibrate.",
            )
        else:
            last_target, offers = stored_counter
            if not offers:
                render_empty_state(
                    "⚖️",
                    f"Nessuna controproposta equilibrata trovata per {last_target}",
                    "Prova ad attivare il conguaglio crediti o ad aumentare il tetto massimo di crediti offerti.",
                )
            else:
                st.success(f"Top **{len(offers)}** controproposte equilibrate per **{last_target}**:")
                for idx, tr in enumerate(offers, 1):
                    ced_str = " + ".join(_player_label_with_badge(p) for p in tr["ceduti"])
                    ric_str = " + ".join(_player_label_with_badge(p) for p in tr["ricevuti"])
                    cr_tag = _format_credit_tag(int(tr.get("credit_delta", 0) or 0))
                    header = (
                        f"#{idx} [{tr['tipo']}] vs {tr['avversario']} · "
                        f"Δ XI {tr['delta_xi_user']:+.2f} · "
                        f"Avv {tr['delta_xi_opp']:+.2f} · "
                        f"Accett. {tr['Indice_Accettabilita']:.0f}/100"
                        + (f" · {cr_tag.strip()}" if cr_tag.strip() else "")
                    )
                    with st.expander(header, expanded=(idx == 1)):
                        _render_trade_card_body(tr, active_team=active_team)
                        _render_apply_trade_flow(
                            trade_id=f"counter_{idx}",
                            roster_data=roster_data,
                            team_a=active_team,
                            players_from_a=[str(p["nome"]) for p in tr["ceduti"]],
                            team_b=str(tr["avversario"]),
                            players_from_b=[str(p["nome"]) for p in tr["ricevuti"]],
                            credit_delta=int(tr.get("credit_delta", 0) or 0),
                            roster_path=roster_path,
                            is_demo_mode=is_demo_mode,
                            on_rosters_changed=on_rosters_changed,
                            demo_untouch_key=demo_untouch_key,
                            widget_untouch_key=widget_untouch_key,
                        )
