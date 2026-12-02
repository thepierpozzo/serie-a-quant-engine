"""Tab 4 — Radar Scambi Accettabili e Simulatore Scambio Manuale."""

from __future__ import annotations

import html
from typing import Any, Literal

import pandas as pd
import streamlit as st

from app.ui_theme import ROLE_PILL_LABELS, render_empty_state, render_kpi_row
from engine.injuries import STATO_DISPONIBILE, format_injury_badge
from engine.lineup_optimizer import extract_team_player_names
from engine.trade_engine import find_acceptable_trades, simulate_manual_trade


def _player_label_with_badge(player: dict[str, Any]) -> str:
    base = f"{player['nome']} ({player['ruolo']})"
    stato = str(player.get("stato_infermeria", STATO_DISPONIBILE))
    if stato != STATO_DISPONIBILE:
        badge = str(player.get("infermeria_badge") or format_injury_badge(stato, player.get("giornate_stop", 0)))
        return f"{base} {badge}"
    return base


def _render_trade_comparison_box(
    ceduti: list[dict[str, Any]],
    ricevuti: list[dict[str, Any]],
    active_team: str,
    avversario: str,
) -> None:
    def _render_side(players: list[dict[str, Any]]) -> str:
        lines: list[str] = []
        for p in players:
            role_pill = ROLE_PILL_LABELS.get(str(p.get("ruolo", "")), str(p.get("ruolo", "")))
            nm = html.escape(str(p.get("nome", "")))
            xfm = float(p.get("xFM", 0.0) or 0.0)
            ov = float(p.get("Overall", 0.0) or 0.0)
            stato = str(p.get("stato_infermeria", STATO_DISPONIBILE))
            badge = (
                f" {html.escape(str(p.get('infermeria_badge') or format_injury_badge(stato, p.get('giornate_stop', 0))))}"
                if stato != STATO_DISPONIBILE
                else ""
            )
            lines.append(
                f'<div class="q-trade-player">{html.escape(role_pill)} {nm}{badge} '
                f'<span class="q-mono" style="color:#94A3B8; font-size:0.78rem;">'
                f'(xFM {xfm:.2f} · OV {ov:.1f})</span></div>'
            )
        return "".join(lines)

    st.markdown(
        f"""
<div class="q-trade-box">
  <div>
    <div class="q-trade-side-label" style="color:#FB7185;">Cedi ({html.escape(active_team)})</div>
    {_render_side(ceduti)}
  </div>
  <div style="font-size:1.25rem; color:#94A3B8; font-weight:700;">⇄</div>
  <div>
    <div class="q-trade-side-label" style="color:#34D399;">Ricevi ({html.escape(avversario)})</div>
    {_render_side(ricevuti)}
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
    st.markdown(f"**{label}** (`{before['modulo']}` → `{after['modulo']}` | `V_reale`: {before['V_reale']:.2f} → **{after['V_reale']:.2f}**)")
    c1, c2 = st.columns(2)
    with c1:
        st.caption("Prima")
        st.dataframe(pd.DataFrame(before["titolari"]), hide_index=True, height=250, width="stretch")
    with c2:
        st.caption("Dopo")
        st.dataframe(pd.DataFrame(after["titolari"]), hide_index=True, height=250, width="stretch")


def render_tab_trades(
    master_df: pd.DataFrame,
    roster_data: dict[str, Any],
    active_team: str,
    modificatore_difesa: bool,
) -> None:
    """Renderizza la Tab 4: ricerca scambi accettabili + simulatore manuale."""
    st.subheader(f"Radar Scambi — {active_team}")

    opponents = [sq for sq in roster_data.get("rose", {}).keys() if sq != active_team]
    if not opponents:
        render_empty_state(
            "🔄",
            "Nessuna squadra avversaria disponibile",
            "Aggiungi almeno un'altra squadra nella lega attiva per analizzare proposte di scambio.",
        )
        return

    # Controlli filtro
    c1, c2, c3 = st.columns([1.0, 1.3, 1.2])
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
        min_delta_user = st.slider(
            "ΔV_reale Utente minimo",
            min_value=0.0,
            max_value=2.0,
            value=0.35,
            step=0.05,
            key="trade_min_delta_user",
        )

    c4, c5, c6, c7 = st.columns([1.1, 1.4, 1.1, 0.9])
    with c4:
        min_delta_opp = st.slider(
            "ΔV_reale Avversario minimo",
            min_value=-1.0,
            max_value=0.5,
            value=-0.35,
            step=0.05,
            key="trade_min_delta_opp",
        )
    with c5:
        eq_range = st.slider(
            "Range Equità Percepita %",
            min_value=-25,
            max_value=40,
            value=(-5, 20),
            step=1,
            key="trade_equity_range",
        )
    with c6:
        st.write("")
        exclude_long_term = st.checkbox(
            "Escludi lungodegenti (≥4g)",
            value=True,
            key="trade_exclude_long_term",
        )
    with c7:
        st.write("")
        run_clicked = st.button("Analizza Scambi", type="primary", key="run_trades_btn")

    state_key = f"trade_results_{active_team}"
    if run_clicked:
        trade_types: tuple[Literal["1x1", "2x2"], ...] = (
            ("1x1", "2x2")
            if trade_mode == "Entrambi"
            else (("1x1",) if trade_mode == "1x1" else ("2x2",))
        )
        opp_arg = None if opp_filter_choice == "Tutte" else opp_filter_choice
        with st.spinner("Scansione scambi in corso..."):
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
            )
        st.session_state[state_key] = results

    trades: list[dict[str, Any]] | None = st.session_state.get(state_key)
    if trades is None:
        render_empty_state(
            "🔍",
            "Pronto per la scansione scambi",
            "Imposta i parametri desiderati qui sopra e clicca 'Analizza Scambi' per scoprire le proposte più vantaggiose.",
        )
    elif not trades:
        render_empty_state(
            "⚖️",
            "Nessuno scambio trovato con le soglie attuali",
            "Prova ad abbassare leggermente ΔV_reale Utente minimo o ad allargare il range di equità percepita.",
        )
    else:
        st.success(f"Trovate **{len(trades)}** proposte accettabili (ordinate per guadagno reale e accettabilità).")
        for idx, tr in enumerate(trades, 1):
            ced_str = " + ".join(_player_label_with_badge(p) for p in tr["ceduti"])
            ric_str = " + ".join(_player_label_with_badge(p) for p in tr["ricevuti"])
            header = (
                f"#{idx} [{tr['tipo']}] vs {tr['avversario']} | "
                f"Cedi: {ced_str} → Ricevi: {ric_str} | "
                f"ΔV Utente {tr['Delta_V_reale_utente']:+.2f} | "
                f"ΔV Avv {tr['Delta_V_reale_avversario']:+.2f} | "
                f"Accettabilità {tr['Indice_Accettabilita']:.1f}/100"
            )
            with st.expander(header, expanded=(idx == 1)):
                _render_trade_comparison_box(
                    ceduti=tr["ceduti"],
                    ricevuti=tr["ricevuti"],
                    active_team=active_team,
                    avversario=tr["avversario"],
                )
                render_kpi_row(
                    [
                        {
                            "label": "ΔV_reale Utente",
                            "value": f"{tr['Delta_V_reale_utente']:+.3f} pt/g",
                            "delta": f"Impatto reale {active_team}",
                            "accent": "emerald" if tr["Delta_V_reale_utente"] >= 0 else "rose",
                        },
                        {
                            "label": "ΔV_reale Avversario",
                            "value": f"{tr['Delta_V_reale_avversario']:+.3f} pt/g",
                            "delta": f"Impatto reale {tr['avversario']}",
                            "accent": "cyan" if tr["Delta_V_reale_avversario"] >= 0 else "amber",
                        },
                        {
                            "label": "ΔV Percepito (Avv.)",
                            "value": f"{tr['Delta_V_percepito_pct']:+.1f}%",
                            "delta": "Equità percepita di mercato",
                            "accent": "slate",
                        },
                        {
                            "label": "Indice Accettabilità",
                            "value": f"{tr['Indice_Accettabilita']:.1f} / 100",
                            "delta": "Probabilità chiusura",
                            "accent": "emerald" if tr["Indice_Accettabilita"] >= 70 else "amber",
                        },
                    ]
                )

                col_u, col_o = st.columns(2)
                with col_u:
                    _format_trade_lineup_compare(
                        active_team, tr["titolari_utente_prima"], tr["titolari_utente_dopo"]
                    )
                with col_o:
                    _format_trade_lineup_compare(
                        tr["avversario"], tr["titolari_avversario_prima"], tr["titolari_avversario_dopo"]
                    )

    # Sezione Simula Scambio Manuale
    st.divider()
    st.markdown("### Simula Scambio Manuale")
    manual_opp = st.selectbox(
        "Seleziona squadra avversaria per la simulazione",
        options=opponents,
        index=0,
        key="manual_trade_opp",
    )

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

    if st.button("Valuta Scambio Manuale", key="eval_manual_trade_btn"):
        sim = simulate_manual_trade(
            listone_df=master_df,
            roster_data=roster_data,
            squadra_utente=active_team,
            avversario=manual_opp,
            ceduti_names=ceduti_sel,
            ricevuti_names=ricevuti_sel,
            modificatore_difesa=modificatore_difesa,
        )
        if not sim["valido"]:
            st.error(sim["errore"])
        else:
            render_kpi_row(
                [
                    {
                        "label": "ΔV_reale Utente",
                        "value": f"{sim['Delta_V_reale_utente']:+.3f} pt/g",
                        "delta": active_team,
                        "accent": "emerald" if sim["Delta_V_reale_utente"] >= 0 else "rose",
                    },
                    {
                        "label": "ΔV_reale Avversario",
                        "value": f"{sim['Delta_V_reale_avversario']:+.3f} pt/g",
                        "delta": manual_opp,
                        "accent": "cyan" if sim["Delta_V_reale_avversario"] >= 0 else "amber",
                    },
                    {
                        "label": "ΔV Percepito (Avv.)",
                        "value": f"{sim['Delta_V_percepito_pct']:+.1f}%",
                        "delta": "Equità percepita",
                        "accent": "slate",
                    },
                    {
                        "label": "Indice Accettabilità",
                        "value": f"{sim['Indice_Accettabilita']:.1f} / 100",
                        "delta": "Score chiusura",
                        "accent": "emerald" if sim["Indice_Accettabilita"] >= 70 else "amber",
                    },
                ]
            )

            col_su, col_so = st.columns(2)
            with col_su:
                _format_trade_lineup_compare(
                    active_team, sim["titolari_utente_prima"], sim["titolari_utente_dopo"]
                )
            with col_so:
                _format_trade_lineup_compare(
                    manual_opp, sim["titolari_avversario_prima"], sim["titolari_avversario_dopo"]
                )
