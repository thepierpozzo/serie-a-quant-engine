"""Tab 3 — Ottimizzatore Formazione Weekend e Simulazione Monte Carlo."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.ui_theme import (
    ROLE_PILL_LABELS,
    render_alert_card,
    render_dark_tactical_pitch,
    render_oled_kpi_grid,
    style_plotly_figure,
)
from engine.injuries import is_definitely_unavailable
from engine.lineup_optimizer import extract_team_player_names, optimize_weekend_lineup
from engine.matchup import (
    DEFAULT_CALENDARIO_PATH,
    MATCHUP_AUTO_LABEL,
    MATCHUP_DIFFICULTY_PRESETS,
    enrich_with_matchup,
    get_calendario_metadata,
    load_calendario_quote,
    load_matchup_preset_labels,
    load_weekend_league_rules,
    save_probabili_weekend,
)
from engine.metrics import ROLE_ORDER
from engine.monte_carlo import (
    CAPTAIN_RULES,
    DEFAULT_CAPTAIN_RULE,
    simulate_lineup_monte_carlo,
)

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
    is_demo_mode: bool = False,
) -> None:
    """Renderizza la Tab 3: calendario matchup, editor weekend, strategia, miglior 11 e Monte Carlo."""
    st.subheader(f"Formazione Weekend — {active_team}")

    calendario_df = load_calendario_quote(calendario_path)
    cal_meta = get_calendario_metadata(calendario_df)

    if cal_meta["disponibile"]:
        g_label = f"Giornata {cal_meta['giornata']}" if cal_meta["giornata"] is not None else "Prossima Giornata"
        st.info(
            f"**Matchup {g_label} — {cal_meta['fonte']}** "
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

    # Regole Lega Opzionali (Capitano / Switch) — disattivate di default
    demo_rules_key = f"demo_weekend_rules_{active_team}"
    if is_demo_mode:
        saved_rules: dict[str, Any] = st.session_state.get(
            demo_rules_key,
            {
                "use_captain": False,
                "captain_rule": DEFAULT_CAPTAIN_RULE,
                "captain_name": None,
                "vice_captain_name": None,
                "use_switch": False,
                "switch_pair": None,
            },
        )
    else:
        saved_rules = load_weekend_league_rules()

    with st.expander(
        "Regole Lega Opzionali (Capitano / Switch)",
        expanded=bool(saved_rules.get("use_captain") or saved_rules.get("use_switch")),
    ):
        rc1, rc2, rc3 = st.columns([1.2, 1.4, 1.2])
        with rc1:
            use_captain = st.checkbox(
                "© Abilita Capitano & Vicecapitano",
                value=bool(saved_rules.get("use_captain", False)),
                key=f"opt_use_captain_{active_team}",
            )
        with rc2:
            rule_label_to_code = {label: code for code, label in CAPTAIN_RULES.items()}
            rule_labels = list(rule_label_to_code.keys())
            saved_rule_code = str(saved_rules.get("captain_rule", DEFAULT_CAPTAIN_RULE))
            default_rule_label = CAPTAIN_RULES.get(saved_rule_code, CAPTAIN_RULES[DEFAULT_CAPTAIN_RULE])
            selected_rule_label = st.selectbox(
                "Regola bonus Capitano",
                options=rule_labels,
                index=rule_labels.index(default_rule_label) if default_rule_label in rule_labels else 0,
                disabled=(not use_captain),
                key=f"opt_captain_rule_{active_team}",
            )
            selected_captain_rule = rule_label_to_code[str(selected_rule_label)]
        with rc3:
            use_switch = st.checkbox(
                "🔄 Abilita Switch (1 cambio pre-match)",
                value=bool(saved_rules.get("use_switch", False)),
                key=f"opt_use_switch_{active_team}",
            )

    strategy_label = st.radio(
        "Profilo strategico formazione",
        options=list(STRATEGY_OPTIONS.keys()),
        index=0,
        horizontal=True,
        key=f"lineup_strategy_{active_team}",
    )
    selected_strategy = STRATEGY_OPTIONS[str(strategy_label)]

    # Ordine visivo: 1) Risultati + Campo Tattico + Monte Carlo -> 2) Tabella Editor Weekend
    results_container = st.container()
    editor_container = st.container()

    player_names = extract_team_player_names(roster_data, active_team)
    demo_prob_ov = st.session_state.get(f"demo_prob_ov_{active_team}") if is_demo_mode else None
    demo_pstart_ov = st.session_state.get(f"demo_pstart_ov_{active_team}") if is_demo_mode else None
    base_enriched = enrich_with_matchup(
        master_df,
        calendario_df=calendario_df,
        probabili_override=demo_prob_ov,
        p_start_override=demo_pstart_ov,
    )
    saved_presets = (
        st.session_state.get(f"demo_presets_{active_team}", {})
        if is_demo_mode
        else load_matchup_preset_labels()
    )
    saved_presets_lower = {k.lower(): v for k, v in saved_presets.items()}

    names_lower = {n.strip().lower() for n in player_names}
    roster_view = base_enriched[
        base_enriched["Nome"].astype(str).str.strip().str.lower().isin(names_lower)
    ].copy()

    role_rank = {r: i for i, r in enumerate(ROLE_ORDER)}
    roster_view["_rk"] = roster_view["R"].map(role_rank)
    roster_view = roster_view.sort_values(["_rk", "Overall"], ascending=[True, False]).drop(columns=["_rk"])

    st_vals = (
        roster_view["stato_infermeria"].astype(str).tolist()
        if "stato_infermeria" in roster_view.columns
        else ["Disponibile"] * len(roster_view)
    )
    sp_vals = (
        pd.to_numeric(roster_view["giornate_stop"], errors="coerce").fillna(0).astype(int).tolist()
        if "giornate_stop" in roster_view.columns
        else [0] * len(roster_view)
    )
    unav_mask = [is_definitely_unavailable(st_i, sp_i) for st_i, sp_i in zip(st_vals, sp_vals)]
    if any(unav_mask):
        roster_view = roster_view.copy()
        roster_view.loc[unav_mask, "p_voto"] = 0.0
        if "p_start" in roster_view.columns:
            roster_view.loc[unav_mask, "p_start"] = 0.0
    inj_sig_raw = "|".join(
        f"{nm}:{st_i}:{sp_i}"
        for nm, st_i, sp_i in zip(roster_view["Nome"].astype(str), st_vals, sp_vals)
    )
    inj_sig = hashlib.sha1(inj_sig_raw.encode("utf-8")).hexdigest()[:8]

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

    editor_dict: dict[str, Any] = {
        "R": roster_view["R"].astype(str).values,
        "Nome": roster_view["Nome"].astype(str).values,
        "Inf.": roster_view["infermeria_badge"].astype(str).values,
        "Partita": roster_view["avversario"].astype(str).values,
        "xFM": roster_view["xFM"].round(2).values,
        "Mult.": roster_view["moltiplicatore_auto"].round(3).values,
        "p_voto": roster_view["p_voto"].round(2).values,
    }
    if use_switch:
        editor_dict["p_start"] = roster_view["p_start"].round(2).values
    editor_dict["Matchup"] = initial_presets
    editor_df = pd.DataFrame(editor_dict)

    col_cfg: dict[str, Any] = {
        "R": st.column_config.TextColumn("R", width="small"),
        "Inf.": st.column_config.TextColumn("Inf.", width="small"),
        "xFM": st.column_config.NumberColumn("xFM", format="%.2f", width="small"),
        "Mult.": st.column_config.NumberColumn(
            "Mult.",
            format="%.3f",
            width="small",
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
        "Matchup": st.column_config.SelectboxColumn(
            "Matchup",
            options=list(MATCHUP_DIFFICULTY_PRESETS.keys()),
            required=True,
            help="Auto usa Mult. Auto; seleziona un preset per forzare un override manuale.",
        ),
    }
    if use_switch:
        col_cfg["p_start"] = st.column_config.NumberColumn(
            "p_start",
            min_value=0.0,
            max_value=1.0,
            step=0.05,
            format="%.2f",
            help="Probabilità di partire titolare dal 1° minuto (vincolata ≤ p_voto; usata per lo Switch).",
        )

    with editor_container:
        st.divider()
        st.markdown("#### Impostazioni Weekend & Ballottaggi")
        st.caption("Modifica `p_voto` o sovrascrivi `Matchup` per aggiornare formazione e simulazione in tempo reale.")
        edited_df = st.data_editor(
            editor_df,
            hide_index=True,
            disabled=["R", "Nome", "Inf.", "Partita", "xFM", "Mult."],
            column_config=col_cfg,
            height=380,
            width="stretch",
            key=f"weekend_editor_{active_team}_{int(use_switch)}_{inj_sig}",
        )

    probabili_override: dict[str, float] = {}
    p_start_override: dict[str, float] | None = {} if use_switch else None
    multiplier_override: dict[str, float | None] = {}
    preset_overrides: dict[str, str] = {}
    for row in edited_df.to_dict(orient="records"):
        nm = str(row["Nome"]).strip()
        pv_val = float(row["p_voto"])
        probabili_override[nm] = pv_val
        if use_switch and p_start_override is not None and "p_start" in row:
            p_start_override[nm] = min(max(0.0, float(row["p_start"])), pv_val)
        preset_label = str(row["Matchup"]).strip()
        preset_overrides[nm] = preset_label
        multiplier_override[nm] = MATCHUP_DIFFICULTY_PRESETS.get(preset_label, None)

    # Esegue l'ottimizzatore + simulazione Monte Carlo (10.000 scenari, seed fisso 42)
    try:
        result = optimize_weekend_lineup(
            player_names=player_names,
            listone_df=master_df,
            modificatore_difesa=modificatore_difesa,
            calendario_df=calendario_df,
            probabili_override=probabili_override,
            p_start_override=p_start_override,
            multiplier_override=multiplier_override,
            strategy=selected_strategy,
            run_monte_carlo=True,
            n_sim=10_000,
            seed=42,
            use_captain=use_captain,
            captain_name=saved_rules.get("captain_name") if use_captain else None,
            vice_captain_name=saved_rules.get("vice_captain_name") if use_captain else None,
            captain_rule=selected_captain_rule,
            use_switch=use_switch,
            switch_pair=saved_rules.get("switch_pair") if use_switch else None,
        )
    except ValueError as exc:
        with results_container:
            st.warning(
                f"⚠️ Impossibile calcolare la formazione per **{active_team}**: {exc} "
                "Completa la rosa nella Tab **👥 Rose → 🛠️ Componi Lega Manualmente**."
            )
        return

    # Mappa rigoristi per il campo tattico 2D
    penalty_lookup: dict[str, int] = {}
    if "rigorista_ordine" in master_df.columns:
        pen_df = master_df[pd.to_numeric(master_df["rigorista_ordine"], errors="coerce").fillna(0) == 1]
        penalty_lookup = {str(n).strip(): 1 for n in pen_df["Nome"].astype(str).tolist()}

    # Gestione interattiva Switch & Capitano/Vice (visibile solo se attivati)
    chosen_switch_pair: tuple[str, str] | None = result.get("active_switch_pair") if use_switch else None
    chosen_captain: str | None = result.get("active_captain") if use_captain else None
    chosen_vice: str | None = result.get("active_vice_captain") if use_captain else None
    needs_mc_resim = False

    with results_container:
        if use_switch or use_captain:
            opt_cols = st.columns(2 if (use_switch and use_captain) else 1)
            col_cursor = 0

            if use_switch:
                with opt_cols[col_cursor]:
                    col_cursor += 1
                    st.markdown("#### 🔄 Switch Consigliato")
                    sw_rec = result.get("switch_recommendation") or {}
                    no_sw_label = "Nessuno (disattivato)"
                    sw_options: list[str] = [no_sw_label]
                    label_to_pair: dict[str, tuple[str, str] | None] = {no_sw_label: None}
                    for st_p in result["titolari"]:
                        r_st = st_p["ruolo"]
                        for bn_p in result["panchina"].get(r_st, []):
                            lbl = f"[{r_st}] {st_p['nome']} → {bn_p['nome']}"
                            sw_options.append(lbl)
                            label_to_pair[lbl] = (st_p["nome"], bn_p["nome"])

                    default_sw_idx = 0
                    if chosen_switch_pair is not None:
                        for i_opt, lbl in enumerate(sw_options):
                            if label_to_pair[lbl] == chosen_switch_pair:
                                default_sw_idx = i_opt
                                break

                    sel_sw_lbl = st.selectbox(
                        "Coppia Switch (Titolare → Panchinaro stesso ruolo)",
                        options=sw_options,
                        index=default_sw_idx,
                        key=f"switch_pair_select_{active_team}_{result['modulo']}",
                    )
                    user_sw_pair = label_to_pair[str(sel_sw_lbl)]
                    if user_sw_pair != chosen_switch_pair:
                        chosen_switch_pair = user_sw_pair
                        needs_mc_resim = True

                    if sw_rec.get("recommended") and sw_rec.get("switch_pair"):
                        st_nm, bn_nm = sw_rec["switch_pair"]
                        st.caption(
                            f"Consigliato: **{st_nm} → {bn_nm}** "
                            f"(`Δ E[Punti] {sw_rec['delta_expected_points']:+.2f}`, "
                            f"`Δ P(≥66) {sw_rec['delta_p66'] * 100:+.1f}%`, "
                            f"attivazione `{sw_rec['switch_trigger_rate'] * 100:.1f}%`)."
                        )
                    else:
                        best_d = float(sw_rec.get("delta_expected_points", 0.0))
                        st.caption(
                            f"Nessuna coppia supera la soglia `+0.05` pt (miglior Δ: `{best_d:+.2f}` pt). "
                            "Puoi comunque forzare manualmente una coppia dal selettore."
                        )

            if use_captain:
                with opt_cols[col_cursor]:
                    st.markdown("#### © Capitano & Vice Consigliati")
                    cap_rec = result.get("captain_recommendation") or {}
                    starter_names = [t["nome"] for t in result["titolari"]]
                    c_idx = starter_names.index(chosen_captain) if chosen_captain in starter_names else 0
                    cs1, cs2 = st.columns(2)
                    with cs1:
                        sel_cap = st.selectbox(
                            "© Capitano",
                            options=starter_names,
                            index=c_idx,
                            key=f"captain_select_{active_team}_{result['modulo']}",
                        )
                    vice_opts = [n for n in starter_names if n != sel_cap] or starter_names
                    v_idx = vice_opts.index(chosen_vice) if chosen_vice in vice_opts else 0
                    with cs2:
                        sel_vice = st.selectbox(
                            "VC Vicecapitano",
                            options=vice_opts,
                            index=v_idx,
                            key=f"vice_select_{active_team}_{result['modulo']}",
                        )
                    if sel_cap != chosen_captain or sel_vice != chosen_vice:
                        chosen_captain = str(sel_cap)
                        chosen_vice = str(sel_vice)
                        needs_mc_resim = True

                    top_c = cap_rec.get("top_candidates") or []
                    top_str = " · ".join(
                        f"{c['nome']} (`{c['expected_solo_bonus']:+.2f}`)" for c in top_c[:3]
                    )
                    st.caption(
                        f"Coppia ottimale: **© {cap_rec.get('best_captain', '—')}** / "
                        f"**VC {cap_rec.get('best_vice', '—')}** "
                        f"(bonus atteso `{cap_rec.get('expected_captain_bonus', 0.0):+.2f}` pt) • Top 3: {top_str}"
                    )

        if needs_mc_resim:
            enriched_for_mc = enrich_with_matchup(
                master_df,
                calendario_df=calendario_df,
                probabili_override=probabili_override,
                p_start_override=p_start_override,
                multiplier_override=multiplier_override,
            )
            result["monte_carlo"] = simulate_lineup_monte_carlo(
                lineup_dict=result,
                roster_df=enriched_for_mc,
                modificatore_difesa=modificatore_difesa,
                n_sim=10_000,
                seed=42,
                use_switch=bool(use_switch and chosen_switch_pair is not None),
                switch_pair=chosen_switch_pair,
                use_captain=bool(use_captain),
                captain_name=chosen_captain,
                vice_captain_name=chosen_vice,
                captain_rule=selected_captain_rule,
            )

        mc = result.get("monte_carlo")

        # KPI principali formazione
        mod_delta = (
            f"Media xMV {result['media_modificatore']:.2f}"
            if result["media_modificatore"] is not None
            else "Non attivo (< 4 D)"
        )
        top_kpis = [
            {
                "label": "Modulo Consigliato",
                "value": str(result["modulo"]),
                "sub": f"Profilo: {strategy_label.split(' ')[0]}",
            },
            {
                "label": "Punteggio Atteso",
                "value": f"{result['punteggio_atteso']:.2f}",
                "sub": f"Base 11: {result['punteggio_base']:.2f}",
            },
            {
                "label": "Modificatore Difesa",
                "value": f"+{result['bonus_modificatore']:.2f}",
                "sub": mod_delta,
            },
        ]
        if isinstance(mc, dict):
            top_kpis.append(
                {
                    "label": "Gol Attesi (MC)",
                    "value": f"{mc['expected_goals']:.2f}",
                    "sub": f"P(≥66) {mc['prob_66'] * 100:.1f}% · P(≥72) {mc['prob_72'] * 100:.1f}%",
                }
            )
        render_oled_kpi_grid(top_kpis, cols=len(top_kpis))

        # Alert titolari a rischio (p_voto < 0.70)
        if result["alert_rischio"]:
            for a in result["alert_rischio"]:
                cov_msg = (
                    f"Copertura panchina: {a['copertura_panchina']} (p_voto {a['p_voto_panchina']:.2f})"
                    if a["copertura_panchina"]
                    else "NESSUNA COPERTURA IN PANCHINA — rischio giocare in 10!"
                )
                sev = "🔴" if not a["copertura_panchina"] else "🟡"
                render_alert_card(
                    severity=sev,
                    title=f"Rischio voto: {a['nome']} ({a['ruolo']}, {a['squadra']})",
                    detail=f"Probabilità voto {a['p_voto']:.0%} · {cov_msg}",
                    category="Ballottaggio",
                )

        # Campo Tattico Dark + Tabella 11 Titolari
        col_pitch, col_starters = st.columns([1.16, 1.34])
        with col_pitch:
            st.markdown(f"#### Campo Tattico ({result['modulo']})")
            starters_df = pd.DataFrame(result["titolari"])
            tot_xfm_xi = (
                float(pd.to_numeric(starters_df["xFM_match"], errors="coerce").fillna(0.0).sum())
                if "xFM_match" in starters_df.columns
                else 0.0
            )
            render_dark_tactical_pitch(
                starters_by_role=starters_df,
                subtitle=f"xFM TOT {tot_xfm_xi:.2f}",
                formation_str=str(result["modulo"]),
                total_xfm=tot_xfm_xi,
                captain_name=chosen_captain if use_captain else None,
                vice_name=chosen_vice if use_captain else None,
                switch_starter=chosen_switch_pair[0] if (use_switch and chosen_switch_pair) else None,
                penalty_lookup=penalty_lookup,
            )

        with col_starters:
            st_hdr, st_tog = st.columns([1.8, 0.95])
            with st_hdr:
                st.markdown(f"#### 11 Titolari ({result['modulo']})")
            with st_tog:
                show_lineup_extra = st.toggle(
                    "Extra",
                    value=False,
                    key=f"lineup_extra_cols_{active_team}",
                    help="Mostra anche Mult., xMV e 1° Panchinaro.",
                )
            tit_raw = pd.DataFrame(result["titolari"]).copy()
            if use_captain and (chosen_captain or chosen_vice):
                def _badge_cap(nm: str) -> str:
                    if chosen_captain and nm == chosen_captain:
                        return f"© {nm}"
                    if chosen_vice and nm == chosen_vice:
                        return f"VC {nm}"
                    return nm
                tit_raw["nome"] = tit_raw["nome"].astype(str).map(_badge_cap)
            if use_switch and chosen_switch_pair:
                sw_st_nm = chosen_switch_pair[0]
                tit_raw["nome"] = tit_raw["nome"].astype(str).map(
                    lambda n: f"{n} 🔄" if n.replace("© ", "").replace("VC ", "") == sw_st_nm else n
                )
            tit_raw["ruolo"] = tit_raw["ruolo"].astype(str).map(lambda r: ROLE_PILL_LABELS.get(r, r))
            tit_cols = (
                [
                    "ruolo", "nome", "avversario", "moltiplicatore_matchup",
                    "xFM_match", "xMV", "p_voto", "contributo_atteso", "primo_panchinaro",
                ]
                if show_lineup_extra
                else ["ruolo", "nome", "avversario", "xFM_match", "p_voto", "contributo_atteso"]
            )
            tit_df = tit_raw[tit_cols].rename(
                columns={
                    "ruolo": "R",
                    "nome": "Giocatore",
                    "avversario": "Opp.",
                    "moltiplicatore_matchup": "Mult.",
                    "xFM_match": "xFM",
                    "p_voto": "p_v",
                    "contributo_atteso": "Contr.",
                    "primo_panchinaro": "1° Panch.",
                }
            )
            st.dataframe(
                tit_df,
                hide_index=True,
                height=430,
                width="stretch",
                column_config={
                    "R": st.column_config.TextColumn("R", width="small"),
                    "Mult.": st.column_config.NumberColumn("Mult.", format="%.2f"),
                    "xFM": st.column_config.NumberColumn("xFM", format="%.2f"),
                    "xMV": st.column_config.NumberColumn("xMV", format="%.2f"),
                    "p_v": st.column_config.NumberColumn("p_v", format="%.2f"),
                    "Contr.": st.column_config.NumberColumn("Contr.", format="%.2f"),
                },
            )

        # Panchina Ordinata per Priorità
        st.markdown("#### Panchina Ordinata per Priorità")
        bn_raw = pd.DataFrame(result["panchina_ordinata"]).copy()
        if not bn_raw.empty:
            bn_raw["ruolo"] = bn_raw["ruolo"].astype(str).map(lambda r: ROLE_PILL_LABELS.get(r, r))
            bn_df = bn_raw[
                ["ruolo", "nome", "squadra", "avversario", "xFM_match", "xMV", "p_voto"]
            ].rename(
                columns={
                    "ruolo": "Ruolo",
                    "nome": "Giocatore",
                    "squadra": "Squadra",
                    "avversario": "Partita",
                    "xFM_match": "xFM Match",
                }
            )
            st.dataframe(
                bn_df,
                hide_index=True,
                height=260,
                width="stretch",
                column_config={
                    "xFM Match": st.column_config.NumberColumn("xFM Match", format="%.2f"),
                    "xMV": st.column_config.NumberColumn("xMV", format="%.2f"),
                    "p_voto": st.column_config.NumberColumn("p_voto", format="%.2f"),
                },
            )

        # Sezione Simulazione Monte Carlo (10.000 scenari)
        if isinstance(mc, dict):
            st.divider()
            st.markdown(f"#### Simulazione Monte Carlo ({mc['n_sim']:,} scenari — {result['modulo']})")

            render_oled_kpi_grid(
                [
                    {"label": "Media MC", "value": f"{mc['mean']:.2f}", "sub": f"Dev. std σ = {mc['std']:.2f} pt"},
                    {"label": "P(≥ 78 · 3+ gol)", "value": f"{mc['prob_78'] * 100:.1f}%", "sub": "Soglia fascia alta"},
                    {"label": "Range P10–P90", "value": f"{mc['p10']:.1f}–{mc['p90']:.1f}", "sub": "Intervallo 80% scenari"},
                    {
                        "label": "Rischio in 10",
                        "value": f"{mc['prob_in_10'] * 100:.1f}%",
                        "sub": "Copertura sicura" if mc["prob_in_10"] < 0.05 else "Attenzione panchina",
                    },
                ],
                cols=4,
            )

            # Istogramma densità punteggi con soglie Classic
            fig_mc = go.Figure()
            fig_mc.add_trace(
                go.Histogram(
                    x=mc["scores"],
                    nbinsx=55,
                    histnorm="probability density",
                    marker_color="rgba(34, 197, 94, 0.42)",
                    marker_line_color="rgba(34, 197, 94, 0.85)",
                    marker_line_width=0.7,
                    name="Distribuzione punteggi",
                    hovertemplate="Punteggio: %{x:.1f}<br>Densità: %{y:.4f}<extra></extra>",
                )
            )

            thresholds: list[tuple[float, str, str]] = [
                (66.0, "66 (1 gol)", "#34D399"),
                (72.0, "72 (2 gol)", "#06B6D4"),
                (78.0, "78 (3 gol)", "#C084FC"),
            ]
            if float(mc["p90"]) >= 80.0:
                thresholds.append((84.0, "84 (4 gol)", "#FB7185"))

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
                line_color="#F8FAFC",
                annotation_text=f"Media {mc['mean']:.2f}",
                annotation_position="bottom right",
                annotation_font_color="#F8FAFC",
            )

            fig_mc.update_layout(
                margin={"l": 20, "r": 20, "t": 35, "b": 25},
                xaxis_title="Punteggio Totale Fantacalcio",
                yaxis_title="Densità",
                showlegend=False,
            )
            style_plotly_figure(fig_mc, height=345)
            st.plotly_chart(fig_mc, width="stretch")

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
                    "P(≥66)": (mod_df["prob_66"] * 100.0).round(1).map(lambda v: f"{v:.1f}%"),
                    "P(≥72)": (mod_df["prob_72"] * 100.0).round(1).map(lambda v: f"{v:.1f}%"),
                    "P(≥78)": (mod_df["prob_78"] * 100.0).round(1).map(lambda v: f"{v:.1f}%"),
                    "Gol Attesi": mod_df["expected_goals"].round(2),
                }
            )
            st.dataframe(comp_df, hide_index=True, width="stretch")

        # Grafico a barre Plotly in expander per ridurre rumore verticale
        with st.expander("Grafico Confronto 7 Moduli Classic", expanded=False):
            fig = px.bar(
                mod_df,
                x="modulo",
                y=["punteggio_base", "bonus_modificatore"],
                labels={"value": "Punteggio Atteso", "modulo": "Modulo", "variable": "Componente"},
                color_discrete_map={
                    "punteggio_base": "#3B82F6",
                    "bonus_modificatore": "#22C55E",
                },
                text_auto=".2f",
            )
            fig.update_layout(
                barmode="stack",
                margin={"l": 20, "r": 20, "t": 20, "b": 20},
                yaxis_range=[max(0.0, float(mod_df["punteggio_base"].min()) - 4.0), float(mod_df["punteggio_atteso"].max()) + 2.5],
                legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
            )
            style_plotly_figure(fig, height=320)
            st.plotly_chart(fig, width="stretch")

    with editor_container:
        col_btn, col_info = st.columns([1.4, 3.0])
        with col_btn:
            if st.button("💾 Salva impostazioni weekend", key=f"save_weekend_btn_{active_team}", width="stretch"):
                rules_to_save = {
                    "use_captain": bool(use_captain),
                    "captain_rule": selected_captain_rule,
                    "captain_name": chosen_captain if use_captain else None,
                    "vice_captain_name": chosen_vice if use_captain else None,
                    "use_switch": bool(use_switch),
                    "switch_pair": list(chosen_switch_pair) if (use_switch and chosen_switch_pair) else None,
                }
                if is_demo_mode:
                    st.session_state[demo_rules_key] = rules_to_save
                    st.session_state[f"demo_prob_ov_{active_team}"] = probabili_override
                    if p_start_override is not None:
                        st.session_state[f"demo_pstart_ov_{active_team}"] = p_start_override
                    st.session_state[f"demo_presets_{active_team}"] = preset_overrides
                    st.info("🧪 Impostazioni weekend salvate nella sessione Demo (nessun file modificato).")
                else:
                    saved_path = save_probabili_weekend(
                        probabili_override,
                        matchup_overrides=preset_overrides,
                        p_start_overrides=p_start_override,
                        league_rules=rules_to_save if (use_captain or use_switch or saved_rules.get("use_captain") or saved_rules.get("use_switch")) else None,
                    )
                    st.success(f"Impostazioni weekend salvate in `{saved_path.name}`.")
        with col_info:
            st.caption(
                "Le modifiche in tabella aggiornano immediatamente il campo tattico, la formazione e la simulazione Monte Carlo sopra. "
                "Lascia `Auto` per usare il moltiplicatore calcolato dal calendario."
            )
