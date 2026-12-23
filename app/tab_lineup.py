"""Tab Lineup — Formazione OLED (Card Moduli, Campo Tattico, Panchina 4-col, Elenco FVA/XTIT) + Monte Carlo."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.app_context import go_to_tab
from app.ui_theme import (
    ROLE_PILL_LABELS,
    build_elenco_player_row_html,
    render_alert_card,
    render_bench_grid,
    render_dark_tactical_pitch,
    render_empty_state,
    render_module_selector_cards,
    render_oled_kpi_grid,
    render_role_group_header,
    render_scout_player_list,
    style_plotly_figure,
)
from engine.injuries import DEFAULT_INFORTUNI_PATH, is_definitely_unavailable, load_injuries
from engine.lineup_optimizer import extract_team_player_names, optimize_weekend_lineup
from engine.probable_lineups import (
    apply_availability_to_session_overrides,
    build_availability_overrides,
    fetch_probable_lineups_online,
)
from engine.share_cards import render_lineup_share_png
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


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        out = float(val)
    except (TypeError, ValueError):
        return default
    return default if pd.isna(out) else out


def _render_elenco_subview(roster_view: pd.DataFrame) -> None:
    """Mostra l'intera rosa raggruppata per ruolo con 2 box metrici fissi: `FVA` e `XTIT`."""
    if roster_view.empty:
        render_empty_state("", "Rosa vuota", "Aggiungi giocatori alla rosa per visualizzare l'elenco.")
        return

    work = roster_view.copy()
    fva_col = "xFM_match" if "xFM_match" in work.columns else "xFM"
    work["_fva"] = pd.to_numeric(work.get(fva_col, 0.0), errors="coerce").fillna(0.0)

    for role in ROLE_ORDER:
        sub = work[work["R"].astype(str).str.upper() == role].sort_values("_fva", ascending=False)
        if sub.empty:
            continue
        render_role_group_header(role, len(sub))
        rows_html: list[str] = []
        for rec in sub.to_dict(orient="records"):
            badges: list[str] = []
            if bool(rec.get("diffidato", False)):
                badges.append("DIFF")
            st_inf = str(rec.get("stato_infermeria", "Disponibile") or "Disponibile")
            if st_inf != "Disponibile":
                badges.append("IND")
            if str(rec.get("rigorista_badge", "") or "").strip():
                badges.append("RIG")

            fva_val = _safe_float(rec.get(fva_col), 0.0)
            xtit_raw = rec.get("p_start", rec.get("p_voto", 0.0))
            xtit_pct = int(round(max(0.0, min(1.0, _safe_float(xtit_raw, 0.0))) * 100.0))

            rows_html.append(
                build_elenco_player_row_html(
                    nome=str(rec.get("Nome", "—")),
                    ruolo=role,
                    squadra=str(rec.get("Squadra", "—")),
                    fva_val=f"{fva_val:.2f}",
                    xtit_val=f"{xtit_pct}%",
                    badges=badges,
                )
            )
        render_scout_player_list(rows_html)


def render_tab_lineup(
    master_df: pd.DataFrame,
    roster_data: dict[str, Any],
    active_team: str,
    modificatore_difesa: bool,
    calendario_path: Path | str = DEFAULT_CALENDARIO_PATH,
    is_demo_mode: bool = False,
    next_g: int | None = None,
    show_header: bool = True,
    infortuni_path: Path | str | None = DEFAULT_INFORTUNI_PATH,
) -> None:
    """Renderizza la vista Formazione OLED: card moduli, campo tattico, panchina 4-col, Elenco e MC."""
    if show_header:
        g_suffix = f" · {int(next_g)}ª Giornata" if next_g is not None else ""
        st.subheader(f"Formazione Weekend — {active_team}{g_suffix}")

    calendario_df = load_calendario_quote(calendario_path)
    cal_meta = get_calendario_metadata(calendario_df)

    # Sotto-selettore sottolineato: Formazione | Elenco + barra azioni compatta
    c_sub, c_cal, c_sync, c_png = st.columns([2.2, 1.55, 1.35, 1.35], vertical_alignment="center")
    with c_sub:
        subview = st.radio(
            "Modalità Formazione",
            options=["Formazione", "Elenco"],
            index=0,
            horizontal=True,
            key=f"lineup_subview_{active_team}",
            label_visibility="collapsed",
        )
    with c_cal:
        st.button(
            "📅 Calendario & Portieri",
            key=f"lineup_open_calendar_btn_{active_team}",
            width="stretch",
            on_click=go_to_tab,
            args=("Scout",),
            kwargs={"pending_scout_view": "Calendario"},
        )
    with c_sync:
        sync_clicked = st.button(
            "🔄 Sync Probabili",
            key=f"lineup_sync_probabili_btn_{active_team}",
            width="stretch",
            disabled=(subview == "Elenco"),
        )
    with c_png:
        png_placeholder = st.empty()

    # Regole Lega Opzionali (Capitano / Switch)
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

    # ── Sync 1-Click Probabili Formazioni & Squalificati/Indisponibili ──────
    sync_ov_key = f"weekend_synced_ov_{active_team}"
    sync_meta_key = f"weekend_sync_meta_{active_team}"
    sync_ver_key = f"weekend_sync_ver_{active_team}"
    manual_keys_key = f"weekend_manual_keys_{active_team}"

    if sync_clicked:
        inj_df = pd.DataFrame()
        if infortuni_path is not None:
            try:
                inj_df = load_injuries(infortuni_path)
            except Exception:
                inj_df = pd.DataFrame()
        ext_status: dict[str, dict[str, Any]] = {}
        if not is_demo_mode:
            squadre_rosa = sorted(
                {str(s).strip() for s in roster_view["Squadra"].dropna().astype(str).tolist() if str(s).strip()}
            )
            ext_status = fetch_probable_lineups_online(teams=squadre_rosa)
        sync_res = build_availability_overrides(
            roster_view,
            injuries_df=inj_df,
            external_status=ext_status,
        )
        existing_ov = dict(st.session_state.get(sync_ov_key) or {})
        manual_keys = set(st.session_state.get(manual_keys_key) or set())
        merged_ov = apply_availability_to_session_overrides(
            existing_ov,
            sync_res["p_voto_overrides"],
            manual_keys=manual_keys,
            preserve_manual=True,
        )
        st.session_state[sync_ov_key] = merged_ov
        st.session_state[sync_meta_key] = sync_res
        st.session_state[sync_ver_key] = int(st.session_state.get(sync_ver_key, 0)) + 1
        sum_info = sync_res["summary"]
        st.toast(
            f"Sync completato: {sum_info['unavailable_count']} indisp., "
            f"{sum_info['doubtful_count']} in dubbio/ballottaggio."
        )

    active_synced_ov: dict[str, float] = dict(st.session_state.get(sync_ov_key) or {})
    if active_synced_ov and not roster_view.empty:
        roster_view = roster_view.copy()
        for nm_k, pv_v in active_synced_ov.items():
            mask_nm = roster_view["Nome"].astype(str).str.strip() == nm_k
            if mask_nm.any():
                roster_view.loc[mask_nm, "p_voto"] = float(pv_v)
                if "p_start" in roster_view.columns:
                    roster_view.loc[mask_nm, "p_start"] = roster_view.loc[mask_nm, "p_start"].clip(upper=float(pv_v))

    sync_ver = int(st.session_state.get(sync_ver_key, 0))

    # Sotto-vista Elenco: immediata e pulita (senza attendere Monte Carlo)
    if subview == "Elenco":
        _render_elenco_subview(roster_view)
        return

    # Contenitori ordinati: 1) Sync banner + Card Moduli + Campo + Panchina 4-col -> 2) Expander MC & Editor
    sync_banner_slot = st.empty()
    main_slot = st.container()
    mc_expander = st.expander("Analisi Monte Carlo & Editor Weekend", expanded=False)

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

    editor_dict: dict[str, Any] = {
        "R": roster_view["R"].astype(str).values,
        "Nome": roster_view["Nome"].astype(str).values,
        "Inf.": roster_view["infermeria_badge"].astype(str).values,
        "Partita": roster_view["avversario"].astype(str).values,
        "xFM": roster_view["xFM"].round(2).values,
        "Mult.": roster_view["moltiplicatore_auto"].round(3).values,
        "p_voto": roster_view["p_voto"].round(2).values,
    }

    with mc_expander:
        if cal_meta["disponibile"]:
            g_label = f"Giornata {cal_meta['giornata']}" if cal_meta["giornata"] is not None else "Prossima Giornata"
            st.caption(
                f"Matchup **{g_label} — {cal_meta['fonte']}** "
                f"({cal_meta['num_partite']} partite, moltiplicatori automatici attivi)"
            )
        else:
            st.caption(
                "Nessun calendario matchup caricato (`data/raw/calendario_quote.csv` assente): "
                "moltiplicatore automatico neutro (`1.00`)."
            )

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

        mc_results_slot = st.container()
        st.divider()
        st.markdown("#### Impostazioni Weekend & Ballottaggi")
        st.caption("Modifica `p_voto` o sovrascrivi `Matchup` per aggiornare formazione e simulazione in tempo reale.")
        edited_df = st.data_editor(
            editor_df,
            hide_index=True,
            disabled=["R", "Nome", "Inf.", "Partita", "xFM", "Mult."],
            column_config=col_cfg,
            height=340,
            width="stretch",
            key=f"weekend_editor_{active_team}_{int(use_switch)}_{inj_sig}_{sync_ver}",
        )

    # Traccia eventuali modifiche manuali dell'utente su p_voto
    manual_keys_set: set[str] = set(st.session_state.get(manual_keys_key) or set())
    for orig_r, edit_r in zip(editor_df.to_dict(orient="records"), edited_df.to_dict(orient="records")):
        nm_e = str(edit_r["Nome"]).strip()
        if abs(float(edit_r["p_voto"]) - float(orig_r["p_voto"])) > 1e-4:
            manual_keys_set.add(nm_e)
    st.session_state[manual_keys_key] = manual_keys_set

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
        with main_slot:
            st.warning(
                f"Impossibile calcolare la formazione per **{active_team}**: {exc} "
                "Completa la rosa in **Rosa → Gestisci giocatori**."
            )
        return

    # Mappa rigoristi per il campo tattico
    penalty_lookup: dict[str, int] = {}
    if "rigorista_ordine" in master_df.columns:
        pen_df = master_df[pd.to_numeric(master_df["rigorista_ordine"], errors="coerce").fillna(0) == 1]
        penalty_lookup = {str(n).strip(): 1 for n in pen_df["Nome"].astype(str).tolist()}

    recommended_mod = str(result["modulo"])
    mod_state_key = f"lineup_selected_mod_{active_team}"
    stored_mod = str(st.session_state.get(mod_state_key) or recommended_mod)
    classifica_moduli = list(result.get("classifica_moduli") or [])
    moduli_dettaglio = dict(result.get("moduli_dettaglio") or {})

    with main_slot:
        # 1. Selettore Moduli a Card Orizzontali (top 5)
        active_mod = render_module_selector_cards(
            modules=classifica_moduli,
            recommended_module=recommended_mod,
            selected_module=stored_mod,
            key_prefix=active_team,
        )

        # Seleziona i dati del modulo scelto dall'utente (read-only da moduli_dettaglio)
        active_res: dict[str, Any] = (
            moduli_dettaglio[active_mod]
            if active_mod in moduli_dettaglio
            else result
        )

        # 2. Campo Tattico Dark completo (11 titolari)
        starters_df = pd.DataFrame(active_res["titolari"])
        tot_xfm_xi = (
            float(pd.to_numeric(starters_df["xFM_match"], errors="coerce").fillna(0.0).sum())
            if "xFM_match" in starters_df.columns
            else 0.0
        )

        chosen_switch_pair: tuple[str, str] | None = result.get("active_switch_pair") if (use_switch and active_mod == recommended_mod) else None
        chosen_captain: str | None = result.get("active_captain") if (use_captain and active_mod == recommended_mod) else None
        chosen_vice: str | None = result.get("active_vice_captain") if (use_captain and active_mod == recommended_mod) else None

        render_dark_tactical_pitch(
            starters_by_role=starters_df,
            subtitle=f"xFM TOT {tot_xfm_xi:.2f}",
            formation_str=active_mod,
            total_xfm=tot_xfm_xi,
            captain_name=chosen_captain if use_captain else None,
            vice_name=chosen_vice if use_captain else None,
            switch_starter=chosen_switch_pair[0] if (use_switch and chosen_switch_pair) else None,
            penalty_lookup=penalty_lookup,
        )

        # 3. Sezione Panchina (griglia OLED 4 colonne)
        st.markdown('<div class="q-home-section-title">Panchina</div>', unsafe_allow_html=True)
        render_bench_grid(active_res.get("panchina_ordinata") or [])

    # Banner compatto alert sync sopra il campo (solo se rilevati indisponibili/ballottaggi)
    sync_meta = st.session_state.get(sync_meta_key)
    if isinstance(sync_meta, dict) and sync_meta.get("alerts"):
        alerts_all = [a for a in sync_meta["alerts"] if a.get("severity") in ("danger", "warning")]
        if alerts_all:
            xi_names = {str(t.get("nome", "")).strip().lower() for t in active_res.get("titolari") or []}
            xi_alerts = [a for a in alerts_all if str(a.get("nome", "")).strip().lower() in xi_names]
            n_unav = sum(1 for a in alerts_all if a.get("severity") == "danger")
            n_doubt = sum(1 for a in alerts_all if a.get("severity") == "warning")
            parts_msg: list[str] = []
            if n_unav > 0:
                parts_msg.append(f"{n_unav} indisponibil{'e' if n_unav == 1 else 'i'}")
            if n_doubt > 0:
                parts_msg.append(f"{n_doubt} in dubbio/ballottaggio")
            xi_note = f" ({len(xi_alerts)} negli 11 titolari)" if xi_alerts else ""
            names_preview = ", ".join(str(a["nome"]) for a in (xi_alerts or alerts_all)[:4])
            sync_banner_slot.markdown(
                '<div class="q-sync-banner">'
                f'<strong>⚠️ {" e ".join(parts_msg)} rilevati{xi_note} — p_voto aggiornato</strong>'
                f'<span class="q-sync-banner-sub">{names_preview}</span>'
                "</div>",
                unsafe_allow_html=True,
            )

    # Pulsante download Card PNG WhatsApp sul modulo attualmente selezionato
    g_for_png = int(next_g) if next_g is not None else int(cal_meta.get("giornata") or 1)
    league_nm_png = str(roster_data.get("nome_lega") or roster_data.get("league_name") or "")
    lineup_png_bytes = render_lineup_share_png(
        team_name=active_team,
        league_name=league_nm_png,
        giornata=g_for_png,
        modulo=active_mod,
        starters=active_res.get("titolari") or [],
        bench=active_res.get("panchina_ordinata") or [],
        xfm_total=tot_xfm_xi,
    )
    with png_placeholder:
        st.download_button(
            "📤 Condividi PNG",
            data=lineup_png_bytes,
            file_name=f"formazione_G{g_for_png}_{active_mod}.png",
            mime="image/png",
            key=f"lineup_share_png_btn_{active_team}",
            width="stretch",
        )

    # 4. Pannello Analisi Monte Carlo, Alert, Tabella 11 Titolari & Salvataggio Weekend
    needs_mc_resim = False
    with mc_results_slot:
        if use_switch or use_captain:
            opt_cols = st.columns(2 if (use_switch and use_captain) else 1)
            col_cursor = 0
            if use_switch:
                with opt_cols[col_cursor]:
                    col_cursor += 1
                    st.markdown("#### Switch Consigliato")
                    sw_rec = result.get("switch_recommendation") or {}
                    no_sw_label = "Nessuno (disattivato)"
                    sw_options: list[str] = [no_sw_label]
                    label_to_pair: dict[str, tuple[str, str] | None] = {no_sw_label: None}
                    for st_p in active_res["titolari"]:
                        r_st = st_p["ruolo"]
                        for bn_p in active_res["panchina"].get(r_st, []):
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
                        key=f"switch_pair_select_{active_team}_{active_mod}",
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
                            f"`Δ P(≥66) {sw_rec['delta_p66'] * 100:+.1f}%`)."
                        )
                    else:
                        best_d = float(sw_rec.get("delta_expected_points", 0.0))
                        st.caption(f"Nessuna coppia supera `+0.05` pt (miglior Δ: `{best_d:+.2f}` pt).")

            if use_captain:
                with opt_cols[col_cursor]:
                    st.markdown("#### Capitano & Vice Consigliati")
                    cap_rec = result.get("captain_recommendation") or {}
                    starter_names = [t["nome"] for t in active_res["titolari"]]
                    c_idx = starter_names.index(chosen_captain) if chosen_captain in starter_names else 0
                    cs1, cs2 = st.columns(2)
                    with cs1:
                        sel_cap = st.selectbox(
                            "© Capitano",
                            options=starter_names,
                            index=c_idx,
                            key=f"captain_select_{active_team}_{active_mod}",
                        )
                    vice_opts = [n for n in starter_names if n != sel_cap] or starter_names
                    v_idx = vice_opts.index(chosen_vice) if chosen_vice in vice_opts else 0
                    with cs2:
                        sel_vice = st.selectbox(
                            "VC Vicecapitano",
                            options=vice_opts,
                            index=v_idx,
                            key=f"vice_select_{active_team}_{active_mod}",
                        )
                    if sel_cap != chosen_captain or sel_vice != chosen_vice:
                        chosen_captain = str(sel_cap)
                        chosen_vice = str(sel_vice)
                        needs_mc_resim = True
                    st.caption(
                        f"Coppia ottimale: **© {cap_rec.get('best_captain', '—')}** / "
                        f"**VC {cap_rec.get('best_vice', '—')}**"
                    )

        mc = active_res.get("monte_carlo")
        if needs_mc_resim:
            enriched_for_mc = enrich_with_matchup(
                master_df,
                calendario_df=calendario_df,
                probabili_override=probabili_override,
                p_start_override=p_start_override,
                multiplier_override=multiplier_override,
            )
            mc = simulate_lineup_monte_carlo(
                lineup_dict=active_res,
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

        if active_res.get("alert_rischio"):
            for a in active_res["alert_rischio"]:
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

        if isinstance(mc, dict):
            render_oled_kpi_grid(
                [
                    {"label": "Media MC", "value": f"{mc['mean']:.2f}", "sub": f"Dev. std σ = {mc['std']:.2f} pt"},
                    {"label": "P(≥ 78 · 3+ gol)", "value": f"{mc['prob_78'] * 100:.1f}%", "sub": f"P(≥66) {mc['prob_66'] * 100:.1f}%"},
                    {"label": "Range P10–P90", "value": f"{mc['p10']:.1f}–{mc['p90']:.1f}", "sub": f"Mod. +{active_res['bonus_modificatore']:.2f}"},
                    {
                        "label": "Rischio in 10",
                        "value": f"{mc['prob_in_10'] * 100:.1f}%",
                        "sub": "Copertura sicura" if mc["prob_in_10"] < 0.05 else "Attenzione panchina",
                    },
                ],
                cols=4,
            )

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
            for x_val, label, color in [
                (66.0, "66 (1 gol)", "#34D399"),
                (72.0, "72 (2 gol)", "#06B6D4"),
                (78.0, "78 (3 gol)", "#C084FC"),
            ]:
                fig_mc.add_vline(
                    x=x_val,
                    line_width=1.8,
                    line_dash="dash",
                    line_color=color,
                    annotation_text=label,
                    annotation_position="top",
                    annotation_font_color=color,
                )
            fig_mc.update_layout(
                margin={"l": 20, "r": 20, "t": 30, "b": 25},
                xaxis_title="Punteggio Totale Fantacalcio",
                yaxis_title="Densità",
                showlegend=False,
            )
            style_plotly_figure(fig_mc, height=300)
            st.plotly_chart(fig_mc, width="stretch")

        st.markdown(f"#### 11 Titolari ({active_mod})")
        tit_raw = pd.DataFrame(active_res["titolari"]).copy()
        tit_raw["ruolo"] = tit_raw["ruolo"].astype(str).map(lambda r: ROLE_PILL_LABELS.get(r, r))
        tit_df = tit_raw[["ruolo", "nome", "avversario", "xFM_match", "p_voto", "contributo_atteso"]].rename(
            columns={
                "ruolo": "R",
                "nome": "Giocatore",
                "avversario": "Opp.",
                "xFM_match": "xFM",
                "p_voto": "p_v",
                "contributo_atteso": "Contr.",
            }
        )
        st.dataframe(
            tit_df,
            hide_index=True,
            width="stretch",
            column_config={
                "R": st.column_config.TextColumn("R", width="small"),
                "xFM": st.column_config.NumberColumn("xFM", format="%.2f"),
                "p_v": st.column_config.NumberColumn("p_v", format="%.2f"),
                "Contr.": st.column_config.NumberColumn("Contr.", format="%.2f"),
            },
        )

        mod_df = pd.DataFrame(classifica_moduli)
        if not mod_df.empty and "mc_mean" in mod_df.columns:
            st.markdown("#### Confronto Tutti i 7 Moduli Classic")
            comp_df = pd.DataFrame(
                {
                    "Modulo": mod_df["modulo"],
                    "Atteso": mod_df["punteggio_atteso"].round(2),
                    "Media MC": mod_df["mc_mean"].round(2),
                    "P10": mod_df["p10"].round(1),
                    "P90": mod_df["p90"].round(1),
                    "P(≥66)": (mod_df["prob_66"] * 100.0).round(1).map(lambda v: f"{v:.1f}%"),
                    "P(≥72)": (mod_df["prob_72"] * 100.0).round(1).map(lambda v: f"{v:.1f}%"),
                    "P(≥78)": (mod_df["prob_78"] * 100.0).round(1).map(lambda v: f"{v:.1f}%"),
                    "Gol Attesi": mod_df["expected_goals"].round(2),
                }
            )
            st.dataframe(comp_df, hide_index=True, width="stretch")

    with mc_expander:
        sb_c1, sb_c2 = st.columns([2.2, 1.0])
        with sb_c1:
            save_clicked = st.button("Salva impostazioni weekend", key=f"save_weekend_btn_{active_team}", width="stretch")
        with sb_c2:
            if st.button("Ripristina sync", key=f"lineup_reset_sync_btn_{active_team}", width="stretch"):
                st.session_state.pop(sync_ov_key, None)
                st.session_state.pop(sync_meta_key, None)
                st.session_state.pop(manual_keys_key, None)
                st.session_state[sync_ver_key] = sync_ver + 1
                st.toast("Override sync ripristinati.")
                st.rerun()
        if save_clicked:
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
                st.info("Impostazioni weekend salvate nella sessione Demo (nessun file modificato).")
            else:
                saved_path = save_probabili_weekend(
                    probabili_override,
                    matchup_overrides=preset_overrides,
                    p_start_overrides=p_start_override,
                    league_rules=rules_to_save if (use_captain or use_switch or saved_rules.get("use_captain") or saved_rules.get("use_switch")) else None,
                )
                st.success(f"Impostazioni weekend salvate in `{saved_path.name}`.")
