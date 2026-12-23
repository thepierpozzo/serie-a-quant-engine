"""Interfaccia OLED Setup Guidato & Centro Dati (3 step Drag & Drop)."""

from __future__ import annotations

import hashlib
import html
import io
from pathlib import Path
from typing import Callable

import streamlit as st

from app.session_profile import load_profile, update_manager_name
from app.ui_theme import render_hero_header
from engine.roster_importer import parse_rosters_excel
from engine.setup_wizard import (
    get_setup_status,
    inspect_and_save_listone,
    inspect_and_save_roster_excel,
    inspect_and_save_voti_files,
    run_weekly_pipeline_in_app,
    save_manual_quick_league,
)


def _bytes_sig(filename: str, data: bytes) -> str:
    return f"{filename}:{len(data)}:{hashlib.sha256(data).hexdigest()[:16]}"


def _render_step_card_header(step_num: int, title: str, desc: str, done: bool) -> None:
    num_cls = "q-wizard-step-num q-wizard-step-num-ok" if done else "q-wizard-step-num"
    num_txt = "✓" if done else str(step_num)
    st.markdown(
        f"""
<div class="q-wizard-card">
  <div class="q-wizard-card-head">
    <span class="{num_cls}">{num_txt}</span>
    <span class="q-wizard-card-title">{html.escape(title)}</span>
  </div>
  <p class="q-wizard-card-desc">{html.escape(desc)}</p>
</div>
        """,
        unsafe_allow_html=True,
    )


def _save_wizard_name(is_demo: bool, profile_path: Path) -> None:
    name = str(st.session_state.get("wizard_manager_name", "") or "").strip()
    if name:
        update_manager_name(is_demo, name, profile_path)


def render_setup_wizard(
    data_dir: Path,
    *,
    opened_from_dashboard: bool = False,
    is_demo_env_forced: bool = False,
    on_pipeline_complete: Callable[[], None] | None = None,
) -> None:
    """Mostra il Setup Guidato & Centro Dati OLED a 3 step con Drag & Drop integrale."""
    top_left, top_right = st.columns([4.2, 1.4], vertical_alignment="center")
    with top_left:
        render_hero_header(
            title="Setup Guidato & Centro Dati",
            subtitle="Configura listone, voti giornate e lega con Drag & Drop — zero terminale, zero rinomina file.",
            matchday_label="v4.2",
            is_demo=is_demo_env_forced,
        )
    with top_right:
        if opened_from_dashboard:
            if st.button(
                "Torna alla Dashboard",
                key="wizard_back_to_dashboard_btn",
                width="stretch",
            ):
                st.session_state["open_setup_wizard"] = False
                st.rerun()
        else:
            if st.button(
                "Esplora prima con dati Demo",
                key="wizard_explore_demo_btn",
                width="stretch",
            ):
                st.session_state["wizard_explore_demo"] = True
                st.rerun()

    if is_demo_env_forced:
        st.info(
            "Modalità Demo forzata tramite variabile d'ambiente (`QUANT_DEMO_MODE=1`): "
            "puoi esplorare il Setup Guidato, mentre l'elaborazione live è disattivata."
        )

    raw_dir = data_dir / "raw"
    rosters_dir = data_dir / "rosters"
    profile_path = rosters_dir / "user_profile.json"

    # Nome Fantallenatore (profilo locale; in Demo forzata solo in sessione)
    st.text_input(
        "Nome Fantallenatore",
        value=str(load_profile(is_demo_env_forced, profile_path).get("manager_name") or ""),
        placeholder="Come ti chiami, Mister?",
        key="wizard_manager_name",
        on_change=_save_wizard_name,
        args=(is_demo_env_forced, profile_path),
    )

    status = get_setup_status(data_dir)

    # Barra di stato superiore (3 pillole step)
    s1_cls = "q-wizard-step-pill q-wizard-step-ok" if status["has_listone"] else "q-wizard-step-pill q-wizard-step-pending"
    if status["has_listone"] and not is_demo_env_forced:
        s1_meta = str(status["listone_source_label"] or "Listone presente")
        if status["listone_players_count"] > 0:
            s1_meta += f" · {status['listone_players_count']} gioc."
    elif status["has_listone"]:
        s1_meta = "Pronto"
    else:
        s1_meta = "Da caricare"

    s2_cls = "q-wizard-step-pill q-wizard-step-ok" if status["voti_count"] > 0 else "q-wizard-step-pill q-wizard-step-pending"
    if status["voti_count"] > 0:
        rng = f" ({status['voti_giornate_range']})" if status["voti_giornate_range"] else ""
        s2_meta = f"{status['voti_count']} giornate{rng}"
    else:
        s2_meta = "0 giornate"

    s3_cls = "q-wizard-step-pill q-wizard-step-ok" if status["rosters_count"] > 0 else "q-wizard-step-pill q-wizard-step-pending"
    if status["rosters_count"] > 0:
        lbl = "lega pronta" if status["rosters_count"] == 1 else "leghe pronte"
        s3_meta = f"{status['rosters_count']} {lbl}"
    else:
        s3_meta = "Da configurare"

    st.markdown(
        f"""
<div class="q-wizard-steps">
  <div class="{s1_cls}">
    <span class="q-wizard-step-title">1. Listone</span>
    <span class="q-wizard-step-meta">{html.escape(s1_meta)}</span>
  </div>
  <div class="{s2_cls}">
    <span class="q-wizard-step-title">2. Voti Giornate</span>
    <span class="q-wizard-step-meta">{html.escape(s2_meta)}</span>
  </div>
  <div class="{s3_cls}">
    <span class="q-wizard-step-title">3. La tua Lega</span>
    <span class="q-wizard-step-meta">{html.escape(s3_meta)}</span>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )

    # ── STEP 1: LISTONE ─────────────────────────────────────────────────────
    _render_step_card_header(
        1,
        "Listone Calciatori",
        "Scarica il file Excel Statistiche (o Quotazioni) da Fantacalcio.it oppure il Listone da FantaMaster. Verrà riconosciuto e salvato automaticamente.",
        done=bool(status["has_listone"]),
    )
    up_listone = st.file_uploader(
        "Trascina qui il file Listone (.xlsx o .xls)",
        type=["xlsx", "xls"],
        key="wizard_listone_uploader",
        disabled=is_demo_env_forced,
    )
    if up_listone is not None and not is_demo_env_forced:
        raw_bytes = up_listone.getvalue()
        sig = _bytes_sig(up_listone.name, raw_bytes)
        if st.session_state.get("wizard_last_listone_sig") != sig:
            try:
                res = inspect_and_save_listone(raw_bytes, up_listone.name, raw_dir=raw_dir)
                st.session_state["wizard_listone_result"] = res
                st.session_state["wizard_listone_error"] = None
                st.session_state["wizard_last_listone_sig"] = sig
                status = get_setup_status(data_dir)
            except Exception as exc:
                st.session_state["wizard_listone_result"] = None
                st.session_state["wizard_listone_error"] = str(exc)
                st.session_state["wizard_last_listone_sig"] = sig

    listone_err = st.session_state.get("wizard_listone_error")
    listone_res = st.session_state.get("wizard_listone_result")
    if listone_err:
        st.error(f"Errore file listone: {listone_err}")
    elif isinstance(listone_res, dict):
        st.markdown(
            f'<div class="q-wizard-feedback-ok">'
            f'Listone salvato: <strong>{html.escape(str(listone_res["format_label"]))}</strong> · '
            f'{int(listone_res["players_count"])} calciatori · {int(listone_res["teams_count"])} squadre.'
            f"</div>",
            unsafe_allow_html=True,
        )
        if listone_res.get("warning"):
            st.markdown(
                f'<div class="q-wizard-feedback-warn">{html.escape(str(listone_res["warning"]))}</div>',
                unsafe_allow_html=True,
            )

    # ── STEP 2: VOTI GIORNATE ───────────────────────────────────────────────
    _render_step_card_header(
        2,
        "Voti Giornate",
        "Trascina insieme tutti i file Voti Giornata (.xlsx) dall'inizio stagione, oppure solo l'ultima giornata per l'aggiornamento settimanale. Il numero giornata viene estratto da solo.",
        done=bool(status["voti_count"] > 0),
    )
    up_voti_list = st.file_uploader(
        "Trascina uno o più file Voti Giornate (.xlsx)",
        type=["xlsx"],
        accept_multiple_files=True,
        key="wizard_voti_uploader",
        disabled=is_demo_env_forced,
    )
    if up_voti_list and not is_demo_env_forced:
        batch_payload = [(vf.name, vf.getvalue()) for vf in up_voti_list]
        batch_sig = "|".join(_bytes_sig(nm, b) for nm, b in batch_payload)
        if st.session_state.get("wizard_last_voti_sig") != batch_sig:
            voti_res = inspect_and_save_voti_files(batch_payload, raw_dir=raw_dir)
            st.session_state["wizard_voti_result"] = voti_res
            st.session_state["wizard_last_voti_sig"] = batch_sig
            status = get_setup_status(data_dir)

    voti_res = st.session_state.get("wizard_voti_result")
    if isinstance(voti_res, dict):
        if voti_res["saved_count"] > 0:
            g_labels = ", ".join(f"G{g}" for g in voti_res["giornate_detected"])
            st.markdown(
                f'<div class="q-wizard-feedback-ok">'
                f'Salvate <strong>{int(voti_res["saved_count"])}</strong> giornate: {html.escape(g_labels)}.'
                f"</div>",
                unsafe_allow_html=True,
            )
        for warn in voti_res.get("warnings", []):
            st.markdown(
                f'<div class="q-wizard-feedback-warn">{html.escape(str(warn))}</div>',
                unsafe_allow_html=True,
            )

    if status["voti_giornate"]:
        pills_html = "".join(
            f'<span class="q-matchday-pill">G{g}</span>' for g in status["voti_giornate"]
        )
        st.markdown(
            f'<div class="q-matchday-pills">{pills_html}</div>',
            unsafe_allow_html=True,
        )

    # ── STEP 3: LA TUA LEGA ─────────────────────────────────────────────────
    _render_step_card_header(
        3,
        "La tua Lega",
        "Importa direttamente l'Excel delle rose scaricato da Leghe Fantacalcio oppure crea subito una lega manuale da completare in Tab 2.",
        done=bool(status["rosters_count"] > 0),
    )
    league_mode = st.radio(
        "Modalità configurazione lega",
        options=["Carica Excel Rose", "Crea Lega Manuale"],
        horizontal=True,
        label_visibility="collapsed",
        key="wizard_league_mode",
    )

    league_slot = st.empty()
    with league_slot.container(key=f"wizard_league_box_{league_mode}"):
        if league_mode == "Carica Excel Rose":
            excel_league_name = st.text_input(
                "Nome lega (opzionale)",
                placeholder="Es. Lega Amici",
                key="wizard_excel_league_name",
                disabled=is_demo_env_forced,
            )
            up_roster_xlsx = st.file_uploader(
                "Trascina il file Excel delle Rose (.xlsx o .xls)",
                type=["xlsx", "xls"],
                key="wizard_roster_uploader",
                disabled=is_demo_env_forced,
            )
            if up_roster_xlsx is not None and not is_demo_env_forced:
                raw_roster_bytes = up_roster_xlsx.getvalue()
                try:
                    preview = parse_rosters_excel(
                        excel_source=io.BytesIO(raw_roster_bytes),
                        nome_lega=excel_league_name.strip() or None,
                    )
                    preview_teams = list(preview.get("rose", {}).keys())
                    preview_players = sum(len(pl) for pl in preview.get("rose", {}).values())
                    st.markdown(
                        f'<div class="q-wizard-feedback-ok">'
                        f'Anteprima valida: <strong>{len(preview_teams)}</strong> squadre · '
                        f'<strong>{preview_players}</strong> calciatori rilevati.'
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                    if st.button(
                        "Salva Lega",
                        type="primary",
                        key="wizard_save_excel_league_btn",
                        width="stretch",
                    ):
                        saved = inspect_and_save_roster_excel(
                            file_bytes=raw_roster_bytes,
                            filename=up_roster_xlsx.name,
                            rosters_dir=rosters_dir,
                            league_name=excel_league_name.strip() or None,
                        )
                        st.session_state["wizard_last_saved_league"] = saved["league_slug"]
                        st.success(
                            f"Lega '{saved['league_name']}' salvata ({saved['teams_count']} squadre, "
                            f"{saved['players_count']} calciatori)."
                        )
                        st.rerun()
                except Exception as exc:
                    st.error(f"Impossibile leggere il file Excel delle rose: {exc}")
        else:
            c_name, c_mod = st.columns([2.2, 1.0], vertical_alignment="bottom")
            with c_name:
                manual_league_name = st.text_input(
                    "Nome della nuova lega",
                    value="Lega Principale",
                    key="wizard_manual_league_name",
                    disabled=is_demo_env_forced,
                )
            with c_mod:
                manual_mod_dif = st.toggle(
                    "Modificatore Difesa",
                    value=True,
                    key="wizard_manual_mod_difesa",
                    disabled=is_demo_env_forced,
                )
            c_cnt, c_bud = st.columns(2)
            with c_cnt:
                manual_team_count = int(
                    st.radio(
                        "Numero squadre",
                        options=[6, 8, 10, 12],
                        index=1,
                        horizontal=True,
                        key="wizard_manual_team_count",
                        disabled=is_demo_env_forced,
                    )
                )
            with c_bud:
                manual_budget = int(
                    st.radio(
                        "Budget iniziale",
                        options=[250, 350, 500],
                        index=2,
                        horizontal=True,
                        key="wizard_manual_budget",
                        disabled=is_demo_env_forced,
                    )
                )

            team_inputs: list[str] = []
            t_cols = st.columns(2)
            for idx in range(manual_team_count):
                with t_cols[idx % 2]:
                    t_val = st.text_input(
                        f"Squadra {idx + 1}",
                        value=f"Squadra {idx + 1}",
                        key=f"wizard_manual_team_{idx}",
                        disabled=is_demo_env_forced,
                    )
                    team_inputs.append(t_val.strip())

            valid_user_opts = [t for t in team_inputs if t] or ["Squadra 1"]
            manual_user_team = st.selectbox(
                "La tua squadra",
                options=valid_user_opts,
                index=0,
                key="wizard_manual_user_team",
                disabled=is_demo_env_forced,
            )
            if st.button(
                "Crea e Salva Lega",
                type="primary",
                key="wizard_create_manual_league_btn",
                width="stretch",
                disabled=is_demo_env_forced,
            ):
                try:
                    saved = save_manual_quick_league(
                        league_name=manual_league_name,
                        team_names=team_inputs,
                        initial_budget=manual_budget,
                        rosters_dir=rosters_dir,
                        modificatore_difesa=manual_mod_dif,
                        user_team=manual_user_team,
                    )
                    st.session_state["wizard_last_saved_league"] = saved["league_slug"]
                    st.success(
                        f"Lega '{saved['league_name']}' creata! Potrai completare le rose in Tab 2."
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Impossibile creare la lega: {exc}")

    # ── STEP FINALE: ELABORAZIONE IN-APP ────────────────────────────────────
    st.markdown("---")
    offline_toggle = st.checkbox(
        "Modalità offline (salta download FotMob / Understat)",
        value=False,
        key="wizard_offline_toggle",
        disabled=is_demo_env_forced,
    )
    can_run = bool(status["can_run_pipeline"]) and not is_demo_env_forced
    if not status["has_listone"] and not is_demo_env_forced:
        st.caption("Carica prima almeno il file Listone allo Step 1 per avviare l'elaborazione.")

    if st.button(
        "Elabora Dati e Avvia l'App",
        type="primary",
        key="wizard_run_pipeline_btn",
        width="stretch",
        disabled=not can_run,
    ):
        with st.status("Elaborazione dati in corso...", expanded=True) as status_box:
            prog_bar = st.progress(0)
            msg_slot = st.empty()

            def _on_progress(step_label: str, pct: int) -> None:
                msg_slot.write(step_label)
                prog_bar.progress(max(0, min(100, int(pct))))

            try:
                result = run_weekly_pipeline_in_app(
                    progress_callback=_on_progress,
                    data_dir=data_dir,
                    offline_mode=offline_toggle,
                )
                for warn in result.get("warnings", []):
                    st.warning(warn)
                status_box.update(label="Dati elaborati con successo!", state="complete", expanded=False)
                if on_pipeline_complete is not None:
                    on_pipeline_complete()
                st.session_state["open_setup_wizard"] = False
                st.session_state["wizard_explore_demo"] = False
                last_slug = st.session_state.pop("wizard_last_saved_league", None)
                if last_slug:
                    st.session_state["pending_league_select"] = last_slug
                st.session_state["pending_league_toast"] = "Dataset elaborato e pronto!"
                st.rerun()
            except Exception as exc:
                status_box.update(label="Errore durante l'elaborazione dati", state="error", expanded=True)
                st.error(f"Elaborazione non riuscita: {exc}")
