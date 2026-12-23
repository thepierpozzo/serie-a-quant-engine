"""Pannello `⚙️ Impostazioni`: profilo, stato sistema, lega/squadra attiva, file e dataset."""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any, Callable

import streamlit as st

from app.app_context import AppContext, check_freshness_cached, go_to_tab
from app.session_profile import update_manager_name
from app.ui_theme import render_oled_kpi_grid
from engine.ingestion import DATA_ROSTERS_DIR
from engine.roster_importer import diff_rosters, parse_rosters_excel, save_rosters_with_backup
from engine.setup_wizard import run_weekly_pipeline_in_app
from engine.update_checker import check_database_freshness


def _close_settings() -> None:
    st.session_state["show_settings"] = False


def _open_wizard() -> None:
    st.session_state["open_setup_wizard"] = True


def _enter_demo() -> None:
    st.session_state["session_demo_mode"] = True
    st.session_state["wizard_explore_demo"] = True
    st.session_state.pop("active_league_stem", None)


def _leave_demo() -> None:
    st.session_state["session_demo_mode"] = False
    st.session_state.pop("active_league_stem", None)
    st.session_state.pop("demo_roster_override", None)


def _set_league(stem_key: str) -> None:
    st.session_state["active_league_stem"] = st.session_state[stem_key]


def _set_team(stem: str, widget_key: str) -> None:
    team_map = dict(st.session_state.get("active_team_map", {}))
    team_map[stem] = st.session_state[widget_key]
    st.session_state["active_team_map"] = team_map


def _set_mod(stem: str, widget_key: str) -> None:
    mod_map = dict(st.session_state.get("mod_difesa_map", {}))
    mod_map[stem] = bool(st.session_state[widget_key])
    st.session_state["mod_difesa_map"] = mod_map


def _save_name(is_demo: bool) -> None:
    update_manager_name(is_demo, str(st.session_state.get("settings_manager_name", "")))
    st.session_state["settings_name_saved"] = True


def _render_roster_excel_upload(ctx: AppContext) -> None:
    with st.expander("Aggiorna Rose da Excel", expanded=False):
        up = st.file_uploader("Carica Excel Rose (.xlsx)", type=["xlsx", "xls"], key="upload_rosters_excel")
        if up is None:
            return
        try:
            parsed = parse_rosters_excel(
                excel_source=io.BytesIO(up.getvalue()),
                master_df=ctx.master_df,
                existing_rosters=ctx.roster_data,
            )
            diff = diff_rosters(ctx.roster_data, parsed)
            n_chg = int(diff["total_changes"])
            if n_chg == 0:
                st.info("Nessuna modifica rilevata rispetto alle rose attuali.")
            else:
                st.success(f"Rilevate **{n_chg}** variazioni:")
                lines = diff["summary_lines"][:10]
                if lines:
                    st.markdown("\n".join(f"- {ln}" for ln in lines))
                if len(diff["summary_lines"]) > 10:
                    st.caption(f"...e altre {len(diff['summary_lines']) - 10} modifiche.")

            if st.button("Applica Aggiornamento Rose", type="primary", key="apply_roster_update_btn", width="stretch"):
                if ctx.is_demo_mode:
                    st.session_state["demo_roster_override"] = parsed
                    st.toast("Rose aggiornate nella sessione Demo.")
                    st.rerun()
                else:
                    max_ts = 0.0
                    for cand_dir in (DATA_ROSTERS_DIR, ctx.data_dir / "raw"):
                        if cand_dir.exists():
                            for xf in cand_dir.iterdir():
                                if xf.is_file() and xf.suffix.lower() in (".xlsx", ".xls"):
                                    max_ts = max(max_ts, xf.stat().st_mtime)
                    parsed["source_updated_at"] = round(max(time.time(), max_ts + 3.0), 3)
                    parsed["source_filename"] = str(up.name)
                    _, bak = save_rosters_with_backup(parsed, target_path=ctx.selected_roster_path)
                    ctx.clear_caches()
                    st.toast(
                        f"Rose salvate in {ctx.selected_roster_path.name}" + (f" (backup: {bak.name})" if bak else "")
                    )
                    st.rerun()
        except Exception as exc:
            st.error(f"Errore parsing Excel rose: {exc}")


def render_settings(ctx: AppContext, ready_for_live: bool) -> None:
    """Renderizza il pannello Impostazioni a tutta pagina."""
    c_back, c_title = st.columns([1.5, 6], vertical_alignment="center")
    with c_back:
        st.button("← Torna indietro", key="settings_back_btn", on_click=_close_settings)
    with c_title:
        st.markdown('<div class="q-home-name">Impostazioni</div>', unsafe_allow_html=True)

    # Profilo
    st.markdown('<div class="q-home-section-title">Profilo</div>', unsafe_allow_html=True)
    c_in, c_btn = st.columns([4, 1.2], vertical_alignment="bottom")
    with c_in:
        st.text_input(
            "Nome Fantallenatore",
            value=ctx.manager_name if ctx.profile.get("manager_name") else "",
            placeholder="Il tuo nome",
            key="settings_manager_name",
        )
    with c_btn:
        st.button("Salva nome", key="settings_save_name_btn", width="stretch", on_click=_save_name, args=(ctx.is_demo_mode,))
    if st.session_state.pop("settings_name_saved", False):
        st.toast("Nome salvato.")

    # Stato sistema
    st.markdown('<div class="q-home-section-title">Stato sistema</div>', unsafe_allow_html=True)
    render_oled_kpi_grid(
        [
            {"label": "Versione", "value": ctx.version},
            {"label": "Modalità", "value": "Demo" if ctx.is_demo_mode else "Live"},
            {"label": "Giornata", "value": f"G{int(ctx.current_g)}", "sub": "su 38"},
            {"label": "Infermeria", "value": str(ctx.inj_unav_total), "sub": f"{ctx.my_unav_cnt} in rosa"},
        ],
        cols=4,
    )
    st.caption(f"{ctx.listone_badge_label} · {len(ctx.master_df)} giocatori")

    if ctx.force_demo_env:
        st.caption("Demo Mode forzata dalla variabile d'ambiente `QUANT_DEMO_MODE`.")
    elif ctx.is_demo_mode and ready_for_live:
        st.button("Torna ai dati Live", key="settings_leave_demo_btn", on_click=_leave_demo)
    elif not ctx.is_demo_mode:
        st.button("Rientra in Demo Mode", key="settings_enter_demo_btn", on_click=_enter_demo)

    # Lega e squadra
    st.markdown('<div class="q-home-section-title">Lega & Squadra attiva</div>', unsafe_allow_html=True)
    stems = [f.stem for f in ctx.roster_files]
    c_l, c_t = st.columns(2)
    with c_l:
        st.selectbox(
            "Lega attiva",
            options=stems,
            index=stems.index(ctx.league_stem) if ctx.league_stem in stems else 0,
            key="settings_league_select",
            on_change=_set_league,
            args=("settings_league_select",),
        )
    teams = list(ctx.roster_data.get("rose", {}).keys())
    team_key = f"settings_team_select_{ctx.league_stem}"
    with c_t:
        st.selectbox(
            "Squadra attiva",
            options=teams,
            index=teams.index(ctx.active_team) if ctx.active_team in teams else 0,
            key=team_key,
            on_change=_set_team,
            args=(ctx.league_stem, team_key),
        )
    mod_key = f"settings_mod_{ctx.league_stem}"
    st.toggle(
        "Modificatore Difesa",
        value=ctx.modificatore_difesa,
        key=mod_key,
        on_change=_set_mod,
        args=(ctx.league_stem, mod_key),
    )
    _render_roster_excel_upload(ctx)

    # Controllo aggiornamenti voti vs FotMob
    st.markdown('<div class="q-home-section-title">Aggiornamento Voti (FotMob)</div>', unsafe_allow_html=True)
    fresh_key = "settings_fotmob_freshness"
    if fresh_key not in st.session_state:
        if not ctx.is_demo_mode and not ctx.force_demo_env:
            try:
                st.session_state[fresh_key] = check_freshness_cached(
                    str(ctx.data_dir / "raw"),
                    int(ctx.current_g),
                )
            except Exception:
                st.session_state[fresh_key] = {
                    "status": "offline",
                    "max_local": int(ctx.current_g),
                    "fotmob_latest": None,
                    "missing_giornate": [],
                    "internal_gaps": [],
                    "message": f"Database locale fino a G{int(ctx.current_g)} — controllo online FotMob non disponibile.",
                }
        else:
            st.session_state[fresh_key] = {
                "status": "unchecked",
                "max_local": int(ctx.current_g),
                "fotmob_latest": None,
                "missing_giornate": [],
                "internal_gaps": [],
                "message": f"Database locale fino a G{int(ctx.current_g)} — Premi per verificare con FotMob.",
            }
    fresh_info = st.session_state[fresh_key]
    c_fm_msg, c_fm_btn = st.columns([3.8, 1.8], vertical_alignment="center")
    with c_fm_msg:
        status_val = str(fresh_info.get("status", "unchecked"))
        msg_val = str(fresh_info.get("message", ""))
        if status_val == "missing_votes":
            st.warning(msg_val)
        elif status_val == "up_to_date":
            st.success(msg_val)
        else:
            st.info(msg_val)
    with c_fm_btn:
        if st.button(
            "🔄 Controlla ora con FotMob",
            key="settings_check_fotmob_btn",
            width="stretch",
        ):
            if ctx.is_demo_mode or ctx.force_demo_env:
                st.session_state[fresh_key] = {
                    "status": "unchecked",
                    "max_local": int(ctx.current_g),
                    "fotmob_latest": None,
                    "missing_giornate": [],
                    "internal_gaps": [],
                    "message": f"Database locale fino a G{int(ctx.current_g)} — Premi per verificare con FotMob.",
                }
                st.toast("Modalità Demo offline: nessun controllo di rete eseguito.")
            else:
                st.cache_data.clear()
                st.session_state[fresh_key] = check_database_freshness(
                    raw_dir=ctx.data_dir / "raw",
                    processed_df=ctx.master_df,
                    fetch_online=True,
                )
            st.rerun()

    # File & dataset
    st.markdown('<div class="q-home-section-title">File & Dataset</div>', unsafe_allow_html=True)
    if st.session_state.pop("settings_dataset_refreshed", False):
        st.success("Dataset aggiornato con successo!")
    c_w, c_r = st.columns(2)
    with c_w:
        st.button("Configurazione & Carica File", key="settings_open_wizard_btn", width="stretch", on_click=_open_wizard)
    with c_r:
        if st.button(
            "Aggiorna Dataset Settimanale",
            key="settings_refresh_btn",
            type="secondary" if ctx.is_demo_mode else "primary",
            disabled=ctx.is_demo_mode,
            width="stretch",
        ):
            with st.spinner("Aggiornamento dataset in corso..."):
                run_weekly_pipeline_in_app(data_dir=ctx.data_dir)
                ctx.clear_caches()
                st.session_state.pop(fresh_key, None)
                st.session_state["settings_dataset_refreshed"] = True
            st.rerun()

    with st.expander("Dettagli Pipeline & Cache", expanded=False):
        st.markdown(ctx.pipeline_details_md)
    with st.expander("Legenda Badge & Indicatori", expanded=False):
        st.markdown(
            "- 🎯 **Rigorista**: 1° rigorista designato (impatto `xFM`)\n"
            "- 🟨 **Diffidato**: 4° giallo, a rischio squalifica\n"
            "- 🏥 **Infermeria**: infortunato / squalificato / in dubbio\n"
            "- **© / VC**: Capitano e Vicecapitano (opzionale)\n"
            "- 🔄 **Switch**: sostituzione automatica pre-match (opzionale)\n"
            "- **Under/Over < 0**: Buy-Low (rende meno degli `xG/xA`)"
        )
