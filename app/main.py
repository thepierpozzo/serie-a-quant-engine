"""Dashboard interattiva Streamlit — Serie A Quant Engine (Classic)."""

from __future__ import annotations

import datetime as dt
import io
import os
import sys
import time
from pathlib import Path
from typing import Any

# Garantisce l'import di `engine/` e `app/` anche con `streamlit run app/main.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from app.setup_wizard_ui import render_setup_wizard
from app.tab_advisor import render_tab_advisor
from app.tab_injuries import render_tab_injuries
from app.tab_lineup import render_tab_lineup
from app.tab_listone import render_tab_listone
from app.tab_repair import render_tab_repair
from app.tab_rosters import render_tab_rosters
from app.tab_trades import render_tab_trades
from app.ui_theme import inject_custom_css, render_hero_header, render_pill_strip
from engine.ingestion import (
    DATA_PROCESSED_DIR,
    DATA_ROSTERS_DIR,
    DEFAULT_LISTONE_PATH,
    DEFAULT_VOTI_DIR,
)
from engine.injuries import DEFAULT_INFORTUNI_PATH, STATO_DISPONIBILE
from engine.lineup_optimizer import (
    compute_league_department_summary,
    extract_team_player_names,
    list_roster_files,
    load_roster_file,
)
from engine.listone_changelog import DEFAULT_CHANGELOG_PATH
from engine.matchup import DEFAULT_CALENDARIO_PATH, get_calendario_metadata
from engine.metrics import (
    detect_current_matchday,
    recompute_metrics_after_injury_update,
    recompute_metrics_after_penalty_update,
)
from engine.penalties import DEFAULT_RIGORISTI_PATH
from engine.roster_importer import (
    diff_rosters,
    parse_rosters_excel,
    save_rosters_with_backup,
)
from engine.setup_wizard import (
    resolve_voti_giornata_number,
    run_weekly_pipeline_in_app,
)
from scripts.generate_demo_data import (
    DEMO_CALENDARIO_PATH,
    DEMO_CHANGELOG_PATH,
    DEMO_INFORTUNI_PATH,
    DEMO_PARQUET_PATH,
    DEMO_RIGORISTI_PATH,
    DEMO_ROSTERS_PATH,
    generate_demo_dataset,
)

DATA_DIR: Path = PROJECT_ROOT / "data"
MASTER_PARQUET_PATH: Path = DATA_PROCESSED_DIR / "master_listone.parquet"
APP_VERSION: str = "v4.2"


def _can_save_first_live_league(is_demo_mode: bool) -> bool:
    """True solo quando l'app è in Demo Mode automatico perché `data/rosters/` è vuota ma `master_listone.parquet` esiste."""
    if not is_demo_mode:
        return False
    force_demo = os.environ.get("QUANT_DEMO_MODE", "").strip().lower() in ("1", "true", "yes")
    if force_demo:
        return False
    return bool(MASTER_PARQUET_PATH.exists() and not list_roster_files(DATA_ROSTERS_DIR))


def _resolve_runtime_paths() -> tuple[Path, list[Path], Path, bool]:
    """Risolve i percorsi dati: locali se presenti, altrimenti fallback automatico in Demo Mode."""
    force_demo = os.environ.get("QUANT_DEMO_MODE", "").strip().lower() in ("1", "true", "yes")
    local_rosters = list_roster_files(DATA_ROSTERS_DIR)
    if not force_demo and MASTER_PARQUET_PATH.exists() and local_rosters:
        return MASTER_PARQUET_PATH, local_rosters, DEFAULT_CALENDARIO_PATH, False

    if (
        not DEMO_PARQUET_PATH.exists()
        or not DEMO_ROSTERS_PATH.exists()
        or not DEMO_INFORTUNI_PATH.exists()
        or not DEMO_RIGORISTI_PATH.exists()
        or not DEMO_CHANGELOG_PATH.exists()
    ):
        generate_demo_dataset()
    return DEMO_PARQUET_PATH, [DEMO_ROSTERS_PATH], DEMO_CALENDARIO_PATH, True


def _resolve_infortuni_path(is_demo_mode: bool) -> Path:
    return DEMO_INFORTUNI_PATH if is_demo_mode else DEFAULT_INFORTUNI_PATH


def _resolve_rigoristi_path(is_demo_mode: bool) -> Path:
    return DEMO_RIGORISTI_PATH if is_demo_mode else DEFAULT_RIGORISTI_PATH


def _resolve_changelog_path(is_demo_mode: bool) -> Path:
    return DEMO_CHANGELOG_PATH if is_demo_mode else DEFAULT_CHANGELOG_PATH


@st.cache_data(show_spinner=False)
def _load_master_listone(parquet_path: str, mtime: float) -> pd.DataFrame:
    """Carica `master_listone.parquet` invalidando cache su mtime."""
    _ = mtime
    return pd.read_parquet(parquet_path)


@st.cache_data(show_spinner=False)
def _load_roster_cached(roster_path: str, mtime: float) -> dict[str, Any]:
    """Carica un file lega JSON invalidando cache su mtime."""
    _ = mtime
    return load_roster_file(roster_path)


@st.cache_data(show_spinner=False)
def _compute_summary_cached(
    parquet_path: str,
    roster_path: str,
    roster_mtime: float,
    parquet_mtime: float,
    modificatore_difesa: bool,
) -> dict[str, Any]:
    roster_data = _load_roster_cached(roster_path, roster_mtime)
    master_df = _load_master_listone(parquet_path, parquet_mtime)
    return compute_league_department_summary(
        roster_data=roster_data,
        listone_df=master_df,
        modificatore_difesa=modificatore_difesa,
    )


def _clear_all_caches() -> None:
    st.cache_data.clear()


def _detect_listone_source(master_df: pd.DataFrame) -> str:
    """Rileva il formato del listone (`fantamaster` o `fantacalcio`)."""
    if "listone_source" in master_df.columns and master_df["listone_source"].notna().any():
        val = str(master_df["listone_source"].dropna().iloc[0]).strip().lower()
        if val in ("fantamaster", "fantacalcio"):
            return val
    if "Trequartista" in master_df.columns:
        return "fantamaster"
    return "fantacalcio"


def _detect_advanced_source(master_df: pd.DataFrame) -> str:
    if "advanced_source" in master_df.columns and master_df["advanced_source"].notna().any():
        return str(master_df["advanced_source"].dropna().iloc[0]).strip().lower()
    if "xG" in master_df.columns and master_df["xG"].notna().any():
        return "understat"
    return "fallback"


def _count_advanced_matches(master_df: pd.DataFrame) -> tuple[int, int, int]:
    """Restituisce `(matched_pv_pos, total_pv_pos, matched_total)` senza formule statistiche."""
    has_adv = pd.Series(False, index=master_df.index)
    if "xG" in master_df.columns:
        has_adv = has_adv | master_df["xG"].notna()
    if "xGA" in master_df.columns:
        has_adv = has_adv | master_df["xGA"].notna()
    pv_pos = (master_df["PV"] >= 1) if "PV" in master_df.columns else pd.Series(False, index=master_df.index)
    return int((pv_pos & has_adv).sum()), int(pv_pos.sum()), int(has_adv.sum())


def _count_fia_coverage(master_df: pd.DataFrame) -> tuple[int, int, int]:
    """Restituisce `(allenatori_attivi, squadre_totali, giocatori_attivi)` per lo stato FIA."""
    if "FIA" not in master_df.columns or master_df.empty:
        return 0, 0, 0
    active_mask = pd.to_numeric(master_df["FIA"], errors="coerce").fillna(0.0).abs() > 1e-6
    players_active = int(active_mask.sum())
    teams_active = int(master_df.loc[active_mask, "Squadra"].nunique()) if "Squadra" in master_df.columns else 0
    total_teams = int(master_df["Squadra"].nunique()) if "Squadra" in master_df.columns else 0
    return teams_active, total_teams, players_active


def _resolve_voti_filename(uploaded_name: str, raw_bytes: bytes) -> str:
    """Determina il nome file `gXX.xlsx` dal nome file caricato o dall'intestazione Excel."""
    g_num = resolve_voti_giornata_number(uploaded_name, raw_bytes)
    if g_num is not None:
        return f"g{g_num:02d}.xlsx"
    safe_name = Path(uploaded_name).name
    return safe_name if safe_name.lower().endswith(".xlsx") else f"{safe_name}.xlsx"


def main() -> None:
    st.set_page_config(
        page_title=f"Serie A Quant Engine {APP_VERSION} — Classic",
        page_icon="⚽",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    force_demo_env = os.environ.get("QUANT_DEMO_MODE", "").strip().lower() in ("1", "true", "yes")
    is_ready_for_live = bool(
        MASTER_PARQUET_PATH.exists() and bool(list_roster_files(DATA_ROSTERS_DIR))
    )
    opened_from_dashboard = bool(st.session_state.get("open_setup_wizard", False))
    auto_first_launch_wizard = (
        not force_demo_env
        and not is_ready_for_live
        and not bool(st.session_state.get("wizard_explore_demo", False))
    )
    if opened_from_dashboard or auto_first_launch_wizard:
        render_setup_wizard(
            data_dir=DATA_DIR,
            opened_from_dashboard=opened_from_dashboard,
            is_demo_env_forced=force_demo_env,
            on_pipeline_complete=_clear_all_caches,
        )
        return

    active_parquet_path, roster_files, active_cal_path, is_demo_mode = _resolve_runtime_paths()

    # Sidebar: sezione Sorgenti Dati
    with st.sidebar:
        st.markdown('<div class="q-sidebar-section">Sorgenti Dati</div>', unsafe_allow_html=True)
        if is_demo_mode:
            st.info("**Demo Mode — Synthetic Dataset**")
        listone_source_slot = st.container()

        if st.button(
            "Configurazione & Carica File",
            key="sidebar_open_wizard_btn",
            width="stretch",
        ):
            st.session_state["open_setup_wizard"] = True
            st.rerun()

        refresh_btn = st.button(
            "Aggiorna Dataset Settimanale",
            type="secondary" if is_demo_mode else "primary",
            key="sidebar_refresh_btn",
            disabled=is_demo_mode,
            width="stretch",
        )
        if refresh_btn and not is_demo_mode:
            with st.spinner("Aggiornamento dataset in corso..."):
                run_weekly_pipeline_in_app(data_dir=DATA_DIR)
                _clear_all_caches()
            st.success("Dataset aggiornato con successo!")

        with st.expander("Carica nuovi Excel settimanali", expanded=False):
            up_listone = st.file_uploader(
                "Listone (Fantacalcio.it / FantaMaster — listone_corrente.xlsx)",
                type=["xlsx"],
                key="upload_listone_xlsx",
            )
            up_voti = st.file_uploader(
                "Voti Giornata (es. g14.xlsx)",
                type=["xlsx"],
                accept_multiple_files=True,
                key="upload_voti_xlsx",
            )
            if st.button(
                "Salva e Aggiorna Tutto",
                key="upload_save_refresh_btn",
                disabled=(up_listone is None and not up_voti),
                width="stretch",
            ):
                saved_files: list[str] = []
                if up_listone is not None:
                    DEFAULT_LISTONE_PATH.parent.mkdir(parents=True, exist_ok=True)
                    DEFAULT_LISTONE_PATH.write_bytes(up_listone.getvalue())
                    saved_files.append(DEFAULT_LISTONE_PATH.name)
                if up_voti:
                    DEFAULT_VOTI_DIR.mkdir(parents=True, exist_ok=True)
                    for vf in up_voti:
                        raw_b = vf.getvalue()
                        target_name = _resolve_voti_filename(vf.name, raw_b)
                        (DEFAULT_VOTI_DIR / target_name).write_bytes(raw_b)
                        saved_files.append(f"voti_giornate/{target_name}")
                with st.spinner("Salvataggio e ricalcolo pipeline in corso..."):
                    run_weekly_pipeline_in_app(data_dir=DATA_DIR)
                    _clear_all_caches()
                st.success("Aggiornato con: " + ", ".join(saved_files))

        rosters_upload_slot = st.container()

    parquet_mtime = active_parquet_path.stat().st_mtime
    master_df = _load_master_listone(str(active_parquet_path), parquet_mtime)
    current_g = detect_current_matchday(master_df)
    active_infortuni_path = _resolve_infortuni_path(is_demo_mode)
    active_rigoristi_path = _resolve_rigoristi_path(is_demo_mode)
    active_changelog_path = _resolve_changelog_path(is_demo_mode)

    demo_inj_override = st.session_state.get("demo_injuries_df") if is_demo_mode else None
    demo_rig_override = st.session_state.get("demo_rigoristi_df") if is_demo_mode else None
    demo_mutated = False
    if demo_inj_override is not None:
        master_df = recompute_metrics_after_injury_update(
            master_df=master_df,
            injuries_df=demo_inj_override,
            current_g=current_g,
        )
        demo_mutated = True
    if demo_rig_override is not None:
        master_df = recompute_metrics_after_penalty_update(
            master_df=master_df,
            rigoristi_df=demo_rig_override,
            current_g=current_g,
        )
        demo_mutated = True

    adv_source = _detect_advanced_source(master_df)
    listone_source = _detect_listone_source(master_df)
    listone_badge_label = "Listone: FantaMaster" if listone_source == "fantamaster" else "Listone: Fantacalcio.it"
    listone_badge_tone = "purple" if listone_source == "fantamaster" else "emerald"
    with listone_source_slot:
        render_pill_strip([(listone_badge_label, listone_badge_tone)])
    last_updated_str = dt.datetime.fromtimestamp(parquet_mtime).strftime("%d/%m/%Y %H:%M")

    if not roster_files:
        st.error("Nessun file lega disponibile né in `data/rosters/` né in `data/demo/`.")
        return

    with st.sidebar:
        st.markdown('<div class="q-sidebar-section">Stato Lega</div>', unsafe_allow_html=True)
        league_labels = {f.stem: f for f in roster_files}
        pending_league = st.session_state.pop("pending_league_select", None)
        if pending_league and pending_league in league_labels:
            st.session_state["sidebar_league_select"] = pending_league
        elif (
            "sidebar_league_select" in st.session_state
            and st.session_state["sidebar_league_select"] not in league_labels
        ):
            st.session_state["sidebar_league_select"] = next(iter(league_labels.keys()))

        pending_toast = st.session_state.pop("pending_league_toast", None)
        if pending_toast:
            st.toast(pending_toast)

        selected_league_stem = st.selectbox(
            "Lega attiva",
            options=list(league_labels.keys()),
            index=0,
            key="sidebar_league_select",
        )
        selected_roster_path = league_labels[selected_league_stem]
        roster_mtime = selected_roster_path.stat().st_mtime
        roster_data = _load_roster_cached(str(selected_roster_path), roster_mtime)
        if is_demo_mode and st.session_state.get("demo_roster_override") is not None:
            roster_data = st.session_state["demo_roster_override"]
            demo_mutated = True

        with rosters_upload_slot:
            with st.expander("Aggiorna Rose da Excel", expanded=False):
                up_rosters_xlsx = st.file_uploader(
                    "Carica Excel Rose (.xlsx)",
                    type=["xlsx", "xls"],
                    key="upload_rosters_excel",
                )
                if up_rosters_xlsx is not None:
                    try:
                        parsed_rosters = parse_rosters_excel(
                            excel_source=io.BytesIO(up_rosters_xlsx.getvalue()),
                            master_df=master_df,
                            existing_rosters=roster_data,
                        )
                        roster_diff = diff_rosters(roster_data, parsed_rosters)
                        n_chg = int(roster_diff["total_changes"])
                        if n_chg == 0:
                            st.info("Nessuna modifica rilevata rispetto alle rose attuali.")
                        else:
                            st.success(f"Rilevate **{n_chg}** variazioni:")
                            preview_lines = roster_diff["summary_lines"][:10]
                            if preview_lines:
                                st.markdown("\n".join(f"- {ln}" for ln in preview_lines))
                            if len(roster_diff["summary_lines"]) > 10:
                                st.caption(f"...e altre {len(roster_diff['summary_lines']) - 10} modifiche.")

                        if st.button(
                            "Applica Aggiornamento Rose",
                            type="primary",
                            key="apply_roster_update_btn",
                            width="stretch",
                        ):
                            if is_demo_mode:
                                st.session_state["demo_roster_override"] = parsed_rosters
                                st.toast("Rose aggiornate nella sessione Demo.")
                                st.rerun()
                            else:
                                max_old_xls_ts = 0.0
                                for cand_dir in (DATA_ROSTERS_DIR, DEFAULT_LISTONE_PATH.parent):
                                    if cand_dir.exists():
                                        for xf in cand_dir.iterdir():
                                            if xf.is_file() and xf.suffix.lower() in (".xlsx", ".xls"):
                                                max_old_xls_ts = max(max_old_xls_ts, xf.stat().st_mtime)
                                parsed_rosters["source_updated_at"] = round(
                                    max(time.time(), max_old_xls_ts + 3.0),
                                    3,
                                )
                                parsed_rosters["source_filename"] = str(up_rosters_xlsx.name)
                                _, bak_p = save_rosters_with_backup(
                                    parsed_rosters,
                                    target_path=selected_roster_path,
                                )
                                _clear_all_caches()
                                st.toast(
                                    f"Rose salvate in {selected_roster_path.name}"
                                    + (f" (backup: {bak_p.name})" if bak_p else "")
                                )
                                st.rerun()
                    except Exception as exc:
                        st.error(f"Errore parsing Excel rose: {exc}")

        teams_available = list(roster_data.get("rose", {}).keys())
        default_team = roster_data.get("squadra_utente")
        default_team_idx = teams_available.index(default_team) if default_team in teams_available else 0
        team_select_key = f"sidebar_team_select_{selected_league_stem}"
        pending_team_reset = st.session_state.pop("pending_team_reset", False)
        if teams_available and (
            pending_team_reset
            or (
                team_select_key in st.session_state
                and st.session_state[team_select_key] not in teams_available
            )
        ):
            st.session_state[team_select_key] = teams_available[default_team_idx]
        active_team = st.selectbox(
            "Squadra attiva",
            options=teams_available,
            index=default_team_idx,
            key=team_select_key,
        )

        modificatore_difesa = st.toggle(
            "Modificatore Difesa",
            value=bool(roster_data.get("modificatore_difesa", True)),
            key=f"sidebar_mod_difesa_{selected_league_stem}",
        )

        source_badges = {
            "understat": "🟢 Understat Live (xG/xA)",
            "fotmob_live": "🟢 FotMob Live (xG/xA)",
            "fotmob_cache": "🟢 FotMob Cache (xG/xA)",
            "fbref": "🔵 FBref CSV (Piano B xG/xA)",
            "demo_synthetic": "🧪 Demo Synthetic (xG/xA)",
            "fallback": "🟡 Fallback (Shrinkage)",
        }
        us_badge = source_badges.get(adv_source, f"🟡 {adv_source}")
        matched_active, active_total, matched_total = _count_advanced_matches(master_df)
        match_line = (
            f"\n- **Match xG/xA**: `{matched_active}/{active_total}` PV≥1 (`{matched_total}` tot)"
            if adv_source != "fallback"
            else ""
        )
        fia_teams, total_teams, fia_players = _count_fia_coverage(master_df)
        fia_badge = (
            f"🟢 Attivo (`{fia_teams}/{total_teams}` tecnici, `{fia_players}/{len(master_df)}` gioc.)"
            if fia_players > 0
            else "🟡 Inattivo (`0.0`)"
        )
        cal_meta = get_calendario_metadata(calendario_path=active_cal_path)
        cal_badge = (
            f"📅 Giornata `{cal_meta['giornata']}` ({cal_meta['fonte']})"
            if cal_meta["disponibile"] and cal_meta["giornata"] is not None
            else "⚪ Non caricato"
        )
        inj_unav_total = (
            int((master_df["stato_infermeria"].astype(str) != STATO_DISPONIBILE).sum())
            if "stato_infermeria" in master_df.columns
            else 0
        )

        my_unav_cnt = 0
        if "stato_infermeria" in master_df.columns:
            my_names_l = {n.strip().lower() for n in extract_team_player_names(roster_data, active_team)}
            my_unav_cnt = int(
                (
                    master_df["Nome"].astype(str).str.strip().str.lower().isin(my_names_l)
                    & (master_df["stato_infermeria"].astype(str) != STATO_DISPONIBILE)
                ).sum()
            )

        st.markdown(
            f"""
<div class="q-sidebar-stats">
  <div class="q-sidebar-stat-row">
    <span>Giornata corrente</span>
    <span class="q-sidebar-stat-val">G = {current_g} / 38</span>
  </div>
  <div class="q-sidebar-stat-row">
    <span>Infermeria Serie A</span>
    <span class="q-sidebar-stat-val">{inj_unav_total} ({my_unav_cnt} in rosa)</span>
  </div>
  <div class="q-sidebar-stat-row">
    <span>Listone attivo</span>
    <span class="q-sidebar-stat-val">{len(master_df)} gioc.</span>
  </div>
  <div class="q-sidebar-stat-row">
    <span>Versione</span>
    <span class="q-sidebar-stat-val">{APP_VERSION}</span>
  </div>
</div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("Dettagli Pipeline & Cache", expanded=False):
            st.markdown(
                f"- **Formato Listone**: {listone_badge_label}\n"
                f"- **Sorgente xG/xA**: {us_badge}{match_line}\n"
                f"- **FIA Allenatori**: {fia_badge}\n"
                f"- **Calendario Matchup**: {cal_badge}\n"
                f"- **Ultimo aggiornamento**: `{last_updated_str}`"
            )

        st.markdown('<div class="q-sidebar-section">Guida Rapida</div>', unsafe_allow_html=True)
        with st.expander("Legenda Badge & Indicatori", expanded=False):
            st.markdown(
                "- 🎯 **Rigorista**: 1° rigorista designato (impatto `xFM`)\n"
                "- 🟨 **Diffidato**: 4° giallo, a rischio squalifica\n"
                "- 🏥 **Infermeria**: infortunato / squalificato / in dubbio\n"
                "- **© / VC**: Capitano e Vicecapitano (opzionale)\n"
                "- 🔄 **Switch**: sostituzione automatica pre-match (opzionale)\n"
                "- **Under/Over < 0**: Buy-Low (rende meno degli `xG/xA`)"
            )

    if demo_mutated:
        league_summary = compute_league_department_summary(
            roster_data=roster_data,
            listone_df=master_df,
            modificatore_difesa=modificatore_difesa,
        )
    else:
        league_summary = _compute_summary_cached(
            parquet_path=str(active_parquet_path),
            roster_path=str(selected_roster_path),
            roster_mtime=roster_mtime,
            parquet_mtime=parquet_mtime,
            modificatore_difesa=modificatore_difesa,
        )

    next_g = min(int(current_g) + 1, 38)
    render_hero_header(
        title="Serie A Quant Engine",
        subtitle="Bayesian Projections, Stochastic Lineup Optimization & Market Analytics",
        matchday_label=f"G{current_g} -> G{next_g}",
        is_demo=is_demo_mode,
        extra_badges=[
            APP_VERSION,
            active_team,
            f"Mod. {'ON' if modificatore_difesa else 'OFF'}",
            f"Infermeria: {my_unav_cnt}",
        ],
    )

    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(
        [
            "Listone",
            "Rose",
            "Formazione & MC",
            "Scambi",
            "Riparazione",
            "Infermeria",
            "Consigli",
        ]
    )

    with tab1:
        render_tab_listone(
            master_df=master_df,
            all_rostered_names=league_summary["all_rostered_names"],
            default_budget=int(roster_data.get("budget_asta", 500)),
            changelog_path=active_changelog_path,
            is_demo_mode=is_demo_mode,
            calendario_path=active_cal_path,
        )

    with tab2:
        render_tab_rosters(
            master_df=master_df,
            roster_data=roster_data,
            roster_path=selected_roster_path,
            active_team=active_team,
            league_summary=league_summary,
            on_rosters_changed=_clear_all_caches,
            is_demo_mode=is_demo_mode,
            all_roster_files=roster_files,
            can_save_first_live_league=_can_save_first_live_league(is_demo_mode),
        )

    with tab3:
        render_tab_lineup(
            master_df=master_df,
            roster_data=roster_data,
            active_team=active_team,
            modificatore_difesa=modificatore_difesa,
            calendario_path=active_cal_path,
            is_demo_mode=is_demo_mode,
        )

    with tab4:
        render_tab_trades(
            master_df=master_df,
            roster_data=roster_data,
            active_team=active_team,
            modificatore_difesa=modificatore_difesa,
            calendario_path=active_cal_path,
            roster_path=selected_roster_path,
            is_demo_mode=is_demo_mode,
            on_rosters_changed=_clear_all_caches,
        )

    with tab5:
        render_tab_repair(
            master_df=master_df,
            roster_data=roster_data,
            active_team=active_team,
            is_demo_mode=is_demo_mode,
            calendario_path=active_cal_path,
        )

    with tab6:
        render_tab_injuries(
            master_df=master_df,
            roster_data=roster_data,
            active_team=active_team,
            all_rostered_names=league_summary["all_rostered_names"],
            infortuni_path=active_infortuni_path,
            parquet_path=None if is_demo_mode else active_parquet_path,
            is_demo_mode=is_demo_mode,
            on_data_updated=_clear_all_caches,
        )

    with tab7:
        render_tab_advisor(
            master_df=master_df,
            roster_data=roster_data,
            active_team=active_team,
            modificatore_difesa=modificatore_difesa,
            calendario_path=active_cal_path,
            rigoristi_path=active_rigoristi_path,
            parquet_path=None if is_demo_mode else active_parquet_path,
            is_demo_mode=is_demo_mode,
            on_data_updated=_clear_all_caches,
        )


if __name__ == "__main__":
    main()
