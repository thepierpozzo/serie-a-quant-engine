"""Dashboard interattiva Streamlit — Serie A Quant Engine (Classic) v5.2.

Navigazione: Home Hub + barra fissa in basso a 4 tab (`Home`, `Scout`, `Rose`, `Cerca`),
pannello `⚙️ Impostazioni` al posto della vecchia sidebar.
"""

from __future__ import annotations

import datetime as dt
import os
import sys
from pathlib import Path
from typing import Any

# Garantisce l'import di `engine/` e `app/` anche con `streamlit run app/main.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from app.app_context import NAV_TABS, AppContext, close_momentum, render_bottom_nav
from app.session_profile import load_profile
from app.settings_panel import render_settings
from app.setup_wizard_ui import render_setup_wizard
from app.tab_home import render_home
from app.tab_momentum import render_momentum_view
from app.tab_rose import render_tab_rose
from app.tab_scout import render_tab_scout
from app.tab_search import render_tab_search
from app.ui_theme import inject_custom_css
from engine.ingestion import (
    DATA_PROCESSED_DIR,
    DATA_ROSTERS_DIR,
)
from engine.injuries import DEFAULT_INFORTUNI_PATH, STATO_DISPONIBILE
from engine.lineup_optimizer import (
    compute_league_department_summary,
    extract_team_player_names,
    load_roster_file,
)
from engine.listone_changelog import DEFAULT_CHANGELOG_PATH
from engine.matchup import DEFAULT_CALENDARIO_PATH, get_calendario_metadata
from engine.metrics import (
    recompute_metrics_after_injury_update,
    recompute_metrics_after_penalty_update,
)
from engine.penalties import DEFAULT_RIGORISTI_PATH
from engine.setup_wizard import list_league_files
from engine.update_checker import resolve_current_giornata
from engine.user_profile import get_top_used_leagues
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
APP_VERSION: str = "v5.2"
DEFAULT_MANAGER_NAME: str = "Fantallenatore"


def _env_force_demo() -> bool:
    return os.environ.get("QUANT_DEMO_MODE", "").strip().lower() in ("1", "true", "yes")


def _session_demo_mode() -> bool:
    """True se l'utente è rientrato in Demo Mode dalle Impostazioni durante la sessione."""
    try:
        return bool(st.session_state.get("session_demo_mode", False))
    except Exception:
        return False


def _can_save_first_live_league(is_demo_mode: bool) -> bool:
    """True solo quando l'app è in Demo Mode automatico perché `data/rosters/` è vuota ma `master_listone.parquet` esiste."""
    if not is_demo_mode:
        return False
    if _env_force_demo():
        return False
    return bool(MASTER_PARQUET_PATH.exists() and not list_league_files(DATA_ROSTERS_DIR))


def _resolve_runtime_paths() -> tuple[Path, list[Path], Path, bool]:
    """Risolve i percorsi dati: locali se presenti, altrimenti fallback automatico in Demo Mode."""
    force_demo = _env_force_demo() or _session_demo_mode()
    local_rosters = list_league_files(DATA_ROSTERS_DIR)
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


def _collect_league_cards(
    roster_files: list[Path],
    active_stem: str,
    active_roster_data: dict[str, Any],
) -> list[dict[str, Any]]:
    """Costruisce i dati delle card `Le tue rose` (lega, squadra utente, n. giocatori)."""
    cards: list[dict[str, Any]] = []
    for f in roster_files:
        try:
            data = active_roster_data if f.stem == active_stem else _load_roster_cached(str(f), f.stat().st_mtime)
            rose = data.get("rose", {}) or {}
            team = str(data.get("squadra_utente") or (next(iter(rose), "") if rose else ""))
            players = len(rose.get(team, []) or [])
            league_name = str(data.get("nome_lega") or data.get("league_name") or f.stem)
        except Exception:
            continue
        cards.append(
            {
                "stem": f.stem,
                "league_name": league_name,
                "team": team,
                "players": players,
                "is_active": f.stem == active_stem,
            }
        )
    return cards


def main() -> None:
    st.set_page_config(
        page_title=f"Serie A Quant Engine {APP_VERSION} — Classic",
        page_icon="⚽",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_custom_css()

    force_demo_env = _env_force_demo()
    is_ready_for_live = bool(MASTER_PARQUET_PATH.exists() and bool(list_league_files(DATA_ROSTERS_DIR)))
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
    profile_path = DATA_ROSTERS_DIR / "user_profile.json"
    profile = load_profile(is_demo_mode, profile_path)
    manager_name = str(profile.get("manager_name") or "").strip() or DEFAULT_MANAGER_NAME

    parquet_mtime = active_parquet_path.stat().st_mtime
    master_df = _load_master_listone(str(active_parquet_path), parquet_mtime)
    current_g = resolve_current_giornata(
        master_df,
        raw_dir=DATA_DIR / "raw",
        is_demo_mode=is_demo_mode,
    )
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

    if not roster_files:
        st.error("Nessun file lega disponibile né in `data/rosters/` né in `data/demo/`.")
        return

    # Lega attiva persistente (senza widget di sidebar)
    league_labels = {f.stem: f for f in roster_files}
    pending_league = st.session_state.pop("pending_league_select", None)
    if pending_league and pending_league in league_labels:
        st.session_state["active_league_stem"] = pending_league
    selected_league_stem = st.session_state.get("active_league_stem")
    if selected_league_stem not in league_labels:
        top = get_top_used_leagues(list(league_labels.keys()), profile, limit=1)
        selected_league_stem = top[0] if top else next(iter(league_labels.keys()))
        st.session_state["active_league_stem"] = selected_league_stem

    pending_toast = st.session_state.pop("pending_league_toast", None)
    if pending_toast:
        st.toast(pending_toast)

    selected_roster_path = league_labels[selected_league_stem]
    roster_mtime = selected_roster_path.stat().st_mtime
    roster_data = _load_roster_cached(str(selected_roster_path), roster_mtime)
    if is_demo_mode and st.session_state.get("demo_roster_override") is not None:
        roster_data = st.session_state["demo_roster_override"]
        demo_mutated = True

    teams_available = list(roster_data.get("rose", {}).keys())
    default_team = roster_data.get("squadra_utente")
    default_team = default_team if default_team in teams_available else (teams_available[0] if teams_available else "")
    team_map = dict(st.session_state.get("active_team_map", {}))
    if st.session_state.pop("pending_team_reset", False):
        team_map.pop(selected_league_stem, None)
    active_team = team_map.get(selected_league_stem)
    if active_team not in teams_available:
        active_team = default_team
    team_map[selected_league_stem] = active_team
    st.session_state["active_team_map"] = team_map

    mod_map = dict(st.session_state.get("mod_difesa_map", {}))
    modificatore_difesa = bool(mod_map.get(selected_league_stem, roster_data.get("modificatore_difesa", True)))

    # Statistiche di stato (Impostazioni)
    adv_source = _detect_advanced_source(master_df)
    listone_source = _detect_listone_source(master_df)
    listone_badge_label = "Listone: FantaMaster" if listone_source == "fantamaster" else "Listone: Fantacalcio.it"
    last_updated_str = dt.datetime.fromtimestamp(parquet_mtime).strftime("%d/%m/%Y %H:%M")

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
    pipeline_details_md = (
        f"- **Formato Listone**: {listone_badge_label}\n"
        f"- **Sorgente xG/xA**: {us_badge}{match_line}\n"
        f"- **FIA Allenatori**: {fia_badge}\n"
        f"- **Calendario Matchup**: {cal_badge}\n"
        f"- **Ultimo aggiornamento**: `{last_updated_str}`"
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

    ctx = AppContext(
        master_df=master_df,
        roster_data=roster_data,
        roster_files=roster_files,
        selected_roster_path=selected_roster_path,
        league_stem=selected_league_stem,
        active_team=active_team,
        modificatore_difesa=modificatore_difesa,
        league_summary=league_summary,
        parquet_path=active_parquet_path,
        calendario_path=active_cal_path,
        infortuni_path=active_infortuni_path,
        rigoristi_path=active_rigoristi_path,
        changelog_path=active_changelog_path,
        is_demo_mode=is_demo_mode,
        force_demo_env=force_demo_env,
        current_g=int(current_g),
        inj_unav_total=inj_unav_total,
        my_unav_cnt=my_unav_cnt,
        listone_badge_label=listone_badge_label,
        pipeline_details_md=pipeline_details_md,
        clear_caches=_clear_all_caches,
        version=APP_VERSION,
        data_dir=DATA_DIR,
        leagues=_collect_league_cards(roster_files, selected_league_stem, roster_data),
        manager_name=manager_name,
        profile=profile,
        can_save_first_live_league=_can_save_first_live_league(is_demo_mode),
    )

    nav = st.session_state.get("nav_tab", "Home")
    if nav not in NAV_TABS:
        nav = "Home"
    show_settings = bool(st.session_state.get("show_settings", False))
    show_momentum = bool(st.session_state.get("show_momentum", False))

    render_bottom_nav()

    slot_name = "settings" if show_settings else ("momentum" if show_momentum else nav.lower())
    view_slot = st.empty()
    with view_slot.container(key=f"app_view_{slot_name}"):
        if show_settings:
            render_settings(ctx, ready_for_live=is_ready_for_live)
        elif show_momentum:
            ret_to = str(st.session_state.get("momentum_return_to") or "home").strip().lower()
            back_lbl = "Torna a Scout" if ret_to == "scout" else "Home"
            render_momentum_view(ctx, back_label=back_lbl, on_back=close_momentum)
        elif nav == "Scout":
            render_tab_scout(ctx)
        elif nav == "Rose":
            render_tab_rose(ctx)
        elif nav == "Cerca":
            render_tab_search(ctx)
        else:
            render_home(ctx)


if __name__ == "__main__":
    main()
