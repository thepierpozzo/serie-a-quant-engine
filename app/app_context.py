"""Contesto condiviso dell'app v5.0 e stato di navigazione (Home / Scout / Rose / Cerca)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import streamlit as st

from engine.release_checker import check_app_update
from engine.update_checker import check_database_freshness

NAV_TABS: tuple[str, ...] = ("Home", "Scout", "Rose", "Cerca")
NAV_ICONS: dict[str, str] = {
    "Home": ":material/home:",
    "Scout": ":material/sports_soccer:",
    "Rose": ":material/groups:",
    "Cerca": ":material/search:",
}

VIEW_ROSE_OVERVIEW = "📊 Analisi Rose & Multi-Rosa"
VIEW_ROSE_BUILDER = "🛠️ Componi Lega Manualmente"


@dataclass
class AppContext:
    """Dati calcolati una volta per run e passati alle viste."""

    master_df: pd.DataFrame
    roster_data: dict[str, Any]
    roster_files: list[Path]
    selected_roster_path: Path
    league_stem: str
    active_team: str
    modificatore_difesa: bool
    league_summary: dict[str, Any]
    parquet_path: Path
    calendario_path: Path
    infortuni_path: Path
    rigoristi_path: Path
    changelog_path: Path
    is_demo_mode: bool
    force_demo_env: bool
    current_g: int
    inj_unav_total: int
    my_unav_cnt: int
    listone_badge_label: str
    pipeline_details_md: str
    clear_caches: Callable[[], None]
    version: str
    data_dir: Path
    leagues: list[dict[str, Any]] = field(default_factory=list)
    manager_name: str = "Fantallenatore"
    profile: dict[str, Any] = field(default_factory=dict)
    can_save_first_live_league: bool = False


@st.cache_data(ttl=1800, show_spinner=False)
def check_freshness_cached(raw_dir_str: str, max_local_g: int) -> dict[str, Any]:
    """Controllo FotMob condiviso tra Home e Impostazioni (cache 30 min)."""
    _ = max_local_g
    return check_database_freshness(raw_dir=raw_dir_str, fetch_online=True)


@st.cache_data(ttl=21600, show_spinner=False)
def check_release_cached(current_version: str, repo_dir_str: str) -> dict[str, Any]:
    """Controllo release GitHub in cache (6 ore)."""
    return check_app_update(
        current_version=current_version,
        repo_dir=Path(repo_dir_str),
        fetch_online=True,
    )


def go_to_tab(tab: str, **state: Any) -> None:
    """Callback di navigazione: cambia tab, chiude Impostazioni/Strumenti/Momentum e applica stato extra."""
    st.session_state["nav_tab"] = tab if tab in NAV_TABS else "Home"
    st.session_state["show_settings"] = False
    st.session_state["show_momentum"] = False
    st.session_state["home_tool"] = None
    if tab == "Rose" and "rose_screen" not in state:
        st.session_state["rose_screen"] = "hub"
    for k, v in state.items():
        st.session_state[k] = v


def open_momentum(return_to: str = "home") -> None:
    """Callback: apre la vista `Momentum & Occasioni` ricordando il punto di rientro."""
    dest = "scout" if str(return_to).strip().lower() == "scout" else "home"
    st.session_state["momentum_return_to"] = dest
    st.session_state["show_momentum"] = True
    st.session_state["show_settings"] = False
    st.session_state["home_tool"] = None
    st.session_state["momentum_focused_player"] = None


def close_momentum() -> None:
    """Callback: chiude `Momentum & Occasioni` e torna esattamente a `Home` o `Scout`."""
    ret = str(st.session_state.get("momentum_return_to") or "home").strip().lower()
    st.session_state["show_momentum"] = False
    st.session_state["momentum_focused_player"] = None
    st.session_state["nav_tab"] = "Scout" if ret == "scout" else "Home"


def open_rose_view(
    builder: bool = False,
    *,
    screen: str | None = None,
    detail_tab: str = "formazione",
) -> None:
    """Callback: apre la tab Rose su Hub `Le mie squadre`, Dettaglio squadra o Compositore."""
    if builder:
        go_to_tab(
            "Rose",
            rose_screen="builder",
            pending_rosters_view=VIEW_ROSE_BUILDER,
        )
    elif screen == "detail":
        go_to_tab(
            "Rose",
            rose_screen="detail",
            rose_detail_tab=detail_tab,
        )
    else:
        go_to_tab("Rose", rose_screen="hub")


def render_bottom_nav() -> None:
    """Barra di navigazione fissa in basso a 4 tab."""
    current = st.session_state.get("nav_tab", "Home")
    with st.container(key="bottom_nav_bar"):
        cols = st.columns(len(NAV_TABS))
        for col, tab in zip(cols, NAV_TABS):
            with col:
                st.button(
                    tab,
                    key=f"nav_{tab.lower()}",
                    icon=NAV_ICONS[tab],
                    type="primary" if tab == current else "secondary",
                    width="stretch",
                    on_click=go_to_tab,
                    args=(tab,),
                )
