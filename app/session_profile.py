"""Persistenza del profilo Fantallenatore: file in Live Mode, `session_state` in Demo Mode."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from engine.user_profile import (
    DEFAULT_USER_PROFILE_PATH,
    create_empty_user_profile,
    load_user_profile,
    record_league_access,
    save_user_profile,
    set_manager_name,
)

DEMO_PROFILE_KEY = "demo_user_profile"


def load_profile(is_demo: bool, profile_path: Path | str = DEFAULT_USER_PROFILE_PATH) -> dict[str, Any]:
    """Carica il profilo: in Demo da `session_state` (mai su disco), in Live da `user_profile.json`."""
    if is_demo:
        raw = st.session_state.get(DEMO_PROFILE_KEY)
        if isinstance(raw, dict):
            return raw
        return create_empty_user_profile()
    return load_user_profile(profile_path)


def save_profile(
    profile: dict[str, Any],
    is_demo: bool,
    profile_path: Path | str = DEFAULT_USER_PROFILE_PATH,
) -> None:
    """Salva il profilo con la stessa regola Live/Demo di `load_profile`."""
    if is_demo:
        st.session_state[DEMO_PROFILE_KEY] = profile
    else:
        save_user_profile(profile, profile_path)


def update_manager_name(is_demo: bool, name: str, profile_path: Path | str = DEFAULT_USER_PROFILE_PATH) -> None:
    save_profile(set_manager_name(load_profile(is_demo, profile_path), name), is_demo, profile_path)


def register_league_use(is_demo: bool, league_key: str, profile_path: Path | str = DEFAULT_USER_PROFILE_PATH) -> None:
    save_profile(record_league_access(load_profile(is_demo, profile_path), league_key), is_demo, profile_path)
