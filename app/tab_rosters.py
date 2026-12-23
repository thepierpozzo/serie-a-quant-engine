"""Tab 2 — Multi-Rosa, Radar Lega e gestione file JSON/Excel."""

from __future__ import annotations

import copy
import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.player_card import render_player_card
from app.ui_theme import (
    ROLE_PILL_LABELS,
    build_league_card_html,
    build_scout_player_row_html,
    render_btn_spacer,
    render_oled_kpi_grid,
    render_pill_strip,
    render_role_group_header,
    render_scout_player_list,
    style_plotly_figure,
)
from engine.ingestion import DATA_ROSTERS_DIR, DEFAULT_VOTI_DIR, load_voti_giornate, parse_rose_lega
from engine.injuries import STATO_DISPONIBILE, format_injury_badge
from engine.lineup_optimizer import (
    extract_team_player_names,
    load_roster_file,
    save_roster_file,
)
from engine.live_auction import (
    create_scratch_auction_state,
    get_auction_state_path,
    save_auction_state,
)
from engine.metrics import ROLE_ORDER, detect_current_matchday
from engine.player_profile import enrich_classic_stats_columns
from engine.roster_importer import (
    DEFAULT_CLASSIC_SLOTS,
    add_player_to_roster,
    create_empty_league,
    remove_player_from_roster,
    save_rosters_with_backup,
    slugify_league_name,
    validate_league_rosters,
)
from engine.trade_engine import compute_team_remaining_credits

ROLE_NAMES: dict[str, str] = {
    "P": "Portieri (P)",
    "D": "Difensori (D)",
    "C": "Centrocampisti (C)",
    "A": "Attaccanti (A)",
}


def _bump_builder_rev() -> None:
    st.session_state["manual_builder_rev"] = int(st.session_state.get("manual_builder_rev", 0)) + 1


@st.cache_data(show_spinner=False)
def _load_voti_giornate_cached_rosters(voti_dir_str: str) -> pd.DataFrame:
    vdir = Path(voti_dir_str)
    if not vdir.exists() or not any(vdir.glob("*.xlsx")):
        return pd.DataFrame()
    try:
        return load_voti_giornate(vdir)
    except Exception:
        return pd.DataFrame()


def _normalize_loaded_draft(raw_data: dict[str, Any]) -> dict[str, Any]:
    """Clona una lega esistente nel formato completo atteso dal compositore manuale."""
    draft = copy.deepcopy(raw_data)
    league_name = str(draft.get("nome_lega") or draft.get("league_name") or "Lega Modificata").strip()
    draft["nome_lega"] = league_name
    draft["league_name"] = league_name
    budget_asta = int(draft.get("budget_asta", 500) or 500)
    draft["budget_asta"] = budget_asta
    draft["modificatore_difesa"] = bool(draft.get("modificatore_difesa", True))
    rose = draft.get("rose", {})
    if not isinstance(rose, dict):
        rose = {}
    draft["rose"] = rose
    if rose and draft.get("squadra_utente") not in rose:
        draft["squadra_utente"] = next(iter(rose.keys()))
    explicit_credits = draft.get("crediti_residui")
    credits_map: dict[str, int] = {}
    for team_name, entries in rose.items():
        if isinstance(explicit_credits, dict) and team_name in explicit_credits:
            credits_map[team_name] = int(round(float(explicit_credits[team_name] or 0)))
        else:
            spent = sum(
                max(0, int(round(float(p.get("costo", 0) or 0))))
                for p in (entries if isinstance(entries, list) else [])
                if isinstance(p, dict)
            )
            credits_map[team_name] = max(0, budget_asta - spent)
    draft["crediti_residui"] = credits_map
    draft["source_filename"] = "manual_builder"
    draft["source_updated_at"] = round(time.time(), 3)
    return draft


def _render_manual_league_builder(
    master_df: pd.DataFrame,
    active_roster_data: dict[str, Any],
    on_rosters_changed: Any,
    is_demo_mode: bool,
    all_roster_files: list[Path] | None,
    active_roster_path: Path | None = None,
    can_save_first_live_league: bool = False,
) -> None:
    """Renderizza il compositore guidato per creare o modificare una lega Classic."""
    rev = int(st.session_state.get("manual_builder_rev", 0))
    draft: dict[str, Any] | None = st.session_state.get("manual_league_draft")
    quick_edit_mode = bool(draft is not None and st.session_state.get("mb_quick_edit_mode", False))

    st.markdown("### 🛠️ Componi Lega Manualmente")
    if quick_edit_mode and draft is not None:
        focus_team = str(st.session_state.get("mb_active_team") or draft.get("squadra_utente") or "")
        st.info(
            f"✏️ **Modifica rapida attiva** — Lega: **{draft.get('nome_lega', 'Lega')}** · "
            f"Squadra: **{focus_team}**. Aggiungi o svincola giocatori, aggiorna i crediti qui sotto e poi premi "
            "**💾 Salva e Attiva Lega**."
        )
    else:
        st.caption(
            "Crea da zero una lega Fantacalcio Classic o carica una lega esistente come base. "
            "La bozza resta salvata nella sessione finché non premi **Salva e Attiva Lega**."
        )

    # ---- Step 1: Impostazioni Lega ----
    def _render_step1_body() -> None:
        base_options: dict[str, dict[str, Any] | Path] = {"Lega attiva corrente": active_roster_data}
        if all_roster_files:
            for fpath in all_roster_files:
                base_options[f"{fpath.stem} ({fpath.name})"] = fpath

        col_base_sel, col_base_btn, col_reset_btn = st.columns([2.2, 1.1, 0.9])
        with col_base_sel:
            selected_base_label = st.selectbox(
                "Carica lega esistente come base (opzionale)",
                options=list(base_options.keys()),
                key=f"mb_base_select_{rev}",
            )
        with col_base_btn:
            render_btn_spacer()
            if st.button("📂 Carica come base", key="mb_load_base_btn", width="stretch"):
                source = base_options[selected_base_label]
                try:
                    loaded_raw = load_roster_file(source) if isinstance(source, Path) else source
                    loaded_draft = _normalize_loaded_draft(loaded_raw)
                    st.session_state["manual_league_draft"] = loaded_draft
                    src_path = source if isinstance(source, Path) else active_roster_path
                    if src_path is not None:
                        st.session_state["mb_source_roster_path"] = str(src_path)
                        st.session_state["mb_source_league_name"] = str(loaded_draft.get("nome_lega") or "")
                    else:
                        st.session_state.pop("mb_source_roster_path", None)
                        st.session_state.pop("mb_source_league_name", None)
                    st.session_state.pop("mb_quick_edit_mode", None)
                    st.session_state.pop("mb_last_player", None)
                    st.session_state.pop("mb_credits_sync", None)
                    _bump_builder_rev()
                    st.toast("Lega caricata nella bozza!")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Impossibile caricare la lega base: {exc}")
        with col_reset_btn:
            render_btn_spacer()
            if draft is not None and st.button("🗑️ Nuova Bozza", key="mb_reset_draft_btn", width="stretch"):
                st.session_state.pop("manual_league_draft", None)
                st.session_state.pop("mb_quick_edit_mode", None)
                st.session_state.pop("mb_source_roster_path", None)
                st.session_state.pop("mb_source_league_name", None)
                st.session_state.pop("mb_last_player", None)
                st.session_state.pop("mb_credits_sync", None)
                _bump_builder_rev()
                st.rerun()

        default_league_name = (
            str(draft.get("nome_lega") or draft.get("league_name") or "Nuova Lega Classic")
            if draft is not None
            else ""
        )
        default_budget = int(draft.get("budget_asta", 500)) if draft is not None else 500
        default_mod = bool(draft.get("modificatore_difesa", True)) if draft is not None else True
        existing_teams = list(draft.get("rose", {}).keys()) if draft is not None else []
        base_team_counts = [6, 8, 10, 12]
        if len(existing_teams) in base_team_counts:
            count_options = base_team_counts
            default_count_idx = base_team_counts.index(len(existing_teams))
        elif existing_teams:
            count_options = sorted(set(base_team_counts + [len(existing_teams)]))
            default_count_idx = count_options.index(len(existing_teams))
        else:
            count_options = base_team_counts
            default_count_idx = 1  # default 8 squadre

        c_name, c_budget, c_count, c_mod = st.columns([2.0, 1.0, 0.9, 1.0])
        with c_name:
            input_league_name = st.text_input(
                "Nome lega",
                value=default_league_name,
                placeholder="Es. Lega Amici 2026",
                key=f"mb_league_name_{rev}",
            )
        with c_budget:
            input_budget = st.number_input(
                "Budget iniziale (cr)",
                min_value=50,
                max_value=5000,
                value=max(50, default_budget),
                step=50,
                key=f"mb_budget_{rev}",
            )
        with c_count:
            input_num_teams = st.selectbox(
                "Numero squadre",
                options=count_options,
                index=default_count_idx,
                key=f"mb_num_teams_{rev}",
            )
        with c_mod:
            render_btn_spacer()
            input_mod = st.checkbox(
                "Mod. Difesa",
                value=default_mod,
                key=f"mb_mod_difesa_{rev}",
            )

        preview_slug = slugify_league_name(input_league_name or "nuova_lega")
        if is_demo_mode:
            st.caption("Modalità Demo attiva: la lega verrà salvata nella sessione corrente (`st.session_state`), senza scrivere su disco.")
        else:
            src_path_str = st.session_state.get("mb_source_roster_path")
            src_league_name = str(st.session_state.get("mb_source_league_name") or "")
            if (
                src_path_str
                and input_league_name.strip().lower() == src_league_name.strip().lower()
                and Path(src_path_str).parent.resolve() == DATA_ROSTERS_DIR.resolve()
            ):
                st.caption(f"File destinazione: `data/rosters/{Path(src_path_str).name}` (aggiornamento con backup `.bak`)")
            else:
                st.caption(f"File destinazione: `data/rosters/{preview_slug}.json`")

        st.markdown("**Nomi delle squadre**")
        team_name_inputs: list[str] = []
        t_cols = st.columns(2)
        for i in range(int(input_num_teams)):
            default_t = existing_teams[i] if i < len(existing_teams) else f"Squadra {i + 1}"
            with t_cols[i % 2]:
                val_t = st.text_input(
                    f"Squadra {i + 1}",
                    value=default_t,
                    key=f"mb_team_name_{rev}_{i}",
                    label_visibility="collapsed",
                    placeholder=f"Nome Squadra {i + 1}",
                )
                team_name_inputs.append(val_t)

        step1_label = (
            "✅ Aggiorna Impostazioni e Nomi Squadre"
            if draft is not None
            else "🚀 Inizializza Bozza Lega"
        )
        if st.button(step1_label, type="primary" if draft is None else "secondary", key="mb_apply_step1_btn"):
            try:
                if draft is None:
                    clean_name = input_league_name.strip() or "Nuova Lega Classic"
                    new_draft = create_empty_league(
                        league_name=clean_name,
                        team_names=team_name_inputs,
                        initial_budget=int(input_budget),
                        modificatore_difesa=bool(input_mod),
                    )
                    st.session_state["manual_league_draft"] = new_draft
                    st.session_state.pop("mb_source_roster_path", None)
                    st.session_state.pop("mb_source_league_name", None)
                    st.session_state.pop("mb_quick_edit_mode", None)
                    _bump_builder_rev()
                    st.toast(f"Bozza '{clean_name}' creata con {len(new_draft['rose'])} squadre!")
                    st.rerun()
                else:
                    clean_name = input_league_name.strip()
                    if not clean_name:
                        raise ValueError("Il nome della lega non può essere vuoto.")
                    cleaned_teams: list[str] = []
                    seen_low: set[str] = set()
                    for t_raw in team_name_inputs:
                        tc = str(t_raw or "").strip()
                        if not tc:
                            raise ValueError("I nomi delle squadre non possono essere vuoti.")
                        if tc.lower() in seen_low:
                            raise ValueError(f"Nome squadra duplicato: '{tc}'.")
                        seen_low.add(tc.lower())
                        cleaned_teams.append(tc)

                    old_teams = list(draft.get("rose", {}).keys())
                    old_rose = draft.get("rose", {})
                    old_credits = draft.get("crediti_residui", {})
                    old_user = draft.get("squadra_utente")

                    new_rose: dict[str, list[dict[str, Any]]] = {}
                    new_credits: dict[str, int] = {}
                    new_user: str | None = None
                    for idx, new_t in enumerate(cleaned_teams):
                        if idx < len(old_teams):
                            old_t = old_teams[idx]
                            new_rose[new_t] = copy.deepcopy(old_rose.get(old_t, []))
                            new_credits[new_t] = int(old_credits.get(old_t, int(input_budget)))
                            if old_t == old_user:
                                new_user = new_t
                        else:
                            new_rose[new_t] = []
                            new_credits[new_t] = int(input_budget)

                    updated_draft = copy.deepcopy(draft)
                    updated_draft["nome_lega"] = clean_name
                    updated_draft["league_name"] = clean_name
                    updated_draft["budget_asta"] = int(input_budget)
                    updated_draft["modificatore_difesa"] = bool(input_mod)
                    updated_draft["rose"] = new_rose
                    updated_draft["crediti_residui"] = new_credits
                    updated_draft["squadra_utente"] = (
                        new_user if new_user in new_rose else cleaned_teams[0]
                    )
                    updated_draft["source_updated_at"] = round(time.time(), 3)
                    updated_draft["source_filename"] = "manual_builder"
                    st.session_state["manual_league_draft"] = updated_draft
                    _bump_builder_rev()
                    st.toast("Impostazioni e nomi squadre aggiornati!")
                    st.rerun()
            except ValueError as exc:
                st.error(str(exc))

    if quick_edit_mode:
        with st.expander("⚙️ Step 1 — Impostazioni Lega & Nomi Squadre (opzionale)", expanded=False):
            _render_step1_body()
    else:
        st.markdown("#### Step 1 — Impostazioni Lega")
        _render_step1_body()

    if draft is None:
        st.info("Compila i dati qui sopra e premi **🚀 Inizializza Bozza Lega** per passare alla composizione delle rose.")
        return

    st.divider()

    # Bivio creazione nuova lega / squadra vuota (0 giocatori)
    draft_teams = list(draft.get("rose", {}).keys())
    focus_t_check = str(st.session_state.get("mb_active_team") or draft.get("squadra_utente") or (draft_teams[0] if draft_teams else ""))
    if focus_t_check not in draft_teams and draft_teams:
        focus_t_check = draft_teams[0]
    total_draft_players = sum(len(v) for v in draft.get("rose", {}).values())
    if total_draft_players == 0 and not quick_edit_mode and focus_t_check:
        st.markdown("#### Come vuoi popolare la nuova lega?")
        bv1, bv2 = st.columns(2)
        with bv1:
            st.markdown(
                '<div class="q-bivio-card">'
                '<div class="q-bivio-card-title">✏️ Inserisci rosa manualmente</div>'
                '<p class="q-bivio-card-sub">Aggiungi uno alla volta i giocatori già presi con costi e crediti residui.</p>'
                "</div>",
                unsafe_allow_html=True,
            )
            st.button(
                "Continua inserimento manuale",
                key="bivio_manual_roster_btn",
                width="stretch",
            )
        with bv2:
            st.markdown(
                '<div class="q-bivio-card">'
                '<div class="q-bivio-card-title">🔨 Vai all\'Asta da 0</div>'
                '<p class="q-bivio-card-sub">Apri subito l\'asta live con salvataggio anti-crash e analizzatore Max Bid dinamico.</p>'
                "</div>",
                unsafe_allow_html=True,
            )
            if st.button(
                "Vai all'Asta da 0",
                key="bivio_scratch_auction_btn",
                type="primary",
                width="stretch",
            ):
                final_name = str(draft.get("nome_lega") or "Nuova Lega Classic").strip()
                slug = slugify_league_name(final_name)
                scratch_payload = copy.deepcopy(draft)
                scratch_payload["squadra_utente"] = focus_t_check
                scratch_payload["source_updated_at"] = round(time.time(), 3)
                scratch_state = create_scratch_auction_state(
                    league_slug=slug,
                    team_name=focus_t_check,
                    initial_budget=int(scratch_payload.get("budget_asta", 500) or 500),
                    n_teams=len(draft_teams) or 8,
                    opponent_names=[t for t in draft_teams if t != focus_t_check],
                )
                if is_demo_mode:
                    st.session_state["demo_roster_override"] = scratch_payload
                    st.session_state["pending_team_reset"] = True
                    st.session_state[f"demo_scratch_state_{slug}_{focus_t_check}"] = scratch_state
                else:
                    target_path = DATA_ROSTERS_DIR / f"{slug}.json"
                    save_rosters_with_backup(scratch_payload, target_path=target_path)
                    save_auction_state(scratch_state, get_auction_state_path(slug, DATA_ROSTERS_DIR))
                    on_rosters_changed()
                    st.session_state["pending_league_select"] = slug
                    st.session_state["pending_team_reset"] = True
                st.session_state.pop("manual_league_draft", None)
                st.session_state.pop("mb_quick_edit_mode", None)
                st.session_state["nav_tab"] = "Home"
                st.session_state["home_tool"] = "asta"
                st.session_state["show_settings"] = False
                st.rerun()

    # ---- Step 2: Composizione Rose ----
    st.markdown("#### Step 2 — Composizione Rose")
    validation = validate_league_rosters(draft, target_slots=DEFAULT_CLASSIC_SLOTS)

    col_tm_sel, col_tm_user = st.columns([2.0, 1.2])
    with col_tm_sel:
        selected_team_key = "mb_active_team"
        if (
            selected_team_key in st.session_state
            and st.session_state[selected_team_key] not in draft_teams
        ):
            st.session_state[selected_team_key] = draft_teams[0]
        selected_team = st.selectbox(
            "Squadra attiva da comporre",
            options=draft_teams,
            index=0,
            key=selected_team_key,
        )
    with col_tm_user:
        render_btn_spacer()
        is_user_team = draft.get("squadra_utente") == selected_team
        if is_user_team:
            st.success("⭐ Squadra utente predefinita")
        elif st.button("⭐ Imposta come squadra utente", key="mb_set_user_team_btn", width="stretch"):
            draft_upd = copy.deepcopy(draft)
            draft_upd["squadra_utente"] = selected_team
            draft_upd["source_updated_at"] = round(time.time(), 3)
            st.session_state["manual_league_draft"] = draft_upd
            st.rerun()

    team_val = validation["teams"].get(selected_team, {})
    t_counts = team_val.get("counts", {r: 0 for r in ROLE_ORDER})
    t_credits = int(team_val.get("crediti_residui", 0))
    t_spent = int(team_val.get("spent", 0))

    # Badge compatti slot e crediti residui live (design system centralizzato)
    role_tones = {"P": "amber", "D": "emerald", "C": "cyan", "A": "rose"}
    slot_pills: list[tuple[str, str]] = []
    for r in ROLE_ORDER:
        cur_c = int(t_counts.get(r, 0))
        tgt_c = int(DEFAULT_CLASSIC_SLOTS[r])
        done_mark = " ✓" if cur_c == tgt_c else (" !" if cur_c > tgt_c else "")
        slot_pills.append((f"{r} {cur_c}/{tgt_c}{done_mark}", role_tones[r]))
    slot_pills.append(
        (f"💰 Crediti: {t_credits} cr (spesi {t_spent})", "emerald" if t_credits >= 0 else "rose")
    )
    render_pill_strip(slot_pills)

    # Calcolo giocatori già assegnati a qualsiasi squadra della bozza
    assigned_lower: set[str] = set()
    for plist in draft.get("rose", {}).values():
        if not isinstance(plist, list):
            continue
        for item in plist:
            nm = str(item.get("nome", "")).strip() if isinstance(item, dict) else str(item).strip()
            if nm:
                assigned_lower.add(nm.lower())

    col_picker, col_roster = st.columns([1.0, 1.25])

    with col_picker:
        st.markdown(f"**Aggiungi giocatore a `{selected_team}`**")
        role_filter = st.radio(
            "Filtra ruolo",
            options=["Tutti", "P", "D", "C", "A"],
            horizontal=True,
            key="mb_role_filter",
        )

        avail_df = master_df[
            ~master_df["Nome"].astype(str).str.strip().str.lower().isin(assigned_lower)
        ].copy()
        if role_filter != "Tutti" and "R" in avail_df.columns:
            avail_df = avail_df[avail_df["R"].astype(str).str.strip().str.upper() == role_filter]

        sort_cols: list[str] = []
        sort_asc: list[bool] = []
        if "Overall" in avail_df.columns:
            sort_cols.append("Overall")
            sort_asc.append(False)
        sort_cols.append("Nome")
        sort_asc.append(True)
        avail_df = avail_df.sort_values(sort_cols, ascending=sort_asc).reset_index(drop=True)

        if avail_df.empty:
            st.info("Nessun giocatore disponibile per il filtro selezionato.")
        else:
            has_qta = "Qt.A" in avail_df.columns
            meta_by_name: dict[str, dict[str, Any]] = {}
            label_by_name: dict[str, str] = {}
            options_names: list[str] = []
            for rec in avail_df.to_dict(orient="records"):
                nm = str(rec.get("Nome", "")).strip()
                if not nm or nm in meta_by_name:
                    continue
                options_names.append(nm)
                role_s = str(rec.get("R", "")).strip().upper()
                club_s = str(rec.get("Squadra", "")).strip()
                id_val = int(rec.get("Id", 0) or 0) if pd.notna(rec.get("Id", 0)) else 0
                ov_val = rec.get("Overall")
                qta_raw = rec.get("Qt.A") if has_qta else None
                default_price = 1
                if qta_raw is not None and pd.notna(qta_raw):
                    qta_f = float(qta_raw)
                    if math.isfinite(qta_f) and qta_f >= 1.0:
                        default_price = int(round(qta_f))
                meta_by_name[nm] = {
                    "role": role_s,
                    "club": club_s,
                    "id": id_val,
                    "default_price": default_price,
                }
                ov_str = f" · Ov {float(ov_val):.1f}" if ov_val is not None and pd.notna(ov_val) else ""
                qta_str = f" · Qt.A {default_price}" if has_qta and qta_raw is not None and pd.notna(qta_raw) else ""
                label_by_name[nm] = f"{nm} ({role_s} · {club_s}{ov_str}{qta_str})"

            chosen_player = st.selectbox(
                "Giocatore libero",
                options=options_names,
                format_func=lambda nm: label_by_name.get(nm, nm),
                key="mb_player_select",
            )
            p_meta = meta_by_name[chosen_player]

            if st.session_state.get("mb_last_player") != chosen_player:
                st.session_state["mb_last_player"] = chosen_player
                st.session_state["mb_auction_price"] = int(p_meta["default_price"])
            elif "mb_auction_price" not in st.session_state:
                st.session_state["mb_auction_price"] = int(p_meta["default_price"])

            p_col1, p_col2 = st.columns([1.0, 1.3])
            with p_col1:
                auction_price = st.number_input(
                    "Prezzo d'asta (cr)",
                    min_value=0,
                    max_value=5000,
                    step=1,
                    key="mb_auction_price",
                )
            with p_col2:
                render_btn_spacer()
                deduct_budget = st.checkbox(
                    "Scala dai crediti residui",
                    value=True,
                    key="mb_deduct_budget",
                )

            if st.button("➕ Aggiungi", type="primary", key="mb_add_player_btn", width="stretch"):
                try:
                    updated = add_player_to_roster(
                        rosters_data=draft,
                        team_name=selected_team,
                        player_name=chosen_player,
                        role=p_meta["role"],
                        price=int(auction_price),
                        deduct_budget=bool(deduct_budget),
                        id_fantacalcio=int(p_meta["id"]),
                        squadra_serie_a=str(p_meta["club"]),
                    )
                    st.session_state["manual_league_draft"] = updated
                    st.session_state.pop("mb_last_player", None)
                    st.toast(f"Aggiunto {chosen_player} a {selected_team} ({int(auction_price)} cr)")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

        st.markdown("---")
        st.markdown("**Correzione manuale crediti residui**")
        sync_token = (selected_team, t_credits, rev)
        if (
            st.session_state.get("mb_credits_sync") != sync_token
            or "mb_manual_credits_val" not in st.session_state
        ):
            st.session_state["mb_credits_sync"] = sync_token
            st.session_state["mb_manual_credits_val"] = max(0, t_credits)
        cr_c1, cr_c2 = st.columns([1.1, 1.0])
        with cr_c1:
            manual_credits_val = st.number_input(
                "Crediti residui squadra",
                min_value=0,
                max_value=5000,
                step=1,
                key="mb_manual_credits_val",
                label_visibility="collapsed",
            )
        with cr_c2:
            if st.button("💰 Aggiorna Crediti", key="mb_update_credits_btn", width="stretch"):
                draft_upd = copy.deepcopy(draft)
                if not isinstance(draft_upd.get("crediti_residui"), dict):
                    draft_upd["crediti_residui"] = {}
                draft_upd["crediti_residui"][selected_team] = int(manual_credits_val)
                draft_upd["source_updated_at"] = round(time.time(), 3)
                st.session_state["manual_league_draft"] = draft_upd
                st.session_state.pop("mb_credits_sync", None)
                st.toast(f"Crediti residui di {selected_team} impostati a {int(manual_credits_val)} cr.")
                st.rerun()

    with col_roster:
        team_entries = draft.get("rose", {}).get(selected_team, [])
        st.markdown(f"**Rosa corrente `{selected_team}` ({len(team_entries)} giocatori)**")
        refund_on_remove = st.checkbox(
            "Rimborsa il prezzo ai crediti residui quando rimuovi",
            value=True,
            key="mb_refund_on_remove",
        )
        if not team_entries:
            st.info("Nessun giocatore ancora inserito in questa squadra.")
        else:
            role_rank = {r: idx for idx, r in enumerate(ROLE_ORDER)}
            sorted_entries = sorted(
                team_entries,
                key=lambda item: (
                    role_rank.get(str(item.get("ruolo", "")).upper(), 9),
                    -int(item.get("costo", 0) or 0),
                    str(item.get("nome", "")).lower(),
                ),
            )
            with st.container(height=360, border=True):
                h1, h2, h3, h4 = st.columns([0.75, 2.35, 0.9, 0.65])
                h1.markdown("**R**")
                h2.markdown("**Giocatore**")
                h3.markdown("**Costo**")
                h4.markdown("**Az.**")
                for idx, entry in enumerate(sorted_entries):
                    p_nm = str(entry.get("nome", "")).strip()
                    p_role = str(entry.get("ruolo", "")).strip().upper()
                    p_club = str(entry.get("squadra_serie_a", "")).strip()
                    p_cost = int(entry.get("costo", 0) or 0)
                    r1, r2, r3, r4 = st.columns([0.75, 2.35, 0.9, 0.65])
                    r1.markdown(ROLE_PILL_LABELS.get(p_role, p_role))
                    club_suffix = f" ({p_club})" if p_club else ""
                    r2.markdown(f"{p_nm}{club_suffix}")
                    r3.markdown(f"`{p_cost} cr`")
                    if r4.button(
                        "🗑️",
                        key=f"mb_rem_{slugify_league_name(selected_team)}_{idx}_{slugify_league_name(p_nm)}",
                        help=f"Rimuovi {p_nm}",
                    ):
                        try:
                            updated = remove_player_from_roster(
                                rosters_data=draft,
                                team_name=selected_team,
                                player_name=p_nm,
                                refund_budget=bool(refund_on_remove),
                            )
                            st.session_state["manual_league_draft"] = updated
                            st.session_state.pop("mb_last_player", None)
                            st.toast(f"Rimosso {p_nm} da {selected_team}")
                            st.rerun()
                        except ValueError as exc:
                            st.error(str(exc))

    st.divider()

    # ---- Step 3: Salvataggio & Attivazione ----
    st.markdown("#### Step 3 — Salvataggio & Attivazione")
    val_rows: list[dict[str, Any]] = []
    for tm in draft_teams:
        tv = validation["teams"].get(tm, {})
        tc = tv.get("counts", {})
        val_rows.append(
            {
                "Squadra": f"⭐ {tm}" if draft.get("squadra_utente") == tm else tm,
                "P": f"{tc.get('P', 0)}/{DEFAULT_CLASSIC_SLOTS['P']}",
                "D": f"{tc.get('D', 0)}/{DEFAULT_CLASSIC_SLOTS['D']}",
                "C": f"{tc.get('C', 0)}/{DEFAULT_CLASSIC_SLOTS['C']}",
                "A": f"{tc.get('A', 0)}/{DEFAULT_CLASSIC_SLOTS['A']}",
                "Totale": f"{tv.get('total_players', 0)}/{tv.get('target_total', 25)}",
                "Crediti": int(tv.get("crediti_residui", 0)),
                "Stato": "✅ Completa" if tv.get("is_complete") else "⚠️ Incompleta",
            }
        )
    st.dataframe(pd.DataFrame(val_rows), hide_index=True, width="stretch")

    if validation["has_errors"]:
        st.error("Rilevati errori di validazione:\n" + "\n".join(f"- {e}" for e in validation["errors"]))
    elif not validation["is_complete"]:
        st.warning(
            f"{len(draft_teams) - int(validation['complete_teams'])} squadra/e incompleta/e rispetto al formato "
            "Classic (3P · 8D · 8C · 6A). Puoi comunque salvare e completarla in seguito."
        )
    else:
        st.success("Tutte le squadre rispettano il formato Classic (3P · 8D · 8C · 6A) senza duplicati!")

    save_disabled = bool(validation["duplicates"]) or not draft_teams

    def _prepare_final_payload() -> tuple[dict[str, Any], str]:
        payload = copy.deepcopy(draft)
        name = str(payload.get("nome_lega") or payload.get("league_name") or "Nuova Lega").strip()
        payload["nome_lega"] = name
        payload["league_name"] = name
        payload["source_filename"] = "manual_builder"
        if payload.get("squadra_utente") not in payload.get("rose", {}):
            payload["squadra_utente"] = next(iter(payload["rose"].keys()))
        return payload, name

    def _save_payload_to_disk(final_payload: dict[str, Any], final_name: str, clear_demo: bool = False) -> None:
        max_xls_ts = 0.0
        if DATA_ROSTERS_DIR.exists():
            for xf in DATA_ROSTERS_DIR.iterdir():
                if xf.is_file() and xf.suffix.lower() in (".xlsx", ".xls"):
                    max_xls_ts = max(max_xls_ts, xf.stat().st_mtime)
        final_payload["source_updated_at"] = round(max(time.time(), max_xls_ts + 3.0), 3)
        src_path_str = st.session_state.get("mb_source_roster_path")
        src_league_name = str(st.session_state.get("mb_source_league_name") or "")
        if (
            not clear_demo
            and src_path_str
            and final_name.lower() == src_league_name.strip().lower()
            and Path(src_path_str).parent.resolve() == DATA_ROSTERS_DIR.resolve()
        ):
            target_path = Path(src_path_str)
            slug = target_path.stem
        else:
            slug = slugify_league_name(final_name)
            target_path = DATA_ROSTERS_DIR / f"{slug}.json"
        save_rosters_with_backup(final_payload, target_path=target_path)
        on_rosters_changed()
        if clear_demo:
            st.session_state.pop("demo_roster_override", None)
        st.session_state["pending_league_select"] = slug
        st.session_state["pending_team_reset"] = True
        st.session_state["pending_rosters_view"] = "📊 Analisi Rose & Multi-Rosa"
        st.session_state["pending_league_toast"] = (
            f"Lega '{final_name}' salvata in {target_path.name} e attivata!"
        )
        st.session_state.pop("manual_league_draft", None)
        st.session_state.pop("mb_quick_edit_mode", None)
        st.session_state.pop("mb_source_roster_path", None)
        st.session_state.pop("mb_source_league_name", None)
        _bump_builder_rev()
        st.rerun()

    if st.button(
        "💾 Salva e Attiva Lega",
        type="primary",
        key="mb_save_activate_btn",
        disabled=save_disabled,
        width="stretch",
    ):
        final_payload, final_name = _prepare_final_payload()
        if is_demo_mode:
            final_payload["source_updated_at"] = round(time.time(), 3)
            st.session_state["demo_roster_override"] = final_payload
            st.session_state["pending_team_reset"] = True
            st.session_state["pending_rosters_view"] = "📊 Analisi Rose & Multi-Rosa"
            st.session_state["pending_league_toast"] = f"🧪 Lega '{final_name}' attivata nella sessione Demo!"
            st.session_state.pop("manual_league_draft", None)
            st.session_state.pop("mb_quick_edit_mode", None)
            st.session_state.pop("mb_source_roster_path", None)
            st.session_state.pop("mb_source_league_name", None)
            _bump_builder_rev()
            st.rerun()
        else:
            _save_payload_to_disk(final_payload, final_name, clear_demo=False)

    if is_demo_mode and can_save_first_live_league:
        st.info(
            "Dataset reale elaborato rilevato in `data/processed/`, ma `data/rosters/` è ancora vuota. "
            "Puoi salvare subito questa lega su disco e passare automaticamente a Live Mode."
        )
        if st.button(
            "💾 Salva su disco in data/rosters/ e passa a Live Mode",
            type="secondary",
            key="mb_save_first_live_btn",
            disabled=save_disabled,
            width="stretch",
        ):
            final_payload, final_name = _prepare_final_payload()
            _save_payload_to_disk(final_payload, final_name, clear_demo=True)


def render_tab_rosters(
    master_df: pd.DataFrame,
    roster_data: dict[str, Any],
    roster_path: Path,
    active_team: str,
    league_summary: dict[str, Any],
    on_rosters_changed: Any,
    is_demo_mode: bool = False,
    all_roster_files: list[Path] | None = None,
    can_save_first_live_league: bool = False,
    forced_view: str | None = None,
) -> None:
    """Renderizza reparti rosa attiva, radar lega, gestione multi-rosa e compositore manuale.

    Con `forced_view` (`"overview"` | `"builder"`) la vista è scelta dalla navigazione v5.0
    e il selettore interno non viene mostrato.
    """
    view_overview = "📊 Analisi Rose & Multi-Rosa"
    view_builder = "🛠️ Componi Lega Manualmente"
    if forced_view in ("overview", "builder"):
        selected_view = view_overview if forced_view == "overview" else view_builder
    else:
        pending_view = st.session_state.pop("pending_rosters_view", None)
        if pending_view in (view_overview, view_builder):
            st.session_state["rosters_view_mode"] = pending_view
        selected_view = st.radio(
            "Vista Rose",
            options=[view_overview, view_builder],
            index=0,
            horizontal=True,
            key="rosters_view_mode",
            label_visibility="collapsed",
        )

    if selected_view == view_overview:
        _render_roster_overview(
            master_df=master_df,
            roster_data=roster_data,
            roster_path=roster_path,
            active_team=active_team,
            league_summary=league_summary,
            on_rosters_changed=on_rosters_changed,
            is_demo_mode=is_demo_mode,
            all_roster_files=all_roster_files,
        )
    else:
        _render_manual_league_builder(
            master_df=master_df,
            active_roster_data=roster_data,
            on_rosters_changed=on_rosters_changed,
            is_demo_mode=is_demo_mode,
            all_roster_files=all_roster_files,
            active_roster_path=roster_path,
            can_save_first_live_league=can_save_first_live_league,
        )


def _render_roster_overview(
    master_df: pd.DataFrame,
    roster_data: dict[str, Any],
    roster_path: Path,
    active_team: str,
    league_summary: dict[str, Any],
    on_rosters_changed: Any,
    is_demo_mode: bool = False,
    all_roster_files: list[Path] | None = None,
) -> None:
    """Renderizza la vista esistente: striscia `Le mie squadre`, reparti rosa attiva, radar e gestione."""
    # Striscia OLED compatta "Le mie squadre" + creazione rapida nuova lega
    files_list = list(all_roster_files or [roster_path])
    st.markdown("#### Le mie squadre")
    n_cards = min(len(files_list) + 1, 5)
    strip_cols = st.columns(n_cards)
    for idx, rf in enumerate(files_list[: n_cards - 1]):
        is_act = rf.resolve() == roster_path.resolve()
        if is_act:
            l_data = roster_data
        else:
            try:
                l_data = load_roster_file(rf)
            except Exception:
                l_data = {}
        l_name = str(l_data.get("nome_lega") or l_data.get("league_name") or rf.stem)
        u_team = str(active_team if is_act else (l_data.get("squadra_utente") or next(iter(l_data.get("rose", {}).keys()), "—")))
        u_count = len(extract_team_player_names(l_data, u_team)) if u_team in l_data.get("rose", {}) else 0
        with strip_cols[idx]:
            st.markdown(
                build_league_card_html(
                    league_name=l_name,
                    user_team=u_team,
                    total_players=u_count,
                    target_total=25,
                    is_active=is_act,
                ),
                unsafe_allow_html=True,
            )
            if not is_act:
                if st.button("Apri lega", key=f"switch_league_card_{rf.stem}", width="stretch"):
                    st.session_state["pending_league_select"] = rf.stem
                    st.session_state["pending_team_reset"] = True
                    st.rerun()

    with strip_cols[n_cards - 1]:
        st.markdown(
            build_league_card_html(
                league_name="Crea nuova lega Classic",
                user_team="+ Nuova Lega",
                total_players=0,
                target_total=25,
                is_active=False,
            ),
            unsafe_allow_html=True,
        )
        if st.button("+ Nuova Lega", type="primary", key="rosters_new_league_btn", width="stretch"):
            st.session_state.pop("manual_league_draft", None)
            st.session_state.pop("mb_quick_edit_mode", None)
            st.session_state["pending_rosters_view"] = "🛠️ Componi Lega Manualmente"
            st.rerun()

    hdr_col, edit_col = st.columns([2.8, 1.05])
    with hdr_col:
        st.subheader(f"Analisi Rosa — {active_team}")
    with edit_col:
        if st.button(
            "Modifica Rosa",
            key="quick_edit_active_league_btn",
            width="stretch",
        ):
            loaded_draft = _normalize_loaded_draft(roster_data)
            st.session_state["manual_league_draft"] = loaded_draft
            st.session_state["mb_active_team"] = active_team
            st.session_state["mb_quick_edit_mode"] = True
            st.session_state["mb_source_roster_path"] = str(roster_path)
            st.session_state["mb_source_league_name"] = str(loaded_draft.get("nome_lega") or "")
            st.session_state["pending_rosters_view"] = "🛠️ Componi Lega Manualmente"
            st.session_state.pop("mb_last_player", None)
            st.session_state.pop("mb_credits_sync", None)
            _bump_builder_rev()
            st.toast(f"Lega caricata per la modifica rapida di {active_team}!")
            st.rerun()

    team_info = league_summary["teams"].get(active_team, {})
    reparti_info = team_info.get("reparti", {})

    # Preparazione dati rosa attiva (conteggi e costi d'asta dal JSON)
    current_g = detect_current_matchday(master_df)
    active_names = extract_team_player_names(roster_data, active_team)
    active_set_lower = {n.strip().lower() for n in active_names}
    roster_df = master_df[
        master_df["Nome"].astype(str).str.strip().str.lower().isin(active_set_lower)
    ].copy()
    roster_df = enrich_classic_stats_columns(roster_df, current_g=current_g)

    cost_map: dict[str, int] = {}
    tot_spesi = 0
    for item in roster_data["rose"].get(active_team, []):
        if isinstance(item, dict):
            c_val = int(item.get("costo", 0) or 0)
            cost_map[str(item.get("nome", "")).strip().lower()] = c_val
            tot_spesi += c_val
    budget_asta = int(roster_data.get("budget_asta", 500) or 500)
    crediti_residui = compute_team_remaining_credits(roster_data, active_team)
    roster_df["Costo"] = roster_df["Nome"].astype(str).str.strip().str.lower().map(cost_map).fillna(0).astype(int)
    if "stato_infermeria" in roster_df.columns:
        stops_s = roster_df["giornate_stop"] if "giornate_stop" in roster_df.columns else [0] * len(roster_df)
        roster_df["Infermeria"] = [
            format_injury_badge(st_i, sp_i)
            for st_i, sp_i in zip(roster_df["stato_infermeria"], stops_s)
        ]
        unav_cnt = int((roster_df["stato_infermeria"].astype(str) != STATO_DISPONIBILE).sum())
    else:
        roster_df["Infermeria"] = "✅"
        unav_cnt = 0

    role_counts = {r: int((roster_df["R"] == r).sum()) for r in ROLE_ORDER}

    # KPI riepilogativi squadra attiva (con segnalazione esplicita sforamento budget)
    overspent = tot_spesi - budget_asta
    if overspent > 0:
        cr_delta = f"Sforamento +{overspent} cr ({tot_spesi}/{budget_asta})"
        cr_accent = "amber"
    else:
        cr_delta = f"Spesi {tot_spesi} / {budget_asta} cr"
        cr_accent = "cyan"

    render_oled_kpi_grid(
        [
            {
                "label": "Valore Rosa (V_reale)",
                "value": f"{team_info.get('V_reale', 0.0):.2f}",
                "sub": f"{team_info.get('modulo', '-') or '-'} · Mod. +{team_info.get('bonus_modificatore', 0.0):.2f}",
            },
            {
                "label": "Crediti Residui",
                "value": f"{crediti_residui}",
                "sub": cr_delta,
            },
            {
                "label": "Reparti in Rosa",
                "value": f"{role_counts['P']}/{role_counts['D']}/{role_counts['C']}/{role_counts['A']}",
                "sub": f"{len(roster_df)} gioc. · {len(roster_data.get('rose', {}))} sq.",
            },
            {
                "label": "Infermeria Rosa",
                "value": f"{unav_cnt}",
                "sub": "Rosa al completo" if unav_cnt == 0 else f"{unav_cnt} indisponibili",
            },
        ],
        cols=4,
    )

    # Confronto radar + tabella riepilogo reparti
    col_radar, col_summary = st.columns([0.92, 1.28])

    with col_radar:
        st.markdown("#### Radar Forza Reparti")
        short_radar_names = {"P": "POR", "D": "DIF", "C": "CEN", "A": "ATT"}
        categories = [short_radar_names[r] for r in ROLE_ORDER]
        team_vals = [reparti_info.get(r, {}).get("Overall_titolari", 0.0) for r in ROLE_ORDER]
        avg_vals = [league_summary["league_avg"].get(r, 0.0) for r in ROLE_ORDER]
        best_vals = [league_summary["league_best"].get(r, {}).get("valore", 0.0) for r in ROLE_ORDER]
        best_labels = [league_summary["league_best"].get(r, {}).get("squadra", "-") for r in ROLE_ORDER]

        cat_closed = categories + [categories[0]]
        fig = go.Figure()
        fig.add_trace(
            go.Scatterpolar(
                r=best_vals + [best_vals[0]],
                theta=cat_closed,
                name="Best Lega",
                line={"color": "#3B82F6", "dash": "dot", "width": 2.2},
                hovertext=[f"Best: {sq} ({val:.1f})" for sq, val in zip(best_labels, best_vals)]
                + [f"Best: {best_labels[0]} ({best_vals[0]:.1f})"],
                hoverinfo="text+theta",
            )
        )
        fig.add_trace(
            go.Scatterpolar(
                r=avg_vals + [avg_vals[0]],
                theta=cat_closed,
                name="Media Lega",
                line={"color": "#8B92A0", "dash": "dash", "width": 1.8},
            )
        )
        fig.add_trace(
            go.Scatterpolar(
                r=team_vals + [team_vals[0]],
                theta=cat_closed,
                fill="toself",
                name=active_team,
                line={"color": "#22C55E", "width": 2.6},
                fillcolor="rgba(34, 197, 94, 0.20)",
            )
        )
        fig.update_layout(
            polar={"radialaxis": {"visible": True, "range": [45, 98], "nticks": 4}},
            margin={"l": 64, "r": 64, "t": 32, "b": 64},
            legend={"orientation": "h", "yanchor": "top", "y": -0.20, "xanchor": "center", "x": 0.5},
        )
        style_plotly_figure(fig, height=390)
        st.plotly_chart(fig, width="stretch")

    with col_summary:
        st.markdown("#### Sintesi Reparti & Classifica V_reale")
        rep_rows = []
        for role in ROLE_ORDER:
            d = reparti_info.get(role, {})
            best_r = league_summary["league_best"].get(role, {})
            rep_rows.append(
                {
                    "Rep.": ROLE_PILL_LABELS.get(role, role),
                    "OV": float(d.get("Overall_titolari", 0.0)),
                    "Med.": float(league_summary["league_avg"].get(role, 0.0)),
                    "xFM": float(d.get("xFM", 0.0)),
                    "Δ": float(d.get("Under/Over", 0.0)),
                    "Best": f"{best_r.get('valore', 0.0):.1f} ({str(best_r.get('squadra', '-')).split()[0][:5]})",
                }
            )
        st.dataframe(
            pd.DataFrame(rep_rows),
            hide_index=True,
            width="stretch",
            column_config={
                "Rep.": st.column_config.TextColumn("Rep.", width="small"),
                "OV": st.column_config.NumberColumn("OV", format="%.1f", width="small"),
                "Med.": st.column_config.NumberColumn("Med.", format="%.1f", width="small"),
                "xFM": st.column_config.NumberColumn("xFM", format="%.2f", width="small"),
                "Δ": st.column_config.NumberColumn("Δ", format="%+.2f", width="small"),
                "Best": st.column_config.TextColumn("Best", width="medium"),
            },
        )

        ranking_rows = [
            {
                "Squadra": sq,
                "V_reale": float(info["V_reale"]),
                "Mod.": info["modulo"],
                "Bonus": float(info["bonus_modificatore"]),
            }
            for sq, info in league_summary["teams"].items()
        ]
        ranking_df = pd.DataFrame(ranking_rows).sort_values("V_reale", ascending=False).reset_index(drop=True)
        st.dataframe(
            ranking_df,
            hide_index=True,
            height=225,
            width="stretch",
            column_config={
                "V_reale": st.column_config.NumberColumn("V_reale", format="%.2f"),
                "Mod.": st.column_config.TextColumn("Mod."),
                "Bonus": st.column_config.NumberColumn("+Mod.", format="+%.2f"),
            },
        )

    # Rosa attiva raggruppata per ruolo (Card Scout OLED full-width anti-clipping + toggle Tabella)
    hdr_rep, tog_tbl, tog_rep = st.columns([2.25, 0.9, 0.95])
    with hdr_rep:
        st.markdown(f"#### Rosa {active_team} per Reparto")
    with tog_tbl:
        view_as_table = st.toggle(
            "Tabella",
            value=False,
            key="rosters_view_as_table",
        )
    with tog_rep:
        show_rep_adv = st.toggle(
            "Avanzate",
            value=False,
            disabled=not view_as_table,
            key="rosters_show_all_cols",
        )

    if not view_as_table:
        for role in ROLE_ORDER:
            sub = roster_df[roster_df["R"] == role].sort_values("Overall", ascending=False)
            render_role_group_header(role, len(sub))
            rows_html: list[str] = []
            for rec in sub.to_dict(orient="records"):
                badges: list[str] = []
                st_inf = str(rec.get("stato_infermeria", STATO_DISPONIBILE) or STATO_DISPONIBILE)
                if st_inf != STATO_DISPONIBILE:
                    badges.append("IND")
                if str(rec.get("rigorista_badge", "") or "").strip():
                    badges.append("RIG")
                rows_html.append(
                    build_scout_player_row_html(
                        nome=str(rec.get("Nome", "—")),
                        ruolo=str(rec.get("R", role)),
                        squadra=str(rec.get("Squadra", "—")),
                        stat1_label="COSTO",
                        stat1_val=f"{int(rec.get('Costo', 0) or 0)} cr",
                        stat2_label="xFM",
                        stat2_val=f"{float(rec.get('xFM', 0.0) or 0.0):.2f}",
                        main_val=f"{float(rec.get('Overall', 0.0) or 0.0):.1f}",
                        main_label="OVERALL",
                        badges=badges,
                    )
                )
            render_scout_player_list(rows_html)
    else:
        if show_rep_adv:
            outfield_cols = [
                "Nome", "Squadra", "Infermeria", "Costo", "Overall", "xFM", "FM",
                "PV/G", "Tit%", "Gol", "Ass", "Amm", "Esp", "Under/Over", "xPV", "Forma", "PCA Classic",
            ]
            gk_cols = [
                "Nome", "Squadra", "Infermeria", "Costo", "Overall", "xFM", "FM",
                "PV/G", "Tit%", "Gs", "Amm", "Esp", "Under/Over", "xPV", "Forma", "PCA Classic",
            ]
        else:
            outfield_cols = ["Nome", "Infermeria", "Costo", "Overall", "xFM", "FM", "PV/G", "Gol", "Ass"]
            gk_cols = ["Nome", "Infermeria", "Costo", "Overall", "xFM", "FM", "PV/G", "Gs"]

        c_left, c_right = st.columns(2)
        for idx, role in enumerate(ROLE_ORDER):
            target_col = c_left if idx % 2 == 0 else c_right
            with target_col:
                sub = roster_df[roster_df["R"] == role].sort_values("Overall", ascending=False)
                render_role_group_header(role, len(sub))
                detail_cols = gk_cols if role == "P" else outfield_cols
                cols_present = [c for c in detail_cols if c in sub.columns]
                st.dataframe(
                    sub[cols_present],
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "Infermeria": st.column_config.TextColumn("Inf."),
                        "Costo": st.column_config.NumberColumn("Cr", format="%d"),
                        "Overall": st.column_config.ProgressColumn("OV", min_value=40.0, max_value=99.0, format="%.1f"),
                        "xFM": st.column_config.NumberColumn("xFM", format="%.2f"),
                        "FM": st.column_config.NumberColumn("FM", format="%.2f"),
                        "PV/G": st.column_config.TextColumn("PV", help="Partite a voto / giornate giocate"),
                        "Tit%": st.column_config.NumberColumn("Tit%", format="%.0f%%"),
                        "Gol": st.column_config.NumberColumn("Gol", format="%d"),
                        "Ass": st.column_config.NumberColumn("Ass", format="%d"),
                        "Amm": st.column_config.NumberColumn("Amm", format="%d"),
                        "Esp": st.column_config.NumberColumn("Esp", format="%d"),
                        "Gs": st.column_config.NumberColumn("Gs", format="%d"),
                        "Under/Over": st.column_config.NumberColumn("Δ", format="%+.2f"),
                        "xPV": st.column_config.NumberColumn("xPV", format="%.1f"),
                        "Forma": st.column_config.ProgressColumn("Forma", min_value=0.0, max_value=100.0, format="%.1f"),
                        "PCA Classic": st.column_config.NumberColumn("PCA", format="%.1f"),
                    },
                )

    if not roster_df.empty:
        st.markdown("#### Scheda Giocatore")
        ordered_roster = roster_df.sort_values(by=["Overall", "xFM"], ascending=[False, False]).reset_index(drop=True)
        card_opts = ordered_roster["Nome"].astype(str).tolist()
        sel_card_player = st.selectbox(
            "Seleziona un giocatore della tua rosa",
            options=card_opts,
            index=0,
            key=f"roster_card_player_{active_team}",
        )
        sel_card_row = ordered_roster[ordered_roster["Nome"].astype(str) == sel_card_player].iloc[0]
        voti_df = (
            pd.DataFrame()
            if is_demo_mode
            else _load_voti_giornate_cached_rosters(str(DEFAULT_VOTI_DIR))
        )
        render_player_card(sel_card_row, voti_giornate_df=voti_df, current_g=current_g)

    st.divider()
    with st.expander("⚙️ Gestione File Lega (Import Excel & Impostazioni Avanzate)", expanded=False):
        col_excel, col_manual = st.columns(2)

        # 1. Aggiungi nuova lega da Excel
        with col_excel:
            st.markdown("#### Aggiungi nuova lega da Excel")
            with st.form("upload_excel_league_form"):
                new_league_name = st.text_input("Nome nuova lega", placeholder="Es. Lega Amici 2026")
                new_budget = st.number_input("Budget asta", min_value=100, max_value=2000, value=500, step=50)
                new_mod = st.checkbox("Modificatore Difesa attivo", value=True)
                uploaded_xlsx = st.file_uploader(
                    "Carica file Excel rose (stile Leghe Fantacalcio)",
                    type=["xlsx"],
                )
                submit_xlsx = st.form_submit_button("Importa lega da Excel")

            if submit_xlsx:
                if uploaded_xlsx is None:
                    st.error("Carica prima un file `.xlsx`.")
                elif not new_league_name.strip():
                    st.error("Inserisci un nome per la nuova lega.")
                else:
                    try:
                        with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
                            tmp.write(uploaded_xlsx.getvalue())
                            tmp_path = Path(tmp.name)
                        out_path = DATA_ROSTERS_DIR / f"{slugify_league_name(new_league_name)}.json"
                        payload = parse_rose_lega(
                            path=tmp_path,
                            output_path=out_path,
                            nome_lega=new_league_name.strip(),
                            budget_asta=int(new_budget),
                            modificatore_difesa=bool(new_mod),
                            listone_df=master_df,
                        )
                        tmp_path.unlink(missing_ok=True)
                        on_rosters_changed()
                        st.success(
                            f"Lega **{payload['nome_lega']}** importata ({len(payload['rose'])} squadre) "
                            f"in `{out_path.name}`!"
                        )
                    except Exception as exc:
                        st.error(f"Errore importazione Excel: {exc}")

        # 2. Crea / Modifica rosa manuale e impostazioni lega
        with col_manual:
            st.markdown("#### Impostazioni Lega Corrente")
            with st.form("edit_current_league_settings"):
                teams_in_league = list(roster_data.get("rose", {}).keys())
                cur_user = roster_data.get("squadra_utente")
                cur_idx = teams_in_league.index(cur_user) if cur_user in teams_in_league else 0
                selected_default_team = st.selectbox("Squadra utente predefinita", teams_in_league, index=cur_idx)
                edit_budget = st.number_input(
                    "Budget asta lega",
                    min_value=100,
                    max_value=2000,
                    value=int(roster_data.get("budget_asta", 500)),
                    step=50,
                )
                edit_mod = st.checkbox(
                    "Modificatore Difesa (salva su JSON)",
                    value=bool(roster_data.get("modificatore_difesa", True)),
                )
                save_settings = st.form_submit_button("Aggiorna impostazioni lega corrente")

            if save_settings:
                updated = dict(roster_data)
                updated["squadra_utente"] = selected_default_team
                updated["budget_asta"] = int(edit_budget)
                updated["modificatore_difesa"] = bool(edit_mod)
                updated["source_updated_at"] = round(time.time(), 3)
                save_roster_file(updated, roster_path)
                on_rosters_changed()
                st.success(f"Impostazioni salvate in `{roster_path.name}`.")

            st.markdown("#### Modifica Rapida Rosa (Legacy)")
            manual_team_name = st.text_input(
                "Nome squadra (esistente o nuovo)",
                value=active_team,
                key="manual_roster_team_name",
            )
            existing_names = (
                extract_team_player_names(roster_data, manual_team_name)
                if manual_team_name in roster_data.get("rose", {})
                else []
            )
            existing_set = set(existing_names)

            selected_by_role: dict[str, list[str]] = {}
            for role in ROLE_ORDER:
                opts = master_df[master_df["R"] == role]["Nome"].astype(str).tolist()
                defaults = [n for n in opts if n in existing_set]
                selected_by_role[role] = st.multiselect(
                    f"Seleziona {ROLE_NAMES[role]}",
                    options=opts,
                    default=defaults,
                    key=f"manual_select_{role}",
                )

            if st.button("Salva rosa manuale", key="save_manual_roster_btn"):
                if not manual_team_name.strip():
                    st.error("Inserisci un nome squadra valido.")
                else:
                    chosen_names = [
                        nm for role in ROLE_ORDER for nm in selected_by_role[role]
                    ]
                    lookup = master_df.set_index("Nome")[["Id", "R", "Squadra"]].to_dict(orient="index")
                    entries = []
                    for nm in chosen_names:
                        meta = lookup.get(nm, {})
                        entries.append(
                            {
                                "nome": nm,
                                "costo": cost_map.get(nm.lower(), 1),
                                "id_fantacalcio": int(meta.get("Id", 0)),
                                "ruolo": str(meta.get("R", "")),
                                "squadra_serie_a": str(meta.get("Squadra", "")),
                            }
                        )
                    updated = dict(roster_data)
                    updated_rose = dict(updated.get("rose", {}))
                    updated_rose[manual_team_name.strip()] = entries
                    updated["rose"] = updated_rose
                    updated["source_updated_at"] = round(time.time(), 3)
                    save_roster_file(updated, roster_path)
                    on_rosters_changed()
                    st.success(
                        f"Rosa **{manual_team_name.strip()}** ({len(entries)} giocatori) salvata in `{roster_path.name}`."
                    )


def _prepare_active_roster_df(
    master_df: pd.DataFrame,
    roster_data: dict[str, Any],
    active_team: str,
) -> tuple[pd.DataFrame, dict[str, int], int, int, int, int]:
    """Prepara il DataFrame della rosa attiva con costi, infermeria e contatori."""
    current_g = detect_current_matchday(master_df)
    active_names = extract_team_player_names(roster_data, active_team)
    active_set_lower = {n.strip().lower() for n in active_names}
    roster_df = master_df[
        master_df["Nome"].astype(str).str.strip().str.lower().isin(active_set_lower)
    ].copy()
    roster_df = enrich_classic_stats_columns(roster_df, current_g=current_g)

    cost_map: dict[str, int] = {}
    tot_spesi = 0
    for item in roster_data.get("rose", {}).get(active_team, []):
        if isinstance(item, dict):
            c_val = int(item.get("costo", 0) or 0)
            cost_map[str(item.get("nome", "")).strip().lower()] = c_val
            tot_spesi += c_val
    budget_asta = int(roster_data.get("budget_asta", 500) or 500)
    crediti_residui = compute_team_remaining_credits(roster_data, active_team)
    roster_df["Costo"] = roster_df["Nome"].astype(str).str.strip().str.lower().map(cost_map).fillna(0).astype(int)
    if "stato_infermeria" in roster_df.columns:
        stops_s = roster_df["giornate_stop"] if "giornate_stop" in roster_df.columns else [0] * len(roster_df)
        roster_df["Infermeria"] = [
            format_injury_badge(st_i, sp_i)
            for st_i, sp_i in zip(roster_df["stato_infermeria"], stops_s)
        ]
        unav_cnt = int((roster_df["stato_infermeria"].astype(str) != STATO_DISPONIBILE).sum())
    else:
        roster_df["Infermeria"] = "✅"
        unav_cnt = 0
    return roster_df, cost_map, current_g, tot_spesi, budget_asta, unav_cnt


def render_manual_league_builder_view(
    master_df: pd.DataFrame,
    roster_data: dict[str, Any],
    roster_path: Path,
    on_rosters_changed: Any,
    is_demo_mode: bool = False,
    all_roster_files: list[Path] | None = None,
    can_save_first_live_league: bool = False,
) -> None:
    """Wrapper pubblico del Compositore Manuale / Gestione Giocatori."""
    _render_manual_league_builder(
        master_df=master_df,
        active_roster_data=roster_data,
        on_rosters_changed=on_rosters_changed,
        is_demo_mode=is_demo_mode,
        all_roster_files=all_roster_files,
        active_roster_path=roster_path,
        can_save_first_live_league=can_save_first_live_league,
    )


def render_team_roster_view(
    master_df: pd.DataFrame,
    roster_data: dict[str, Any],
    roster_path: Path,
    active_team: str,
    on_rosters_changed: Any,
    is_demo_mode: bool = False,
) -> None:
    """Vista B (`Rosa`): lista giocatori per ruolo, Player Card, Export CSV/JSON e CTA `Gestisci giocatori`."""
    _ = on_rosters_changed
    roster_df, _cost_map, current_g, _tot_spesi, _budget_asta, _unav_cnt = _prepare_active_roster_df(
        master_df=master_df,
        roster_data=roster_data,
        active_team=active_team,
    )

    c_ord, c_csv, c_json = st.columns([1.8, 1.0, 1.0], vertical_alignment="center")
    with c_ord:
        order_label = st.radio(
            "Ordine ruoli",
            options=["A → P", "P → A"],
            index=1,
            horizontal=True,
            key=f"rose_role_order_{active_team}",
            label_visibility="collapsed",
        )
    export_cols = [c for c in ("R", "Nome", "Squadra", "Costo", "Overall", "xFM", "FM", "PV/G", "Tit%", "Gol", "Ass", "Gs") if c in roster_df.columns]
    safe_team_slug = slugify_league_name(active_team)
    with c_csv:
        st.download_button(
            "Export CSV",
            data=roster_df[export_cols].to_csv(index=False).encode("utf-8") if not roster_df.empty else b"",
            file_name=f"rosa_{safe_team_slug}.csv",
            mime="text/csv",
            key=f"rose_export_csv_{active_team}",
            width="stretch",
        )
    with c_json:
        st.download_button(
            "Export JSON",
            data=json.dumps(roster_data, ensure_ascii=False, indent=2).encode("utf-8"),
            file_name=f"{roster_path.stem}.json",
            mime="application/json",
            key=f"rose_export_json_{active_team}",
            width="stretch",
        )

    roles_seq = ("A", "C", "D", "P") if order_label == "A → P" else ROLE_ORDER
    for role in roles_seq:
        sub = roster_df[roster_df["R"] == role].sort_values("Overall", ascending=False)
        render_role_group_header(role, len(sub))
        rows_html: list[str] = []
        for rec in sub.to_dict(orient="records"):
            badges: list[str] = []
            st_inf = str(rec.get("stato_infermeria", STATO_DISPONIBILE) or STATO_DISPONIBILE)
            if st_inf != STATO_DISPONIBILE:
                badges.append("IND")
            if str(rec.get("rigorista_badge", "") or "").strip():
                badges.append("RIG")
            rows_html.append(
                build_scout_player_row_html(
                    nome=str(rec.get("Nome", "—")),
                    ruolo=str(rec.get("R", role)),
                    squadra=str(rec.get("Squadra", "—")),
                    stat1_label="COSTO",
                    stat1_val=f"{int(rec.get('Costo', 0) or 0)} cr",
                    stat2_label="xFM",
                    stat2_val=f"{float(rec.get('xFM', 0.0) or 0.0):.2f}",
                    main_val=f"{float(rec.get('Overall', 0.0) or 0.0):.1f}",
                    main_label="OVERALL",
                    badges=badges,
                )
            )
        render_scout_player_list(rows_html)

    if not roster_df.empty:
        with st.expander("Scheda Giocatore", expanded=False):
            ordered_roster = roster_df.sort_values(by=["Overall", "xFM"], ascending=[False, False]).reset_index(drop=True)
            card_opts = ordered_roster["Nome"].astype(str).tolist()
            sel_card_player = st.selectbox(
                "Seleziona un giocatore della tua rosa",
                options=card_opts,
                index=0,
                key=f"roster_card_player_{active_team}",
            )
            sel_card_row = ordered_roster[ordered_roster["Nome"].astype(str) == sel_card_player].iloc[0]
            voti_df = (
                pd.DataFrame()
                if is_demo_mode
                else _load_voti_giornate_cached_rosters(str(DEFAULT_VOTI_DIR))
            )
            render_player_card(sel_card_row, voti_giornate_df=voti_df, current_g=current_g)

    st.divider()
    if st.button(
        "Gestisci giocatori",
        key="rose_manage_players_btn",
        type="primary",
        width="stretch",
    ):
        loaded_draft = _normalize_loaded_draft(roster_data)
        st.session_state["manual_league_draft"] = loaded_draft
        st.session_state["mb_active_team"] = active_team
        st.session_state["mb_quick_edit_mode"] = True
        st.session_state["mb_source_roster_path"] = str(roster_path)
        st.session_state["mb_source_league_name"] = str(loaded_draft.get("nome_lega") or "")
        st.session_state["rose_screen"] = "builder"
        st.session_state["pending_rosters_view"] = "🛠️ Componi Lega Manualmente"
        st.session_state.pop("mb_last_player", None)
        st.session_state.pop("mb_credits_sync", None)
        _bump_builder_rev()
        st.toast(f"Lega caricata per la modifica rapida di {active_team}!")
        st.rerun()


def render_league_analysis_view(
    master_df: pd.DataFrame,
    roster_data: dict[str, Any],
    roster_path: Path,
    active_team: str,
    league_summary: dict[str, Any],
    on_rosters_changed: Any,
    is_demo_mode: bool = False,
) -> None:
    """Vista C (`Analisi Lega`): KPI OLED, Radar Reparti, Classifica `V_reale` e gestione file JSON."""
    _ = is_demo_mode
    team_info = league_summary["teams"].get(active_team, {})
    reparti_info = team_info.get("reparti", {})
    roster_df, cost_map, _current_g, tot_spesi, budget_asta, unav_cnt = _prepare_active_roster_df(
        master_df=master_df,
        roster_data=roster_data,
        active_team=active_team,
    )
    crediti_residui = compute_team_remaining_credits(roster_data, active_team)
    role_counts = {r: int((roster_df["R"] == r).sum()) for r in ROLE_ORDER}
    overspent = tot_spesi - budget_asta
    cr_delta = f"Sforamento +{overspent} cr ({tot_spesi}/{budget_asta})" if overspent > 0 else f"Spesi {tot_spesi} / {budget_asta} cr"

    render_oled_kpi_grid(
        [
            {
                "label": "Valore Rosa (V_reale)",
                "value": f"{team_info.get('V_reale', 0.0):.2f}",
                "sub": f"{team_info.get('modulo', '-') or '-'} · Mod. +{team_info.get('bonus_modificatore', 0.0):.2f}",
            },
            {
                "label": "Crediti Residui",
                "value": f"{crediti_residui}",
                "sub": cr_delta,
            },
            {
                "label": "Reparti in Rosa",
                "value": f"{role_counts['P']}/{role_counts['D']}/{role_counts['C']}/{role_counts['A']}",
                "sub": f"{len(roster_df)} gioc. · {len(roster_data.get('rose', {}))} sq.",
            },
            {
                "label": "Infermeria Rosa",
                "value": f"{unav_cnt}",
                "sub": "Rosa al completo" if unav_cnt == 0 else f"{unav_cnt} indisponibili",
            },
        ],
        cols=4,
    )

    col_radar, col_summary = st.columns([0.92, 1.28])
    with col_radar:
        st.markdown("#### Radar Forza Reparti")
        short_radar_names = {"P": "POR", "D": "DIF", "C": "CEN", "A": "ATT"}
        categories = [short_radar_names[r] for r in ROLE_ORDER]
        team_vals = [reparti_info.get(r, {}).get("Overall_titolari", 0.0) for r in ROLE_ORDER]
        avg_vals = [league_summary["league_avg"].get(r, 0.0) for r in ROLE_ORDER]
        best_vals = [league_summary["league_best"].get(r, {}).get("valore", 0.0) for r in ROLE_ORDER]
        best_labels = [league_summary["league_best"].get(r, {}).get("squadra", "-") for r in ROLE_ORDER]

        cat_closed = categories + [categories[0]]
        fig = go.Figure()
        fig.add_trace(
            go.Scatterpolar(
                r=best_vals + [best_vals[0]],
                theta=cat_closed,
                name="Best Lega",
                line={"color": "#3B82F6", "dash": "dot", "width": 2.2},
                hovertext=[f"Best: {sq} ({val:.1f})" for sq, val in zip(best_labels, best_vals)]
                + [f"Best: {best_labels[0]} ({best_vals[0]:.1f})"],
                hoverinfo="text+theta",
            )
        )
        fig.add_trace(
            go.Scatterpolar(
                r=avg_vals + [avg_vals[0]],
                theta=cat_closed,
                name="Media Lega",
                line={"color": "#8B92A0", "dash": "dash", "width": 1.8},
            )
        )
        fig.add_trace(
            go.Scatterpolar(
                r=team_vals + [team_vals[0]],
                theta=cat_closed,
                fill="toself",
                name=active_team,
                line={"color": "#22C55E", "width": 2.6},
                fillcolor="rgba(34, 197, 94, 0.20)",
            )
        )
        fig.update_layout(
            polar={"radialaxis": {"visible": True, "range": [45, 98], "nticks": 4}},
            margin={"l": 64, "r": 64, "t": 32, "b": 64},
            legend={"orientation": "h", "yanchor": "top", "y": -0.20, "xanchor": "center", "x": 0.5},
        )
        style_plotly_figure(fig, height=390)
        st.plotly_chart(fig, width="stretch")

    with col_summary:
        st.markdown("#### Sintesi Reparti & Classifica V_reale")
        rep_rows = []
        for role in ROLE_ORDER:
            d = reparti_info.get(role, {})
            best_r = league_summary["league_best"].get(role, {})
            rep_rows.append(
                {
                    "Rep.": ROLE_PILL_LABELS.get(role, role),
                    "OV": float(d.get("Overall_titolari", 0.0)),
                    "Med.": float(league_summary["league_avg"].get(role, 0.0)),
                    "xFM": float(d.get("xFM", 0.0)),
                    "Δ": float(d.get("Under/Over", 0.0)),
                    "Best": f"{best_r.get('valore', 0.0):.1f} ({str(best_r.get('squadra', '-')).split()[0][:5]})",
                }
            )
        st.dataframe(
            pd.DataFrame(rep_rows),
            hide_index=True,
            width="stretch",
            column_config={
                "Rep.": st.column_config.TextColumn("Rep.", width="small"),
                "OV": st.column_config.NumberColumn("OV", format="%.1f", width="small"),
                "Med.": st.column_config.NumberColumn("Med.", format="%.1f", width="small"),
                "xFM": st.column_config.NumberColumn("xFM", format="%.2f", width="small"),
                "Δ": st.column_config.NumberColumn("Δ", format="%+.2f", width="small"),
                "Best": st.column_config.TextColumn("Best", width="medium"),
            },
        )

        ranking_rows = [
            {
                "Squadra": sq,
                "V_reale": float(info["V_reale"]),
                "Mod.": info["modulo"],
                "Bonus": float(info["bonus_modificatore"]),
            }
            for sq, info in league_summary["teams"].items()
        ]
        ranking_df = pd.DataFrame(ranking_rows).sort_values("V_reale", ascending=False).reset_index(drop=True)
        st.dataframe(
            ranking_df,
            hide_index=True,
            height=225,
            width="stretch",
            column_config={
                "V_reale": st.column_config.NumberColumn("V_reale", format="%.2f"),
                "Mod.": st.column_config.TextColumn("Mod."),
                "Bonus": st.column_config.NumberColumn("+Mod.", format="+%.2f"),
            },
        )

    st.divider()
    with st.expander("Gestione File Lega (Import Excel & Impostazioni Avanzate)", expanded=False):
        col_excel, col_manual = st.columns(2)
        with col_excel:
            st.markdown("#### Aggiungi nuova lega da Excel")
            with st.form("upload_excel_league_form_v5"):
                new_league_name = st.text_input("Nome nuova lega", placeholder="Es. Lega Demo 2026")
                new_budget = st.number_input("Budget asta", min_value=100, max_value=2000, value=500, step=50)
                new_mod = st.checkbox("Modificatore Difesa attivo", value=True)
                uploaded_xlsx = st.file_uploader(
                    "Carica file Excel rose (stile Leghe Fantacalcio)",
                    type=["xlsx"],
                    key="analysis_upload_excel",
                )
                submit_xlsx = st.form_submit_button("Importa lega da Excel")
            if submit_xlsx:
                if uploaded_xlsx is None:
                    st.error("Carica prima un file `.xlsx`.")
                elif not new_league_name.strip():
                    st.error("Inserisci un nome per la nuova lega.")
                else:
                    try:
                        with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
                            tmp.write(uploaded_xlsx.getvalue())
                            tmp_path = Path(tmp.name)
                        out_path = DATA_ROSTERS_DIR / f"{slugify_league_name(new_league_name)}.json"
                        payload = parse_rose_lega(
                            path=tmp_path,
                            output_path=out_path,
                            nome_lega=new_league_name.strip(),
                            budget_asta=int(new_budget),
                            modificatore_difesa=bool(new_mod),
                            listone_df=master_df,
                        )
                        tmp_path.unlink(missing_ok=True)
                        on_rosters_changed()
                        st.success(
                            f"Lega **{payload['nome_lega']}** importata ({len(payload['rose'])} squadre) "
                            f"in `{out_path.name}`!"
                        )
                    except Exception as exc:
                        st.error(f"Errore importazione Excel: {exc}")

        with col_manual:
            st.markdown("#### Impostazioni Lega Corrente")
            with st.form("edit_current_league_settings_v5"):
                teams_in_league = list(roster_data.get("rose", {}).keys())
                cur_user = roster_data.get("squadra_utente")
                cur_idx = teams_in_league.index(cur_user) if cur_user in teams_in_league else 0
                selected_default_team = st.selectbox("Squadra utente predefinita", teams_in_league, index=cur_idx)
                edit_budget = st.number_input(
                    "Budget asta lega",
                    min_value=100,
                    max_value=2000,
                    value=int(roster_data.get("budget_asta", 500)),
                    step=50,
                )
                edit_mod = st.checkbox(
                    "Modificatore Difesa (salva su JSON)",
                    value=bool(roster_data.get("modificatore_difesa", True)),
                )
                save_settings = st.form_submit_button("Aggiorna impostazioni lega corrente")
            if save_settings:
                updated = dict(roster_data)
                updated["squadra_utente"] = selected_default_team
                updated["budget_asta"] = int(edit_budget)
                updated["modificatore_difesa"] = bool(edit_mod)
                updated["source_updated_at"] = round(time.time(), 3)
                save_roster_file(updated, roster_path)
                on_rosters_changed()
                st.success(f"Impostazioni salvate in `{roster_path.name}`.")
            st.caption(f"Costi salvati per {len(cost_map)} giocatori nella squadra corrente.")
