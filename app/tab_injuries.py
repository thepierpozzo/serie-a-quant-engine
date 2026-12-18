"""Tab 6 — Gestione Infermeria & Squalificati (FotMob + Override Manuali)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import pandas as pd
import streamlit as st

from app.ui_theme import ROLE_PILL_LABELS, render_empty_state, render_kpi_row
from engine.injuries import (
    ALLOWED_INJURY_STATUSES,
    DEFAULT_INFORTUNI_PATH,
    LONG_TERM_STOP_THRESHOLD,
    STATO_DISPONIBILE,
    STATO_IN_DUBBIO,
    default_stop_for_status,
    format_injury_badge,
    load_injuries,
    normalize_injury_status,
    save_manual_injury_override,
)
from engine.lineup_optimizer import extract_team_player_names
from engine.metrics import (
    ROLE_ORDER,
    detect_current_matchday,
    recompute_metrics_after_injury_update,
)


def _merge_override_in_memory(
    base_inj_df: pd.DataFrame,
    nome: str,
    squadra: str,
    stato_infermeria: str,
    giornate_stop: int,
    motivo: str,
    rientro_stimato: str,
) -> pd.DataFrame:
    """Applica un override manuale in memoria (usato in Demo Mode senza mutare `data/demo/`)."""
    stato_clean = normalize_injury_status(stato_infermeria)
    stop_clean = 0 if stato_clean in (STATO_DISPONIBILE, STATO_IN_DUBBIO) else max(1, int(giornate_stop))

    out = base_inj_df.copy()
    if not out.empty and "Nome" in out.columns:
        out = out[out["Nome"].astype(str).str.strip().str.lower() != nome.strip().lower()].copy()

    new_row = pd.DataFrame(
        [
            {
                "Nome": nome.strip(),
                "Squadra": squadra.strip(),
                "stato_infermeria": stato_clean,
                "giornate_stop": stop_clean,
                "rientro_stimato": rientro_stimato.strip(),
                "motivo": motivo.strip() or ("Override manuale (demo)" if stato_clean != STATO_DISPONIBILE else "Rientrato (demo)"),
                "fonte": "manual",
            }
        ]
    )
    return pd.concat([out, new_row], ignore_index=True)


def render_tab_injuries(
    master_df: pd.DataFrame,
    roster_data: dict[str, Any],
    active_team: str,
    all_rostered_names: set[str],
    infortuni_path: Path | str = DEFAULT_INFORTUNI_PATH,
    parquet_path: Path | str | None = None,
    is_demo_mode: bool = False,
    on_data_updated: Callable[[], None] | None = None,
) -> None:
    """Renderizza la Tab 6: KPI infermeria, tabella indisponibili filtrabile e override manuale."""
    st.subheader("🏥 Infermeria & Squalificati — Serie A")

    current_g = detect_current_matchday(master_df)
    my_roster_names = set(extract_team_player_names(roster_data, active_team))
    my_roster_lower = {n.strip().lower() for n in my_roster_names}
    all_rostered_lower = {n.strip().lower() for n in all_rostered_names}

    # Costruisci vista arricchita dal master_df (già aggiornato con sconti infermeria)
    work = master_df.copy()
    if "stato_infermeria" not in work.columns:
        work["stato_infermeria"] = STATO_DISPONIBILE
    if "giornate_stop" not in work.columns:
        work["giornate_stop"] = 0
    if "rientro_stimato" not in work.columns:
        work["rientro_stimato"] = ""
    if "motivo_stop" not in work.columns:
        work["motivo_stop"] = ""
    if "fonte_infermeria" not in work.columns:
        work["fonte_infermeria"] = ""

    work["stato_infermeria"] = work["stato_infermeria"].map(normalize_injury_status)
    work["giornate_stop"] = pd.to_numeric(work["giornate_stop"], errors="coerce").fillna(0).astype(int)
    work["Stato"] = [
        format_injury_badge(s, g) for s, g in zip(work["stato_infermeria"], work["giornate_stop"])
    ]
    work["_name_lower"] = work["Nome"].astype(str).str.strip().str.lower()

    active_unav_mask = work["stato_infermeria"] != STATO_DISPONIBILE
    my_unav_mask = active_unav_mask & work["_name_lower"].isin(my_roster_lower)
    long_term_mask = work["giornate_stop"] >= LONG_TERM_STOP_THRESHOLD
    manual_mask = work["fonte_infermeria"].astype(str).str.lower() == "manual"

    # KPI superiori
    n_unav_all = int(active_unav_mask.sum())
    n_unav_my = int(my_unav_mask.sum())
    n_long_term = int(long_term_mask.sum())
    n_manual = int(manual_mask.sum())
    render_kpi_row(
        [
            {
                "label": "Indisponibili Serie A",
                "value": str(n_unav_all),
                "delta": "Infortunati, squalificati o in dubbio",
                "accent": "amber",
            },
            {
                "label": f"Indisponibili {active_team}",
                "value": str(n_unav_my),
                "delta": "Nessun assente in rosa" if n_unav_my == 0 else "Da gestire prima della giornata",
                "accent": "emerald" if n_unav_my == 0 else "rose",
            },
            {
                "label": "Lungodegenti (≥ 4g)",
                "value": str(n_long_term),
                "delta": "Impatto rilevante su xPV e scambi",
                "accent": "rose" if n_long_term > 0 else "slate",
            },
            {
                "label": "Override Manuali",
                "value": str(n_manual),
                "delta": "Priorità assoluta su FotMob",
                "accent": "cyan",
            },
        ]
    )

    st.divider()

    # Sezione A — Tabella indisponibili filtrabile
    st.markdown("### Sezione A — Giocatori Indisponibili & In Dubbio")
    f1, f2, f3 = st.columns([1.8, 1.4, 1.3])
    with f1:
        scope = st.radio(
            "Ambito",
            options=["Solo la mia rosa", "Solo giocatori nelle 8 rose", "Tutta la Serie A"],
            index=2,
            horizontal=True,
            key="injuries_scope_radio",
        )
    with f2:
        search_q = st.text_input(
            "Cerca giocatore o squadra",
            placeholder="Es. Inter, Bastoni...",
            key="injuries_search_input",
        )
    with f3:
        st.write("")
        show_manual_avail = st.checkbox(
            "Mostra override 'Disponibile'",
            value=False,
            key="injuries_show_manual_avail",
        )

    if show_manual_avail:
        table_mask = active_unav_mask | manual_mask
    else:
        table_mask = active_unav_mask

    view = work.loc[table_mask].copy()
    if scope == "Solo la mia rosa":
        view = view[view["_name_lower"].isin(my_roster_lower)]
    elif scope == "Solo giocatori nelle 8 rose":
        view = view[view["_name_lower"].isin(all_rostered_lower)]

    if search_q.strip():
        q = search_q.strip().lower()
        view = view[
            view["Nome"].astype(str).str.lower().str.contains(q, regex=False)
            | view["Squadra"].astype(str).str.lower().str.contains(q, regex=False)
        ]

    role_rank = {r: idx for idx, r in enumerate(ROLE_ORDER)}
    view["_rk"] = view["R"].map(role_rank).fillna(9)
    view = view.sort_values(
        by=["giornate_stop", "Overall", "_rk"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    if view.empty:
        render_empty_state(
            "✅",
            "Infermeria libera",
            "Nessun giocatore indisponibile o in dubbio per i filtri selezionati.",
        )
    else:
        disp = pd.DataFrame(
            {
                "Ruolo": view["R"].astype(str).map(lambda r: ROLE_PILL_LABELS.get(r, r)),
                "Nome": view["Nome"].astype(str),
                "Squadra": view["Squadra"].astype(str),
                "Stato": view["Stato"].astype(str),
                "Stop (g)": view["giornate_stop"].astype(int),
                "Rientro Stimato": view["rientro_stimato"].astype(str).replace("", "—"),
                "Motivo": view["motivo_stop"].astype(str).replace("", "—"),
                "Fonte": view["fonte_infermeria"].astype(str).replace("", "fotmob"),
                "Overall": view["Overall"].round(1),
                "Pres. Attese": view["xPV"].round(1),
                "Prezzo Asta": view["PCA Classic"].round(1),
            }
        )
        st.dataframe(
            disp,
            hide_index=True,
            height=380,
            width="stretch",
            column_config={
                "Stop (g)": st.column_config.NumberColumn("Stop (g)", format="%d g"),
                "Overall": st.column_config.ProgressColumn("Overall", min_value=40.0, max_value=99.0, format="%.1f"),
                "Pres. Attese": st.column_config.NumberColumn("Pres. Attese", format="%.1f"),
                "Prezzo Asta": st.column_config.NumberColumn("Prezzo Asta", format="%.1f"),
            },
        )

    st.divider()

    # Sezione B — Override Manuale Persistente
    st.markdown("### Sezione B — Override Manuale Infermeria")
    if is_demo_mode:
        st.info(
            "🧪 **Demo Mode**: le modifiche manuali aggiornano la sessione corrente in tempo reale "
            "senza alterare i file tracciati in `data/demo/`."
        )
    else:
        st.caption(
            "Gli override manuali vengono salvati con `fonte = manual` in `data/raw/infortuni.csv` "
            "e hanno **priorità assoluta** sui successivi aggiornamenti automatici FotMob."
        )

    # Ordina i giocatori mettendo prima la propria rosa, poi il resto per Overall
    picker_df = work[["Nome", "R", "Squadra", "Overall", "stato_infermeria", "giornate_stop", "motivo_stop", "rientro_stimato", "_name_lower"]].copy()
    picker_df["_in_my_team"] = picker_df["_name_lower"].isin(my_roster_lower).astype(int)
    picker_df = picker_df.sort_values(
        by=["_in_my_team", "Overall", "Nome"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    options_labels: list[str] = []
    label_to_row: dict[str, dict[str, Any]] = {}
    for rec in picker_df.to_dict(orient="records"):
        prefix = "★ " if rec["_in_my_team"] else ""
        lbl = f"{prefix}{rec['Nome']} ({rec['R']} · {rec['Squadra']})"
        options_labels.append(lbl)
        label_to_row[lbl] = rec

    c_p, c_s, c_g = st.columns([2.0, 1.4, 1.0])
    with c_p:
        selected_label = st.selectbox(
            "Giocatore",
            options=options_labels,
            index=0,
            key="injury_override_player_select",
        )
    sel_rec = label_to_row[selected_label]
    curr_status = normalize_injury_status(sel_rec["stato_infermeria"])
    curr_status_idx = (
        ALLOWED_INJURY_STATUSES.index(curr_status)
        if curr_status in ALLOWED_INJURY_STATUSES
        else 0
    )

    with c_s:
        chosen_status = st.selectbox(
            "Stato infermeria",
            options=list(ALLOWED_INJURY_STATUSES),
            index=curr_status_idx,
            key=f"injury_override_status_{sel_rec['Nome']}",
        )

    default_stop = default_stop_for_status(chosen_status, current_round=current_g)
    if chosen_status == curr_status and int(sel_rec["giornate_stop"]) > 0 and chosen_status not in (STATO_DISPONIBILE, STATO_IN_DUBBIO):
        default_stop = int(sel_rec["giornate_stop"])

    with c_g:
        chosen_stop = st.number_input(
            "Giornate stop",
            min_value=0,
            max_value=max(1, 38 - current_g),
            value=min(max(0, default_stop), max(1, 38 - current_g)),
            step=1,
            disabled=(chosen_status in (STATO_DISPONIBILE, STATO_IN_DUBBIO)),
            key=f"injury_override_stop_{sel_rec['Nome']}_{chosen_status}",
        )

    c_m, c_r = st.columns([2.0, 1.4])
    with c_m:
        chosen_motivo = st.text_input(
            "Motivo / Note",
            value=str(sel_rec.get("motivo_stop", "") or ""),
            placeholder="Es. Lesione bicipite femorale, diffida, rientro in gruppo...",
            key=f"injury_override_motivo_{sel_rec['Nome']}",
        )
    with c_r:
        chosen_rientro = st.text_input(
            "Rientro stimato (opzionale)",
            value=str(sel_rec.get("rientro_stimato", "") or ""),
            placeholder="Es. G16 o 2027-01-15",
            key=f"injury_override_rientro_{sel_rec['Nome']}",
        )

    if st.button("Salva e Ricalcola", type="primary", key="injury_override_save_btn"):
        stop_to_save = 0 if chosen_status in (STATO_DISPONIBILE, STATO_IN_DUBBIO) else max(1, int(chosen_stop))
        budget_asta = int(roster_data.get("budget_asta", 500) or 500)
        n_teams = max(len(roster_data.get("rose", {})), 1)

        if is_demo_mode:
            base_inj = st.session_state.get("demo_injuries_df")
            if base_inj is None:
                base_inj = load_injuries(infortuni_path)
            updated_inj = _merge_override_in_memory(
                base_inj_df=base_inj,
                nome=str(sel_rec["Nome"]),
                squadra=str(sel_rec["Squadra"]),
                stato_infermeria=chosen_status,
                giornate_stop=stop_to_save,
                motivo=chosen_motivo,
                rientro_stimato=chosen_rientro,
            )
            st.session_state["demo_injuries_df"] = updated_inj
            sel_nm_lower = str(sel_rec["Nome"]).strip().lower()
            for ov_prefix in ("demo_prob_ov_", "demo_pstart_ov_"):
                ov_key = f"{ov_prefix}{active_team}"
                if ov_key in st.session_state and isinstance(st.session_state[ov_key], dict):
                    stale_keys = [
                        k for k in st.session_state[ov_key].keys()
                        if str(k).strip().lower() == sel_nm_lower
                    ]
                    for sk in stale_keys:
                        st.session_state[ov_key].pop(sk, None)
            st.success(
                f"Override Demo applicato in sessione per **{sel_rec['Nome']}** "
                f"({format_injury_badge(chosen_status, stop_to_save)})."
            )
            st.rerun()
        else:
            updated_inj = save_manual_injury_override(
                nome=str(sel_rec["Nome"]),
                squadra=str(sel_rec["Squadra"]),
                stato_infermeria=chosen_status,
                giornate_stop=stop_to_save,
                motivo=chosen_motivo,
                rientro_stimato=chosen_rientro,
                csv_path=infortuni_path,
            )
            recomputed = recompute_metrics_after_injury_update(
                master_df=master_df,
                injuries_df=updated_inj,
                current_g=current_g,
                budget_asta=budget_asta,
                num_squadre=n_teams,
            )
            if parquet_path is not None:
                pq_file = Path(parquet_path)
                pq_file.parent.mkdir(parents=True, exist_ok=True)
                recomputed.to_parquet(pq_file, index=False)
            if on_data_updated is not None:
                on_data_updated()
            st.success(
                f"Override salvato per **{sel_rec['Nome']}** "
                f"({format_injury_badge(chosen_status, stop_to_save)}) e metriche ricalcolate."
            )
            st.rerun()
