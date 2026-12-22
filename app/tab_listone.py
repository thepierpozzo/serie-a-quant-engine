"""Tab 1 — Listone Dinamico, Bug di Listone, Export CSV, Trend Giocatore e Storico Variazioni."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.player_card import render_player_card, render_player_card_from_data
from app.ui_theme import (
    ROLE_COLORS,
    ROLE_PILL_LABELS,
    render_alert_card,
    render_empty_state,
    render_kpi_row,
    style_plotly_figure,
)
from engine.ingestion import DEFAULT_VOTI_DIR, load_voti_giornate
from engine.injuries import STATO_DISPONIBILE, format_injury_badge
from engine.listone_changelog import (
    CHANGE_EXIT,
    CHANGE_NEW,
    CHANGE_PRICE_DOWN,
    CHANGE_PRICE_UP,
    CHANGE_TEAM,
    DEFAULT_CHANGELOG_PATH,
    compute_player_role_rank,
    get_player_matchday_trend,
    load_listone_changelog,
)
from engine.metrics import ROLE_ORDER, compute_listone_bugs, detect_current_matchday
from engine.player_profile import compare_two_players, enrich_classic_stats_columns
from engine.repair_auction import scale_auction_prices

LISTONE_COMPACT_COLS: list[str] = [
    "R",
    "Nome",
    "Squadra",
    "Infermeria",
    "Badge",
    "Overall",
    "Prezzo Asta (cr)",
    "xFM",
    "FM",
    "PV/G",
    "Tit%",
    "Gol",
    "Ass",
    "Under/Over",
]

LISTONE_DISPLAY_COLS: list[str] = [
    "R",
    "Nome",
    "Squadra",
    "Titolarità",
    "Infermeria",
    "Rigorista",
    "Badge",
    "Diff.",
    "Overall",
    "Prezzo Asta (cr)",
    "Max Bid (+15%)",
    "xFM",
    "FM",
    "PV/G",
    "Tit%",
    "Gol",
    "Ass",
    "Amm",
    "Esp",
    "Gs",
    "Under/Over",
    "xMV",
    "MV",
    "xPV",
    "Forma",
    "Trend",
    "FIA",
    "hMV",
    "hFM",
    "PMA Classic",
]

QUICK_TAG_OPTIONS: tuple[str, ...] = (
    "🎯 Rigoristi",
    "⚡ Bug di Listone",
    "💎 Occasioni",
    "🟨 Diffidati",
    "🏥 Infortunati/Squalificati",
)


@st.cache_data(show_spinner=False)
def _load_voti_giornate_cached(voti_dir_str: str) -> pd.DataFrame:
    vdir = Path(voti_dir_str)
    if not vdir.exists() or not any(vdir.glob("*.xlsx")):
        return pd.DataFrame()
    try:
        return load_voti_giornate(vdir)
    except Exception:
        return pd.DataFrame()


def _style_under_over(val: Any) -> str:
    if pd.isna(val):
        return ""
    v = float(val)
    if v <= -0.35:
        return "background-color: rgba(16, 185, 129, 0.24); color: #6EE7B7; font-weight: 700;"
    if v < -0.10:
        return "background-color: rgba(16, 185, 129, 0.12); color: #A7F3D0;"
    if v >= 0.45:
        return "background-color: rgba(244, 63, 94, 0.24); color: #FDA4AF; font-weight: 700;"
    if v > 0.15:
        return "background-color: rgba(245, 158, 11, 0.14); color: #FCD34D;"
    return ""


def _style_trend(val: Any) -> str:
    if pd.isna(val):
        return ""
    v = float(val)
    if v >= 0.50:
        return "color: #34D399; font-weight: 700;"
    if v <= -0.50:
        return "color: #FB7185; font-weight: 700;"
    return ""


def _render_player_comparison_view(
    work_df: pd.DataFrame,
    current_g: int,
    is_demo_mode: bool,
) -> None:
    """Renderizza la vista ⚔️ Confronto 1 vs 1 tra due giocatori del listone."""
    st.subheader("⚔️ Confronto Diretto 1 vs 1")

    if work_df.empty or len(work_df) < 2:
        render_empty_state(
            "⚔️",
            "Giocatori insufficienti per il confronto",
            "Servono almeno 2 giocatori nel listone per avviare il confronto diretto.",
        )
        return

    c_role, c_a, c_b = st.columns([0.85, 1.55, 1.55])
    with c_role:
        cmp_role = st.selectbox(
            "Filtra ruolo (opz.)",
            options=["Tutti", *ROLE_ORDER],
            index=0,
            key="cmp_role_filter",
        )

    pool_df = work_df.copy()
    if cmp_role != "Tutti" and "R" in pool_df.columns:
        pool_df = pool_df[pool_df["R"].astype(str).str.strip().str.upper() == cmp_role]
    if len(pool_df) < 2:
        pool_df = work_df.copy()
        st.info("Meno di 2 giocatori nel ruolo filtrato: mostro l'intero listone.")

    pool_df = pool_df.sort_values(by=["Overall", "xFM"], ascending=[False, False]).reset_index(drop=True)
    options_names = pool_df["Nome"].astype(str).tolist()
    labels_by_name: dict[str, str] = {}
    for rec in pool_df[["Nome", "R", "Squadra", "Overall"]].to_dict(orient="records"):
        nm = str(rec["Nome"])
        labels_by_name[nm] = f"[{rec['R']}] {nm} ({rec['Squadra']} · OV {float(rec['Overall']):.1f})"

    if st.session_state.get("cmp_player_a") not in options_names:
        st.session_state["cmp_player_a"] = options_names[0]
    if st.session_state.get("cmp_player_b") not in options_names:
        st.session_state["cmp_player_b"] = options_names[1] if len(options_names) > 1 else options_names[0]

    with c_a:
        sel_a = st.selectbox(
            "Giocatore A",
            options=options_names,
            format_func=lambda nm: labels_by_name.get(nm, nm),
            key="cmp_player_a",
        )
    with c_b:
        sel_b = st.selectbox(
            "Giocatore B",
            options=options_names,
            format_func=lambda nm: labels_by_name.get(nm, nm),
            key="cmp_player_b",
        )

    voti_df = (
        pd.DataFrame()
        if is_demo_mode
        else _load_voti_giornate_cached(str(DEFAULT_VOTI_DIR))
    )
    cmp_res = compare_two_players(work_df, player_a=sel_a, player_b=sel_b, voti_df=voti_df)
    card_a = cmp_res["player_a"]
    card_b = cmp_res["player_b"]
    verdict = cmp_res["verdict"]
    wins = cmp_res["wins"]

    if not cmp_res["same_role"]:
        st.info(
            f"Confronto cross-ruolo ({card_a['ruolo']} vs {card_b['ruolo']}): "
            "Overall e Forma sono normalizzati intra-ruolo; xFM, Gol, Assist e Gs riflettono ruoli diversi."
        )

    # 1. Player Card KPI + Griglie Presenze affiancate
    col_card_a, col_card_b = st.columns(2)
    with col_card_a:
        render_player_card_from_data(card_a)
    with col_card_b:
        render_player_card_from_data(card_b)

    # 2. Box Verdetto sintetico
    render_kpi_row(
        [
            {
                "label": "Titolarità & Sicurezza",
                "value": str(verdict["safety_winner_name"]),
                "delta": str(verdict["safety_text"]).replace("**", ""),
                "accent": "emerald" if verdict["safety_winner"] == "A" else ("cyan" if verdict["safety_winner"] == "B" else "slate"),
            },
            {
                "label": "Upside & Bonus",
                "value": str(verdict["upside_winner_name"]),
                "delta": str(verdict["upside_text"]).replace("**", ""),
                "accent": "emerald" if verdict["upside_winner"] == "A" else ("cyan" if verdict["upside_winner"] == "B" else "slate"),
            },
            {
                "label": "Verdetto Complessivo",
                "value": str(verdict["overall_winner_name"]),
                "delta": f"Metriche vinte: {wins['A']} - {wins['B']} ({wins['tie']} pari)",
                "accent": "emerald" if verdict["overall_winner"] == "A" else ("cyan" if verdict["overall_winner"] == "B" else "amber"),
            },
        ]
    )
    render_alert_card(
        severity="🟢" if verdict["overall_winner"] in ("A", "B") else "🟡",
        title=f"Verdetto 1 vs 1 — {card_a['nome']} vs {card_b['nome']}",
        detail=str(verdict["summary"]),
    )

    # 3. Radar Chart comparativo + Tabella Diff
    col_chart, col_diff = st.columns([1.05, 1.25])
    with col_chart:
        st.markdown("#### Profilo Comparativo Normalizzato (0–100)")
        prof = cmp_res["normalized_profile"]
        cats = [str(item["axis"]) for item in prof]
        vals_a = [float(item["a"]) for item in prof]
        vals_b = [float(item["b"]) for item in prof]
        cats_closed = cats + [cats[0]]

        fig_cmp = go.Figure()
        fig_cmp.add_trace(
            go.Scatterpolar(
                r=vals_a + [vals_a[0]],
                theta=cats_closed,
                fill="toself",
                name=card_a["nome"],
                line={"color": "#10B981", "width": 2.8},
                fillcolor="rgba(16, 185, 129, 0.22)",
            )
        )
        fig_cmp.add_trace(
            go.Scatterpolar(
                r=vals_b + [vals_b[0]],
                theta=cats_closed,
                fill="toself",
                name=card_b["nome"],
                line={"color": "#06B6D4", "width": 2.8},
                fillcolor="rgba(6, 182, 212, 0.20)",
            )
        )
        fig_cmp.update_layout(
            polar={"radialaxis": {"visible": True, "range": [0, 100]}},
            margin={"l": 45, "r": 45, "t": 30, "b": 30},
            legend={"orientation": "h", "yanchor": "bottom", "y": -0.18, "xanchor": "center", "x": 0.5},
        )
        style_plotly_figure(fig_cmp, height=420)
        st.plotly_chart(fig_cmp, width="stretch")

    with col_diff:
        st.markdown("#### Tabella Diff Metrica per Metrica")
        name_a = card_a["nome"]
        name_b = card_b["nome"]
        diff_rows = [
            {
                "Metrica": m["label"],
                name_a: m["display_a"],
                name_b: m["display_b"],
                "Delta (A−B)": m["delta_display"],
                "Vincitore": (
                    f"🟢 {m['winner_name']}"
                    if m["winner"] == "A"
                    else (
                        f"🔵 {m['winner_name']}"
                        if m["winner"] == "B"
                        else ("⚪ Pari" if m["winner"] == "tie" else "— N/D")
                    )
                ),
            }
            for m in cmp_res["metrics"]
        ]
        diff_df = pd.DataFrame(diff_rows)

        def _highlight_winner(row: pd.Series) -> list[str]:
            w = str(row["Vincitore"])
            styles = [""] * len(row)
            if w.startswith("🟢"):
                styles[1] = "background-color: rgba(16, 185, 129, 0.16); color: #6EE7B7; font-weight: 700;"
                styles[4] = "color: #6EE7B7; font-weight: 700;"
            elif w.startswith("🔵"):
                styles[2] = "background-color: rgba(6, 182, 212, 0.16); color: #67E8F9; font-weight: 700;"
                styles[4] = "color: #67E8F9; font-weight: 700;"
            return styles

        styled_diff = diff_df.style.apply(_highlight_winner, axis=1)
        st.dataframe(
            styled_diff,
            hide_index=True,
            height=470,
            width="stretch",
        )
        st.caption(
            f"Nota: `Volatilità (σ FM)`{', `Gol Subiti (Gs)`' if card_a['ruolo'] == 'P' or card_b['ruolo'] == 'P' else ''} "
            "premia il valore **più basso** (maggiore costanza / meno gol subiti)."
        )


def render_tab_listone(
    master_df: pd.DataFrame,
    all_rostered_names: set[str],
    default_budget: int = 500,
    changelog_path: Path | str | None = DEFAULT_CHANGELOG_PATH,
    is_demo_mode: bool = False,
) -> None:
    """Renderizza la Tab 1: Listone dinamico (o vista Confronto 1 vs 1)."""
    view_listone = "📋 Listone & Analisi"
    view_compare = "⚔️ Confronto 1 vs 1"
    selected_view = st.radio(
        "Vista Listone",
        options=[view_listone, view_compare],
        index=0,
        horizontal=True,
        key="listone_view_mode",
        label_visibility="collapsed",
    )

    work_df = master_df.copy()
    current_g = detect_current_matchday(work_df)
    work_df = enrich_classic_stats_columns(work_df, current_g=current_g)
    if "bug_badge" not in work_df.columns:
        work_df["bug_badge"] = compute_listone_bugs(work_df)
    else:
        work_df["bug_badge"] = work_df["bug_badge"].fillna("").astype(str)

    if selected_view == view_compare:
        _render_player_comparison_view(work_df=work_df, current_g=current_g, is_demo_mode=is_demo_mode)
        return

    st.subheader("📊 Listone Dinamico Classic")

    # Riga 1: filtri principali + Budget Asta
    c1, c2, c3, c4, c5 = st.columns([0.85, 1.15, 1.45, 1.05, 1.05])
    with c1:
        role_filter = st.selectbox(
            "Ruolo",
            options=["Tutti", *ROLE_ORDER],
            index=0,
            key="listone_role_filter",
        )
    with c2:
        teams_list = ["Tutte"] + sorted(work_df["Squadra"].dropna().astype(str).unique().tolist())
        team_filter = st.selectbox(
            "Squadra Serie A",
            options=teams_list,
            index=0,
            key="listone_team_filter",
        )
    with c3:
        search_query = st.text_input(
            "Cerca giocatore",
            placeholder="Es. Dimarco, Pulisic, Moretti...",
            key="listone_search",
        )
    with c4:
        max_pv = int(work_df["PV"].max()) if not work_df.empty else 13
        min_pv = st.slider(
            "PV minime",
            min_value=0,
            max_value=max(max_pv, 1),
            value=0,
            key="listone_min_pv",
        )
    with c5:
        budget_asta = st.number_input(
            "Budget Asta Lega",
            min_value=100,
            max_value=2000,
            value=int(default_budget) if default_budget > 0 else 500,
            step=50,
            help="Scala dinamicamente Prezzo Asta (PCA Classic) e Max Bid (+15%).",
            key="listone_budget_asta",
        )

    # Pre-calcolo prezzi scalati per lo slider fascia prezzo
    work_df = scale_auction_prices(work_df, budget_asta=int(budget_asta), base_budget=500)
    max_pca_scaled = max(10, int(round(float(work_df["Prezzo Asta (cr)"].max() or 100))))

    # Riga 2: Stato Lega, Tag Rapidi e Fascia Prezzo PCA
    f1, f2, f3 = st.columns([1.15, 1.85, 1.25])
    with f1:
        league_status = st.selectbox(
            "Stato Lega",
            options=["Tutti", "🟢 Solo Svincolati", "🔒 Già nelle Rose"],
            index=0,
            disabled=not bool(all_rostered_names),
            key="listone_league_status",
        )
    with f2:
        quick_tags = st.multiselect(
            "Tag Rapidi",
            options=list(QUICK_TAG_OPTIONS),
            default=[],
            placeholder="Filtra per Rigoristi, Bug di Listone, Occasioni...",
            key="listone_quick_tags",
        )
    with f3:
        price_range = st.slider(
            "Fascia Prezzo (PCA cr)",
            min_value=0,
            max_value=max_pca_scaled,
            value=(0, max_pca_scaled),
            step=1,
            key="listone_price_range",
        )

    # Applicazione filtri
    filtered = work_df.copy()
    rostered_lower = {n.strip().lower() for n in all_rostered_names if n.strip()}
    if rostered_lower:
        in_roster_mask = filtered["Nome"].astype(str).str.strip().str.lower().isin(rostered_lower)
        if league_status == "🟢 Solo Svincolati":
            filtered = filtered[~in_roster_mask]
        elif league_status == "🔒 Già nelle Rose":
            filtered = filtered[in_roster_mask]

    if role_filter != "Tutti":
        filtered = filtered[filtered["R"] == role_filter]
    if team_filter != "Tutte":
        filtered = filtered[filtered["Squadra"] == team_filter]
    if search_query.strip():
        q = search_query.strip().lower()
        filtered = filtered[filtered["Nome"].astype(str).str.lower().str.contains(q, regex=False)]
    if min_pv > 0:
        filtered = filtered[filtered["PV"] >= min_pv]

    p_lo, p_hi = price_range
    if p_lo > 0 or p_hi < max_pca_scaled:
        filtered = filtered[
            (filtered["Prezzo Asta (cr)"] >= float(p_lo))
            & (filtered["Prezzo Asta (cr)"] <= float(p_hi))
        ]

    # Colonne display badge
    if "stato_infermeria" in filtered.columns:
        stops_s = filtered["giornate_stop"] if "giornate_stop" in filtered.columns else [0] * len(filtered)
        filtered["Infermeria"] = [
            format_injury_badge(st_i, sp_i)
            for st_i, sp_i in zip(filtered["stato_infermeria"], stops_s)
        ]
    else:
        filtered["Infermeria"] = "✅"
    filtered["Titolarità"] = (
        filtered["titolarita_tag"].astype(str)
        if "titolarita_tag" in filtered.columns
        else "—"
    )
    filtered["Rigorista"] = (
        filtered["rigorista_badge"].fillna("").astype(str)
        if "rigorista_badge" in filtered.columns
        else ""
    )
    filtered["Badge"] = filtered["bug_badge"].fillna("").astype(str)
    filtered["Diff."] = (
        filtered["diffidato"].astype(bool).map(lambda d: "🟨" if d else "")
        if "diffidato" in filtered.columns
        else ""
    )

    # Filtro Tag Rapidi (logica OR tra tag selezionati per esplorazione agile)
    if quick_tags and not filtered.empty:
        tag_mask = pd.Series(False, index=filtered.index)
        if "🎯 Rigoristi" in quick_tags:
            tag_mask = tag_mask | (filtered["Rigorista"].astype(str).str.strip() != "")
        if "⚡ Bug di Listone" in quick_tags:
            tag_mask = tag_mask | filtered["Badge"].astype(str).str.contains("⚡ Bug", regex=False)
        if "💎 Occasioni" in quick_tags:
            tag_mask = tag_mask | (
                filtered["Badge"].astype(str).str.contains("💎", regex=False)
                | (
                    (pd.to_numeric(filtered["Under/Over"], errors="coerce").fillna(0.0) <= -0.35)
                    & (pd.to_numeric(filtered["PV"], errors="coerce").fillna(0) >= 4)
                )
            )
        if "🟨 Diffidati" in quick_tags:
            tag_mask = tag_mask | (filtered["Diff."].astype(str).str.strip() != "")
        if "🏥 Infortunati/Squalificati" in quick_tags and "stato_infermeria" in filtered.columns:
            tag_mask = tag_mask | (filtered["stato_infermeria"].astype(str) != STATO_DISPONIBILE)
        filtered = filtered[tag_mask]

    filtered = filtered.sort_values(by=["Overall", "xFM"], ascending=[False, False]).reset_index(drop=True)

    # KPI riepilogativi
    pen_cnt = int((filtered["Rigorista"].astype(str).str.strip() != "").sum()) if not filtered.empty else 0
    bug_cnt = int(filtered["Badge"].astype(str).str.contains("⚡ Bug", regex=False).sum()) if not filtered.empty else 0
    val_cnt = int(filtered["Badge"].astype(str).str.contains("💎", regex=False).sum()) if not filtered.empty else 0
    inj_cnt = (
        int((filtered["stato_infermeria"].astype(str) != STATO_DISPONIBILE).sum())
        if (not filtered.empty and "stato_infermeria" in filtered.columns)
        else 0
    )
    if not filtered.empty:
        top_ov = filtered.iloc[0]
        top_xfm = filtered.sort_values("xFM", ascending=False).iloc[0]
        top_ov_val = f"{float(top_ov['Overall']):.1f}"
        top_ov_delta = f"{top_ov['Nome']} ({top_ov['Squadra']})"
        top_xfm_val = f"{float(top_xfm['xFM']):.2f}"
        top_xfm_delta = f"{top_xfm['Nome']} ({top_xfm['Squadra']})"
    else:
        top_ov_val, top_ov_delta = "—", "Nessun giocatore"
        top_xfm_val, top_xfm_delta = "—", "Nessun giocatore"

    render_kpi_row(
        [
            {
                "label": "Giocatori Filtrati",
                "value": f"{len(filtered)} / {len(master_df)}",
                "delta": f"{league_status} · Budget {int(budget_asta)} cr",
                "accent": "cyan",
            },
            {
                "label": "Top Overall",
                "value": top_ov_val,
                "delta": top_ov_delta,
                "accent": "emerald",
            },
            {
                "label": "Top xFM",
                "value": top_xfm_val,
                "delta": top_xfm_delta,
                "accent": "amber",
            },
            {
                "label": "Bug & Segnali",
                "value": f"⚡ {bug_cnt} · 💎 {val_cnt}",
                "delta": f"🎯 {pen_cnt} rig. · 🏥 {inj_cnt} indisp.",
                "accent": "emerald" if (bug_cnt + val_cnt) > 0 else "slate",
            },
        ]
    )

    if filtered.empty:
        render_empty_state(
            "🔍",
            "Nessun giocatore trovato",
            "Prova ad allargare i filtri su ruolo, stato lega, tag rapidi o fascia prezzo.",
        )
    else:
        available_cols = [
            c
            for c in LISTONE_DISPLAY_COLS
            if c in filtered.columns and (c != "Gs" or role_filter in ("Tutti", "P"))
        ]
        export_df = filtered[available_cols].copy()
        csv_bytes = export_df.to_csv(index=False).encode("utf-8")

        cap_col, tog_col, exp_col = st.columns([2.25, 1.15, 1.05])
        with cap_col:
            st.caption(
                "⚡ **Bug** (D/C offensivi) · 💎 **Valore** (Buy-Low `OV ≥ 70`) · 🎯 Rig. · 🟨 Diff. · 🏥 Inferm."
            )
        with tog_col:
            show_all_cols = st.toggle(
                "Tutte le colonne",
                value=False,
                key="listone_show_all_cols",
                help="Attiva per visualizzare anche MV, xMV, xPV, Forma, Trend, FIA, storico e PMA.",
            )
        with exp_col:
            st.download_button(
                "📥 Esporta CSV",
                data=csv_bytes,
                file_name="listone_filtrato.csv",
                mime="text/csv",
                key="listone_export_csv_btn",
                width="stretch",
            )

        compact_cols = [c for c in LISTONE_COMPACT_COLS if c in filtered.columns]
        if role_filter == "P":
            compact_cols = ["Gs" if c == "Gol" else c for c in compact_cols if c != "Ass"]
            compact_cols = [c for c in compact_cols if c in filtered.columns]
        table_source_cols = available_cols if show_all_cols else compact_cols
        table_df = filtered[table_source_cols].copy()
        if "R" in table_df.columns:
            table_df["R"] = table_df["R"].astype(str).map(lambda r: ROLE_PILL_LABELS.get(r, r))

        style_format_all = {
            "Prezzo Asta (cr)": "{:.1f}",
            "Max Bid (+15%)": "{:.1f}",
            "xFM": "{:.2f}",
            "FM": "{:.2f}",
            "Under/Over": "{:+.2f}",
            "xMV": "{:.2f}",
            "MV": "{:.2f}",
            "xPV": "{:.1f}",
            "Trend": "{:+.2f}",
            "FIA": "{:+.2f}",
            "hMV": "{:.2f}",
            "hFM": "{:.2f}",
            "PMA Classic": "{:.1f}",
        }
        style_fmt = {k: v for k, v in style_format_all.items() if k in table_df.columns}
        styled = table_df.style
        if "Under/Over" in table_df.columns:
            styled = styled.map(_style_under_over, subset=["Under/Over"])
        if "Trend" in table_df.columns:
            styled = styled.map(_style_trend, subset=["Trend"])
        styled = styled.format(style_fmt, na_rep="-")

        st.dataframe(
            styled,
            hide_index=True,
            height=450,
            width="stretch",
            column_config={
                "R": st.column_config.TextColumn("Ruolo", width="small"),
                "Badge": st.column_config.TextColumn("Segnale", help="⚡ Bug di Listone / 💎 Valore"),
                "Overall": st.column_config.ProgressColumn(
                    "Overall",
                    min_value=40.0,
                    max_value=99.0,
                    format="%.1f",
                    help="Indice Algo Classic 40–99",
                ),
                "Prezzo Asta (cr)": st.column_config.NumberColumn(
                    "Prezzo Asta",
                    help=f"PCA Classic scalato su budget {int(budget_asta)} crediti",
                ),
                "Max Bid (+15%)": st.column_config.NumberColumn(
                    "Max Bid",
                    help="Tetto massimo consigliato (+15% sopra Prezzo Asta)",
                ),
                "Under/Over": st.column_config.NumberColumn("Buy/Sell Δ", help="FM - xFM (negativo = Buy-Low)"),
                "PV/G": st.column_config.TextColumn("PV", help="Partite a voto / giornate giocate"),
                "Tit%": st.column_config.NumberColumn("Tit%", format="%.0f%%", help="Percentuale titolarità stimata"),
                "Gol": st.column_config.NumberColumn("Gol", format="%d", help="Gol segnati (Gf)"),
                "Ass": st.column_config.NumberColumn("Ass", format="%d", help="Assist"),
                "Amm": st.column_config.NumberColumn("Amm", format="%d", help="Ammonizioni"),
                "Esp": st.column_config.NumberColumn("Esp", format="%d", help="Espulsioni"),
                "Gs": st.column_config.NumberColumn("Gs", format="%d", help="Gol subiti (portieri)"),
                "xPV": st.column_config.NumberColumn("Pres. Attese", help="Presenze attese su 38 giornate"),
                "Forma": st.column_config.ProgressColumn(
                    "Forma",
                    min_value=0.0,
                    max_value=100.0,
                    format="%.1f",
                    help="EMA ultime 5 partite (0–100 intra-ruolo)",
                ),
                "FIA": st.column_config.NumberColumn("Impatto Allen.", help="Fattore Impatto Allenatore"),
                "hMV": st.column_config.NumberColumn("Storico MV"),
                "hFM": st.column_config.NumberColumn("Storico FM"),
                "PMA Classic": st.column_config.NumberColumn("PMA", help="Prezzo Medio Aste"),
            },
        )

        # ------------------------------------------------------------------
        # Scheda Trend Stagionale Giocatore + Ranking di Ruolo
        # ------------------------------------------------------------------
        st.divider()
        st.markdown("### 📈 Trend Stagionale Giocatore & Ranking di Ruolo")
        trend_opts = filtered["Nome"].astype(str).tolist()
        t_sel_col, t_info_col = st.columns([1.4, 2.2])
        with t_sel_col:
            selected_player_nm = st.selectbox(
                "Seleziona giocatore",
                options=trend_opts,
                index=0,
                key="listone_trend_player",
            )
        sel_row = filtered[filtered["Nome"].astype(str) == selected_player_nm].iloc[0]
        rank_pos, rank_tot, role_plural = compute_player_role_rank(work_df, selected_player_nm)

        with t_info_col:
            render_kpi_row(
                [
                    {
                        "label": "Ranking di Ruolo",
                        "value": f"#{rank_pos} / {rank_tot}",
                        "delta": role_plural,
                        "accent": "emerald",
                    },
                    {
                        "label": "Overall / xFM",
                        "value": f"{float(sel_row['Overall']):.1f} · {float(sel_row['xFM']):.2f}",
                        "delta": f"FM reale: {float(sel_row['FM']):.2f} ({sel_row['Squadra']})",
                        "accent": "cyan",
                    },
                    {
                        "label": "Trend / Segnale",
                        "value": f"{float(sel_row.get('Trend', 0.0)):+.2f}",
                        "delta": str(sel_row.get("Badge") or sel_row.get("Titolarità") or "—"),
                        "accent": "amber" if float(sel_row.get("Trend", 0.0)) >= 0 else "rose",
                    },
                ]
            )

        voti_df = (
            pd.DataFrame()
            if is_demo_mode
            else _load_voti_giornate_cached(str(DEFAULT_VOTI_DIR))
        )
        render_player_card(sel_row, voti_giornate_df=voti_df, current_g=current_g)
        trend_df, is_real_trend = get_player_matchday_trend(
            sel_row,
            voti_giornate_df=voti_df,
            current_g=current_g,
        )
        if trend_df.empty:
            render_empty_state(
                "📈",
                f"Nessuna presenza a voto per {selected_player_nm}",
                "Il giocatore ha 0 presenze a voto nella stagione corrente.",
            )
        else:
            fig_trend = go.Figure()
            fig_trend.add_trace(
                go.Scatter(
                    x=trend_df["G"],
                    y=trend_df["Voto"],
                    mode="lines+markers",
                    name="Voto Puro",
                    line={"color": "#06B6D4", "width": 2.4},
                    marker={"size": 7, "color": "#06B6D4"},
                )
            )
            fig_trend.add_trace(
                go.Scatter(
                    x=trend_df["G"],
                    y=trend_df["Fantavoto"],
                    mode="lines+markers",
                    name="Fantavoto",
                    line={"color": "#10B981", "width": 2.8},
                    marker={"size": 8, "color": "#10B981"},
                )
            )
            fig_trend.add_hline(
                y=6.0,
                line_dash="dot",
                line_color="rgba(148, 163, 184, 0.45)",
                annotation_text="Sufficienza (6.0)",
                annotation_font_color="#94A3B8",
            )
            fig_trend.update_layout(
                xaxis_title="Giornata Serie A",
                yaxis_title="Voto / Fantavoto",
                margin={"l": 20, "r": 20, "t": 25, "b": 20},
                legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
            )
            style_plotly_figure(fig_trend, height=310)
            st.plotly_chart(fig_trend, width="stretch")
            st.caption(
                "Fonte serie storica: voti reali `voti_giornate/`."
                if is_real_trend
                else "Fonte serie storica: simulazione coerente con `MV`, `FM`, `Trend` e volatilità (Demo Mode / voti giornata non presenti)."
            )

        # ------------------------------------------------------------------
        # Grafico Plotly Scatter xFM vs FM con bisettrice FM = xFM (in expander)
        # ------------------------------------------------------------------
        with st.expander("📈 Analisi Grafica Buy-Low / Sell-High (xFM vs FM)", expanded=False):
            scatter_df = filtered[filtered["PV"] > 0].copy()
            if scatter_df.empty:
                render_empty_state(
                    "📈",
                    "Nessun giocatore con presenze a voto",
                    "Imposta PV minime o filtri differenti per visualizzare lo scatter xFM vs FM.",
                )
            else:
                min_axis = float(min(scatter_df["xFM"].min(), scatter_df["FM"].min())) - 0.3
                max_axis = float(max(scatter_df["xFM"].max(), scatter_df["FM"].max())) + 0.3

                fig = go.Figure()
                fig.add_trace(
                    go.Scatter(
                        x=[min_axis, max_axis],
                        y=[min_axis, max_axis],
                        mode="lines",
                        name="FM = xFM (Equilibrio)",
                        line={"color": "#64748B", "dash": "dash", "width": 1.6},
                        hoverinfo="skip",
                    )
                )

                for role in ROLE_ORDER:
                    sub = scatter_df[scatter_df["R"] == role]
                    if sub.empty:
                        continue
                    custom = sub[["Nome", "Squadra", "Overall", "Under/Over", "PV", "Prezzo Asta (cr)"]].to_numpy()
                    fig.add_trace(
                        go.Scatter(
                            x=sub["xFM"],
                            y=sub["FM"],
                            mode="markers",
                            name=f"Ruolo {role}",
                            marker={
                                "size": 9,
                                "color": ROLE_COLORS[role],
                                "opacity": 0.88,
                                "line": {"width": 0.8, "color": "#0B0F19"},
                            },
                            customdata=custom,
                            hovertemplate=(
                                "<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
                                "xFM: %{x:.2f} | FM: %{y:.2f}<br>"
                                "Overall: %{customdata[2]:.1f} | Under/Over: %{customdata[3]:+.2f} | PV: %{customdata[4]}<br>"
                                "Prezzo Asta: %{customdata[5]:.1f} cr"
                                "<extra></extra>"
                            ),
                        )
                    )

                fig.add_annotation(
                    x=max_axis - 0.15,
                    y=min_axis + 0.25,
                    text="Sotto la bisettrice → BUY-LOW (sfortunati)",
                    showarrow=False,
                    xanchor="right",
                    font={"color": "#34D399", "size": 12},
                )
                fig.add_annotation(
                    x=min_axis + 0.15,
                    y=max_axis - 0.25,
                    text="Sopra la bisettrice → SELL-HIGH (overperforming)",
                    showarrow=False,
                    xanchor="left",
                    font={"color": "#FB7185", "size": 12},
                )
                fig.update_layout(
                    xaxis_title="xFM (FantaMedia Attesa)",
                    yaxis_title="FM (FantaMedia Reale)",
                    margin={"l": 20, "r": 20, "t": 30, "b": 20},
                    legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
                )
                style_plotly_figure(fig, height=450)
                st.plotly_chart(fig, width="stretch")

    # ------------------------------------------------------------------
    # Expander Storico Variazioni Listone (Changelog)
    # ------------------------------------------------------------------
    st.divider()
    cl_df = load_listone_changelog(changelog_path) if changelog_path is not None else pd.DataFrame()
    with st.expander(f"📜 Storico Variazioni Listone ({len(cl_df)} eventi)", expanded=False):
        if cl_df.empty:
            render_empty_state(
                "📜",
                "Nessuna variazione registrata",
                "Lo storico si popola automaticamente ad ogni aggiornamento settimanale del listone (`weekly_update.py`).",
            )
        else:
            cl_c1, cl_c2 = st.columns([1.4, 1.0])
            with cl_c1:
                cl_type_filter = st.selectbox(
                    "Filtra tipo variazione",
                    options=[
                        "Tutte",
                        "Nuovi Arrivi",
                        "Uscite",
                        "Cambi Quotazione",
                        "Cambi Squadra",
                    ],
                    index=0,
                    key="listone_changelog_type_filter",
                )
            with cl_c2:
                dates_opts = ["Tutte"] + sorted(cl_df["data"].dropna().astype(str).unique().tolist(), reverse=True)
                cl_date_filter = st.selectbox(
                    "Filtra data",
                    options=dates_opts,
                    index=0,
                    key="listone_changelog_date_filter",
                )

            cl_view = cl_df.copy()
            if cl_type_filter == "Nuovi Arrivi":
                cl_view = cl_view[cl_view["tipo_variazione"] == CHANGE_NEW]
            elif cl_type_filter == "Uscite":
                cl_view = cl_view[cl_view["tipo_variazione"] == CHANGE_EXIT]
            elif cl_type_filter == "Cambi Quotazione":
                cl_view = cl_view[cl_view["tipo_variazione"].isin([CHANGE_PRICE_UP, CHANGE_PRICE_DOWN])]
            elif cl_type_filter == "Cambi Squadra":
                cl_view = cl_view[cl_view["tipo_variazione"] == CHANGE_TEAM]

            if cl_date_filter != "Tutte":
                cl_view = cl_view[cl_view["data"].astype(str) == cl_date_filter]

            if cl_view.empty:
                render_empty_state(
                    "📜",
                    "Nessuna variazione per i filtri selezionati",
                    "Prova a selezionare 'Tutte' su tipo variazione o data.",
                )
            else:
                cl_disp = cl_view.rename(
                    columns={
                        "data": "Data",
                        "giornata": "G",
                        "tipo_variazione": "Variazione",
                        "dettaglio": "Dettaglio",
                        "delta_num": "Delta",
                    }
                )
                cl_disp["Ruolo"] = cl_disp["Ruolo"].astype(str).map(lambda r: ROLE_PILL_LABELS.get(r, r))
                st.dataframe(
                    cl_disp,
                    hide_index=True,
                    height=280,
                    width="stretch",
                    column_config={
                        "Delta": st.column_config.NumberColumn("Delta", format="%+.2f"),
                    },
                )
