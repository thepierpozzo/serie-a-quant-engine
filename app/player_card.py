"""Componente UI riutilizzabile: Scheda Giocatore compatta (KPI 2×3 + Griglia Presenze)."""

from __future__ import annotations

import html
from collections.abc import Mapping
from typing import Any

import pandas as pd
import streamlit as st

from app.ui_theme import ROLE_COLORS
from engine.player_profile import build_player_card_data


def build_player_card_html(card_data: dict[str, Any]) -> str:
    """Genera HTML/CSS dark-card (classi in `app/ui_theme.py`) con KPI 2×3 e griglia presenze."""
    nome = html.escape(str(card_data.get("nome", "—")))
    ruolo = str(card_data.get("ruolo", "")).strip().upper()
    ruolo_esc = html.escape(ruolo or "?")
    squadra = html.escape(str(card_data.get("squadra", "—")))
    role_color = ROLE_COLORS.get(ruolo, "#94A3B8")

    ov = float(card_data.get("overall", 0.0) or 0.0)
    fm = float(card_data.get("fm", 0.0) or 0.0)
    xfm = float(card_data.get("xfm", 0.0) or 0.0)
    mv = float(card_data.get("mv", 0.0) or 0.0)
    pv_label = html.escape(str(card_data.get("pv_label", "0/1")))
    tit_pct = float(card_data.get("titolarita_pct", 0.0) or 0.0)
    gol = int(card_data.get("gol", 0) or 0)
    assist = int(card_data.get("assist", 0) or 0)
    gialli = int(card_data.get("gialli", 0) or 0)
    rossi = int(card_data.get("rossi", 0) or 0)
    gs = int(card_data.get("gs", 0) or 0)

    badges_html: list[str] = []
    for raw_badge in (
        card_data.get("titolarita_tag", ""),
        card_data.get("rigorista_badge", ""),
        card_data.get("infermeria_badge", ""),
    ):
        b_str = str(raw_badge or "").strip()
        if b_str and b_str != "—":
            badges_html.append(f'<span class="q-pill">{html.escape(b_str)}</span>')

    grid = card_data.get("matchday_grid") or {}
    has_data = bool(grid.get("has_data"))
    has_starter_split = bool(grid.get("has_starter_split"))
    counts = grid.get("counts") or {"green": 0, "blue": 0, "gray": 0}
    legend = grid.get("legend") or {
        "green": "A voto",
        "blue": "S.V. / Subentrato",
        "gray": "Assente",
    }

    if has_data:
        tit_delta = (
            f"{legend['green']} {int(counts.get('green', 0))} · "
            f"{legend['blue']} {int(counts.get('blue', 0))}"
        )
    else:
        tit_delta = "Stima stagionale"

    gol_delta = f"Gol subiti: {gs}" if ruolo == "P" else f"FM {fm:.2f} · xFM {xfm:.2f}"

    kpi_items = [
        ("PV", pv_label, f"Su {int(card_data.get('giornate_giocate', 1))} giornate", "#06B6D4"),
        ("Titolarità", f"{tit_pct:.0f}%", tit_delta, "#10B981"),
        ("Gol ⚽", str(gol), gol_delta, "#10B981" if gol > 0 else "#94A3B8"),
        ("Assist 👟", str(assist), f"MV {mv:.2f}", "#06B6D4" if assist > 0 else "#94A3B8"),
        ("Gialli 🟨", str(gialli), "Ammonizioni", "#F59E0B" if gialli > 0 else "#94A3B8"),
        ("Rossi 🟥", str(rossi), "Espulsioni", "#F43F5E" if rossi > 0 else "#94A3B8"),
    ]
    kpi_cards_html: list[str] = []
    for label, val, delta, color in kpi_items:
        kpi_cards_html.append(
            f'<div class="q-kpi-card" style="padding:0.60rem 0.78rem; min-height:74px;">'
            f'<div class="q-kpi-accent-bar" style="background:{color};"></div>'
            f'<div class="q-kpi-label">{html.escape(label)}</div>'
            f'<div class="q-kpi-val" style="font-size:1.20rem;">{html.escape(val)}</div>'
            f'<div class="q-kpi-delta">{html.escape(delta)}</div>'
            f"</div>"
        )

    if has_data and grid.get("cells"):
        cell_badges: list[str] = []
        for cell in grid["cells"]:
            ckey = str(cell.get("color_key", "gray"))
            if ckey not in ("green", "blue", "gray"):
                ckey = "gray"
            lbl = html.escape(str(cell.get("label", "")))
            tip = html.escape(str(cell.get("tooltip", "")))
            voto_val = cell.get("voto")
            sub_txt = (
                f"{float(voto_val):.1f}"
                if voto_val is not None and pd.notna(voto_val)
                else ("SV" if ckey == "blue" and not has_starter_split else "—")
            )
            cell_badges.append(
                f'<div class="q-pgrid-cell q-pgrid-{ckey}" title="{tip}">'
                f'<span class="q-pgrid-g">{lbl}</span>'
                f'<span class="q-pgrid-v">{html.escape(sub_txt)}</span>'
                f"</div>"
            )

        legend_note = (
            ""
            if has_starter_split
            else " · Nota: i voti Excel locali non distinguono titolare/subentrato per singola giornata."
        )
        grid_section_html = (
            '<div class="q-pcard-grid-box">'
            '<div class="q-pcard-grid-head">'
            '<span class="q-pcard-grid-title">Presenze Giornata per Giornata</span>'
            '<span class="q-pcard-grid-legend">'
            f'🟢 {html.escape(legend["green"])} ({int(counts.get("green", 0))}) &nbsp;·&nbsp; '
            f'🔵 {html.escape(legend["blue"])} ({int(counts.get("blue", 0))}) &nbsp;·&nbsp; '
            f'⚪ {html.escape(legend["gray"])} ({int(counts.get("gray", 0))})'
            f"{html.escape(legend_note)}"
            "</span>"
            "</div>"
            f'<div class="q-pcard-grid-cells">{"".join(cell_badges)}</div>'
            "</div>"
        )
    else:
        grid_section_html = (
            '<div class="q-pcard-empty-grid">'
            'Griglia giornata per giornata non disponibile (Demo Mode o file '
            '<code class="q-code">voti_giornate/</code> assenti). '
            f"Riepilogo stagionale reale: PV {pv_label} · Titolarità stimata {tit_pct:.0f}%."
            "</div>"
        )

    return (
        '<div class="q-player-card">'
        '<div class="q-pcard-header">'
        '<div class="q-pcard-identity">'
        f'<span class="q-pcard-role" style="background:{role_color}; font-size:0.72rem; padding:0.14rem 0.44rem;">{ruolo_esc}</span>'
        f'<span class="q-pcard-title">{nome}</span>'
        f'<span class="q-pcard-club">({squadra})</span>'
        "</div>"
        '<div class="q-badge-strip" style="margin:0;">'
        f'<span class="q-pill q-pill-cyan q-mono">OV {ov:.1f}</span>'
        f'<span class="q-pill q-pill-emerald q-mono">xFM {xfm:.2f} · FM {fm:.2f}</span>'
        f'{"".join(badges_html)}'
        "</div>"
        "</div>"
        f'<div class="q-kpi-grid q-kpi-grid-6" style="margin:0;">{"".join(kpi_cards_html)}</div>'
        f"{grid_section_html}"
        "</div>"
    )


def render_player_card_from_data(card_data: dict[str, Any]) -> None:
    """Renderizza una scheda giocatore partendo da `card_data` già calcolato."""
    st.markdown(build_player_card_html(card_data), unsafe_allow_html=True)


def render_player_card(
    player_row: Mapping[str, Any] | pd.Series,
    voti_giornate_df: pd.DataFrame | None = None,
    current_g: int | None = None,
) -> dict[str, Any]:
    """Costruisce e renderizza la scheda giocatore compatta con KPI 2×3 e griglia presenze."""
    card_data = build_player_card_data(
        player_row=player_row,
        voti_giornate_df=voti_giornate_df,
        current_g=current_g,
    )
    render_player_card_from_data(card_data)
    return card_data
