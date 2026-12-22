"""Componente UI riutilizzabile: Scheda Giocatore OLED Dark (KPI 2×3 + Griglia Presenze)."""

from __future__ import annotations

import html
from collections.abc import Mapping
from typing import Any

import pandas as pd
import streamlit as st

from app.ui_theme import ROLE_COLORS, build_oled_kpi_grid_html
from engine.player_profile import build_player_card_data


def _strip_badge_emojis(text: str) -> str:
    """Rimuove emoji decorative residue dai badge mantenendo testo informativo nitido."""
    cleaned = str(text or "").strip()
    for sym in ("🎯", "🏥", "🟨", "🟥", "⚡", "💎", "✅", "⚪", "🟢", "🔵", "🔴", "🟡"):
        cleaned = cleaned.replace(sym, "")
    return cleaned.strip()


def build_player_card_html(card_data: dict[str, Any]) -> str:
    """Genera HTML OLED Dark per la scheda giocatore con griglia KPI 2×3 centrata e presenze."""
    nome = html.escape(str(card_data.get("nome", "—")))
    ruolo = str(card_data.get("ruolo", "")).strip().upper()
    ruolo_esc = html.escape(ruolo or "?")
    squadra = html.escape(str(card_data.get("squadra", "—")))
    role_color = ROLE_COLORS.get(ruolo, "#8B92A0")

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
        b_str = _strip_badge_emojis(str(raw_badge or ""))
        if b_str and b_str != "—":
            badges_html.append(f'<span class="q-pill q-pill-slate">{html.escape(b_str)}</span>')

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
        tit_sub = (
            f"{legend['green']} {int(counts.get('green', 0))} · "
            f"{legend['blue']} {int(counts.get('blue', 0))}"
        )
    else:
        tit_sub = "Stima stagionale"

    gol_sub = f"Gol subiti {gs}" if ruolo == "P" else f"FM {fm:.2f} · xFM {xfm:.2f}"
    kpi_items = [
        {"value": str(card_data.get("pv_label", "0/1")), "label": "PV", "sub": f"{int(card_data.get('giornate_giocate', 1))} giornate"},
        {"value": f"{tit_pct:.0f}%", "label": "Titolarità", "sub": tit_sub},
        {"value": str(gol), "label": "Gol", "sub": gol_sub},
        {"value": str(assist), "label": "Assist", "sub": f"MV {mv:.2f}"},
        {"value": str(gialli), "label": "Gialli", "sub": "Ammonizioni"},
        {"value": str(rossi), "label": "Rossi", "sub": "Espulsioni"},
    ]
    kpi_grid_html = build_oled_kpi_grid_html(
        kpi_items,
        cols=3,
        extra_class="q-kpi-grid-6",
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
            else " · I voti Excel locali non distinguono titolare/subentrato per singola giornata."
        )
        grid_section_html = (
            '<div class="q-pcard-grid-box">'
            '<div class="q-pcard-grid-head">'
            '<span class="q-pcard-grid-title">Presenze Giornata per Giornata</span>'
            '<span class="q-pcard-grid-legend">'
            f'<span class="q-legend-item"><span class="q-role-dot" style="background:#22C55E;"></span>{html.escape(legend["green"])} ({int(counts.get("green", 0))})</span>'
            f'<span class="q-legend-item"><span class="q-role-dot" style="background:#3B82F6;"></span>{html.escape(legend["blue"])} ({int(counts.get("blue", 0))})</span>'
            f'<span class="q-legend-item"><span class="q-role-dot" style="background:#6B7280;"></span>{html.escape(legend["gray"])} ({int(counts.get("gray", 0))})</span>'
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
        f'<div class="q-player-card" style="border-left-color:{role_color};">'
        '<div class="q-pcard-header">'
        '<div class="q-pcard-identity">'
        f'<span class="q-pcard-role-circle" style="background:{role_color};">{ruolo_esc}</span>'
        f'<span class="q-pcard-title">{nome}</span>'
        f'<span class="q-pcard-club">{squadra}</span>'
        "</div>"
        '<div class="q-badge-strip" style="margin:0;">'
        f'<span class="q-pill q-pill-white q-mono">OV {ov:.1f}</span>'
        f'<span class="q-pill q-pill-slate q-mono">xFM {xfm:.2f} · FM {fm:.2f}</span>'
        f'{"".join(badges_html)}'
        "</div>"
        "</div>"
        f"{kpi_grid_html}"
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
    """Costruisce e renderizza la scheda giocatore OLED con KPI 2×3 e griglia presenze."""
    card_data = build_player_card_data(
        player_row=player_row,
        voti_giornate_df=voti_giornate_df,
        current_g=current_g,
    )
    render_player_card_from_data(card_data)
    return card_data
