"""Componente UI riutilizzabile: Scheda Giocatore compatta (KPI 2×3 + Griglia Presenze)."""

from __future__ import annotations

import html
from collections.abc import Mapping
from typing import Any

import pandas as pd
import streamlit as st

from app.ui_theme import ROLE_COLORS
from engine.player_profile import build_player_card_data

_CELL_STYLES: dict[str, str] = {
    "green": "background: rgba(16, 185, 129, 0.22); border: 1px solid rgba(16, 185, 129, 0.58); color: #6EE7B7;",
    "blue": "background: rgba(30, 58, 138, 0.55); border: 1px solid rgba(96, 165, 250, 0.50); color: #93C5FD;",
    "gray": "background: rgba(51, 65, 85, 0.38); border: 1px solid rgba(148, 163, 184, 0.24); color: #94A3B8;",
}


def build_player_card_html(card_data: dict[str, Any]) -> str:
    """Genera HTML/CSS dark-card con griglia 2×3 KPI e griglia presenze giornata per giornata."""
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
            f'<div class="q-kpi-card" style="padding:0.72rem 0.9rem;">'
            f'<div class="q-kpi-accent-bar" style="background:{color};"></div>'
            f'<div class="q-kpi-label">{html.escape(label)}</div>'
            f'<div class="q-kpi-val" style="font-size:1.30rem;">{html.escape(val)}</div>'
            f'<div class="q-kpi-delta">{html.escape(delta)}</div>'
            f"</div>"
        )

    if has_data and grid.get("cells"):
        cell_badges: list[str] = []
        for cell in grid["cells"]:
            ckey = str(cell.get("color_key", "gray"))
            cstyle = _CELL_STYLES.get(ckey, _CELL_STYLES["gray"])
            lbl = html.escape(str(cell.get("label", "")))
            tip = html.escape(str(cell.get("tooltip", "")))
            voto_val = cell.get("voto")
            sub_txt = (
                f"{float(voto_val):.1f}"
                if voto_val is not None and pd.notna(voto_val)
                else ("SV" if ckey == "blue" and not has_starter_split else "—")
            )
            cell_badges.append(
                f'<div title="{tip}" style="display:inline-flex; flex-direction:column; align-items:center; '
                f'justify-content:center; min-width:44px; padding:0.32rem 0.36rem; border-radius:9px; '
                f'font-family:JetBrains Mono, monospace; cursor:default; {cstyle}">'
                f'<span style="font-size:0.68rem; font-weight:700; opacity:0.92;">{lbl}</span>'
                f'<span style="font-size:0.64rem; font-weight:600; opacity:0.85;">{html.escape(sub_txt)}</span>'
                f"</div>"
            )

        legend_note = (
            ""
            if has_starter_split
            else " · Nota: i voti Excel locali non distinguono titolare/subentrato per singola giornata."
        )
        grid_section_html = (
            '<div style="margin-top:0.75rem; background:rgba(15,23,42,0.58); '
            'border:1px solid rgba(148,163,184,0.14); border-radius:12px; padding:0.75rem 0.9rem;">'
            '<div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; '
            'gap:0.5rem; margin-bottom:0.55rem;">'
            '<span style="font-size:0.74rem; font-weight:700; text-transform:uppercase; '
            'letter-spacing:0.06em; color:#CBD5E1;">Presenze Giornata per Giornata</span>'
            '<span style="font-size:0.73rem; color:#94A3B8;">'
            f'🟢 {html.escape(legend["green"])} ({int(counts.get("green", 0))}) &nbsp;·&nbsp; '
            f'🔵 {html.escape(legend["blue"])} ({int(counts.get("blue", 0))}) &nbsp;·&nbsp; '
            f'⚪ {html.escape(legend["gray"])} ({int(counts.get("gray", 0))})'
            f"{html.escape(legend_note)}"
            "</span>"
            "</div>"
            f'<div style="display:flex; flex-wrap:wrap; gap:0.38rem;">{"".join(cell_badges)}</div>'
            "</div>"
        )
    else:
        grid_section_html = (
            '<div style="margin-top:0.75rem; background:rgba(15,23,42,0.45); '
            'border:1px dashed rgba(148,163,184,0.22); border-radius:12px; padding:0.65rem 0.9rem; '
            'font-size:0.78rem; color:#94A3B8;">'
            "Griglia giornata per giornata non disponibile (Demo Mode o file `voti_giornate/` assenti). "
            f"Riepilogo stagionale reale: PV {pv_label} · Titolarità stimata {tit_pct:.0f}%."
            "</div>"
        )

    return (
        '<div style="background:linear-gradient(135deg, #131B2E 0%, #0E1424 100%); '
        'border:1px solid rgba(148,163,184,0.16); border-radius:14px; padding:0.95rem 1.1rem; '
        'margin:0.4rem 0 0.85rem 0; box-shadow:0 8px 22px rgba(0,0,0,0.26);">'
        '<div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; '
        'gap:0.6rem; margin-bottom:0.65rem;">'
        '<div style="display:flex; align-items:center; gap:0.55rem;">'
        f'<span class="q-pcard-role" style="background:{role_color}; font-size:0.74rem; padding:0.16rem 0.48rem;">{ruolo_esc}</span>'
        f'<span style="font-size:1.12rem; font-weight:800; color:#F8FAFC;">{nome}</span>'
        f'<span style="font-size:0.84rem; color:#94A3B8;">({squadra})</span>'
        "</div>"
        '<div style="display:flex; flex-wrap:wrap; align-items:center; gap:0.4rem;">'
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
