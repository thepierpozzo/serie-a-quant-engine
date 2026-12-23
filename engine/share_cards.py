"""Generatore pure-Python di card PNG OLED pronte per WhatsApp (`Pillow`)."""

from __future__ import annotations

import io
import os
from typing import Any, Mapping, Sequence

from PIL import Image, ImageDraw, ImageFont

_BG_OLED = (10, 13, 18)        # #0A0D12
_SURFACE = (17, 22, 31)        # #11161F
_SURFACE_2 = (23, 29, 41)      # #171D29
_BORDER = (42, 50, 64)
_WHITE = (255, 255, 255)
_MUTED = (139, 146, 160)       # #8B92A0
_EMERALD = (34, 197, 94)       # #22C55E
_EMERALD_SOFT = (20, 60, 38)
_SKY = (14, 165, 233)          # #0EA5E9
_SKY_SOFT = (15, 48, 72)

_ROLE_RGB: dict[str, tuple[int, int, int]] = {
    "P": (217, 155, 38),
    "D": (34, 197, 94),
    "C": (59, 130, 246),
    "A": (239, 68, 68),
}

_FONT_CANDIDATES_BOLD: tuple[str, ...] = (
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Helvetica.ttc",
    "/Library/Fonts/Arial Bold.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
)
_FONT_CANDIDATES_REG: tuple[str, ...] = (
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/Library/Fonts/Arial.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
)


def _load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = _FONT_CANDIDATES_BOLD if bold else _FONT_CANDIDATES_REG
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=int(size))
            except Exception:
                continue
    try:
        return ImageFont.load_default(size=int(size))
    except TypeError:
        return ImageFont.load_default()


def _truncate_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
) -> str:
    s = str(text or "").strip()
    if not s:
        return "—"
    if draw.textlength(s, font=font) <= max_width:
        return s
    while len(s) > 1 and draw.textlength(s + "…", font=font) > max_width:
        s = s[:-1]
    return s + "…"


def _short_surname(name: str) -> str:
    s = str(name or "").strip()
    if not s:
        return "—"
    parts = s.split()
    if len(parts) == 1:
        return parts[0]
    if len(parts[-1].rstrip(".")) == 1:
        return parts[0]
    return parts[-1]


def _draw_centered_text(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, int, int],
) -> None:
    draw.text((cx, cy), str(text), font=font, fill=fill, anchor="mm")


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def render_lineup_share_png(
    *,
    team_name: str,
    league_name: str,
    giornata: int,
    modulo: str,
    starters: Sequence[Mapping[str, Any]],
    bench: Sequence[Mapping[str, Any]],
    xfm_total: float,
) -> bytes:
    """Genera una card PNG OLED `1080×1350` pronta per WhatsApp con campo, 11 titolari e panchina."""
    W, H = 1080, 1350
    img = Image.new("RGB", (W, H), _BG_OLED)
    draw = ImageDraw.Draw(img)

    f_badge = _load_font(20, bold=True)
    f_title = _load_font(44, bold=True)
    f_sub = _load_font(24, bold=False)
    f_kpi_lbl = _load_font(18, bold=True)
    f_kpi_val = _load_font(42, bold=True)
    f_sec = _load_font(20, bold=True)
    f_node_r = _load_font(22, bold=True)
    f_player = _load_font(22, bold=True)
    f_stat = _load_font(18, bold=False)
    f_bench_nm = _load_font(20, bold=True)
    f_bench_st = _load_font(17, bold=False)
    f_foot = _load_font(18, bold=False)

    # ── Header Card ─────────────────────────────────────────────────────────
    draw.rounded_rectangle((44, 38, W - 44, 212), radius=24, fill=_SURFACE, outline=_BORDER, width=2)
    draw.rounded_rectangle((74, 62, 198, 96), radius=16, fill=_SKY_SOFT, outline=_SKY, width=2)
    _draw_centered_text(draw, 136, 79, "CLASSIC", f_badge, _SKY)

    t_disp = _truncate_text(draw, team_name or "La Mia Squadra", f_title, 620)
    draw.text((74, 108), t_disp, font=f_title, fill=_WHITE)
    meta_txt = f"{int(giornata)}ª Giornata · Modulo {modulo}"
    if league_name:
        meta_txt = f"{league_name} · {meta_txt}"
    draw.text((74, 162), _truncate_text(draw, meta_txt, f_sub, 660), font=f_sub, fill=_MUTED)

    # KPI xFM atteso a destra
    draw.rounded_rectangle((W - 294, 62, W - 74, 188), radius=18, fill=_EMERALD_SOFT, outline=_EMERALD, width=2)
    _draw_centered_text(draw, W - 184, 96, "xFM ATTESO", f_kpi_lbl, _EMERALD)
    _draw_centered_text(draw, W - 184, 146, f"{float(xfm_total):.2f}", f_kpi_val, _WHITE)

    # ── Campo da calcio verde scuro elegante ────────────────────────────────
    px0, py0, px1, py1 = 44, 236, W - 44, 1002
    pw, ph = px1 - px0, py1 - py0
    draw.rounded_rectangle((px0, py0, px1, py1), radius=28, fill=(17, 50, 34), outline=(45, 112, 74), width=3)

    # Fasce erba discrete
    stripe_h = ph / 8.0
    for i in range(8):
        if i % 2 == 0:
            sy0 = int(py0 + i * stripe_h)
            sy1 = int(py0 + (i + 1) * stripe_h)
            sy0 = max(py0 + 4, sy0)
            sy1 = min(py1 - 4, sy1)
            if sy1 > sy0:
                draw.rectangle((px0 + 4, sy0, px1 - 4, sy1), fill=(21, 60, 40))

    # Linee regolamentari
    line_col = (72, 138, 98)
    m = 30
    draw.rounded_rectangle((px0 + m, py0 + m, px1 - m, py1 - m), radius=14, outline=line_col, width=3)
    mid_y = (py0 + py1) // 2
    draw.line((px0 + m, mid_y, px1 - m, mid_y), fill=line_col, width=3)
    draw.ellipse((W // 2 - 78, mid_y - 78, W // 2 + 78, mid_y + 78), outline=line_col, width=3)
    draw.ellipse((W // 2 - 6, mid_y - 6, W // 2 + 6, mid_y + 6), fill=line_col)
    # Aree rigore
    draw.rectangle((W // 2 - 190, py0 + m, W // 2 + 190, py0 + m + 115), outline=line_col, width=3)
    draw.rectangle((W // 2 - 90, py0 + m, W // 2 + 90, py0 + m + 42), outline=line_col, width=2)
    draw.rectangle((W // 2 - 190, py1 - m - 115, W // 2 + 190, py1 - m), outline=line_col, width=3)
    draw.rectangle((W // 2 - 90, py1 - m - 42, W // 2 + 90, py1 - m), outline=line_col, width=2)

    # Raggruppa 11 titolari per linea (A, C, D, P dall'alto verso il basso)
    grouped: dict[str, list[Mapping[str, Any]]] = {"A": [], "C": [], "D": [], "P": []}
    for p in starters:
        r = str(p.get("ruolo") or p.get("R") or "").strip().upper()
        if r in grouped:
            grouped[r].append(p)

    line_ys = {"A": py0 + 135, "C": py0 + 322, "D": py0 + 508, "P": py0 + 668}
    for role in ("A", "C", "D", "P"):
        players = grouped[role]
        if not players:
            continue
        cnt = len(players)
        r_rgb = _ROLE_RGB.get(role, _MUTED)
        y_center = line_ys[role]
        usable_w = pw - 110
        step_x = usable_w / float(cnt)
        x_start = px0 + 55 + step_x / 2.0
        for idx, p in enumerate(players):
            cx = x_start + idx * step_x
            # Cerchio ruolo con alone scuro
            rad = 34 if cnt <= 4 else 30
            draw.ellipse((cx - rad - 3, y_center - rad - 3, cx + rad + 3, y_center + rad + 3), fill=(10, 18, 15))
            draw.ellipse((cx - rad, y_center - rad, cx + rad, y_center + rad), fill=_SURFACE_2, outline=r_rgb, width=4)
            _draw_centered_text(draw, cx, y_center, role, f_node_r, r_rgb)

            # Targhetta nome + FVA/xFM
            nm_short = _truncate_text(draw, _short_surname(str(p.get("nome") or p.get("Nome") or "—")), f_player, int(step_x) - 10)
            xfm_raw = p.get("xFM_match", p.get("xFM", p.get("xfm", 0.0)))
            try:
                xfm_str = f"{float(xfm_raw):.2f}"
            except (TypeError, ValueError):
                xfm_str = "—"

            pill_w = min(int(step_x) - 12, max(124, int(draw.textlength(nm_short, font=f_player)) + 26))
            px_l = cx - pill_w / 2.0
            px_r = cx + pill_w / 2.0
            draw.rounded_rectangle((px_l, y_center + rad + 6, px_r, y_center + rad + 62), radius=12, fill=(9, 15, 13), outline=(55, 86, 68), width=1)
            _draw_centered_text(draw, cx, y_center + rad + 23, nm_short, f_player, _WHITE)
            _draw_centered_text(draw, cx, y_center + rad + 47, f"FVA {xfm_str}", f_stat, _EMERALD)

    # ── Striscia Panchina ───────────────────────────────────────────────────
    bx0, by0, bx1, by1 = 44, 1026, W - 44, 1280
    draw.rounded_rectangle((bx0, by0, bx1, by1), radius=22, fill=_SURFACE, outline=_BORDER, width=2)
    draw.text((bx0 + 28, by0 + 18), "PANCHINA", font=f_sec, fill=_MUTED)

    bench_items = list(bench)[:8]
    if not bench_items:
        _draw_centered_text(draw, W / 2.0, (by0 + by1) / 2.0 + 14, "Nessun panchinaro disponibile", f_sub, _MUTED)
    else:
        cols_n = 4
        gap = 14
        card_w = (bx1 - bx0 - 56 - gap * (cols_n - 1)) / float(cols_n)
        card_h = 84
        for idx, bp in enumerate(bench_items):
            row_i = idx // cols_n
            col_i = idx % cols_n
            cx0 = bx0 + 28 + col_i * (card_w + gap)
            cy0 = by0 + 56 + row_i * (card_h + 14)
            r = str(bp.get("ruolo") or bp.get("R") or "?").strip().upper()
            r_rgb = _ROLE_RGB.get(r, _MUTED)
            draw.rounded_rectangle((cx0, cy0, cx0 + card_w, cy0 + card_h), radius=14, fill=_SURFACE_2, outline=_BORDER, width=1)
            draw.rectangle((cx0 + 1, cy0 + 12, cx0 + 7, cy0 + card_h - 12), fill=r_rgb)
            nm_b = _truncate_text(draw, _short_surname(str(bp.get("nome") or bp.get("Nome") or "—")), f_bench_nm, int(card_w) - 34)
            fva_b_raw = bp.get("xFM_match", bp.get("xFM", bp.get("xfm", 0.0)))
            try:
                fva_b_txt = f"FVA {float(fva_b_raw):.2f}"
            except (TypeError, ValueError):
                fva_b_txt = "—"
            draw.text((cx0 + 20, cy0 + 16), nm_b, font=f_bench_nm, fill=_WHITE)
            draw.text((cx0 + 20, cy0 + 48), f"{r} · {fva_b_txt}", font=f_bench_st, fill=_MUTED)

    # ── Footer ──────────────────────────────────────────────────────────────
    _draw_centered_text(draw, W / 2.0, 1315, "AlgoFantaRE v5.1", f_foot, _MUTED)
    return _png_bytes(img)


def render_compare_share_png(
    *,
    player_a: Mapping[str, Any],
    player_b: Mapping[str, Any],
    mode_label: str,
    rows: Sequence[Mapping[str, Any]],
) -> bytes:
    """Genera una card PNG OLED simmetrica `1080×1350+` per `Confronta 1 vs 1`."""
    row_list = list(rows)[:16]
    row_h = 68
    base_h = 460 + len(row_list) * row_h + 74
    W, H = 1080, max(1240, base_h)

    img = Image.new("RGB", (W, H), _BG_OLED)
    draw = ImageDraw.Draw(img)

    f_title = _load_font(40, bold=True)
    f_badge = _load_font(20, bold=True)
    f_name = _load_font(32, bold=True)
    f_sub = _load_font(21, bold=False)
    f_role = _load_font(26, bold=True)
    f_vs = _load_font(24, bold=True)
    f_val = _load_font(28, bold=True)
    f_lbl = _load_font(21, bold=True)
    f_foot = _load_font(18, bold=False)

    # Header
    draw.rounded_rectangle((44, 38, W - 44, 152), radius=24, fill=_SURFACE, outline=_BORDER, width=2)
    draw.text((78, 70), "Confronta 1 vs 1", font=f_title, fill=_WHITE)
    mode_txt = str(mode_label or "Stagione").strip()
    m_w = max(170, int(draw.textlength(mode_txt, font=f_badge)) + 44)
    draw.rounded_rectangle((W - 78 - m_w, 72, W - 78, 118), radius=22, fill=_SKY_SOFT, outline=_SKY, width=2)
    _draw_centered_text(draw, W - 78 - m_w / 2.0, 95, mode_txt, f_badge, _SKY)

    # Banner simmetrico A vs B
    draw.rounded_rectangle((44, 176, W - 44, 382), radius=24, fill=_SURFACE, outline=_BORDER, width=2)

    def _draw_player_head(cx: float, p: Mapping[str, Any]) -> None:
        r = str(p.get("ruolo") or p.get("R") or "?").strip().upper()
        r_rgb = _ROLE_RGB.get(r, _MUTED)
        draw.ellipse((cx - 38, 208, cx + 38, 284), fill=_SURFACE_2, outline=r_rgb, width=4)
        _draw_centered_text(draw, cx, 246, r, f_role, r_rgb)
        nm = _truncate_text(draw, str(p.get("nome") or p.get("Nome") or "—"), f_name, 380)
        sq = _truncate_text(draw, str(p.get("squadra") or p.get("Squadra") or "—").upper(), f_sub, 380)
        _draw_centered_text(draw, cx, 314, nm, f_name, _WHITE)
        _draw_centered_text(draw, cx, 352, sq, f_sub, _MUTED)

    _draw_player_head(265, player_a)
    _draw_player_head(W - 265, player_b)

    draw.rounded_rectangle((W // 2 - 42, 248, W // 2 + 42, 306), radius=18, fill=_SURFACE_2, outline=_BORDER, width=2)
    _draw_centered_text(draw, W / 2.0, 277, "VS", f_vs, _MUTED)

    # Tabella righe simmetriche
    y = 412
    for idx, r in enumerate(row_list):
        bg = _SURFACE if idx % 2 == 0 else (14, 18, 26)
        draw.rounded_rectangle((44, y, W - 44, y + row_h - 10), radius=14, fill=bg, outline=_BORDER, width=1)
        val_a = str(r.get("val_a", "—"))
        val_b = str(r.get("val_b", "—"))
        lbl = _truncate_text(draw, str(r.get("label", "")), f_lbl, 290)
        winner = str(r.get("winner", "none"))

        if winner == "A":
            draw.rounded_rectangle((56, y + 6, 330, y + row_h - 16), radius=10, fill=_EMERALD_SOFT, outline=_EMERALD, width=1)
        elif winner == "B":
            draw.rounded_rectangle((W - 330, y + 6, W - 56, y + row_h - 16), radius=10, fill=_EMERALD_SOFT, outline=_EMERALD, width=1)

        mid_r = y + (row_h - 10) / 2.0
        _draw_centered_text(draw, 193, mid_r, val_a, f_val, _EMERALD if winner == "A" else _WHITE)
        _draw_centered_text(draw, W / 2.0, mid_r, lbl, f_lbl, _MUTED)
        _draw_centered_text(draw, W - 193, mid_r, val_b, f_val, _EMERALD if winner == "B" else _WHITE)
        y += row_h

    # Footer
    _draw_centered_text(draw, W / 2.0, H - 34, "AlgoFantaRE v5.1", f_foot, _MUTED)
    return _png_bytes(img)
