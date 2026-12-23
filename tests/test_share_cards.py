"""Test unitari offline per engine/share_cards.py."""

from __future__ import annotations

import io

from PIL import Image

import engine
from engine.share_cards import render_compare_share_png, render_lineup_share_png

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _make_xi(module: str) -> list[dict]:
    d_n, c_n, a_n = (int(x) for x in module.split("-"))
    starters = [{"ruolo": "P", "nome": "Portiere Élite", "xFM_match": 5.85}]
    for i in range(d_n):
        starters.append({"ruolo": "D", "nome": f"Difensore Lunghissimo {i + 1}", "xFM_match": 6.45})
    for i in range(c_n):
        starters.append({"ruolo": "C", "nome": f"Centrocampista À {i + 1}", "xFM_match": 7.10})
    for i in range(a_n):
        starters.append({"ruolo": "A", "nome": f"Attaccante Top {i + 1}", "xFM_match": 8.20})
    return starters


class TestShareCards:
    def test_exports_present(self) -> None:
        assert hasattr(engine, "render_lineup_share_png")
        assert hasattr(engine, "render_compare_share_png")

    def test_render_lineup_share_png_modules_and_edge_cases(self) -> None:
        bench = [
            {"ruolo": "P", "nome": "Secondo P.", "xFM_match": 5.10},
            {"ruolo": "D", "nome": "Riserva Dif. À", "xFM_match": 5.95},
            {"ruolo": "C", "nome": "Riserva Cen. É", "xFM_match": 6.20},
            {"ruolo": "A", "nome": "Punta Panchina Lunghissima", "xFM_match": 6.50},
        ]
        for mod in ("3-4-3", "4-3-3"):
            raw = render_lineup_share_png(
                team_name="Alpha FC",
                league_name="Lega Demo",
                giornata=14,
                modulo=mod,
                starters=_make_xi(mod),
                bench=bench,
                xfm_total=77.45,
            )
            assert raw.startswith(PNG_MAGIC)
            with Image.open(io.BytesIO(raw)) as im:
                assert im.format == "PNG"
                assert im.width >= 800
                assert im.height >= 900

        # Panchina vuota
        raw_empty = render_lineup_share_png(
            team_name="Alpha FC",
            league_name="",
            giornata=1,
            modulo="3-4-3",
            starters=_make_xi("3-4-3"),
            bench=[],
            xfm_total=74.0,
        )
        assert raw_empty.startswith(PNG_MAGIC)

    def test_render_compare_share_png_both_modes(self) -> None:
        pa = {"nome": "Giocatore Alfa Lunghissimo", "ruolo": "A", "squadra": "Inter"}
        pb = {"nome": "Giocatore Bèta", "ruolo": "A", "squadra": "Napoli"}
        rows = [
            {"label": "FM", "val_a": "8.10", "val_b": "7.60", "winner": "A"},
            {"label": "xFM", "val_a": "7.75", "val_b": "7.90", "winner": "B"},
            {"label": "MVnoB", "val_a": "6.35", "val_b": "6.35", "winner": "tie"},
            {"label": "FIA", "val_a": "+0.18", "val_b": "-0.05", "winner": "A"},
            {"label": "Gol", "val_a": "9", "val_b": "7", "winner": "A"},
        ]
        for mode in ("Prossima giornata", "Stagione"):
            raw = render_compare_share_png(player_a=pa, player_b=pb, mode_label=mode, rows=rows)
            assert raw.startswith(PNG_MAGIC)
            with Image.open(io.BytesIO(raw)) as im:
                assert im.format == "PNG"
                assert im.width >= 800
                assert im.height >= 900
