"""Design System, CSS globale e componenti UI riutilizzabili per Serie A Quant Engine."""

from __future__ import annotations

import html
import re
from typing import Any, Sequence

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ACCENT_COLORS: dict[str, tuple[str, str]] = {
    "emerald": ("#10B981", "rgba(16, 185, 129, 0.14)"),
    "cyan": ("#06B6D4", "rgba(6, 182, 212, 0.14)"),
    "amber": ("#F59E0B", "rgba(245, 158, 11, 0.14)"),
    "rose": ("#F43F5E", "rgba(244, 63, 94, 0.14)"),
    "purple": ("#A855F7", "rgba(168, 85, 247, 0.14)"),
    "slate": ("#94A3B8", "rgba(148, 163, 184, 0.14)"),
}

ROLE_COLORS: dict[str, str] = {
    "P": "#F59E0B",
    "D": "#10B981",
    "C": "#06B6D4",
    "A": "#F43F5E",
}

ROLE_PILL_LABELS: dict[str, str] = {
    "P": "🟡 P",
    "D": "🟢 D",
    "C": "🔵 C",
    "A": "🔴 A",
}

_INLINE_CODE_RE = re.compile(r"`([^`]+)`")


def _format_inline_code(text: str) -> str:
    """Esegue escape HTML e converte eventuali token `code` in `<code class="q-code">`."""
    escaped = html.escape(str(text))
    return _INLINE_CODE_RE.sub(r'<code class="q-code">\1</code>', escaped)


def style_highlight_emerald(_val: Any) -> str:
    """Stile Pandas condiviso per evidenziare colonne target (es. Max Bid / PCA Live)."""
    return "background-color: rgba(16, 185, 129, 0.18); color: #6EE7B7; font-weight: 700;"


def render_btn_spacer() -> None:
    """Spaziatura verticale standardizzata per allineare pulsanti agli input con label."""
    st.markdown('<div class="q-btn-spacer"></div>', unsafe_allow_html=True)


def render_pill_strip(pills: Sequence[tuple[str, str]]) -> None:
    """Renderizza una striscia compatta di badge/pill `(testo, tono)` coerenti col design system."""
    if not pills:
        return
    parts: list[str] = []
    for text, tone in pills:
        t_clean = str(text or "").strip()
        if not t_clean:
            continue
        tone_key = str(tone or "slate").strip().lower()
        tone_cls = f"q-pill-{tone_key}" if tone_key in ACCENT_COLORS else "q-pill-slate"
        parts.append(f'<span class="q-pill {tone_cls}">{html.escape(t_clean)}</span>')
    if parts:
        st.markdown(f'<div class="q-badge-strip">{"".join(parts)}</div>', unsafe_allow_html=True)


def inject_custom_css() -> None:
    """Inietta CSS globale dark quant-platform (typography, tabs, radios, KPI, player card, pitch)."""
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --q-bg: #0B0F19;
    --q-surface: #131A2A;
    --q-surface-elevated: #172033;
    --q-border: rgba(148, 163, 184, 0.15);
    --q-text: #F1F5F9;
    --q-muted: #94A3B8;
    --q-emerald: #10B981;
    --q-cyan: #06B6D4;
    --q-amber: #F59E0B;
    --q-rose: #F43F5E;
    --q-purple: #A855F7;
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* Compatta lo spazio superiore della pagina per schermi 13"-14" */
.block-container {
    padding-top: 1.05rem !important;
    padding-bottom: 2.2rem !important;
    max-width: 1480px;
}

/* Numeri allineati in tabelle, metriche e badge */
[data-testid="stMetricValue"],
[data-testid="stMetricDelta"],
[data-testid="stDataFrame"],
.q-kpi-val,
.q-kpi-delta,
.q-mono {
    font-family: 'JetBrains Mono', monospace !important;
    font-variant-numeric: tabular-nums !important;
}

/* Inline code pulito dentro card/alert HTML */
.q-code {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78em;
    background: rgba(148, 163, 184, 0.14);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 5px;
    padding: 0.06rem 0.34rem;
    color: #E2E8F0;
}

/* Spacer standard per allineare pulsanti agli input con label */
.q-btn-spacer {
    height: 27px;
}

/* Restyling Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0E1422 0%, #0B0F19 100%) !important;
    border-right: 1px solid var(--q-border);
}
section[data-testid="stSidebar"] .block-container {
    padding-top: 0.9rem !important;
    padding-bottom: 1.5rem !important;
}
.q-sidebar-section {
    font-size: 0.70rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #94A3B8;
    margin: 0.75rem 0 0.32rem 0;
}
.q-sidebar-stats {
    background: rgba(19, 26, 42, 0.72);
    border: 1px solid var(--q-border);
    border-radius: 10px;
    padding: 0.55rem 0.72rem;
    margin: 0.55rem 0 0.65rem 0;
    display: flex;
    flex-direction: column;
    gap: 0.32rem;
}
.q-sidebar-stat-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.5rem;
    font-size: 0.78rem;
    color: #CBD5E1;
}
.q-sidebar-stat-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.76rem;
    font-weight: 700;
    color: #F8FAFC;
    white-space: nowrap;
}

/* Restyling st.tabs in pillole compatte */
div[data-testid="stTabs"] button[data-baseweb="tab-list"],
div[data-baseweb="tab-list"] {
    gap: 0.35rem !important;
    background: rgba(19, 26, 42, 0.72);
    padding: 0.28rem;
    border-radius: 12px;
    border: 1px solid var(--q-border);
    margin-bottom: 0.9rem;
}
button[data-baseweb="tab"] {
    border-radius: 9px !important;
    padding: 0.40rem 0.78rem !important;
    font-weight: 600 !important;
    font-size: 0.84rem !important;
    color: #94A3B8 !important;
    border: 1px solid transparent !important;
    transition: all 0.16s ease !important;
    white-space: nowrap !important;
}
button[data-baseweb="tab"]:hover {
    color: #F1F5F9 !important;
    background: rgba(148, 163, 184, 0.08) !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #ECFDF5 !important;
    background: rgba(16, 185, 129, 0.15) !important;
    border: 1px solid rgba(16, 185, 129, 0.45) !important;
}
div[data-baseweb="tab-highlight"] {
    display: none !important;
}

/* Segmented look per st.radio orizzontali */
div[data-testid="stRadio"] > div[role="radiogroup"] {
    display: flex;
    flex-wrap: nowrap;
    gap: 0.4rem;
    align-items: center;
}
div[data-testid="stRadio"] > div[role="radiogroup"] > label {
    background: rgba(19, 26, 42, 0.70);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 9px;
    padding: 0.28rem 0.68rem;
    margin: 0 !important;
    transition: border-color 0.15s ease, background 0.15s ease;
    white-space: nowrap;
}
div[data-testid="stRadio"] > div[role="radiogroup"] > label:hover {
    border-color: rgba(148, 163, 184, 0.36);
    background: rgba(23, 32, 51, 0.90);
}
div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) {
    background: rgba(16, 185, 129, 0.14);
    border-color: rgba(16, 185, 129, 0.48);
}

/* Metriche native Streamlit (fallback) */
div[data-testid="stMetric"] {
    background: linear-gradient(180deg, #151E32 0%, #111827 100%);
    border: 1px solid var(--q-border);
    border-radius: 12px;
    padding: 0.75rem 0.9rem;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.22);
}

/* Pulsanti rifiniti + stato disabled chiaramente spento */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #10B981 0%, #059669 100%) !important;
    border: 1px solid rgba(16, 185, 129, 0.5) !important;
    color: #031510 !important;
    font-weight: 700 !important;
    border-radius: 10px !important;
    transition: transform 0.12s ease, box-shadow 0.15s ease !important;
}
.stButton > button[kind="primary"]:hover {
    box-shadow: 0 6px 18px rgba(16, 185, 129, 0.26) !important;
    transform: translateY(-1px);
}
.stButton > button:not([kind="primary"]) {
    border-radius: 10px !important;
    border: 1px solid rgba(148, 163, 184, 0.22) !important;
    background: rgba(19, 26, 42, 0.85) !important;
    color: #E2E8F0 !important;
    font-weight: 600 !important;
}
.stButton > button:disabled,
.stButton > button[kind="primary"]:disabled {
    background: rgba(30, 41, 59, 0.55) !important;
    border: 1px solid rgba(148, 163, 184, 0.16) !important;
    color: #64748B !important;
    opacity: 0.62 !important;
    box-shadow: none !important;
    transform: none !important;
    cursor: not-allowed !important;
}

/* Expander e divider più compatti */
details[data-testid="stExpander"] {
    background: rgba(19, 26, 42, 0.55);
    border: 1px solid var(--q-border) !important;
    border-radius: 11px !important;
}
hr {
    margin: 1.05rem 0 !important;
    border-color: rgba(148, 163, 184, 0.14) !important;
}

/* Hero Header compatto */
.q-hero {
    background: radial-gradient(circle at top right, rgba(16, 185, 129, 0.14), transparent 45%),
                linear-gradient(135deg, #131B2E 0%, #0E1424 100%);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 14px;
    padding: 0.82rem 1.15rem;
    margin-bottom: 0.82rem;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.65rem;
    box-shadow: 0 8px 22px rgba(0, 0, 0, 0.25);
}
.q-hero-title {
    font-size: 1.28rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: #F8FAFC;
    margin: 0;
    line-height: 1.18;
}
.q-hero-sub {
    font-size: 0.80rem;
    color: #94A3B8;
    margin: 0.16rem 0 0 0;
}
.q-hero-badges,
.q-badge-strip {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.4rem;
}
.q-badge-strip {
    margin: 0.15rem 0 0.55rem 0;
}
.q-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    padding: 0.24rem 0.62rem;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
    border: 1px solid rgba(148, 163, 184, 0.22);
    background: rgba(15, 23, 42, 0.78);
    color: #E2E8F0;
    white-space: nowrap;
}
.q-pill-emerald {
    border-color: rgba(16, 185, 129, 0.45);
    background: rgba(16, 185, 129, 0.14);
    color: #6EE7B7;
}
.q-pill-amber {
    border-color: rgba(245, 158, 11, 0.45);
    background: rgba(245, 158, 11, 0.14);
    color: #FCD34D;
}
.q-pill-cyan {
    border-color: rgba(6, 182, 212, 0.45);
    background: rgba(6, 182, 212, 0.14);
    color: #67E8F9;
}
.q-pill-rose {
    border-color: rgba(244, 63, 94, 0.45);
    background: rgba(244, 63, 94, 0.14);
    color: #FDA4AF;
}
.q-pill-purple {
    border-color: rgba(168, 85, 247, 0.45);
    background: rgba(168, 85, 247, 0.14);
    color: #D8B4FE;
}
.q-pill-slate {
    border-color: rgba(148, 163, 184, 0.26);
    background: rgba(51, 65, 85, 0.35);
    color: #CBD5E1;
}

/* Custom KPI Row con altezze uniformi */
.q-kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(165px, 1fr));
    gap: 0.65rem;
    margin: 0.3rem 0 0.85rem 0;
    align-items: stretch;
}
.q-kpi-grid-6 {
    grid-template-columns: repeat(3, minmax(0, 1fr));
}
.q-kpi-card {
    background: linear-gradient(180deg, #151E32 0%, #101726 100%);
    border: 1px solid var(--q-border);
    border-radius: 11px;
    padding: 0.72rem 0.9rem;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.20);
    position: relative;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-height: 88px;
}
.q-kpi-accent-bar {
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 3px;
}
.q-kpi-label {
    font-size: 0.70rem;
    font-weight: 700;
    color: #94A3B8;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 0.22rem;
}
.q-kpi-val {
    font-size: 1.28rem;
    font-weight: 700;
    color: #F8FAFC;
    line-height: 1.18;
}
.q-kpi-delta {
    margin-top: 0.24rem;
    font-size: 0.73rem;
    font-weight: 500;
    color: #94A3B8;
    line-height: 1.28;
}

/* Player Card & Griglia Presenze centralizzate */
.q-player-card {
    background: linear-gradient(135deg, #131B2E 0%, #0E1424 100%);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 13px;
    padding: 0.85rem 0.95rem;
    margin: 0.35rem 0 0.8rem 0;
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.24);
}
.q-pcard-header {
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    gap: 0.36rem;
    min-height: 98px;
    margin-bottom: 0.55rem;
}
.q-player-card .q-pill {
    padding: 0.18rem 0.50rem;
    font-size: 0.70rem;
}
.q-pcard-identity {
    display: flex;
    align-items: center;
    gap: 0.48rem;
    flex-wrap: wrap;
}
.q-pcard-title {
    font-size: 1.06rem;
    font-weight: 800;
    color: #F8FAFC;
}
.q-pcard-club {
    font-size: 0.81rem;
    color: #94A3B8;
}
.q-pcard-grid-box {
    margin-top: 0.65rem;
    background: rgba(15, 23, 42, 0.58);
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 11px;
    padding: 0.68rem 0.82rem;
}
.q-pcard-grid-head {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.4rem;
    margin-bottom: 0.48rem;
}
.q-pcard-grid-title {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #CBD5E1;
}
.q-pcard-grid-legend {
    font-size: 0.71rem;
    color: #94A3B8;
}
.q-pcard-grid-cells {
    display: flex;
    flex-wrap: wrap;
    gap: 0.34rem;
}
.q-pgrid-cell {
    display: inline-flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    min-width: 42px;
    padding: 0.28rem 0.32rem;
    border-radius: 8px;
    font-family: 'JetBrains Mono', monospace;
    cursor: default;
}
.q-pgrid-green {
    background: rgba(16, 185, 129, 0.22);
    border: 1px solid rgba(16, 185, 129, 0.58);
    color: #6EE7B7;
}
.q-pgrid-blue {
    background: rgba(30, 58, 138, 0.55);
    border: 1px solid rgba(96, 165, 250, 0.50);
    color: #93C5FD;
}
.q-pgrid-gray {
    background: rgba(51, 65, 85, 0.38);
    border: 1px solid rgba(148, 163, 184, 0.24);
    color: #94A3B8;
}
.q-pgrid-g {
    font-size: 0.66rem;
    font-weight: 700;
    opacity: 0.92;
}
.q-pgrid-v {
    font-size: 0.62rem;
    font-weight: 600;
    opacity: 0.85;
}
.q-pcard-empty-grid {
    margin-top: 0.65rem;
    background: rgba(15, 23, 42, 0.45);
    border: 1px dashed rgba(148, 163, 184, 0.22);
    border-radius: 11px;
    padding: 0.60rem 0.82rem;
    font-size: 0.76rem;
    color: #94A3B8;
    line-height: 1.4;
}

/* Empty State Card */
.q-empty {
    background: linear-gradient(180deg, rgba(19, 26, 42, 0.75) 0%, rgba(11, 15, 25, 0.75) 100%);
    border: 1px dashed rgba(148, 163, 184, 0.25);
    border-radius: 13px;
    padding: 1.65rem 1.2rem;
    text-align: center;
    margin: 0.6rem 0;
}
.q-empty-icon {
    font-size: 1.85rem;
    margin-bottom: 0.35rem;
}
.q-empty-title {
    font-size: 0.96rem;
    font-weight: 700;
    color: #F1F5F9;
    margin-bottom: 0.22rem;
}
.q-empty-msg {
    font-size: 0.83rem;
    color: #94A3B8;
    margin: 0;
}

/* Alert Card */
.q-alert {
    background: #131A2A;
    border: 1px solid var(--q-border);
    border-left-width: 4px;
    border-radius: 10px;
    padding: 0.66rem 0.92rem;
    margin-bottom: 0.5rem;
}
.q-alert-title {
    font-size: 0.88rem;
    font-weight: 700;
    color: #F8FAFC;
    margin-bottom: 0.16rem;
}
.q-alert-detail {
    font-size: 0.81rem;
    color: #CBD5E1;
    line-height: 1.4;
}

/* Trade Comparison Banner */
.q-trade-box {
    display: grid;
    grid-template-columns: 1fr auto 1fr;
    align-items: center;
    gap: 0.75rem;
    background: rgba(15, 23, 42, 0.65);
    border: 1px solid var(--q-border);
    border-radius: 11px;
    padding: 0.72rem 0.95rem;
    margin-bottom: 0.65rem;
}
.q-trade-side-label {
    font-size: 0.69rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 0.28rem;
}
.q-trade-player-row {
    margin-bottom: 0.34rem;
}
.q-trade-player-row:last-child {
    margin-bottom: 0;
}
.q-trade-player {
    font-size: 0.86rem;
    font-weight: 600;
    color: #F1F5F9;
}
.q-trade-player-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: #94A3B8;
    margin-top: 0.08rem;
}
.q-trade-cash {
    font-size: 0.81rem;
    font-weight: 600;
    color: #FCD34D;
    margin-top: 0.25rem;
}

/* Tactical 2D Pitch */
.q-pitch-wrap {
    position: relative;
    border-radius: 14px;
    overflow: hidden;
    border: 1px solid rgba(16, 185, 129, 0.30);
    background: linear-gradient(180deg, #0D2922 0%, #0A221D 50%, #0D2922 100%);
    padding: 0.92rem 0.65rem 0.88rem 0.65rem;
    min-height: 430px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    box-shadow: inset 0 0 40px rgba(0, 0, 0, 0.35), 0 8px 22px rgba(0, 0, 0, 0.26);
}
.q-pitch-svg {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
    z-index: 0;
}
.q-pitch-header {
    position: relative;
    z-index: 2;
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.3rem;
    padding: 0 0.2rem;
}
.q-pitch-mod {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    font-weight: 700;
    color: #6EE7B7;
    background: rgba(6, 78, 59, 0.65);
    border: 1px solid rgba(16, 185, 129, 0.4);
    border-radius: 999px;
    padding: 0.14rem 0.56rem;
}
.q-pitch-row {
    position: relative;
    z-index: 2;
    display: flex;
    justify-content: space-evenly;
    align-items: center;
    gap: 0.28rem;
    margin: 0.24rem 0;
    flex-wrap: nowrap;
    width: 100%;
}
.q-pitch-row-4 {
    gap: 0.22rem;
}
.q-pitch-row-5 {
    gap: 0.18rem;
}
.q-pcard {
    background: rgba(11, 15, 25, 0.88);
    border: 1px solid rgba(148, 163, 184, 0.24);
    border-radius: 10px;
    padding: 0.34rem 0.40rem;
    flex: 1 1 0;
    min-width: 0;
    max-width: 132px;
    text-align: center;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.36);
    backdrop-filter: blur(4px);
}
.q-pitch-row-4 .q-pcard {
    padding: 0.30rem 0.28rem;
    max-width: 120px;
}
.q-pitch-row-4 .q-pcard-name {
    font-size: 0.74rem;
}
.q-pitch-row-5 .q-pcard {
    padding: 0.26rem 0.24rem;
    max-width: 98px;
}
.q-pitch-row-5 .q-pcard-name {
    font-size: 0.69rem;
}
.q-pitch-row-5 .q-pcard-meta {
    font-size: 0.62rem;
    gap: 0.20rem;
}
.q-pcard-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.2rem;
    margin-bottom: 0.14rem;
}
.q-pcard-role {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.63rem;
    font-weight: 800;
    padding: 0.05rem 0.32rem;
    border-radius: 5px;
    color: #0B0F19;
}
.q-pcard-badges {
    font-size: 0.68rem;
    font-weight: 700;
    color: #FCD34D;
    white-space: nowrap;
}
.q-pcard-name {
    font-size: 0.77rem;
    font-weight: 700;
    color: #F8FAFC;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.q-pcard-meta {
    display: flex;
    justify-content: center;
    align-items: center;
    gap: 0.30rem;
    margin-top: 0.10rem;
    font-size: 0.67rem;
    color: #94A3B8;
}
.q-pcard-xfm {
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
    color: #6EE7B7;
}
</style>
        """,
        unsafe_allow_html=True,
    )


def render_hero_header(
    title: str,
    subtitle: str,
    matchday_label: str,
    is_demo: bool,
    extra_badges: Sequence[str] | None = None,
) -> None:
    """Renderizza l'intestazione Hero compatta con pillole giornata, modalità e contatori rapidi."""
    mode_cls = "q-pill q-pill-amber" if is_demo else "q-pill q-pill-emerald"
    mode_text = "🧪 Demo Mode" if is_demo else "Live League"

    pills_html = [
        f'<span class="q-pill q-pill-cyan q-mono">{html.escape(matchday_label)}</span>',
        f'<span class="{mode_cls}">{html.escape(mode_text)}</span>',
    ]
    if extra_badges:
        for b in extra_badges:
            if b:
                pills_html.append(f'<span class="q-pill">{html.escape(str(b))}</span>')

    st.markdown(
        f"""
<div class="q-hero">
  <div>
    <h1 class="q-hero-title">{html.escape(title)}</h1>
    <p class="q-hero-sub">{html.escape(subtitle)}</p>
  </div>
  <div class="q-hero-badges">{"".join(pills_html)}</div>
</div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_row(items: Sequence[dict[str, Any]]) -> None:
    """Renderizza una riga responsiva di card KPI uniformi (`label`, `value`, `delta`, `accent`)."""
    if not items:
        return
    cards: list[str] = []
    for item in items:
        label = html.escape(str(item.get("label", "")))
        value = html.escape(str(item.get("value", "—")))
        delta = str(item.get("delta", "") or "").strip()
        accent_key = str(item.get("accent", "emerald")).strip().lower()
        color, _ = ACCENT_COLORS.get(accent_key, ACCENT_COLORS["emerald"])
        delta_html = f'<div class="q-kpi-delta">{_format_inline_code(delta)}</div>' if delta else ""
        cards.append(
            f'<div class="q-kpi-card">'
            f'<div class="q-kpi-accent-bar" style="background:{color};"></div>'
            f'<div class="q-kpi-label">{label}</div>'
            f'<div class="q-kpi-val">{value}</div>'
            f"{delta_html}"
            f"</div>"
        )
    grid_cls = "q-kpi-grid q-kpi-grid-6" if len(items) == 6 else "q-kpi-grid"
    st.markdown(f'<div class="{grid_cls}">{"".join(cards)}</div>', unsafe_allow_html=True)


def render_empty_state(icon: str, title: str, message: str) -> None:
    """Renderizza una card centrata elegante al posto di tabelle vuote o avvisi grezzi."""
    st.markdown(
        f"""
<div class="q-empty">
  <div class="q-empty-icon">{html.escape(icon)}</div>
  <div class="q-empty-title">{html.escape(title)}</div>
  <p class="q-empty-msg">{_format_inline_code(message)}</p>
</div>
        """,
        unsafe_allow_html=True,
    )


def render_alert_card(
    severity: str,
    title: str,
    detail: str,
    category: str | None = None,
) -> None:
    """Renderizza una card di alert con bordo laterale colorato e inline-code pulito."""
    if severity == "🔴":
        border_color = "#F43F5E"
        bg_tint = "rgba(244, 63, 94, 0.08)"
    elif severity == "🟡":
        border_color = "#F59E0B"
        bg_tint = "rgba(245, 158, 11, 0.08)"
    else:
        border_color = "#10B981"
        bg_tint = "rgba(16, 185, 129, 0.08)"

    cat_prefix = f"[{html.escape(category)}] " if category else ""
    st.markdown(
        f"""
<div class="q-alert" style="border-left-color:{border_color}; background:{bg_tint};">
  <div class="q-alert-title">{html.escape(severity)} {cat_prefix}{_format_inline_code(title)}</div>
  <div class="q-alert-detail">{_format_inline_code(detail)}</div>
</div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_figure(fig: go.Figure, height: int | None = None) -> go.Figure:
    """Applica il tema dark quant trasparente a un grafico Plotly."""
    layout_kwargs: dict[str, Any] = {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"family": "Plus Jakarta Sans, sans-serif", "color": "#E2E8F0", "size": 12},
        "hoverlabel": {
            "bgcolor": "#0F172A",
            "bordercolor": "rgba(148, 163, 184, 0.35)",
            "font": {"family": "Plus Jakarta Sans, sans-serif", "color": "#F8FAFC", "size": 12},
        },
        "xaxis": {
            "gridcolor": "rgba(148, 163, 184, 0.12)",
            "zerolinecolor": "rgba(148, 163, 184, 0.22)",
        },
        "yaxis": {
            "gridcolor": "rgba(148, 163, 184, 0.12)",
            "zerolinecolor": "rgba(148, 163, 184, 0.22)",
        },
    }
    if height is not None:
        layout_kwargs["height"] = int(height)

    fig.update_layout(**layout_kwargs)
    if hasattr(fig.layout, "polar") and fig.layout.polar is not None:
        fig.update_layout(
            polar={
                "bgcolor": "rgba(19, 26, 42, 0.45)",
                "radialaxis": {
                    "gridcolor": "rgba(148, 163, 184, 0.18)",
                    "linecolor": "rgba(148, 163, 184, 0.22)",
                    "tickfont": {"color": "#94A3B8", "size": 10},
                },
                "angularaxis": {
                    "gridcolor": "rgba(148, 163, 184, 0.18)",
                    "linecolor": "rgba(148, 163, 184, 0.22)",
                    "tickfont": {"color": "#E2E8F0", "size": 11},
                },
            }
        )
    return fig


def render_tactical_pitch(
    formation_str: str,
    starters_df: pd.DataFrame,
    captain_name: str | None = None,
    vice_name: str | None = None,
    switch_starter: str | None = None,
    penalty_lookup: dict[str, int] | None = None,
) -> None:
    """Renderizza un campo da calcio 2D HTML/SVG disposto per fasce `A -> C -> D -> P`."""
    if starters_df is None or starters_df.empty:
        render_empty_state("⚽", "Formazione non disponibile", "Nessun titolare trovato per il campo tattico.")
        return

    df = starters_df.copy()
    role_col = "ruolo" if "ruolo" in df.columns else ("R" if "R" in df.columns else None)
    name_col = "nome" if "nome" in df.columns else ("Nome" if "Nome" in df.columns else None)
    team_col = "squadra" if "squadra" in df.columns else ("Squadra" if "Squadra" in df.columns else None)
    xfm_col = "xFM_match" if "xFM_match" in df.columns else ("xFM" if "xFM" in df.columns else None)

    if role_col is None or name_col is None:
        render_empty_state("⚽", "Dati titolari incompleti", "Impossibile renderizzare il campo tattico.")
        return

    pen_map = penalty_lookup or {}

    rows_html: list[str] = []
    for role in ("A", "C", "D", "P"):
        sub = df[df[role_col].astype(str).str.strip().str.upper() == role]
        if sub.empty:
            continue
        role_color = ROLE_COLORS.get(role, "#94A3B8")
        cards_html: list[str] = []
        for rec in sub.to_dict(orient="records"):
            nm = str(rec.get(name_col, "")).strip()
            tm = str(rec.get(team_col, "")).strip()[:3].upper() if team_col else ""
            xfm_v = float(rec.get(xfm_col, 0.0) or 0.0) if xfm_col else 0.0

            badges: list[str] = []
            if captain_name and nm == captain_name:
                badges.append("©")
            elif vice_name and nm == vice_name:
                badges.append("VC")
            if switch_starter and nm == switch_starter:
                badges.append("🔄")
            if pen_map.get(nm, 0) == 1:
                badges.append("🎯")

            badge_str = " ".join(badges)
            card_border = (
                "border-color: rgba(245, 158, 11, 0.75);"
                if (captain_name and nm == captain_name)
                else ("border-color: rgba(6, 182, 212, 0.65);" if (switch_starter and nm == switch_starter) else "")
            )
            cards_html.append(
                f'<div class="q-pcard" style="{card_border}">'
                f'<div class="q-pcard-top">'
                f'<span class="q-pcard-role" style="background:{role_color};">{html.escape(role)}</span>'
                f'<span class="q-pcard-badges">{html.escape(badge_str)}</span>'
                f"</div>"
                f'<div class="q-pcard-name" title="{html.escape(nm)}">{html.escape(nm)}</div>'
                f'<div class="q-pcard-meta">'
                f"<span>{html.escape(tm)}</span>"
                f'<span class="q-pcard-xfm">{xfm_v:.2f}</span>'
                f"</div>"
                f"</div>"
            )
        n_in_row = len(cards_html)
        row_cls = (
            "q-pitch-row q-pitch-row-5"
            if n_in_row >= 5
            else ("q-pitch-row q-pitch-row-4" if n_in_row == 4 else "q-pitch-row")
        )
        rows_html.append(f'<div class="{row_cls}">{"".join(cards_html)}</div>')

    svg_lines = """
<svg class="q-pitch-svg" viewBox="0 0 400 500" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">
  <rect x="0" y="0" width="400" height="500" fill="none"/>
  <rect x="0" y="0" width="400" height="62.5" fill="rgba(16,185,129,0.035)"/>
  <rect x="0" y="125" width="400" height="62.5" fill="rgba(16,185,129,0.035)"/>
  <rect x="0" y="250" width="400" height="62.5" fill="rgba(16,185,129,0.035)"/>
  <rect x="0" y="375" width="400" height="62.5" fill="rgba(16,185,129,0.035)"/>
  <rect x="14" y="14" width="372" height="472" rx="6" fill="none" stroke="rgba(226,232,240,0.16)" stroke-width="1.4"/>
  <line x1="14" y1="250" x2="386" y2="250" stroke="rgba(226,232,240,0.16)" stroke-width="1.2"/>
  <circle cx="200" cy="250" r="46" fill="none" stroke="rgba(226,232,240,0.16)" stroke-width="1.2"/>
  <circle cx="200" cy="250" r="3" fill="rgba(226,232,240,0.28)"/>
  <rect x="108" y="14" width="184" height="66" fill="none" stroke="rgba(226,232,240,0.16)" stroke-width="1.2"/>
  <rect x="150" y="14" width="100" height="24" fill="none" stroke="rgba(226,232,240,0.14)" stroke-width="1"/>
  <rect x="108" y="420" width="184" height="66" fill="none" stroke="rgba(226,232,240,0.16)" stroke-width="1.2"/>
  <rect x="150" y="462" width="100" height="24" fill="none" stroke="rgba(226,232,240,0.14)" stroke-width="1"/>
</svg>
    """

    legend_bits = ["xFM in verde"]
    if captain_name:
        legend_bits.append("© Capitano")
    if vice_name:
        legend_bits.append("VC Vice")
    if switch_starter:
        legend_bits.append("🔄 Switch")
    legend_text = " · ".join(legend_bits)

    st.markdown(
        f"""
<div class="q-pitch-wrap">
  {svg_lines}
  <div class="q-pitch-header">
    <span class="q-pitch-mod">MODULO {html.escape(str(formation_str))}</span>
    <span style="font-size:0.70rem; color:#94A3B8;">{html.escape(legend_text)}</span>
  </div>
  {"".join(rows_html)}
</div>
        """,
        unsafe_allow_html=True,
    )
