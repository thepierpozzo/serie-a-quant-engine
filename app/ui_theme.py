"""Design System OLED Dark Scout, CSS globale e componenti UI riutilizzabili."""

from __future__ import annotations

import html
import re
from typing import Any, Mapping, Sequence

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from engine.coaches import format_fia_signed, normalize_fia_value

ACCENT_COLORS: dict[str, tuple[str, str]] = {
    "emerald": ("#22C55E", "rgba(34, 197, 94, 0.14)"),
    "cyan": ("#3B82F6", "rgba(59, 130, 246, 0.14)"),
    "amber": ("#D99B26", "rgba(217, 155, 38, 0.14)"),
    "rose": ("#EF4444", "rgba(239, 68, 68, 0.14)"),
    "purple": ("#A855F7", "rgba(168, 85, 247, 0.14)"),
    "slate": ("#8B92A0", "rgba(139, 146, 160, 0.14)"),
    "white": ("#FFFFFF", "rgba(255, 255, 255, 0.10)"),
}

ROLE_COLORS: dict[str, str] = {
    "P": "#D99B26",
    "D": "#22C55E",
    "C": "#3B82F6",
    "A": "#EF4444",
}

ROLE_NAMES_PLURAL: dict[str, str] = {
    "P": "Portieri",
    "D": "Difensori",
    "C": "Centrocampisti",
    "A": "Attaccanti",
}

ROLE_PILL_LABELS: dict[str, str] = {
    "P": "P",
    "D": "D",
    "C": "C",
    "A": "A",
}

_INLINE_CODE_RE = re.compile(r"`([^`]+)`")


def _format_inline_code(text: str) -> str:
    """Esegue escape HTML e converte eventuali token `code` in `<code class="q-code">`."""
    escaped = html.escape(str(text))
    return _INLINE_CODE_RE.sub(r'<code class="q-code">\1</code>', escaped)


def _player_initials(name: str) -> str:
    """Estrae iniziali compatte (max 2 lettere) per l'avatar circolare Scout."""
    cleaned = re.sub(r"[^A-Za-zÀ-ÖØ-öø-ÿ0-9\s'-]", "", str(name or "").strip())
    tokens = [t for t in re.split(r"[\s']+", cleaned) if t]
    if not tokens:
        return "?"
    if len(tokens) == 1:
        tok = tokens[0]
        return tok[:2].upper()
    return (tokens[0][0] + tokens[-1][0]).upper()


def _short_pitch_name(name: str) -> str:
    """Formatta cognome compatto per leggibilità ottimale sul campo tattico dark."""
    s = str(name or "").strip()
    if not s:
        return "—"
    parts = s.split()
    if len(parts) == 1:
        return parts[0]
    # Gestisce sia "Caputo F." (iniziale finale) sia "F. Caputo" / "Federico Dimarco"
    if len(parts[-1].rstrip(".")) == 1:
        return parts[0]
    return parts[-1]


def style_highlight_emerald(_val: Any) -> str:
    """Stile Pandas condiviso per evidenziare colonne target (es. Max Bid / PCA Live)."""
    return "background-color: rgba(34, 197, 94, 0.16); color: #86EFAC; font-weight: 700;"


def render_btn_spacer() -> None:
    """Spaziatura verticale standardizzata per allineare pulsanti agli input con label."""
    st.markdown('<div class="q-btn-spacer"></div>', unsafe_allow_html=True)


def render_pill_strip(pills: Sequence[tuple[str, str]]) -> None:
    """Renderizza una striscia compatta di badge/pill `(testo, tono)` coerenti col design system OLED."""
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
    """Inietta CSS globale OLED Dark Scout (typography, underline tabs/radios, KPI, scout rows, dark pitch)."""
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap');

:root {
    --q-bg: #000000;
    --q-sidebar: #090A0D;
    --q-surface: #111318;
    --q-surface-2: #171A21;
    --q-kpi-bg: #0F1115;
    --q-kpi-border: #1E222A;
    --q-border: rgba(255, 255, 255, 0.08);
    --q-border-strong: rgba(255, 255, 255, 0.18);
    --q-text: #FFFFFF;
    --q-muted: #8B92A0;
    --q-role-p: #D99B26;
    --q-role-d: #22C55E;
    --q-role-c: #3B82F6;
    --q-role-a: #EF4444;
    --q-emerald: #22C55E;
    --q-cyan: #3B82F6;
    --q-amber: #D99B26;
    --q-rose: #EF4444;
    --q-purple: #A855F7;
}

/* Sfondo OLED puro su tutta l'applicazione */
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background-color: #000000 !important;
    color: #FFFFFF !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}
header[data-testid="stHeader"] {
    background-color: #000000 !important;
    border-bottom: 1px solid rgba(255, 255, 255, 0.05);
}

/* Compatta lo spazio superiore per schermi 13"-14" */
.block-container {
    padding-top: 0.95rem !important;
    padding-bottom: 2.2rem !important;
    max-width: 1460px;
}

/* Tipografia pulita e gerarchia */
h1, h2, h3, h4 {
    color: #FFFFFF !important;
    letter-spacing: -0.02em;
}
p, label, span {
    color: inherit;
}

/* Numeri tabulari allineati */
[data-testid="stMetricValue"],
[data-testid="stMetricDelta"],
[data-testid="stDataFrame"],
.q-kpi-val,
.q-kpi-delta,
.q-oled-kpi-val,
.q-scout-stat-val,
.q-scout-main-val,
.q-mono {
    font-family: 'JetBrains Mono', monospace !important;
    font-variant-numeric: tabular-nums !important;
}

/* Inline code pulito */
.q-code {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78em;
    background: #171A21;
    border: 1px solid var(--q-border);
    border-radius: 5px;
    padding: 0.06rem 0.34rem;
    color: #E5E7EB;
}

.q-btn-spacer {
    height: 27px;
}

/* Sidebar OLED scura */
section[data-testid="stSidebar"] {
    background: #090A0D !important;
    border-right: 1px solid var(--q-border) !important;
}
section[data-testid="stSidebar"] .block-container {
    padding-top: 0.9rem !important;
    padding-bottom: 1.5rem !important;
}
.q-sidebar-section {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    color: var(--q-muted);
    margin: 0.85rem 0 0.35rem 0;
}
.q-sidebar-stats {
    background: #111318;
    border: 1px solid var(--q-border);
    border-radius: 12px;
    padding: 0.62rem 0.78rem;
    margin: 0.55rem 0 0.65rem 0;
    display: flex;
    flex-direction: column;
    gap: 0.36rem;
}
.q-sidebar-stat-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.5rem;
    font-size: 0.77rem;
    color: var(--q-muted);
}
.q-sidebar-stat-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    font-weight: 700;
    color: #FFFFFF;
    white-space: nowrap;
}

/* Navigazione a tab minimalista con sottolineatura bianca netta (Streamlit 1.68+ React Aria + BaseWeb) */
div[data-testid="stTabs"] [role="tablist"],
div[data-baseweb="tab-list"] {
    gap: 0.92rem !important;
    background: transparent !important;
    padding: 0 !important;
    border-radius: 0 !important;
    border: none !important;
    border-bottom: 1px solid var(--q-border) !important;
    margin-bottom: 0.95rem !important;
}
div[data-testid="stTabs"] [data-testid="stTab"],
div[data-testid="stTabs"] [role="tab"],
div[data-testid="stTabs"] button[role="tab"],
button[data-baseweb="tab"] {
    border-radius: 0 !important;
    padding: 0.48rem 0.14rem 0.56rem 0.14rem !important;
    font-weight: 600 !important;
    font-size: 0.82rem !important;
    color: #8B92A0 !important;
    background: transparent !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    transition: color 0.14s ease, border-color 0.14s ease !important;
    white-space: nowrap !important;
    margin-bottom: -1px !important;
}
div[data-testid="stTabs"] [data-testid="stTab"] p,
div[data-testid="stTabs"] [role="tab"] p,
button[data-baseweb="tab"] p {
    color: inherit !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    margin: 0 !important;
}
div[data-testid="stTabs"] [data-testid="stTab"]:hover,
div[data-testid="stTabs"] [role="tab"]:hover,
button[data-baseweb="tab"]:hover {
    color: #E5E7EB !important;
    background: transparent !important;
}
div[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"],
div[data-testid="stTabs"] [role="tab"][aria-selected="true"],
div[data-testid="stTabs"] button[role="tab"][aria-selected="true"],
button[data-baseweb="tab"][aria-selected="true"] {
    color: #FFFFFF !important;
    background: transparent !important;
    border: none !important;
    border-bottom: 2px solid #FFFFFF !important;
}
div[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] p,
div[data-testid="stTabs"] [role="tab"][aria-selected="true"] p,
button[data-baseweb="tab"][aria-selected="true"] p {
    color: #FFFFFF !important;
}
div[data-testid="stTabs"] .react-aria-SelectionIndicator,
div[data-baseweb="tab-highlight"],
div[data-baseweb="tab-border"] {
    background: #FFFFFF !important;
    background-color: #FFFFFF !important;
    border-color: #FFFFFF !important;
}
div[data-baseweb="tab-border"] {
    background: transparent !important;
    background-color: transparent !important;
}

/* Selettori di vista orizzontali (st.radio) — label SEMPRE visibili, sottolineatura bianca netta */
div[data-testid="stRadio"] [role="radiogroup"] {
    display: flex !important;
    flex-wrap: wrap !important;
    gap: 1.05rem !important;
    align-items: center !important;
    border-bottom: 1px solid var(--q-border) !important;
    padding-bottom: 0 !important;
    margin-bottom: 0.68rem !important;
}
div[data-testid="stRadio"] [role="radiogroup"] label,
div[data-testid="stRadio"] [data-testid="stRadioOption"] {
    background: transparent !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    border-radius: 0 !important;
    padding: 0.34rem 0.12rem 0.46rem 0.12rem !important;
    margin: 0 0 -1px 0 !important;
    color: #8B92A0 !important;
    font-weight: 600 !important;
    font-size: 0.84rem !important;
    white-space: nowrap !important;
    cursor: pointer !important;
    display: inline-flex !important;
    align-items: center !important;
    transition: color 0.14s ease, border-color 0.14s ease;
}
/* Nasconde solo il controllo input nativo senza MAI nascondere il testo React Aria */
div[data-testid="stRadio"] [role="radiogroup"] input[type="radio"] {
    position: absolute !important;
    opacity: 0 !important;
    width: 0 !important;
    height: 0 !important;
    pointer-events: none !important;
}
div[data-testid="stRadio"] [role="radiogroup"] label > span:first-child:empty,
div[data-testid="stRadio"] [role="radiogroup"] [data-testid="stRadioOption"] > div:first-child:has(> input[type="radio"]) {
    display: none !important;
}
div[data-testid="stRadio"] [data-testid="stRadioOption"] > div > div:not([data-testid="stMarkdownContainer"]) {
    display: none !important;
}
div[data-testid="stRadio"] [role="radiogroup"] label p,
div[data-testid="stRadio"] [data-testid="stRadioOption"] p {
    color: inherit !important;
    margin: 0 !important;
    font-size: 0.84rem !important;
    font-weight: 600 !important;
}
div[data-testid="stRadio"] [role="radiogroup"] label:hover,
div[data-testid="stRadio"] [data-testid="stRadioOption"]:hover {
    color: #FFFFFF !important;
}
div[data-testid="stRadio"] [role="radiogroup"] label:has(input:checked),
div[data-testid="stRadio"] [role="radiogroup"] label[data-selected="true"],
div[data-testid="stRadio"] [role="radiogroup"] label[data-checked="true"],
div[data-testid="stRadio"] [data-testid="stRadioOption"][data-selected="true"],
div[data-testid="stRadio"] [data-testid="stRadioOption"][aria-checked="true"],
div[data-testid="stRadio"] [role="radiogroup"] [data-selected="true"] > label {
    color: #FFFFFF !important;
    border-bottom: 2px solid #FFFFFF !important;
}
div[data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) p,
div[data-testid="stRadio"] [data-testid="stRadioOption"][data-selected="true"] p {
    color: #FFFFFF !important;
}

/* Override toggle switch colore accento (evita rosso default Streamlit) */
div[data-baseweb="checkbox"] input:checked + div,
label[data-baseweb="checkbox"]:has(input:checked) > div:first-child,
[data-testid="stToggle"] input:checked ~ div,
[data-testid="stToggle"] [aria-checked="true"] {
    accent-color: #22C55E !important;
}
div[data-testid="stRadio"] input,
[data-testid="stCheckbox"] input,
[data-testid="stToggle"] input {
    accent-color: #22C55E !important;
}

/* Input, selectbox e multiselect OLED scuri */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div,
div[data-baseweb="base-input"] > input,
div[data-testid="stNumberInput"] input {
    background-color: #111318 !important;
    border-color: var(--q-border) !important;
    color: #FFFFFF !important;
    border-radius: 10px !important;
}
div[data-baseweb="popover"] > div,
ul[role="listbox"] {
    background-color: #111318 !important;
    border: 1px solid var(--q-border) !important;
}

/* Alert / info / warning / success nativi Streamlit coerenti con OLED */
div[data-testid="stAlert"] {
    background: #111318 !important;
    border: 1px solid var(--q-border) !important;
    border-radius: 12px !important;
    color: #E5E7EB !important;
}

/* Metriche native Streamlit (fallback) */
div[data-testid="stMetric"] {
    background: #0F1115;
    border: 1px solid #1E222A;
    border-radius: 14px;
    padding: 0.78rem 0.92rem;
}

/* Pulsanti OLED ad alto contrasto */
.stButton > button[kind="primary"] {
    background: #FFFFFF !important;
    border: 1px solid #FFFFFF !important;
    color: #050608 !important;
    font-weight: 700 !important;
    border-radius: 10px !important;
    transition: opacity 0.14s ease, transform 0.12s ease !important;
}
.stButton > button[kind="primary"]:hover {
    opacity: 0.92 !important;
    transform: translateY(-1px);
}
.stButton > button:not([kind="primary"]),
.stDownloadButton > button {
    border-radius: 10px !important;
    border: 1px solid var(--q-border) !important;
    background: #111318 !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
}
.stButton > button:not([kind="primary"]):hover,
.stDownloadButton > button:hover {
    background: #171A21 !important;
    border-color: var(--q-border-strong) !important;
}
.stButton > button:disabled,
.stButton > button[kind="primary"]:disabled {
    background: #0D0F14 !important;
    border: 1px solid rgba(255, 255, 255, 0.06) !important;
    color: #525866 !important;
    opacity: 0.72 !important;
    transform: none !important;
    cursor: not-allowed !important;
}

/* Expander e divider OLED */
details[data-testid="stExpander"] {
    background: #0D0F14 !important;
    border: 1px solid var(--q-border) !important;
    border-radius: 12px !important;
}
details[data-testid="stExpander"] summary {
    color: #E5E7EB !important;
}
hr {
    margin: 1.05rem 0 !important;
    border-color: rgba(255, 255, 255, 0.08) !important;
}

/* Toggle/pill ruolo colorate per Vista Scout */
.q-role-filter-legend {
    display: flex;
    gap: 0.38rem;
    align-items: center;
    flex-wrap: wrap;
    margin-bottom: 0.35rem;
}
.q-role-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 999px;
    flex-shrink: 0;
}
.q-role-badge-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.32rem;
    padding: 0.16rem 0.56rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    background: #111318;
    border: 1px solid var(--q-border);
    color: #FFFFFF;
}

/* Hero Header OLED minimal */
.q-hero {
    background: #090A0D;
    border: 1px solid var(--q-border);
    border-radius: 14px;
    padding: 0.85rem 1.15rem;
    margin-bottom: 0.85rem;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.65rem;
}
.q-hero-title {
    font-size: 1.24rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    color: #FFFFFF;
    margin: 0;
    line-height: 1.18;
}
.q-hero-sub {
    font-size: 0.78rem;
    color: var(--q-muted);
    margin: 0.14rem 0 0 0;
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
    padding: 0.22rem 0.60rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    border: 1px solid var(--q-border);
    background: #111318;
    color: #E5E7EB;
    white-space: nowrap;
}
.q-pill-emerald {
    border-color: rgba(34, 197, 94, 0.38);
    background: rgba(34, 197, 94, 0.12);
    color: #86EFAC;
}
.q-pill-amber {
    border-color: rgba(217, 155, 38, 0.42);
    background: rgba(217, 155, 38, 0.12);
    color: #FCD34D;
}
.q-pill-cyan {
    border-color: rgba(59, 130, 246, 0.42);
    background: rgba(59, 130, 246, 0.12);
    color: #93C5FD;
}
.q-pill-rose {
    border-color: rgba(239, 68, 68, 0.42);
    background: rgba(239, 68, 68, 0.12);
    color: #FCA5A5;
}
.q-pill-purple {
    border-color: rgba(168, 85, 247, 0.42);
    background: rgba(168, 85, 247, 0.12);
    color: #D8B4FE;
}
.q-pill-slate {
    border-color: var(--q-border);
    background: #171A21;
    color: #9CA3AF;
}
.q-pill-white {
    border-color: rgba(255, 255, 255, 0.28);
    background: rgba(255, 255, 255, 0.08);
    color: #FFFFFF;
}

/* OLED KPI Grid (card nere/grafite centrate stile scouting pro) */
.q-oled-kpi-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.58rem;
    margin: 0.35rem 0 0.80rem 0;
}
.q-oled-kpi-card {
    background: #0F1115;
    border: 1px solid #1E222A;
    border-radius: 14px;
    padding: 0.72rem 0.48rem;
    text-align: center;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    min-height: 82px;
    min-width: 0;
    overflow: hidden;
}
.q-oled-kpi-val {
    font-size: clamp(0.98rem, 1.38vw, 1.48rem);
    font-weight: 700;
    color: #FFFFFF;
    line-height: 1.16;
    letter-spacing: -0.02em;
    white-space: nowrap;
    max-width: 100%;
    overflow: hidden;
    text-overflow: ellipsis;
}
.q-oled-kpi-label {
    margin-top: 0.26rem;
    font-size: 0.70rem;
    font-weight: 500;
    color: #8B92A0;
    letter-spacing: 0.02em;
    line-height: 1.22;
}
.q-oled-kpi-sub {
    margin-top: 0.14rem;
    font-size: 0.65rem;
    color: #6B7280;
    line-height: 1.22;
    max-width: 100%;
    overflow: hidden;
    text-overflow: ellipsis;
}

/* Compatibilità KPI Row (stile OLED minimale con accent bar sottile) */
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
    background: #0F1115;
    border: 1px solid #1E222A;
    border-radius: 14px;
    padding: 0.76rem 0.9rem;
    position: relative;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-height: 86px;
}
.q-kpi-accent-bar {
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 2px;
}
.q-kpi-label {
    font-size: 0.69rem;
    font-weight: 600;
    color: #8B92A0;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 0.22rem;
}
.q-kpi-val {
    font-size: 1.28rem;
    font-weight: 700;
    color: #FFFFFF;
    line-height: 1.18;
}
.q-kpi-delta {
    margin-top: 0.22rem;
    font-size: 0.72rem;
    font-weight: 500;
    color: #8B92A0;
    line-height: 1.28;
}

/* Scout Player Row Card (barra laterale ruolo + avatar iniziali + 2 slot stat + indice dx) */
.q-scout-list {
    display: flex;
    flex-direction: column;
    gap: 0.44rem;
    margin: 0.35rem 0 0.75rem 0;
}
.q-scout-row {
    display: grid;
    grid-template-columns: minmax(0, 1.85fr) auto auto auto;
    align-items: center;
    gap: 0.62rem;
    background: #111318;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-left-width: 4px;
    border-left-style: solid;
    border-radius: 12px;
    padding: 0.56rem 0.74rem;
    min-width: 0;
    overflow: hidden;
    transition: background 0.14s ease, border-color 0.14s ease;
}
.q-scout-row:hover {
    background: #171A21;
    border-color: rgba(255, 255, 255, 0.14);
}
.q-scout-row-active {
    background: #171A21;
    border-color: rgba(255, 255, 255, 0.26);
}
.q-scout-identity {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    min-width: 0;
}
.q-scout-avatar {
    width: 34px;
    height: 34px;
    border-radius: 999px;
    background: #171A21;
    border: 1px solid rgba(255, 255, 255, 0.12);
    color: #FFFFFF;
    font-size: 0.72rem;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    letter-spacing: 0.03em;
}
.q-scout-meta {
    min-width: 0;
}
.q-scout-name-line {
    display: flex;
    align-items: center;
    gap: 0.4rem;
    min-width: 0;
}
.q-scout-name {
    font-size: 0.90rem;
    font-weight: 700;
    color: #FFFFFF;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.q-scout-badges {
    display: inline-flex;
    align-items: center;
    gap: 0.26rem;
    flex-shrink: 0;
}
.q-scout-mini-badge {
    font-size: 0.62rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    padding: 0.08rem 0.34rem;
    border-radius: 4px;
    background: #1E222A;
    color: #D1D5DB;
    text-transform: uppercase;
}
.q-scout-sub {
    font-size: 0.70rem;
    font-weight: 600;
    color: #8B92A0;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-top: 0.08rem;
}
.q-scout-stat-box {
    background: #171A21;
    border: 1px solid rgba(255, 255, 255, 0.06);
    border-radius: 9px;
    padding: 0.30rem 0.52rem;
    min-width: 68px;
    text-align: center;
}
.q-scout-stat-val {
    font-size: 0.84rem;
    font-weight: 700;
    color: #FFFFFF;
    line-height: 1.15;
}
.q-scout-stat-lbl {
    font-size: 0.61rem;
    font-weight: 600;
    color: #8B92A0;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-top: 0.08rem;
}
.q-scout-main-box {
    background: #0B0D11;
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 10px;
    padding: 0.32rem 0.60rem;
    min-width: 78px;
    text-align: center;
}
.q-scout-main-val {
    font-size: 0.98rem;
    font-weight: 700;
    color: #FFFFFF;
    line-height: 1.14;
}
.q-scout-main-lbl {
    font-size: 0.59rem;
    font-weight: 700;
    color: #8B92A0;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-top: 0.08rem;
}

/* Serie A Team Explorer Card */
.q-team-card {
    background: #111318;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 14px;
    padding: 0.78rem 0.9rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.65rem;
    margin-bottom: 0.5rem;
}
.q-team-card-title {
    font-size: 0.94rem;
    font-weight: 700;
    color: #FFFFFF;
}
.q-team-card-sub {
    font-size: 0.72rem;
    color: #8B92A0;
    margin-top: 0.1rem;
}
.q-match-banner {
    background: linear-gradient(135deg, #171A21 0%, #0F1115 100%);
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 14px;
    padding: 0.95rem 1.1rem;
    margin-bottom: 0.75rem;
}
.q-match-kicker {
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #8B92A0;
    margin-bottom: 0.25rem;
}
.q-match-title {
    font-size: 1.18rem;
    font-weight: 800;
    color: #FFFFFF;
    margin-bottom: 0.22rem;
}
.q-match-meta {
    font-size: 0.78rem;
    color: #9CA3AF;
}

/* Group Section Header (Portieri / Difensori / Centrocampisti / Attaccanti) */
.q-role-group-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.36rem 0.15rem;
    margin: 0.75rem 0 0.32rem 0;
    border-bottom: 1px solid rgba(255, 255, 255, 0.08);
}
.q-role-group-title {
    display: flex;
    align-items: center;
    gap: 0.48rem;
    font-size: 0.86rem;
    font-weight: 700;
    color: #FFFFFF;
    letter-spacing: 0.01em;
}
.q-role-group-count {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    color: #8B92A0;
}

/* Coach Explorer & FIA Components (OLED Dark Scout) */
.q-coach-scroll-list {
    max-height: 235px;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 0.40rem;
    padding-right: 0.25rem;
    margin: 0.35rem 0 0.85rem 0;
}
.q-coach-row {
    display: grid;
    grid-template-columns: minmax(0, 1.8fr) auto auto;
    align-items: center;
    gap: 0.65rem;
    flex-shrink: 0;
    background: #111318;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
    padding: 0.56rem 0.76rem;
    min-width: 0;
    overflow: hidden;
    transition: background 0.14s ease, border-color 0.14s ease;
}
.q-coach-row:hover {
    background: #171A21;
    border-color: rgba(255, 255, 255, 0.15);
}
.q-coach-row-active {
    background: #171A21;
    border-color: rgba(255, 255, 255, 0.30);
}
.q-coach-mod-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 700;
    color: #D1D5DB;
    background: #171A21;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 999px;
    padding: 0.20rem 0.58rem;
    white-space: nowrap;
}
.q-coach-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.8rem;
    background: #111318;
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 14px;
    padding: 0.92rem 1.08rem;
    margin: 0.45rem 0 0.78rem 0;
}
.q-coach-header-left {
    display: flex;
    align-items: center;
    gap: 0.78rem;
    min-width: 0;
}
.q-coach-header-avatar {
    width: 44px;
    height: 44px;
    border-radius: 999px;
    background: #171A21;
    border: 1px solid rgba(255, 255, 255, 0.18);
    color: #FFFFFF;
    font-size: 0.90rem;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    letter-spacing: 0.04em;
}
.q-coach-header-name {
    font-size: 1.24rem;
    font-weight: 800;
    color: #FFFFFF;
    line-height: 1.18;
    letter-spacing: -0.02em;
}
.q-coach-header-sub {
    font-size: 0.80rem;
    color: #8B92A0;
    margin-top: 0.16rem;
}
.q-coach-header-right {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.45rem;
}
.q-module-hero-card {
    background: #0F1115;
    border: 1px solid #1E222A;
    border-radius: 14px;
    padding: 1.05rem 1rem;
    text-align: center;
    margin: 0.25rem 0 0.75rem 0;
}
.q-module-hero-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.92rem;
    font-weight: 700;
    color: #FFFFFF;
    line-height: 1.12;
    letter-spacing: -0.02em;
}
.q-module-hero-lbl {
    margin-top: 0.28rem;
    font-size: 0.74rem;
    font-weight: 600;
    color: #8B92A0;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}
.q-fia-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.60rem;
    margin: 0.35rem 0 0.65rem 0;
}
.q-fia-card {
    background: #0F1115;
    border: 1px solid #1E222A;
    border-top-width: 3px;
    border-top-style: solid;
    border-radius: 14px;
    padding: 0.88rem 0.62rem;
    text-align: center;
    min-width: 0;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 0.24rem;
}
.q-fia-role {
    font-size: 0.74rem;
    font-weight: 700;
    color: #D1D5DB;
    letter-spacing: 0.02em;
    white-space: nowrap;
}
.q-fia-val {
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: clamp(1.18rem, 1.65vw, 1.62rem);
    font-weight: 700;
    line-height: 1.14;
    white-space: nowrap;
}
.q-fia-rank {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    color: #8B92A0;
    white-space: nowrap;
}

/* Symmetric 1v1 Compare Rows (OLED Dark Scout v4.1) */
.q-cmp-sym-wrap {
    background: #111318;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 14px;
    padding: 0.55rem 0.85rem;
    margin: 0.35rem 0 0.85rem 0;
}
.q-cmp-sym-head {
    display: grid;
    grid-template-columns: 1fr 1.15fr 1fr;
    align-items: center;
    padding: 0.36rem 0.3rem 0.50rem 0.3rem;
    border-bottom: 1px solid rgba(255, 255, 255, 0.10);
    font-size: 0.78rem;
    font-weight: 700;
    color: #FFFFFF;
}
.q-cmp-sym-head-a { text-align: left; }
.q-cmp-sym-head-c { text-align: center; color: #8B92A0; font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.06em; }
.q-cmp-sym-head-b { text-align: right; }
.q-cmp-sym-row {
    display: grid;
    grid-template-columns: 1fr 1.15fr 1fr;
    align-items: center;
    padding: 0.48rem 0.3rem;
    border-bottom: 1px solid rgba(255, 255, 255, 0.05);
}
.q-cmp-sym-row:last-child {
    border-bottom: none;
}
.q-cmp-sym-val {
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 0.90rem;
    font-weight: 600;
    color: #D1D5DB;
    white-space: nowrap;
}
.q-cmp-sym-val-a { text-align: left; }
.q-cmp-sym-val-b { text-align: right; }
.q-cmp-sym-win {
    color: #22C55E !important;
    font-weight: 700 !important;
}
.q-cmp-sym-lbl {
    text-align: center;
    font-size: 0.74rem;
    font-weight: 600;
    color: #8B92A0;
    letter-spacing: 0.03em;
}

/* Live Auction Role Progress Pills (2x2 HUD) */
.q-auction-role-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.52rem;
    margin: 0.25rem 0 0.85rem 0;
}
.q-auction-role-pill {
    background: #0F1115;
    border: 1px solid #1E222A;
    border-radius: 12px;
    padding: 0.56rem 0.78rem;
    display: flex;
    flex-direction: column;
    gap: 0.34rem;
    min-width: 0;
}
.q-auction-role-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
}
.q-auction-role-left {
    display: flex;
    align-items: center;
    gap: 0.48rem;
    min-width: 0;
    font-size: 0.82rem;
    font-weight: 700;
    color: #FFFFFF;
}
.q-role-square {
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 3px;
    flex-shrink: 0;
}
.q-auction-role-count {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    font-weight: 700;
    color: #FFFFFF;
    white-space: nowrap;
}
.q-auction-role-bar {
    height: 3px;
    width: 100%;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.08);
    overflow: hidden;
}
.q-auction-role-fill {
    height: 100%;
    border-radius: 999px;
}

/* League Cards Strip ("Le mie squadre" in Tab 2) */
.q-league-card {
    background: #111318;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 13px;
    padding: 0.68rem 0.82rem;
    margin-bottom: 0.32rem;
    min-height: 74px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 0.24rem;
}
.q-league-card-active {
    background: #171A21;
    border-color: rgba(255, 255, 255, 0.34);
}
.q-league-card-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.4rem;
}
.q-league-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.60rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    padding: 0.08rem 0.38rem;
    border-radius: 5px;
    background: #1E222A;
    color: #D1D5DB;
    text-transform: uppercase;
}
.q-league-slots {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.71rem;
    font-weight: 700;
    color: #8B92A0;
}
.q-league-team {
    font-size: 0.92rem;
    font-weight: 700;
    color: #FFFFFF;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.q-league-name {
    font-size: 0.72rem;
    color: #8B92A0;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

/* Player Card OLED & Griglia Presenze */
.q-player-card {
    background: #111318;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-left-width: 4px;
    border-left-style: solid;
    border-radius: 14px;
    padding: 0.92rem 1rem;
    margin: 0.35rem 0 0.82rem 0;
}
.q-pcard-header {
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    gap: 0.42rem;
    min-height: 92px;
    margin-bottom: 0.65rem;
}
.q-player-card .q-pill {
    padding: 0.17rem 0.50rem;
    font-size: 0.69rem;
}
.q-pcard-identity {
    display: flex;
    align-items: center;
    gap: 0.58rem;
    flex-wrap: wrap;
}
.q-pcard-role-circle {
    width: 28px;
    height: 28px;
    border-radius: 999px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 800;
    color: #050608;
    flex-shrink: 0;
}
.q-pcard-title {
    font-size: 1.12rem;
    font-weight: 800;
    color: #FFFFFF;
}
.q-pcard-club {
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #8B92A0;
}
.q-pcard-grid-box {
    margin-top: 0.68rem;
    background: #0F1115;
    border: 1px solid #1E222A;
    border-radius: 12px;
    padding: 0.68rem 0.82rem;
}
.q-pcard-grid-head {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.4rem;
    margin-bottom: 0.50rem;
}
.q-pcard-grid-title {
    font-size: 0.69rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #D1D5DB;
}
.q-pcard-grid-legend {
    display: inline-flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.55rem;
    font-size: 0.70rem;
    color: #8B92A0;
}
.q-legend-item {
    display: inline-flex;
    align-items: center;
    gap: 0.28rem;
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
    background: rgba(34, 197, 94, 0.16);
    border: 1px solid rgba(34, 197, 94, 0.50);
    color: #86EFAC;
}
.q-pgrid-blue {
    background: rgba(59, 130, 246, 0.18);
    border: 1px solid rgba(59, 130, 246, 0.50);
    color: #93C5FD;
}
.q-pgrid-gray {
    background: #171A21;
    border: 1px solid rgba(255, 255, 255, 0.08);
    color: #8B92A0;
}
.q-pgrid-g {
    font-size: 0.65rem;
    font-weight: 700;
    opacity: 0.92;
}
.q-pgrid-v {
    font-size: 0.62rem;
    font-weight: 600;
    opacity: 0.88;
}
.q-pcard-empty-grid {
    margin-top: 0.68rem;
    background: #0F1115;
    border: 1px dashed rgba(255, 255, 255, 0.12);
    border-radius: 12px;
    padding: 0.60rem 0.82rem;
    font-size: 0.75rem;
    color: #8B92A0;
    line-height: 1.42;
}

/* Empty State Card OLED */
.q-empty {
    background: #0F1115;
    border: 1px dashed rgba(255, 255, 255, 0.14);
    border-radius: 14px;
    padding: 1.6rem 1.2rem;
    text-align: center;
    margin: 0.6rem 0;
}
.q-empty-icon {
    font-size: 1.45rem;
    color: #8B92A0;
    margin-bottom: 0.32rem;
}
.q-empty-title {
    font-size: 0.95rem;
    font-weight: 700;
    color: #FFFFFF;
    margin-bottom: 0.22rem;
}
.q-empty-msg {
    font-size: 0.81rem;
    color: #8B92A0;
    margin: 0;
}

/* Alert Card OLED */
.q-alert {
    background: #111318;
    border: 1px solid var(--q-border);
    border-left-width: 3px;
    border-radius: 12px;
    padding: 0.66rem 0.92rem;
    margin-bottom: 0.5rem;
}
.q-alert-title {
    font-size: 0.86rem;
    font-weight: 700;
    color: #FFFFFF;
    margin-bottom: 0.16rem;
}
.q-alert-detail {
    font-size: 0.80rem;
    color: #B4BAC6;
    line-height: 1.42;
}

/* Trade Comparison Banner OLED */
.q-trade-box {
    display: grid;
    grid-template-columns: 1fr auto 1fr;
    align-items: center;
    gap: 0.75rem;
    background: #0F1115;
    border: 1px solid var(--q-border);
    border-radius: 12px;
    padding: 0.72rem 0.95rem;
    margin-bottom: 0.65rem;
}
.q-trade-side-label {
    font-size: 0.68rem;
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
    color: #FFFFFF;
}
.q-trade-player-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: #8B92A0;
    margin-top: 0.08rem;
}
.q-trade-cash {
    font-size: 0.80rem;
    font-weight: 600;
    color: #FCD34D;
    margin-top: 0.25rem;
}

/* Dark Tactical Pitch (OLED antracite minimalista ad alto contrasto) */
.q-pitch-wrap.q-dark-pitch {
    position: relative;
    border-radius: 18px;
    overflow: hidden;
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-top: 2px solid rgba(255, 255, 255, 0.22);
    background: linear-gradient(180deg, #22252C 0%, #121418 70%, #050608 100%);
    padding: 0.95rem 0.72rem 0.95rem 0.72rem;
    min-height: 448px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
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
    gap: 0.5rem;
    margin-bottom: 0.35rem;
    padding: 0 0.24rem;
    flex-wrap: nowrap;
}
.q-pitch-mod {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 700;
    color: #FFFFFF;
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(255, 255, 255, 0.18);
    border-radius: 999px;
    padding: 0.16rem 0.62rem;
    letter-spacing: 0.04em;
    white-space: nowrap;
    flex-shrink: 0;
}
.q-pitch-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.70rem;
    color: #B4BAC6;
    white-space: nowrap;
    flex-shrink: 0;
}
.q-pitch-row {
    position: relative;
    z-index: 2;
    display: flex;
    justify-content: space-evenly;
    align-items: flex-start;
    gap: 0.22rem;
    margin: 0.26rem 0;
    flex-wrap: nowrap;
    width: 100%;
}
.q-dark-player {
    flex: 1 1 0;
    min-width: 0;
    max-width: 120px;
    display: flex;
    flex-direction: column;
    align-items: center;
    text-align: center;
    padding: 0.20rem 0.10rem;
    overflow: hidden;
}
.q-dark-node {
    position: relative;
    width: 34px;
    height: 34px;
    border-radius: 999px;
    background: #171A21;
    border: 2px solid #8B92A0;
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.55);
    margin-bottom: 0.26rem;
}
.q-dark-node-dot {
    width: 10px;
    height: 10px;
    border-radius: 999px;
}
.q-dark-node-tag {
    position: absolute;
    top: -6px;
    right: -10px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.54rem;
    font-weight: 800;
    padding: 0.05rem 0.24rem;
    border-radius: 4px;
    background: #FFFFFF;
    color: #050608;
    line-height: 1.15;
}
.q-dark-node-pen {
    position: absolute;
    bottom: -4px;
    left: -7px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.52rem;
    font-weight: 800;
    padding: 0.04rem 0.20rem;
    border-radius: 4px;
    background: #D99B26;
    color: #050608;
    line-height: 1.15;
}
.q-dark-player-name {
    font-size: 0.72rem;
    font-weight: 700;
    color: #FFFFFF;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    max-width: 100%;
    line-height: 1.18;
    text-shadow: 0 1px 4px rgba(0, 0, 0, 0.85);
}
.q-dark-player-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.61rem;
    color: #D1D5DB;
    margin-top: 0.12rem;
    line-height: 1.22;
    white-space: nowrap;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 0.02rem;
}
.q-dark-player-pct {
    color: #8B92A0;
    font-size: 0.57rem;
}
.q-pitch-row-5 .q-dark-player-name {
    font-size: 0.66rem;
}
.q-pitch-row-5 .q-dark-node {
    width: 28px;
    height: 28px;
}
.q-pitch-row-5 .q-dark-player-meta {
    font-size: 0.57rem;
}

/* OLED Setup Guidato & Centro Dati (v4.2) */
.q-wizard-steps {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.65rem;
    margin: 0.55rem 0 1.05rem 0;
}
.q-wizard-step-pill {
    background: #111318;
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 14px;
    padding: 0.72rem 0.90rem;
    display: flex;
    flex-direction: column;
    gap: 0.16rem;
    min-width: 0;
}
.q-wizard-step-ok {
    border-color: rgba(34, 197, 94, 0.45);
    background: linear-gradient(135deg, rgba(34, 197, 94, 0.10) 0%, #111318 65%);
}
.q-wizard-step-pending {
    border-color: rgba(255, 255, 255, 0.09);
}
.q-wizard-step-title {
    font-size: 0.84rem;
    font-weight: 700;
    color: #FFFFFF;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.q-wizard-step-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: #8B92A0;
    line-height: 1.32;
    word-break: break-word;
}
.q-wizard-step-ok .q-wizard-step-meta {
    color: #86EFAC;
}
.q-wizard-card {
    background: #111318;
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 14px;
    padding: 0.92rem 1.05rem 0.78rem 1.05rem;
    margin: 0.45rem 0 0.35rem 0;
}
.q-wizard-card-head {
    display: flex;
    align-items: center;
    gap: 0.56rem;
    margin-bottom: 0.25rem;
}
.q-wizard-step-num {
    width: 24px;
    height: 24px;
    border-radius: 999px;
    background: #171A21;
    border: 1px solid rgba(255, 255, 255, 0.20);
    color: #FFFFFF;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 700;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.q-wizard-step-num-ok {
    background: rgba(34, 197, 94, 0.18);
    border-color: rgba(34, 197, 94, 0.65);
    color: #86EFAC;
}
.q-wizard-card-title {
    font-size: 0.98rem;
    font-weight: 700;
    color: #FFFFFF;
}
.q-wizard-card-desc {
    font-size: 0.80rem;
    color: #8B92A0;
    line-height: 1.42;
    margin: 0;
}
.q-matchday-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 0.34rem;
    margin: 0.35rem 0 0.25rem 0;
}
.q-matchday-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.70rem;
    font-weight: 700;
    color: #86EFAC;
    background: rgba(34, 197, 94, 0.10);
    border: 1px solid rgba(34, 197, 94, 0.32);
    border-radius: 999px;
    padding: 0.16rem 0.52rem;
}
.q-wizard-feedback-ok {
    background: rgba(34, 197, 94, 0.09);
    border: 1px solid rgba(34, 197, 94, 0.35);
    border-radius: 10px;
    padding: 0.52rem 0.78rem;
    font-size: 0.80rem;
    color: #DCFCE7;
    margin: 0.32rem 0;
}
.q-wizard-feedback-warn {
    background: rgba(245, 158, 11, 0.10);
    border: 1px solid rgba(245, 158, 11, 0.38);
    border-radius: 10px;
    padding: 0.52rem 0.78rem;
    font-size: 0.80rem;
    color: #FDE68A;
    margin: 0.32rem 0;
}
@media (max-width: 760px) {
    .q-wizard-steps {
        grid-template-columns: 1fr;
    }
}

/* ============ v5.0 — App shell: niente sidebar, Home Hub, Bottom Nav ============ */
header[data-testid="stHeader"] {
    display: none !important;
}
section[data-testid="stSidebar"],
[data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"],
[data-testid="stSidebarCollapseButton"] {
    display: none !important;
}
.block-container {
    padding-top: 1.35rem !important;
    padding-bottom: 112px !important;
    max-width: 1180px;
}

/* Bottom navigation fissa (CSS Grid deterministico al primo paint) */
.st-key-bottom_nav_bar {
    position: fixed !important;
    bottom: 0 !important;
    left: 0 !important;
    right: 0 !important;
    width: 100% !important;
    z-index: 999 !important;
    background: rgba(5, 6, 8, 0.97);
    border-top: 1px solid rgba(255, 255, 255, 0.10);
    padding: 0.42rem 0.9rem calc(0.42rem + env(safe-area-inset-bottom, 0px)) 0.9rem;
    backdrop-filter: blur(10px);
    box-sizing: border-box !important;
}
.st-key-bottom_nav_bar > [data-testid="stElementContainer"],
.st-key-bottom_nav_bar [data-testid="stLayoutWrapper"] {
    width: 100% !important;
}
.st-key-bottom_nav_bar [data-testid="stHorizontalBlock"] {
    display: grid !important;
    grid-template-columns: repeat(4, minmax(0, 1fr)) !important;
    width: 100% !important;
    max-width: 640px !important;
    margin: 0 auto !important;
    gap: 0.35rem !important;
    align-items: stretch !important;
}
.st-key-bottom_nav_bar [data-testid="stColumn"] {
    width: 100% !important;
    min-width: 0 !important;
    flex: 1 1 0% !important;
}
.st-key-bottom_nav_bar [data-testid="stColumn"] > div,
.st-key-bottom_nav_bar [data-testid="stButton"] {
    width: 100% !important;
}
.st-key-bottom_nav_bar .stButton > button:not([kind="primary"]) {
    width: 100%;
    min-height: 48px;
    border: 1px solid transparent !important;
    border-radius: 14px !important;
    background: transparent !important;
    color: #8B92A0 !important;
    font-size: 0.74rem !important;
    font-weight: 600 !important;
    box-shadow: none !important;
}
.st-key-bottom_nav_bar .stButton > button p {
    font-size: 0.74rem !important;
    font-weight: 600 !important;
    color: inherit !important;
}
.st-key-bottom_nav_bar .stButton > button:not([kind="primary"]):hover {
    color: #E5E7EB !important;
    background: rgba(255, 255, 255, 0.05) !important;
    border-color: rgba(255, 255, 255, 0.08) !important;
}
.st-key-bottom_nav_bar .stButton > button[kind="primary"] {
    width: 100%;
    min-height: 48px;
    border-radius: 14px !important;
    background: #171A21 !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(255, 255, 255, 0.22) !important;
    font-size: 0.74rem !important;
    font-weight: 700 !important;
    box-shadow: none !important;
}

/* Home header */
.q-home-header {
    display: flex;
    align-items: center;
    gap: 0.85rem;
    padding: 0.25rem 0;
}
.q-home-avatar {
    width: 52px;
    height: 52px;
    border-radius: 999px;
    background: #171A21;
    border: 1px solid rgba(255, 255, 255, 0.20);
    color: #FFFFFF;
    font-size: 1.25rem;
    font-weight: 800;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.q-home-name {
    font-size: 1.45rem;
    font-weight: 800;
    color: #FFFFFF;
    letter-spacing: -0.02em;
    line-height: 1.15;
}
.q-home-sub {
    display: inline-block;
    margin-top: 0.22rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.70rem;
    font-weight: 600;
    color: #8B92A0;
    background: #111318;
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 999px;
    padding: 0.14rem 0.58rem;
}
.st-key-home_settings_btn .stButton > button {
    width: 46px;
    height: 46px;
    min-height: 46px;
    padding: 0;
    border-radius: 999px !important;
    background: #111318 !important;
    border: 1px solid rgba(255, 255, 255, 0.14) !important;
    color: #FFFFFF !important;
    font-size: 1.15rem;
    float: right;
}
.st-key-home_settings_btn .stButton > button:hover {
    background: #171A21 !important;
    border-color: rgba(255, 255, 255, 0.28) !important;
}

/* Citazione del giorno */
.q-quote {
    background: #0F1115;
    border: 1px solid #1E222A;
    border-left: 3px solid rgba(255, 255, 255, 0.35);
    border-radius: 12px;
    padding: 0.72rem 1rem;
    margin: 0.55rem 0 1.0rem 0;
}
.q-quote-text {
    font-size: 0.94rem;
    font-style: italic;
    color: #E5E7EB;
    line-height: 1.42;
}
.q-quote-author {
    margin-top: 0.28rem;
    font-size: 0.74rem;
    font-weight: 600;
    color: #8B92A0;
    letter-spacing: 0.03em;
}

/* Prompt nome */
.q-name-prompt-title {
    font-size: 0.92rem;
    font-weight: 700;
    color: #FFFFFF;
}
.q-name-prompt-sub {
    font-size: 0.78rem;
    color: #8B92A0;
}

/* Section header */
.q-home-section-title {
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    color: #8B92A0;
    margin: 0.9rem 0 0.5rem 0;
}

/* Card cliccabili: bottone invisibile sovrapposto all'intera card */
[class*="st-key-tool_card_"],
[class*="st-key-league_card_"] {
    position: relative;
}
[class*="st-key-tool_card_"] [data-testid="stElementContainer"]:has(button),
[class*="st-key-league_card_"] [data-testid="stElementContainer"]:has(button) {
    position: absolute;
    inset: 0;
    width: 100% !important;
    height: 100% !important;
    z-index: 2;
}
[class*="st-key-tool_card_"] [data-testid="stButton"],
[class*="st-key-league_card_"] [data-testid="stButton"] {
    width: 100% !important;
    height: 100% !important;
}
[class*="st-key-tool_card_"] button,
[class*="st-key-league_card_"] button {
    width: 100% !important;
    height: 100% !important;
    min-height: 100% !important;
    opacity: 0 !important;
    cursor: pointer;
}
.q-home-card {
    background: #111318;
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 16px;
    padding: 0.95rem 0.9rem;
    min-height: 118px;
    display: flex;
    flex-direction: column;
    gap: 0.32rem;
    transition: background 0.14s ease, border-color 0.14s ease;
}
[class*="st-key-tool_card_"]:hover .q-home-card,
[class*="st-key-league_card_"]:hover .q-home-card {
    background: #171A21;
    border-color: rgba(255, 255, 255, 0.28);
}
.q-home-card-ico {
    width: 34px;
    height: 34px;
    border-radius: 10px;
    background: #171A21;
    border: 1px solid rgba(255, 255, 255, 0.12);
    color: #FFFFFF;
    display: flex;
    align-items: center;
    justify-content: center;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.84rem;
    font-weight: 800;
}
.q-home-card-title {
    font-size: 0.96rem;
    font-weight: 700;
    color: #FFFFFF;
}
.q-home-card-sub {
    font-size: 0.74rem;
    color: #8B92A0;
    line-height: 1.32;
}
.q-home-league-card {
    border-left: 4px solid #3B82F6;
}
.q-home-league-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.q-home-league-team {
    font-size: 1.02rem;
    font-weight: 800;
    color: #FFFFFF;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.q-home-league-name {
    font-size: 0.78rem;
    color: #8B92A0;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.q-home-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.62rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    color: #D1D5DB;
    background: #171A21;
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 999px;
    padding: 0.12rem 0.48rem;
}
.q-home-badge-active {
    color: #86EFAC;
    border-color: rgba(34, 197, 94, 0.40);
}

/* Pulsanti "ghost" (Mostra tutte, ← Home, ← Torna indietro, ← Le mie squadre) */
.st-key-home_show_all_btn .stButton > button,
.st-key-home_tool_back_btn .stButton > button,
.st-key-settings_back_btn .stButton > button,
.st-key-rose_back_to_hub_btn .stButton > button,
.st-key-rose_builder_back_btn .stButton > button {
    background: transparent !important;
    border: 1px solid transparent !important;
    color: #D1D5DB !important;
    box-shadow: none !important;
}
.st-key-home_show_all_btn .stButton > button:hover,
.st-key-home_tool_back_btn .stButton > button:hover,
.st-key-settings_back_btn .stButton > button:hover,
.st-key-rose_back_to_hub_btn .stButton > button:hover,
.st-key-rose_builder_back_btn .stButton > button:hover {
    color: #FFFFFF !important;
    background: rgba(255, 255, 255, 0.05) !important;
    border-color: rgba(255, 255, 255, 0.12) !important;
}

/* ============ v5.0 Fase 2 — Tab Rose: Hub, Moduli, Panchina, Elenco ============ */
.q-classic-pill-blue {
    display: inline-flex;
    align-items: center;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.62rem;
    font-weight: 700;
    letter-spacing: 0.07em;
    color: #38BDF8;
    background: rgba(56, 189, 248, 0.14);
    border: 1px solid rgba(56, 189, 248, 0.34);
    border-radius: 999px;
    padding: 0.14rem 0.56rem;
    text-transform: uppercase;
}
.q-shield-badge {
    width: 58px;
    height: 58px;
    border-radius: 16px;
    background: #171A21;
    border: 1px solid rgba(255, 255, 255, 0.12);
    display: flex;
    align-items: center;
    justify-content: center;
    margin: 0.25rem auto 0.55rem auto;
}
.q-shield-badge-sm {
    width: 46px;
    height: 46px;
    border-radius: 14px;
    margin: 0.18rem auto 0.45rem auto;
}
.q-my-teams-hero-wrap {
    max-width: 600px;
    margin: 0.55rem auto 1.05rem auto;
    position: relative;
    padding-top: 14px;
}
.q-my-teams-star {
    position: absolute;
    top: 2px;
    left: 50%;
    transform: translateX(-50%);
    width: 28px;
    height: 28px;
    border-radius: 999px;
    background: #111318;
    border: 1.5px solid #D99B26;
    color: #FBBF24;
    font-size: 0.90rem;
    display: flex;
    align-items: center;
    justify-content: center;
    z-index: 3;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.65);
    pointer-events: none;
}
.q-my-teams-hero {
    background: linear-gradient(180deg, #161922 0%, #0F1115 100%);
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 18px;
    padding: 1.35rem 1.25rem 1.20rem 1.25rem;
    text-align: center;
    position: relative;
    transition: background 0.14s ease, border-color 0.14s ease;
}
.q-my-teams-hero-top {
    position: absolute;
    top: 14px;
    left: 16px;
}
.q-my-teams-hero-team {
    font-size: 1.42rem;
    font-weight: 800;
    color: #FFFFFF;
    letter-spacing: -0.02em;
    line-height: 1.2;
}
.q-my-teams-hero-league {
    font-size: 0.84rem;
    color: #8B92A0;
    margin-top: 0.18rem;
}
.q-my-teams-hero-meta {
    margin-top: 0.55rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.70rem;
    color: #9CA3AF;
}
.q-my-team-tile {
    background: #111318;
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 16px;
    padding: 1.05rem 0.95rem;
    min-height: 176px;
    height: 100%;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    position: relative;
    transition: background 0.14s ease, border-color 0.14s ease;
}
.q-my-team-tile-top {
    position: absolute;
    top: 12px;
    left: 12px;
}
.q-my-team-tile-add {
    border: 1px dashed rgba(255, 255, 255, 0.22);
    background: #0B0D11;
}
.q-my-team-tile-plus {
    width: 46px;
    height: 46px;
    border-radius: 14px;
    background: #171A21;
    border: 1px solid rgba(255, 255, 255, 0.14);
    color: #FFFFFF;
    font-size: 1.55rem;
    font-weight: 500;
    line-height: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    margin: 0 auto 0.55rem auto;
}
.q-my-team-tile-team {
    font-size: 1.06rem;
    font-weight: 800;
    color: #FFFFFF;
    line-height: 1.22;
}
.q-my-team-tile-league {
    font-size: 0.76rem;
    color: #8B92A0;
    margin-top: 0.18rem;
}

/* Full-card invisible overlay buttons for Hub & Module Selector */
[class*="st-key-rose_hero_"] {
    position: relative;
    max-width: 600px;
    margin: 0.55rem auto 1.05rem auto;
    padding-top: 14px;
}
[class*="st-key-rose_tile_"],
[class*="st-key-mod_card_"] {
    position: relative;
}
[class*="st-key-rose_hero_"] [data-testid="stElementContainer"]:has(button),
[class*="st-key-rose_tile_"] [data-testid="stElementContainer"]:has(button),
[class*="st-key-mod_card_"] [data-testid="stElementContainer"]:has(button) {
    position: absolute;
    inset: 0;
    width: 100% !important;
    height: 100% !important;
    z-index: 2;
}
[class*="st-key-rose_hero_"] [data-testid="stButton"],
[class*="st-key-rose_tile_"] [data-testid="stButton"],
[class*="st-key-mod_card_"] [data-testid="stButton"] {
    width: 100% !important;
    height: 100% !important;
}
[class*="st-key-rose_hero_"] button,
[class*="st-key-rose_tile_"] button,
[class*="st-key-mod_card_"] button {
    width: 100% !important;
    height: 100% !important;
    min-height: 100% !important;
    opacity: 0 !important;
    cursor: pointer;
}
[class*="st-key-rose_hero_"]:hover .q-my-teams-hero,
[class*="st-key-rose_tile_"]:hover .q-my-team-tile,
[class*="st-key-mod_card_"]:hover .q-module-card {
    background: #171A21;
    border-color: rgba(255, 255, 255, 0.30);
}

/* Team Detail Header */
.q-team-detail-hdr {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    flex-wrap: wrap;
    padding: 0.12rem 0;
}
.q-team-detail-name {
    font-size: 1.32rem;
    font-weight: 800;
    color: #FFFFFF;
    letter-spacing: -0.02em;
    line-height: 1.15;
}
.q-team-detail-meta {
    font-size: 0.78rem;
    color: #8B92A0;
}

/* Module Selector Cards */
.q-module-card {
    background: #111318;
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 14px;
    padding: 0.68rem 0.45rem 0.62rem 0.45rem;
    min-height: 122px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 0.30rem;
    text-align: center;
    position: relative;
    transition: background 0.14s ease, border-color 0.14s ease;
}
.q-module-card-rec {
    border-color: #22C55E;
    background: linear-gradient(180deg, rgba(34, 197, 94, 0.09) 0%, #111318 72%);
}
.q-module-card-selected {
    background: #171A21;
    box-shadow: 0 0 0 1px rgba(255, 255, 255, 0.35);
}
.q-module-card-rec.q-module-card-selected {
    box-shadow: 0 0 0 1px #22C55E;
}
.q-module-rec-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.56rem;
    font-weight: 800;
    letter-spacing: 0.08em;
    color: #22C55E;
    background: rgba(34, 197, 94, 0.14);
    border: 1px solid rgba(34, 197, 94, 0.45);
    border-radius: 999px;
    padding: 0.06rem 0.40rem;
    line-height: 1.2;
}
.q-module-dots {
    display: flex;
    flex-direction: column;
    gap: 3px;
    align-items: center;
    justify-content: center;
    min-height: 36px;
}
.q-module-dot-row {
    display: flex;
    gap: 4px;
    justify-content: center;
}
.q-module-dot {
    width: 6px;
    height: 6px;
    border-radius: 999px;
}
.q-module-num {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.04rem;
    font-weight: 800;
    color: #FFFFFF;
    line-height: 1.1;
}
.q-module-pts {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.67rem;
    color: #8B92A0;
    line-height: 1.1;
}

/* Bench Grid (4 columns) */
.q-bench-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.55rem;
    margin: 0.45rem 0 0.85rem 0;
}
@media (max-width: 760px) {
    .q-bench-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}
.q-bench-card {
    background: #111318;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
    padding: 0.62rem 0.70rem;
    display: flex;
    flex-direction: column;
    gap: 0.24rem;
    min-width: 0;
}
.q-bench-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.4rem;
}
.q-bench-role {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.62rem;
    font-weight: 800;
    border-radius: 999px;
    padding: 0.06rem 0.40rem;
    color: #050608;
    line-height: 1.3;
}
.q-bench-order {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.62rem;
    color: #6B7280;
}
.q-bench-name {
    font-size: 0.84rem;
    font-weight: 700;
    color: #FFFFFF;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.q-bench-metrics {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    color: #9CA3AF;
    margin-top: 0.08rem;
}
.q-bench-fva {
    color: #FFFFFF;
    font-weight: 700;
}

/* Elenco 2-Box Row (FVA / XTIT) */
.q-elenco-row {
    display: grid;
    grid-template-columns: minmax(0, 1fr) 72px 72px;
    align-items: center;
    gap: 0.55rem;
    background: #111318;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-left-width: 4px;
    border-left-style: solid;
    border-radius: 12px;
    padding: 0.54rem 0.72rem;
    min-width: 0;
    overflow: hidden;
}

/* Primary Blue CTA (Gestisci giocatori) */
.st-key-rose_manage_players_btn .stButton > button,
.q-primary-blue-btn .stButton > button {
    background: #0284C7 !important;
    border: 1px solid #0EA5E9 !important;
    color: #FFFFFF !important;
    font-weight: 700 !important;
    border-radius: 12px !important;
    min-height: 46px !important;
    box-shadow: none !important;
}
.st-key-rose_manage_players_btn .stButton > button:hover,
.q-primary-blue-btn .stButton > button:hover {
    background: #0EA5E9 !important;
    border-color: #38BDF8 !important;
    opacity: 1 !important;
}

/* ============ v5.0 Fase 3 — Update Checker, Bivio Lega, Asta Live ============ */
.q-update-banner {
    background: linear-gradient(90deg, rgba(217, 155, 38, 0.14) 0%, rgba(17, 19, 24, 0.96) 65%);
    border: 1px solid rgba(217, 155, 38, 0.42);
    border-left: 4px solid #D99B26;
    border-radius: 12px;
    padding: 0.68rem 0.92rem;
    margin: 0.15rem 0 0.72rem 0;
}
.q-update-banner-title {
    font-size: 0.84rem;
    font-weight: 700;
    color: #FDE68A;
    margin-bottom: 0.14rem;
}
.q-update-banner-msg {
    font-size: 0.78rem;
    color: #E5E7EB;
    margin: 0;
}
.q-bivio-card {
    background: #111318;
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 16px;
    padding: 1.05rem 1.05rem 0.90rem 1.05rem;
    min-height: 118px;
    margin-bottom: 0.45rem;
}
.q-bivio-card-title {
    font-size: 1.02rem;
    font-weight: 800;
    color: #FFFFFF;
    margin-bottom: 0.28rem;
}
.q-bivio-card-sub {
    font-size: 0.80rem;
    color: #8B92A0;
    line-height: 1.40;
    margin: 0;
}
.q-saved-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.34rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    font-weight: 700;
    color: #86EFAC;
    background: rgba(34, 197, 94, 0.12);
    border: 1px solid rgba(34, 197, 94, 0.38);
    border-radius: 999px;
    padding: 0.20rem 0.64rem;
    white-space: nowrap;
}
.q-saved-pill-demo {
    color: #FDE68A;
    background: rgba(217, 155, 38, 0.12);
    border-color: rgba(217, 155, 38, 0.40);
}
.q-auction-analyzer {
    background: linear-gradient(180deg, #151821 0%, #0E1015 100%);
    border: 1px solid rgba(255, 255, 255, 0.11);
    border-radius: 16px;
    padding: 0.95rem 1.12rem;
    margin: 0.45rem 0 0.72rem 0;
}
.q-analyzer-head {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.55rem;
    margin-bottom: 0.72rem;
}
.q-analyzer-player {
    font-size: 1.12rem;
    font-weight: 800;
    color: #FFFFFF;
}
.q-analyzer-sub {
    font-size: 0.76rem;
    color: #8B92A0;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.q-analyzer-metrics {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.60rem;
    margin-bottom: 0.62rem;
}
.q-analyzer-box {
    background: #0A0C10;
    border: 1px solid #1E222A;
    border-radius: 12px;
    padding: 0.62rem 0.50rem;
    text-align: center;
}
.q-analyzer-box-main {
    border-width: 1.5px;
}
.q-analyzer-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.42rem;
    font-weight: 800;
    color: #FFFFFF;
    line-height: 1.12;
}
.q-analyzer-val-big {
    font-size: 1.72rem;
}
.q-analyzer-lbl {
    font-size: 0.66rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #8B92A0;
    margin-top: 0.18rem;
}
.q-analyzer-reasons {
    display: flex;
    flex-wrap: wrap;
    gap: 0.36rem;
}
.q-analyzer-chip {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    color: #D1D5DB;
    background: #171A21;
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 999px;
    padding: 0.14rem 0.54rem;
}
.q-sem-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    font-weight: 800;
    letter-spacing: 0.07em;
    border-radius: 999px;
    padding: 0.22rem 0.66rem;
    border: 1px solid transparent;
    white-space: nowrap;
}
.q-sem-emerald { color: #86EFAC; background: rgba(34, 197, 94, 0.14); border-color: rgba(34, 197, 94, 0.48); }
.q-sem-cyan { color: #93C5FD; background: rgba(59, 130, 246, 0.14); border-color: rgba(59, 130, 246, 0.48); }
.q-sem-amber { color: #FDE68A; background: rgba(217, 155, 38, 0.16); border-color: rgba(217, 155, 38, 0.48); }
.q-sem-rose { color: #FCA5A5; background: rgba(239, 68, 68, 0.15); border-color: rgba(239, 68, 68, 0.48); }

/* ============ v5.0 Fase 4 — Tab Scout OLED, Filtra, Indicatori Card ============ */
.q-scout-hdr-meta {
    display: flex;
    align-items: center;
    gap: 0.46rem;
    margin-top: -0.45rem;
    margin-bottom: 0.35rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.69rem;
    color: #8B92A0;
    flex-wrap: wrap;
}
.st-key-scout_settings_btn .stButton > button {
    width: 40px;
    height: 40px;
    min-height: 40px;
    padding: 0;
    border-radius: 999px !important;
    background: #111318 !important;
    border: 1px solid rgba(255, 255, 255, 0.14) !important;
    color: #FFFFFF !important;
    font-size: 1.05rem;
}
.st-key-scout_open_infermeria_btn .stButton > button,
.st-key-scout_open_advisor_btn .stButton > button,
.st-key-scout_back_from_utility_btn .stButton > button {
    border-radius: 999px !important;
    min-height: 36px !important;
    padding: 0.22rem 0.72rem !important;
    font-size: 0.76rem !important;
    background: #111318 !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    color: #D1D5DB !important;
}
.st-key-scout_open_infermeria_btn .stButton > button:hover,
.st-key-scout_open_advisor_btn .stButton > button:hover,
.st-key-scout_back_from_utility_btn .stButton > button:hover {
    background: #171A21 !important;
    border-color: rgba(255, 255, 255, 0.28) !important;
    color: #FFFFFF !important;
}

/* Toggle ruolo colorati */
.st-key-scout_role_btn_P .stButton > button[kind="primary"] {
    background: rgba(217, 155, 38, 0.22) !important;
    border: 1.5px solid #D99B26 !important;
    color: #FDE68A !important;
}
.st-key-scout_role_btn_D .stButton > button[kind="primary"] {
    background: rgba(34, 197, 94, 0.22) !important;
    border: 1.5px solid #22C55E !important;
    color: #86EFAC !important;
}
.st-key-scout_role_btn_C .stButton > button[kind="primary"] {
    background: rgba(59, 130, 246, 0.22) !important;
    border: 1.5px solid #3B82F6 !important;
    color: #93C5FD !important;
}
.st-key-scout_role_btn_A .stButton > button[kind="primary"] {
    background: rgba(239, 68, 68, 0.22) !important;
    border: 1.5px solid #EF4444 !important;
    color: #FCA5A5 !important;
}
.st-key-scout_role_btn_P .stButton > button:not([kind="primary"]) {
    border-bottom: 2px solid #D99B2688 !important;
}
.st-key-scout_role_btn_D .stButton > button:not([kind="primary"]) {
    border-bottom: 2px solid #22C55E88 !important;
}
.st-key-scout_role_btn_C .stButton > button:not([kind="primary"]) {
    border-bottom: 2px solid #3B82F688 !important;
}
.st-key-scout_role_btn_A .stButton > button:not([kind="primary"]) {
    border-bottom: 2px solid #EF444488 !important;
}

/* Badge Slot e slot indicatore vuoto '+' */
.q-scout-slot-badge {
    display: inline-flex;
    align-items: center;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.60rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    color: #D1D5DB;
    background: #1B1F27;
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 5px;
    padding: 0.05rem 0.34rem;
    margin-left: 0.32rem;
    vertical-align: middle;
}
.q-scout-stat-empty {
    border: 1px dashed rgba(255, 255, 255, 0.20) !important;
    background: #0D0F14 !important;
}
.q-scout-stat-empty .q-scout-stat-val {
    color: #6B7280 !important;
    font-size: 0.96rem !important;
}
.q-scout-stat-empty .q-scout-stat-lbl {
    color: #525866 !important;
}

/* Tema dark OLED per st.pills */
[data-testid="stPills"] button,
[data-testid="stButtonGroup"] button[kind="pills"] {
    background: #111318 !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    color: #D1D5DB !important;
    border-radius: 999px !important;
    font-size: 0.76rem !important;
    font-weight: 600 !important;
}
[data-testid="stPills"] button:hover,
[data-testid="stButtonGroup"] button[kind="pills"]:hover {
    background: #171A21 !important;
    border-color: rgba(255, 255, 255, 0.28) !important;
    color: #FFFFFF !important;
}
[data-testid="stPills"] button[kind="pillsActive"],
[data-testid="stButtonGroup"] button[kind="pillsActive"],
[data-testid="stPills"] button[aria-pressed="true"] {
    background: rgba(56, 189, 248, 0.20) !important;
    border: 1px solid #38BDF8 !important;
    color: #FFFFFF !important;
}

/* Drawer Filtra e Aggiungi indicatore */
.q-scout-drawer {
    background: #0C0E13;
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 16px;
    padding: 0.95rem 1.05rem;
    margin: 0.35rem 0 0.85rem 0;
}
.q-scout-drawer-title {
    font-size: 1.04rem;
    font-weight: 800;
    color: #FFFFFF;
    margin-bottom: 0.16rem;
}
.q-scout-drawer-sub {
    font-size: 0.78rem;
    color: #8B92A0;
    margin-bottom: 0.60rem;
}
.q-scout-filter-lbl {
    font-size: 0.70rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #8B92A0;
    margin: 0.58rem 0 0.28rem 0;
}
.q-ind-cat-title {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #9CA3AF;
    margin: 0.72rem 0 0.36rem 0;
}
.q-ind-card {
    background: #111318;
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 13px;
    padding: 0.68rem 0.78rem;
    min-height: 92px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 0.26rem;
    transition: background 0.14s ease, border-color 0.14s ease;
}
.q-ind-card-active {
    border: 1.5px solid #22C55E !important;
    background: linear-gradient(180deg, rgba(34, 197, 94, 0.12) 0%, #111318 78%) !important;
}
.q-ind-top {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 0.45rem;
}
.q-ind-code {
    font-size: 0.90rem;
    font-weight: 800;
    color: #FFFFFF;
}
.q-ind-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.88rem;
    font-weight: 700;
    color: #38BDF8;
}
.q-ind-card-active .q-ind-val {
    color: #86EFAC;
}
.q-ind-desc {
    font-size: 0.72rem;
    color: #8B92A0;
    line-height: 1.32;
}
.q-ind-slot-tag {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.58rem;
    font-weight: 800;
    color: #050608;
    background: #22C55E;
    border-radius: 999px;
    padding: 0.05rem 0.36rem;
}
[class*="st-key-ind_card_"] {
    position: relative;
    margin-bottom: 0.42rem;
}
[class*="st-key-ind_card_"] [data-testid="stElementContainer"]:has(button) {
    position: absolute;
    inset: 0;
    width: 100% !important;
    height: 100% !important;
    z-index: 2;
}
[class*="st-key-ind_card_"] [data-testid="stButton"] {
    width: 100% !important;
    height: 100% !important;
}
[class*="st-key-ind_card_"] button {
    width: 100% !important;
    height: 100% !important;
    min-height: 100% !important;
    opacity: 0 !important;
    cursor: pointer;
}
[class*="st-key-ind_card_"]:hover .q-ind-card {
    background: #171A21;
    border-color: rgba(255, 255, 255, 0.28);
}

/* Primary Blue CTA per Filtra / Aggiungi indicatore */
.st-key-scout_filters_apply_btn .stButton > button,
.st-key-scout_indicators_apply_btn .stButton > button {
    background: #0284C7 !important;
    border: 1px solid #0EA5E9 !important;
    color: #FFFFFF !important;
    font-weight: 700 !important;
    border-radius: 12px !important;
    min-height: 44px !important;
    box-shadow: none !important;
}
.st-key-scout_filters_apply_btn .stButton > button:hover,
.st-key-scout_indicators_apply_btn .stButton > button:hover {
    background: #0EA5E9 !important;
    border-color: #38BDF8 !important;
    opacity: 1 !important;
}

/* Griglia compatta bottoni filtro squadra */
[class*="st-key-scout_flt_team_"] .stButton > button[kind="primary"] {
    background: rgba(56, 189, 248, 0.20) !important;
    border: 1px solid #38BDF8 !important;
    color: #FFFFFF !important;
}

/* ============ v5.0 Fase 5 — Tab Ricerca OLED ============ */
.q-search-header-row {
    display: flex;
    align-items: baseline;
    gap: 0.62rem;
    flex-wrap: wrap;
}
.q-search-title {
    font-size: 1.48rem;
    font-weight: 800;
    color: #FFFFFF;
    letter-spacing: -0.025em;
    line-height: 1.15;
}
.q-search-divider {
    color: rgba(255, 255, 255, 0.22);
    font-weight: 400;
    font-size: 1.05rem;
}
.q-search-updated {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    color: #8B92A0;
}
.q-search-badge-row {
    margin-top: 0.28rem;
    margin-bottom: 0.55rem;
}
.st-key-search_settings_btn .stButton > button {
    width: 44px;
    height: 44px;
    min-height: 44px;
    padding: 0;
    border-radius: 999px !important;
    background: #111318 !important;
    border: 1px solid rgba(255, 255, 255, 0.14) !important;
    color: #FFFFFF !important;
    font-size: 1.10rem;
    float: right;
}
.st-key-search_settings_btn .stButton > button:hover {
    background: #171A21 !important;
    border-color: rgba(255, 255, 255, 0.28) !important;
}
.st-key-search_bar_wrap div[data-baseweb="input"] > div {
    background-color: #111318 !important;
    border: 1px solid rgba(255, 255, 255, 0.13) !important;
    border-radius: 14px !important;
    min-height: 48px !important;
    padding-left: 2.35rem !important;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='18' height='18' viewBox='0 0 24 24' fill='none' stroke='%238B92A0' stroke-width='2.1' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='11' cy='11' r='8'/%3E%3Cpath d='m21 21-4.3-4.3'/%3E%3C/svg%3E") !important;
    background-repeat: no-repeat !important;
    background-position: 0.85rem center !important;
    transition: border-color 0.14s ease !important;
}
.st-key-search_bar_wrap div[data-baseweb="input"] > div:focus-within {
    border-color: rgba(56, 189, 248, 0.65) !important;
    box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.35) !important;
}
.st-key-search_bar_wrap input {
    background: transparent !important;
    font-size: 0.94rem !important;
    color: #FFFFFF !important;
}
.q-search-empty-card {
    background: linear-gradient(180deg, #13161E 0%, #0C0E13 100%);
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 18px;
    padding: 2.55rem 1.80rem;
    margin: 0.85rem 0 1.05rem 0;
    text-align: center;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 0.58rem;
}
.q-search-empty-icon {
    width: 48px;
    height: 48px;
    border-radius: 14px;
    background: #171A21;
    border: 1px solid rgba(255, 255, 255, 0.12);
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 0.20rem;
}
.q-search-empty-title {
    font-size: 1.24rem;
    font-weight: 800;
    color: #FFFFFF;
    letter-spacing: -0.02em;
    line-height: 1.25;
}
.q-search-empty-sub {
    font-size: 0.86rem;
    color: #8B92A0;
    line-height: 1.48;
    max-width: 560px;
    margin: 0;
}
.q-search-sec-head {
    display: flex;
    align-items: center;
    gap: 0.50rem;
    margin: 0.95rem 0 0.45rem 0;
}
.q-search-sec-title {
    font-size: 0.76rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #D1D5DB;
}
.q-search-count-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.66rem;
    font-weight: 700;
    color: #38BDF8;
    background: rgba(56, 189, 248, 0.14);
    border: 1px solid rgba(56, 189, 248, 0.34);
    border-radius: 999px;
    padding: 0.08rem 0.48rem;
}
.st-key-search_open_profile_btn .stButton > button {
    background: #0284C7 !important;
    border: 1px solid #0EA5E9 !important;
    color: #FFFFFF !important;
    font-weight: 700 !important;
    border-radius: 10px !important;
}
.st-key-search_open_profile_btn .stButton > button:hover {
    background: #0EA5E9 !important;
    border-color: #38BDF8 !important;
    opacity: 1 !important;
}
.st-key-search_back_to_results_btn .stButton > button {
    background: transparent !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    color: #D1D5DB !important;
    border-radius: 999px !important;
}
.st-key-search_back_to_results_btn .stButton > button:hover {
    background: rgba(255, 255, 255, 0.06) !important;
    color: #FFFFFF !important;
}
.q-search-entity-card {
    background: #111318;
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 12px;
    padding: 0.62rem 0.80rem;
    margin-bottom: 0.32rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.50rem;
}
.q-search-entity-main {
    min-width: 0;
}
.q-search-entity-name {
    font-size: 0.88rem;
    font-weight: 700;
    color: #FFFFFF;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.q-search-entity-sub {
    font-size: 0.72rem;
    color: #8B92A0;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}
.q-search-entity-fia {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    font-weight: 700;
    background: #171A21;
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 8px;
    padding: 0.18rem 0.48rem;
    white-space: nowrap;
}

/* ============ v5.1 Fase 1 — Hub Momentum & Occasioni OLED ============ */
.q-momentum-home-card {
    background: linear-gradient(90deg, rgba(249, 115, 22, 0.10) 0%, rgba(17, 19, 24, 0.96) 45%, rgba(34, 197, 94, 0.08) 100%);
    border: 1px solid rgba(255, 255, 255, 0.11);
    border-left: 4px solid #F97316;
    border-radius: 16px;
    padding: 0.82rem 1.05rem;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.65rem;
}
.q-momentum-home-title {
    font-size: 0.98rem;
    font-weight: 800;
    color: #FFFFFF;
    letter-spacing: -0.015em;
}
.q-momentum-home-sub {
    font-size: 0.74rem;
    color: #8B92A0;
    margin-top: 0.12rem;
}
.q-momentum-home-badges {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.42rem;
}
.q-momentum-badge-hot {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.70rem;
    font-weight: 700;
    color: #FDBA74;
    background: rgba(249, 115, 22, 0.14);
    border: 1px solid rgba(249, 115, 22, 0.40);
    border-radius: 999px;
    padding: 0.18rem 0.60rem;
    white-space: nowrap;
}
.q-momentum-badge-buy {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.70rem;
    font-weight: 700;
    color: #86EFAC;
    background: rgba(34, 197, 94, 0.14);
    border: 1px solid rgba(34, 197, 94, 0.40);
    border-radius: 999px;
    padding: 0.18rem 0.60rem;
    white-space: nowrap;
}
.st-key-home_open_momentum_btn .stButton > button {
    border-radius: 12px !important;
    min-height: 46px !important;
    background: #171A21 !important;
    border: 1px solid rgba(255, 255, 255, 0.18) !important;
    color: #FFFFFF !important;
    font-weight: 700 !important;
    white-space: nowrap !important;
}
.st-key-home_open_momentum_btn .stButton > button:hover {
    background: #1F242E !important;
    border-color: rgba(249, 115, 22, 0.60) !important;
}
.st-key-scout_open_momentum_btn .stButton > button {
    border-radius: 999px !important;
    min-height: 36px !important;
    padding: 0.22rem 0.68rem !important;
    font-size: 0.76rem !important;
    background: rgba(249, 115, 22, 0.12) !important;
    border: 1px solid rgba(249, 115, 22, 0.36) !important;
    color: #FDBA74 !important;
    white-space: nowrap !important;
}
.st-key-scout_open_momentum_btn .stButton > button:hover {
    background: rgba(249, 115, 22, 0.22) !important;
    border-color: rgba(249, 115, 22, 0.62) !important;
    color: #FFFFFF !important;
}
.q-own-pill {
    display: inline-flex;
    align-items: center;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.58rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    border-radius: 999px;
    padding: 0.06rem 0.40rem;
    margin-left: 0.36rem;
    vertical-align: middle;
    text-transform: uppercase;
    white-space: nowrap;
}
.q-own-pill-my {
    color: #38BDF8;
    background: rgba(56, 189, 248, 0.15);
    border: 1px solid rgba(56, 189, 248, 0.38);
}
.q-own-pill-fa {
    color: #86EFAC;
    background: rgba(34, 197, 94, 0.14);
    border: 1px solid rgba(34, 197, 94, 0.38);
}
.q-own-pill-opp {
    color: #9CA3AF;
    background: #1B1F27;
    border: 1px solid rgba(255, 255, 255, 0.10);
}
.q-val-emerald { color: #86EFAC !important; }
.q-val-rose { color: #FCA5A5 !important; }
.q-val-amber { color: #FCD34D !important; }
.q-val-muted { color: #9CA3AF !important; }
.st-key-momentum_back_btn .stButton > button,
.st-key-momentum_back_from_profile_btn .stButton > button {
    background: transparent !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    color: #D1D5DB !important;
    border-radius: 999px !important;
    white-space: nowrap !important;
}
.st-key-momentum_back_btn .stButton > button:hover,
.st-key-momentum_back_from_profile_btn .stButton > button:hover {
    background: rgba(255, 255, 255, 0.06) !important;
    color: #FFFFFF !important;
}
.st-key-momentum_settings_btn .stButton > button {
    width: 42px;
    height: 42px;
    min-height: 42px;
    padding: 0;
    border-radius: 999px !important;
    background: #111318 !important;
    border: 1px solid rgba(255, 255, 255, 0.14) !important;
    color: #FFFFFF !important;
    font-size: 1.08rem;
    float: right;
}
.st-key-momentum_open_profile_btn .stButton > button {
    background: #0284C7 !important;
    border: 1px solid #0EA5E9 !important;
    color: #FFFFFF !important;
    font-weight: 700 !important;
    border-radius: 10px !important;
}
.st-key-momentum_open_profile_btn .stButton > button:hover {
    background: #0EA5E9 !important;
    border-color: #38BDF8 !important;
    opacity: 1 !important;
}

/* ============ v5.1 Fase 2 — Calendario FDR & Griglia Portieri OLED ============ */
.q-fdr-summary-card {
    background: #111318;
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 14px;
    padding: 0.78rem 0.92rem;
    margin-bottom: 0.65rem;
}
.q-fdr-summary-easy { border-left: 4px solid #22C55E; }
.q-fdr-summary-hard { border-left: 4px solid #EF4444; }
.q-fdr-summary-title {
    font-size: 0.74rem;
    font-weight: 800;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: #D1D5DB;
    margin-bottom: 0.42rem;
}
.q-fdr-summary-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.20rem 0;
    border-bottom: 1px solid rgba(255, 255, 255, 0.05);
    font-size: 0.80rem;
}
.q-fdr-summary-row:last-child { border-bottom: none; }
.q-fdr-summary-team { color: #FFFFFF; font-weight: 600; }
.q-fdr-summary-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.76rem;
    font-weight: 700;
}
.q-fdr-scroll-wrap {
    width: 100%;
    overflow-x: auto;
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 14px;
    background: #0B0D11;
    margin: 0.35rem 0 0.55rem 0;
}
.q-fdr-table {
    width: 100%;
    border-collapse: separate;
    border-spacing: 4px;
    font-size: 0.74rem;
    min-width: 640px;
}
.q-fdr-table th {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    font-weight: 700;
    color: #8B92A0;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    padding: 0.46rem 0.38rem;
    text-align: center;
    white-space: nowrap;
}
.q-fdr-table th.q-fdr-col-team,
.q-fdr-table td.q-fdr-col-team {
    text-align: left;
    position: sticky;
    left: 0;
    background: #0B0D11;
    z-index: 2;
    padding-left: 0.65rem;
    padding-right: 0.55rem;
    min-width: 120px;
    white-space: nowrap;
}
.q-fdr-table td.q-fdr-col-team {
    font-weight: 700;
    color: #FFFFFF;
}
.q-fdr-col-avg {
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
    text-align: center;
    color: #E5E7EB;
    min-width: 52px;
}
.q-fdr-cell {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.69rem;
    font-weight: 700;
    text-align: center;
    border-radius: 8px;
    padding: 0.40rem 0.34rem;
    white-space: nowrap;
    min-width: 68px;
}
.q-fdr-1 { background: rgba(34, 197, 94, 0.30); color: #DCFCE7; border: 1px solid rgba(34, 197, 94, 0.52); }
.q-fdr-2 { background: rgba(22, 163, 74, 0.18); color: #BBF7D0; border: 1px solid rgba(34, 197, 94, 0.28); }
.q-fdr-3 { background: rgba(148, 163, 184, 0.14); color: #E5E7EB; border: 1px solid rgba(255, 255, 255, 0.12); }
.q-fdr-4 { background: rgba(234, 88, 12, 0.22); color: #FED7AA; border: 1px solid rgba(249, 115, 22, 0.42); }
.q-fdr-5 { background: rgba(220, 38, 38, 0.28); color: #FECACA; border: 1px solid rgba(239, 68, 68, 0.52); }
.q-fdr-legend {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.45rem;
    margin: 0.22rem 0 0.55rem 0;
    font-size: 0.70rem;
    color: #8B92A0;
}
.q-fdr-legend-item {
    display: inline-flex;
    align-items: center;
    gap: 0.28rem;
}
.q-fdr-swatch {
    display: inline-block;
    width: 12px;
    height: 12px;
    border-radius: 4px;
}
.q-gk-card {
    background: #111318;
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 14px;
    padding: 0.80rem 0.94rem;
    margin-bottom: 0.52rem;
}
.q-gk-card-hero {
    background: linear-gradient(180deg, #161A24 0%, #0F1115 100%);
    border: 1px solid rgba(217, 155, 38, 0.36);
    border-left: 4px solid #D99B26;
}
.q-gk-head {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.50rem;
    margin-bottom: 0.40rem;
}
.q-gk-teams {
    font-size: 0.96rem;
    font-weight: 800;
    color: #FFFFFF;
}
.q-gk-score-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    font-weight: 800;
    padding: 0.16rem 0.56rem;
    border-radius: 999px;
    color: #86EFAC;
    background: rgba(34, 197, 94, 0.14);
    border: 1px solid rgba(34, 197, 94, 0.42);
}
.q-gk-bar {
    height: 5px;
    border-radius: 999px;
    background: #1E222A;
    overflow: hidden;
    margin-bottom: 0.48rem;
}
.q-gk-bar-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #22C55E 0%, #38BDF8 100%);
}
.q-gk-metrics {
    display: flex;
    flex-wrap: wrap;
    gap: 0.85rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: #9CA3AF;
    margin-bottom: 0.46rem;
}
.q-gk-metrics strong { color: #FFFFFF; }
.q-gk-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 0.30rem;
}
.q-gk-chip {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.62rem;
    font-weight: 700;
    border-radius: 6px;
    padding: 0.18rem 0.38rem;
    white-space: nowrap;
}
[class*="st-key-lineup_open_calendar_btn_"] .stButton > button {
    background: transparent !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    color: #D1D5DB !important;
    border-radius: 999px !important;
    font-size: 0.76rem !important;
    min-height: 36px !important;
    white-space: nowrap !important;
}
[class*="st-key-lineup_open_calendar_btn_"] .stButton > button:hover {
    background: rgba(255, 255, 255, 0.06) !important;
    border-color: rgba(255, 255, 255, 0.28) !important;
    color: #FFFFFF !important;
}

/* ============ v5.1 Fase 3 — Sync Probabili & Condividi PNG ============ */
.q-sync-banner {
    background: rgba(217, 155, 38, 0.14);
    border: 1px solid rgba(217, 155, 38, 0.45);
    border-left: 4px solid #D99B26;
    border-radius: 12px;
    padding: 0.56rem 0.88rem;
    margin: 0.35rem 0 0.60rem 0;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.45rem;
    font-size: 0.80rem;
    color: #FDE68A;
}
.q-sync-banner-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: #E5E7EB;
}
[class*="st-key-lineup_sync_probabili_btn_"] .stButton > button {
    background: #111318 !important;
    border: 1px solid rgba(56, 189, 248, 0.38) !important;
    color: #7DD3FC !important;
    border-radius: 999px !important;
    font-size: 0.76rem !important;
    min-height: 36px !important;
    white-space: nowrap !important;
}
[class*="st-key-lineup_sync_probabili_btn_"] .stButton > button:hover {
    background: rgba(56, 189, 248, 0.16) !important;
    color: #FFFFFF !important;
}
[class*="st-key-lineup_share_png_btn_"] .stDownloadButton > button,
.st-key-compare_share_png_btn .stDownloadButton > button {
    background: #0284C7 !important;
    border: 1px solid #0EA5E9 !important;
    color: #FFFFFF !important;
    border-radius: 999px !important;
    font-size: 0.76rem !important;
    font-weight: 700 !important;
    min-height: 36px !important;
    white-space: nowrap !important;
}
[class*="st-key-lineup_share_png_btn_"] .stDownloadButton > button:hover,
.st-key-compare_share_png_btn .stDownloadButton > button:hover {
    background: #0EA5E9 !important;
    border-color: #38BDF8 !important;
}

/* ============ v5.2 Fase 1 — Cercatore Scambi Win-Win OLED ============ */
.q-tf-needs-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.56rem;
    margin: 0.25rem 0 0.85rem 0;
}
.q-tf-need-card {
    background: #111318;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-left-width: 3px;
    border-left-style: solid;
    border-radius: 12px;
    padding: 0.58rem 0.78rem;
    display: flex;
    flex-direction: column;
    gap: 0.26rem;
    min-width: 0;
}
.q-tf-need-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.4rem;
}
.q-tf-need-role {
    font-size: 0.82rem;
    font-weight: 700;
    color: #FFFFFF;
    white-space: nowrap;
}
.q-tf-need-status {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.62rem;
    font-weight: 800;
    letter-spacing: 0.05em;
    padding: 0.12rem 0.42rem;
    border-radius: 999px;
    text-transform: uppercase;
    white-space: nowrap;
}
.q-tf-status-surplus {
    background: rgba(34, 197, 94, 0.16);
    border: 1px solid rgba(34, 197, 94, 0.45);
    color: #4ADE80;
}
.q-tf-status-balanced {
    background: rgba(148, 163, 184, 0.14);
    border: 1px solid rgba(148, 163, 184, 0.30);
    color: #CBD5E1;
}
.q-tf-status-need {
    background: rgba(245, 158, 11, 0.16);
    border: 1px solid rgba(245, 158, 11, 0.48);
    color: #FBBF24;
}
.q-tf-need-delta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    font-weight: 600;
    color: #8B92A0;
}
.q-tf-card {
    background: #111318;
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 14px;
    padding: 0.85rem 1rem;
    margin: 0.55rem 0 0.32rem 0;
}
.q-tf-card-winwin {
    border-color: rgba(34, 197, 94, 0.36);
    background: linear-gradient(180deg, rgba(34, 197, 94, 0.06) 0%, #111318 42%);
}
.q-tf-card-head {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    padding-bottom: 0.56rem;
    margin-bottom: 0.62rem;
    border-bottom: 1px solid rgba(255, 255, 255, 0.07);
}
.q-tf-head-left {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.45rem;
}
.q-tf-opp-name {
    font-size: 0.96rem;
    font-weight: 800;
    color: #FFFFFF;
}
.q-tf-badges {
    display: inline-flex;
    align-items: center;
    gap: 0.36rem;
}
.q-tf-type-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.64rem;
    font-weight: 700;
    padding: 0.14rem 0.48rem;
    border-radius: 999px;
    background: #171A21;
    border: 1px solid rgba(255, 255, 255, 0.14);
    color: #E5E7EB;
    white-space: nowrap;
}
.q-tf-tag-winwin {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.64rem;
    font-weight: 800;
    padding: 0.14rem 0.50rem;
    border-radius: 999px;
    background: rgba(34, 197, 94, 0.18);
    border: 1px solid rgba(34, 197, 94, 0.55);
    color: #4ADE80;
    white-space: nowrap;
}
.q-tf-tag-upgrade {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.64rem;
    font-weight: 800;
    padding: 0.14rem 0.50rem;
    border-radius: 999px;
    background: rgba(14, 165, 233, 0.18);
    border: 1px solid rgba(14, 165, 233, 0.52);
    color: #38BDF8;
    white-space: nowrap;
}
.q-tf-tag-opp {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.64rem;
    font-weight: 800;
    padding: 0.14rem 0.50rem;
    border-radius: 999px;
    background: rgba(217, 155, 38, 0.16);
    border: 1px solid rgba(217, 155, 38, 0.48);
    color: #FBBF24;
    white-space: nowrap;
}
.q-tf-score {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    font-weight: 700;
    color: #FFFFFF;
    white-space: nowrap;
}
.q-tf-body {
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto minmax(0, 1fr);
    align-items: center;
    gap: 0.72rem;
    background: #0B0D11;
    border: 1px solid rgba(255, 255, 255, 0.06);
    border-radius: 11px;
    padding: 0.62rem 0.80rem;
}
.q-tf-arrow {
    font-size: 1.05rem;
    font-weight: 700;
    color: #8B92A0;
    text-align: center;
}
.q-tf-side-title {
    font-size: 0.64rem;
    font-weight: 800;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    margin-bottom: 0.30rem;
}
.q-tf-player-line {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.48rem;
    padding: 0.20rem 0;
}
.q-tf-player-left {
    display: flex;
    align-items: center;
    gap: 0.42rem;
    min-width: 0;
}
.q-tf-role-dot {
    width: 20px;
    height: 20px;
    border-radius: 6px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.62rem;
    font-weight: 800;
    color: #050608;
    flex-shrink: 0;
}
.q-tf-player-name {
    font-size: 0.84rem;
    font-weight: 700;
    color: #FFFFFF;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.q-tf-player-club {
    font-size: 0.68rem;
    color: #8B92A0;
    text-transform: uppercase;
    white-space: nowrap;
}
.q-tf-player-xfm {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    font-weight: 700;
    color: #E5E7EB;
    white-space: nowrap;
    flex-shrink: 0;
}
.q-tf-kpis {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.46rem;
    margin-top: 0.60rem;
}
.q-tf-kpi-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    font-weight: 700;
    padding: 0.22rem 0.60rem;
    border-radius: 8px;
    background: #171A21;
    border: 1px solid rgba(255, 255, 255, 0.09);
    color: #E5E7EB;
    white-space: nowrap;
}
.q-tf-kpi-pos {
    border-color: rgba(34, 197, 94, 0.42);
    color: #4ADE80;
}
.q-tf-kpi-neg {
    border-color: rgba(239, 68, 68, 0.36);
    color: #FCA5A5;
}
.q-tf-reason {
    margin-top: 0.46rem;
    font-size: 0.79rem;
    color: #9CA3AF;
    line-height: 1.38;
}
@media (max-width: 900px) {
    .q-tf-needs-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .q-tf-body {
        grid-template-columns: 1fr;
    }
    .q-tf-arrow {
        display: none;
    }
}

/* ============ v5.2 Fase 2 — Tracker Avversari Asta da 0 OLED ============ */
.q-table-power-bar {
    background: #0A0C10;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 11px;
    padding: 0.56rem 0.78rem;
    margin-top: 0.58rem;
}
.q-table-power-top {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.45rem;
    margin-bottom: 0.28rem;
}
.q-table-power-left {
    display: inline-flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.45rem;
}
.q-tp-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    font-weight: 800;
    letter-spacing: 0.05em;
    border-radius: 999px;
    padding: 0.14rem 0.56rem;
    border: 1px solid transparent;
    white-space: nowrap;
}
.q-tp-badge-leader {
    color: #4ADE80;
    background: rgba(34, 197, 94, 0.16);
    border-color: rgba(34, 197, 94, 0.48);
}
.q-tp-badge-h2h {
    color: #FBBF24;
    background: rgba(217, 155, 38, 0.16);
    border-color: rgba(217, 155, 38, 0.48);
}
.q-tp-badge-challenger {
    color: #FCA5A5;
    background: rgba(239, 68, 68, 0.16);
    border-color: rgba(239, 68, 68, 0.45);
}
.q-tp-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.70rem;
    color: #8B92A0;
    white-space: nowrap;
}
.q-tp-knockout {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.70rem;
    font-weight: 700;
    color: #4ADE80;
    background: rgba(34, 197, 94, 0.10);
    border: 1px solid rgba(34, 197, 94, 0.35);
    border-radius: 999px;
    padding: 0.12rem 0.50rem;
    white-space: nowrap;
}
.q-tp-note {
    font-size: 0.77rem;
    color: #D1D5DB;
    line-height: 1.35;
}
.q-opp-table-wrap {
    overflow-x: auto;
    background: #0F1115;
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 12px;
    padding: 0.35rem 0.50rem;
    margin: 0.25rem 0 0.55rem 0;
}
.q-opp-table {
    width: 100%;
    border-collapse: collapse;
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 0.78rem;
}
.q-opp-table th {
    text-align: left;
    font-size: 0.65rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #8B92A0;
    padding: 0.42rem 0.55rem;
    border-bottom: 1px solid rgba(255, 255, 255, 0.09);
    white-space: nowrap;
}
.q-opp-table th.num,
.q-opp-table td.num {
    text-align: center;
}
.q-opp-table td {
    padding: 0.46rem 0.55rem;
    color: #E5E7EB;
    border-bottom: 1px solid rgba(255, 255, 255, 0.05);
    white-space: nowrap;
}
.q-opp-table tr:last-child td {
    border-bottom: none;
}
.q-opp-row-me td {
    background: rgba(14, 165, 233, 0.09);
    color: #FFFFFF;
    font-weight: 700;
}
.q-opp-row-me td:first-child {
    border-left: 3px solid #38BDF8;
}
.q-opp-tu-badge {
    display: inline-block;
    margin-left: 0.40rem;
    font-size: 0.58rem;
    font-weight: 800;
    letter-spacing: 0.06em;
    padding: 0.06rem 0.34rem;
    border-radius: 5px;
    background: rgba(14, 165, 233, 0.22);
    border: 1px solid rgba(56, 189, 248, 0.48);
    color: #7DD3FC;
    vertical-align: middle;
}
.q-opp-cap-threat {
    color: #FCA5A5 !important;
    font-weight: 800 !important;
}
.q-opp-slot-zero {
    color: #4B5563 !important;
}
.q-opp-slot-focus {
    color: #FFFFFF;
    font-weight: 700;
}

/* ============ v5.2 Fase 3 — Backtesting & Calibrazione Modello ============ */
.q-bt-outlier-box {
    background: #0F1115;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
    padding: 0.62rem 0.78rem;
    margin-top: 0.25rem;
}
.q-bt-outlier-title {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    margin-bottom: 0.38rem;
}
.q-bt-outlier-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.50rem;
    padding: 0.28rem 0;
    border-bottom: 1px solid rgba(255, 255, 255, 0.05);
    font-size: 0.78rem;
}
.q-bt-outlier-row:last-child {
    border-bottom: none;
}
.q-bt-outlier-name {
    color: #FFFFFF;
    font-weight: 600;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.q-bt-outlier-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.71rem;
    color: #8B92A0;
    white-space: nowrap;
}

/* Fix globale readability tag/pillole st.multiselect su tema primaryColor=#FFFFFF
   (supporta sia React Aria [data-tag] di Streamlit 1.68+ sia BaseWeb [data-baseweb="tag"]) */
[data-testid="stMultiSelect"] [data-tag],
[data-testid="stMultiSelectTagsContainer"] [data-tag],
div[data-testid="stMultiSelect"] [data-baseweb="tag"] {
    background-color: #1E2430 !important;
    border: 1px solid rgba(255, 255, 255, 0.24) !important;
    color: #FFFFFF !important;
    border-radius: 8px !important;
}
[data-testid="stMultiSelect"] [data-tag] span,
[data-testid="stMultiSelect"] [data-tag] [title],
[data-testid="stMultiSelectTagsContainer"] [data-tag] span,
div[data-testid="stMultiSelect"] [data-baseweb="tag"] span,
div[data-testid="stMultiSelect"] [data-baseweb="tag"] [title],
div[data-testid="stMultiSelect"] [data-baseweb="tag"] p {
    color: #FFFFFF !important;
}
[data-testid="stMultiSelect"] [data-tag] button,
[data-testid="stMultiSelectTagsContainer"] [data-tag] button {
    background: transparent !important;
    color: #CBD5E1 !important;
}
[data-testid="stMultiSelect"] [data-tag] svg,
[data-testid="stMultiSelectTagsContainer"] [data-tag] svg,
div[data-testid="stMultiSelect"] [data-baseweb="tag"] svg {
    fill: #CBD5E1 !important;
    color: #CBD5E1 !important;
}
[data-testid="stMultiSelect"] [data-tag] button:hover svg,
[data-testid="stMultiSelectTagsContainer"] [data-tag] button:hover svg,
div[data-testid="stMultiSelect"] [data-baseweb="tag"] svg:hover {
    fill: #FFFFFF !important;
    color: #FFFFFF !important;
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
    """Renderizza l'intestazione Hero OLED compatta."""
    mode_cls = "q-pill q-pill-amber" if is_demo else "q-pill q-pill-emerald"
    mode_text = "Demo Mode" if is_demo else "Live League"

    pills_html = [
        f'<span class="q-pill q-pill-white q-mono">{html.escape(matchday_label)}</span>',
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


def build_oled_kpi_grid_html(
    items: Sequence[dict[str, Any]],
    cols: int = 3,
    extra_class: str = "",
) -> str:
    """Costruisce l'HTML di una griglia di card KPI OLED centrate (`label`, `value`, `sub` opz.)."""
    if not items:
        return ""
    safe_cols = max(1, min(int(cols), 6))
    cards: list[str] = []
    for item in items:
        val_txt = html.escape(str(item.get("value", "—")))
        lbl_txt = html.escape(str(item.get("label", "")))
        sub_raw = str(item.get("sub") or item.get("delta") or "").strip()
        sub_html = f'<div class="q-oled-kpi-sub">{_format_inline_code(sub_raw)}</div>' if sub_raw else ""
        cards.append(
            '<div class="q-oled-kpi-card">'
            f'<div class="q-oled-kpi-val">{val_txt}</div>'
            f'<div class="q-oled-kpi-label">{lbl_txt}</div>'
            f"{sub_html}"
            "</div>"
        )
    cls_str = f"q-oled-kpi-grid {extra_class}".strip()
    return (
        f'<div class="{cls_str}" style="grid-template-columns: repeat({safe_cols}, minmax(0, 1fr));">'
        f'{"".join(cards)}'
        "</div>"
    )


def render_oled_kpi_grid(items: Sequence[dict[str, Any]], cols: int = 3) -> None:
    """Renderizza una griglia di card KPI OLED nere/grafite centrate."""
    markup = build_oled_kpi_grid_html(items, cols=cols)
    if markup:
        st.markdown(markup, unsafe_allow_html=True)


def render_kpi_row(items: Sequence[dict[str, Any]]) -> None:
    """Renderizza una riga responsiva di card KPI uniformi OLED (`label`, `value`, `delta`, `accent`)."""
    if not items:
        return
    cards: list[str] = []
    for item in items:
        label = html.escape(str(item.get("label", "")))
        value = html.escape(str(item.get("value", "—")))
        delta = str(item.get("delta", "") or "").strip()
        accent_key = str(item.get("accent", "white")).strip().lower()
        color, _ = ACCENT_COLORS.get(accent_key, ACCENT_COLORS["slate"])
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


def build_scout_player_row_html(
    nome: str,
    ruolo: str,
    squadra: str,
    stat1_label: str,
    stat1_val: str,
    stat2_label: str,
    stat2_val: str,
    main_val: str,
    main_label: str = "OVERALL",
    badges: Sequence[str] | None = None,
    is_selected: bool = False,
    slot_badge: str | None = None,
    stat1_empty: bool = False,
    stat2_empty: bool = False,
) -> str:
    """Genera HTML per una singola card giocatore Scout OLED con barra laterale ruolo."""
    r_key = str(ruolo or "").strip().upper()
    role_color = ROLE_COLORS.get(r_key, "#8B92A0")
    initials = html.escape(_player_initials(nome))
    nome_esc = html.escape(str(nome or "—"))
    squadra_esc = html.escape(str(squadra or "—"))

    badge_html = ""
    if badges:
        b_items = [
            f'<span class="q-scout-mini-badge">{html.escape(str(b))}</span>'
            for b in badges
            if str(b or "").strip()
        ]
        if b_items:
            badge_html = f'<span class="q-scout-badges">{"".join(b_items)}</span>'

    slot_html = ""
    if slot_badge and str(slot_badge).strip():
        slot_html = f'<span class="q-scout-slot-badge">{html.escape(str(slot_badge).strip())}</span>'

    s1_cls = "q-scout-stat-box q-scout-stat-empty" if stat1_empty else "q-scout-stat-box"
    s2_cls = "q-scout-stat-box q-scout-stat-empty" if stat2_empty else "q-scout-stat-box"
    active_cls = " q-scout-row-active" if is_selected else ""
    return (
        f'<div class="q-scout-row{active_cls}" style="border-left-color:{role_color};">'
        '<div class="q-scout-identity">'
        f'<div class="q-scout-avatar" style="border-color:{role_color}55;">{initials}</div>'
        '<div class="q-scout-meta">'
        '<div class="q-scout-name-line">'
        f'<span class="q-scout-name" title="{nome_esc}">{nome_esc}</span>'
        f"{badge_html}"
        "</div>"
        f'<div class="q-scout-sub">{html.escape(r_key or "?")} &middot; {squadra_esc}{slot_html}</div>'
        "</div>"
        "</div>"
        f'<div class="{s1_cls}">'
        f'<div class="q-scout-stat-val">{html.escape(str(stat1_val))}</div>'
        f'<div class="q-scout-stat-lbl">{html.escape(str(stat1_label))}</div>'
        "</div>"
        f'<div class="{s2_cls}">'
        f'<div class="q-scout-stat-val">{html.escape(str(stat2_val))}</div>'
        f'<div class="q-scout-stat-lbl">{html.escape(str(stat2_label))}</div>'
        "</div>"
        '<div class="q-scout-main-box">'
        f'<div class="q-scout-main-val">{html.escape(str(main_val))}</div>'
        f'<div class="q-scout-main-lbl">{html.escape(str(main_label))}</div>'
        "</div>"
        "</div>"
    )


def render_scout_player_row(
    nome: str,
    ruolo: str,
    squadra: str,
    stat1_label: str,
    stat1_val: str,
    stat2_label: str,
    stat2_val: str,
    main_val: str,
    main_label: str = "OVERALL",
    badges: Sequence[str] | None = None,
    is_selected: bool = False,
) -> None:
    """Renderizza una singola card giocatore Scout OLED."""
    st.markdown(
        build_scout_player_row_html(
            nome=nome,
            ruolo=ruolo,
            squadra=squadra,
            stat1_label=stat1_label,
            stat1_val=stat1_val,
            stat2_label=stat2_label,
            stat2_val=stat2_val,
            main_val=main_val,
            main_label=main_label,
            badges=badges,
            is_selected=is_selected,
        ),
        unsafe_allow_html=True,
    )


def render_scout_player_list(rows_html: Sequence[str]) -> None:
    """Renderizza una lista compatta di card Scout in un unico blocco markdown (performance elevata)."""
    if not rows_html:
        return
    st.markdown(f'<div class="q-scout-list">{"".join(rows_html)}</div>', unsafe_allow_html=True)


def render_role_group_header(role_code: str, count: int) -> None:
    """Renderizza l'intestazione minimalista di un reparto (`Portieri`, `Difensori`, ecc.)."""
    r_key = str(role_code or "").strip().upper()
    role_color = ROLE_COLORS.get(r_key, "#8B92A0")
    label = ROLE_NAMES_PLURAL.get(r_key, r_key)
    st.markdown(
        '<div class="q-role-group-head">'
        '<div class="q-role-group-title">'
        f'<span class="q-role-dot" style="background:{role_color};"></span>'
        f"<span>{html.escape(label)}</span>"
        "</div>"
        f'<span class="q-role-group-count">{int(count)}</span>'
        "</div>",
        unsafe_allow_html=True,
    )


def _fia_value_color(val: float) -> str:
    norm = normalize_fia_value(val)
    if norm == 0.0:
        return "#9CA3AF"
    if norm >= 0.05:
        return "#22C55E"
    if norm <= -0.05:
        return "#EF4444"
    return "#FFFFFF"


def build_coach_row_html(
    coach_name: str,
    team_name: str,
    module_str: str,
    fia_totale: float,
    is_selected: bool = False,
) -> str:
    """Genera HTML OLED per una riga allenatore nella lista alfabetica."""
    initials = html.escape(_player_initials(coach_name))
    coach_esc = html.escape(str(coach_name or "—"))
    team_esc = html.escape(str(team_name or "—"))
    mod_esc = html.escape(str(module_str or "—"))
    fia_val = normalize_fia_value(fia_totale)
    fia_color = _fia_value_color(fia_val)
    fia_txt = format_fia_signed(fia_val)
    active_cls = " q-coach-row-active" if is_selected else ""
    return (
        f'<div class="q-coach-row{active_cls}">'
        '<div class="q-scout-identity">'
        f'<div class="q-scout-avatar">{initials}</div>'
        '<div class="q-scout-meta">'
        '<div class="q-scout-name-line">'
        f'<span class="q-scout-name" title="{coach_esc}">{coach_esc}</span>'
        "</div>"
        f'<div class="q-scout-sub">{team_esc}</div>'
        "</div>"
        "</div>"
        f'<span class="q-coach-mod-pill">{mod_esc}</span>'
        '<div class="q-scout-main-box">'
        f'<div class="q-scout-main-val" style="color:{fia_color};">{fia_txt}</div>'
        '<div class="q-scout-main-lbl">FIA</div>'
        "</div>"
        "</div>"
    )


def render_coach_list(rows_html: Sequence[str]) -> None:
    """Renderizza la lista scorrevole di card allenatore OLED in un unico blocco."""
    if not rows_html:
        return
    st.markdown(f'<div class="q-coach-scroll-list">{"".join(rows_html)}</div>', unsafe_allow_html=True)


def render_coach_header(
    coach_name: str,
    team_name: str,
    module_str: str,
    fia_totale: float,
    fia_rank: int,
    total_coaches: int,
    nationality: str | None = None,
    age: int | None = None,
) -> None:
    """Renderizza l'intestazione OLED della scheda allenatore."""
    initials = html.escape(_player_initials(coach_name))
    fia_val = normalize_fia_value(fia_totale)
    fia_color = _fia_value_color(fia_val)
    fia_txt = format_fia_signed(fia_val)
    pills: list[str] = []
    if nationality:
        pills.append(f'<span class="q-pill q-pill-slate">{html.escape(str(nationality))}</span>')
    if age is not None:
        pills.append(f'<span class="q-pill q-pill-slate">{int(age)} anni</span>')
    pills.append(
        f'<span class="q-pill q-pill-white q-mono">Rank #{int(fia_rank)}/{int(max(1, total_coaches))}</span>'
    )
    pills.append(
        f'<span class="q-pill q-mono" style="border-color:{fia_color}66; color:{fia_color};">'
        f"FIA {fia_txt}</span>"
    )
    st.markdown(
        '<div class="q-coach-header">'
        '<div class="q-coach-header-left">'
        f'<div class="q-coach-header-avatar">{initials}</div>'
        "<div>"
        f'<div class="q-coach-header-name">{html.escape(str(coach_name or "—"))}</div>'
        f'<div class="q-coach-header-sub">{html.escape(str(team_name or "—"))} &middot; {html.escape(str(module_str or "—"))}</div>'
        "</div>"
        "</div>"
        f'<div class="q-coach-header-right">{"".join(pills)}</div>'
        "</div>",
        unsafe_allow_html=True,
    )


def render_module_hero_card(module_str: str, label: str = "Modulo più utilizzato") -> None:
    """Renderizza la card OLED centrata per il modulo principale dell'allenatore."""
    st.markdown(
        '<div class="q-module-hero-card">'
        f'<div class="q-module-hero-val">{html.escape(str(module_str or "—"))}</div>'
        f'<div class="q-module-hero-lbl">{html.escape(str(label))}</div>'
        "</div>",
        unsafe_allow_html=True,
    )


def render_fia_role_grid(
    fia_by_role: dict[str, float],
    rank_by_role: dict[str, int] | None = None,
    total_coaches: int = 20,
) -> None:
    """Renderizza le 4 card OLED affiancate per il Fattore Impatto Allenatore (`P`, `D`, `C`, `A`)."""
    cards: list[str] = []
    tot_safe = max(1, int(total_coaches or 1))
    for role in ("P", "D", "C", "A"):
        r_color = ROLE_COLORS.get(role, "#8B92A0")
        r_title = f"{ROLE_NAMES_PLURAL.get(role, role)} ({role})"
        val = normalize_fia_value((fia_by_role or {}).get(role, 0.0))
        v_color = _fia_value_color(val)
        v_txt = format_fia_signed(val)
        rank_html = ""
        if rank_by_role and role in rank_by_role:
            rank_html = f'<div class="q-fia-rank">#{int(rank_by_role[role])} / {tot_safe}</div>'
        cards.append(
            f'<div class="q-fia-card" style="border-top-color:{r_color};">'
            f'<div class="q-fia-role">{html.escape(r_title)}</div>'
            f'<div class="q-fia-val" style="color:{v_color};">{v_txt}</div>'
            f"{rank_html}"
            "</div>"
        )
    st.markdown(f'<div class="q-fia-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def render_symmetric_compare_rows(
    rows: Sequence[dict[str, Any]],
    name_a: str = "",
    name_b: str = "",
) -> None:
    """Renderizza righe simmetriche OLED per il confronto 1 vs 1 (`Valore A | Metrica | Valore B`)."""
    if not rows:
        return
    head_html = ""
    if name_a or name_b:
        head_html = (
            '<div class="q-cmp-sym-head">'
            f'<div class="q-cmp-sym-head-a">{html.escape(str(name_a or "A"))}</div>'
            '<div class="q-cmp-sym-head-c">Metrica</div>'
            f'<div class="q-cmp-sym-head-b">{html.escape(str(name_b or "B"))}</div>'
            "</div>"
        )
    body_parts: list[str] = []
    for r in rows:
        val_a = html.escape(str(r.get("val_a", "—")))
        val_b = html.escape(str(r.get("val_b", "—")))
        lbl = html.escape(str(r.get("label", "")))
        winner = str(r.get("winner", "none"))
        cls_a = "q-cmp-sym-val q-cmp-sym-val-a q-cmp-sym-win" if winner == "A" else "q-cmp-sym-val q-cmp-sym-val-a"
        cls_b = "q-cmp-sym-val q-cmp-sym-val-b q-cmp-sym-win" if winner == "B" else "q-cmp-sym-val q-cmp-sym-val-b"
        body_parts.append(
            '<div class="q-cmp-sym-row">'
            f'<div class="{cls_a}">{val_a}</div>'
            f'<div class="q-cmp-sym-lbl">{lbl}</div>'
            f'<div class="{cls_b}">{val_b}</div>'
            "</div>"
        )
    st.markdown(
        f'<div class="q-cmp-sym-wrap">{head_html}{"".join(body_parts)}</div>',
        unsafe_allow_html=True,
    )


def render_auction_role_pills(
    counts_by_role: dict[str, int],
    targets_by_role: dict[str, int] | None = None,
) -> None:
    """Renderizza la griglia 2×2 di pillole progresso reparto per l'HUD Asta Live."""
    targets = targets_by_role or {"P": 3, "D": 8, "C": 8, "A": 6}
    cards: list[str] = []
    for role in ("P", "D", "C", "A"):
        color = ROLE_COLORS.get(role, "#8B92A0")
        cur = max(0, int((counts_by_role or {}).get(role, 0) or 0))
        tgt = max(1, int(targets.get(role, 1) or 1))
        pct = min(100.0, (cur / float(tgt)) * 100.0)
        label = f"{role} {ROLE_NAMES_PLURAL.get(role, role)}"
        cards.append(
            '<div class="q-auction-role-pill">'
            '<div class="q-auction-role-top">'
            '<div class="q-auction-role-left">'
            f'<span class="q-role-square" style="background:{color};"></span>'
            f"<span>{html.escape(label)}</span>"
            "</div>"
            f'<span class="q-auction-role-count">{cur}/{tgt}</span>'
            "</div>"
            '<div class="q-auction-role-bar">'
            f'<div class="q-auction-role-fill" style="width:{pct:.1f}%; background:{color};"></div>'
            "</div>"
            "</div>"
        )
    st.markdown(f'<div class="q-auction-role-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def build_league_card_html(
    league_name: str,
    user_team: str,
    total_players: int,
    target_total: int = 25,
    is_active: bool = False,
) -> str:
    """Genera HTML OLED per una card della striscia `Le mie squadre` in Tab 2."""
    active_cls = " q-league-card-active" if is_active else ""
    team_esc = html.escape(str(user_team or "—"))
    league_esc = html.escape(str(league_name or "Lega"))
    slots_txt = f"{int(total_players)}/{int(target_total)}"
    badge_txt = "CLASSIC · ATTIVA" if is_active else "CLASSIC"
    return (
        f'<div class="q-league-card{active_cls}">'
        '<div class="q-league-card-top">'
        f'<span class="q-league-badge">{badge_txt}</span>'
        f'<span class="q-league-slots">{slots_txt}</span>'
        "</div>"
        f'<div class="q-league-team" title="{team_esc}">{team_esc}</div>'
        f'<div class="q-league-name" title="{league_esc}">{league_esc}</div>'
        "</div>"
    )


def render_empty_state(icon: str, title: str, message: str) -> None:
    """Renderizza una card centrata OLED al posto di tabelle vuote o avvisi grezzi."""
    icon_html = f'<div class="q-empty-icon">{html.escape(icon)}</div>' if icon else ""
    st.markdown(
        f"""
<div class="q-empty">
  {icon_html}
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
    """Renderizza una card di alert OLED con bordo laterale colorato e inline-code pulito."""
    sev_str = str(severity or "").strip()
    if sev_str in ("🔴", "error", "danger", "high"):
        border_color = "#EF4444"
        bg_tint = "rgba(239, 68, 68, 0.08)"
    elif sev_str in ("🟡", "warning", "medium"):
        border_color = "#D99B26"
        bg_tint = "rgba(217, 155, 38, 0.08)"
    else:
        border_color = "#22C55E"
        bg_tint = "rgba(34, 197, 94, 0.08)"

    cat_prefix = f"[{html.escape(category)}] " if category else ""
    st.markdown(
        f"""
<div class="q-alert" style="border-left-color:{border_color}; background:{bg_tint};">
  <div class="q-alert-title">{cat_prefix}{_format_inline_code(title)}</div>
  <div class="q-alert-detail">{_format_inline_code(detail)}</div>
</div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_figure(fig: go.Figure, height: int | None = None) -> go.Figure:
    """Applica il tema OLED dark trasparente a un grafico Plotly."""
    layout_kwargs: dict[str, Any] = {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"family": "Inter, sans-serif", "color": "#E5E7EB", "size": 12},
        "hoverlabel": {
            "bgcolor": "#111318",
            "bordercolor": "rgba(255, 255, 255, 0.16)",
            "font": {"family": "Inter, sans-serif", "color": "#FFFFFF", "size": 12},
        },
        "xaxis": {
            "gridcolor": "rgba(255, 255, 255, 0.07)",
            "zerolinecolor": "rgba(255, 255, 255, 0.14)",
        },
        "yaxis": {
            "gridcolor": "rgba(255, 255, 255, 0.07)",
            "zerolinecolor": "rgba(255, 255, 255, 0.14)",
        },
    }
    if height is not None:
        layout_kwargs["height"] = int(height)

    fig.update_layout(**layout_kwargs)
    if hasattr(fig.layout, "polar") and fig.layout.polar is not None:
        fig.update_layout(
            polar={
                "bgcolor": "rgba(17, 19, 24, 0.55)",
                "radialaxis": {
                    "gridcolor": "rgba(255, 255, 255, 0.10)",
                    "linecolor": "rgba(255, 255, 255, 0.12)",
                    "tickfont": {"color": "#8B92A0", "size": 10},
                },
                "angularaxis": {
                    "gridcolor": "rgba(255, 255, 255, 0.10)",
                    "linecolor": "rgba(255, 255, 255, 0.12)",
                    "tickfont": {"color": "#E5E7EB", "size": 11},
                },
            }
        )
    return fig


def _normalize_pitch_starters(
    starters_by_role: dict[str, list[dict[str, Any]]] | pd.DataFrame,
) -> dict[str, list[dict[str, Any]]]:
    """Converte `dict[role, list[dict]]` o `pd.DataFrame` nella struttura uniforme per il campo tattico."""
    grouped: dict[str, list[dict[str, Any]]] = {"A": [], "C": [], "D": [], "P": []}
    if isinstance(starters_by_role, pd.DataFrame):
        if starters_by_role.empty:
            return grouped
        df = starters_by_role.copy()
        role_col = "ruolo" if "ruolo" in df.columns else ("R" if "R" in df.columns else None)
        name_col = "nome" if "nome" in df.columns else ("Nome" if "Nome" in df.columns else None)
        xfm_col = "xFM_match" if "xFM_match" in df.columns else ("xFM" if "xFM" in df.columns else None)
        pvoto_col = "p_voto" if "p_voto" in df.columns else ("p_voto_auto" if "p_voto_auto" in df.columns else None)
        tit_col = "titolarita_pct" if "titolarita_pct" in df.columns else None
        if role_col is None or name_col is None:
            return grouped
        for rec in df.to_dict(orient="records"):
            r = str(rec.get(role_col, "") or "").strip().upper()
            if r not in grouped:
                continue
            pv_val = rec.get(pvoto_col) if pvoto_col else None
            tit_val = rec.get(tit_col) if tit_col else None
            pct: float | None = None
            if pv_val is not None and pd.notna(pv_val):
                pct = float(pv_val) * 100.0
            elif tit_val is not None and pd.notna(tit_val):
                pct = float(tit_val)
            xfm_val = float(rec.get(xfm_col, 0.0) or 0.0) if xfm_col else 0.0
            grouped[r].append(
                {
                    "nome": str(rec.get(name_col, "") or "").strip(),
                    "ruolo": r,
                    "xfm": xfm_val,
                    "pct": pct,
                }
            )
        return grouped

    if isinstance(starters_by_role, dict):
        for r in ("A", "C", "D", "P"):
            items = starters_by_role.get(r) or []
            for p in items:
                if not isinstance(p, dict):
                    continue
                pv_val = p.get("p_voto", p.get("p_voto_auto"))
                tit_val = p.get("titolarita_pct")
                pct_val: float | None = None
                if tit_val is not None and pd.notna(tit_val):
                    pct_val = float(tit_val)
                elif pv_val is not None and pd.notna(pv_val):
                    pct_val = float(pv_val) * 100.0
                xfm_val = float(p.get("xFM_match", p.get("xfm", p.get("xFM", 0.0))) or 0.0)
                grouped[r].append(
                    {
                        "nome": str(p.get("nome", p.get("Nome", "")) or "").strip(),
                        "ruolo": r,
                        "xfm": xfm_val,
                        "pct": pct_val,
                    }
                )
    return grouped


def render_dark_tactical_pitch(
    starters_by_role: dict[str, list[dict[str, Any]]] | pd.DataFrame,
    subtitle: str = "",
    formation_str: str = "",
    total_xfm: float | None = None,
    captain_name: str | None = None,
    vice_name: str | None = None,
    switch_starter: str | None = None,
    penalty_lookup: dict[str, int] | None = None,
) -> None:
    """Renderizza il campo tattico verticale minimalista OLED antracite ad alto contrasto."""
    grouped = _normalize_pitch_starters(starters_by_role)
    flat_players = [p for r in ("A", "C", "D", "P") for p in grouped[r]]
    if not flat_players:
        render_empty_state("", "Formazione non disponibile", "Nessun titolare trovato per il campo tattico.")
        return

    pen_map = penalty_lookup or {}
    if not formation_str:
        formation_str = f"{len(grouped['D'])}-{len(grouped['C'])}-{len(grouped['A'])}"
    if total_xfm is None:
        total_xfm = sum(float(p["xfm"] or 0.0) for p in flat_players)

    rows_html: list[str] = []
    for role in ("A", "C", "D", "P"):
        players = grouped[role]
        if not players:
            continue
        role_color = ROLE_COLORS.get(role, "#8B92A0")
        nodes_html: list[str] = []
        for p in players:
            nm = str(p["nome"] or "").strip()
            short_nm = _short_pitch_name(nm)
            xfm_v = float(p["xfm"] or 0.0)
            pct_v = p.get("pct")

            tag_txt = ""
            node_border = role_color
            if captain_name and nm == captain_name:
                tag_txt = "C"
                node_border = "#FFFFFF"
            elif vice_name and nm == vice_name:
                tag_txt = "VC"
            elif switch_starter and nm == switch_starter:
                tag_txt = "SW"

            tag_html = f'<span class="q-dark-node-tag">{html.escape(tag_txt)}</span>' if tag_txt else ""
            pen_html = '<span class="q-dark-node-pen">R</span>' if pen_map.get(nm, 0) == 1 else ""

            if pct_v is not None and pct_v >= 0:
                meta_html = (
                    f'<div class="q-dark-player-meta">'
                    f'<span>{xfm_v:.2f}</span>'
                    f'<span class="q-dark-player-pct">{pct_v:.0f}%</span>'
                    f"</div>"
                )
            else:
                meta_html = f'<div class="q-dark-player-meta"><span>{xfm_v:.2f}</span></div>'

            nodes_html.append(
                '<div class="q-dark-player">'
                f'<div class="q-dark-node" style="border-color:{node_border};">'
                f'<span class="q-dark-node-dot" style="background:{role_color};"></span>'
                f"{tag_html}{pen_html}"
                "</div>"
                f'<div class="q-dark-player-name" title="{html.escape(nm)}">{html.escape(short_nm)}</div>'
                f"{meta_html}"
                "</div>"
            )
        n_in_row = len(nodes_html)
        row_cls = "q-pitch-row q-pitch-row-5" if n_in_row >= 5 else "q-pitch-row"
        rows_html.append(f'<div class="{row_cls}">{"".join(nodes_html)}</div>')

    svg_lines = """
<svg class="q-pitch-svg" viewBox="0 0 400 500" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">
  <rect x="14" y="14" width="372" height="472" rx="10" fill="none" stroke="rgba(255,255,255,0.12)" stroke-width="1.2"/>
  <line x1="14" y1="250" x2="386" y2="250" stroke="rgba(255,255,255,0.10)" stroke-width="1.1"/>
  <circle cx="200" cy="250" r="46" fill="none" stroke="rgba(255,255,255,0.10)" stroke-width="1.1"/>
  <circle cx="200" cy="250" r="2.5" fill="rgba(255,255,255,0.22)"/>
  <rect x="108" y="14" width="184" height="66" fill="none" stroke="rgba(255,255,255,0.10)" stroke-width="1.1"/>
  <rect x="150" y="14" width="100" height="24" fill="none" stroke="rgba(255,255,255,0.08)" stroke-width="1"/>
  <rect x="108" y="420" width="184" height="66" fill="none" stroke="rgba(255,255,255,0.10)" stroke-width="1.1"/>
  <rect x="150" y="462" width="100" height="24" fill="none" stroke="rgba(255,255,255,0.08)" stroke-width="1"/>
</svg>
    """

    sub_text = subtitle.strip() if subtitle else f"xFM TOT {total_xfm:.2f}"
    st.markdown(
        f"""
<div class="q-pitch-wrap q-dark-pitch">
  {svg_lines}
  <div class="q-pitch-header">
    <span class="q-pitch-mod">{html.escape(str(formation_str))}</span>
    <span class="q-pitch-sub">{html.escape(sub_text)}</span>
  </div>
  {"".join(rows_html)}
</div>
        """,
        unsafe_allow_html=True,
    )


def render_tactical_pitch(
    formation_str: str,
    starters_df: pd.DataFrame,
    captain_name: str | None = None,
    vice_name: str | None = None,
    switch_starter: str | None = None,
    penalty_lookup: dict[str, int] | None = None,
) -> None:
    """Wrapper retrocompatibile che delega al nuovo campo tattico OLED dark."""
    total_xfm = None
    if starters_df is not None and not starters_df.empty:
        col = "xFM_match" if "xFM_match" in starters_df.columns else ("xFM" if "xFM" in starters_df.columns else None)
        if col:
            total_xfm = float(pd.to_numeric(starters_df[col], errors="coerce").fillna(0.0).sum())
    render_dark_tactical_pitch(
        starters_by_role=starters_df,
        subtitle=f"xFM TOT {total_xfm:.2f}" if total_xfm is not None else "",
        formation_str=formation_str,
        total_xfm=total_xfm,
        captain_name=captain_name,
        vice_name=vice_name,
        switch_starter=switch_starter,
        penalty_lookup=penalty_lookup,
    )


def build_shield_svg(accent: str = "#38BDF8", size: int = 34) -> str:
    """Restituisce un'icona scudo SVG minimalista OLED."""
    safe_c = html.escape(str(accent or "#38BDF8"))
    s = max(18, int(size))
    return (
        f'<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" '
        f'xmlns="http://www.w3.org/2000/svg">'
        f'<path d="M12 2.5L4.5 5.6V11.4C4.5 16.3 7.7 20.5 12 21.8C16.3 20.5 19.5 16.3 19.5 11.4V5.6L12 2.5Z" '
        f'fill="{safe_c}22" stroke="{safe_c}" stroke-width="1.6" stroke-linejoin="round"/>'
        f'<path d="M12 7.2L13.3 9.9L16.3 10.3L14.1 12.4L14.6 15.3L12 13.9L9.4 15.3L9.9 12.4L7.7 10.3L10.7 9.9L12 7.2Z" '
        f'fill="{safe_c}" opacity="0.88"/>'
        f"</svg>"
    )


def build_module_card_html(
    modulo: str,
    punteggio_atteso: float,
    is_recommended: bool = False,
    is_selected: bool = False,
) -> str:
    """Costruisce l'HTML di una card selettore modulo con mini-schema a pallini."""
    mod_str = str(modulo or "3-4-3").strip()
    parts = [int(p) for p in mod_str.split("-") if p.strip().isdigit()]
    if len(parts) < 3:
        parts = [3, 4, 3]

    # Riga dall'alto verso il basso: Attacco -> Centrocampo -> Difesa -> Portiere
    rows: list[tuple[int, str]] = []
    if len(parts) == 4:
        rows = [
            (parts[3], ROLE_COLORS["A"]),
            (parts[2], ROLE_COLORS["C"]),
            (parts[1], ROLE_COLORS["C"]),
            (parts[0], ROLE_COLORS["D"]),
            (1, ROLE_COLORS["P"]),
        ]
    else:
        rows = [
            (parts[2], ROLE_COLORS["A"]),
            (parts[1], ROLE_COLORS["C"]),
            (parts[0], ROLE_COLORS["D"]),
            (1, ROLE_COLORS["P"]),
        ]

    dot_rows_html: list[str] = []
    for cnt, color in rows:
        dots = "".join(f'<span class="q-module-dot" style="background:{color};"></span>' for _ in range(min(cnt, 5)))
        dot_rows_html.append(f'<div class="q-module-dot-row">{dots}</div>')

    classes = ["q-module-card"]
    if is_recommended:
        classes.append("q-module-card-rec")
    if is_selected:
        classes.append("q-module-card-selected")
    badge_html = '<span class="q-module-rec-badge">CONSIGLIA</span>' if is_recommended else ""

    return (
        f'<div class="{" ".join(classes)}">'
        f"{badge_html}"
        f'<div class="q-module-dots">{"".join(dot_rows_html)}</div>'
        f'<div class="q-module-num">{html.escape(mod_str)}</div>'
        f'<div class="q-module-pts">{float(punteggio_atteso):.2f} pt</div>'
        "</div>"
    )


def _select_module_cb(state_key: str, modulo: str) -> None:
    st.session_state[state_key] = modulo


def render_module_selector_cards(
    modules: Sequence[Mapping[str, Any]],
    recommended_module: str,
    selected_module: str,
    key_prefix: str,
) -> str:
    """Renderizza fino a 5 card modulo orizzontali cliccabili e restituisce il modulo attivo."""
    shown = list(modules)[:5]
    if not shown:
        return recommended_module

    valid_mods = [str(m.get("modulo", "")) for m in shown]
    state_key = f"lineup_selected_mod_{key_prefix}"
    active_mod = selected_module if selected_module in valid_mods else recommended_module
    if active_mod not in valid_mods:
        active_mod = valid_mods[0]

    cols = st.columns(len(shown))
    for col, mod_entry in zip(cols, shown):
        mod_name = str(mod_entry.get("modulo", ""))
        pts = float(mod_entry.get("punteggio_atteso", 0.0) or 0.0)
        is_rec = mod_name == recommended_module
        is_sel = mod_name == active_mod
        slug = mod_name.replace("-", "_")
        with col:
            with st.container(key=f"mod_card_{key_prefix}_{slug}"):
                st.markdown(
                    build_module_card_html(
                        modulo=mod_name,
                        punteggio_atteso=pts,
                        is_recommended=is_rec,
                        is_selected=is_sel,
                    ),
                    unsafe_allow_html=True,
                )
                st.button(
                    mod_name,
                    key=f"mod_btn_{key_prefix}_{slug}",
                    width="stretch",
                    on_click=_select_module_cb,
                    args=(state_key, mod_name),
                )
    return active_mod


def render_bench_grid(
    bench_players: Sequence[Mapping[str, Any]],
    max_items: int = 16,
) -> None:
    """Renderizza la sezione `Panchina` in griglia OLED a 4 colonne."""
    items = list(bench_players)[:max_items]
    if not items:
        return
    cards: list[str] = []
    for idx, p in enumerate(items, start=1):
        role = str(p.get("ruolo") or p.get("R") or "").strip().upper()
        r_color = ROLE_COLORS.get(role, "#8B92A0")
        name_raw = str(p.get("nome") or p.get("Nome") or "—")
        short_nm = html.escape(_short_pitch_name(name_raw))
        full_nm = html.escape(name_raw)
        fva_raw = p.get("xFM_match", p.get("xFM", 0.0))
        try:
            fva_val = f"{float(fva_raw):.2f}"
        except (TypeError, ValueError):
            fva_val = "—"
        pv_raw = p.get("p_start", p.get("p_voto", 0.0))
        try:
            pv_pct = int(round(max(0.0, min(1.0, float(pv_raw))) * 100.0))
        except (TypeError, ValueError):
            pv_pct = 0
        cards.append(
            '<div class="q-bench-card">'
            '<div class="q-bench-top">'
            f'<span class="q-bench-role" style="background:{r_color};">{html.escape(role or "?")}</span>'
            f'<span class="q-bench-order">#{idx}</span>'
            "</div>"
            f'<div class="q-bench-name" title="{full_nm}">{short_nm}</div>'
            '<div class="q-bench-metrics">'
            f'<span>FVA <span class="q-bench-fva">{fva_val}</span></span>'
            f'<span>{pv_pct}%</span>'
            "</div>"
            "</div>"
        )
    st.markdown(f'<div class="q-bench-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def build_elenco_player_row_html(
    nome: str,
    ruolo: str,
    squadra: str,
    fva_val: str,
    xtit_val: str,
    badges: Sequence[str] | None = None,
) -> str:
    """Costruisce una card OLED compatta `Elenco` con 2 box metrici fissi (`FVA` e `XTIT`)."""
    r_key = str(ruolo or "").strip().upper()
    role_color = ROLE_COLORS.get(r_key, "#8B92A0")
    initials = html.escape(_player_initials(nome))
    nome_esc = html.escape(str(nome or "—"))
    squadra_esc = html.escape(str(squadra or "—"))

    badge_html = ""
    if badges:
        b_items = [
            f'<span class="q-scout-mini-badge">{html.escape(str(b))}</span>'
            for b in badges
            if str(b or "").strip()
        ]
        if b_items:
            badge_html = f'<span class="q-scout-badges">{"".join(b_items)}</span>'

    return (
        f'<div class="q-elenco-row" style="border-left-color:{role_color};">'
        '<div class="q-scout-identity">'
        f'<div class="q-scout-avatar" style="border-color:{role_color}55;">{initials}</div>'
        '<div class="q-scout-meta">'
        '<div class="q-scout-name-line">'
        f'<span class="q-scout-name" title="{nome_esc}">{nome_esc}</span>'
        f"{badge_html}"
        "</div>"
        f'<div class="q-scout-sub">{html.escape(r_key or "?")} &middot; {squadra_esc}</div>'
        "</div>"
        "</div>"
        '<div class="q-scout-stat-box">'
        f'<div class="q-scout-stat-val">{html.escape(str(fva_val))}</div>'
        '<div class="q-scout-stat-lbl">FVA</div>'
        "</div>"
        '<div class="q-scout-stat-box">'
        f'<div class="q-scout-stat-val">{html.escape(str(xtit_val))}</div>'
        '<div class="q-scout-stat-lbl">XTIT</div>'
        "</div>"
        "</div>"
    )


def build_momentum_player_row_html(
    nome: str,
    ruolo: str,
    squadra: str,
    ownership: str,
    box1: tuple[str, str, str],
    box2: tuple[str, str, str],
    box3: tuple[str, str, str],
    is_selected: bool = False,
    pv_val: int | None = None,
) -> str:
    """Costruisce una card giocatore OLED per `Momentum & Occasioni` con pillola possesso e 3 box metrici.

    Ciascun box è una tupla `(label, value, tone)` dove `tone` è in `{"white", "emerald", "rose", "amber", "muted"}`.
    """
    r_key = str(ruolo or "").strip().upper()
    role_color = ROLE_COLORS.get(r_key, "#8B92A0")
    initials = html.escape(_player_initials(nome))
    nome_esc = html.escape(str(nome or "—"))
    squadra_esc = html.escape(str(squadra or "—"))

    own_raw = str(ownership or "ALL").strip()
    own_html = ""
    if own_raw == "MY_TEAM":
        own_html = '<span class="q-own-pill q-own-pill-my">MIA ROSA</span>'
    elif own_raw == "FREE_AGENT":
        own_html = '<span class="q-own-pill q-own-pill-fa">SVINCOLATO</span>'
    elif own_raw.startswith("OWNED:"):
        opp_name = own_raw.split(":", 1)[1].strip() or "AVV."
        own_html = f'<span class="q-own-pill q-own-pill-opp">{html.escape(opp_name)}</span>'

    pv_html = f' &middot; PV {int(pv_val)}' if pv_val is not None else ""

    def _tone_cls(tone: str) -> str:
        t = str(tone or "white").strip().lower()
        if t == "emerald":
            return " q-val-emerald"
        if t == "rose":
            return " q-val-rose"
        if t == "amber":
            return " q-val-amber"
        if t == "muted":
            return " q-val-muted"
        return ""

    b1_lbl, b1_val, b1_tone = box1
    b2_lbl, b2_val, b2_tone = box2
    b3_lbl, b3_val, b3_tone = box3
    active_cls = " q-scout-row-active" if is_selected else ""

    return (
        f'<div class="q-scout-row{active_cls}" style="border-left-color:{role_color};">'
        '<div class="q-scout-identity">'
        f'<div class="q-scout-avatar" style="border-color:{role_color}55;">{initials}</div>'
        '<div class="q-scout-meta">'
        '<div class="q-scout-name-line">'
        f'<span class="q-scout-name" title="{nome_esc}">{nome_esc}</span>'
        f"{own_html}"
        "</div>"
        f'<div class="q-scout-sub">{html.escape(r_key or "?")} &middot; {squadra_esc}{pv_html}</div>'
        "</div>"
        "</div>"
        '<div class="q-scout-stat-box">'
        f'<div class="q-scout-stat-val{_tone_cls(b1_tone)}">{html.escape(str(b1_val))}</div>'
        f'<div class="q-scout-stat-lbl">{html.escape(str(b1_lbl))}</div>'
        "</div>"
        '<div class="q-scout-stat-box">'
        f'<div class="q-scout-stat-val{_tone_cls(b2_tone)}">{html.escape(str(b2_val))}</div>'
        f'<div class="q-scout-stat-lbl">{html.escape(str(b2_lbl))}</div>'
        "</div>"
        '<div class="q-scout-main-box">'
        f'<div class="q-scout-main-val{_tone_cls(b3_tone)}">{html.escape(str(b3_val))}</div>'
        f'<div class="q-scout-main-lbl">{html.escape(str(b3_lbl))}</div>'
        "</div>"
        "</div>"
    )


def build_team_needs_strip_html(my_needs: Mapping[str, Any]) -> str:
    """Costruisce la striscia OLED `Mappa Reparti Tua Rosa` (P, D, C, A)."""
    role_meta = (
        ("P", "Portieri"),
        ("D", "Difensori"),
        ("C", "Centrocampisti"),
        ("A", "Attaccanti"),
    )
    status_cfg = {
        "SURPLUS": ("SURPLUS", "q-tf-status-surplus"),
        "BALANCED": ("EQUILIBRATO", "q-tf-status-balanced"),
        "NEED": ("BISOGNO", "q-tf-status-need"),
    }
    cards: list[str] = []
    for r_key, r_label in role_meta:
        info = my_needs.get(r_key, {}) if isinstance(my_needs, Mapping) else {}
        st_raw = str(info.get("status", "BALANCED")).upper()
        st_label, st_cls = status_cfg.get(st_raw, ("EQUILIBRATO", "q-tf-status-balanced"))
        delta = float(info.get("delta_vs_league", 0.0) or 0.0)
        if abs(delta) < 0.005:
            delta_str = "0.00 xFM vs lega"
            delta_color = "#9CA3AF"
        elif delta > 0:
            delta_str = f"+{delta:.2f} xFM vs lega"
            delta_color = "#4ADE80"
        else:
            delta_str = f"{delta:.2f} xFM vs lega"
            delta_color = "#FBBF24"
        r_color = ROLE_COLORS.get(r_key, "#8B92A0")
        cards.append(
            f'<div class="q-tf-need-card" style="border-left-color:{r_color};">'
            '<div class="q-tf-need-top">'
            f'<span class="q-tf-need-role">{r_key} &middot; {html.escape(r_label)}</span>'
            f'<span class="q-tf-need-status {st_cls}">{st_label}</span>'
            "</div>"
            f'<div class="q-tf-need-delta" style="color:{delta_color};">{html.escape(delta_str)}</div>'
            "</div>"
        )
    return f'<div class="q-tf-needs-grid">{"".join(cards)}</div>'


def build_trade_proposal_card_html(
    proposal: Mapping[str, Any],
    active_team: str = "",
) -> str:
    """Costruisce la card OLED per una proposta di scambio del Cercatore Win-Win."""
    _ = active_team
    opp = html.escape(str(proposal.get("opponent", "Avversario")))
    t_type = str(proposal.get("trade_type", "1v1")).lower()
    type_label = "2 vs 2" if t_type == "2v2" else "1 vs 1"
    tag = str(proposal.get("tag", "OPPORTUNITÀ")).upper()
    if tag == "WIN-WIN":
        tag_cls = "q-tf-tag-winwin"
        card_extra = " q-tf-card-winwin"
    elif tag == "UPGRADE XI":
        tag_cls = "q-tf-tag-upgrade"
        card_extra = ""
    else:
        tag_cls = "q-tf-tag-opp"
        card_extra = ""

    ww_score = float(proposal.get("win_win_score", 0.0) or 0.0)
    my_delta = float(proposal.get("my_xi_delta", 0.0) or 0.0)
    opp_delta = float(proposal.get("opp_xi_delta", 0.0) or 0.0)
    fair = float(proposal.get("fairness_score", 0.0) or 0.0)
    reason = html.escape(str(proposal.get("reason", "") or ""))

    def _render_players(plist: Sequence[Mapping[str, Any]]) -> str:
        rows_html: list[str] = []
        for p in plist:
            r_k = str(p.get("ruolo", "")).upper()
            r_col = ROLE_COLORS.get(r_k, "#8B92A0")
            nm = html.escape(str(p.get("nome", "—")))
            club = html.escape(str(p.get("squadra", "")))
            xfm = float(p.get("xFM", p.get("score", 0.0)) or 0.0)
            club_html = f'<span class="q-tf-player-club">{club}</span>' if club else ""
            rows_html.append(
                '<div class="q-tf-player-line">'
                '<div class="q-tf-player-left">'
                f'<span class="q-tf-role-dot" style="background:{r_col};">{html.escape(r_k or "?")}</span>'
                f'<span class="q-tf-player-name" title="{nm}">{nm}</span>'
                f"{club_html}"
                "</div>"
                f'<span class="q-tf-player-xfm">xFM {xfm:.2f}</span>'
                "</div>"
            )
        return "".join(rows_html)

    my_cls = " q-tf-kpi-pos" if my_delta > 0 else (" q-tf-kpi-neg" if my_delta < 0 else "")
    opp_cls = " q-tf-kpi-pos" if opp_delta > 0 else (" q-tf-kpi-neg" if opp_delta < 0 else "")
    give_html = _render_players(proposal.get("give", []))
    rec_html = _render_players(proposal.get("receive", []))
    reason_html = f'<div class="q-tf-reason">{reason}</div>' if reason else ""

    return (
        f'<div class="q-tf-card{card_extra}">'
        '<div class="q-tf-card-head">'
        '<div class="q-tf-head-left">'
        f'<span class="q-tf-opp-name">vs {opp}</span>'
        '<span class="q-tf-badges">'
        f'<span class="q-tf-type-pill">{type_label}</span>'
        f'<span class="{tag_cls}">{html.escape(tag)}</span>'
        "</span>"
        "</div>"
        f'<span class="q-tf-score">Win-Win {ww_score:.0f}/100</span>'
        "</div>"
        '<div class="q-tf-body">'
        '<div>'
        '<div class="q-tf-side-title" style="color:#FB7185;">TU CEDI</div>'
        f"{give_html}"
        "</div>"
        '<div class="q-tf-arrow">&rarr;</div>'
        '<div>'
        '<div class="q-tf-side-title" style="color:#4ADE80;">TU RICEVI</div>'
        f"{rec_html}"
        "</div>"
        "</div>"
        '<div class="q-tf-kpis">'
        f'<span class="q-tf-kpi-pill{my_cls}">Tuo XI: {my_delta:+.2f} xFM</span>'
        f'<span class="q-tf-kpi-pill{opp_cls}">Suo XI: {opp_delta:+.2f} xFM</span>'
        f'<span class="q-tf-kpi-pill">Equit&agrave;: {fair:.0f}/100</span>'
        "</div>"
        f"{reason_html}"
        "</div>"
    )


def build_opponents_table_html(
    auction_state: Mapping[str, Any],
    focus_role: str = "A",
    my_hard_cap: int = 0,
) -> str:
    """Costruisce la tabella OLED `Tabellone Avversari` (crediti, hard cap e slot rimasti per ruolo)."""
    role_order = ("P", "D", "C", "A")
    r_focus = str(focus_role or "A").strip().upper()
    if r_focus not in role_order:
        r_focus = "A"

    raw_slots = auction_state.get("target_slots") or {"P": 3, "D": 8, "C": 8, "A": 6}
    targets = {r: max(0, int(raw_slots.get(r, 0) or 0)) for r in role_order}
    total_target = sum(targets.values()) or 25

    my_name = str(auction_state.get("team_name", "Tu") or "Tu").strip()
    my_rem = max(0, int(auction_state.get("remaining_credits", 0) or 0))
    my_taken_by_role = {r: 0 for r in role_order}
    for pk in auction_state.get("picks", []) or []:
        pr = str(pk.get("ruolo") or pk.get("R") or "").strip().upper()
        if pr in my_taken_by_role:
            my_taken_by_role[pr] += 1
    my_left_by_role = {r: max(0, targets[r] - my_taken_by_role[r]) for r in role_order}
    my_taken_total = sum(my_taken_by_role.values())
    my_left_total = sum(my_left_by_role.values())
    eff_my_cap = (
        int(my_hard_cap)
        if my_hard_cap > 0
        else (0 if my_left_total <= 0 else max(1, my_rem - max(0, my_left_total - 1)))
    )

    def _slot_td(left: int, role_k: str) -> str:
        if left <= 0:
            return '<td class="num q-opp-slot-zero">0</td>'
        cls = "num q-opp-slot-focus" if role_k == r_focus else "num"
        return f'<td class="{cls}">{left}</td>'

    rows_html: list[str] = [
        '<tr class="q-opp-row-me">'
        f'<td>{html.escape(my_name)}<span class="q-opp-tu-badge">TU</span></td>'
        f'<td class="num">{my_rem} cr</td>'
        f'<td class="num">{eff_my_cap} cr</td>'
        f'<td class="num">{my_taken_total}/{total_target}</td>'
        + "".join(_slot_td(my_left_by_role[r], r) for r in role_order)
        + "</tr>"
    ]

    opps = auction_state.get("opponents") or {}
    opp_rows: list[dict[str, Any]] = []
    if isinstance(opps, Mapping):
        for k, o_entry in opps.items():
            if not isinstance(o_entry, Mapping):
                continue
            o_name = str(o_entry.get("name") or k).strip()
            o_rem = max(0, int(o_entry.get("remaining_credits", 0) or 0))
            o_taken_by_role = {r: 0 for r in role_order}
            for pk in o_entry.get("picks", []) or []:
                pr = str(pk.get("role") or pk.get("ruolo") or "").strip().upper()
                if pr in o_taken_by_role:
                    o_taken_by_role[pr] += 1
            o_left_by_role = {r: max(0, targets[r] - o_taken_by_role[r]) for r in role_order}
            o_taken_total = sum(o_taken_by_role.values())
            o_left_total = sum(o_left_by_role.values())
            o_cap = 0 if o_left_total <= 0 else max(1, o_rem - max(0, o_left_total - 1))
            opp_rows.append(
                {
                    "name": o_name,
                    "rem": o_rem,
                    "cap": o_cap,
                    "taken_total": o_taken_total,
                    "left_by_role": o_left_by_role,
                    "threat": (o_cap > eff_my_cap and o_left_by_role.get(r_focus, 0) >= 1),
                }
            )

    opp_rows.sort(key=lambda x: (-int(x["cap"]), -int(x["rem"]), str(x["name"])))
    for r_info in opp_rows:
        cap_cls = "num q-opp-cap-threat" if r_info["threat"] else "num"
        cap_txt = f"{r_info['cap']} cr" + (" !" if r_info["threat"] else "")
        rows_html.append(
            "<tr>"
            f'<td>{html.escape(r_info["name"])}</td>'
            f'<td class="num">{r_info["rem"]} cr</td>'
            f'<td class="{cap_cls}">{cap_txt}</td>'
            f'<td class="num">{r_info["taken_total"]}/{total_target}</td>'
            + "".join(_slot_td(r_info["left_by_role"][r], r) for r in role_order)
            + "</tr>"
        )

    role_headers = "".join(
        f'<th class="num" style="color:{ROLE_COLORS.get(r, "#8B92A0")};">'
        f'{r}{"*" if r == r_focus else ""}</th>'
        for r in role_order
    )
    return (
        '<div class="q-opp-table-wrap">'
        '<table class="q-opp-table">'
        "<thead><tr>"
        "<th>Squadra</th>"
        '<th class="num">Crediti</th>'
        '<th class="num">Hard Cap</th>'
        '<th class="num">Presi</th>'
        f"{role_headers}"
        "</tr></thead>"
        f'<tbody>{"".join(rows_html)}</tbody>'
        "</table>"
        "</div>"
    )
