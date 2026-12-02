"""Modulo matchup weekend: calendario/quote, moltiplicatori ruolo-specifici e p_voto."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from engine.ingestion import (
    DATA_RAW_DIR,
    DEFAULT_CALENDARIO_QUOTE_PATH,
    SERIE_A_DEFAULT_AVG_GOALS,
    _normalize_team,
    canonical_team_name,
    fetch_fotmob_fixtures_and_table,
    parse_fotmob_fixtures_and_table,
)
from engine.injuries import (
    DOUBTFUL_P_VOTO_CAP,
    STATO_DISPONIBILE,
    STATO_IN_DUBBIO,
    format_injury_badge,
    normalize_injury_status,
)
from engine.metrics import detect_current_matchday
from engine.probabili import classify_titolarita_tag

logger = logging.getLogger(__name__)

DEFAULT_CALENDARIO_PATH: Path = DEFAULT_CALENDARIO_QUOTE_PATH
DEFAULT_PROBABILI_PATH: Path = DATA_RAW_DIR / "probabili_weekend.json"

MULTIPLIER_MIN: float = 0.85
MULTIPLIER_MAX: float = 1.15
DEFAULT_P_VOTO_CAP: float = 0.95
BASE_LAMBDA: float = SERIE_A_DEFAULT_AVG_GOALS
BASE_CLEAN_SHEET_PROB: float = math.exp(-BASE_LAMBDA)
OVER25_TYPICAL_OVERROUND: float = 1.05

MATCHUP_AUTO_LABEL: str = "Auto"
MATCHUP_DIFFICULTY_PRESETS: dict[str, float | None] = {
    MATCHUP_AUTO_LABEL: None,
    "Facile (1.10)": 1.10,
    "Medio-Facile (1.05)": 1.05,
    "Neutro (1.00)": 1.00,
    "Medio-Difficile (0.95)": 0.95,
    "Difficile (0.90)": 0.90,
}

__all__ = [
    "DEFAULT_CALENDARIO_PATH",
    "DEFAULT_PROBABILI_PATH",
    "MULTIPLIER_MIN",
    "MULTIPLIER_MAX",
    "MATCHUP_AUTO_LABEL",
    "MATCHUP_DIFFICULTY_PRESETS",
    "fetch_fotmob_fixtures_and_table",
    "parse_fotmob_fixtures_and_table",
    "load_calendario_quote",
    "get_calendario_metadata",
    "invert_over25_to_total_lambda",
    "odds_to_expected_goals",
    "compute_role_matchup_multiplier",
    "load_probabili_weekend",
    "load_matchup_overrides",
    "load_matchup_preset_labels",
    "save_probabili_weekend",
    "enrich_with_matchup",
]


def _safe_float(val: Any) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return float("nan")
    try:
        out = float(str(val).strip().replace(",", "."))
        return out if np.isfinite(out) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _resolve_override_value(raw_val: Any) -> float | None:
    """Interpreta un override matchup salvato (etichetta preset o float); `None` se `'Auto'`."""
    if raw_val is None:
        return None
    if isinstance(raw_val, str):
        cleaned = raw_val.strip()
        if not cleaned or cleaned.lower() == MATCHUP_AUTO_LABEL.lower():
            return None
        if cleaned in MATCHUP_DIFFICULTY_PRESETS:
            return MATCHUP_DIFFICULTY_PRESETS[cleaned]
        parsed = _safe_float(cleaned)
        return float(np.clip(parsed, MULTIPLIER_MIN, MULTIPLIER_MAX)) if np.isfinite(parsed) else None
    parsed = _safe_float(raw_val)
    return float(np.clip(parsed, MULTIPLIER_MIN, MULTIPLIER_MAX)) if np.isfinite(parsed) else None


def load_calendario_quote(
    path: Path | str = DEFAULT_CALENDARIO_PATH,
) -> pd.DataFrame:
    """Carica il calendario/quote della giornata se presente (`DataFrame` vuoto altrimenti).

    Formati CSV supportati:
      - Formato match-level (FotMob + quote opzionali):
        `Giornata,Casa,Trasferta,Data_Ora,lambda_casa,lambda_trasferta,quota_1,quota_X,quota_2,quota_over25,fonte`
      - Formato legacy team-level:
        `Squadra,Avversario,Casa,Quota_1,Quota_X,Quota_2` o `moltiplicatore_matchup` o `Difficolta`.
    """
    file_path = Path(path)
    if not file_path.exists():
        return pd.DataFrame()

    try:
        df = pd.read_csv(file_path)
    except Exception as exc:
        logger.warning("Impossibile leggere %s (%s): uso moltiplicatore 1.0", file_path, exc)
        return pd.DataFrame()

    if df.empty:
        return pd.DataFrame()

    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    if {"Casa", "Trasferta"}.issubset(df.columns):
        df["Casa"] = df["Casa"].fillna("").astype(str).map(canonical_team_name)
        df["Trasferta"] = df["Trasferta"].fillna("").astype(str).map(canonical_team_name)
        return df

    if "Squadra" in df.columns:
        df["Squadra_norm"] = df["Squadra"].astype(str).map(_normalize_team)
        return df

    return pd.DataFrame()


def get_calendario_metadata(
    calendario_df: pd.DataFrame | None = None,
    calendario_path: Path | str = DEFAULT_CALENDARIO_PATH,
) -> dict[str, Any]:
    """Restituisce metadati puliti sul calendario matchup caricato (per CLI e UI)."""
    cal = calendario_df if calendario_df is not None else load_calendario_quote(calendario_path)
    if cal.empty:
        return {"disponibile": False, "giornata": None, "num_partite": 0, "fonte": ""}

    giornata: int | None = None
    if "Giornata" in cal.columns:
        g_vals = pd.to_numeric(cal["Giornata"], errors="coerce").dropna()
        if not g_vals.empty:
            giornata = int(g_vals.iloc[0])

    fonte = ""
    if "fonte" in cal.columns and cal["fonte"].notna().any():
        sources = sorted({str(v).strip() for v in cal["fonte"].dropna() if str(v).strip()})
        if "quote_manuali" in sources and "fotmob" in sources:
            fonte = "FotMob + Quote"
        elif "quote_manuali" in sources:
            fonte = "Quote Manuali"
        elif "fotmob" in sources:
            fonte = "FotMob"
        else:
            fonte = ", ".join(sources)
    else:
        fonte = "CSV"

    num_partite = (
        len(cal)
        if {"Casa", "Trasferta"}.issubset(cal.columns)
        else max(1, len(cal) // 2)
    )
    return {
        "disponibile": True,
        "giornata": giornata,
        "num_partite": int(num_partite),
        "fonte": fonte,
    }


def invert_over25_to_total_lambda(p_over25: float) -> float:
    """Inverte `P(Poisson(T) >= 3) = 1 - exp(-T) * (1 + T + T^2 / 2)` tramite bisezione."""
    target = float(np.clip(p_over25, 0.05, 0.95))
    lo, hi = 0.40, 7.00
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        p_mid = 1.0 - math.exp(-mid) * (1.0 + mid + 0.5 * mid * mid)
        if p_mid < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def odds_to_expected_goals(
    quota_1: float,
    quota_x: float,
    quota_2: float,
    quota_over25: float | None = None,
) -> tuple[float, float]:
    """Deriva `(lambda_casa, lambda_trasferta)` impliciti da quote 1X2 e opzionale Over 2.5.

    Rimuove l'aggio bookmaker normalizzando `1/q` e risolve i gol totali attesi via Poisson.
    """
    q1, qx, q2 = float(quota_1), float(quota_x), float(quota_2)
    if not (q1 > 1.0 and qx > 1.0 and q2 > 1.0):
        return BASE_LAMBDA, BASE_LAMBDA

    inv_sum = (1.0 / q1) + (1.0 / qx) + (1.0 / q2)
    p1 = (1.0 / q1) / inv_sum
    px = (1.0 / qx) / inv_sum
    p2 = (1.0 / q2) / inv_sum

    q_o25 = _safe_float(quota_over25)
    if np.isfinite(q_o25) and q_o25 > 1.0:
        p_over = float(np.clip((1.0 / q_o25) / OVER25_TYPICAL_OVERROUND, 0.12, 0.88))
        total_lam = invert_over25_to_total_lambda(p_over)
    else:
        # Stima dei gol totali dalla probabilità di pareggio (più basso px -> match più aperto)
        total_lam = float(np.clip(2.60 - 3.0 * (px - 0.27), 1.85, 3.40))

    share_home = float(np.clip(0.50 + 0.45 * (p1 - p2), 0.15, 0.85))
    lam_home = float(np.clip(total_lam * share_home, 0.30, 4.00))
    lam_away = float(np.clip(total_lam * (1.0 - share_home), 0.30, 4.00))
    return round(lam_home, 3), round(lam_away, 3)


def compute_role_matchup_multiplier(
    lambda_for: float,
    lambda_against: float,
    role: str,
) -> float:
    """Calcola `moltiplicatore_matchup` ruolo-specifico in `[0.85, 1.15]` (centrato su `1.00`).

    - `P`: guidato dalla probabilità clean sheet `exp(-lambda_against)` vs media lega (`1.30`).
    - `D`: mix 65% solidità difensiva (`lambda_against` basso) + 35% dominio (`lambda_for - lambda_against`).
    - `C`: mix 75% produzione offensiva (`lambda_for` alto) + 25% dominio.
    - `A`: mix 90% produzione offensiva (`lambda_for` alto) + 10% dominio.
    """
    if not (np.isfinite(lambda_for) and np.isfinite(lambda_against)):
        return 1.0

    lf = max(float(lambda_for), 0.0)
    la = max(float(lambda_against), 0.0)

    off_sig = (lf - BASE_LAMBDA) / BASE_LAMBDA
    p_cs = math.exp(-la)
    def_sig = (p_cs - BASE_CLEAN_SHEET_PROB) / BASE_CLEAN_SHEET_PROB
    dom_sig = (lf - la) / BASE_LAMBDA

    role_u = str(role).strip().upper()
    if role_u == "P":
        raw_mult = 1.0 + 0.14 * def_sig
    elif role_u == "D":
        raw_mult = 1.0 + 0.12 * (0.65 * def_sig + 0.35 * dom_sig)
    elif role_u == "C":
        raw_mult = 1.0 + 0.13 * (0.75 * off_sig + 0.25 * dom_sig)
    elif role_u == "A":
        raw_mult = 1.0 + 0.14 * (0.90 * off_sig + 0.10 * dom_sig)
    else:
        raw_mult = 1.0 + 0.12 * dom_sig

    return round(float(np.clip(raw_mult, MULTIPLIER_MIN, MULTIPLIER_MAX)), 4)


def _read_probabili_raw(path: Path | str = DEFAULT_PROBABILI_PATH) -> dict[str, Any]:
    file_path = Path(path)
    if not file_path.exists():
        return {}
    try:
        raw = json.loads(file_path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Impossibile leggere %s (%s): uso fallback weekend", file_path, exc)
        return {}
    if not isinstance(raw, dict):
        return {}
    source = raw.get("giocatori", raw) if isinstance(raw.get("giocatori"), dict) else raw
    return source if isinstance(source, dict) else {}


def load_probabili_weekend(
    path: Path | str = DEFAULT_PROBABILI_PATH,
) -> dict[str, float]:
    """Carica le probabilità di voto `p_voto` da `probabili_weekend.json` (se presente).

    Supporta sia dizionario piatto `{"Nome": 0.85}` sia annidato
    `{"giocatori": {"Nome": {"p_voto": 0.85}}}` o `{"Nome": {"p_voto": 0.85, "matchup_override": ...}}`.
    """
    source = _read_probabili_raw(path)
    parsed: dict[str, float] = {}
    for key, val in source.items():
        raw_p = val.get("p_voto") if isinstance(val, dict) else val
        p_float = _safe_float(raw_p)
        if np.isfinite(p_float):
            if p_float > 1.0:
                p_float = p_float / 100.0
            parsed[str(key).strip()] = float(np.clip(p_float, 0.0, 1.0))
    return parsed


def load_matchup_overrides(
    path: Path | str = DEFAULT_PROBABILI_PATH,
) -> dict[str, float]:
    """Carica eventuali override manuali del moltiplicatore da `probabili_weekend.json`.

    Ignora le voci impostate su `'Auto'` o `None`.
    """
    source = _read_probabili_raw(path)
    overrides: dict[str, float] = {}
    for key, val in source.items():
        if not isinstance(val, dict):
            continue
        raw_ov = val.get("matchup_override")
        if raw_ov is None:
            raw_ov = val.get("moltiplicatore_matchup")
        resolved = _resolve_override_value(raw_ov)
        if resolved is not None:
            overrides[str(key).strip()] = resolved
    return overrides


def load_matchup_preset_labels(
    path: Path | str = DEFAULT_PROBABILI_PATH,
) -> dict[str, str]:
    """Carica le etichette preset salvate (`'Auto'` o preset manuale) per la UI Tab 3."""
    source = _read_probabili_raw(path)
    labels: dict[str, str] = {}
    for key, val in source.items():
        if not isinstance(val, dict):
            continue
        raw_ov = val.get("matchup_override")
        if raw_ov is None:
            raw_ov = val.get("moltiplicatore_matchup")
        if raw_ov is None:
            continue
        if isinstance(raw_ov, str) and raw_ov.strip() in MATCHUP_DIFFICULTY_PRESETS:
            labels[str(key).strip()] = raw_ov.strip()
        else:
            resolved = _resolve_override_value(raw_ov)
            if resolved is not None:
                best = min(
                    (k for k, v in MATCHUP_DIFFICULTY_PRESETS.items() if v is not None),
                    key=lambda k: abs(float(MATCHUP_DIFFICULTY_PRESETS[k]) - resolved),
                )
                labels[str(key).strip()] = best
    return labels


def save_probabili_weekend(
    probabili: dict[str, float],
    path: Path | str = DEFAULT_PROBABILI_PATH,
    matchup_overrides: dict[str, str | float | None] | None = None,
) -> Path:
    """Salva `p_voto` (e opzionali override matchup diversi da `'Auto'`) in `probabili_weekend.json`."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    cleaned_p: dict[str, float] = {}
    for name, val in probabili.items():
        p_float = _safe_float(val)
        if not np.isfinite(p_float):
            continue
        if p_float > 1.0:
            p_float = p_float / 100.0
        cleaned_p[str(name).strip()] = round(float(np.clip(p_float, 0.0, 1.0)), 4)

    cleaned_ov: dict[str, str | float] = {}
    if matchup_overrides:
        for name, raw_ov in matchup_overrides.items():
            resolved = _resolve_override_value(raw_ov)
            if resolved is None:
                continue
            k_clean = str(name).strip()
            if isinstance(raw_ov, str) and raw_ov.strip() in MATCHUP_DIFFICULTY_PRESETS:
                cleaned_ov[k_clean] = raw_ov.strip()
            else:
                cleaned_ov[k_clean] = round(resolved, 4)

    all_keys = sorted(set(cleaned_p) | set(cleaned_ov), key=str.lower)
    if not cleaned_ov:
        payload: dict[str, Any] = {k: cleaned_p[k] for k in all_keys if k in cleaned_p}
    else:
        payload = {}
        for k in all_keys:
            entry: dict[str, Any] = {}
            if k in cleaned_p:
                entry["p_voto"] = cleaned_p[k]
            entry["matchup_override"] = cleaned_ov.get(k, MATCHUP_AUTO_LABEL)
            payload[k] = entry

    file_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return file_path


def _extract_row_lambdas(row: dict[str, Any], is_home: bool) -> tuple[float, float] | None:
    """Estrae `(lambda_for, lambda_against)` da una riga calendario (priorità quote 1X2/Over2.5 -> lambda FotMob)."""
    q1 = _safe_float(row.get("quota_1", row.get("Quota_1")))
    qx = _safe_float(row.get("quota_X", row.get("Quota_X", row.get("quota_x"))))
    q2 = _safe_float(row.get("quota_2", row.get("Quota_2")))
    qo25 = _safe_float(row.get("quota_over25", row.get("Quota_Over25", row.get("quota_o25"))))

    if np.isfinite(q1) and np.isfinite(qx) and np.isfinite(q2) and q1 > 1.0 and qx > 1.0 and q2 > 1.0:
        lam_h, lam_a = odds_to_expected_goals(
            q1, qx, q2, quota_over25=qo25 if np.isfinite(qo25) else None
        )
        return (lam_h, lam_a) if is_home else (lam_a, lam_h)

    lam_h = _safe_float(row.get("lambda_casa"))
    lam_a = _safe_float(row.get("lambda_trasferta"))
    if np.isfinite(lam_h) and np.isfinite(lam_a):
        return (lam_h, lam_a) if is_home else (lam_a, lam_h)

    return None


def _compute_legacy_team_multiplier(row: dict[str, Any], role: str) -> float:
    """Calcola `moltiplicatore_matchup` da una riga CSV in formato legacy (`Squadra`, `Casa`, ...)."""
    direct = _safe_float(row.get("moltiplicatore_matchup"))
    if np.isfinite(direct):
        return float(np.clip(direct, MULTIPLIER_MIN, MULTIPLIER_MAX))

    casa_raw = row.get("Casa", True)
    is_home = (
        bool(casa_raw)
        if not isinstance(casa_raw, str)
        else casa_raw.strip().lower() in ("1", "true", "s", "si", "casa", "h")
    )

    lambdas = _extract_row_lambdas(row, is_home=is_home)
    if lambdas is not None:
        return compute_role_matchup_multiplier(lambdas[0], lambdas[1], role)

    q_win = _safe_float(row.get("Quota_Vittoria"))
    if np.isfinite(q_win) and q_win > 1.0:
        p_win = 1.0 / q_win
        sensitivity = 0.35 if role == "P" else 0.30
        home_adj = 0.02 if is_home else -0.02
        return float(np.clip(1.0 + sensitivity * (p_win - 0.38) + home_adj, MULTIPLIER_MIN, MULTIPLIER_MAX))

    diff = _safe_float(row.get("Difficolta"))
    if np.isfinite(diff):
        return float(np.clip(1.0 + 0.06 * (3.0 - diff), MULTIPLIER_MIN, MULTIPLIER_MAX))

    return 1.0


def _build_team_matchup_lookup(cal: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Costruisce la mappa `{team_norm: info_partita}` sia per CSV match-level che legacy."""
    lookup: dict[str, dict[str, Any]] = {}
    if cal.empty:
        return lookup

    if {"Casa", "Trasferta"}.issubset(cal.columns):
        for rec in cal.to_dict(orient="records"):
            home_name = canonical_team_name(str(rec.get("Casa", "")).strip())
            away_name = canonical_team_name(str(rec.get("Trasferta", "")).strip())
            if not home_name or not away_name:
                continue

            home_norm = _normalize_team(home_name)
            away_norm = _normalize_team(away_name)

            lam_home_pair = _extract_row_lambdas(rec, is_home=True)
            lam_away_pair = _extract_row_lambdas(rec, is_home=False)

            lookup[home_norm] = {
                "mode": "match",
                "avversario": f"vs {away_name} (C)",
                "lambdas": lam_home_pair,
                "raw": rec,
            }
            lookup[away_norm] = {
                "mode": "match",
                "avversario": f"@ {home_name} (T)",
                "lambdas": lam_away_pair,
                "raw": rec,
            }
        return lookup

    if "Squadra" in cal.columns:
        for rec in cal.to_dict(orient="records"):
            team_norm = _normalize_team(str(rec.get("Squadra", "")))
            if not team_norm:
                continue
            opp_raw = rec.get("Avversario", "")
            opp_str = "" if pd.isna(opp_raw) else str(opp_raw).strip()
            casa_raw = rec.get("Casa", True)
            is_home = (
                bool(casa_raw)
                if not isinstance(casa_raw, str)
                else casa_raw.strip().lower() in ("1", "true", "s", "si", "casa", "h")
            )
            if opp_str:
                opp_canon = canonical_team_name(opp_str)
                opp_label = f"vs {opp_canon} (C)" if is_home else f"@ {opp_canon} (T)"
            else:
                opp_label = "—"
            lookup[team_norm] = {
                "mode": "legacy",
                "avversario": opp_label,
                "raw": rec,
            }
    return lookup


def enrich_with_matchup(
    listone_df: pd.DataFrame,
    calendario_path: Path | str = DEFAULT_CALENDARIO_PATH,
    probabili_path: Path | str = DEFAULT_PROBABILI_PATH,
    calendario_df: pd.DataFrame | None = None,
    probabili_override: dict[str, float] | None = None,
    multiplier_override: dict[str, float | str | None] | None = None,
    current_g: int | None = None,
) -> pd.DataFrame:
    """Arricchisce il master listone con `avversario`, `moltiplicatore_auto`, `moltiplicatore_matchup`, `xFM_match` e `p_voto`.

    Formule:
      - `moltiplicatore_auto`: calcolato dal matchup ruolo-specifico in `[0.85, 1.15]` (fallback `1.0`).
      - `moltiplicatore_matchup`: uguale a `moltiplicatore_auto`, oppure sostituito dall'override
        manuale (da `probabili_weekend.json` o `multiplier_override`) solo se diverso da `'Auto'`.
      - `xFM_match = (0.75 * xFM + 0.25 * Forma_grezza) * moltiplicatore_matchup`.
      - `p_voto` in `[0.0, 1.0]`: valore da `probabili_weekend.json` / override,
        altrimenti `0.0` se `PV == 0` e `min(0.95, PV / max(G, 1))` altrimenti.
    """
    df = listone_df.copy()
    pv_col = "PV" if "PV" in df.columns else "Pv"
    g = detect_current_matchday(df) if current_g is None else max(int(current_g), 1)

    cal = calendario_df.copy() if calendario_df is not None else load_calendario_quote(calendario_path)
    cal_by_team = _build_team_matchup_lookup(cal)

    probabili = load_probabili_weekend(probabili_path)
    if probabili_override:
        for k, v in probabili_override.items():
            p_val = _safe_float(v)
            if not np.isfinite(p_val):
                continue
            if p_val > 1.0:
                p_val /= 100.0
            probabili[str(k).strip()] = float(np.clip(p_val, 0.0, 1.0))

    probabili_lower = {k.lower(): v for k, v in probabili.items()}

    # Override manuali salvati in probabili_weekend.json (solo se diversi da 'Auto')
    saved_mult_ov = load_matchup_overrides(probabili_path)
    mult_ov: dict[str, float] = dict(saved_mult_ov)
    mult_ov_lower: dict[str, float] = {k.lower(): v for k, v in saved_mult_ov.items()}

    # Override runtime passati dalla UI/chiamante (hanno priorità)
    if multiplier_override is not None:
        for k, raw_v in multiplier_override.items():
            k_clean = str(k).strip()
            resolved = _resolve_override_value(raw_v)
            if resolved is None:
                # Esplicitamente 'Auto' -> rimuove eventuale override salvato su disco
                mult_ov.pop(k_clean, None)
                mult_ov_lower.pop(k_clean.lower(), None)
            else:
                mult_ov[k_clean] = resolved
                mult_ov_lower[k_clean.lower()] = resolved

    n = len(df)
    auto_multipliers = np.ones(n, dtype=float)
    multipliers = np.ones(n, dtype=float)
    opponents: list[str] = ["—"] * n
    p_voto_arr = np.zeros(n, dtype=float)
    stati_inf: list[str] = [STATO_DISPONIBILE] * n
    stops_inf = np.zeros(n, dtype=int)
    badges_inf: list[str] = ["✅"] * n
    tit_tags: list[str] = [""] * n

    pv_vals = pd.to_numeric(df[pv_col], errors="coerce").fillna(0).to_numpy(dtype=float)
    has_p_voto_auto = "p_voto_auto" in df.columns
    p_auto_vals = (
        pd.to_numeric(df["p_voto_auto"], errors="coerce").to_numpy(dtype=float)
        if has_p_voto_auto
        else np.full(n, np.nan, dtype=float)
    )
    xfm_vals = pd.to_numeric(df["xFM"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    forma_grezza_vals = (
        pd.to_numeric(df["Forma_grezza"], errors="coerce").fillna(df["xFM"]).to_numpy(dtype=float)
        if "Forma_grezza" in df.columns
        else xfm_vals.copy()
    )

    id_col_present = "Id" in df.columns

    for idx, row in enumerate(df.to_dict(orient="records")):
        team_norm = _normalize_team(str(row.get("Squadra", "")))
        role = str(row.get("R", "")).strip().upper()
        stato_i = normalize_injury_status(row.get("stato_infermeria"))
        raw_stop = _safe_float(row.get("giornate_stop"))
        stop_i = max(0, int(round(raw_stop))) if np.isfinite(raw_stop) else 0
        stati_inf[idx] = stato_i
        stops_inf[idx] = stop_i
        badges_inf[idx] = format_injury_badge(stato_i, stop_i)

        if team_norm in cal_by_team:
            info = cal_by_team[team_norm]
            opponents[idx] = str(info.get("avversario", "—"))
            if info["mode"] == "match":
                lam_pair = info.get("lambdas")
                if lam_pair is not None:
                    auto_multipliers[idx] = compute_role_matchup_multiplier(
                        lam_pair[0], lam_pair[1], role
                    )
            else:
                auto_multipliers[idx] = _compute_legacy_team_multiplier(info["raw"], role)

        multipliers[idx] = auto_multipliers[idx]

        nome = str(row.get("Nome", "")).strip()
        pid_str = str(int(row["Id"])) if id_col_present and pd.notna(row.get("Id")) else ""

        if nome in mult_ov:
            multipliers[idx] = mult_ov[nome]
        elif nome.lower() in mult_ov_lower:
            multipliers[idx] = mult_ov_lower[nome.lower()]

        # Gerarchia rigorosa p_voto:
        #   1. Override manuale (probabili_weekend.json / probabili_override)
        #   2. Infermeria / Squalifiche (stop >= 1 -> 0.0; In dubbio -> min(p_base, 0.35))
        #   3. p_voto_auto (se presente) altrimenti fallback PV / G
        if nome in probabili:
            p_voto_arr[idx] = probabili[nome]
        elif nome.lower() in probabili_lower:
            p_voto_arr[idx] = probabili_lower[nome.lower()]
        elif pid_str and pid_str in probabili:
            p_voto_arr[idx] = probabili[pid_str]
        else:
            pv_i = pv_vals[idx]
            if has_p_voto_auto and np.isfinite(p_auto_vals[idx]):
                p_default = float(np.clip(p_auto_vals[idx], 0.0, DEFAULT_P_VOTO_CAP))
            else:
                p_default = 0.0 if pv_i <= 0 else min(DEFAULT_P_VOTO_CAP, pv_i / float(max(g, 1)))
            if stop_i >= 1 or stato_i not in (STATO_DISPONIBILE, STATO_IN_DUBBIO):
                p_voto_arr[idx] = 0.0
            elif stato_i == STATO_IN_DUBBIO:
                p_voto_arr[idx] = min(p_default, DOUBTFUL_P_VOTO_CAP)
            else:
                p_voto_arr[idx] = p_default

        tit_tags[idx] = classify_titolarita_tag(p_voto_arr[idx])

    xfm_match = (0.75 * xfm_vals + 0.25 * forma_grezza_vals) * multipliers

    df["avversario"] = opponents
    df["Avversario"] = opponents
    df["moltiplicatore_auto"] = np.round(auto_multipliers, 4)
    df["moltiplicatore_matchup"] = np.round(multipliers, 4)
    df["xFM_match"] = np.round(xfm_match, 3)
    df["p_voto"] = np.round(np.clip(p_voto_arr, 0.0, 1.0), 4)
    df["stato_infermeria"] = stati_inf
    df["giornate_stop"] = stops_inf
    df["infermeria_badge"] = badges_inf
    df["titolarita_tag"] = tit_tags
    return df
