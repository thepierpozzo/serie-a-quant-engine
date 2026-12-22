"""Layer di ingestion dati per Serie A Quant Engine (modalità Classic)."""

from __future__ import annotations

import datetime as dt
import io
import json
import logging
import re
import time
import unicodedata
from pathlib import Path
from typing import Any, Sequence
from zoneinfo import ZoneInfo

import numpy as np
import openpyxl
import pandas as pd
import requests
from rapidfuzz import fuzz

logger = logging.getLogger(__name__)

CLASSIC_ROLES: frozenset[str] = frozenset({"P", "D", "C", "A"})

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DATA_ROSTERS_DIR = PROJECT_ROOT / "data" / "rosters"

DEFAULT_LISTONE_PATH = DATA_RAW_DIR / "listone_corrente.xlsx"
DEFAULT_STORICO_DIR = DATA_RAW_DIR / "storico_serie_a"
DEFAULT_VOTI_DIR = DATA_RAW_DIR / "voti_giornate"
DEFAULT_ROSE_PATH = DATA_RAW_DIR / "rose_lega.xlsx"
DEFAULT_UNDERSTAT_CACHE = DATA_RAW_DIR / "advanced_stats.csv"
DEFAULT_FOTMOB_CACHE = DATA_RAW_DIR / "fotmob_stats.csv"
DEFAULT_CALENDARIO_QUOTE_PATH = DATA_RAW_DIR / "calendario_quote.csv"
DEFAULT_FBREF_STATS_PATH = DATA_RAW_DIR / "fbref_stats.csv"
DEFAULT_FBREF_GK_PATH = DATA_RAW_DIR / "fbref_gk.csv"
DEFAULT_NAME_MAPPING_PATH = DATA_PROCESSED_DIR / "name_mapping.json"
DEFAULT_ROSTER_JSON_PATH = DATA_ROSTERS_DIR / "lega_principale.json"

FOTMOB_LEAGUE_ID: int = 55
FOTMOB_STATS_PAGE_URL_TEMPLATE: str = "https://www.fotmob.com/leagues/{league_id}/stats/serie"
FOTMOB_FIXTURES_PAGE_URL_TEMPLATE: str = "https://www.fotmob.com/leagues/{league_id}/fixtures/serie"
FOTMOB_TABLE_PAGE_URL_TEMPLATE: str = "https://www.fotmob.com/leagues/{league_id}/table/serie"
FOTMOB_CACHE_MAX_AGE_DAYS: int = 5
SERIE_A_DEFAULT_AVG_GOALS: float = 1.30
SERIE_A_HOME_FACTOR: float = 1.10
SERIE_A_AWAY_FACTOR: float = 0.90
CALENDARIO_QUOTE_COLS: tuple[str, ...] = (
    "Giornata",
    "Casa",
    "Trasferta",
    "Data_Ora",
    "lambda_casa",
    "lambda_trasferta",
    "quota_1",
    "quota_X",
    "quota_2",
    "quota_over25",
    "fonte",
)
FOTMOB_HTTP_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9,it;q=0.8",
}
FOTMOB_TARGET_STATS: tuple[str, ...] = (
    "mins_played",
    "expected_goals",
    "expected_assists",
    "goals",
    "goal_assist",
    "yellow_card",
    "red_card",
    "_goals_prevented",
    "goals_conceded",
    "total_att_assist",
)

LISTONE_INT_COLS: tuple[str, ...] = (
    "Id",
    "Pv",
    "Gf",
    "Gs",
    "Rp",
    "Rc",
    "R+",
    "R-",
    "Ass",
    "Amm",
    "Esp",
    "Au",
)
LISTONE_FLOAT_COLS: tuple[str, ...] = ("Mv", "Fm")

UNDERSTAT_REQUIRED_COLS: tuple[str, ...] = (
    "understat_id",
    "player_name",
    "team_title",
    "games",
    "time",
    "goals",
    "assists",
    "xG",
    "xA",
    "npxG",
    "xGA",
    "shots",
    "key_passes",
    "yellow_cards",
    "red_cards",
    "position",
    "xGChain",
    "xGBuildup",
)

UNDERSTAT_NUMERIC_COLS: tuple[str, ...] = (
    "games",
    "time",
    "goals",
    "assists",
    "xG",
    "xA",
    "npxG",
    "xGA",
    "shots",
    "key_passes",
    "yellow_cards",
    "red_cards",
    "xGChain",
    "xGBuildup",
)

# Normalizzazione nomi squadre tra Fantacalcio.it, Understat, FotMob e FBref
TEAM_ALIASES: dict[str, str] = {
    "ac milan": "milan",
    "inter": "inter",
    "internazionale": "inter",
    "inter milan": "inter",
    "fc internazionale": "inter",
    "hellas verona": "verona",
    "verona": "verona",
    "parma calcio 1913": "parma",
    "parma": "parma",
    "spal 2013": "spal",
    "ssc napoli": "napoli",
    "as roma": "roma",
    "ss lazio": "lazio",
    "us lecce": "lecce",
    "us sassuolo": "sassuolo",
    "como 1907": "como",
    "como": "como",
    "venezia fc": "venezia",
    "venezia": "venezia",
    "ac monza": "monza",
    "monza": "monza",
}

_EXTRA_ASCII_MAP = str.maketrans(
    {
        "ł": "l",
        "Ł": "L",
        "đ": "d",
        "Đ": "D",
        "ð": "d",
        "Ð": "D",
        "ø": "o",
        "Ø": "O",
        "ı": "i",
        "İ": "I",
        "ß": "ss",
        "æ": "ae",
        "Æ": "AE",
        "œ": "oe",
        "Œ": "OE",
        "þ": "th",
        "Þ": "TH",
    }
)


def _normalize_text(text: str) -> str:
    """Rimuove accenti, caratteri estesi, punteggiatura e normalizza in minuscolo."""
    if not text:
        return ""
    transliterated = str(text).translate(_EXTRA_ASCII_MAP)
    decomposed = unicodedata.normalize("NFKD", transliterated)
    ascii_str = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", ascii_str).lower()
    return re.sub(r"\s+", " ", cleaned).strip()


def normalize_player_name_key(name: str) -> str:
    """Normalizza un nome giocatore per join robusti tra fonti (FantaMaster ↔ Fantacalcio).

    Rimuove accenti, apostrofi (`N'Dicka` == `Ndicka`), punti finali sulle iniziali
    (`Martinez L.` == `Martinez L`), trattini e spazi doppi.
    """
    if not name or (isinstance(name, float) and pd.isna(name)):
        return ""
    transliterated = str(name).translate(_EXTRA_ASCII_MAP)
    decomposed = unicodedata.normalize("NFKD", transliterated)
    ascii_str = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    no_apostrophes = re.sub(r"['’`]", "", ascii_str)
    cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", no_apostrophes).lower()
    return re.sub(r"\s+", " ", cleaned).strip()


# Nomi canonici Fantacalcio.it per le squadre di Serie A
CANONICAL_SERIE_A_TEAMS: dict[str, str] = {
    "atalanta": "Atalanta",
    "bologna": "Bologna",
    "cagliari": "Cagliari",
    "como": "Como",
    "cremonese": "Cremonese",
    "empoli": "Empoli",
    "fiorentina": "Fiorentina",
    "frosinone": "Frosinone",
    "genoa": "Genoa",
    "inter": "Inter",
    "juventus": "Juventus",
    "lazio": "Lazio",
    "lecce": "Lecce",
    "milan": "Milan",
    "monza": "Monza",
    "napoli": "Napoli",
    "parma": "Parma",
    "pisa": "Pisa",
    "roma": "Roma",
    "salernitana": "Salernitana",
    "sassuolo": "Sassuolo",
    "torino": "Torino",
    "udinese": "Udinese",
    "venezia": "Venezia",
    "verona": "Verona",
}


def canonical_team_name(team: str) -> str:
    """Mappa un nome squadra (FotMob/Understat/FBref) sul nome canonico del listone Fantacalcio.it."""
    raw = str(team).strip()
    if not raw:
        return ""
    norm = _normalize_team(raw)
    return CANONICAL_SERIE_A_TEAMS.get(norm, raw)


def _normalize_team(team: str) -> str:
    """Normalizza il nome di una squadra Serie A per confronti cross-fonte."""
    norm = _normalize_text(team)
    return TEAM_ALIASES.get(norm, norm)


def _split_understat_teams(team_title: str) -> set[str]:
    """Gestisce giocatori trasferiti a gennaio (es. 'Milan,Roma')."""
    if not team_title or pd.isna(team_title):
        return set()
    return {_normalize_team(part) for part in str(team_title).split(",") if part.strip()}


def _parse_fantacalcio_name(name: str) -> tuple[str, list[str]]:
    """Separa cognome e iniziali nei nomi Fantacalcio.it.

    Esempi:
      - 'Martinez L.' -> ('martinez', ['l'])
      - 'Esposito F.P.' -> ('esposito', ['f', 'p'])
      - 'Milinkovic-Savic V.' -> ('milinkovic savic', ['v'])
      - 'Martinez Jo.' -> ('martinez', ['jo'])
      - 'Carlos Augusto' -> ('carlos augusto', [])
    """
    raw = str(name).strip()
    if not raw:
        return "", []

    tokens = raw.split()
    surname_tokens: list[str] = []
    initials: list[str] = []

    for tok in tokens:
        if "." in tok:
            # Gestisce 'L.', 'Jo.', 'F.P.', 'D.S.'
            parts = [p for p in tok.split(".") if p]
            for part in parts:
                norm_part = _normalize_text(part)
                if norm_part:
                    initials.append(norm_part)
        else:
            surname_tokens.append(tok)

    surname = _normalize_text(" ".join(surname_tokens))
    return surname, initials


_ROLE_ALIASES: dict[str, str] = {
    "P": "P",
    "POR": "P",
    "PORTIERE": "P",
    "D": "D",
    "DIF": "D",
    "DIFENSORE": "D",
    "C": "C",
    "CEN": "C",
    "CC": "C",
    "CENTROCAMPISTA": "C",
    "A": "A",
    "ATT": "A",
    "ATTACCANTE": "A",
}


def _parse_bool_flag(val: Any) -> bool:
    """Converte flag Excel testuali (`SI`/`NO`, `YES`/`NO`, `1`/`0`, bool) in booleano."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return False
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return val != 0
    s = _normalize_text(str(val))
    return s in ("si", "s", "yes", "y", "true", "1")


def _normalize_classic_role(raw: Any) -> str:
    """Normalizza un ruolo Classic (`P`, `D`, `C`, `A`) gestendo forme estese."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return ""
    key = str(raw).strip().upper()
    return _ROLE_ALIASES.get(key, key)


def _read_listone_raw_rows(source: Path | str | bytes | Any) -> tuple[str, pd.DataFrame]:
    """Legge il titolo in riga 0 e la tabella listone da percorso file o buffer in memoria."""
    raw_bytes: bytes
    if isinstance(source, (str, Path)):
        file_path = Path(source)
        if not file_path.exists():
            raise FileNotFoundError(f"Listone non trovato: {file_path}")
        raw_bytes = file_path.read_bytes()
    elif isinstance(source, (bytes, bytearray)):
        raw_bytes = bytes(source)
    elif hasattr(source, "getvalue"):
        raw_bytes = bytes(source.getvalue())
    elif hasattr(source, "read"):
        if hasattr(source, "seek"):
            try:
                source.seek(0)
            except Exception:
                pass
        raw_bytes = bytes(source.read())
    else:
        raise TypeError(f"Sorgente listone non supportata: {type(source)!r}")

    if not raw_bytes:
        raise ValueError("Il file Excel del listone è vuoto.")

    wb = openpyxl.load_workbook(io.BytesIO(raw_bytes), data_only=True, read_only=True)
    try:
        sheet_name = "Tutti" if "Tutti" in wb.sheetnames else wb.sheetnames[0]
        ws = wb[sheet_name]
        rows = [list(r) for r in ws.iter_rows(values_only=True)]
    finally:
        wb.close()

    if not rows:
        return "", pd.DataFrame()

    row0_tokens = [str(c).strip() for c in rows[0] if c is not None and str(c).strip()]
    title_text = " ".join(row0_tokens)

    def _row_has_nome(row: list[Any]) -> bool:
        return any(str(c).strip().lower() == "nome" for c in row if c is not None)

    if len(rows) >= 2 and _row_has_nome(rows[1]):
        header_idx = 1
    elif _row_has_nome(rows[0]):
        header_idx = 0
        title_text = ""
    else:
        header_idx = 1 if len(rows) >= 2 else 0

    raw_header = rows[header_idx]
    headers: list[str] = []
    seen_cols: dict[str, int] = {}
    for idx, cell in enumerate(raw_header):
        col = str(cell).strip() if cell is not None and str(cell).strip() else f"Unnamed_{idx}"
        if col in seen_cols:
            seen_cols[col] += 1
            col = f"{col}_{seen_cols[col]}"
        else:
            seen_cols[col] = 0
        headers.append(col)

    data_rows = rows[header_idx + 1 :]
    padded_rows: list[list[Any]] = []
    n_cols = len(headers)
    for r in data_rows:
        if len(r) < n_cols:
            padded_rows.append(list(r) + [None] * (n_cols - len(r)))
        else:
            padded_rows.append(list(r[:n_cols]))

    return title_text, pd.DataFrame(padded_rows, columns=headers)


def _clean_fantamaster_df(df: pd.DataFrame) -> pd.DataFrame:
    """Converte il DataFrame grezzo FantaMaster nello schema canonico interno."""
    work = df.copy()
    work.columns = [str(c).strip() for c in work.columns]
    cols_lower = {c.lower(): c for c in work.columns}

    work = work.dropna(how="all")

    out = pd.DataFrame(index=work.index)
    if "nome" in cols_lower:
        out["Nome"] = work[cols_lower["nome"]].fillna("").astype(str).str.strip()
    else:
        out["Nome"] = ""

    if "squadra" in cols_lower:
        out["Squadra"] = (
            work[cols_lower["squadra"]]
            .fillna("")
            .astype(str)
            .str.strip()
            .map(canonical_team_name)
        )
    else:
        out["Squadra"] = ""

    if "ruolo" in cols_lower:
        out["R"] = work[cols_lower["ruolo"]].map(_normalize_classic_role)
    elif "r" in cols_lower:
        out["R"] = work[cols_lower["r"]].map(_normalize_classic_role)
    else:
        out["R"] = ""

    out = out[(out["Nome"] != "") & (out["R"].isin(CLASSIC_ROLES))].copy()
    work_aligned = work.loc[out.index]

    if "rm" in cols_lower:
        out["Rm"] = work_aligned[cols_lower["rm"]].fillna("").astype(str).str.strip()
    else:
        out["Rm"] = ""

    if "quotazione" in cols_lower:
        qta = pd.to_numeric(work_aligned[cols_lower["quotazione"]], errors="coerce").fillna(0.0).astype(float)
    elif "qt.a" in cols_lower:
        qta = pd.to_numeric(work_aligned[cols_lower["qt.a"]], errors="coerce").fillna(0.0).astype(float)
    else:
        qta = pd.Series(0.0, index=out.index, dtype=float)
    out["Qt.A"] = qta

    if "qt.i" in cols_lower:
        out["Qt.I"] = (
            pd.to_numeric(work_aligned[cols_lower["qt.i"]], errors="coerce")
            .fillna(qta)
            .astype(float)
        )
    else:
        out["Qt.I"] = qta.copy()

    if "trequartista" in cols_lower:
        out["Trequartista"] = work_aligned[cols_lower["trequartista"]].map(_parse_bool_flag).astype(bool)

    out = out.reset_index(drop=True)
    if "id" in cols_lower:
        ids = pd.to_numeric(work_aligned[cols_lower["id"]].reset_index(drop=True), errors="coerce")
        fallback_ids = pd.Series(range(900_001, 900_001 + len(out)), dtype=int)
        out["Id"] = ids.fillna(fallback_ids).astype(int)
    else:
        out["Id"] = np.arange(900_001, 900_001 + len(out), dtype=int)

    # Preserva eventuali colonne statistiche già presenti nel file (es. esportazioni miste)
    for stat_col in ("Pv", "PV", "Mv", "MV", "Fm", "FM", "Gf", "Gs", "Rp", "Rc", "R+", "R-", "Rs", "Ass", "Amm", "Esp", "Au"):
        if stat_col.lower() in cols_lower and stat_col not in out.columns:
            src_col = cols_lower[stat_col.lower()]
            vals = work_aligned[src_col].reset_index(drop=True)
            if stat_col in ("Mv", "MV", "Fm", "FM"):
                out[stat_col] = pd.to_numeric(vals, errors="coerce").fillna(0.0).astype(float)
            else:
                out[stat_col] = pd.to_numeric(vals, errors="coerce").fillna(0).astype(int)

    out["listone_source"] = "fantamaster"
    preferred = ["Id", "R", "Rm", "Nome", "Squadra", "Qt.A", "Qt.I"]
    if "Trequartista" in out.columns:
        preferred.append("Trequartista")
    remaining = [c for c in out.columns if c not in preferred]
    return out[preferred + remaining]


def reconstruct_listone_stats_from_voti(
    listone_df: pd.DataFrame,
    voti_giornate_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """Ricostruisce `PV`, `MV`, `FM` e bonus/malus dai voti giornate quando mancano nel listone.

    Usa `normalize_player_name_key` con disambiguazione per `Squadra` (e fallback univoco
    per nome normalizzato o solo cognome nella stessa squadra).
    """
    out = listone_df.copy()
    use_upper = ("PV" in out.columns) and ("Pv" not in out.columns)
    pv_col = "PV" if use_upper else "Pv"
    mv_col = "MV" if use_upper else "Mv"
    fm_col = "FM" if use_upper else "Fm"

    int_stat_cols = (pv_col, "Gf", "Gs", "Rp", "Rc", "R+", "R-", "Rs", "Ass", "Amm", "Esp", "Au")
    float_stat_cols = (mv_col, fm_col)

    for col in int_stat_cols:
        if col not in out.columns:
            out[col] = 0
        else:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0).astype(int)

    for col in float_stat_cols:
        if col not in out.columns:
            out[col] = 0.0
        else:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0).astype(float)

    if voti_giornate_df is None or voti_giornate_df.empty:
        out.attrs["needs_stats_reconstruction"] = True
        return out

    vg = voti_giornate_df.copy()
    if "Nome" not in vg.columns:
        out.attrs["needs_stats_reconstruction"] = True
        return out

    vg["_norm_name"] = vg["Nome"].astype(str).map(normalize_player_name_key)
    vg["_norm_team"] = (
        vg["Squadra"].astype(str).map(_normalize_team) if "Squadra" in vg.columns else ""
    )
    vg = vg[vg["_norm_name"] != ""].copy()
    if vg.empty:
        out.attrs["needs_stats_reconstruction"] = True
        return out

    for num_col in ("Gf", "Gs", "Rp", "Rs", "Rf", "Au", "Amm", "Esp", "Ass"):
        if num_col not in vg.columns:
            vg[num_col] = 0
        else:
            vg[num_col] = pd.to_numeric(vg[num_col], errors="coerce").fillna(0).astype(int)

    if "Voto" in vg.columns:
        vg["_voto_num"] = pd.to_numeric(vg["Voto"], errors="coerce")
    else:
        vg["_voto_num"] = np.nan

    if "Fantavoto" in vg.columns:
        vg["_fv_num"] = pd.to_numeric(vg["Fantavoto"], errors="coerce")
    else:
        vg["_fv_num"] = vg["_voto_num"]

    if "ha_voto" in vg.columns:
        vg["_ha_voto"] = vg["ha_voto"].astype(bool) & vg["_voto_num"].notna()
    else:
        vg["_ha_voto"] = vg["_voto_num"].notna()

    has_vg_id = "Id" in vg.columns

    # Aggrega statistiche per coppia (norm_name, norm_team)
    stats_by_name_team: dict[tuple[str, str], dict[str, Any]] = {}
    name_to_keys: dict[str, list[tuple[str, str]]] = {}
    surname_team_to_keys: dict[tuple[str, str], list[tuple[str, str]]] = {}

    for (n_key, t_key), grp in vg.groupby(["_norm_name", "_norm_team"], sort=False):
        scored = grp[grp["_ha_voto"]]
        pv_val = int(len(scored))
        mv_val = round(float(scored["_voto_num"].mean()), 2) if pv_val > 0 else 0.0
        fv_valid = scored["_fv_num"].dropna()
        fm_val = round(float(fv_valid.mean()), 2) if len(fv_valid) > 0 else mv_val

        gf_action = int(grp["Gf"].sum())
        rf_val = int(grp["Rf"].sum())
        rs_val = int(grp["Rs"].sum())
        rp_val = int(grp["Rp"].sum())
        gs_val = int(grp["Gs"].sum())
        ass_val = int(grp["Ass"].sum())
        amm_val = int(grp["Amm"].sum())
        esp_val = int(grp["Esp"].sum())
        au_val = int(grp["Au"].sum())

        real_id: int | None = None
        if has_vg_id:
            id_vals = pd.to_numeric(grp["Id"], errors="coerce").dropna()
            if not id_vals.empty:
                real_id = int(id_vals.iloc[-1])

        agg = {
            pv_col: pv_val,
            mv_col: mv_val,
            fm_col: fm_val,
            "Gf": gf_action + rf_val,
            "Gs": gs_val,
            "Rp": rp_val,
            "Rc": rf_val + rs_val,
            "R+": rf_val,
            "R-": rs_val,
            "Rs": rs_val,
            "Ass": ass_val,
            "Amm": amm_val,
            "Esp": esp_val,
            "Au": au_val,
            "_real_id": real_id,
        }
        pair = (str(n_key), str(t_key))
        stats_by_name_team[pair] = agg
        name_to_keys.setdefault(str(n_key), []).append(pair)
        surname_tok = str(n_key).split()[0] if str(n_key).split() else ""
        if surname_tok:
            surname_team_to_keys.setdefault((surname_tok, str(t_key)), []).append(pair)

    used_ids: set[int] = set()
    if "Id" in out.columns:
        for raw_id in pd.to_numeric(out["Id"], errors="coerce").dropna().tolist():
            if int(raw_id) < 900_000:
                used_ids.add(int(raw_id))

    for idx in out.index:
        nm_key = normalize_player_name_key(str(out.at[idx, "Nome"]))
        tm_key = _normalize_team(str(out.at[idx, "Squadra"])) if "Squadra" in out.columns else ""
        if not nm_key:
            continue

        matched_agg: dict[str, Any] | None = None
        pair = (nm_key, tm_key)
        if pair in stats_by_name_team:
            matched_agg = stats_by_name_team[pair]
        else:
            candidates = name_to_keys.get(nm_key, [])
            if len(candidates) == 1:
                matched_agg = stats_by_name_team[candidates[0]]
            elif " " not in nm_key and tm_key:
                # Fallback univoco per cognome singolo nella stessa squadra (es. "Martinez" se unico)
                sur_cands = surname_team_to_keys.get((nm_key, tm_key), [])
                if len(sur_cands) == 1:
                    matched_agg = stats_by_name_team[sur_cands[0]]

        if matched_agg is None:
            continue

        for col in int_stat_cols:
            out.at[idx, col] = int(matched_agg[col])
        for col in float_stat_cols:
            out.at[idx, col] = float(matched_agg[col])

        real_id = matched_agg["_real_id"]
        if (
            real_id is not None
            and "Id" in out.columns
            and int(pd.to_numeric(out.at[idx, "Id"], errors="coerce") or 0) >= 900_000
            and real_id not in used_ids
        ):
            out.at[idx, "Id"] = int(real_id)
            used_ids.add(int(real_id))

    out.attrs["needs_stats_reconstruction"] = False
    return out


def _clean_fantacalcio_stats_df(df: pd.DataFrame) -> pd.DataFrame:
    """Pulizia comune per listone corrente e file storico Fantacalcio.it."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    # Elimina eventuali righe completamente vuote o di footer
    df = df.dropna(how="all")
    if "Id" in df.columns:
        df["Id"] = pd.to_numeric(df["Id"], errors="coerce")
        df = df.dropna(subset=["Id"])

    if "R" in df.columns:
        df["R"] = df["R"].map(_normalize_classic_role)
        df = df[df["R"].isin(CLASSIC_ROLES)]

    for str_col in ("Rm", "Nome", "Squadra"):
        if str_col in df.columns:
            df[str_col] = df[str_col].fillna("").astype(str).str.strip()

    for col in LISTONE_INT_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    for col in LISTONE_FLOAT_COLS + ("Qt.A", "Qt.I"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype(float)

    df = df.reset_index(drop=True)
    if "Id" not in df.columns:
        df["Id"] = np.arange(900_001, 900_001 + len(df), dtype=int)
    return df


def load_listone(
    path: Path | str | bytes | Any = DEFAULT_LISTONE_PATH,
    voti_giornate_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Carica e pulisce il listone corrente (Fantacalcio.it o FantaMaster, solo ruoli Classic).

    Args:
        path: Percorso al file Excel del listone oppure buffer `bytes`/`BytesIO`.
        voti_giornate_df: Se il listone non contiene `Pv`/`Mv`/`Fm` (es. FantaMaster o
            Quotazioni Fantacalcio.it), ricostruisce le statistiche dai voti giornate.

    Returns:
        DataFrame pulito con i soli ruoli Classic ('P', 'D', 'C', 'A') e colonna `listone_source`.
    """
    title_text, raw_df = _read_listone_raw_rows(path)
    title_lower = title_text.lower()
    cols_lower = {str(c).strip().lower() for c in raw_df.columns}

    is_fantamaster = (
        "fantamaster" in title_lower
        or {"nome", "squadra", "ruolo", "quotazione"}.issubset(cols_lower)
    )

    if is_fantamaster:
        cleaned = _clean_fantamaster_df(raw_df)
    else:
        cleaned = _clean_fantacalcio_stats_df(raw_df)
        cleaned["listone_source"] = "fantacalcio"

    has_core_stats = (
        ({"Pv", "Mv", "Fm"}.issubset(cleaned.columns))
        or ({"PV", "MV", "FM"}.issubset(cleaned.columns))
    )
    if not has_core_stats:
        cleaned = reconstruct_listone_stats_from_voti(cleaned, voti_giornate_df)
    else:
        cleaned.attrs["needs_stats_reconstruction"] = False
    return cleaned


def load_storico(storico_dir: Path | str = DEFAULT_STORICO_DIR) -> pd.DataFrame:
    """Carica tutti gli storici Serie A da `data/raw/storico_serie_a/*.xlsx`.

    Tagga ogni file con `Stagione` (es. '2023_24') e `Anno` (es. 2023).

    Args:
        storico_dir: Cartella contenente i file Excel delle stagioni passate.

    Returns:
        DataFrame concatenato e ordinato per `Anno` crescente.
    """
    dir_path = Path(storico_dir)
    if not dir_path.exists():
        raise FileNotFoundError(f"Cartella storico non trovata: {dir_path}")

    files = sorted(
        f for f in dir_path.glob("*.xlsx") if not f.name.startswith((".", "~$"))
    )
    if not files:
        logger.warning("Nessun file storico trovato in %s", dir_path)
        return pd.DataFrame(
            columns=[
                "Id",
                "R",
                "Rm",
                "Nome",
                "Squadra",
                "Pv",
                "Mv",
                "Fm",
                "Gf",
                "Gs",
                "Rp",
                "Rc",
                "R+",
                "R-",
                "Ass",
                "Amm",
                "Esp",
                "Au",
                "Stagione",
                "Anno",
            ]
        )

    frames: list[pd.DataFrame] = []
    for file_path in files:
        stagione = file_path.stem
        match = re.search(r"(\d{4})", stagione)
        if not match:
            raise ValueError(
                f"Impossibile estrarre l'anno dal nome file storico: {file_path.name}"
            )
        anno = int(match.group(1))
        df_season = pd.read_excel(
            file_path, sheet_name="Tutti", header=1, engine="openpyxl"
        )
        df_season = _clean_fantacalcio_stats_df(df_season)
        df_season["Stagione"] = stagione
        df_season["Anno"] = anno
        frames.append(df_season)

    combined = pd.concat(frames, ignore_index=True)
    return combined.sort_values(["Anno", "Id"]).reset_index(drop=True)


def _to_int(val: Any) -> int:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return 0
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return 0


def _parse_voto_cell(
    raw_voto: Any, has_events: bool
) -> tuple[str, float, bool, bool]:
    """Interpreta la cella Voto del foglio Fantacalcio.

    Returns:
        (voto_raw, voto_float, is_sv, ha_voto)
    """
    if raw_voto is None:
        return "", float("nan"), True, False

    if isinstance(raw_voto, (int, float)) and not np.isnan(raw_voto):
        return str(raw_voto), float(raw_voto), False, True

    raw_str = str(raw_voto).strip()
    lower = raw_str.lower()

    if "*" in raw_str:
        # '6*' -> Senza Voto su Fantacalcio.it; conta solo se ha bonus/malus
        if has_events:
            base_num_str = raw_str.replace("*", "").replace(",", ".").strip()
            try:
                base_val = float(base_num_str)
            except ValueError:
                base_val = 6.0
            return raw_str, base_val, True, True
        return raw_str, float("nan"), True, False

    if lower in ("", "s.v.", "sv", "-", "nd", "n.d."):
        return raw_str, float("nan"), True, False

    try:
        val = float(raw_str.replace(",", "."))
        return raw_str, val, False, True
    except ValueError:
        return raw_str, float("nan"), True, False


def _compute_fantavoto(
    voto: float,
    gf: int,
    gs: int,
    rp: int,
    rs: int,
    rf: int,
    au: int,
    amm: int,
    esp: int,
    ass: int,
) -> float:
    """Calcola il Fantavoto Classic dai bonus/malus di giornata.

    Nota: nei file `voti_giornate/*.xlsx`, `Gf` rappresenta i gol su azione e
    `Rf` i rigori segnati (distinti da `Gf`), mentre `Rs` i rigori sbagliati.
    """
    if np.isnan(voto):
        return float("nan")
    return float(
        voto
        + 3.0 * (gf + rf)
        + 1.0 * ass
        + 3.0 * rp
        - 3.0 * rs
        - 1.0 * gs
        - 0.5 * amm
        - 1.0 * esp
        - 2.0 * au
    )


def load_voti_giornate(
    voti_dir: Path | str = DEFAULT_VOTI_DIR,
    sheet_name: str = "Fantacalcio",
) -> pd.DataFrame:
    """Carica i voti delle singole giornate da `data/raw/voti_giornate/gXX.xlsx`.

    Estrae il numero giornata `G` dal nome file, gestisce i blocchi per squadra,
    scarta gli allenatori (`ALL`) mantenendo solo ruoli Classic (`P`, `D`, `C`, `A`),
    gestisce i voti `'6*'` (SV) e calcola il `Fantavoto` Classic.
    """
    dir_path = Path(voti_dir)
    if not dir_path.exists():
        raise FileNotFoundError(f"Cartella voti giornate non trovata: {dir_path}")

    files = sorted(
        f for f in dir_path.glob("*.xlsx") if not f.name.startswith((".", "~$"))
    )

    records: list[dict[str, Any]] = []

    for file_path in files:
        match = re.match(r"g(\d+)$", file_path.stem, flags=re.IGNORECASE)
        if not match:
            logger.warning("File ignorato (pattern gXX non riconosciuto): %s", file_path.name)
            continue
        giornata = int(match.group(1))

        wb = openpyxl.load_workbook(file_path, data_only=True, read_only=True)
        try:
            ws = wb[sheet_name] if sheet_name in wb.sheetnames else wb.active
            current_team = ""
            header_seen = False

            for row_idx, row in enumerate(ws.iter_rows(values_only=True), start=1):
                if not row or all(cell is None for cell in row):
                    continue

                c0 = row[0]
                c1 = row[1] if len(row) > 1 else None

                # Riga header del blocco squadra
                if isinstance(c0, str) and c0.strip() == "Cod.":
                    header_seen = True
                    continue

                # Intestazioni legali/titolo nelle prime 4 righe
                if row_idx <= 4:
                    continue

                # Riga nome squadra (col 0 = stringa squadra, col 1 = None)
                if isinstance(c0, str) and c1 is None:
                    candidate = c0.strip()
                    if candidate and not candidate.upper().startswith(
                        ("VOTI ", "SOLO SU ", "QUESTO FILE", "E' DA ")
                    ):
                        current_team = candidate
                        header_seen = False
                    continue

                if not header_seen:
                    continue

                # Riga calciatore
                try:
                    player_id = int(float(c0))
                except (TypeError, ValueError):
                    continue

                ruolo = str(c1).strip().upper() if c1 is not None else ""
                if ruolo not in CLASSIC_ROLES:
                    continue

                nome = str(row[2]).strip() if len(row) > 2 and row[2] is not None else ""
                raw_voto = row[3] if len(row) > 3 else None

                gf = _to_int(row[4] if len(row) > 4 else 0)
                gs = _to_int(row[5] if len(row) > 5 else 0)
                rp = _to_int(row[6] if len(row) > 6 else 0)
                rs = _to_int(row[7] if len(row) > 7 else 0)
                rf = _to_int(row[8] if len(row) > 8 else 0)
                au = _to_int(row[9] if len(row) > 9 else 0)
                amm = _to_int(row[10] if len(row) > 10 else 0)
                esp = _to_int(row[11] if len(row) > 11 else 0)
                ass = _to_int(row[12] if len(row) > 12 else 0)

                has_events = any(v != 0 for v in (gf, gs, rp, rs, rf, au, amm, esp, ass))
                voto_raw, voto_val, is_sv, ha_voto = _parse_voto_cell(raw_voto, has_events)
                fantavoto = _compute_fantavoto(
                    voto_val, gf, gs, rp, rs, rf, au, amm, esp, ass
                )

                records.append(
                    {
                        "G": giornata,
                        "Id": player_id,
                        "R": ruolo,
                        "Nome": nome,
                        "Squadra": current_team,
                        "Voto_raw": voto_raw,
                        "Voto": voto_val,
                        "Fantavoto": fantavoto,
                        "is_sv": is_sv,
                        "ha_voto": ha_voto,
                        "Gf": gf,
                        "Gs": gs,
                        "Rp": rp,
                        "Rs": rs,
                        "Rf": rf,
                        "Au": au,
                        "Amm": amm,
                        "Esp": esp,
                        "Ass": ass,
                    }
                )
        finally:
            wb.close()

    cols = [
        "G",
        "Id",
        "R",
        "Nome",
        "Squadra",
        "Voto_raw",
        "Voto",
        "Fantavoto",
        "is_sv",
        "ha_voto",
        "Gf",
        "Gs",
        "Rp",
        "Rs",
        "Rf",
        "Au",
        "Amm",
        "Esp",
        "Ass",
    ]
    if not records:
        return pd.DataFrame(columns=cols)

    return pd.DataFrame(records, columns=cols).sort_values(["G", "Id"]).reset_index(drop=True)


def _empty_understat_df() -> pd.DataFrame:
    """Restituisce un DataFrame vuoto con lo schema Understat atteso."""
    return pd.DataFrame(columns=list(UNDERSTAT_REQUIRED_COLS))


def _normalize_understat_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalizza colonne e tipi del DataFrame Understat."""
    df = df.copy()
    if "id" in df.columns and "understat_id" not in df.columns:
        df = df.rename(columns={"id": "understat_id"})

    for col in UNDERSTAT_REQUIRED_COLS:
        if col not in df.columns:
            df[col] = np.nan

    for col in UNDERSTAT_NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for str_col in ("understat_id", "player_name", "team_title", "position"):
        df[str_col] = df[str_col].astype("object").fillna("").astype(str).str.strip()

    return df[list(UNDERSTAT_REQUIRED_COLS)].reset_index(drop=True)


def fetch_understat_stats(
    season: str = "2026",
    league: str = "Serie_A",
    cache_path: Path | str = DEFAULT_UNDERSTAT_CACHE,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Scarica le statistiche avanzate da Understat o legge dalla cache locale.

    In caso di errore di rete/API, usa la cache locale se disponibile, oppure
    restituisce un DataFrame vuoto con le colonne attese (senza crashare).
    """
    cache_file = Path(cache_path)

    if cache_file.exists() and not force_refresh:
        try:
            cached = pd.read_csv(cache_file)
            if not cached.empty:
                logger.info("Caricate %d righe Understat dalla cache %s", len(cached), cache_file)
                return _normalize_understat_df(cached)
        except Exception as exc:
            logger.warning("Impossibile leggere la cache Understat %s: %s", cache_file, exc)

    try:
        import understatapi

        with understatapi.UnderstatClient() as client:
            raw_players = client.league(league=league).get_player_data(season=season)

        if raw_players:
            df = _normalize_understat_df(pd.DataFrame(raw_players))
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(cache_file, index=False)
            logger.info(
                "Scaricate e salvate %d righe Understat (%s %s) in %s",
                len(df),
                league,
                season,
                cache_file,
            )
            return df

        logger.warning("Understat ha restituito 0 giocatori per %s %s", league, season)
    except Exception as exc:
        logger.warning("Errore nel download da Understat (%s %s): %s", league, season, exc)

    # Fallback pulito sulla cache esistente se il refresh è fallito
    if cache_file.exists():
        try:
            cached = pd.read_csv(cache_file)
            if not cached.empty:
                logger.info("Fallback su cache Understat esistente: %s", cache_file)
                return _normalize_understat_df(cached)
        except Exception as exc:
            logger.warning("Fallback cache Understat fallito: %s", exc)

    logger.warning("Nessun dato Understat disponibile: proseguo con colonne NaN.")
    return _empty_understat_df()


def _read_fbref_csv_clean(file_path: Path) -> pd.DataFrame:
    """Legge un CSV esportato da FBref pulendo doppie intestazioni e header ripetuti."""
    raw_lines = file_path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    if not raw_lines:
        return pd.DataFrame()

    # Rileva separatore (, o ;)
    sample = "\n".join(raw_lines[:3])
    sep = ";" if sample.count(";") > sample.count(",") else ","

    # Verifica se la riga 0 è la super-intestazione FBref (es. 'Playing Time', 'Expected', 'Unnamed')
    header_idx = 0
    if len(raw_lines) >= 2:
        row0_tokens = [t.strip().strip('"').lower() for t in raw_lines[0].split(sep)]
        row1_tokens = [t.strip().strip('"').lower() for t in raw_lines[1].split(sep)]
        if "player" not in row0_tokens and "player" in row1_tokens:
            header_idx = 1

    df = pd.read_csv(file_path, sep=sep, header=header_idx, dtype=str)
    if df.empty:
        return df

    # Normalizza nomi colonna (es. 'xG.1' -> gestito scegliendo prima occorrenza utile)
    df.columns = [str(c).strip() for c in df.columns]

    # Rimuove le righe di header ripetute nel corpo del CSV FBref
    if "Player" in df.columns:
        df = df[df["Player"].notna()]
        df = df[df["Player"].astype(str).str.strip().str.lower() != "player"]
    if "Rk" in df.columns:
        df = df[df["Rk"].astype(str).str.strip().str.lower() != "rk"]

    return df.reset_index(drop=True)


def _fbref_num(series: pd.Series) -> pd.Series:
    """Converte numeri FBref gestendo separatori migliaia (es. '1,140') e virgole decimali."""
    cleaned = series.astype(str).str.strip()
    # Se pattern '1,234' (virgola seguita da 3 cifre) rimuove la virgola delle migliaia
    cleaned = cleaned.str.replace(r"(?<=\d),(?=\d{3}(?:\D|$))", "", regex=True)
    cleaned = cleaned.str.replace(",", ".", regex=False)
    return pd.to_numeric(cleaned, errors="coerce")


def _first_present_col(df: pd.DataFrame, candidates: Sequence[str]) -> str | None:
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return cand
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    return None


def load_fbref_stats(
    stats_path: Path | str = DEFAULT_FBREF_STATS_PATH,
    gk_path: Path | str = DEFAULT_FBREF_GK_PATH,
) -> pd.DataFrame:
    """Carica le statistiche avanzate da FBref (`fbref_stats.csv` + opzionale `fbref_gk.csv`).

    Pulisce doppie intestazioni e header ripetuti, aggrega eventuali righe duplicate
    per giocatori trasferiti a gennaio e mappa sullo schema standard Understat
    (`xG`, `xA`, `npxG`, `xGA`, `time`, `yellow_cards`, `red_cards`, `team_title`).
    """
    path = Path(stats_path)
    if not path.exists():
        return _empty_understat_df()

    try:
        raw = _read_fbref_csv_clean(path)
    except Exception as exc:
        logger.warning("Impossibile leggere FBref stats %s: %s", path, exc)
        return _empty_understat_df()

    if raw.empty:
        return _empty_understat_df()

    player_col = _first_present_col(raw, ("Player", "Nome", "player_name"))
    team_col = _first_present_col(raw, ("Squad", "Team", "Squadra", "team_title"))
    if player_col is None:
        logger.warning("Colonna 'Player' non trovata in %s", path)
        return _empty_understat_df()

    mapped = pd.DataFrame()
    mapped["player_name"] = raw[player_col].astype(str).str.strip()
    mapped["team_title"] = (
        raw[team_col].fillna("").astype(str).str.strip() if team_col else ""
    )

    pos_col = _first_present_col(raw, ("Pos", "Position"))
    mapped["position"] = raw[pos_col].fillna("").astype(str).str.strip() if pos_col else ""

    col_mapping: dict[str, tuple[str, ...]] = {
        "games": ("MP", "Games", "G"),
        "time": ("Min", "Minutes", "time"),
        "goals": ("Gls", "Goals"),
        "assists": ("Ast", "Assists"),
        "xG": ("xG",),
        "xA": ("xAG", "xA"),
        "npxG": ("npxG",),
        "shots": ("Sh", "Shots"),
        "key_passes": ("KP", "key_passes"),
        "yellow_cards": ("CrdY", "yellow_cards"),
        "red_cards": ("CrdR", "red_cards"),
    }
    for target_col, cands in col_mapping.items():
        src = _first_present_col(raw, cands)
        mapped[target_col] = _fbref_num(raw[src]) if src is not None else np.nan

    mapped["xGA"] = np.nan
    mapped["xGChain"] = np.nan
    mapped["xGBuildup"] = np.nan

    # Aggrega eventuali giocatori trasferiti (2 righe con stesso Player in FBref)
    if mapped["player_name"].duplicated().any():
        sum_cols = [
            "games",
            "time",
            "goals",
            "assists",
            "xG",
            "xA",
            "npxG",
            "shots",
            "key_passes",
            "yellow_cards",
            "red_cards",
        ]
        agg_dict: dict[str, Any] = {
            "team_title": lambda s: ",".join(dict.fromkeys(v for v in s if v)),
            "position": "first",
            "xGA": "first",
            "xGChain": "first",
            "xGBuildup": "first",
        }
        for sc in sum_cols:
            agg_dict[sc] = lambda s: s.sum(min_count=1)
        mapped = mapped.groupby("player_name", as_index=False, sort=False).agg(agg_dict)

    # Opzionale: carica `fbref_gk.csv` per PSxG dei portieri -> xGA
    gk_file = Path(gk_path)
    if gk_file.exists():
        try:
            gk_raw = _read_fbref_csv_clean(gk_file)
            gk_player_col = _first_present_col(gk_raw, ("Player", "Nome", "player_name"))
            psxg_col = _first_present_col(gk_raw, ("PSxG", "xGA"))
            gk_min_col = _first_present_col(gk_raw, ("Min", "Minutes", "time"))
            gk_team_col = _first_present_col(gk_raw, ("Squad", "Team", "Squadra"))
            if gk_player_col and psxg_col:
                gk_df = pd.DataFrame(
                    {
                        "_p_norm": gk_raw[gk_player_col].astype(str).str.strip().map(_normalize_text),
                        "player_name": gk_raw[gk_player_col].astype(str).str.strip(),
                        "team_title": gk_raw[gk_team_col].fillna("").astype(str).str.strip() if gk_team_col else "",
                        "xGA_gk": _fbref_num(gk_raw[psxg_col]),
                        "time_gk": _fbref_num(gk_raw[gk_min_col]) if gk_min_col else np.nan,
                    }
                )
                gk_agg = gk_df.groupby("_p_norm", as_index=False).agg(
                    player_name=("player_name", "first"),
                    team_title=("team_title", lambda s: ",".join(dict.fromkeys(v for v in s if v))),
                    xGA_gk=("xGA_gk", lambda s: s.sum(min_count=1)),
                    time_gk=("time_gk", lambda s: s.sum(min_count=1)),
                )
                psxg_map = dict(zip(gk_agg["_p_norm"], gk_agg["xGA_gk"]))
                mapped["_p_norm"] = mapped["player_name"].map(_normalize_text)
                mapped["xGA"] = mapped["_p_norm"].map(psxg_map)

                # Aggiungi eventuali portieri presenti solo in fbref_gk.csv
                existing_norms = set(mapped["_p_norm"])
                extra_gks = gk_agg[~gk_agg["_p_norm"].isin(existing_norms)]
                if not extra_gks.empty:
                    extra_rows = []
                    for rec in extra_gks.to_dict(orient="records"):
                        extra_rows.append(
                            {
                                "player_name": rec["player_name"],
                                "team_title": rec["team_title"],
                                "position": "GK",
                                "time": rec["time_gk"],
                                "xGA": rec["xGA_gk"],
                            }
                        )
                    mapped = pd.concat([mapped.drop(columns=["_p_norm"]), pd.DataFrame(extra_rows)], ignore_index=True)
                else:
                    mapped = mapped.drop(columns=["_p_norm"])
        except Exception as exc:
            logger.warning("Impossibile leggere FBref GK %s: %s", gk_file, exc)

    mapped["understat_id"] = [f"fbref_{i + 1}" for i in range(len(mapped))]
    return _normalize_understat_df(mapped)


def _to_float_or_nan(val: Any) -> float:
    """Converte un valore numerico in float, oppure NaN se nullo/non valido."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return float("nan")
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


def _extract_fotmob_stat_urls(html_or_next_data: str | dict[str, Any]) -> dict[str, str]:
    """Estrae la mappa `{stat_name: fetchAllUrl}` dall'HTML o dal JSON `__NEXT_DATA__` di FotMob."""
    if isinstance(html_or_next_data, dict):
        next_data = html_or_next_data
    else:
        match = re.search(
            r'<script\s+id="__NEXT_DATA__"[^>]*>(.*?)</script>',
            str(html_or_next_data),
            flags=re.DOTALL,
        )
        if not match:
            raise ValueError("Tag <script id=\"__NEXT_DATA__\"> non trovato nella pagina FotMob.")
        next_data = json.loads(match.group(1))

    page_props = next_data.get("props", {}).get("pageProps", {})
    stats_obj = page_props.get("stats")

    if not isinstance(stats_obj, dict) and isinstance(page_props.get("fallback"), dict):
        for val in page_props["fallback"].values():
            if isinstance(val, dict) and isinstance(val.get("stats"), dict):
                stats_obj = val["stats"]
                break

    if not isinstance(stats_obj, dict):
        return {}

    players_stats = stats_obj.get("players", [])
    if not isinstance(players_stats, list):
        return {}

    urls: dict[str, str] = {}
    for entry in players_stats:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name", "")).strip()
        fetch_url = str(entry.get("fetchAllUrl", "")).strip()
        if name and fetch_url:
            urls[name] = fetch_url
    return urls


def _extract_fotmob_stat_list(payload: Any) -> list[dict[str, Any]]:
    """Estrae la lista `StatList` da un payload JSON di categoria FotMob."""
    if not isinstance(payload, dict):
        return []
    top_lists = payload.get("TopLists")
    if isinstance(top_lists, list) and top_lists:
        first = top_lists[0]
        if isinstance(first, dict) and isinstance(first.get("StatList"), list):
            return [item for item in first["StatList"] if isinstance(item, dict)]
    if isinstance(payload.get("StatList"), list):
        return [item for item in payload["StatList"] if isinstance(item, dict)]
    return []


def parse_fotmob_stat_payloads(
    payloads: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Unisce i payload JSON delle statistiche FotMob in un DataFrame normalizzato per giocatore.

    Supporta:
      - `mins_played` (`MinutesPlayed`, `MatchesPlayed`, `Positions`)
      - `expected_goals` (`xG`, fallback `goals` da `SubStatValue`)
      - `expected_assists` (`xA`, fallback `assists` da `SubStatValue`)
      - `goals`, `goal_assist`, `yellow_card`, `red_card`, `total_att_assist`
      - `_goals_prevented` + `goals_conceded` -> `xGA = max(0, goals_conceded + goals_prevented)`
    """
    extracted: dict[str, list[dict[str, Any]]] = {
        stat_name: _extract_fotmob_stat_list(payload)
        for stat_name, payload in payloads.items()
    }
    non_empty_stats = {k for k, v in extracted.items() if v}
    if not non_empty_stats:
        return _empty_understat_df()

    players: dict[str, dict[str, Any]] = {}

    def _get_or_create_player(item: dict[str, Any]) -> dict[str, Any] | None:
        raw_name = str(item.get("ParticipantName", "")).strip()
        if not raw_name:
            return None
        raw_id = item.get("ParticiantId")
        if raw_id is None:
            raw_id = item.get("ParticipantId")
        raw_team = str(item.get("TeamName", "")).strip()

        if raw_id is not None and str(raw_id).strip() != "":
            key = str(raw_id).strip()
        else:
            key = f"name_{_normalize_text(raw_name)}_{_normalize_team(raw_team)}"

        rec = players.get(key)
        if rec is None:
            rec = {
                "fotmob_id": key,
                "player_name": raw_name,
                "teams": [],
                "games": float("nan"),
                "time": float("nan"),
                "goals": float("nan"),
                "assists": float("nan"),
                "xG": float("nan"),
                "xA": float("nan"),
                "npxG": float("nan"),
                "xGA": float("nan"),
                "shots": float("nan"),
                "key_passes": float("nan"),
                "yellow_cards": float("nan"),
                "red_cards": float("nan"),
                "position": "",
                "xGChain": float("nan"),
                "xGBuildup": float("nan"),
                "goals_conceded": float("nan"),
                "goals_prevented": float("nan"),
                "_gc_per_90": float("nan"),
                "_is_gk": False,
            }
            players[key] = rec

        if raw_team and raw_team not in rec["teams"]:
            rec["teams"].append(raw_team)

        mins = _to_float_or_nan(item.get("MinutesPlayed"))
        if np.isfinite(mins) and mins > 0:
            if not np.isfinite(rec["time"]) or mins > rec["time"]:
                rec["time"] = mins

        matches = _to_float_or_nan(item.get("MatchesPlayed"))
        if np.isfinite(matches) and matches > 0:
            if not np.isfinite(rec["games"]) or matches > rec["games"]:
                rec["games"] = matches

        positions = item.get("Positions")
        if isinstance(positions, list) and 11 in positions:
            rec["_is_gk"] = True

        return rec

    # Popola tutte le statistiche
    for item in extracted.get("mins_played", []):
        rec = _get_or_create_player(item)
        if rec is None:
            continue
        stat_val = _to_float_or_nan(item.get("StatValue"))
        if np.isfinite(stat_val) and stat_val > 0 and (not np.isfinite(rec["time"]) or stat_val > rec["time"]):
            rec["time"] = stat_val
        sub_val = _to_float_or_nan(item.get("SubStatValue"))
        if np.isfinite(sub_val) and sub_val > 0 and not np.isfinite(rec["games"]):
            rec["games"] = sub_val

    for item in extracted.get("expected_goals", []):
        rec = _get_or_create_player(item)
        if rec is None:
            continue
        xg_val = _to_float_or_nan(item.get("StatValue"))
        if np.isfinite(xg_val):
            rec["xG"] = xg_val
        goals_sub = _to_float_or_nan(item.get("SubStatValue"))
        if np.isfinite(goals_sub) and not np.isfinite(rec["goals"]):
            rec["goals"] = goals_sub

    for item in extracted.get("expected_assists", []):
        rec = _get_or_create_player(item)
        if rec is None:
            continue
        xa_val = _to_float_or_nan(item.get("StatValue"))
        if np.isfinite(xa_val):
            rec["xA"] = xa_val
        ass_sub = _to_float_or_nan(item.get("SubStatValue"))
        if np.isfinite(ass_sub) and not np.isfinite(rec["assists"]):
            rec["assists"] = ass_sub

    for item in extracted.get("goals", []):
        rec = _get_or_create_player(item)
        if rec is None:
            continue
        val = _to_float_or_nan(item.get("StatValue"))
        if np.isfinite(val):
            rec["goals"] = val

    for item in extracted.get("goal_assist", []):
        rec = _get_or_create_player(item)
        if rec is None:
            continue
        val = _to_float_or_nan(item.get("StatValue"))
        if np.isfinite(val):
            rec["assists"] = val

    for item in extracted.get("yellow_card", []):
        rec = _get_or_create_player(item)
        if rec is None:
            continue
        val = _to_float_or_nan(item.get("StatValue"))
        if np.isfinite(val):
            rec["yellow_cards"] = val

    for item in extracted.get("red_card", []):
        rec = _get_or_create_player(item)
        if rec is None:
            continue
        val = _to_float_or_nan(item.get("StatValue"))
        if np.isfinite(val):
            rec["red_cards"] = val

    for item in extracted.get("total_att_assist", []):
        rec = _get_or_create_player(item)
        if rec is None:
            continue
        val = _to_float_or_nan(item.get("StatValue"))
        if np.isfinite(val):
            rec["key_passes"] = val

    for item in extracted.get("goals_conceded", []):
        rec = _get_or_create_player(item)
        if rec is None:
            continue
        rec["_is_gk"] = True
        gc_p90 = _to_float_or_nan(item.get("StatValue"))
        gc_tot = _to_float_or_nan(item.get("SubStatValue"))
        if np.isfinite(gc_p90):
            rec["_gc_per_90"] = gc_p90
        if np.isfinite(gc_tot):
            rec["goals_conceded"] = gc_tot

    for item in extracted.get("_goals_prevented", []):
        rec = _get_or_create_player(item)
        if rec is None:
            continue
        rec["_is_gk"] = True
        gp_val = _to_float_or_nan(item.get("StatValue"))
        gc_tot = _to_float_or_nan(item.get("SubStatValue"))
        if np.isfinite(gp_val):
            rec["goals_prevented"] = gp_val
        if np.isfinite(gc_tot) and not np.isfinite(rec["goals_conceded"]):
            rec["goals_conceded"] = gc_tot

    # Assembla righe finali applicando default 0.0 solo per le categorie effettivamente scaricate
    has_xg_feed = "expected_goals" in non_empty_stats
    has_xa_feed = "expected_assists" in non_empty_stats
    has_goals_feed = "goals" in non_empty_stats or has_xg_feed
    has_ass_feed = "goal_assist" in non_empty_stats or has_xa_feed
    has_yc_feed = "yellow_card" in non_empty_stats
    has_rc_feed = "red_card" in non_empty_stats

    rows: list[dict[str, Any]] = []
    for rec in players.values():
        if has_xg_feed and not np.isfinite(rec["xG"]):
            rec["xG"] = 0.0
        if has_xa_feed and not np.isfinite(rec["xA"]):
            rec["xA"] = 0.0
        if has_goals_feed and not np.isfinite(rec["goals"]):
            rec["goals"] = 0.0
        if has_ass_feed and not np.isfinite(rec["assists"]):
            rec["assists"] = 0.0
        if has_yc_feed and not np.isfinite(rec["yellow_cards"]):
            rec["yellow_cards"] = 0.0
        if has_rc_feed and not np.isfinite(rec["red_cards"]):
            rec["red_cards"] = 0.0

        # Stima xGA portieri: goals_conceded + goals_prevented
        gc_tot = rec["goals_conceded"]
        if not np.isfinite(gc_tot) and np.isfinite(rec["_gc_per_90"]) and np.isfinite(rec["time"]) and rec["time"] > 0:
            gc_tot = rec["_gc_per_90"] * (rec["time"] / 90.0)
            rec["goals_conceded"] = gc_tot

        gp_val = rec["goals_prevented"]
        if np.isfinite(gc_tot) and np.isfinite(gp_val):
            rec["xGA"] = round(max(0.0, gc_tot + gp_val), 3)
        elif np.isfinite(gc_tot):
            rec["xGA"] = round(max(0.0, gc_tot), 3)

        rows.append(
            {
                "understat_id": f"fotmob_{rec['fotmob_id']}",
                "player_name": rec["player_name"],
                "team_title": ",".join(rec["teams"]),
                "games": rec["games"],
                "time": rec["time"],
                "goals": rec["goals"],
                "assists": rec["assists"],
                "xG": rec["xG"],
                "xA": rec["xA"],
                "npxG": rec["npxG"],
                "xGA": rec["xGA"],
                "shots": rec["shots"],
                "key_passes": rec["key_passes"],
                "yellow_cards": rec["yellow_cards"],
                "red_cards": rec["red_cards"],
                "position": "GK" if rec["_is_gk"] else "",
                "xGChain": rec["xGChain"],
                "xGBuildup": rec["xGBuildup"],
                "goals_conceded": rec["goals_conceded"],
                "goals_prevented": rec["goals_prevented"],
            }
        )

    raw_df = pd.DataFrame(rows)
    if raw_df.empty:
        return _empty_understat_df()

    norm_df = _normalize_understat_df(raw_df)
    # Preserva temporaneamente colonne diagnostiche portieri come attributo opzionale in CSV
    for extra_col in ("goals_conceded", "goals_prevented"):
        norm_df[extra_col] = pd.to_numeric(raw_df[extra_col], errors="coerce").to_numpy()
    return norm_df


def load_fotmob_stats(
    cache_path: Path | str = DEFAULT_FOTMOB_CACHE,
) -> pd.DataFrame:
    """Carica le statistiche FotMob dalla cache locale `data/raw/fotmob_stats.csv`."""
    cache_file = Path(cache_path)
    if not cache_file.exists():
        return _empty_understat_df()
    try:
        cached = pd.read_csv(cache_file)
        if cached.empty:
            return _empty_understat_df()
        return _normalize_understat_df(cached)
    except Exception as exc:
        logger.warning("Impossibile leggere la cache FotMob %s: %s", cache_file, exc)
        return _empty_understat_df()


def _is_fotmob_cache_fresh(
    cache_file: Path,
    max_age_days: int = FOTMOB_CACHE_MAX_AGE_DAYS,
) -> bool:
    """Verifica se la cache FotMob esiste ed è più recente di `max_age_days` giorni."""
    if not cache_file.exists():
        return False
    try:
        age_seconds = time.time() - cache_file.stat().st_mtime
        return age_seconds <= float(max_age_days) * 86400.0
    except OSError:
        return False


def _fetch_fotmob_stats_with_source(
    league_id: int = FOTMOB_LEAGUE_ID,
    cache_path: Path | str = DEFAULT_FOTMOB_CACHE,
    force_refresh: bool = False,
    max_age_days: int = FOTMOB_CACHE_MAX_AGE_DAYS,
    timeout: int = 20,
) -> tuple[pd.DataFrame, str]:
    """Scarica le statistiche FotMob live o usa la cache locale, restituendo `(df, source)`."""
    cache_file = Path(cache_path)

    if not force_refresh and _is_fotmob_cache_fresh(cache_file, max_age_days=max_age_days):
        cached = load_fotmob_stats(cache_file)
        if not cached.empty and (cached["xG"].notna().any() or cached["xGA"].notna().any()):
            logger.info("Caricate %d righe FotMob dalla cache %s", len(cached), cache_file)
            return cached, "fotmob_cache"

    page_url = FOTMOB_STATS_PAGE_URL_TEMPLATE.format(league_id=league_id)
    try:
        session = requests.Session()
        resp = session.get(page_url, headers=FOTMOB_HTTP_HEADERS, timeout=timeout)
        resp.raise_for_status()
        stat_urls = _extract_fotmob_stat_urls(resp.text)

        if not stat_urls:
            raise ValueError("Nessun URL statistico giocatore estratto da FotMob __NEXT_DATA__.")

        json_headers = {
            "User-Agent": FOTMOB_HTTP_HEADERS["User-Agent"],
            "Accept": "application/json",
            "Accept-Language": FOTMOB_HTTP_HEADERS["Accept-Language"],
        }
        payloads: dict[str, dict[str, Any]] = {}
        for stat_name in FOTMOB_TARGET_STATS:
            ep_url = stat_urls.get(stat_name)
            if not ep_url:
                continue
            try:
                ep_resp = session.get(ep_url, headers=json_headers, timeout=timeout)
                ep_resp.raise_for_status()
                payloads[stat_name] = ep_resp.json()
            except Exception as ep_exc:
                logger.warning("Errore nel download statistica FotMob '%s': %s", stat_name, ep_exc)

        parsed_df = parse_fotmob_stat_payloads(payloads)
        if not parsed_df.empty and (parsed_df["xG"].notna().any() or parsed_df["xGA"].notna().any()):
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            parsed_df.to_csv(cache_file, index=False)
            logger.info(
                "Scaricate e salvate %d righe FotMob (league_id=%d) in %s",
                len(parsed_df),
                league_id,
                cache_file,
            )
            return _normalize_understat_df(parsed_df), "fotmob_live"

        logger.warning("FotMob ha restituito un dataset vuoto o privo di xG/xGA (league_id=%d)", league_id)
    except Exception as exc:
        logger.warning("Errore nel download da FotMob (league_id=%d): %s", league_id, exc)

    # Fallback pulito sulla cache locale anche se più vecchia di max_age_days
    cached = load_fotmob_stats(cache_file)
    if not cached.empty and (cached["xG"].notna().any() or cached["xGA"].notna().any()):
        logger.info("Fallback su cache FotMob esistente: %s", cache_file)
        return cached, "fotmob_cache"

    return _empty_understat_df(), "fallback"


def fetch_fotmob_stats(
    league_id: int = FOTMOB_LEAGUE_ID,
    cache_path: Path | str = DEFAULT_FOTMOB_CACHE,
    force_refresh: bool = False,
    max_age_days: int = FOTMOB_CACHE_MAX_AGE_DAYS,
    timeout: int = 20,
) -> pd.DataFrame:
    """Scarica le statistiche avanzate da FotMob (Serie A) o legge dalla cache locale.

    Aggiorna automaticamente da rete se `fotmob_stats.csv` manca, ha più di `max_age_days`
    giorni o `force_refresh=True`, con fallback pulito sulla cache esistente in caso di errore.
    """
    df, _ = _fetch_fotmob_stats_with_source(
        league_id=league_id,
        cache_path=cache_path,
        force_refresh=force_refresh,
        max_age_days=max_age_days,
        timeout=timeout,
    )
    return df


def _extract_fotmob_next_data(html_or_next_data: str | dict[str, Any]) -> dict[str, Any]:
    """Estrae il dizionario `__NEXT_DATA__` da una pagina HTML FotMob o da un dict già parsato."""
    if isinstance(html_or_next_data, dict):
        return html_or_next_data
    match = re.search(
        r'<script\s+id="__NEXT_DATA__"[^>]*>(.*?)</script>',
        str(html_or_next_data),
        flags=re.DOTALL,
    )
    if not match:
        raise ValueError('Tag <script id="__NEXT_DATA__"> non trovato nella pagina FotMob.')
    data = json.loads(match.group(1))
    return data if isinstance(data, dict) else {}


def _format_kickoff_rome(utc_str: str) -> str:
    """Converte un timestamp ISO UTC FotMob (es. `'2026-12-04T19:45:00Z'`) in ora italiana `'YYYY-MM-DD HH:MM'`."""
    raw = str(utc_str or "").strip()
    if not raw:
        return ""
    try:
        parsed = dt.datetime.fromisoformat(raw.replace("Z", "+00:00"))
        local_dt = parsed.astimezone(ZoneInfo("Europe/Rome"))
        return local_dt.strftime("%Y-%m-%d %H:%M")
    except Exception:
        return raw


def _parse_scores_str(scores_str: Any) -> tuple[float, float]:
    """Parsa `'GF-GA'` (es. `'30-10'`) dalla classifica FotMob."""
    if not scores_str:
        return float("nan"), float("nan")
    m = re.match(r"^\s*(\d+)\s*[-:]\s*(\d+)\s*$", str(scores_str))
    if not m:
        return float("nan"), float("nan")
    return float(m.group(1)), float(m.group(2))


def parse_fotmob_fixtures_and_table(
    html_or_next_data: str | dict[str, Any],
    target_round: int | None = None,
    table_html_or_next_data: str | dict[str, Any] | None = None,
    home_factor: float = SERIE_A_HOME_FACTOR,
    away_factor: float = SERIE_A_AWAY_FACTOR,
    default_avg_goals: float = SERIE_A_DEFAULT_AVG_GOALS,
    shrinkage_k: float = 6.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parsa partite e classifica/xG di squadra da FotMob `__NEXT_DATA__` e stima `lambda_casa`/`lambda_trasferta`.

    Args:
        html_or_next_data: HTML o dict `__NEXT_DATA__` della pagina fixtures FotMob.
        target_round: Giornata target (es. `G + 1`). Se `None` o non presente, sceglie la prima
            giornata futura non ancora iniziata.
        table_html_or_next_data: Eventuale pagina/dict separato `table` se non incluso nel primo payload.
        home_factor: Fattore campo casa Serie A (default `1.10`).
        away_factor: Fattore trasferta Serie A (default `0.90`).
        default_avg_goals: Media gol/partita per squadra di fallback (default `1.30`).
        shrinkage_k: Peso prior shrinkage verso media lega (default `6.0` partite).

    Returns:
        `(fixtures_df, team_profiles_df)` dove `fixtures_df` rispetta `CALENDARIO_QUOTE_COLS`.
    """
    next_data = _extract_fotmob_next_data(html_or_next_data)
    page_props = next_data.get("props", {}).get("pageProps", {})

    table_props = page_props
    if table_html_or_next_data is not None:
        table_props = _extract_fotmob_next_data(table_html_or_next_data).get("props", {}).get("pageProps", {})

    # 1. Estrae classifica e xG/xGA per squadra
    table_list = table_props.get("table")
    if not table_list and table_props is not page_props:
        table_list = page_props.get("table")

    table_all_rows: list[dict[str, Any]] = []
    table_xg_rows: list[dict[str, Any]] = []
    if isinstance(table_list, list) and table_list:
        t0 = table_list[0]
        if isinstance(t0, dict):
            inner_tbl = t0.get("data", {}).get("table", {})
            if isinstance(inner_tbl, dict):
                if isinstance(inner_tbl.get("all"), list):
                    table_all_rows = [r for r in inner_tbl["all"] if isinstance(r, dict)]
                if isinstance(inner_tbl.get("xg"), list):
                    table_xg_rows = [r for r in inner_tbl["xg"] if isinstance(r, dict)]

    xg_by_team: dict[str, tuple[float, float]] = {}
    for row in table_xg_rows:
        t_raw = str(row.get("name") or row.get("teamName") or row.get("shortName") or "").strip()
        if not t_raw:
            continue
        t_norm = _normalize_team(t_raw)
        xg_val = _to_float_or_nan(row.get("xg"))
        xga_val = _to_float_or_nan(row.get("xgConceded"))
        xg_by_team[t_norm] = (xg_val, xga_val)

    profile_rows: list[dict[str, Any]] = []
    for row in table_all_rows:
        t_raw = str(row.get("name") or row.get("shortName") or "").strip()
        if not t_raw:
            continue
        team_canon = canonical_team_name(t_raw)
        t_norm = _normalize_team(team_canon)
        played = _to_float_or_nan(row.get("played"))
        gf, ga = _parse_scores_str(row.get("scoresStr"))
        if not np.isfinite(gf):
            gf = _to_float_or_nan(row.get("goalsFor"))
        if not np.isfinite(ga):
            ga = _to_float_or_nan(row.get("goalsAgainst"))

        xg_val, xga_val = xg_by_team.get(t_norm, (float("nan"), float("nan")))
        p_safe = played if (np.isfinite(played) and played > 0) else float("nan")
        gf_pg = (gf / p_safe) if (np.isfinite(gf) and np.isfinite(p_safe)) else float("nan")
        ga_pg = (ga / p_safe) if (np.isfinite(ga) and np.isfinite(p_safe)) else float("nan")
        xg_pg = (xg_val / p_safe) if (np.isfinite(xg_val) and np.isfinite(p_safe)) else float("nan")
        xga_pg = (xga_val / p_safe) if (np.isfinite(xga_val) and np.isfinite(p_safe)) else float("nan")

        profile_rows.append(
            {
                "Squadra": team_canon,
                "Squadra_norm": t_norm,
                "played": played if np.isfinite(played) else 0.0,
                "GF": gf,
                "GA": ga,
                "xG": xg_val,
                "xGA": xga_val,
                "gf_pg": gf_pg,
                "ga_pg": ga_pg,
                "xg_pg": xg_pg,
                "xga_pg": xga_pg,
            }
        )

    profiles_df = pd.DataFrame(profile_rows)
    if not profiles_df.empty:
        valid_gf = profiles_df["gf_pg"].dropna()
        valid_xg = profiles_df["xg_pg"].dropna()
        if not valid_gf.empty and not valid_xg.empty:
            league_avg = float(0.45 * valid_gf.mean() + 0.55 * valid_xg.mean())
        elif not valid_gf.empty:
            league_avg = float(valid_gf.mean())
        else:
            league_avg = default_avg_goals
        if not np.isfinite(league_avg) or league_avg <= 0.4:
            league_avg = default_avg_goals

        att_rates: list[float] = []
        def_rates: list[float] = []
        for rec in profiles_df.to_dict(orient="records"):
            pl = float(rec["played"])
            w_t = pl / (pl + shrinkage_k) if pl > 0 else 0.0
            gf_pg, xg_pg = rec["gf_pg"], rec["xg_pg"]
            ga_pg, xga_pg = rec["ga_pg"], rec["xga_pg"]

            if np.isfinite(gf_pg) and np.isfinite(xg_pg):
                raw_att = 0.45 * gf_pg + 0.55 * xg_pg
            elif np.isfinite(gf_pg):
                raw_att = gf_pg
            elif np.isfinite(xg_pg):
                raw_att = xg_pg
            else:
                raw_att = league_avg

            if np.isfinite(ga_pg) and np.isfinite(xga_pg):
                raw_def = 0.45 * ga_pg + 0.55 * xga_pg
            elif np.isfinite(ga_pg):
                raw_def = ga_pg
            elif np.isfinite(xga_pg):
                raw_def = xga_pg
            else:
                raw_def = league_avg

            att_rates.append(round(w_t * raw_att + (1.0 - w_t) * league_avg, 4))
            def_rates.append(round(w_t * raw_def + (1.0 - w_t) * league_avg, 4))

        profiles_df["att_rate"] = att_rates
        profiles_df["def_rate"] = def_rates
    else:
        league_avg = default_avg_goals

    att_map = (
        dict(zip(profiles_df["Squadra_norm"], profiles_df["att_rate"]))
        if not profiles_df.empty
        else {}
    )
    def_map = (
        dict(zip(profiles_df["Squadra_norm"], profiles_df["def_rate"]))
        if not profiles_df.empty
        else {}
    )

    # 2. Estrae partite della giornata target
    fixtures_obj = page_props.get("fixtures", {})
    all_matches = fixtures_obj.get("allMatches", []) if isinstance(fixtures_obj, dict) else []
    if not isinstance(all_matches, list) or not all_matches:
        return pd.DataFrame(columns=list(CALENDARIO_QUOTE_COLS)), profiles_df

    parsed_matches: list[dict[str, Any]] = []
    for match in all_matches:
        if not isinstance(match, dict):
            continue
        raw_round = match.get("round")
        if raw_round is None or str(raw_round).strip() == "":
            raw_round = match.get("roundName")
        try:
            rnd = int(str(raw_round).strip())
        except (TypeError, ValueError):
            continue

        home_obj = match.get("home") or {}
        away_obj = match.get("away") or {}
        status_obj = match.get("status") or {}

        home_raw = str(home_obj.get("name") or home_obj.get("shortName") or "").strip()
        away_raw = str(away_obj.get("name") or away_obj.get("shortName") or "").strip()
        if not home_raw or not away_raw:
            continue

        parsed_matches.append(
            {
                "round": rnd,
                "home": canonical_team_name(home_raw),
                "away": canonical_team_name(away_raw),
                "utc_time": str(status_obj.get("utcTime", "") or ""),
                "started": bool(status_obj.get("started", False)),
                "finished": bool(status_obj.get("finished", False)),
                "cancelled": bool(status_obj.get("cancelled", False)),
            }
        )

    if not parsed_matches:
        return pd.DataFrame(columns=list(CALENDARIO_QUOTE_COLS)), profiles_df

    available_rounds = sorted({m["round"] for m in parsed_matches})
    unplayed_rounds = sorted(
        {m["round"] for m in parsed_matches if not m["finished"] and not m["started"] and not m["cancelled"]}
    )

    if target_round is not None and int(target_round) in available_rounds:
        selected_round = int(target_round)
    elif unplayed_rounds:
        selected_round = unplayed_rounds[0]
    else:
        selected_round = available_rounds[-1]

    round_matches = [m for m in parsed_matches if m["round"] == selected_round]
    round_matches.sort(key=lambda m: (m["utc_time"], m["home"]))

    # 3. Modello moltiplicativo: attacco × difesa avversaria × fattore campo
    fixture_rows: list[dict[str, Any]] = []
    for m in round_matches:
        h_name = m["home"]
        a_name = m["away"]
        h_norm = _normalize_team(h_name)
        a_norm = _normalize_team(a_name)

        att_h = att_map.get(h_norm, league_avg) / league_avg
        def_h = def_map.get(h_norm, league_avg) / league_avg
        att_a = att_map.get(a_norm, league_avg) / league_avg
        def_a = def_map.get(a_norm, league_avg) / league_avg

        lam_h = float(np.clip(league_avg * att_h * def_a * home_factor, 0.35, 3.80))
        lam_a = float(np.clip(league_avg * att_a * def_h * away_factor, 0.30, 3.50))

        fixture_rows.append(
            {
                "Giornata": selected_round,
                "Casa": h_name,
                "Trasferta": a_name,
                "Data_Ora": _format_kickoff_rome(m["utc_time"]),
                "lambda_casa": round(lam_h, 3),
                "lambda_trasferta": round(lam_a, 3),
                "quota_1": np.nan,
                "quota_X": np.nan,
                "quota_2": np.nan,
                "quota_over25": np.nan,
                "fonte": "fotmob",
            }
        )

    fixtures_df = pd.DataFrame(fixture_rows, columns=list(CALENDARIO_QUOTE_COLS))
    return fixtures_df, profiles_df


def fetch_fotmob_fixtures_and_table(
    target_round: int | None = None,
    league_id: int = FOTMOB_LEAGUE_ID,
    output_path: Path | str | None = DEFAULT_CALENDARIO_QUOTE_PATH,
    force_fixtures: bool = False,
    timeout: int = 20,
) -> pd.DataFrame:
    """Scarica calendario `G + 1` e forza squadre da FotMob e salva `data/raw/calendario_quote.csv`.

    Preserva eventuali quote manuali (`quota_1`, `quota_X`, `quota_2`, `quota_over25`) già
    inserite per la stessa giornata, salvo `force_fixtures=True`. In caso di errore di rete,
    restituisce il file esistente (se presente) o un DataFrame vuoto senza crashare.
    """
    out_file = Path(output_path) if output_path is not None else None
    fixtures_url = FOTMOB_FIXTURES_PAGE_URL_TEMPLATE.format(league_id=league_id)

    try:
        session = requests.Session()
        resp = session.get(fixtures_url, headers=FOTMOB_HTTP_HEADERS, timeout=timeout)
        resp.raise_for_status()
        next_data = _extract_fotmob_next_data(resp.text)

        table_next_data: dict[str, Any] | None = None
        if not next_data.get("props", {}).get("pageProps", {}).get("table"):
            table_url = FOTMOB_TABLE_PAGE_URL_TEMPLATE.format(league_id=league_id)
            t_resp = session.get(table_url, headers=FOTMOB_HTTP_HEADERS, timeout=timeout)
            t_resp.raise_for_status()
            table_next_data = _extract_fotmob_next_data(t_resp.text)

        fixtures_df, _ = parse_fotmob_fixtures_and_table(
            html_or_next_data=next_data,
            target_round=target_round,
            table_html_or_next_data=table_next_data,
        )
        if fixtures_df.empty:
            raise ValueError("Nessuna partita estratta da FotMob fixtures.")

        # Preserva eventuali quote bookmaker manuali già salvate per la stessa giornata
        if out_file is not None and out_file.exists() and not force_fixtures:
            try:
                existing = pd.read_csv(out_file)
                if (
                    not existing.empty
                    and {"Giornata", "Casa", "Trasferta"}.issubset(existing.columns)
                ):
                    new_round = int(fixtures_df["Giornata"].iloc[0])
                    same_round = existing[
                        pd.to_numeric(existing["Giornata"], errors="coerce") == new_round
                    ]
                    if not same_round.empty:
                        odds_cols = ("quota_1", "quota_X", "quota_2", "quota_over25")
                        saved_odds: dict[tuple[str, str], dict[str, Any]] = {}
                        for rec in same_round.to_dict(orient="records"):
                            pair = (
                                _normalize_team(str(rec["Casa"])),
                                _normalize_team(str(rec["Trasferta"])),
                            )
                            vals = {
                                c: rec.get(c, np.nan)
                                for c in odds_cols
                                if c in rec and pd.notna(rec.get(c))
                            }
                            if vals:
                                saved_odds[pair] = vals
                        if saved_odds:
                            for idx, rec in enumerate(fixtures_df.to_dict(orient="records")):
                                pair = (
                                    _normalize_team(str(rec["Casa"])),
                                    _normalize_team(str(rec["Trasferta"])),
                                )
                                if pair in saved_odds:
                                    for c, val in saved_odds[pair].items():
                                        fixtures_df.at[idx, c] = val
                                    if all(k in saved_odds[pair] for k in ("quota_1", "quota_X", "quota_2")):
                                        fixtures_df.at[idx, "fonte"] = "quote_manuali"
            except Exception as exc:
                logger.warning("Impossibile preservare quote esistenti da %s: %s", out_file, exc)

        if out_file is not None:
            out_file.parent.mkdir(parents=True, exist_ok=True)
            fixtures_df.to_csv(out_file, index=False)
            logger.info(
                "Salvato calendario FotMob Giornata %s (%d partite) in %s",
                fixtures_df["Giornata"].iloc[0],
                len(fixtures_df),
                out_file,
            )

        return fixtures_df
    except Exception as exc:
        logger.warning("Errore nel download calendario/classifica FotMob: %s", exc)

    if out_file is not None and out_file.exists():
        try:
            existing = pd.read_csv(out_file)
            if not existing.empty:
                return existing
        except Exception:
            pass

    return pd.DataFrame(columns=list(CALENDARIO_QUOTE_COLS))


def load_advanced_stats(
    season: str = "2026",
    league: str = "Serie_A",
    understat_cache: Path | str = DEFAULT_UNDERSTAT_CACHE,
    fotmob_cache: Path | str = DEFAULT_FOTMOB_CACHE,
    fbref_stats_path: Path | str = DEFAULT_FBREF_STATS_PATH,
    fbref_gk_path: Path | str = DEFAULT_FBREF_GK_PATH,
    force_refresh_understat: bool = False,
    force_refresh_fotmob: bool = False,
    fotmob_league_id: int = FOTMOB_LEAGUE_ID,
    fotmob_max_age_days: int = FOTMOB_CACHE_MAX_AGE_DAYS,
) -> tuple[pd.DataFrame, str]:
    """Carica le statistiche avanzate con priorità: Understat → FotMob → FBref → Fallback.

    Returns:
        (advanced_df, source_name) dove `source_name` è uno tra:
        `'understat'`, `'fotmob_live'`, `'fotmob_cache'`, `'fbref'`, `'fallback'`.
    """
    us_df = fetch_understat_stats(
        season=season,
        league=league,
        cache_path=understat_cache,
        force_refresh=force_refresh_understat,
    )
    if not us_df.empty and us_df["xG"].notna().any():
        return us_df, "understat"

    fm_df, fm_source = _fetch_fotmob_stats_with_source(
        league_id=fotmob_league_id,
        cache_path=fotmob_cache,
        force_refresh=force_refresh_fotmob,
        max_age_days=fotmob_max_age_days,
    )
    if not fm_df.empty and (fm_df["xG"].notna().any() or fm_df["xGA"].notna().any()):
        logger.info("Sorgente avanzata attiva: %s (%d righe)", fm_source, len(fm_df))
        return fm_df, fm_source

    fbref_df = load_fbref_stats(stats_path=fbref_stats_path, gk_path=fbref_gk_path)
    if not fbref_df.empty and (fbref_df["xG"].notna().any() or fbref_df["xGA"].notna().any()):
        logger.info("Attivato Piano B FBref: caricate %d righe da %s", len(fbref_df), fbref_stats_path)
        return fbref_df, "fbref"

    return _empty_understat_df(), "fallback"


def _score_name_match(
    fc_surname: str,
    fc_initials: list[str],
    us_norm_name: str,
    same_team: bool,
) -> float:
    """Calcola lo score (0-100) tra un nome Fantacalcio.it e un nome Understat."""
    if not fc_surname or not us_norm_name:
        return 0.0

    us_tokens = us_norm_name.split()
    fc_tokens = fc_surname.split()
    k = len(fc_tokens)

    # 1. Confronto del cognome contro:
    #    - nome completo Understat
    #    - ultimi k token (tipico "Nome Cognome")
    #    - qualsiasi finestra di k token (es. nomi spagnoli/portoghesi "Nome Cognome1 Cognome2")
    #    - singolo token (soprannomi come "Wesley", "Bremer", "Ramon", "Kaiki", "Beto")
    candidates_for_surname: list[str] = [us_norm_name]
    if len(us_tokens) >= k:
        for i in range(len(us_tokens) - k + 1):
            candidates_for_surname.append(" ".join(us_tokens[i : i + k]))
    if k == 1:
        candidates_for_surname.extend(us_tokens)
        # Gestisce cognomi composti senza spazio su Fantacalcio (es. 'Delprato' vs 'Enrico Del Prato')
        if len(us_tokens) >= 2:
            for i in range(len(us_tokens) - 1):
                candidates_for_surname.append(us_tokens[i] + us_tokens[i + 1])

    best_surname_score = max(
        fuzz.ratio(fc_surname, cand) for cand in candidates_for_surname
    )
    # Controllo anche token_set_ratio per casi composti con ordine invertito
    set_ratio = fuzz.token_set_ratio(fc_surname, us_norm_name)
    # Se il cognome Fantacalcio è contenuto quasi esattamente in un token, premia best_surname_score
    base_score = max(best_surname_score, 0.92 * set_ratio)

    # 2. Disambiguazione tramite iniziali (es. 'Martinez L.' vs 'Martinez Jo.', 'Esposito F.P.')
    if fc_initials:
        # Trova i token esterni NON usati dal cognome
        remaining_tokens = list(us_tokens)
        for ft in fc_tokens:
            if remaining_tokens:
                best_idx = max(
                    range(len(remaining_tokens)),
                    key=lambda idx: fuzz.ratio(ft, remaining_tokens[idx]),
                )
                if fuzz.ratio(ft, remaining_tokens[best_idx]) >= 75:
                    remaining_tokens.pop(best_idx)

        matched_initials = 0
        for init in fc_initials:
            if any(tok.startswith(init) for tok in remaining_tokens):
                matched_initials += 1

        if matched_initials == len(fc_initials):
            base_score = min(100.0, base_score + 4.0)
        elif matched_initials > 0:
            base_score = max(0.0, base_score - 8.0)
        elif not remaining_tokens and same_team and best_surname_score >= 95.0:
            # Soprannome/mononimo senza nome proprio nella fonte (es. 'Ederson D.S.' -> 'Éderson', 'Vitinha O.' -> 'Vítinha')
            base_score = max(0.0, base_score - 6.0)
        else:
            # Iniziale esplicita contraddetta -> forte penalità per evitare falsi omonimi
            base_score = max(0.0, base_score - 28.0)

    # 3. Disambiguazione tramite squadra
    if not same_team:
        # Penalità per squadre diverse (consente comunque match esatti per trasferimenti recenti)
        base_score = max(0.0, base_score - 14.0)

    return round(float(base_score), 2)


def _load_existing_mapping(mapping_path: Path) -> dict[str, Any]:
    if not mapping_path.exists():
        return {}
    try:
        with mapping_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        logger.warning("Impossibile leggere %s: %s", mapping_path, exc)
        return {}


def merge_understat_stats(
    listone_df: pd.DataFrame,
    understat_df: pd.DataFrame,
    mapping_path: Path | str = DEFAULT_NAME_MAPPING_PATH,
    score_threshold: float = 85.0,
    verbose: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Esegue il merge tra listone Fantacalcio.it e Understat tramite rapidfuzz.

    Salva il dizionario di mapping in `data/processed/name_mapping.json` e stampa
    gli eventuali giocatori con match sotto `score_threshold` (default 85).
    Se `understat_df` è vuoto, aggiunge le colonne Understat come `NaN` senza errori.
    """
    merged = listone_df.copy()
    mapping_file = Path(mapping_path)
    existing_mapping = _load_existing_mapping(mapping_file)

    us_merge_cols = [
        "understat_id",
        "understat_name",
        "team_title",
        "games",
        "time",
        "goals",
        "assists",
        "xG",
        "xA",
        "npxG",
        "xGA",
        "shots",
        "key_passes",
        "yellow_cards",
        "red_cards",
        "position",
        "xGChain",
        "xGBuildup",
        "understat_match_score",
    ]

    if understat_df.empty:
        for col in us_merge_cols:
            merged[col] = np.nan
        mapping_file.parent.mkdir(parents=True, exist_ok=True)
        with mapping_file.open("w", encoding="utf-8") as fh:
            json.dump(existing_mapping, fh, ensure_ascii=False, indent=2)
        return merged, existing_mapping

    us_df = _normalize_understat_df(understat_df)

    # Pre-calcola metadati normalizzati per ogni giocatore Understat
    us_records: list[dict[str, Any]] = []
    us_by_name: dict[str, dict[str, Any]] = {}
    us_by_id: dict[str, dict[str, Any]] = {}
    for row in us_df.to_dict(orient="records"):
        rec = dict(row)
        rec["_norm_name"] = _normalize_text(rec["player_name"])
        rec["_teams"] = _split_understat_teams(rec["team_title"])
        us_records.append(rec)
        us_by_name[rec["player_name"]] = rec
        if rec["understat_id"]:
            us_by_id[rec["understat_id"]] = rec

    new_mapping: dict[str, Any] = dict(existing_mapping)
    matched_rows: list[dict[str, Any]] = []
    below_threshold: list[dict[str, Any]] = []

    for row in merged.to_dict(orient="records"):
        fc_name = str(row["Nome"]).strip()
        fc_team = str(row["Squadra"]).strip()
        fc_team_norm = _normalize_team(fc_team)
        fc_pv = int(row.get("Pv", 0))
        map_key = f"{fc_name} ({fc_team})"

        matched_rec: dict[str, Any] | None = None
        best_score = 0.0
        best_candidate_name = ""
        best_candidate_team = ""

        # 1. Rispetta eventuale override manuale in name_mapping.json
        override = existing_mapping.get(map_key) or existing_mapping.get(fc_name)
        if isinstance(override, dict) and override.get("manual"):
            ov_id = str(override.get("understat_id", "")).strip()
            ov_name = str(override.get("understat_name", "")).strip()
            if ov_id and ov_id in us_by_id:
                matched_rec = us_by_id[ov_id]
                best_score = 100.0
            elif ov_name and ov_name in us_by_name:
                matched_rec = us_by_name[ov_name]
                best_score = 100.0

        # 2. Fuzzy matching con rapidfuzz + disambiguazione squadra
        if matched_rec is None:
            fc_surname, fc_initials = _parse_fantacalcio_name(fc_name)
            best_rec: dict[str, Any] | None = None

            for us_rec in us_records:
                same_team = fc_team_norm in us_rec["_teams"]
                score = _score_name_match(
                    fc_surname=fc_surname,
                    fc_initials=fc_initials,
                    us_norm_name=us_rec["_norm_name"],
                    same_team=same_team,
                )
                if score > best_score:
                    best_score = score
                    best_rec = us_rec

            if best_rec is not None:
                best_candidate_name = best_rec["player_name"]
                best_candidate_team = best_rec["team_title"]

            if best_rec is not None and best_score >= score_threshold:
                matched_rec = best_rec
                new_mapping[map_key] = {
                    "fantacalcio_nome": fc_name,
                    "squadra": fc_team,
                    "understat_name": best_rec["player_name"],
                    "understat_id": best_rec["understat_id"],
                    "understat_team": best_rec["team_title"],
                    "score": best_score,
                    "manual": False,
                }
            else:
                below_threshold.append(
                    {
                        "Nome": fc_name,
                        "Squadra": fc_team,
                        "Pv": fc_pv,
                        "best_candidate": best_candidate_name,
                        "best_team": best_candidate_team,
                        "score": best_score,
                    }
                )

        if matched_rec is not None:
            matched_rows.append(
                {
                    "understat_id": matched_rec["understat_id"],
                    "understat_name": matched_rec["player_name"],
                    "team_title": matched_rec["team_title"],
                    "games": matched_rec["games"],
                    "time": matched_rec["time"],
                    "goals": matched_rec["goals"],
                    "assists": matched_rec["assists"],
                    "xG": matched_rec["xG"],
                    "xA": matched_rec["xA"],
                    "npxG": matched_rec["npxG"],
                    "xGA": matched_rec["xGA"],
                    "shots": matched_rec["shots"],
                    "key_passes": matched_rec["key_passes"],
                    "yellow_cards": matched_rec["yellow_cards"],
                    "red_cards": matched_rec["red_cards"],
                    "position": matched_rec["position"],
                    "xGChain": matched_rec["xGChain"],
                    "xGBuildup": matched_rec["xGBuildup"],
                    "understat_match_score": best_score,
                }
            )
        else:
            matched_rows.append({col: np.nan for col in us_merge_cols})

    us_aligned_df = pd.DataFrame(matched_rows, index=merged.index)
    for col in us_merge_cols:
        merged[col] = us_aligned_df[col]

    # Salva name_mapping.json ordinato
    mapping_file.parent.mkdir(parents=True, exist_ok=True)
    sorted_mapping = dict(sorted(new_mapping.items(), key=lambda kv: kv[0].lower()))
    with mapping_file.open("w", encoding="utf-8") as fh:
        json.dump(sorted_mapping, fh, ensure_ascii=False, indent=2)

    if verbose and below_threshold:
        pv_pos = [x for x in below_threshold if x["Pv"] > 0]
        pv_zero = [x for x in below_threshold if x["Pv"] == 0]
        print(
            f"\n[Understat Merge] Giocatori sotto soglia {score_threshold:.0f}: "
            f"{len(below_threshold)} totali ({len(pv_pos)} con Pv>0, {len(pv_zero)} con Pv==0)"
        )
        if pv_pos:
            print("  --- Con Pv > 0 (da verificare) ---")
            for item in sorted(pv_pos, key=lambda d: (-d["Pv"], -d["score"])):
                print(
                    f"  - {item['Nome']} ({item['Squadra']}, Pv={item['Pv']}) "
                    f"-> miglior candidato: {item['best_candidate']!r} "
                    f"({item['best_team']}) [score={item['score']:.1f}]"
                )
        if pv_zero:
            print(
                f"  --- Con Pv == 0: {len(pv_zero)} giocatori senza presenze a voto "
                f"(non presenti o non abbinati su Understat) ---"
            )

    return merged, sorted_mapping


def parse_rose_lega(
    path: Path | str = DEFAULT_ROSE_PATH,
    output_path: Path | str | None = DEFAULT_ROSTER_JSON_PATH,
    nome_lega: str = "Lega Principale",
    budget_asta: int = 500,
    modificatore_difesa: bool = True,
    squadra_utente: str | None = None,
    listone_df: pd.DataFrame | None = None,
    include_empty_teams: bool = False,
) -> dict[str, Any]:
    """Parsa `data/raw/rose_lega.xlsx` e genera il JSON della lega.

    Gestisce la struttura a blocchi affiancati (colonna Nome + colonna 'costo'
    separate da una colonna vuota) e ignora la riga riepilogativa 'totale'.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"File rose lega non trovato: {file_path}")

    listone_lookup: dict[str, dict[str, Any]] = {}
    if listone_df is not None and not listone_df.empty:
        for row in listone_df.to_dict(orient="records"):
            key = str(row["Nome"]).strip()
            listone_lookup[key] = {
                "id_fantacalcio": int(row["Id"]),
                "ruolo": str(row["R"]).strip(),
                "squadra_serie_a": str(row["Squadra"]).strip(),
            }

    wb = openpyxl.load_workbook(file_path, data_only=True, read_only=True)
    try:
        ws = wb["ROSE"] if "ROSE" in wb.sheetnames else wb.active
        rows = list(ws.iter_rows(values_only=True))
    finally:
        wb.close()

    if not rows:
        raise ValueError(f"Il file {file_path} è vuoto.")

    header_row = rows[0]
    rose: dict[str, list[dict[str, Any]]] = {}
    empty_teams: list[str] = []

    col_idx = 0
    num_cols = len(header_row)
    while col_idx < num_cols:
        raw_header = header_row[col_idx]
        if raw_header is None:
            col_idx += 1
            continue

        header_str = str(raw_header).strip()
        if not header_str or header_str.lower() == "costo":
            col_idx += 1
            continue

        # Verifica se la colonna successiva è 'costo'
        has_cost_col = (
            col_idx + 1 < num_cols
            and header_row[col_idx + 1] is not None
            and str(header_row[col_idx + 1]).strip().lower() == "costo"
        )

        players: list[dict[str, Any]] = []
        for data_row in rows[1:]:
            if col_idx >= len(data_row):
                continue
            raw_player = data_row[col_idx]
            if raw_player is None:
                continue
            player_name = str(raw_player).strip()
            if not player_name or player_name.lower() == "totale":
                continue

            cost_val = 0
            if has_cost_col and col_idx + 1 < len(data_row):
                cost_val = _to_int(data_row[col_idx + 1])

            entry: dict[str, Any] = {
                "nome": player_name,
                "costo": cost_val,
            }
            if player_name in listone_lookup:
                entry.update(listone_lookup[player_name])

            players.append(entry)

        if players or include_empty_teams:
            rose[header_str] = players
        else:
            empty_teams.append(header_str)

        col_idx += 2 if has_cost_col else 1

    if not rose:
        raise ValueError(f"Nessuna squadra valida trovata in {file_path}")

    selected_user_team = (
        squadra_utente if squadra_utente in rose else next(iter(rose.keys()))
    )

    payload: dict[str, Any] = {
        "nome_lega": nome_lega,
        "budget_asta": int(budget_asta),
        "modificatore_difesa": bool(modificatore_difesa),
        "squadra_utente": selected_user_team,
        "rose": rose,
    }

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with out_file.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)

    if empty_teams:
        logger.info("Squadre vuote ignorate in %s: %s", file_path.name, empty_teams)

    return payload


def run_ingestion(
    force_refresh_understat: bool = False,
    force_refresh_fotmob: bool = False,
    score_threshold: float = 85.0,
    verbose: bool = True,
    *,
    listone_path: Path | str | None = None,
    storico_dir: Path | str | None = None,
    voti_dir: Path | str | None = None,
    name_mapping_path: Path | str | None = None,
    understat_cache: Path | str | None = None,
    fotmob_cache: Path | str | None = None,
    fbref_stats_path: Path | str | None = None,
    fbref_gk_path: Path | str | None = None,
    roster_json_path: Path | str | None = None,
    rose_excel_path: Path | str | None = None,
    skip_network: bool = False,
) -> dict[str, Any]:
    """Esegue la pipeline completa di ingestion dati (Understat → FotMob → FBref → Fallback)."""
    listone_df = load_listone() if listone_path is None else load_listone(path=listone_path)

    eff_storico_dir = DEFAULT_STORICO_DIR if storico_dir is None else Path(storico_dir)
    if eff_storico_dir.exists():
        storico_df = (
            load_storico() if storico_dir is None else load_storico(storico_dir=eff_storico_dir)
        )
    else:
        storico_df = pd.DataFrame(
            columns=[
                "Id",
                "R",
                "Rm",
                "Nome",
                "Squadra",
                "Pv",
                "Mv",
                "Fm",
                "Gf",
                "Gs",
                "Rp",
                "Rc",
                "R+",
                "R-",
                "Ass",
                "Amm",
                "Esp",
                "Au",
                "Stagione",
                "Anno",
            ]
        )

    eff_voti_dir = DEFAULT_VOTI_DIR if voti_dir is None else Path(voti_dir)
    if eff_voti_dir.exists():
        voti_df = (
            load_voti_giornate() if voti_dir is None else load_voti_giornate(voti_dir=eff_voti_dir)
        )
    else:
        voti_df = pd.DataFrame(
            columns=[
                "G",
                "Id",
                "R",
                "Nome",
                "Squadra",
                "Voto",
                "Fantavoto",
                "ha_voto",
                "Gf",
                "Gs",
                "Rp",
                "Rs",
                "Rf",
                "Au",
                "Amm",
                "Esp",
                "Ass",
            ]
        )

    if bool(listone_df.attrs.get("needs_stats_reconstruction")) and not voti_df.empty:
        listone_df = reconstruct_listone_stats_from_voti(listone_df, voti_df)
    listone_source = (
        str(listone_df["listone_source"].dropna().iloc[0]).strip().lower()
        if "listone_source" in listone_df.columns and listone_df["listone_source"].notna().any()
        else "fantacalcio"
    )

    eff_us_cache = DEFAULT_UNDERSTAT_CACHE if understat_cache is None else understat_cache
    eff_fm_cache = DEFAULT_FOTMOB_CACHE if fotmob_cache is None else fotmob_cache
    eff_fb_stats = DEFAULT_FBREF_STATS_PATH if fbref_stats_path is None else fbref_stats_path
    eff_fb_gk = DEFAULT_FBREF_GK_PATH if fbref_gk_path is None else fbref_gk_path

    if skip_network:
        fm_cached = load_fotmob_stats(eff_fm_cache)
        if not fm_cached.empty and (
            fm_cached["xG"].notna().any() or fm_cached["xGA"].notna().any()
        ):
            advanced_df, advanced_source = fm_cached, "fotmob_cache"
        else:
            fbref_df = load_fbref_stats(
                stats_path=eff_fb_stats,
                gk_path=eff_fb_gk,
            )
            if not fbref_df.empty and (
                fbref_df["xG"].notna().any() or fbref_df["xGA"].notna().any()
            ):
                advanced_df, advanced_source = fbref_df, "fbref"
            else:
                advanced_df, advanced_source = _empty_understat_df(), "fallback"
    else:
        if (
            understat_cache is None
            and fotmob_cache is None
            and fbref_stats_path is None
            and fbref_gk_path is None
        ):
            advanced_df, advanced_source = load_advanced_stats(
                force_refresh_understat=force_refresh_understat,
                force_refresh_fotmob=force_refresh_fotmob,
            )
        else:
            advanced_df, advanced_source = load_advanced_stats(
                understat_cache=eff_us_cache,
                fotmob_cache=eff_fm_cache,
                fbref_stats_path=eff_fb_stats,
                fbref_gk_path=eff_fb_gk,
                force_refresh_understat=force_refresh_understat,
                force_refresh_fotmob=force_refresh_fotmob,
            )

    if name_mapping_path is None:
        merged_df, name_mapping = merge_understat_stats(
            listone_df,
            advanced_df,
            score_threshold=score_threshold,
            verbose=verbose,
        )
    else:
        merged_df, name_mapping = merge_understat_stats(
            listone_df,
            advanced_df,
            mapping_path=name_mapping_path,
            score_threshold=score_threshold,
            verbose=verbose,
        )
    merged_df["advanced_source"] = advanced_source
    merged_df["listone_source"] = listone_source

    roster_json = DEFAULT_ROSTER_JSON_PATH if roster_json_path is None else Path(roster_json_path)
    rose_excel = DEFAULT_ROSE_PATH if rose_excel_path is None else Path(rose_excel_path)
    roster_payload: dict[str, Any] = {"rose": {}}
    should_parse_raw_rose = not roster_json.exists()
    if roster_json.exists():
        try:
            roster_payload = json.loads(roster_json.read_text(encoding="utf-8"))
        except Exception:
            should_parse_raw_rose = True
            roster_payload = {"rose": {}}

    if not should_parse_raw_rose and rose_excel.exists():
        json_ts = roster_json.stat().st_mtime
        raw_src_ts = roster_payload.get("source_updated_at")
        if isinstance(raw_src_ts, (int, float)):
            json_ts = max(json_ts, float(raw_src_ts))
        elif isinstance(raw_src_ts, str) and raw_src_ts.strip():
            try:
                json_ts = max(json_ts, dt.datetime.fromisoformat(raw_src_ts.strip()).timestamp())
            except Exception:
                pass
        if rose_excel.stat().st_mtime > json_ts + 2.0:
            should_parse_raw_rose = True

    if should_parse_raw_rose and rose_excel.exists():
        roster_payload = parse_rose_lega(
            path=rose_excel,
            output_path=roster_json,
            listone_df=listone_df,
        )

    matched_count = int(merged_df["understat_id"].notna().sum())
    if verbose:
        print(
            f"\n[Ingestion completata] Listone: {len(merged_df)} giocatori | "
            f"Sorgente avanzata: {advanced_source.upper()} ({matched_count}/{len(merged_df)} match) | "
            f"Storico: {len(storico_df)} righe | "
            f"Voti giornate: {len(voti_df)} righe | "
            f"Squadre rose: {len(roster_payload['rose'])}"
        )

    return {
        "listone": merged_df,
        "storico": storico_df,
        "voti_giornate": voti_df,
        "understat": advanced_df,
        "advanced_source": advanced_source,
        "listone_source": listone_source,
        "name_mapping": name_mapping,
        "rosters": roster_payload,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run_ingestion(force_refresh_understat=False, verbose=True)
