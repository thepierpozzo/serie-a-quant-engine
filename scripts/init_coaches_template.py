"""Genera e popola `data/raw/coaches_map.csv` (allenatori 2026/27 dai voti + storico Wikipedia)."""

from __future__ import annotations

import argparse
import html as html_lib
import logging
import re
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import openpyxl
import pandas as pd
import requests

from engine.ingestion import (
    DATA_RAW_DIR,
    DEFAULT_STORICO_DIR,
    DEFAULT_VOTI_DIR,
    _normalize_team,
    load_storico,
)

logger = logging.getLogger(__name__)

DEFAULT_COACHES_OUTPUT = DATA_RAW_DIR / "coaches_map.csv"
CURRENT_SEASON_LABEL = "2026_27"
MIN_PREVALENT_MATCHDAYS: int = 15
TOTAL_SERIE_A_MATCHDAYS: int = 38

WIKIPEDIA_API_URL: str = "https://it.wikipedia.org/w/api.php"
WIKIPEDIA_HEADERS: dict[str, str] = {
    "User-Agent": (
        "SerieAQuantEngine/2.0 "
        "(https://github.com/serie-a-quant-engine/serie-a-quant-engine) requests"
    ),
    "Accept": "application/json",
    "Accept-Encoding": "gzip, deflate",
}
WIKIPEDIA_SEASON_PAGES: dict[str, str] = {
    "2023_24": "Serie_A_2023-2024",
    "2024_25": "Serie_A_2024-2025",
    "2025_26": "Serie_A_2025-2026",
}


def extract_current_coaches_from_voti(
    voti_dir: Path | str = DEFAULT_VOTI_DIR,
    sheet_name: str = "Fantacalcio",
) -> dict[str, str]:
    """Estrae la mappa `{Squadra: Allenatore}` dall'ultima giornata disponibile in `voti_giornate/*.xlsx`.

    Itera i file in ordine decrescente di giornata (es. g13 -> g12 -> ...) così da
    prendere sempre l'allenatore più aggiornato (includendo i subentri in corsa).
    """
    dir_path = Path(voti_dir)
    if not dir_path.exists():
        return {}

    numbered_files: list[tuple[int, Path]] = []
    for f in dir_path.glob("*.xlsx"):
        if f.name.startswith((".", "~$")):
            continue
        m = re.match(r"g(\d+)$", f.stem, flags=re.IGNORECASE)
        if m:
            numbered_files.append((int(m.group(1)), f))

    numbered_files.sort(key=lambda pair: pair[0], reverse=True)

    coaches_by_team: dict[str, str] = {}
    for _, file_path in numbered_files:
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

                if isinstance(c0, str) and c0.strip() == "Cod.":
                    header_seen = True
                    continue
                if row_idx <= 4:
                    continue
                if isinstance(c0, str) and c1 is None:
                    candidate = c0.strip()
                    if candidate and not candidate.upper().startswith(
                        ("VOTI ", "SOLO SU ", "QUESTO FILE", "E' DA ")
                    ):
                        current_team = candidate
                        header_seen = False
                    continue

                if not header_seen or not current_team:
                    continue

                ruolo = str(c1).strip().upper() if c1 is not None else ""
                if ruolo == "ALL":
                    coach_name = (
                        str(row[2]).strip() if len(row) > 2 and row[2] is not None else ""
                    )
                    if coach_name and current_team not in coaches_by_team:
                        coaches_by_team[current_team] = coach_name
        finally:
            wb.close()

    return dict(sorted(coaches_by_team.items(), key=lambda kv: kv[0].lower()))


def _clean_html_cell(cell_html: str, keep_breaks: bool = False) -> str:
    """Rimuove tag HTML e note `<sup>`, opzionalmente preservando `<br>` come `|`."""
    text = re.sub(r"<sup[^>]*>.*?</sup>", "", cell_html, flags=re.S | re.I)
    if keep_breaks:
        text = re.sub(r"<br\s*/?>", " | ", text, flags=re.I)
    text = re.sub(r"<[^>]+>", "", text)
    text = html_lib.unescape(text)
    text = re.sub(r"\[\d+\]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def _parse_coach_stint(segment: str) -> tuple[str, int]:
    """Estrae `(nome_allenatore, giornate)` da uno stint Wikipedia.

    Esempi:
      - 'Gian Piero Gasperini' -> ('Gian Piero Gasperini', 38)
      - 'Maurizio Sarri (1ª-28ª)' -> ('Maurizio Sarri', 28)
      - 'Giovanni Martusciello (29ª)' -> ('Giovanni Martusciello', 1)
      - 'Alessio Dionisi (1ª-20ª, 22ª-26ª)' -> ('Alessio Dionisi', 25)
    """
    cleaned = re.sub(r"\s+", " ", segment).strip()
    if not cleaned:
        return "", 0

    # Cerca parentesi contenenti giornate (es. '(1ª-28ª)', '(29ª)', '(1ª-8ª, 10ª-18ª)')
    paren_matches = list(re.finditer(r"\(([^)]*\d+[^)]*)\)", cleaned))
    if not paren_matches:
        name_only = cleaned.strip(" ,;-")
        return name_only, TOTAL_SERIE_A_MATCHDAYS if name_only else 0

    total_days = 0
    for pm in paren_matches:
        inside = pm.group(1)
        # Trova prima gli intervalli 'startª-endª' (con trattino o en-dash)
        range_spans: list[tuple[int, int]] = []
        for rm in re.finditer(r"(\d+)\s*[ªᵃ]?\s*[-–—]\s*(\d+)\s*[ªᵃ]?", inside):
            start_g = int(rm.group(1))
            end_g = int(rm.group(2))
            if end_g >= start_g:
                total_days += end_g - start_g + 1
            range_spans.append(rm.span())

        # Rimuove gli intervalli già contati e conta eventuali giornate singole '(29ª)'
        rem = inside
        for s_idx, e_idx in reversed(range_spans):
            rem = rem[:s_idx] + " " + rem[e_idx:]
        for _ in re.finditer(r"\b(\d+)\s*[ªᵃ]", rem):
            total_days += 1

    # Estrae il nome pulito rimuovendo le parentesi con giornate
    name = re.sub(r"\([^)]*\d+[^)]*\)", "", cleaned)
    name = re.sub(r"\s+", " ", name).strip(" ,;-")
    return name, total_days


def select_prevalent_coach(
    cell_text: str,
    min_matchdays: int = MIN_PREVALENT_MATCHDAYS,
) -> str:
    """Seleziona l'allenatore prevalente da una cella Wikipedia (sommando eventuali ritorni).

    Se nessun allenatore raggiunge almeno `min_matchdays` (default 15), restituisce `""`.
    """
    if not cell_text or not cell_text.strip():
        return ""

    segments = [seg.strip() for seg in re.split(r"\||\n", cell_text) if seg.strip()]
    totals: dict[str, int] = {}
    display_names: dict[str, str] = {}

    for seg in segments:
        name, days = _parse_coach_stint(seg)
        if not name or days <= 0:
            continue
        key = name.casefold()
        totals[key] = totals.get(key, 0) + days
        display_names.setdefault(key, name)

    if not totals:
        return ""

    best_key, best_days = max(totals.items(), key=lambda kv: kv[1])
    if best_days < min_matchdays:
        return ""
    return display_names[best_key]


def parse_wikipedia_coaches_table(
    html_text: str,
    min_matchdays: int = MIN_PREVALENT_MATCHDAYS,
) -> dict[str, str]:
    """Parsa la tabella `"Allenatori e primatisti"` dall'HTML della MediaWiki API italiana.

    Returns:
        Dizionario `{Squadra: Allenatore_prevalente}` (stringa vuota se nessun tecnico >= min_matchdays).
    """
    if not html_text:
        return {}

    table_html: str | None = None
    m = re.search(
        r'id="Allenatori_e_primatisti".*?(<table[^>]*>.*?</table>)',
        html_text,
        flags=re.S | re.I,
    )
    if m:
        table_html = m.group(1)
    else:
        # Fallback: prima tabella con header Squadra + Allenatore
        for tm in re.finditer(r"<table[^>]*>.*?</table>", html_text, flags=re.S | re.I):
            cand = tm.group(0)
            if re.search(r"Squadra", cand, re.I) and re.search(r"Allenatore", cand, re.I):
                table_html = cand
                break

    if not table_html:
        return {}

    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", table_html, flags=re.S | re.I)
    result: dict[str, str] = {}

    for row_html in rows:
        cells = re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", row_html, flags=re.S | re.I)
        if len(cells) < 2:
            continue
        team = _clean_html_cell(cells[0], keep_breaks=False)
        if not team or team.lower() in ("squadra", "club", "team"):
            continue

        coach_cell = _clean_html_cell(cells[1], keep_breaks=True)
        if coach_cell.lower() in ("allenatore", "allenatori"):
            continue

        result[team] = select_prevalent_coach(coach_cell, min_matchdays=min_matchdays)

    return result


def _season_to_wikipedia_page(stagione: str) -> str | None:
    """Converte una chiave stagione (es. `'2023_24'`) nel titolo pagina Wikipedia italiana."""
    if stagione in WIKIPEDIA_SEASON_PAGES:
        return WIKIPEDIA_SEASON_PAGES[stagione]
    m = re.match(r"^(\d{4})_(\d{2})$", stagione.strip())
    if not m:
        return None
    start_year = int(m.group(1))
    return f"Serie_A_{start_year}-{start_year + 1}"


def fetch_wikipedia_season_coaches(
    page_title: str,
    min_matchdays: int = MIN_PREVALENT_MATCHDAYS,
    timeout: int = 25,
    session: requests.Session | None = None,
) -> dict[str, str]:
    """Scarica e parsa la tabella `"Allenatori e primatisti"` da it.wikipedia.org."""
    http = session or requests.Session()
    params = {
        "action": "parse",
        "page": page_title,
        "prop": "text",
        "format": "json",
        "formatversion": "2",
    }
    resp = http.get(WIKIPEDIA_API_URL, params=params, headers=WIKIPEDIA_HEADERS, timeout=timeout)
    resp.raise_for_status()
    payload: dict[str, Any] = resp.json()
    if "error" in payload:
        raise ValueError(f"Wikipedia API error per '{page_title}': {payload['error']}")
    html_text = str(payload.get("parse", {}).get("text", ""))
    return parse_wikipedia_coaches_table(html_text, min_matchdays=min_matchdays)


def build_coaches_template(
    output_path: Path | str = DEFAULT_COACHES_OUTPUT,
    voti_dir: Path | str = DEFAULT_VOTI_DIR,
    storico_dir: Path | str = DEFAULT_STORICO_DIR,
    current_season: str = CURRENT_SEASON_LABEL,
    force: bool = False,
    fetch_wikipedia: bool = False,
    min_matchdays: int = MIN_PREVALENT_MATCHDAYS,
    request_delay_s: float = 0.8,
) -> tuple[Path, pd.DataFrame, bool]:
    """Crea/popola `data/raw/coaches_map.csv` senza sovrascriverlo se già esistente (salvo `force=True`).

    Se `fetch_wikipedia=True`, interroga la MediaWiki API italiana per popolare le stagioni
    storiche presenti in `data/raw/storico_serie_a/*.xlsx`.

    Returns:
        (output_path, dataframe, written_flag)
    """
    out_file = Path(output_path)
    if out_file.exists() and not force:
        existing = pd.read_csv(out_file)
        return out_file, existing, False

    rows: list[dict[str, str]] = []

    # 1. Allenatori stagione corrente 2026_27 estratti dall'ultima giornata disponibile
    current_coaches = extract_current_coaches_from_voti(voti_dir=voti_dir)
    for squadra, allenatore in current_coaches.items():
        rows.append(
            {
                "Stagione": current_season,
                "Squadra": squadra,
                "Allenatore": allenatore,
            }
        )

    # 2. Stagioni storiche presenti in storico_serie_a/*.xlsx (opzionalmente popolate da Wikipedia)
    storico_path = Path(storico_dir)
    if storico_path.exists():
        storico_df = load_storico(storico_path)
        if not storico_df.empty and "Stagione" in storico_df.columns:
            seasons_desc = sorted(storico_df["Stagione"].unique(), reverse=True)
            session = requests.Session() if fetch_wikipedia else None

            for idx, stagione in enumerate(seasons_desc):
                wiki_by_team_norm: dict[str, str] = {}
                if fetch_wikipedia:
                    page_title = _season_to_wikipedia_page(str(stagione))
                    if page_title:
                        if idx > 0 and request_delay_s > 0:
                            time.sleep(request_delay_s)
                        try:
                            raw_map = fetch_wikipedia_season_coaches(
                                page_title=page_title,
                                min_matchdays=min_matchdays,
                                session=session,
                            )
                            wiki_by_team_norm = {
                                _normalize_team(team): coach for team, coach in raw_map.items()
                            }
                        except Exception as exc:
                            logger.warning(
                                "Impossibile scaricare allenatori Wikipedia per %s (%s): %s",
                                stagione,
                                page_title,
                                exc,
                            )

                teams = sorted(
                    storico_df.loc[storico_df["Stagione"] == stagione, "Squadra"]
                    .dropna()
                    .astype(str)
                    .str.strip()
                    .unique()
                )
                for squadra in teams:
                    if squadra:
                        coach = wiki_by_team_norm.get(_normalize_team(squadra), "")
                        rows.append(
                            {
                                "Stagione": str(stagione),
                                "Squadra": squadra,
                                "Allenatore": coach,
                            }
                        )

    df = pd.DataFrame(rows, columns=["Stagione", "Squadra", "Allenatore"])
    out_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_file, index=False)
    return out_file, df, True


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Genera/popola `data/raw/coaches_map.csv` per il calcolo FIA."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_COACHES_OUTPUT,
        help=f"Percorso di output CSV (default: {DEFAULT_COACHES_OUTPUT}).",
    )
    parser.add_argument(
        "--fetch-wikipedia",
        action="store_true",
        help="Interroga la MediaWiki API italiana per popolare gli allenatori storici 2023-2026.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Sovrascrive il file anche se esiste già.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    out_file, df, written = build_coaches_template(
        output_path=args.output,
        force=args.force,
        fetch_wikipedia=args.fetch_wikipedia,
    )
    if not written:
        print(
            f"[SKIP] {out_file} esiste già ({len(df)} righe): nessuna sovrascrittura. "
            "Usa --force per rigenerarlo."
        )
        return 0

    cur_rows = df[df["Stagione"] == CURRENT_SEASON_LABEL]
    hist_rows = df[df["Stagione"] != CURRENT_SEASON_LABEL]
    hist_filled = int((hist_rows["Allenatore"].fillna("").astype(str).str.strip() != "").sum())
    print(f"[OK] Generato file allenatori in {out_file}")
    print(f"  - Stagione {CURRENT_SEASON_LABEL}: {len(cur_rows)} allenatori estratti dall'ultima giornata")
    print(
        f"  - Stagioni storiche: {hist_filled}/{len(hist_rows)} righe popolate "
        f"({sorted(hist_rows['Stagione'].unique().tolist())})"
    )
    print("\nAllenatori 2026/27 rilevati:")
    for rec in cur_rows.to_dict(orient="records"):
        print(f"  - {rec['Squadra']:12s} -> {rec['Allenatore']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
