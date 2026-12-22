"""Importazione automatica rose da Excel (Leghe Fantacalcio), diff e backup JSON."""

from __future__ import annotations

import copy
import datetime as dt
import io
import json
import re
import time
import unicodedata
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Sequence

import openpyxl
import pandas as pd

from engine.ingestion import DATA_ROSTERS_DIR, DEFAULT_ROSTER_JSON_PATH

MTIME_SAFETY_MARGIN_SEC: float = 2.0
DEFAULT_CLASSIC_SLOTS: dict[str, int] = {"P": 3, "D": 8, "C": 8, "A": 6}
VALID_CLASSIC_ROLES: tuple[str, ...] = ("P", "D", "C", "A")


class _HTMLTableParser(HTMLParser):
    """Parser leggero stdlib per export `.xls` in formato tabella HTML (Leghe Fantacalcio)."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self._in_tr = False
        self._in_cell = False
        self._cur_row: list[str] = []
        self._cur_cell: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "tr":
            self._in_tr = True
            self._cur_row = []
        elif t in ("td", "th") and self._in_tr:
            self._in_cell = True
            self._cur_cell = []

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._cur_cell.append(data)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("td", "th") and self._in_cell:
            self._in_cell = False
            self._cur_row.append("".join(self._cur_cell).strip())
        elif t == "tr" and self._in_tr:
            self._in_tr = False
            if any(c for c in self._cur_row):
                self.rows.append(self._cur_row)


def _to_int(val: Any, default: int = 0) -> int:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return default
    if isinstance(val, (int, float)):
        return int(round(float(val)))
    s = str(val).strip()
    if not s:
        return default
    m = re.search(r"-?\d+", s.replace(".", "").replace(",", ""))
    return int(m.group(0)) if m else default


def _extract_credits_from_text(text: str) -> int | None:
    """Estrae eventuali crediti residui espressi in testo (es. `'Crediti residui: 42'`)."""
    m = re.search(
        r"(?:crediti\s*residui|budget\s*residuo|residui)\s*[:=\-]?\s*(\d+)",
        text,
        flags=re.IGNORECASE,
    )
    return int(m.group(1)) if m else None


def _read_excel_rows(excel_source: Path | str | bytes | Any) -> list[list[Any]]:
    """Legge le righe grezze dal primo foglio valido (`ROSE` se presente) supportando `.xlsx`, `.xls` e `BytesIO`."""
    raw_bytes: bytes
    filename_hint = ""
    if isinstance(excel_source, (str, Path)):
        src_path = Path(excel_source)
        if not src_path.exists():
            raise FileNotFoundError(f"File Excel rose non trovato: {src_path}")
        raw_bytes = src_path.read_bytes()
        filename_hint = src_path.name.lower()
    elif isinstance(excel_source, (bytes, bytearray)):
        raw_bytes = bytes(excel_source)
    elif hasattr(excel_source, "getvalue"):
        raw_bytes = bytes(excel_source.getvalue())
        filename_hint = str(getattr(excel_source, "name", "")).lower()
    elif hasattr(excel_source, "read"):
        if hasattr(excel_source, "seek"):
            try:
                excel_source.seek(0)
            except Exception:
                pass
        raw_bytes = bytes(excel_source.read())
        filename_hint = str(getattr(excel_source, "name", "")).lower()
    else:
        raise TypeError(f"Sorgente Excel non supportata: {type(excel_source)!r}")

    if not raw_bytes:
        raise ValueError("Il file Excel caricato è vuoto.")

    # 1. Tentativo standard openpyxl (.xlsx)
    try:
        wb = openpyxl.load_workbook(io.BytesIO(raw_bytes), data_only=True, read_only=True)
        try:
            sheet_name = "ROSE" if "ROSE" in wb.sheetnames else wb.sheetnames[0]
            ws = wb[sheet_name]
            rows = [list(r) for r in ws.iter_rows(values_only=True)]
        finally:
            wb.close()
        if rows:
            return rows
    except Exception:
        pass

    # 2. Export .xls HTML-table (comune in Leghe Fantacalcio)
    head_low = raw_bytes[:2048].lower()
    if b"<table" in head_low or b"<html" in head_low:
        text = raw_bytes.decode("utf-8", errors="ignore")
        parser = _HTMLTableParser()
        parser.feed(text)
        if parser.rows:
            return parser.rows

    # 3. Tentativo pandas / xlrd per .xls binari
    try:
        df_raw = pd.read_excel(io.BytesIO(raw_bytes), sheet_name=0, header=None)
        if not df_raw.empty:
            return df_raw.where(pd.notna(df_raw), None).values.tolist()
    except Exception as exc:
        raise ValueError(
            f"Impossibile leggere il file Excel ({filename_hint or 'upload'}): {exc}"
        ) from exc

    raise ValueError("Nessuna riga leggibile trovata nel file Excel rose.")


def _build_master_lookup(
    master_df: pd.DataFrame | None,
) -> tuple[dict[str, dict[str, Any]], dict[str, tuple[str, dict[str, Any]]]]:
    exact_map: dict[str, dict[str, Any]] = {}
    lower_map: dict[str, tuple[str, dict[str, Any]]] = {}
    if master_df is None or master_df.empty or "Nome" not in master_df.columns:
        return exact_map, lower_map

    for rec in master_df.to_dict(orient="records"):
        nm = str(rec.get("Nome", "")).strip()
        if not nm:
            continue
        meta = {
            "id_fantacalcio": int(_to_int(rec.get("Id"), 0)),
            "ruolo": str(rec.get("R", "")).strip().upper(),
            "squadra_serie_a": str(rec.get("Squadra", "")).strip(),
        }
        if nm not in exact_map:
            exact_map[nm] = meta
        lkey = nm.lower()
        if lkey not in lower_map:
            lower_map[lkey] = (nm, meta)
    return exact_map, lower_map


def _make_player_entry(
    raw_name: str,
    costo: int,
    exact_lookup: dict[str, dict[str, Any]],
    lower_lookup: dict[str, tuple[str, dict[str, Any]]],
    raw_role: str = "",
    raw_club: str = "",
) -> dict[str, Any]:
    clean_name = str(raw_name).strip()
    entry: dict[str, Any] = {"nome": clean_name, "costo": max(0, int(costo))}
    if clean_name in exact_lookup:
        entry.update(exact_lookup[clean_name])
    elif clean_name.lower() in lower_lookup:
        canon_name, meta = lower_lookup[clean_name.lower()]
        entry["nome"] = canon_name
        entry.update(meta)
    else:
        if raw_role:
            entry["ruolo"] = str(raw_role).strip().upper()[:1]
        if raw_club:
            entry["squadra_serie_a"] = str(raw_club).strip()
        entry.setdefault("id_fantacalcio", 0)
    return entry


def _parse_horizontal_blocks_layout(
    rows: list[list[Any]],
    exact_lookup: dict[str, dict[str, Any]],
    lower_lookup: dict[str, tuple[str, dict[str, Any]]],
    include_empty_teams: bool,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, int]] | None:
    """Parsa layout orizzontale affiancato `<Squadra> | costo` (formato standard `ROSE`)."""
    header_idx: int | None = None
    for idx, row in enumerate(rows[:10]):
        lowered = [str(c).strip().lower() if c is not None else "" for c in row]
        if "costo" in lowered and any(c and c != "costo" for c in lowered):
            # Evita di scambiare un'intestazione verticale `Ruolo | Calciatore | Costo` per layout orizzontale
            if any(k in lowered for k in ("calciatore", "giocatore", "ruolo", "qt.a", "qta")):
                continue
            header_idx = idx
            break

    if header_idx is None:
        return None

    header_row = rows[header_idx]
    rose: dict[str, list[dict[str, Any]]] = {}
    explicit_credits: dict[str, int] = {}

    col_idx = 0
    num_cols = len(header_row)
    while col_idx < num_cols:
        raw_h = header_row[col_idx]
        if raw_h is None:
            col_idx += 1
            continue
        team_name = str(raw_h).strip()
        if not team_name or team_name.lower() == "costo":
            col_idx += 1
            continue

        has_cost = (
            col_idx + 1 < num_cols
            and header_row[col_idx + 1] is not None
            and str(header_row[col_idx + 1]).strip().lower() == "costo"
        )

        players: list[dict[str, Any]] = []
        for data_row in rows[header_idx + 1 :]:
            if col_idx >= len(data_row):
                continue
            raw_player = data_row[col_idx]
            if raw_player is None:
                continue
            p_str = str(raw_player).strip()
            if not p_str:
                continue
            p_low = p_str.lower()
            if p_low == "totale":
                continue
            if any(k in p_low for k in ("crediti residui", "budget residuo", "residui")):
                if has_cost and col_idx + 1 < len(data_row) and data_row[col_idx + 1] is not None:
                    explicit_credits[team_name] = max(0, _to_int(data_row[col_idx + 1]))
                else:
                    parsed_cr = _extract_credits_from_text(p_str)
                    if parsed_cr is not None:
                        explicit_credits[team_name] = parsed_cr
                continue

            cost_val = (
                _to_int(data_row[col_idx + 1], 0)
                if has_cost and col_idx + 1 < len(data_row)
                else 0
            )
            players.append(_make_player_entry(p_str, cost_val, exact_lookup, lower_lookup))

        if players or include_empty_teams:
            rose[team_name] = players

        col_idx += 2 if has_cost else 1

    return rose, explicit_credits


def _detect_vertical_col_map(row: list[Any]) -> dict[str, int] | None:
    """Riconosce una riga intestazione del formato verticale `Ruolo / Calciatore / Squadra / Qt.A / Costo`."""
    mapping: dict[str, int] = {}
    for idx, cell in enumerate(row):
        if cell is None:
            continue
        tok = re.sub(r"[^a-z0-9]", "", str(cell).strip().lower())
        if not tok:
            continue
        if tok in ("r", "ruolo", "pos", "role"):
            mapping.setdefault("ruolo", idx)
        elif tok in ("calciatore", "giocatore", "nome", "player"):
            mapping.setdefault("nome", idx)
        elif tok in ("squadra", "team", "club", "squadraseriea"):
            mapping.setdefault("squadra", idx)
        elif tok in ("fantasquadra", "squadrafanta", "fantateam", "teamlega"):
            mapping.setdefault("fantasquadra", idx)
        elif tok in ("costo", "prezzo", "acquisto", "pagato", "cost"):
            mapping.setdefault("costo", idx)
        elif tok in ("qta", "quotazioneattuale", "quotazione"):
            mapping.setdefault("qta", idx)

    if "nome" in mapping and ("costo" in mapping or "ruolo" in mapping):
        return mapping
    return None


def _parse_vertical_blocks_layout(
    rows: list[list[Any]],
    exact_lookup: dict[str, dict[str, Any]],
    lower_lookup: dict[str, tuple[str, dict[str, Any]]],
    include_empty_teams: bool,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, int]] | None:
    """Parsa blocchi verticali `Ruolo / Calciatore / Squadra / Qt.A / Costo` (con team header e crediti residui)."""
    rose: dict[str, list[dict[str, Any]]] = {}
    explicit_credits: dict[str, int] = {}

    cur_team: str | None = None
    cur_col_map: dict[str, int] | None = None
    found_any_header = False
    pending_team_name: str | None = None

    for row in rows:
        non_empty = [
            (i, str(c).strip())
            for i, c in enumerate(row)
            if c is not None and str(c).strip() != ""
        ]
        if not non_empty:
            continue

        row_joined = " | ".join(txt for _, txt in non_empty)
        cr_found = _extract_credits_from_text(row_joined)
        if cr_found is not None:
            # Controlla se nella stessa riga c'è anche il nome squadra (prima del testo crediti)
            first_txt = non_empty[0][1]
            target_t = cur_team or pending_team_name
            if _extract_credits_from_text(first_txt) is None and not re.match(
                r"^(totale|crediti|budget)", first_txt, flags=re.IGNORECASE
            ):
                target_t = first_txt
                pending_team_name = first_txt
            if target_t:
                explicit_credits[target_t] = max(0, cr_found)
            # Se la riga è solo "Crediti residui: XX" o "[Team] | Crediti residui: XX", prosegui
            if len(non_empty) <= 2:
                continue

        col_map = _detect_vertical_col_map(row)
        if col_map is not None:
            found_any_header = True
            cur_col_map = col_map
            if pending_team_name:
                cur_team = pending_team_name
                rose.setdefault(cur_team, [])
                pending_team_name = None
            elif cur_team is None and "fantasquadra" not in col_map:
                cur_team = "Squadra 1"
                rose.setdefault(cur_team, [])
            continue

        first_txt = non_empty[0][1]
        first_low = first_txt.lower()
        if first_low.startswith("totale") or first_low in ("subtotale", "somma"):
            continue

        # Riga titolo squadra (es. ["Alpha FC", None, ...] oppure ["Alpha FC", "500"])
        if cur_col_map is None or (
            len(non_empty) <= 2
            and first_txt.upper() not in ("P", "D", "C", "A")
            and "nome" in (cur_col_map or {})
            and (
                len(non_empty) == 1
                or (
                    len(non_empty) == 2
                    and _extract_credits_from_text(non_empty[1][1]) is not None
                )
            )
        ):
            # Evita falsi positivi su nomi che non sembrano intestazioni se il blocco precedente ha già colonne
            if len(non_empty) == 1 or _extract_credits_from_text(row_joined) is not None:
                pending_team_name = first_txt
                if cur_col_map is None:
                    rose.setdefault(pending_team_name, [])
                continue

        if cur_col_map is None:
            continue

        nome_idx = cur_col_map["nome"]
        if nome_idx >= len(row) or row[nome_idx] is None:
            continue
        p_name = str(row[nome_idx]).strip()
        if not p_name or p_name.lower() in ("totale", "calciatore", "giocatore", "nome"):
            continue

        team_key = cur_team or "Squadra 1"
        if "fantasquadra" in cur_col_map and cur_col_map["fantasquadra"] < len(row):
            fs_val = row[cur_col_map["fantasquadra"]]
            if fs_val is not None and str(fs_val).strip():
                team_key = str(fs_val).strip()

        role_str = ""
        if "ruolo" in cur_col_map and cur_col_map["ruolo"] < len(row) and row[cur_col_map["ruolo"]] is not None:
            role_str = str(row[cur_col_map["ruolo"]]).strip().upper()
            if role_str in ("POR", "PORTIERE"):
                role_str = "P"
            elif role_str in ("DIF", "DIFENSORE"):
                role_str = "D"
            elif role_str in ("CEN", "CC", "CENTROCAMPISTA"):
                role_str = "C"
            elif role_str in ("ATT", "ATTACCANTE"):
                role_str = "A"

        club_str = ""
        if "squadra" in cur_col_map and cur_col_map["squadra"] < len(row) and row[cur_col_map["squadra"]] is not None:
            club_str = str(row[cur_col_map["squadra"]]).strip()

        cost_val = 0
        if "costo" in cur_col_map and cur_col_map["costo"] < len(row):
            cost_val = _to_int(row[cur_col_map["costo"]], 0)

        rose.setdefault(team_key, []).append(
            _make_player_entry(
                p_name,
                cost_val,
                exact_lookup,
                lower_lookup,
                raw_role=role_str,
                raw_club=club_str,
            )
        )

    if not found_any_header:
        return None

    if not include_empty_teams:
        rose = {t: plist for t, plist in rose.items() if plist}
    return rose, explicit_credits


def parse_rosters_excel(
    excel_source: Path | str | bytes | Any,
    master_df: pd.DataFrame | None = None,
    nome_lega: str | None = None,
    budget_asta: int | None = None,
    modificatore_difesa: bool | None = None,
    squadra_utente: str | None = None,
    existing_rosters: dict[str, Any] | None = None,
    include_empty_teams: bool = False,
) -> dict[str, Any]:
    """Parsa un export Excel rose di Leghe Fantacalcio nello schema JSON di `data/rosters/`.

    Supporta sia file su disco (`Path`/`str`) sia `BytesIO`/upload Streamlit, gestendo:
      1. Blocchi orizzontali affiancati (`<Squadra> | costo`, foglio `ROSE`);
      2. Blocchi verticali tabellari (`Ruolo / Calciatore / Squadra / Qt.A / Costo`) con righe crediti residui.
    """
    rows = _read_excel_rows(excel_source)
    exact_lookup, lower_lookup = _build_master_lookup(master_df)

    parsed = _parse_horizontal_blocks_layout(
        rows,
        exact_lookup=exact_lookup,
        lower_lookup=lower_lookup,
        include_empty_teams=include_empty_teams,
    )
    if parsed is None or not parsed[0]:
        parsed = _parse_vertical_blocks_layout(
            rows,
            exact_lookup=exact_lookup,
            lower_lookup=lower_lookup,
            include_empty_teams=include_empty_teams,
        )

    if parsed is None or not parsed[0]:
        raise ValueError("Nessuna squadra valida trovata nell'Excel delle rose.")

    rose, explicit_credits = parsed
    base = existing_rosters if isinstance(existing_rosters, dict) else {}

    resolved_league_name = nome_lega or str(base.get("nome_lega") or "Lega Principale")
    resolved_budget = int(
        budget_asta
        if budget_asta is not None
        else _to_int(base.get("budget_asta"), 500)
    )
    resolved_mod = bool(
        modificatore_difesa
        if modificatore_difesa is not None
        else base.get("modificatore_difesa", True)
    )

    candidate_user = squadra_utente or base.get("squadra_utente")
    resolved_user_team = (
        str(candidate_user) if candidate_user in rose else next(iter(rose.keys()))
    )

    crediti_residui: dict[str, int] = {}
    for team_name, plist in rose.items():
        if team_name in explicit_credits:
            crediti_residui[team_name] = int(explicit_credits[team_name])
        else:
            spent = sum(max(0, int(p.get("costo", 0) or 0)) for p in plist)
            crediti_residui[team_name] = max(0, resolved_budget - spent)

    result_payload: dict[str, Any] = {
        "nome_lega": resolved_league_name,
        "budget_asta": resolved_budget,
        "modificatore_difesa": resolved_mod,
        "squadra_utente": resolved_user_team,
        "crediti_residui": crediti_residui,
        "rose": rose,
    }
    raw_untouch = base.get("intoccabili")
    if isinstance(raw_untouch, dict):
        preserved_untouch: dict[str, list[str]] = {}
        for tm_key, plist in raw_untouch.items():
            if tm_key in rose and isinstance(plist, list):
                cleaned_u = [str(p).strip() for p in plist if str(p).strip()]
                if cleaned_u:
                    preserved_untouch[tm_key] = cleaned_u
        if preserved_untouch:
            result_payload["intoccabili"] = preserved_untouch
    return result_payload


def _extract_credits_map(rosters: dict[str, Any]) -> dict[str, int]:
    rose = rosters.get("rose", {})
    if not isinstance(rose, dict):
        return {}
    explicit = rosters.get("crediti_residui")
    budget_asta = _to_int(rosters.get("budget_asta"), 500)
    out: dict[str, int] = {}
    for team_name, entries in rose.items():
        if isinstance(explicit, dict) and team_name in explicit:
            out[team_name] = max(0, _to_int(explicit[team_name], 0))
        else:
            spent = sum(
                max(0, _to_int(item.get("costo", 0), 0))
                for item in (entries if isinstance(entries, list) else [])
                if isinstance(item, dict)
            )
            out[team_name] = max(0, budget_asta - spent)
    return out


def diff_rosters(
    old_rosters: dict[str, Any],
    new_rosters: dict[str, Any],
) -> dict[str, Any]:
    """Confronta due snapshot di rose restituendo scambi diretti, entrate/uscite e delta crediti."""
    old_rose = old_rosters.get("rose", {}) if isinstance(old_rosters, dict) else {}
    new_rose = new_rosters.get("rose", {}) if isinstance(new_rosters, dict) else {}

    old_teams = set(old_rose.keys())
    new_teams = set(new_rose.keys())
    teams_added = sorted(new_teams - old_teams)
    teams_removed = sorted(old_teams - new_teams)

    def _team_player_map(entries: Any) -> dict[str, int]:
        mp: dict[str, int] = {}
        if not isinstance(entries, list):
            return mp
        for item in entries:
            if isinstance(item, dict):
                nm = str(item.get("nome", "")).strip()
                c = _to_int(item.get("costo", 0), 0)
            else:
                nm = str(item).strip()
                c = 0
            if nm:
                mp[nm] = c
        return mp

    added_by_team: dict[str, list[dict[str, Any]]] = {}
    removed_by_team: dict[str, list[dict[str, Any]]] = {}
    cost_changes_by_team: dict[str, list[dict[str, Any]]] = {}

    removed_owner: dict[str, tuple[str, int]] = {}
    added_owner: dict[str, tuple[str, int]] = {}

    all_teams = sorted(old_teams | new_teams)
    for team in all_teams:
        old_mp = _team_player_map(old_rose.get(team, []))
        new_mp = _team_player_map(new_rose.get(team, []))

        added = [{"nome": nm, "costo": new_mp[nm]} for nm in new_mp if nm not in old_mp]
        removed = [{"nome": nm, "costo": old_mp[nm]} for nm in old_mp if nm not in new_mp]
        cost_chg = [
            {"nome": nm, "old_cost": old_mp[nm], "new_cost": new_mp[nm]}
            for nm in new_mp
            if nm in old_mp and old_mp[nm] != new_mp[nm]
        ]

        if added:
            added_by_team[team] = added
            for a in added:
                added_owner[a["nome"].lower()] = (team, a["costo"])
        if removed:
            removed_by_team[team] = removed
            for r in removed:
                removed_owner[r["nome"].lower()] = (team, r["costo"])
        if cost_chg:
            cost_changes_by_team[team] = cost_chg

    # Rileva scambi / trasferimenti diretti tra squadre (Giocatore: Squadra A -> Squadra B)
    transfers: list[dict[str, Any]] = []
    transferred_names_lower: set[str] = set()
    # Mappa nome canonico dal nuovo roster
    canon_name_by_lower: dict[str, str] = {}
    for entries in new_rose.values():
        for nm in _team_player_map(entries):
            canon_name_by_lower[nm.lower()] = nm

    for low_nm, (from_team, old_cost) in removed_owner.items():
        if low_nm in added_owner:
            to_team, new_cost = added_owner[low_nm]
            if from_team != to_team:
                transfers.append(
                    {
                        "player": canon_name_by_lower.get(low_nm, low_nm),
                        "from_team": from_team,
                        "to_team": to_team,
                        "old_cost": old_cost,
                        "new_cost": new_cost,
                    }
                )
                transferred_names_lower.add(low_nm)

    old_cred = _extract_credits_map(old_rosters)
    new_cred = _extract_credits_map(new_rosters)
    credit_changes: dict[str, dict[str, int]] = {}
    for team in all_teams:
        oc = old_cred.get(team, 0)
        nc = new_cred.get(team, 0)
        if team in old_cred and team in new_cred and oc != nc:
            credit_changes[team] = {"old": oc, "new": nc, "delta": nc - oc}

    summary_lines: list[str] = []
    for tr in sorted(transfers, key=lambda x: (x["from_team"], x["player"])):
        summary_lines.append(f"🔄 {tr['player']}: {tr['from_team']} → {tr['to_team']}")

    for team in sorted(added_by_team.keys()):
        for a in added_by_team[team]:
            if a["nome"].lower() not in transferred_names_lower:
                summary_lines.append(f"🟢 +{a['nome']} → {team} ({a['costo']} cr)")

    for team in sorted(removed_by_team.keys()):
        for r in removed_by_team[team]:
            if r["nome"].lower() not in transferred_names_lower:
                summary_lines.append(f"🔴 -{r['nome']} ← {team} ({r['costo']} cr)")

    for team, chgs in sorted(cost_changes_by_team.items()):
        for c in chgs:
            summary_lines.append(
                f"🏷️ {c['nome']} ({team}): costo {c['old_cost']} → {c['new_cost']} cr"
            )

    for team, cd in sorted(credit_changes.items()):
        summary_lines.append(
            f"💰 {team} crediti: {cd['old']} → {cd['new']} ({cd['delta']:+d} cr)"
        )

    n_free_adds = sum(
        1
        for plist in added_by_team.values()
        for a in plist
        if a["nome"].lower() not in transferred_names_lower
    )
    n_free_rems = sum(
        1
        for plist in removed_by_team.values()
        for r in plist
        if r["nome"].lower() not in transferred_names_lower
    )
    n_cost_changes = sum(len(v) for v in cost_changes_by_team.values())
    total_changes = (
        len(transfers)
        + n_free_adds
        + n_free_rems
        + n_cost_changes
        + len(credit_changes)
        + len(teams_added)
        + len(teams_removed)
    )

    return {
        "transfers": transfers,
        "added_by_team": added_by_team,
        "removed_by_team": removed_by_team,
        "cost_changes_by_team": cost_changes_by_team,
        "credit_changes": credit_changes,
        "teams_added": teams_added,
        "teams_removed": teams_removed,
        "total_changes": int(total_changes),
        "summary_lines": summary_lines,
    }


def save_rosters_with_backup(
    new_rosters: dict[str, Any],
    target_path: Path | str = DEFAULT_ROSTER_JSON_PATH,
) -> tuple[Path, Path | None]:
    """Salva `new_rosters` in `target_path` creando prima il backup `<target_path>.bak` se esiste."""
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    backup_path: Path | None = None
    if target.exists():
        backup_path = target.with_name(f"{target.name}.bak")
        backup_path.write_bytes(target.read_bytes())

    target.write_text(
        json.dumps(new_rosters, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return target, backup_path


def _resolve_excel_target_json(excel_path: Path, rosters_dir: Path) -> Path:
    stem_low = excel_path.stem.strip().lower()
    direct_json = rosters_dir / f"{excel_path.stem}.json"
    if direct_json.exists():
        return direct_json
    if stem_low in ("rosters", "rose_lega"):
        rosters_json = rosters_dir / "rosters.json"
        if rosters_json.exists():
            return rosters_json
        if DEFAULT_ROSTER_JSON_PATH.exists():
            return DEFAULT_ROSTER_JSON_PATH
        return rosters_json
    return direct_json


def _parse_source_updated_at(rosters: dict[str, Any] | None) -> float:
    """Estrae il timestamp epoch `source_updated_at` (float o ISO) se presente nel JSON."""
    if not isinstance(rosters, dict):
        return 0.0
    raw = rosters.get("source_updated_at")
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            return dt.datetime.fromisoformat(raw.strip()).timestamp()
        except Exception:
            return 0.0
    return 0.0


def sync_newer_roster_excels(
    rosters_dir: Path | str = DATA_ROSTERS_DIR,
    master_df: pd.DataFrame | None = None,
    mtime_margin_sec: float = MTIME_SAFETY_MARGIN_SEC,
) -> list[dict[str, Any]]:
    """Aggiorna automaticamente i JSON in `data/rosters/` SOLO se esiste un `.xlsx`/`.xls` strettamente più recente."""
    rdir = Path(rosters_dir)
    if not rdir.exists():
        return []

    excel_files = sorted(
        f
        for f in rdir.iterdir()
        if f.is_file()
        and not f.name.startswith("~$")
        and not f.name.startswith(".")
        and f.suffix.lower() in (".xlsx", ".xls")
    )

    updates: list[dict[str, Any]] = []
    for xls_path in excel_files:
        target_json = _resolve_excel_target_json(xls_path, rdir)
        xls_mtime = xls_path.stat().st_mtime

        old_rosters: dict[str, Any] = {}
        if target_json.exists():
            try:
                old_rosters = json.loads(target_json.read_text(encoding="utf-8"))
            except Exception:
                old_rosters = {}
            json_mtime = target_json.stat().st_mtime
            src_ts = _parse_source_updated_at(old_rosters)
            effective_json_ts = max(json_mtime, src_ts)
            if xls_mtime <= effective_json_ts + float(mtime_margin_sec):
                continue

        new_rosters = parse_rosters_excel(
            xls_path,
            master_df=master_df,
            existing_rosters=old_rosters or None,
        )
        new_rosters["source_updated_at"] = round(max(time.time(), xls_mtime), 3)
        new_rosters["source_filename"] = xls_path.name
        diff = diff_rosters(old_rosters or {"rose": {}}, new_rosters)
        saved_path, backup_path = save_rosters_with_backup(new_rosters, target_path=target_json)
        updates.append(
            {
                "excel": xls_path,
                "target": saved_path,
                "backup": backup_path,
                "diff": diff,
            }
        )
    return updates


def slugify_league_name(name: str) -> str:
    """Converte un nome lega in uno slug sicuro per nome file (`^[a-z0-9_]+$`)."""
    normalized = (
        unicodedata.normalize("NFKD", str(name or ""))
        .encode("ascii", "ignore")
        .decode("ascii")
    )
    slug = re.sub(r"[^a-z0-9]+", "_", normalized.lower()).strip("_")
    return slug or "nuova_lega"


def _resolve_team_raw_credits(rosters_data: dict[str, Any], team_name: str) -> int:
    """Restituisce i crediti residui della squadra preservando eventuali valori negativi."""
    explicit = rosters_data.get("crediti_residui")
    if isinstance(explicit, dict) and team_name in explicit:
        return _to_int(explicit[team_name], 0)
    budget_asta = _to_int(rosters_data.get("budget_asta"), 500)
    entries = rosters_data.get("rose", {}).get(team_name, [])
    spent = sum(
        max(0, _to_int(item.get("costo", 0), 0))
        for item in (entries if isinstance(entries, list) else [])
        if isinstance(item, dict)
    )
    return budget_asta - spent


def create_empty_league(
    league_name: str,
    team_names: list[str],
    initial_budget: int = 500,
    *,
    modificatore_difesa: bool = True,
    user_team: str | None = None,
) -> dict[str, Any]:
    """Inizializza la struttura canonica di una nuova lega Classic vuota."""
    clean_league = str(league_name or "").strip()
    if not clean_league:
        raise ValueError("Il nome della lega non può essere vuoto.")

    budget = int(initial_budget)
    if budget < 0:
        raise ValueError("Il budget iniziale non può essere negativo.")

    if not team_names:
        raise ValueError("Inserisci almeno una squadra per creare la lega.")

    clean_teams: list[str] = []
    seen_lower: set[str] = set()
    for raw_t in team_names:
        t_clean = str(raw_t or "").strip()
        if not t_clean:
            raise ValueError("I nomi delle squadre non possono essere vuoti.")
        t_low = t_clean.lower()
        if t_low in seen_lower:
            raise ValueError(f"Nome squadra duplicato: '{t_clean}'.")
        seen_lower.add(t_low)
        clean_teams.append(t_clean)

    resolved_user_team = (
        str(user_team).strip()
        if user_team and str(user_team).strip() in clean_teams
        else clean_teams[0]
    )

    return {
        "nome_lega": clean_league,
        "league_name": clean_league,
        "budget_asta": budget,
        "modificatore_difesa": bool(modificatore_difesa),
        "squadra_utente": resolved_user_team,
        "crediti_residui": {team: budget for team in clean_teams},
        "rose": {team: [] for team in clean_teams},
        "source_updated_at": round(time.time(), 3),
        "source_filename": "manual_builder",
    }


def add_player_to_roster(
    rosters_data: dict[str, Any],
    team_name: str,
    player_name: str,
    role: str,
    price: int,
    deduct_budget: bool = True,
    *,
    id_fantacalcio: int = 0,
    squadra_serie_a: str = "",
    allow_negative_budget: bool = False,
) -> dict[str, Any]:
    """Aggiunge un giocatore a una squadra verificando unicità globale e budget residuo."""
    updated = copy.deepcopy(rosters_data)
    rose = updated.get("rose")
    if not isinstance(rose, dict) or team_name not in rose:
        raise ValueError(f"Squadra '{team_name}' non trovata nella lega.")

    clean_player = str(player_name or "").strip()
    if not clean_player:
        raise ValueError("Il nome del giocatore non può essere vuoto.")

    clean_role = str(role or "").strip().upper()
    if clean_role not in VALID_CLASSIC_ROLES:
        raise ValueError(
            f"Ruolo '{role}' non valido per Classic. Ammessi: {', '.join(VALID_CLASSIC_ROLES)}."
        )

    clean_price = int(price)
    if clean_price < 0:
        raise ValueError("Il prezzo d'asta non può essere negativo.")

    target_low = clean_player.lower()
    for owner_team, entries in rose.items():
        if not isinstance(entries, list):
            continue
        for item in entries:
            existing_name = (
                str(item.get("nome", "")).strip()
                if isinstance(item, dict)
                else str(item).strip()
            )
            if existing_name and existing_name.lower() == target_low:
                raise ValueError(
                    f"Giocatore '{clean_player}' già presente nella rosa di '{owner_team}'."
                )

    if deduct_budget:
        if not isinstance(updated.get("crediti_residui"), dict):
            updated["crediti_residui"] = {}
        current_credits = _resolve_team_raw_credits(updated, team_name)
        new_credits = current_credits - clean_price
        if new_credits < 0 and not allow_negative_budget:
            raise ValueError(
                f"Crediti insufficienti per '{team_name}': disponibili {current_credits}, prezzo {clean_price}."
            )
        updated["crediti_residui"][team_name] = new_credits

    entry: dict[str, Any] = {
        "nome": clean_player,
        "costo": clean_price,
        "id_fantacalcio": int(id_fantacalcio or 0),
        "ruolo": clean_role,
        "squadra_serie_a": str(squadra_serie_a or "").strip(),
    }
    rose[team_name].append(entry)
    updated["source_updated_at"] = round(time.time(), 3)
    return updated


def remove_player_from_roster(
    rosters_data: dict[str, Any],
    team_name: str,
    player_name: str,
    refund_budget: bool = True,
) -> dict[str, Any]:
    """Rimuove un giocatore da una squadra e opzionalmente rimborsa il prezzo ai crediti residui."""
    updated = copy.deepcopy(rosters_data)
    rose = updated.get("rose")
    if not isinstance(rose, dict) or team_name not in rose:
        raise ValueError(f"Squadra '{team_name}' non trovata nella lega.")

    entries = rose[team_name]
    if not isinstance(entries, list):
        raise ValueError(f"Rosa non valida per la squadra '{team_name}'.")

    target_low = str(player_name or "").strip().lower()
    if not target_low:
        raise ValueError("Il nome del giocatore da rimuovere non può essere vuoto.")

    removed_idx: int | None = None
    removed_cost = 0
    for idx, item in enumerate(entries):
        existing_name = (
            str(item.get("nome", "")).strip()
            if isinstance(item, dict)
            else str(item).strip()
        )
        if existing_name.lower() == target_low:
            removed_idx = idx
            removed_cost = (
                max(0, _to_int(item.get("costo", 0), 0))
                if isinstance(item, dict)
                else 0
            )
            break

    if removed_idx is None:
        raise ValueError(
            f"Giocatore '{player_name}' non trovato nella rosa di '{team_name}'."
        )

    current_credits = _resolve_team_raw_credits(updated, team_name)
    entries.pop(removed_idx)

    if refund_budget:
        if not isinstance(updated.get("crediti_residui"), dict):
            updated["crediti_residui"] = {}
        updated["crediti_residui"][team_name] = current_credits + removed_cost

    updated["source_updated_at"] = round(time.time(), 3)
    return updated


def validate_league_rosters(
    rosters_data: dict[str, Any],
    target_slots: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Valida slot per ruolo, duplicati globali e crediti residui di tutte le squadre."""
    raw_slots = target_slots if target_slots is not None else DEFAULT_CLASSIC_SLOTS
    slots: dict[str, int] = {r: int(DEFAULT_CLASSIC_SLOTS[r]) for r in VALID_CLASSIC_ROLES}
    for key, val in raw_slots.items():
        k_up = str(key).strip().upper()
        if k_up in slots:
            slots[k_up] = max(0, int(val))

    rose = rosters_data.get("rose", {}) if isinstance(rosters_data, dict) else {}
    if not isinstance(rose, dict):
        rose = {}

    occurrences: dict[str, tuple[str, list[str]]] = {}
    teams_report: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    warnings: list[str] = []
    total_players = 0
    complete_teams = 0

    if not rose:
        errors.append("La lega non contiene alcuna squadra.")

    for team_name, entries in rose.items():
        plist = entries if isinstance(entries, list) else []
        counts: dict[str, int] = {r: 0 for r in VALID_CLASSIC_ROLES}
        invalid_role_count = 0
        spent = 0

        for item in plist:
            total_players += 1
            if isinstance(item, dict):
                nm = str(item.get("nome", "")).strip()
                role_up = str(item.get("ruolo", "")).strip().upper()
                spent += max(0, _to_int(item.get("costo", 0), 0))
            else:
                nm = str(item).strip()
                role_up = ""

            if nm:
                low_nm = nm.lower()
                if low_nm not in occurrences:
                    occurrences[low_nm] = (nm, [team_name])
                else:
                    occurrences[low_nm][1].append(team_name)

            if role_up in counts:
                counts[role_up] += 1
            else:
                invalid_role_count += 1

        team_credits = _resolve_team_raw_credits(rosters_data, team_name)
        missing_slots = {r: max(0, slots[r] - counts[r]) for r in VALID_CLASSIC_ROLES}
        excess_slots = {r: max(0, counts[r] - slots[r]) for r in VALID_CLASSIC_ROLES}
        issues: list[str] = []

        for r in VALID_CLASSIC_ROLES:
            if counts[r] < slots[r]:
                issues.append(f"{r}: {counts[r]}/{slots[r]} (-{slots[r] - counts[r]})")
            elif counts[r] > slots[r]:
                issues.append(f"{r}: {counts[r]}/{slots[r]} (+{counts[r] - slots[r]})")
        if invalid_role_count > 0:
            issues.append(f"{invalid_role_count} ruolo/i non valido/i")
        if team_credits < 0:
            issues.append(f"crediti negativi ({team_credits})")
            errors.append(f"{team_name}: crediti residui negativi ({team_credits} cr).")

        is_complete = (
            all(counts[r] == slots[r] for r in VALID_CLASSIC_ROLES)
            and invalid_role_count == 0
            and team_credits >= 0
        )
        if is_complete:
            complete_teams += 1
        elif issues:
            slot_issues = [i for i in issues if not i.startswith("crediti negativi")]
            if slot_issues:
                warnings.append(f"{team_name}: {', '.join(slot_issues)}")

        teams_report[team_name] = {
            "counts": counts,
            "target_slots": dict(slots),
            "missing_slots": missing_slots,
            "excess_slots": excess_slots,
            "invalid_role_count": invalid_role_count,
            "total_players": len(plist),
            "target_total": sum(slots.values()),
            "spent": spent,
            "crediti_residui": team_credits,
            "is_complete": is_complete,
            "issues": issues,
        }

    duplicates: list[dict[str, Any]] = []
    for canon_name, team_list in sorted(occurrences.values(), key=lambda kv: kv[0].lower()):
        if len(team_list) > 1:
            duplicates.append({"player": canon_name, "teams": team_list})
            errors.append(
                f"Giocatore duplicato '{canon_name}' presente in: {', '.join(team_list)}."
            )

    has_errors = len(errors) > 0
    return {
        "is_valid": not has_errors,
        "has_errors": has_errors,
        "is_complete": (len(rose) > 0 and complete_teams == len(rose) and not has_errors),
        "target_slots": dict(slots),
        "total_teams": len(rose),
        "total_players": total_players,
        "complete_teams": complete_teams,
        "duplicates": duplicates,
        "teams": teams_report,
        "warnings": warnings,
        "errors": errors,
    }


def get_team_untouchables(
    rosters_data: dict[str, Any] | None,
    team_name: str,
) -> list[str]:
    """Restituisce la lista deduplicata di giocatori intoccabili per una squadra (vuota se assente)."""
    if not isinstance(rosters_data, dict) or not team_name:
        return []
    raw_map = rosters_data.get("intoccabili")
    if not isinstance(raw_map, dict):
        return []
    raw_list = raw_map.get(team_name)
    if not isinstance(raw_list, list):
        return []
    out: list[str] = []
    seen_low: set[str] = set()
    for item in raw_list:
        nm = str(item).strip()
        if not nm:
            continue
        low = nm.lower()
        if low not in seen_low:
            out.append(nm)
            seen_low.add(low)
    return out


def set_team_untouchables(
    rosters_data: dict[str, Any],
    team_name: str,
    untouchables: Sequence[str],
) -> dict[str, Any]:
    """Restituisce una copia di `rosters_data` con la lista `intoccabili[team_name]` aggiornata."""
    updated = copy.deepcopy(rosters_data)
    raw_map = updated.get("intoccabili")
    untouch_map: dict[str, list[str]] = dict(raw_map) if isinstance(raw_map, dict) else {}

    cleaned: list[str] = []
    seen_low: set[str] = set()
    for item in untouchables:
        nm = str(item).strip()
        if not nm:
            continue
        low = nm.lower()
        if low not in seen_low:
            cleaned.append(nm)
            seen_low.add(low)

    untouch_map[team_name] = cleaned
    updated["intoccabili"] = untouch_map
    updated["source_updated_at"] = round(time.time(), 3)
    return updated


def apply_trade_to_rosters(
    rosters_data: dict[str, Any],
    team_a: str,
    players_from_a: list[str],
    team_b: str,
    players_from_b: list[str],
    credits_a_to_b: int = 0,
) -> dict[str, Any]:
    """Applica uno scambio tra due squadre lavorando su deep copy (nessuna mutazione parziale).

    - Verifica esistenza di entrambe le squadre e che siano distinte.
    - Verifica che `players_from_a` e `players_from_b` siano non vuote, senza duplicati
      interni e interamente presenti nelle rispettive rose.
    - Verifica che i crediti residui di nessuna squadra scendano sotto zero
      (`credits_a_to_b > 0`: `team_a` versa a `team_b`; `< 0`: `team_b` versa a `team_a`).
    - Sposta gli entry completi preservando tutti i metadati (costo, ruolo, id, squadra_serie_a).
    - Rimuove eventuali giocatori ceduti anche dalla lista `"intoccabili"` della squadra cedente.
    - Aggiorna `source_updated_at` al timestamp ISO UTC corrente.
    """
    if not isinstance(rosters_data, dict):
        raise ValueError("I dati delle rose devono essere un dizionario valido.")

    updated = copy.deepcopy(rosters_data)
    rose = updated.get("rose")
    if not isinstance(rose, dict):
        raise ValueError("Struttura 'rose' non valida nella lega.")
    if team_a not in rose:
        raise ValueError(f"Squadra '{team_a}' non trovata nella lega.")
    if team_b not in rose:
        raise ValueError(f"Squadra '{team_b}' non trovata nella lega.")
    if team_a == team_b:
        raise ValueError("Le due squadre coinvolte nello scambio devono essere diverse.")

    entries_a = rose[team_a]
    entries_b = rose[team_b]
    if not isinstance(entries_a, list) or not isinstance(entries_b, list):
        raise ValueError("Le rose di entrambe le squadre devono essere liste valide.")

    def _clean_player_list(raw_list: Sequence[str], label: str) -> list[str]:
        cleaned: list[str] = []
        seen_low: set[str] = set()
        for p in raw_list:
            nm = str(p or "").strip()
            if not nm:
                continue
            low = nm.lower()
            if low in seen_low:
                raise ValueError(f"Giocatore duplicato '{nm}' nella lista di uscita di '{label}'.")
            seen_low.add(low)
            cleaned.append(nm)
        if not cleaned:
            raise ValueError(f"Seleziona almeno un giocatore in uscita per '{label}'.")
        return cleaned

    out_a = _clean_player_list(players_from_a, team_a)
    out_b = _clean_player_list(players_from_b, team_b)

    def _entry_name(item: Any) -> str:
        return str(item.get("nome", "")).strip() if isinstance(item, dict) else str(item).strip()

    idx_map_a: dict[str, int] = {}
    for idx, item in enumerate(entries_a):
        nm_low = _entry_name(item).lower()
        if nm_low and nm_low not in idx_map_a:
            idx_map_a[nm_low] = idx

    idx_map_b: dict[str, int] = {}
    for idx, item in enumerate(entries_b):
        nm_low = _entry_name(item).lower()
        if nm_low and nm_low not in idx_map_b:
            idx_map_b[nm_low] = idx

    out_a_low = [nm.lower() for nm in out_a]
    out_b_low = [nm.lower() for nm in out_b]

    for nm, low in zip(out_a, out_a_low):
        if low not in idx_map_a:
            raise ValueError(f"Giocatore '{nm}' non trovato nella rosa di '{team_a}'.")
    for nm, low in zip(out_b, out_b_low):
        if low not in idx_map_b:
            raise ValueError(f"Giocatore '{nm}' non trovato nella rosa di '{team_b}'.")

    out_a_set = set(out_a_low)
    out_b_set = set(out_b_low)

    # Guardia anti-duplicato sulle quote rimanenti delle rose riceventi
    rem_a_low = {_entry_name(item).lower() for item in entries_a if _entry_name(item).lower() not in out_a_set}
    rem_b_low = {_entry_name(item).lower() for item in entries_b if _entry_name(item).lower() not in out_b_set}
    for nm, low in zip(out_b, out_b_low):
        if low in rem_a_low:
            raise ValueError(f"Giocatore '{nm}' è già presente nella rosa di '{team_a}'.")
    for nm, low in zip(out_a, out_a_low):
        if low in rem_b_low:
            raise ValueError(f"Giocatore '{nm}' è già presente nella rosa di '{team_b}'.")

    # Validazione e calcolo crediti PRIMA di mutare le liste giocatori
    cash = int(credits_a_to_b)
    if cash != 0:
        cur_a = _resolve_team_raw_credits(updated, team_a)
        cur_b = _resolve_team_raw_credits(updated, team_b)
        new_a = cur_a - cash
        new_b = cur_b + cash
        if new_a < 0:
            raise ValueError(
                f"Crediti insufficienti per '{team_a}': disponibili {cur_a} cr, conguaglio richiesto {cash} cr."
            )
        if new_b < 0:
            raise ValueError(
                f"Crediti insufficienti per '{team_b}': disponibili {cur_b} cr, conguaglio richiesto {-cash} cr."
            )
        if not isinstance(updated.get("crediti_residui"), dict):
            updated["crediti_residui"] = _extract_credits_map(updated)
        updated["crediti_residui"][team_a] = new_a
        updated["crediti_residui"][team_b] = new_b

    # Spostamento giocatori preservando i metadati completi
    moved_from_a = [copy.deepcopy(entries_a[idx_map_a[low]]) for low in out_a_low]
    moved_from_b = [copy.deepcopy(entries_b[idx_map_b[low]]) for low in out_b_low]

    new_entries_a = [item for item in entries_a if _entry_name(item).lower() not in out_a_set] + moved_from_b
    new_entries_b = [item for item in entries_b if _entry_name(item).lower() not in out_b_set] + moved_from_a

    rose[team_a] = new_entries_a
    rose[team_b] = new_entries_b

    # Rimozione giocatori ceduti dagli intoccabili della rispettiva squadra cedente
    raw_untouch = updated.get("intoccabili")
    if isinstance(raw_untouch, dict):
        for tm_key, ceded_low in ((team_a, out_a_set), (team_b, out_b_set)):
            tm_list = raw_untouch.get(tm_key)
            if isinstance(tm_list, list):
                raw_untouch[tm_key] = [
                    u for u in tm_list if str(u).strip().lower() not in ceded_low
                ]

    updated["source_updated_at"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    return updated
