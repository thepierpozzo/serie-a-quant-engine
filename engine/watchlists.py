"""Gestione pure e persistente delle liste `Osservati` personalizzabili (Classic)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from engine.ingestion import DATA_ROSTERS_DIR

DEFAULT_WATCHLISTS_PATH: Path = DATA_ROSTERS_DIR / "watchlists.json"


def create_empty_watchlists() -> dict[str, dict[str, list[str]]]:
    """Restituisce la struttura vuota canonica `{'lists': {}}`."""
    return {"lists": {}}


def _normalize_watchlists_payload(raw: Any) -> dict[str, dict[str, list[str]]]:
    if not isinstance(raw, dict):
        return create_empty_watchlists()
    lists_raw = raw.get("lists")
    if not isinstance(lists_raw, dict):
        return create_empty_watchlists()

    cleaned: dict[str, list[str]] = {}
    for k, v in lists_raw.items():
        name = str(k or "").strip()
        if not name:
            continue
        players_out: list[str] = []
        seen_lower: set[str] = set()
        if isinstance(v, list):
            for item in v:
                p_nm = str(item or "").strip()
                if p_nm and p_nm.lower() not in seen_lower:
                    players_out.append(p_nm)
                    seen_lower.add(p_nm.lower())
        cleaned[name] = players_out
    return {"lists": cleaned}


def load_watchlists(path: Path | str = DEFAULT_WATCHLISTS_PATH) -> dict[str, dict[str, list[str]]]:
    """Carica le liste `Osservati` da JSON; restituisce struttura vuota se assente/invalido."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        return create_empty_watchlists()
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        return _normalize_watchlists_payload(raw)
    except Exception:
        return create_empty_watchlists()


def save_watchlists(
    data: dict[str, Any],
    path: Path | str = DEFAULT_WATCHLISTS_PATH,
) -> Path:
    """Salva le liste `Osservati` in formato JSON normalizzato creando la directory se necessario."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = _normalize_watchlists_payload(data)
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def create_watchlist(
    data: dict[str, Any],
    list_name: str,
) -> dict[str, dict[str, list[str]]]:
    """Crea una nuova lista `Osservati` su una deep copy (non muta `data`)."""
    name = str(list_name or "").strip()
    if not name:
        raise ValueError("Il nome della lista non può essere vuoto.")
    out = _normalize_watchlists_payload(copy.deepcopy(data))
    existing_lower = {k.lower() for k in out["lists"]}
    if name.lower() in existing_lower:
        raise ValueError(f"La lista '{name}' esiste già.")
    out["lists"][name] = []
    return out


def delete_watchlist(
    data: dict[str, Any],
    list_name: str,
) -> dict[str, dict[str, list[str]]]:
    """Elimina una lista `Osservati` su una deep copy (match case-insensitive)."""
    name = str(list_name or "").strip()
    out = _normalize_watchlists_payload(copy.deepcopy(data))
    if not name:
        return out
    match_key = next((k for k in out["lists"] if k.lower() == name.lower()), None)
    if match_key is not None:
        del out["lists"][match_key]
    return out


def add_player_to_watchlist(
    data: dict[str, Any],
    list_name: str,
    player_name: str,
) -> dict[str, dict[str, list[str]]]:
    """Aggiunge un giocatore alla lista specificata (idempotente, senza mutazioni parziali)."""
    l_name = str(list_name or "").strip()
    p_name = str(player_name or "").strip()
    if not l_name:
        raise ValueError("Seleziona o crea prima una lista.")
    if not p_name:
        raise ValueError("Il nome del giocatore non può essere vuoto.")
    out = _normalize_watchlists_payload(copy.deepcopy(data))
    match_key = next((k for k in out["lists"] if k.lower() == l_name.lower()), None)
    if match_key is None:
        raise ValueError(f"Lista '{l_name}' non trovata.")
    current = out["lists"][match_key]
    if all(existing.lower() != p_name.lower() for existing in current):
        current.append(p_name)
    return out


def remove_player_from_watchlist(
    data: dict[str, Any],
    list_name: str,
    player_name: str,
) -> dict[str, dict[str, list[str]]]:
    """Rimuove un giocatore dalla lista specificata su una deep copy."""
    l_name = str(list_name or "").strip()
    p_name = str(player_name or "").strip()
    out = _normalize_watchlists_payload(copy.deepcopy(data))
    match_key = next((k for k in out["lists"] if k.lower() == l_name.lower()), None)
    if match_key is None or not p_name:
        return out
    out["lists"][match_key] = [nm for nm in out["lists"][match_key] if nm.lower() != p_name.lower()]
    return out


def get_watchlist_players(
    data: dict[str, Any],
    list_name: str,
) -> list[str]:
    """Restituisce una copia della lista giocatori associata a `list_name`."""
    l_name = str(list_name or "").strip()
    out = _normalize_watchlists_payload(data)
    match_key = next((k for k in out["lists"] if k.lower() == l_name.lower()), None)
    if match_key is None:
        return []
    return list(out["lists"][match_key])
