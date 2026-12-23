"""Profilo Fantallenatore: nome, tracking leghe più usate e citazioni calcistiche (funzioni pure)."""

from __future__ import annotations

import copy
import datetime as dt
import json
import random
from pathlib import Path
from typing import Any

from engine.ingestion import DATA_ROSTERS_DIR

DEFAULT_USER_PROFILE_PATH: Path = DATA_ROSTERS_DIR / "user_profile.json"

FOOTBALL_QUOTES: list[tuple[str, str]] = [
    ("Rigore è quando arbitro fischia.", "Vujadin Boskov"),
    ("Non dire gatto se non ce l'hai nel sacco.", "Giovanni Trapattoni"),
    ("Io non sono pirla.", "José Mourinho"),
    ("Zero tituli.", "José Mourinho"),
    ("Prostituzione intellettuale.", "José Mourinho"),
    ("Non si può andare a mangiare in un ristorante da 100 euro con 10 euro in tasca.", "Antonio Conte"),
    ("Agghiaggiande.", "Antonio Conte"),
    ("Sometimes maybe good, sometimes maybe shit.", "Gennaro Gattuso"),
    ("Avete un bidone dell'immondizia al posto del cuore.", "Gianluigi Buffon"),
    ("Stai in tribuna con la moglie e i figli a bere Sprite e mangiare patatine.", "Gianluigi Buffon"),
    ("Mo je faccio er cucchiaio.", "Francesco Totti"),
    (
        "Il calcio è semplice: ci sono quelli con la maglia di un colore e quelli con la maglia di un altro colore, basta passarla a quelli con la tua stessa maglia.",
        "Massimiliano Allegri",
    ),
    ("Se vuoi divertirti vai al circo.", "Massimiliano Allegri"),
    ("Corto muso.", "Massimiliano Allegri"),
    ("Spiaze per i ragazzi.", "Simone Inzaghi"),
    ("Why always me?", "Mario Balotelli"),
    ("Quando il postino consegna la posta, mica esulta.", "Mario Balotelli"),
    ("Zlatan non fa provini.", "Zlatan Ibrahimovic"),
    ("Sono venuto come un re, me ne vado come una leggenda.", "Zlatan Ibrahimovic"),
    ("Ho speso gran parte dei miei soldi per donne, alcol e automobili. Il resto l'ho sperperato.", "George Best"),
    ("Andiamo a Berlino, Beppe!", "Fabio Caressa"),
    ("Il calcio è strano, Beppe.", "Fabio Caressa"),
    ("Il cielo è azzurro sopra Berlino!", "Marco Civoli"),
    ("Tutto molto bello.", "Bruno Pizzul"),
    ("Sciabolata morbida!", "Sandro Piccinini"),
    ("Mucchio selvaggio!", "Sandro Piccinini"),
    ("La Garra Charrua!", "Lele Adani"),
    ("Boateng! Boateng! Boa-Boa-Teng-Teng!", "Tiziano Crudeli"),
    ("Saluta Andonio!", "Tifoso di Antonio Conte"),
    ("Stiamo calmi, stiamo calmi, stiamo calmi!", "Carlo Zampa"),
    ("Ma che stai a fa'?!", "Tifoso medio allo stadio"),
    ("Abbiamo giocato come mai, abbiamo perso come sempre.", "Detto popolare calcistico"),
]


def create_empty_user_profile() -> dict[str, Any]:
    """Restituisce il profilo vuoto canonico."""
    return {"manager_name": None, "league_usage": {}}


def _normalize_profile(raw: Any) -> dict[str, Any]:
    profile = create_empty_user_profile()
    if not isinstance(raw, dict):
        return profile

    name = raw.get("manager_name")
    if isinstance(name, str) and name.strip():
        profile["manager_name"] = name.strip()

    usage_raw = raw.get("league_usage")
    if isinstance(usage_raw, dict):
        for key, entry in usage_raw.items():
            k = str(key or "").strip()
            if not k or not isinstance(entry, dict):
                continue
            try:
                count = max(0, int(entry.get("count", 0)))
            except (TypeError, ValueError):
                count = 0
            last_used = str(entry.get("last_used") or "")
            profile["league_usage"][k] = {"count": count, "last_used": last_used}
    return profile


def load_user_profile(profile_path: Path | str = DEFAULT_USER_PROFILE_PATH) -> dict[str, Any]:
    """Carica il profilo da JSON; restituisce il profilo vuoto se assente o invalido."""
    path = Path(profile_path)
    if not path.exists():
        return create_empty_user_profile()
    try:
        return _normalize_profile(json.loads(path.read_text(encoding="utf-8")))
    except Exception:
        return create_empty_user_profile()


def save_user_profile(
    profile: dict[str, Any],
    profile_path: Path | str = DEFAULT_USER_PROFILE_PATH,
) -> Path:
    """Salva il profilo normalizzato su JSON creando la cartella se necessario."""
    path = Path(profile_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_normalize_profile(profile), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def set_manager_name(profile: dict[str, Any], name: str | None) -> dict[str, Any]:
    """Restituisce una copia del profilo con `manager_name` aggiornato (vuoto -> `None`)."""
    updated = _normalize_profile(copy.deepcopy(profile))
    clean = str(name or "").strip()
    updated["manager_name"] = clean or None
    return updated


def record_league_access(
    profile: dict[str, Any],
    league_key: str,
    now: dt.datetime | None = None,
) -> dict[str, Any]:
    """Registra un accesso alla lega incrementando `count` e aggiornando `last_used` (copia non mutante)."""
    updated = _normalize_profile(copy.deepcopy(profile))
    key = str(league_key or "").strip()
    if not key:
        return updated
    stamp = (now or dt.datetime.now(dt.timezone.utc)).isoformat()
    entry = updated["league_usage"].get(key, {"count": 0, "last_used": ""})
    updated["league_usage"][key] = {"count": int(entry.get("count", 0)) + 1, "last_used": stamp}
    return updated


def get_top_used_leagues(
    available_leagues: list[str],
    profile: dict[str, Any],
    limit: int = 3,
) -> list[str]:
    """Ordina le leghe disponibili per `count` desc, poi `last_used` desc, poi nome alfabetico."""
    usage = _normalize_profile(profile)["league_usage"]
    unique = list(dict.fromkeys(str(x) for x in available_leagues))

    ordered = sorted(unique, key=lambda k: k.lower())
    ordered.sort(key=lambda k: usage.get(k, {}).get("last_used", ""), reverse=True)
    ordered.sort(key=lambda k: int(usage.get(k, {}).get("count", 0)), reverse=True)
    return ordered[: max(0, int(limit))]


def pick_random_quote(seed: int | None = None) -> tuple[str, str]:
    """Estrae una citazione `(testo, autore)`; deterministica se `seed` è fornito."""
    rng = random.Random(seed)
    return rng.choice(FOOTBALL_QUOTES)
