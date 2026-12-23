"""Controllo aggiornamenti Release GitHub e fast-forward Git sicuro (offline-safe).

Nessun nome utente, nome personale o URL repository privato hardcoded:
lo slug `"owner/repo"` viene rilevato dinamicamente da `ALGO_GITHUB_REPO`
o da `.git/config` del clone locale.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Callable

import requests

logger = logging.getLogger(__name__)

_REPO_SLUG_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_GITHUB_HTTPS_RE = re.compile(r"github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?/?$", re.IGNORECASE)
_GITHUB_SSH_RE = re.compile(r"git@github\.com:([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?/?$", re.IGNORECASE)
_GITHUB_SSH_SCHEME_RE = re.compile(r"ssh://git@github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?/?$", re.IGNORECASE)
_SEMVER_RE = re.compile(r"^\s*[vV]?(\d+)(?:\.(\d+))?(?:\.(\d+))?")


def parse_semver(version_str: str) -> tuple[int, int, int]:
    """Parser semver tollerante: `'v5.2'`, `'v5.2.0'`, `'5.1.3-beta'` -> `(5, 2, 0)`."""
    raw = str(version_str or "").strip()
    m = _SEMVER_RE.match(raw)
    if not m:
        return (0, 0, 0)
    major = int(m.group(1))
    minor = int(m.group(2)) if m.group(2) is not None else 0
    patch = int(m.group(3)) if m.group(3) is not None else 0
    return (major, minor, patch)


def is_newer_version(latest: str, current: str) -> bool:
    """Restituisce True se `latest` è strettamente maggiore di `current` in semver."""
    return parse_semver(latest) > parse_semver(current)


def _extract_github_slug_from_url(url: str) -> str | None:
    clean = str(url or "").strip()
    for pat in (_GITHUB_HTTPS_RE, _GITHUB_SSH_RE, _GITHUB_SSH_SCHEME_RE):
        m = pat.search(clean)
        if m:
            slug = m.group(1).strip("/")
            if _REPO_SLUG_RE.match(slug):
                return slug
    return None


def detect_github_repo_from_git(
    repo_dir: Path | str | None = None,
    env_override: str | None = None,
) -> str | None:
    """Rileva `"owner/repo"` da `env_override`, env `ALGO_GITHUB_REPO` o `.git/config`."""
    for candidate in (env_override, os.environ.get("ALGO_GITHUB_REPO")):
        if candidate is None:
            continue
        c_clean = str(candidate).strip().strip("/")
        if _REPO_SLUG_RE.match(c_clean):
            return c_clean

    if repo_dir is None:
        return None
    git_cfg = Path(repo_dir) / ".git" / "config"
    if not git_cfg.exists() or not git_cfg.is_file():
        return None

    try:
        content = git_cfg.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None

    in_origin = False
    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            header = stripped[1:-1].strip().lower()
            in_origin = header == 'remote "origin"'
            continue
        if in_origin and stripped.lower().startswith("url"):
            parts = stripped.split("=", 1)
            if len(parts) == 2:
                slug = _extract_github_slug_from_url(parts[1].strip())
                if slug:
                    return slug
    return None


def _default_json_fetcher(url: str, timeout: float) -> Any:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "algo-fanta-re-release-checker",
    }
    resp = requests.get(url, headers=headers, timeout=float(timeout))
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    return resp.json()


def fetch_latest_github_release(
    repo_slug: str,
    *,
    timeout: float = 4.0,
    fetcher: Callable[[str, float], Any] | None = None,
) -> dict[str, Any] | None:
    """Recupera l'ultima GitHub Release (fallback al primo tag). Mai eccezioni."""
    slug = str(repo_slug or "").strip().strip("/")
    if not _REPO_SLUG_RE.match(slug):
        return None

    fetch_fn = fetcher if fetcher is not None else _default_json_fetcher
    rel_url = f"https://api.github.com/repos/{slug}/releases/latest"
    tags_url = f"https://api.github.com/repos/{slug}/tags?per_page=1"

    try:
        data = fetch_fn(rel_url, float(timeout))
        if isinstance(data, dict) and data.get("tag_name"):
            body = str(data.get("body") or "").strip().replace("\r\n", "\n")
            notes = body[:220] + ("..." if len(body) > 220 else "")
            return {
                "tag": str(data["tag_name"]).strip(),
                "name": str(data.get("name") or data["tag_name"]).strip(),
                "url": str(data.get("html_url") or f"https://github.com/{slug}/releases").strip(),
                "published_at": str(data.get("published_at") or "").strip(),
                "notes_preview": notes,
            }
    except Exception as exc:
        logger.debug("GitHub release check fallback su tags (%s): %s", slug, exc)

    try:
        tags_data = fetch_fn(tags_url, float(timeout))
        if isinstance(tags_data, list) and tags_data and isinstance(tags_data[0], dict):
            tag_name = str(tags_data[0].get("name") or "").strip()
            if tag_name:
                return {
                    "tag": tag_name,
                    "name": tag_name,
                    "url": f"https://github.com/{slug}/releases/tag/{tag_name}",
                    "published_at": "",
                    "notes_preview": "",
                }
    except Exception as exc:
        logger.debug("GitHub tags check fallito (%s): %s", slug, exc)

    return None


def check_app_update(
    current_version: str,
    *,
    repo_dir: Path | str | None = None,
    repo_slug: str | None = None,
    fetch_online: bool = False,
    timeout: float = 4.0,
    fetcher: Callable[[str, float], Any] | None = None,
) -> dict[str, Any]:
    """Controlla se esiste una versione più recente dell'app."""
    cur = str(current_version or "v0.0.0").strip()
    slug = (
        str(repo_slug).strip().strip("/")
        if repo_slug and _REPO_SLUG_RE.match(str(repo_slug).strip().strip("/"))
        else detect_github_repo_from_git(repo_dir=repo_dir)
    )

    if not fetch_online:
        return {
            "status": "unchecked",
            "current_version": cur,
            "latest_version": None,
            "release_url": None,
            "notes_preview": "",
            "repo_slug": slug,
            "message": f"Versione corrente {cur} — controllo aggiornamenti non eseguito.",
        }

    if not slug:
        return {
            "status": "unconfigured",
            "current_version": cur,
            "latest_version": None,
            "release_url": None,
            "notes_preview": "",
            "repo_slug": None,
            "message": "Repository GitHub non configurato (installazione da ZIP o senza remote origin).",
        }

    rel = fetch_latest_github_release(slug, timeout=timeout, fetcher=fetcher)
    if rel is None:
        return {
            "status": "offline",
            "current_version": cur,
            "latest_version": None,
            "release_url": f"https://github.com/{slug}/releases",
            "notes_preview": "",
            "repo_slug": slug,
            "message": "Impossibile contattare GitHub al momento (modalità offline o rate limit).",
        }

    latest_tag = str(rel["tag"])
    rel_url = str(rel["url"])
    notes = str(rel.get("notes_preview") or "")
    if is_newer_version(latest_tag, cur):
        return {
            "status": "update_available",
            "current_version": cur,
            "latest_version": latest_tag,
            "release_url": rel_url,
            "notes_preview": notes,
            "repo_slug": slug,
            "message": f"Nuova versione disponibile: {latest_tag} (attuale: {cur}).",
        }
    return {
        "status": "up_to_date",
        "current_version": cur,
        "latest_version": latest_tag,
        "release_url": rel_url,
        "notes_preview": notes,
        "repo_slug": slug,
        "message": f"App aggiornata all'ultima versione ({cur}).",
    }


def _default_git_runner(cmd: list[str], cwd: Path, timeout: float = 20.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=float(timeout),
        check=False,
    )


def inspect_git_update_readiness(
    repo_dir: Path | str,
    *,
    runner: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Verifica se `repo_dir` è un clone Git pulito pronto per `git pull --ff-only`."""
    target = Path(repo_dir)
    if not (target / ".git").exists():
        return {
            "is_git_repo": False,
            "is_clean": False,
            "status": "not_git",
            "message": "Installazione non Git (es. da ZIP): usa AGGIORNA_WINDOWS.bat o scarica l'ultima release.",
        }

    run_fn = runner if runner is not None else _default_git_runner
    try:
        res = run_fn(["git", "status", "--porcelain"], target, 10.0)
    except Exception as exc:
        return {
            "is_git_repo": True,
            "is_clean": False,
            "status": "error",
            "message": f"Impossibile verificare lo stato Git: {exc}",
        }

    rc = int(getattr(res, "returncode", 1))
    stdout = str(getattr(res, "stdout", "") or "").strip()
    if rc != 0:
        return {
            "is_git_repo": True,
            "is_clean": False,
            "status": "error",
            "message": "Controllo stato Git fallito.",
        }
    if stdout:
        return {
            "is_git_repo": True,
            "is_clean": False,
            "status": "dirty",
            "message": "Presenti modifiche locali non committate: aggiornamento automatico bloccato per sicurezza.",
        }
    return {
        "is_git_repo": True,
        "is_clean": True,
        "status": "clean",
        "message": "Repository Git pulito e pronto per l'aggiornamento fast-forward.",
    }


def run_safe_git_fast_forward(
    repo_dir: Path | str,
    *,
    runner: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Esegue `git pull --ff-only` SOLO su repository Git pulito."""
    target = Path(repo_dir)
    readiness = inspect_git_update_readiness(target, runner=runner)
    if not readiness["is_git_repo"]:
        return {"ok": False, "status": "not_git", "message": readiness["message"]}
    if not readiness["is_clean"]:
        return {"ok": False, "status": readiness["status"], "message": readiness["message"]}

    run_fn = runner if runner is not None else _default_git_runner
    try:
        res = run_fn(["git", "pull", "--ff-only"], target, 20.0)
    except Exception as exc:
        return {"ok": False, "status": "error", "message": f"Errore durante git pull: {exc}"}

    rc = int(getattr(res, "returncode", 1))
    stdout = str(getattr(res, "stdout", "") or "").strip()
    stderr = str(getattr(res, "stderr", "") or "").strip()
    if rc != 0:
        detail = stderr or stdout or "codice di uscita non zero"
        return {"ok": False, "status": "error", "message": f"Aggiornamento fallito: {detail}"}
    return {
        "ok": True,
        "status": "updated",
        "message": stdout or "Aggiornamento completato! Riavvia l'applicazione.",
    }
