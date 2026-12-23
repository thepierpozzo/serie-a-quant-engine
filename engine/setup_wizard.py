"""Backend puro per Setup Guidato Drag & Drop e pipeline eseguibile in-app."""

from __future__ import annotations

import datetime as dt
import io
import logging
import re
from pathlib import Path
from typing import Any, Callable

import openpyxl
import pandas as pd

from engine.ingestion import (
    CLASSIC_ROLES,
    DATA_RAW_DIR,
    DATA_ROSTERS_DIR,
    PROJECT_ROOT,
    fetch_fotmob_fixtures_and_table,
    load_listone,
    run_ingestion,
)
from engine.injuries import (
    detect_disciplinary_suspensions,
    fetch_fotmob_injuries,
    load_injuries,
    merge_injuries_with_manual,
)
from engine.listone_changelog import (
    DEFAULT_CHANGELOG_PATH,
    append_listone_changelog,
    compute_listone_changelog,
)
from engine.matchup import get_calendario_metadata, load_calendario_quote
from engine.metrics import N_TOT, compute_all_metrics, detect_current_matchday
from engine.probabili import fetch_fotmob_lineup_signals
from engine.roster_importer import (
    create_empty_league,
    parse_rosters_excel,
    save_rosters_with_backup,
    slugify_league_name,
    sync_newer_roster_excels,
)

logger = logging.getLogger(__name__)

NON_ROSTER_JSON_NAMES: frozenset[str] = frozenset(
    {"watchlists.json", "live_auction_state.json", "user_profile.json"}
)

FORMAT_LABELS: dict[str, str] = {
    "fantacalcio_statistiche": "Fantacalcio.it Statistiche",
    "fantacalcio_quotazioni": "Fantacalcio.it Quotazioni",
    "fantamaster": "FantaMaster Listone",
}

_ZIP_MAGIC = b"PK\x03\x04"


def _emit_progress(
    progress_callback: Callable[[str, int], None] | None,
    label: str,
    pct: int,
) -> None:
    if progress_callback is None:
        return
    try:
        progress_callback(str(label), int(max(0, min(100, pct))))
    except Exception:
        pass


def _convert_xls_bytes_to_xlsx_bytes(raw_bytes: bytes) -> bytes:
    """Converte un foglio Excel legacy `.xls` in `.xlsx` in memoria."""
    xls = pd.ExcelFile(io.BytesIO(raw_bytes))
    out_buf = io.BytesIO()
    with pd.ExcelWriter(out_buf, engine="openpyxl") as writer:
        for sheet_name in xls.sheet_names:
            df_sheet = pd.read_excel(xls, sheet_name=sheet_name, header=None)
            df_sheet.to_excel(writer, sheet_name=str(sheet_name)[:31], index=False, header=False)
    return out_buf.getvalue()


def _detect_listone_format_from_df(df: pd.DataFrame) -> tuple[str, bool]:
    """Determina `(format_key, needs_voti)` da un DataFrame restituito da `load_listone`."""
    src = (
        str(df["listone_source"].dropna().iloc[0]).strip().lower()
        if "listone_source" in df.columns and df["listone_source"].notna().any()
        else "fantacalcio"
    )
    if src == "fantamaster":
        pv_col = "PV" if "PV" in df.columns else ("Pv" if "Pv" in df.columns else None)
        has_pv = (
            pv_col is not None
            and not df.empty
            and bool(pd.to_numeric(df[pv_col], errors="coerce").fillna(0).gt(0).any())
        )
        return "fantamaster", (not has_pv)

    needs_recon = bool(df.attrs.get("needs_stats_reconstruction"))
    pv_col = "PV" if "PV" in df.columns else ("Pv" if "Pv" in df.columns else None)
    all_pv_zero = (
        pv_col is None
        or df.empty
        or bool(pd.to_numeric(df[pv_col], errors="coerce").fillna(0).eq(0).all())
    )
    if needs_recon or all_pv_zero:
        return "fantacalcio_quotazioni", True
    return "fantacalcio_statistiche", False


def resolve_voti_giornata_number(filename: str, raw_bytes: bytes) -> int | None:
    """Estrae il numero di giornata (`1..38`) dal nome file o dalle prime righe dell'Excel."""
    stem = Path(filename).stem.strip()
    match = re.search(r"(?:^|[_\s-])g(?:iornata)?[_\s-]*(\d{1,2})(?:$|[_\s-])", stem, flags=re.IGNORECASE)
    if not match:
        match = re.search(r"g(?:iornata)?[_\s-]*(\d{1,2})", stem, flags=re.IGNORECASE)
    if match:
        val = int(match.group(1))
        if 1 <= val <= N_TOT:
            return val

    try:
        wb = openpyxl.load_workbook(io.BytesIO(raw_bytes), data_only=True, read_only=True)
        try:
            ws = wb["Fantacalcio"] if "Fantacalcio" in wb.sheetnames else wb.active
            for idx, row in enumerate(ws.iter_rows(values_only=True), start=1):
                if idx > 6:
                    break
                for cell in row[:6]:
                    if cell is None:
                        continue
                    text = str(cell)
                    mg = re.search(
                        r"(\d{1,2})\s*[ª°a]?\s*giornata|giornata\s*[n°\.]?\s*(\d{1,2})",
                        text,
                        flags=re.IGNORECASE,
                    )
                    if mg:
                        num = int(mg.group(1) or mg.group(2))
                        if 1 <= num <= N_TOT:
                            return num
        finally:
            wb.close()
    except Exception:
        pass
    return None


def _validate_voti_workbook(raw_bytes: bytes) -> tuple[bool, int, str]:
    """Verifica che il workbook sia un file voti Fantacalcio valido."""
    if not raw_bytes:
        return False, 0, "File vuoto."
    try:
        wb = openpyxl.load_workbook(io.BytesIO(raw_bytes), data_only=True, read_only=True)
    except Exception as exc:
        return False, 0, f"File Excel non leggibile ({exc})."

    try:
        ws = wb["Fantacalcio"] if "Fantacalcio" in wb.sheetnames else wb.active
        header_seen = False
        valid_rows = 0
        any_cod_header = False

        for row in ws.iter_rows(values_only=True):
            if not row:
                continue
            c0 = row[0]
            c1 = row[1] if len(row) > 1 else None
            if isinstance(c0, str) and c0.strip() == "Cod.":
                header_seen = True
                any_cod_header = True
                continue
            if not header_seen:
                continue
            if isinstance(c0, str) and c1 is None:
                header_seen = False
                continue
            try:
                int(float(c0))
            except (TypeError, ValueError):
                continue
            role = str(c1).strip().upper() if c1 is not None else ""
            if role in CLASSIC_ROLES:
                valid_rows += 1

        if not any_cod_header:
            return False, 0, "Intestazione 'Cod.' non trovata (non sembra un file voti giornata)."
        if valid_rows == 0:
            return False, 0, "Nessun calciatore Classic (P/D/C/A) trovato nel file voti."
        return True, valid_rows, ""
    except Exception as exc:
        return False, 0, f"Errore durante la lettura del foglio voti ({exc})."
    finally:
        wb.close()


def inspect_and_save_listone(
    file_bytes: bytes,
    filename: str,
    raw_dir: Path | str = DATA_RAW_DIR,
) -> dict[str, Any]:
    """Valida il file listone caricato, rileva il formato e salva `listone_corrente.xlsx`."""
    if not file_bytes:
        raise ValueError("Il file del listone è vuoto.")

    normalized_bytes = file_bytes
    if not file_bytes.startswith(_ZIP_MAGIC):
        try:
            normalized_bytes = _convert_xls_bytes_to_xlsx_bytes(file_bytes)
        except Exception as exc:
            raise ValueError(
                f"Impossibile leggere il file listone '{filename}': formato Excel non valido ({exc})."
            ) from exc

    try:
        df = load_listone(io.BytesIO(normalized_bytes))
    except Exception as exc:
        raise ValueError(
            f"Impossibile riconoscere il listone '{filename}': assicurati di caricare un Excel "
            f"Fantacalcio.it o FantaMaster valido ({exc})."
        ) from exc

    if df.empty:
        raise ValueError(
            f"Il file '{filename}' non contiene calciatori Classic validi (ruoli P, D, C, A)."
        )

    fmt, needs_voti = _detect_listone_format_from_df(df)
    warning: str | None = None
    if needs_voti:
        warning = (
            "Ok! Questo formato non contiene PV/MV/FM: ricorda di caricare anche i file "
            "Voti Giornate allo Step 2."
        )

    target_dir = Path(raw_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    saved_path = target_dir / "listone_corrente.xlsx"
    saved_path.write_bytes(normalized_bytes)

    teams_count = int(df["Squadra"].nunique()) if "Squadra" in df.columns else 0
    return {
        "saved_path": saved_path,
        "original_filename": Path(filename).name,
        "format": fmt,
        "format_label": FORMAT_LABELS.get(fmt, fmt),
        "players_count": int(len(df)),
        "teams_count": teams_count,
        "needs_voti": bool(needs_voti),
        "warning": warning,
    }


def inspect_and_save_voti_files(
    files: list[tuple[str, bytes]],
    raw_dir: Path | str = DATA_RAW_DIR,
) -> dict[str, Any]:
    """Valida e salva uno o più file voti giornata normalizzando i nomi in `gXX.xlsx`."""
    voti_dir = Path(raw_dir) / "voti_giornate"
    voti_dir.mkdir(parents=True, exist_ok=True)

    saved_files: list[str] = []
    giornate_detected: list[int] = []
    skipped_files: list[dict[str, str]] = []
    warnings: list[str] = []
    seen_in_batch: set[int] = set()

    for orig_name, raw_bytes in files:
        safe_name = Path(orig_name).name
        is_valid, rows_count, err_reason = _validate_voti_workbook(raw_bytes)
        if not is_valid:
            skipped_files.append({"filename": safe_name, "reason": err_reason})
            warnings.append(f"Saltato '{safe_name}': {err_reason}")
            continue

        g_num = resolve_voti_giornata_number(safe_name, raw_bytes)
        if g_num is None:
            reason = "Impossibile rilevare il numero di giornata (es. g14.xlsx)."
            skipped_files.append({"filename": safe_name, "reason": reason})
            warnings.append(f"Saltato '{safe_name}': {reason}")
            continue

        if g_num in seen_in_batch:
            warnings.append(
                f"Giornata G{g_num} presente più volte nel caricamento: '{safe_name}' sovrascrive la precedente."
            )
        seen_in_batch.add(g_num)

        target_name = f"g{g_num:02d}.xlsx"
        (voti_dir / target_name).write_bytes(raw_bytes)
        if target_name not in saved_files:
            saved_files.append(target_name)
        if g_num not in giornate_detected:
            giornate_detected.append(g_num)
        logger.debug("Salvato file voti %s (%d righe giocatore)", target_name, rows_count)

    giornate_detected.sort()
    saved_files.sort()
    return {
        "saved_count": len(giornate_detected),
        "giornate_detected": giornate_detected,
        "saved_files": saved_files,
        "skipped_files": skipped_files,
        "warnings": warnings,
    }


def inspect_and_save_roster_excel(
    file_bytes: bytes,
    filename: str,
    rosters_dir: Path | str = DATA_ROSTERS_DIR,
    league_name: str | None = None,
    master_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Valida un Excel rose di Leghe Fantacalcio e lo salva in `rosters_dir/<slug>.json`."""
    if not file_bytes:
        raise ValueError("Il file Excel delle rose è vuoto.")

    clean_stem = Path(filename).stem.replace("_", " ").replace("-", " ").strip()
    resolved_name = str(league_name or "").strip() or clean_stem or "Lega Principale"

    parsed = parse_rosters_excel(
        excel_source=io.BytesIO(file_bytes),
        master_df=master_df,
        nome_lega=resolved_name,
    )
    parsed["nome_lega"] = resolved_name
    parsed["league_name"] = resolved_name
    parsed["source_updated_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    parsed["source_filename"] = Path(filename).name

    slug = slugify_league_name(resolved_name)
    target_path = Path(rosters_dir) / f"{slug}.json"
    saved_path, backup_path = save_rosters_with_backup(parsed, target_path=target_path)

    teams = list(parsed.get("rose", {}).keys())
    players_count = sum(len(plist) for plist in parsed.get("rose", {}).values())
    return {
        "saved_path": saved_path,
        "backup_path": backup_path,
        "league_name": resolved_name,
        "league_slug": slug,
        "teams_count": len(teams),
        "players_count": int(players_count),
        "teams": teams,
        "rosters_data": parsed,
    }


def save_manual_quick_league(
    league_name: str,
    team_names: list[str],
    initial_budget: int = 500,
    rosters_dir: Path | str = DATA_ROSTERS_DIR,
    *,
    modificatore_difesa: bool = True,
    user_team: str | None = None,
) -> dict[str, Any]:
    """Crea una nuova lega Classic manuale vuota e la salva in `rosters_dir/<slug>.json`."""
    payload = create_empty_league(
        league_name=league_name,
        team_names=team_names,
        initial_budget=initial_budget,
        modificatore_difesa=modificatore_difesa,
        user_team=user_team,
    )
    payload["source_updated_at"] = dt.datetime.now(dt.timezone.utc).isoformat()

    slug = slugify_league_name(payload["nome_lega"])
    target_path = Path(rosters_dir) / f"{slug}.json"
    saved_path, backup_path = save_rosters_with_backup(payload, target_path=target_path)
    teams = list(payload.get("rose", {}).keys())
    return {
        "saved_path": saved_path,
        "backup_path": backup_path,
        "league_name": str(payload["nome_lega"]),
        "league_slug": slug,
        "teams_count": len(teams),
        "teams": teams,
        "rosters_data": payload,
    }


def list_league_files(rosters_dir: Path | str = DATA_ROSTERS_DIR) -> list[Path]:
    """Elenca i JSON di lega validi escludendo file di servizio (watchlist, profilo, aste live)."""
    base = Path(rosters_dir)
    if not base.exists():
        return []
    return sorted(
        f
        for f in base.glob("*.json")
        if not f.name.startswith(".")
        and f.name.lower() not in NON_ROSTER_JSON_NAMES
        and not f.name.lower().startswith("auction_state_")
    )


def _list_valid_roster_jsons(rosters_dir: Path) -> list[Path]:
    return list_league_files(rosters_dir)


def get_setup_status(data_dir: Path | str = PROJECT_ROOT / "data") -> dict[str, Any]:
    """Ispeziona lo stato reale dei dati su disco per il Setup Guidato."""
    base = Path(data_dir)
    raw_dir = base / "raw"
    voti_dir = raw_dir / "voti_giornate"
    rosters_dir = base / "rosters"
    processed_dir = base / "processed"

    listone_path = raw_dir / "listone_corrente.xlsx"
    has_listone = listone_path.exists() and listone_path.is_file()
    listone_source: str | None = None
    listone_needs_voti = False
    listone_players_count = 0
    if has_listone:
        try:
            df_l = load_listone(path=listone_path)
            listone_source, listone_needs_voti = _detect_listone_format_from_df(df_l)
            listone_players_count = int(len(df_l))
        except Exception:
            listone_source = None

    voti_giornate: list[int] = []
    if voti_dir.exists():
        for f in sorted(voti_dir.glob("*.xlsx")):
            if f.name.startswith((".", "~$")):
                continue
            m = re.match(r"g(\d+)$", f.stem, flags=re.IGNORECASE)
            if m:
                g_val = int(m.group(1))
                if 1 <= g_val <= N_TOT and g_val not in voti_giornate:
                    voti_giornate.append(g_val)
    voti_giornate.sort()
    voti_count = len(voti_giornate)
    if voti_count == 0:
        voti_range: str | None = None
    elif voti_count == 1:
        voti_range = f"G{voti_giornate[0]}"
    else:
        voti_range = f"G{voti_giornate[0]}–G{voti_giornate[-1]}"

    roster_files = _list_valid_roster_jsons(rosters_dir)
    rosters_count = len(roster_files)
    processed_path = processed_dir / "master_listone.parquet"
    has_processed_dataset = processed_path.exists() and processed_path.is_file()
    is_ready_for_live = bool(has_processed_dataset and rosters_count > 0)

    return {
        "has_listone": has_listone,
        "listone_source": listone_source,
        "listone_source_label": FORMAT_LABELS.get(listone_source, listone_source) if listone_source else None,
        "listone_needs_voti": listone_needs_voti,
        "listone_players_count": listone_players_count,
        "voti_count": voti_count,
        "voti_giornate": voti_giornate,
        "voti_giornate_range": voti_range,
        "rosters_count": rosters_count,
        "roster_files": roster_files,
        "league_stems": [f.stem for f in roster_files],
        "has_processed_dataset": has_processed_dataset,
        "is_ready_for_live": is_ready_for_live,
        "can_run_pipeline": bool(has_listone),
    }


def run_weekly_pipeline_in_app(
    progress_callback: Callable[[str, int], None] | None = None,
    *,
    data_dir: Path | str = PROJECT_ROOT / "data",
    output_path: Path | str | None = None,
    budget_asta: int = 500,
    num_squadre: int = 8,
    refresh_understat: bool = False,
    refresh_fotmob: bool = False,
    refresh_fixtures: bool = False,
    force_fixtures: bool = False,
    skip_injuries: bool = False,
    skip_lineups: bool = False,
    skip_fixtures: bool = False,
    offline_mode: bool = False,
) -> dict[str, Any]:
    """Esegue la pipeline settimanale end-to-end in-app con progress callback e fallback offline."""
    base = Path(data_dir)
    raw_dir = base / "raw"
    processed_dir = base / "processed"
    rosters_dir = base / "rosters"

    listone_path = raw_dir / "listone_corrente.xlsx"
    storico_dir = raw_dir / "storico_serie_a"
    voti_dir = raw_dir / "voti_giornate"
    rose_excel_path = raw_dir / "rose_lega.xlsx"
    understat_cache = raw_dir / "advanced_stats.csv"
    fotmob_cache = raw_dir / "fotmob_stats.csv"
    fbref_stats_path = raw_dir / "fbref_stats.csv"
    fbref_gk_path = raw_dir / "fbref_gk.csv"
    calendario_path = raw_dir / "calendario_quote.csv"
    infortuni_path = raw_dir / "infortuni.csv"
    rigoristi_path = raw_dir / "rigoristi.csv"
    lineup_signals_path = raw_dir / "fotmob_lineups.csv"
    coaches_map_path = raw_dir / "coaches_map.csv"
    pma_path = raw_dir / "aste_pma.csv"
    name_mapping_path = processed_dir / "name_mapping.json"
    roster_json_path = rosters_dir / "lega_principale.json"
    out_parquet = Path(output_path) if output_path is not None else (processed_dir / "master_listone.parquet")

    warnings: list[str] = []

    _emit_progress(progress_callback, "Lettura listone, voti e statistiche avanzate...", 12)
    ingested = run_ingestion(
        force_refresh_understat=refresh_understat,
        force_refresh_fotmob=refresh_fotmob,
        verbose=False,
        listone_path=listone_path,
        storico_dir=storico_dir,
        voti_dir=voti_dir,
        name_mapping_path=name_mapping_path,
        understat_cache=understat_cache,
        fotmob_cache=fotmob_cache,
        fbref_stats_path=fbref_stats_path,
        fbref_gk_path=fbref_gk_path,
        roster_json_path=roster_json_path,
        rose_excel_path=rose_excel_path,
        skip_network=offline_mode,
    )

    _emit_progress(progress_callback, "Sincronizzazione rose lega...", 28)
    roster_updates = sync_newer_roster_excels(
        rosters_dir=rosters_dir,
        master_df=ingested["listone"],
    )

    current_g_est = detect_current_matchday(ingested["listone"], ingested["voti_giornate"])
    target_round_est = min(int(current_g_est) + 1, N_TOT)

    _emit_progress(progress_callback, "Aggiornamento infermeria e squalifiche...", 42)
    if not skip_injuries and not offline_mode:
        try:
            fm_inj = fetch_fotmob_injuries(
                master_df=ingested["listone"],
                current_round=current_g_est,
                output_path=infortuni_path,
            )
        except Exception as exc:
            logger.warning("Download infermeria FotMob non riuscito: %s", exc)
            warnings.append("Infermeria online non raggiungibile: usati solo dati locali e squalifiche automatiche.")
            fm_inj = load_injuries(infortuni_path)
    else:
        fm_inj = load_injuries(infortuni_path)

    auto_disc = detect_disciplinary_suspensions(ingested["listone"], ingested["voti_giornate"])
    fm_only = fm_inj[fm_inj["fonte"] == "fotmob"].copy() if not fm_inj.empty else fm_inj
    merged_inj = merge_injuries_with_manual(
        fotmob_df=fm_only,
        existing_csv_path=infortuni_path,
        auto_disciplinary_df=auto_disc,
    )
    infortuni_path.parent.mkdir(parents=True, exist_ok=True)
    merged_inj.to_csv(infortuni_path, index=False)

    _emit_progress(progress_callback, "Aggiornamento segnali probabili formazioni...", 56)
    if not skip_lineups and not offline_mode:
        try:
            fetch_fotmob_lineup_signals(
                master_df=ingested["listone"],
                target_round=target_round_est,
                output_path=lineup_signals_path,
            )
        except Exception as exc:
            logger.warning("Download segnali XI FotMob non riuscito: %s", exc)
            warnings.append("Segnali XI online non raggiungibili: usata la cache locale.")

    _emit_progress(progress_callback, "Calcolo metriche bayesiane, xFM, Overall e FIA...", 72)
    master_df, metadata = compute_all_metrics(
        listone_df=ingested["listone"],
        storico_df=ingested["storico"],
        voti_giornate_df=ingested["voti_giornate"],
        budget_asta=budget_asta,
        num_squadre=num_squadre,
        coaches_map_path=coaches_map_path,
        pma_path=pma_path,
        infortuni_path=infortuni_path,
        rigoristi_path=rigoristi_path,
        save_rigoristi_csv=True,
        lineup_signals_path=lineup_signals_path,
    )

    _emit_progress(progress_callback, "Salvataggio dataset elaborato e changelog...", 86)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    old_master_df: pd.DataFrame | None = None
    if out_parquet.exists():
        try:
            old_master_df = pd.read_parquet(out_parquet)
        except Exception:
            old_master_df = None

    changelog_entries = compute_listone_changelog(
        old_df=old_master_df,
        new_df=master_df,
        giornata=int(metadata["G"]),
    )
    if not changelog_entries.empty:
        changelog_target = out_parquet.parent / DEFAULT_CHANGELOG_PATH.name
        append_listone_changelog(changelog_entries, path=changelog_target)
    metadata["changelog_new_entries"] = int(len(changelog_entries))
    metadata["advanced_source"] = ingested.get("advanced_source", "fallback")
    metadata["listone_source"] = ingested.get("listone_source", "fantacalcio")

    master_df.to_parquet(out_parquet, index=False)

    _emit_progress(progress_callback, "Aggiornamento calendario e matchup...", 94)
    target_round = min(int(metadata["G"]) + 1, N_TOT)
    existing_cal = load_calendario_quote(calendario_path)
    existing_meta = get_calendario_metadata(existing_cal)
    existing_round = existing_meta.get("giornata")
    needs_fixtures = (
        bool(refresh_fixtures)
        or bool(force_fixtures)
        or not existing_meta.get("disponibile")
        or existing_round is None
        or int(existing_round) < target_round
    )
    if needs_fixtures and not skip_fixtures and not offline_mode:
        try:
            cal_df = fetch_fotmob_fixtures_and_table(
                target_round=target_round,
                output_path=calendario_path,
                force_fixtures=bool(force_fixtures),
            )
            metadata["calendario_meta"] = get_calendario_metadata(cal_df)
        except Exception as exc:
            logger.warning("Download calendario FotMob non riuscito: %s", exc)
            warnings.append("Calendario online non raggiungibile: moltiplicatore neutro o cache locale.")
            metadata["calendario_meta"] = existing_meta
    else:
        metadata["calendario_meta"] = existing_meta

    _emit_progress(progress_callback, "Elaborazione completata!", 100)
    return {
        "master_df": master_df,
        "metadata": metadata,
        "output_path": out_parquet,
        "roster_updates": roster_updates,
        "warnings": warnings,
    }
