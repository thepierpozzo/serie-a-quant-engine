"""Aggiornamento settimanale: ingestion dati + calcolo metriche -> master_listone.parquet."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Garantisce l'import di `engine/` anche quando eseguito come `python scripts/weekly_update.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from engine.ingestion import (
    DATA_PROCESSED_DIR,
    DATA_ROSTERS_DIR,
    DEFAULT_CALENDARIO_QUOTE_PATH,
    fetch_fotmob_fixtures_and_table,
    run_ingestion,
)
from engine.injuries import (
    DEFAULT_INFORTUNI_PATH,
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
from engine.metrics import N_TOT, ROLE_ORDER, compute_all_metrics, detect_current_matchday
from engine.penalties import DEFAULT_RIGORISTI_PATH
from engine.probabili import DEFAULT_LINEUP_SIGNALS_PATH, fetch_fotmob_lineup_signals
from engine.roster_importer import sync_newer_roster_excels

DEFAULT_OUTPUT_PARQUET = DATA_PROCESSED_DIR / "master_listone.parquet"
ROLE_LABELS: dict[str, str] = {
    "P": "PORTIERI (P)",
    "D": "DIFENSORI (D)",
    "C": "CENTROCAMPISTI (C)",
    "A": "ATTACCANTI (A)",
}


def _format_table(df: pd.DataFrame, columns: list[str]) -> str:
    view = df[columns].copy()
    for col in view.columns:
        if pd.api.types.is_float_dtype(view[col]):
            if col == "Overall":
                view[col] = view[col].map(lambda v: f"{v:5.1f}" if pd.notna(v) else "  NaN")
            elif col in ("Forma", "PCA Classic"):
                view[col] = view[col].map(lambda v: f"{v:5.1f}" if pd.notna(v) else "  NaN")
            elif col == "Under/Over":
                view[col] = view[col].map(lambda v: f"{v:+6.2f}" if pd.notna(v) else "   NaN")
            else:
                view[col] = view[col].map(lambda v: f"{v:5.2f}" if pd.notna(v) else "  NaN")
    return view.to_string(index=False)


def print_summary(master_df: pd.DataFrame, metadata: dict[str, object], output_path: Path) -> None:
    """Stampa un riepilogo leggibile della pipeline settimanale."""
    g = metadata["G"]
    adv_source = str(metadata.get("advanced_source", "fallback")).lower()
    source_labels = {
        "understat": "UNDERSTAT LIVE (xG/xA)",
        "fotmob_live": "FOTMOB LIVE (xG/xA/xGA)",
        "fotmob_cache": "FOTMOB CACHE (xG/xA/xGA)",
        "fbref": "FBREF CSV — Piano B (xG/xAG/PSxG)",
        "fallback": "FALLBACK CONSERVATIVO (shrinkage bonus/malus)",
    }
    us_status = source_labels.get(adv_source, adv_source.upper())
    has_adv_val = pd.Series(False, index=master_df.index)
    if "xG" in master_df.columns:
        has_adv_val = has_adv_val | master_df["xG"].notna()
    if "xGA" in master_df.columns:
        has_adv_val = has_adv_val | master_df["xGA"].notna()
    pv_pos_mask = master_df["PV"] >= 1
    matched_active = int((pv_pos_mask & has_adv_val).sum())
    active_total = int(pv_pos_mask.sum())
    matched_total = int(has_adv_val.sum())

    fia_players = int((master_df["FIA"].abs() > 1e-6).sum()) if "FIA" in master_df.columns else 0
    fia_teams = (
        int(master_df.loc[master_df["FIA"].abs() > 1e-6, "Squadra"].nunique())
        if "FIA" in master_df.columns and "Squadra" in master_df.columns
        else 0
    )
    total_teams = int(master_df["Squadra"].nunique()) if "Squadra" in master_df.columns else 0
    fia_label = (
        f"ATTIVO ({fia_teams}/{total_teams} allenatori, {fia_players}/{len(master_df)} giocatori)"
        if fia_players > 0
        else "inattivo (0.0)"
    )
    pma_count = int(master_df["PMA Classic"].notna().sum()) if "PMA Classic" in master_df.columns else 0

    print("\n" + "=" * 84)
    print("  SERIE A QUANT ENGINE — AGGIORNAMENTO SETTIMANALE")
    print("=" * 84)
    listone_src = str(metadata.get("listone_source", "fantacalcio")).lower()
    listone_label = "FantaMaster" if listone_src == "fantamaster" else "Fantacalcio.it"
    print(f"  Formato listone rilevato   : {listone_label}")
    print(f"  Giornata corrente rilevata : G = {g} / 38")
    print(f"  Sorgente xG / xA           : {us_status}")
    if adv_source != "fallback":
        pct = (100.0 * matched_active / active_total) if active_total > 0 else 0.0
        print(
            f"  Copertura match xG/xA/xGA  : {matched_active}/{active_total} con PV>=1 ({pct:.1f}%) "
            f"| {matched_total}/{len(master_df)} totali"
        )
    print(f"  FIA Allenatori / PMA Aste  : FIA {fia_label} | PMA {pma_count}/{len(master_df)}")
    inj_unav = int(metadata.get("injuries_unavailable", 0) or 0)
    inj_doubt = int(metadata.get("injuries_doubtful", 0) or 0)
    inj_susp = int(metadata.get("injuries_suspended", 0) or 0)
    inj_auto_disc = int(metadata.get("injuries_auto_disciplinary", 0) or 0)
    inj_long = int(metadata.get("injuries_long_term", 0) or 0)
    inj_man = int(metadata.get("injuries_manual", 0) or 0)
    diff_cnt = int(metadata.get("diffidati_count", 0) or 0)
    rig_cnt = int(metadata.get("rigoristi_rank1_count", 0) or 0)
    xi_cnt = int(metadata.get("fotmob_xi_covered", 0) or 0)
    print(
        f"  Infermeria / Squalificati  : {inj_unav} indisponibili "
        f"({inj_susp} squal. [{inj_auto_disc} auto], {inj_long} lungodegenti >=4g) "
        f"| {inj_doubt} in dubbio | {inj_man} manuali"
    )
    print(
        f"  Diffidati / Rigoristi / XI : {diff_cnt} diffidati | "
        f"{rig_cnt} rigoristi 1° | {xi_cnt} giocatori con segnale XI FotMob"
    )
    cal_meta = metadata.get("calendario_meta")
    if isinstance(cal_meta, dict) and cal_meta.get("disponibile"):
        g_cal = cal_meta.get("giornata")
        g_str = f"Giornata {g_cal}" if g_cal is not None else "Giornata N/D"
        print(
            f"  Calendario Matchup         : {g_str} ({cal_meta.get('num_partite', 0)} partite — {cal_meta.get('fonte', 'FotMob')})"
        )
    else:
        print("  Calendario Matchup         : non disponibile (moltiplicatore neutro 1.00)")
    print(f"  Giocatori elaborati        : {len(master_df)}")
    print(f"  Budget / Squadre PCA       : {metadata['budget_asta']} crediti × {metadata['num_squadre']} squadre")
    print(f"  Dataset salvato in         : {output_path}")
    print("=" * 84)

    top_cols = ["Nome", "Squadra", "PV", "FM", "xFM", "Under/Over", "Forma", "PCA Classic", "Overall"]
    for role in ROLE_ORDER:
        sub = master_df[master_df["R"] == role].head(5)
        print(f"\n--- TOP 5 {ROLE_LABELS[role]} (per Overall) ---")
        print(_format_table(sub, top_cols))

    active = master_df[master_df["PV"] >= 5].copy()
    movers_cols = ["R", "Nome", "Squadra", "PV", "FM", "xFM", "Under/Over", "Forma", "Overall"]

    print("\n--- TOP 5 BUY-LOW (Under/Over più negativo, PV >= 5) ---")
    buy_low = active.sort_values("Under/Over", ascending=True).head(5)
    print(_format_table(buy_low, movers_cols))

    print("\n--- TOP 5 SELL-HIGH (Under/Over più positivo, PV >= 5) ---")
    sell_high = active.sort_values("Under/Over", ascending=False).head(5)
    print(_format_table(sell_high, movers_cols))
    print("")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Esegue ingestion dati e calcolo metriche del listone Fantacalcio Classic."
    )
    parser.add_argument(
        "--refresh-understat",
        action="store_true",
        help="Forza un nuovo tentativo di download da Understat (ignora eventuale cache).",
    )
    parser.add_argument(
        "--refresh-fotmob",
        action="store_true",
        help="Forza il download live da FotMob (di default si aggiorna se la cache manca o ha >5 giorni).",
    )
    parser.add_argument(
        "--refresh-fixtures",
        action="store_true",
        help="Forza il download del calendario/forza squadre della prossima giornata (G+1) da FotMob.",
    )
    parser.add_argument(
        "--force-fixtures",
        action="store_true",
        help="Sovrascrive anche eventuali quote manuali già presenti in calendario_quote.csv.",
    )
    parser.add_argument(
        "--refresh-injuries",
        action="store_true",
        help="Forza l'aggiornamento live degli infortunati/squalificati da FotMob (preservando gli override manuali).",
    )
    parser.add_argument(
        "--skip-injuries",
        action="store_true",
        help="Salta il download live infermeria da FotMob e usa il file locale data/raw/infortuni.csv.",
    )
    parser.add_argument(
        "--refresh-lineups",
        action="store_true",
        help="Forza l'aggiornamento live dei segnali XI titolari/panchina da FotMob (fallback silenzioso offline).",
    )
    parser.add_argument(
        "--skip-lineups",
        action="store_true",
        help="Salta il download live dei segnali XI FotMob e usa la cache locale.",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=500,
        help="Budget asta per squadra usato nel calcolo PCA Classic (default: 500).",
    )
    parser.add_argument(
        "--num-squadre",
        type=int,
        default=8,
        help="Numero di squadre nella lega per il calcolo VOR/PCA (default: 8).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PARQUET,
        help=f"Percorso output Parquet (default: {DEFAULT_OUTPUT_PARQUET}).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    args = parse_args(argv)

    ingested = run_ingestion(
        force_refresh_understat=args.refresh_understat,
        force_refresh_fotmob=args.refresh_fotmob,
        verbose=False,
    )

    # 0. Sincronizzazione automatica rose da eventuali .xlsx/.xls più recenti in data/rosters/
    roster_updates = sync_newer_roster_excels(
        rosters_dir=DATA_ROSTERS_DIR,
        master_df=ingested["listone"],
    )
    for upd in roster_updates:
        diff_info = upd["diff"]
        print(
            f"\n[ROSTERS] Aggiornato {upd['target'].name} da {upd['excel'].name} "
            f"({diff_info['total_changes']} variazioni):"
        )
        if diff_info["summary_lines"]:
            for line in diff_info["summary_lines"][:20]:
                print(f"  - {line}")
        else:
            print("  - Nessuna variazione giocatori o crediti rispetto al JSON precedente.")

    current_g_est = detect_current_matchday(ingested["listone"], ingested["voti_giornate"])
    target_round_est = min(int(current_g_est) + 1, N_TOT)

    # 1. Infermeria FotMob + Auto-squalifiche deterministiche (manual > auto_disciplinary > fotmob)
    if not args.skip_injuries:
        fm_inj = fetch_fotmob_injuries(
            master_df=ingested["listone"],
            current_round=current_g_est,
            output_path=DEFAULT_INFORTUNI_PATH,
        )
    else:
        fm_inj = load_injuries(DEFAULT_INFORTUNI_PATH)

    auto_disc = detect_disciplinary_suspensions(ingested["listone"], ingested["voti_giornate"])
    fm_only = fm_inj[fm_inj["fonte"] == "fotmob"].copy() if not fm_inj.empty else fm_inj
    merged_inj = merge_injuries_with_manual(
        fotmob_df=fm_only,
        existing_csv_path=DEFAULT_INFORTUNI_PATH,
        auto_disciplinary_df=auto_disc,
    )
    DEFAULT_INFORTUNI_PATH.parent.mkdir(parents=True, exist_ok=True)
    merged_inj.to_csv(DEFAULT_INFORTUNI_PATH, index=False)

    # 2. Segnali XI FotMob (attivo di default con fallback silenzioso offline)
    if not args.skip_lineups:
        fetch_fotmob_lineup_signals(
            master_df=ingested["listone"],
            target_round=target_round_est,
            output_path=DEFAULT_LINEUP_SIGNALS_PATH,
        )

    master_df, metadata = compute_all_metrics(
        listone_df=ingested["listone"],
        storico_df=ingested["storico"],
        voti_giornate_df=ingested["voti_giornate"],
        budget_asta=args.budget,
        num_squadre=args.num_squadre,
        infortuni_path=DEFAULT_INFORTUNI_PATH,
        rigoristi_path=DEFAULT_RIGORISTI_PATH,
        save_rigoristi_csv=True,
        lineup_signals_path=DEFAULT_LINEUP_SIGNALS_PATH,
    )

    output_path: Path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    old_master_df: pd.DataFrame | None = None
    if output_path.exists():
        try:
            old_master_df = pd.read_parquet(output_path)
        except Exception:
            old_master_df = None

    changelog_entries = compute_listone_changelog(
        old_df=old_master_df,
        new_df=master_df,
        giornata=int(metadata["G"]),
    )
    if not changelog_entries.empty:
        changelog_target = output_path.parent / DEFAULT_CHANGELOG_PATH.name
        append_listone_changelog(changelog_entries, path=changelog_target)
    metadata["changelog_new_entries"] = int(len(changelog_entries))

    master_df.to_parquet(output_path, index=False)

    # Aggiorna calendario/matchup per G+1 (attivo di default se manca o giornata < G+1)
    target_round = min(int(metadata["G"]) + 1, N_TOT)
    existing_cal = load_calendario_quote(DEFAULT_CALENDARIO_QUOTE_PATH)
    existing_meta = get_calendario_metadata(existing_cal)
    existing_round = existing_meta.get("giornata")
    needs_fixtures = (
        bool(args.refresh_fixtures)
        or bool(args.force_fixtures)
        or not existing_meta.get("disponibile")
        or existing_round is None
        or int(existing_round) < target_round
    )
    if needs_fixtures:
        cal_df = fetch_fotmob_fixtures_and_table(
            target_round=target_round,
            output_path=DEFAULT_CALENDARIO_QUOTE_PATH,
            force_fixtures=bool(args.force_fixtures),
        )
        metadata["calendario_meta"] = get_calendario_metadata(cal_df)
    else:
        metadata["calendario_meta"] = existing_meta

    print_summary(master_df, metadata, output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
