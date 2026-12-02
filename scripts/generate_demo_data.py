"""Genera un dataset sintetico anonimo e deterministico in `data/demo/` per la Demo Mode."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from engine.ingestion import CALENDARIO_QUOTE_COLS
from engine.injuries import INFORTUNI_COLS
from engine.listone_changelog import (
    CHANGELOG_COLS,
    CHANGE_EXIT,
    CHANGE_NEW,
    CHANGE_PRICE_DOWN,
    CHANGE_PRICE_UP,
    CHANGE_TEAM,
)
from engine.metrics import (
    PRIOR_SIGMA_FM,
    PRIOR_SIGMA_MV,
    compute_all_metrics,
    recompute_metrics_after_injury_update,
)
from engine.penalties import infer_penalty_takers

DEMO_DIR: Path = PROJECT_ROOT / "data" / "demo"
DEMO_PARQUET_PATH: Path = DEMO_DIR / "master_listone_demo.parquet"
DEMO_ROSTERS_PATH: Path = DEMO_DIR / "rosters_demo.json"
DEMO_CALENDARIO_PATH: Path = DEMO_DIR / "calendario_demo.csv"
DEMO_INFORTUNI_PATH: Path = DEMO_DIR / "infortuni_demo.csv"
DEMO_RIGORISTI_PATH: Path = DEMO_DIR / "rigoristi_demo.csv"
DEMO_CHANGELOG_PATH: Path = DEMO_DIR / "listone_changelog_demo.csv"

DEMO_SEED: int = 42
DEMO_CURRENT_G: int = 13

SERIE_A_CLUBS: tuple[str, ...] = (
    "Atalanta",
    "Bologna",
    "Cagliari",
    "Como",
    "Fiorentina",
    "Frosinone",
    "Genoa",
    "Inter",
    "Juventus",
    "Lazio",
    "Lecce",
    "Milan",
    "Monza",
    "Napoli",
    "Parma",
    "Roma",
    "Sassuolo",
    "Torino",
    "Udinese",
    "Venezia",
)

DEMO_FANTASY_TEAMS: tuple[str, ...] = (
    "Alpha FC",
    "Beta United",
    "Gamma Athletic",
    "Delta Sporting",
    "Epsilon City",
    "Zeta Calcio",
    "Eta Wanderers",
    "Theta Rovers",
)

_SURNAMES: tuple[str, ...] = (
    "Moretti", "Conti", "De Luca", "Rinaldi", "Esposito", "Marchetti", "Galli", "Costa",
    "Fontana", "Santoro", "Lombardi", "Barbieri", "Greco", "Mancini", "Vitale", "Ferrara",
    "Pellegrini", "Rizzi", "Caruso", "Longo", "Serra", "Martini", "Sartori", "Monti",
    "Valenti", "Cattaneo", "Grassi", "Farina", "Neri", "Brambilla", "Caputo", "Sorrentino",
    "Amato", "Messina", "Palumbo", "Bellini", "Ruggiero", "Testa", "Ferri", "Fabbri",
    "Silva", "Pereira", "Alvarez", "Gomez", "Mendez", "Vargas", "Navarro", "Morales",
    "Kovacic", "Novak", "Petrov", "Jansen", "De Vries", "Bakker", "Lindholm", "Bergstrom",
    "Dupont", "Laurent", "Moreau", "Diallo", "Traore", "Kone", "Mendes", "Ferreira",
    "Keller", "Weber", "Bauer", "Vogel", "Sorensen", "Larsen", "Bianchi", "Rossi",
    "Romano", "Colombo", "Ricci", "Marino", "Giordano", "Mazza", "Piras", "Cocco",
    "Sanna", "Pugliese", "D'Amico", "Barone", "Battaglia", "Leone", "Coppola", "Orlando",
    "Palmieri", "Bernardi", "Fiore", "Simeoni", "Riva", "Sala", "Villa", "Cattani",
)

_INITIALS: tuple[str, ...] = (
    "A.", "L.", "M.", "F.", "G.", "D.", "S.", "R.", "N.", "C.", "E.", "P.", "T.", "V.", "J.", "K.",
)


def _generate_unique_names(rng: np.random.Generator, count: int) -> list[str]:
    candidates: list[str] = []
    for sn in _SURNAMES:
        candidates.append(sn)
    for sn in _SURNAMES:
        for init in _INITIALS[:4]:
            candidates.append(f"{sn} {init}")
    perm = rng.permutation(len(candidates))
    return [candidates[i] for i in perm[:count]]


def generate_demo_dataset(
    output_dir: Path | str = DEMO_DIR,
    seed: int = DEMO_SEED,
) -> dict[str, Path]:
    """Genera i 3 file demo anonimi (`master_listone_demo.parquet`, `rosters_demo.json`, `calendario_demo.csv`)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # 248 giocatori totali: 32 P, 84 D, 80 C, 52 A
    # (200 assegnati alle 8 squadre 3P/8D/8C/6A + 48 svincolati realistici per riparazione)
    role_counts = {"P": 32, "D": 84, "C": 80, "A": 52}
    total_players = sum(role_counts.values())
    names = _generate_unique_names(rng, total_players)

    # Profilo di forza dei 20 club Serie A (attacco/difesa/FIA allenatore)
    club_strength = {
        club: float(rng.normal(0.0, 0.30))
        for club in SERIE_A_CLUBS
    }
    club_fia: dict[tuple[str, str], float] = {}
    for club in SERIE_A_CLUBS:
        base_s = club_strength[club]
        for r in ("P", "D", "C", "A"):
            club_fia[(club, r)] = round(float(np.clip(base_s * 0.45 + rng.normal(0.0, 0.10), -0.32, 0.32)), 4)

    rows: list[dict[str, Any]] = []
    hist_rows: list[dict[str, Any]] = []
    voti_rows: list[dict[str, Any]] = []

    pid = 1001
    name_idx = 0
    for role, cnt in role_counts.items():
        for j in range(cnt):
            nome = names[name_idx]
            name_idx += 1
            club = SERIE_A_CLUBS[(pid + j) % len(SERIE_A_CLUBS)]
            c_str = club_strength[club]

            # Tier di qualità continuo: top player, titolari medi, riserve e qualche PV == 0
            if j < int(cnt * 0.15):
                tier = float(rng.uniform(0.65, 1.05))
                pv = int(rng.integers(9, DEMO_CURRENT_G + 1))
            elif j < int(cnt * 0.65):
                tier = float(rng.uniform(-0.15, 0.60))
                pv = int(rng.integers(6, DEMO_CURRENT_G + 1))
            elif j < int(cnt * 0.88):
                tier = float(rng.uniform(-0.65, 0.10))
                pv = int(rng.integers(2, 10))
            else:
                tier = float(rng.uniform(-0.90, -0.20))
                pv = 0

            minutes = float(pv * int(rng.integers(68, 91))) if pv > 0 else np.nan
            base_mv = {"P": 6.18, "D": 6.02, "C": 6.08, "A": 6.12}[role]
            mv = round(float(np.clip(base_mv + 0.35 * tier + 0.15 * c_str + rng.normal(0.0, 0.14), 5.20, 7.15)), 2) if pv > 0 else 0.0

            amm = int(rng.binomial(max(pv, 0), 0.22 if role in ("D", "C") else 0.11)) if pv > 0 else 0
            # Assicura un numero realistico di diffidati (Amm == 4) per test e Demo Mode
            if role in ("D", "C") and pv >= 10 and (pid % 17 == 0):
                amm = 4
            esp = int(rng.binomial(max(pv, 0), 0.02)) if pv > 0 else 0
            au = 0
            rc_pen = int(rng.binomial(2, 0.35)) if (role in ("A", "C") and tier > 0.45 and pv >= 8 and (pid % 3 == 0)) else 0
            r_plus = int(rng.binomial(rc_pen, 0.80)) if rc_pen > 0 else 0
            r_minus = rc_pen - r_plus

            if role == "P":
                xga_per_90 = float(np.clip(1.28 - 0.35 * tier - 0.25 * c_str + rng.normal(0.0, 0.18), 0.55, 2.20))
                xga = round(xga_per_90 * (minutes / 90.0), 2) if pv > 0 else np.nan
                gs = int(np.clip(round(xga + rng.normal(0.0, 2.2)), 0, 35)) if pv > 0 else 0
                rp = int(rng.binomial(max(pv, 0), 0.05)) if pv > 0 else 0
                gf, ass = 0, 0
                xg, xa = (0.0, 0.0) if pv > 0 else (np.nan, np.nan)
                fm = round(mv + (3.0 * rp - 1.0 * gs - 0.5 * amm - 1.0 * esp) / pv, 2) if pv > 0 else 0.0
            else:
                xg_rate = {"D": 0.08, "C": 0.22, "A": 0.48}[role] * max(0.15, 1.0 + 0.75 * tier + 0.20 * c_str)
                xa_rate = {"D": 0.10, "C": 0.22, "A": 0.18}[role] * max(0.15, 1.0 + 0.65 * tier + 0.15 * c_str)
                xg = round(max(0.0, xg_rate * (minutes / 90.0) + rng.normal(0.0, 0.25)), 2) if pv > 0 else np.nan
                xa = round(max(0.0, xa_rate * (minutes / 90.0) + rng.normal(0.0, 0.20)), 2) if pv > 0 else np.nan
                xga = np.nan
                # Introduce realismo Buy-Low / Sell-High tra gol reali e xG
                gf = int(max(0, round(xg + rng.normal(0.0, 1.4)))) if pv > 0 else 0
                ass = int(max(0, round(xa + rng.normal(0.0, 1.0)))) if pv > 0 else 0
                gs, rp = 0, 0
                fm = round(mv + (3.0 * gf + 1.0 * ass - 0.5 * amm - 1.0 * esp) / pv, 2) if pv > 0 else 0.0

            qta = max(1, int(round({"P": 10, "D": 11, "C": 14, "A": 18}[role] * max(0.25, 1.0 + 0.7 * tier))))
            qti = max(1, int(round(qta + rng.normal(0.0, 2.0))))

            rows.append(
                {
                    "Id": pid,
                    "R": role,
                    "Rm": role,
                    "Nome": nome,
                    "Squadra": club,
                    "Pv": pv,
                    "Mv": mv,
                    "Fm": fm,
                    "Gf": gf,
                    "Gs": gs,
                    "Rp": rp,
                    "Rc": rc_pen,
                    "R+": r_plus,
                    "R-": r_minus,
                    "Ass": ass,
                    "Amm": amm,
                    "Esp": esp,
                    "Au": au,
                    "Qt.A": qta,
                    "Qt.I": qti,
                    "understat_id": f"demo_{pid}" if pv > 0 else None,
                    "understat_name": nome if pv > 0 else None,
                    "team_title": club if pv > 0 else None,
                    "games": float(pv) if pv > 0 else np.nan,
                    "time": minutes,
                    "goals": float(gf) if pv > 0 else np.nan,
                    "assists": float(ass) if pv > 0 else np.nan,
                    "xG": xg,
                    "xA": xa,
                    "npxG": xg,
                    "xGA": xga,
                    "yellow_cards": float(amm) if pv > 0 else np.nan,
                    "red_cards": float(esp) if pv > 0 else np.nan,
                    "advanced_source": "demo_synthetic",
                }
            )

            # Storico sintetico 2024_25 e 2025_26 (80% giocatori hanno storico, 20% esordienti)
            if rng.random() < 0.80:
                for anno, stag in ((2024, "2024_25"), (2025, "2025_26")):
                    h_pv = int(np.clip(round(pv * 2.5 + rng.normal(0, 5)), 0, 38))
                    if h_pv > 0:
                        h_mv = round(float(np.clip(base_mv + 0.30 * tier + rng.normal(0, 0.15), 5.3, 7.0)), 2)
                        h_fm = round(float(np.clip(h_mv + (fm - mv if pv > 0 else 0.2) * 0.7 + rng.normal(0, 0.35), 3.8, 9.2)), 2)
                        hist_rows.append(
                            {
                                "Id": pid,
                                "R": role,
                                "Nome": nome,
                                "Squadra": club,
                                "Pv": h_pv,
                                "Mv": h_mv,
                                "Fm": h_fm,
                                "Rp": int(rng.binomial(1, 0.15)) if role == "P" else 0,
                                "Stagione": stag,
                                "Anno": anno,
                            }
                        )

            # Ultime 5 giornate sintetiche (G09..G13) per Forma, Trend, sigma_FM, sigma_MV
            if pv > 0:
                n_recent = min(5, pv)
                p_sfm = PRIOR_SIGMA_FM[role] * float(rng.uniform(0.70, 1.30))
                p_smv = PRIOR_SIGMA_MV[role] * float(rng.uniform(0.75, 1.25))
                recent_gs = sorted(rng.choice(range(DEMO_CURRENT_G - 4, DEMO_CURRENT_G + 1), size=n_recent, replace=False))
                for g_num in recent_gs:
                    v_mv = round(float(np.clip(mv + rng.normal(0.0, p_smv), 4.0, 8.0)) * 2.0) / 2.0
                    v_fv = round(float(np.clip(fm + rng.normal(0.0, p_sfm), 2.5, 14.0)) * 2.0) / 2.0
                    voti_rows.append(
                        {
                            "G": int(g_num),
                            "Id": pid,
                            "R": role,
                            "Nome": nome,
                            "Squadra": club,
                            "Voto": v_mv,
                            "Fantavoto": v_fv,
                            "ha_voto": True,
                        }
                    )

            pid += 1

    listone_df = pd.DataFrame(rows)
    storico_df = pd.DataFrame(hist_rows)
    voti_df = pd.DataFrame(voti_rows)

    master_df, _ = compute_all_metrics(
        listone_df=listone_df,
        storico_df=storico_df,
        voti_giornate_df=voti_df,
        current_g=DEMO_CURRENT_G,
        budget_asta=500,
        num_squadre=len(DEMO_FANTASY_TEAMS),
        coaches_map_path=out_dir / "_nonexistent_coaches.csv",
        pma_path=out_dir / "_nonexistent_pma.csv",
        infortuni_path=None,
        rigoristi_path=None,
        lineup_signals_path=None,
    )

    # Applica FIA sintetico per club/ruolo e ricalcola leggermente xMV/xFM coerenti
    master_df["FIA"] = [
        club_fia.get((str(sq), str(r)), 0.0)
        for sq, r in zip(master_df["Squadra"], master_df["R"])
    ]
    master_df["advanced_source"] = "demo_synthetic"

    # 2. Costruisce 8 rose fittizie bilanciate (snake draft su 3P, 8D, 8C, 6A = 25 giocatori)
    quotas = {"P": 3, "D": 8, "C": 8, "A": 6}
    rose: dict[str, list[dict[str, Any]]] = {team: [] for team in DEMO_FANTASY_TEAMS}

    for role in ("P", "D", "C", "A"):
        role_pool = (
            master_df[master_df["R"] == role]
            .sort_values(by=["Overall", "xFM"], ascending=[False, False])
            .reset_index(drop=True)
        )
        needed = quotas[role] * len(DEMO_FANTASY_TEAMS)
        # Lascia alcuni buoni giocatori liberi per rendere interessante l'Asta di Riparazione
        selected_indices: list[int] = []
        skip_set = {4, 11} if len(role_pool) > needed + 3 else set()
        for idx in range(len(role_pool)):
            if idx in skip_set:
                continue
            selected_indices.append(idx)
            if len(selected_indices) == needed:
                break

        drafted = role_pool.iloc[selected_indices].reset_index(drop=True)
        for round_idx in range(quotas[role]):
            order = list(range(len(DEMO_FANTASY_TEAMS)))
            if round_idx % 2 == 1:
                order.reverse()
            for slot_pos, team_idx in enumerate(order):
                row = drafted.iloc[round_idx * len(DEMO_FANTASY_TEAMS) + slot_pos]
                team_name = DEMO_FANTASY_TEAMS[team_idx]
                base_cost = max(1, int(round(float(row["PCA Classic"]) * rng.uniform(0.85, 1.15))))
                rose[team_name].append(
                    {
                        "nome": str(row["Nome"]),
                        "costo": base_cost,
                        "id_fantacalcio": int(row["Id"]),
                        "ruolo": role,
                        "squadra_serie_a": str(row["Squadra"]),
                    }
                )

    roster_payload: dict[str, Any] = {
        "nome_lega": "Demo League (Synthetic)",
        "budget_asta": 500,
        "modificatore_difesa": True,
        "squadra_utente": DEMO_FANTASY_TEAMS[0],
        "rose": rose,
    }
    rosters_path = out_dir / "rosters_demo.json"
    rosters_path.write_text(json.dumps(roster_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # 3. Genera 10 partite calendario G+1 (Giornata 14) con lambda_casa e lambda_trasferta
    clubs_perm = list(SERIE_A_CLUBS)
    rng.shuffle(clubs_perm)
    kickoffs = [
        "2026-12-04 20:45",
        "2026-12-05 15:00",
        "2026-12-05 18:00",
        "2026-12-05 20:45",
        "2026-12-06 12:30",
        "2026-12-06 15:00",
        "2026-12-06 18:00",
        "2026-12-06 20:45",
        "2026-12-07 18:30",
        "2026-12-07 20:45",
    ]
    cal_rows: list[dict[str, Any]] = []
    for i in range(10):
        home = clubs_perm[2 * i]
        away = clubs_perm[2 * i + 1]
        lam_h = float(np.clip(1.30 * (1.0 + 0.45 * (club_strength[home] - club_strength[away])) * 1.10, 0.65, 2.65))
        lam_a = float(np.clip(1.30 * (1.0 + 0.45 * (club_strength[away] - club_strength[home])) * 0.90, 0.55, 2.35))
        cal_rows.append(
            {
                "Giornata": DEMO_CURRENT_G + 1,
                "Casa": home,
                "Trasferta": away,
                "Data_Ora": kickoffs[i],
                "lambda_casa": round(lam_h, 3),
                "lambda_trasferta": round(lam_a, 3),
                "quota_1": np.nan,
                "quota_X": np.nan,
                "quota_2": np.nan,
                "quota_over25": np.nan,
                "fonte": "demo",
            }
        )

    cal_df = pd.DataFrame(cal_rows, columns=list(CALENDARIO_QUOTE_COLS))
    cal_path = out_dir / "calendario_demo.csv"
    cal_df.to_csv(cal_path, index=False)

    # 4. Genera infermeria sintetica realistica (~12 giocatori, di cui 3 in Alpha FC e 2+ lungodegenti)
    alpha_players = rose[DEMO_FANTASY_TEAMS[0]]
    other_rostered: list[dict[str, Any]] = []
    for tm in DEMO_FANTASY_TEAMS[1:]:
        other_rostered.extend(rose[tm])
    rostered_names_set = {p["nome"] for tm_list in rose.values() for p in tm_list}
    fa_df = master_df[~master_df["Nome"].isin(rostered_names_set)].reset_index(drop=True)

    # Scegli 3 giocatori di Alpha FC (1 difensore squalificato, 1 centrocampista in dubbio, 1 riserva lungodegente)
    alpha_d = [p for p in alpha_players if p["ruolo"] == "D"]
    alpha_c = [p for p in alpha_players if p["ruolo"] == "C"]
    alpha_a = [p for p in alpha_players if p["ruolo"] == "A"]

    demo_inj_rows: list[dict[str, Any]] = []
    used_inj_names: set[str] = set()

    def _add_inj(nome: str, squadra: str, stato: str, stop_g: int, rientro: str, motivo: str, fonte: str = "demo") -> None:
        if nome in used_inj_names:
            return
        used_inj_names.add(nome)
        demo_inj_rows.append(
            {
                "Nome": nome,
                "Squadra": squadra,
                "stato_infermeria": stato,
                "giornate_stop": stop_g,
                "rientro_stimato": rientro,
                "motivo": motivo,
                "fonte": fonte,
            }
        )

    if alpha_d:
        p = alpha_d[min(2, len(alpha_d) - 1)]
        _add_inj(p["nome"], p["squadra_serie_a"], "Squalificato", 1, "G15", "Diffida (5ª ammonizione)")
    if alpha_c:
        p = alpha_c[min(2, len(alpha_c) - 1)]
        _add_inj(p["nome"], p["squadra_serie_a"], "In dubbio", 0, "Da valutare", "Affaticamento muscolare")
    if alpha_a:
        p = alpha_a[-1]
        _add_inj(p["nome"], p["squadra_serie_a"], "Lungo stop", 9, "2027-02-15", "Lesione bicipite femorale")

    other_specs = [
        ("Stagione finita", 25, "Fine stagione", "Rottura legamento crociato"),
        ("Lungo stop", 7, "2027-01-25", "Distorsione caviglia"),
        ("Infortunio breve", 2, "2026-12-18", "Distrazione adduttore"),
        ("Infortunio breve", 3, "2026-12-22", "Lesione polpaccio"),
        ("Squalificato", 1, "G15", "Espulsione diretta"),
        ("In dubbio", 0, "In gruppo", "Contusione ginocchio"),
    ]
    for idx_sp, (stato, stop_g, rientro, motivo) in enumerate(other_specs):
        cand = other_rostered[(idx_sp * 19 + 3) % len(other_rostered)]
        _add_inj(cand["nome"], cand["squadra_serie_a"], stato, stop_g, rientro, motivo)

    fa_specs = [
        ("Lungo stop", 8, "2027-02-05", "Frattura metatarso"),
        ("Infortunio breve", 2, "2026-12-16", "Affaticamento flessore"),
        ("In dubbio", 0, "Da valutare", "Sindrome influenzale"),
    ]
    for idx_fa, (stato, stop_g, rientro, motivo) in enumerate(fa_specs):
        if idx_fa < len(fa_df):
            fa_row = fa_df.iloc[idx_fa]
            _add_inj(str(fa_row["Nome"]), str(fa_row["Squadra"]), stato, stop_g, rientro, motivo)

    infortuni_df = pd.DataFrame(demo_inj_rows, columns=list(INFORTUNI_COLS))
    infortuni_path = out_dir / "infortuni_demo.csv"
    infortuni_df.to_csv(infortuni_path, index=False)

    # 5. Genera rigoristi_demo.csv (20 squadre)
    rigoristi_df = infer_penalty_takers(master_df)
    rigoristi_df["fonte"] = "demo"
    rigoristi_path = out_dir / "rigoristi_demo.csv"
    rigoristi_df.to_csv(rigoristi_path, index=False)

    # Applica lo sconto infermeria e salva il parquet demo aggiornato
    master_df = recompute_metrics_after_injury_update(
        master_df=master_df,
        injuries_df=infortuni_df,
        current_g=DEMO_CURRENT_G,
        budget_asta=500,
        num_squadre=len(DEMO_FANTASY_TEAMS),
    )
    parquet_path = out_dir / "master_listone_demo.parquet"
    master_df.to_parquet(parquet_path, index=False)

    # 6. Genera listone_changelog_demo.csv (9 righe realistiche su tutti i 4 tipi di variazione)
    top_d = master_df[master_df["R"] == "D"].head(3).reset_index(drop=True)
    top_c = master_df[master_df["R"] == "C"].head(3).reset_index(drop=True)
    top_a = master_df[master_df["R"] == "A"].head(3).reset_index(drop=True)
    fa_sample = fa_df.head(2).reset_index(drop=True)

    demo_changelog_rows: list[dict[str, Any]] = []
    if len(top_a) >= 2:
        p0, p1 = top_a.iloc[0], top_a.iloc[1]
        demo_changelog_rows.append(
            {
                "data": "2026-12-01",
                "giornata": DEMO_CURRENT_G,
                "tipo_variazione": CHANGE_PRICE_UP,
                "Giocatore": str(p0["Nome"]),
                "Ruolo": "A",
                "Squadra": str(p0["Squadra"]),
                "dettaglio": f"Qt.A {max(1, int(p0['Qt.A']) - 2)} → {int(p0['Qt.A'])} (PCA {max(1.0, float(p0['PCA Classic']) - 4.5):.1f} → {float(p0['PCA Classic']):.1f})",
                "delta_num": 2.0,
            }
        )
        demo_changelog_rows.append(
            {
                "data": "2026-12-01",
                "giornata": DEMO_CURRENT_G,
                "tipo_variazione": CHANGE_PRICE_DOWN,
                "Giocatore": str(p1["Nome"]),
                "Ruolo": "A",
                "Squadra": str(p1["Squadra"]),
                "dettaglio": f"Qt.A {int(p1['Qt.A']) + 2} → {int(p1['Qt.A'])} (PCA {float(p1['PCA Classic']) + 3.8:.1f} → {float(p1['PCA Classic']):.1f})",
                "delta_num": -2.0,
            }
        )
    if len(top_c) >= 2:
        c0, c1 = top_c.iloc[0], top_c.iloc[1]
        demo_changelog_rows.append(
            {
                "data": "2026-12-01",
                "giornata": DEMO_CURRENT_G,
                "tipo_variazione": CHANGE_PRICE_UP,
                "Giocatore": str(c0["Nome"]),
                "Ruolo": "C",
                "Squadra": str(c0["Squadra"]),
                "dettaglio": f"Qt.A {max(1, int(c0['Qt.A']) - 1)} → {int(c0['Qt.A'])}",
                "delta_num": 1.0,
            }
        )
        demo_changelog_rows.append(
            {
                "data": "2026-11-24",
                "giornata": DEMO_CURRENT_G - 1,
                "tipo_variazione": CHANGE_TEAM,
                "Giocatore": str(c1["Nome"]),
                "Ruolo": "C",
                "Squadra": str(c1["Squadra"]),
                "dettaglio": f"Trasferito: Udinese → {c1['Squadra']}",
                "delta_num": 0.0,
            }
        )
    if len(top_d) >= 2:
        d0, d1 = top_d.iloc[0], top_d.iloc[1]
        demo_changelog_rows.append(
            {
                "data": "2026-12-01",
                "giornata": DEMO_CURRENT_G,
                "tipo_variazione": CHANGE_PRICE_UP,
                "Giocatore": str(d0["Nome"]),
                "Ruolo": "D",
                "Squadra": str(d0["Squadra"]),
                "dettaglio": f"Qt.A {max(1, int(d0['Qt.A']) - 1)} → {int(d0['Qt.A'])}",
                "delta_num": 1.0,
            }
        )
        demo_changelog_rows.append(
            {
                "data": "2026-11-24",
                "giornata": DEMO_CURRENT_G - 1,
                "tipo_variazione": CHANGE_PRICE_DOWN,
                "Giocatore": str(d1["Nome"]),
                "Ruolo": "D",
                "Squadra": str(d1["Squadra"]),
                "dettaglio": f"Qt.A {int(d1['Qt.A']) + 1} → {int(d1['Qt.A'])}",
                "delta_num": -1.0,
            }
        )
    if len(fa_sample) >= 2:
        f0, f1 = fa_sample.iloc[0], fa_sample.iloc[1]
        demo_changelog_rows.append(
            {
                "data": "2026-12-01",
                "giornata": DEMO_CURRENT_G,
                "tipo_variazione": CHANGE_NEW,
                "Giocatore": str(f0["Nome"]),
                "Ruolo": str(f0["R"]),
                "Squadra": str(f0["Squadra"]),
                "dettaglio": f"Nuovo in listone (Qt.A {int(f0['Qt.A'])} · PCA {float(f0['PCA Classic']):.1f})",
                "delta_num": round(float(f0["PCA Classic"]), 2),
            }
        )
        demo_changelog_rows.append(
            {
                "data": "2026-11-24",
                "giornata": DEMO_CURRENT_G - 1,
                "tipo_variazione": CHANGE_TEAM,
                "Giocatore": str(f1["Nome"]),
                "Ruolo": str(f1["R"]),
                "Squadra": str(f1["Squadra"]),
                "dettaglio": f"Trasferito: Genoa → {f1['Squadra']}",
                "delta_num": 0.0,
            }
        )
    demo_changelog_rows.append(
        {
            "data": "2026-11-24",
            "giornata": DEMO_CURRENT_G - 1,
            "tipo_variazione": CHANGE_EXIT,
            "Giocatore": "Galli P.",
            "Ruolo": "A",
            "Squadra": "Monza",
            "dettaglio": "Uscito dal listone (cessione estero, ex PCA 8.5)",
            "delta_num": -8.5,
        }
    )

    changelog_df = pd.DataFrame(demo_changelog_rows, columns=list(CHANGELOG_COLS))
    changelog_path = out_dir / "listone_changelog_demo.csv"
    changelog_df.to_csv(changelog_path, index=False)

    return {
        "parquet": parquet_path,
        "rosters": rosters_path,
        "calendario": cal_path,
        "infortuni": infortuni_path,
        "rigoristi": rigoristi_path,
        "changelog": changelog_path,
    }


def main() -> int:
    paths = generate_demo_dataset()
    total_kb = sum(p.stat().st_size for p in paths.values()) / 1024.0
    print(f"[OK] Dataset demo anonimo generato in {DEMO_DIR} ({total_kb:.1f} KB totali):")
    for key, p in paths.items():
        print(f"  - {key:10s}: {p.name} ({p.stat().st_size / 1024.0:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
