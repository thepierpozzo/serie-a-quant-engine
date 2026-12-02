"""Log automatico variazioni listone e analisi trend stagionale giocatore (Classic)."""

from __future__ import annotations

import datetime as dt
import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from engine.ingestion import DATA_PROCESSED_DIR
from engine.metrics import PRIOR_SIGMA_FM, PRIOR_SIGMA_MV, ROLE_ORDER

DEFAULT_CHANGELOG_PATH: Path = DATA_PROCESSED_DIR / "listone_changelog.csv"

CHANGELOG_COLS: tuple[str, ...] = (
    "data",
    "giornata",
    "tipo_variazione",
    "Giocatore",
    "Ruolo",
    "Squadra",
    "dettaglio",
    "delta_num",
)

CHANGE_NEW: str = "🆕 Nuovo Arrivo"
CHANGE_EXIT: str = "🚪 Uscita / Cessione"
CHANGE_PRICE_UP: str = "📈 Cambio Quotazione"
CHANGE_PRICE_DOWN: str = "📉 Cambio Quotazione"
CHANGE_TEAM: str = "🔄 Cambio Squadra"

ROLE_PLURAL_LABELS: dict[str, str] = {
    "P": "Portieri",
    "D": "Difensori",
    "C": "Centrocampisti",
    "A": "Attaccanti",
}


def _safe_float(val: Any, default: float = float("nan")) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return default
    try:
        out = float(val)
        return out if np.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def _find_qta_col(df: pd.DataFrame) -> str | None:
    for cand in ("Qt.A", "QtA", "Qt. A", "Quotazione Attuale"):
        if cand in df.columns:
            return cand
    return None


def _index_listone(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Indicizza un listone per chiave stabile (`id:<Id>` se presente, altrimenti `nm:<nome_lower>`)."""
    if df.empty or "Nome" not in df.columns:
        return {}
    has_id = "Id" in df.columns
    out: dict[str, dict[str, Any]] = {}
    for rec in df.to_dict(orient="records"):
        nm = str(rec.get("Nome", "")).strip()
        if not nm:
            continue
        raw_id = rec.get("Id") if has_id else None
        id_val = _safe_float(raw_id, float("nan"))
        key = f"id:{int(round(id_val))}" if np.isfinite(id_val) and int(round(id_val)) > 0 else f"nm:{nm.lower()}"
        out[key] = rec
    return out


def compute_listone_changelog(
    old_df: pd.DataFrame | None,
    new_df: pd.DataFrame,
    giornata: int,
    event_date: str | None = None,
    min_qta_delta: float = 1.0,
    min_pca_delta: float = 1.5,
) -> pd.DataFrame:
    """Confronta `old_df` e `new_df` generando le variazioni strutturate del listone.

    Tipi tracciati:
      - `🆕 Nuovo Arrivo` (in `new_df`, assente in `old_df`)
      - `🚪 Uscita / Cessione` (in `old_df`, assente in `new_df`)
      - `🔄 Cambio Squadra` (stesso giocatore, club diverso)
      - `📈 Cambio Quotazione` / `📉 Cambio Quotazione` (`|ΔQt.A| >= 1` oppure `|ΔPCA Classic| >= 1.5`)
    """
    if old_df is None or old_df.empty or new_df.empty:
        return pd.DataFrame(columns=list(CHANGELOG_COLS))

    date_str = event_date or dt.date.today().isoformat()
    g_int = int(giornata)

    old_map = _index_listone(old_df)
    new_map = _index_listone(new_df)
    old_qta_col = _find_qta_col(old_df)
    new_qta_col = _find_qta_col(new_df)
    has_qta = old_qta_col is not None and new_qta_col is not None
    has_pca = "PCA Classic" in old_df.columns and "PCA Classic" in new_df.columns

    rows: list[dict[str, Any]] = []

    # 1. Nuovi arrivi
    for key, nrec in new_map.items():
        if key in old_map:
            continue
        pca_n = _safe_float(nrec.get("PCA Classic"), 0.0)
        qta_n = _safe_float(nrec.get(new_qta_col), float("nan")) if new_qta_col else float("nan")
        detail = (
            f"Nuovo in listone (Qt.A {qta_n:.0f} · PCA {pca_n:.1f})"
            if np.isfinite(qta_n)
            else f"Nuovo in listone (PCA {pca_n:.1f})"
        )
        rows.append(
            {
                "data": date_str,
                "giornata": g_int,
                "tipo_variazione": CHANGE_NEW,
                "Giocatore": str(nrec.get("Nome", "")).strip(),
                "Ruolo": str(nrec.get("R", "")).strip().upper(),
                "Squadra": str(nrec.get("Squadra", "")).strip(),
                "dettaglio": detail,
                "delta_num": round(pca_n, 2),
            }
        )

    # 2. Uscite / cessioni
    for key, orec in old_map.items():
        if key in new_map:
            continue
        pca_o = _safe_float(orec.get("PCA Classic"), 0.0)
        rows.append(
            {
                "data": date_str,
                "giornata": g_int,
                "tipo_variazione": CHANGE_EXIT,
                "Giocatore": str(orec.get("Nome", "")).strip(),
                "Ruolo": str(orec.get("R", "")).strip().upper(),
                "Squadra": str(orec.get("Squadra", "")).strip(),
                "dettaglio": f"Uscito dal listone (ex PCA {pca_o:.1f})",
                "delta_num": round(-pca_o, 2),
            }
        )

    # 3. Cambi squadra e cambi quotazione / PCA
    for key, nrec in new_map.items():
        orec = old_map.get(key)
        if orec is None:
            continue
        nm = str(nrec.get("Nome", "")).strip()
        role = str(nrec.get("R", "")).strip().upper()
        sq_old = str(orec.get("Squadra", "")).strip()
        sq_new = str(nrec.get("Squadra", "")).strip()

        if sq_old and sq_new and sq_old.lower() != sq_new.lower():
            rows.append(
                {
                    "data": date_str,
                    "giornata": g_int,
                    "tipo_variazione": CHANGE_TEAM,
                    "Giocatore": nm,
                    "Ruolo": role,
                    "Squadra": sq_new,
                    "dettaglio": f"Trasferito: {sq_old} → {sq_new}",
                    "delta_num": 0.0,
                }
            )

        qta_changed = False
        if has_qta and old_qta_col and new_qta_col:
            q_old = _safe_float(orec.get(old_qta_col), float("nan"))
            q_new = _safe_float(nrec.get(new_qta_col), float("nan"))
            if np.isfinite(q_old) and np.isfinite(q_new):
                dq = q_new - q_old
                if abs(dq) >= float(min_qta_delta):
                    qta_changed = True
                    pca_bit = ""
                    if has_pca:
                        p_o = _safe_float(orec.get("PCA Classic"), float("nan"))
                        p_n = _safe_float(nrec.get("PCA Classic"), float("nan"))
                        if np.isfinite(p_o) and np.isfinite(p_n) and abs(p_n - p_o) >= 0.5:
                            pca_bit = f" (PCA {p_o:.1f} → {p_n:.1f})"
                    rows.append(
                        {
                            "data": date_str,
                            "giornata": g_int,
                            "tipo_variazione": CHANGE_PRICE_UP if dq > 0 else CHANGE_PRICE_DOWN,
                            "Giocatore": nm,
                            "Ruolo": role,
                            "Squadra": sq_new,
                            "dettaglio": f"Qt.A {q_old:.0f} → {q_new:.0f}{pca_bit}",
                            "delta_num": round(dq, 2),
                        }
                    )

        if not qta_changed and has_pca:
            p_old = _safe_float(orec.get("PCA Classic"), float("nan"))
            p_new = _safe_float(nrec.get("PCA Classic"), float("nan"))
            if np.isfinite(p_old) and np.isfinite(p_new):
                dp = p_new - p_old
                if abs(dp) >= float(min_pca_delta):
                    rows.append(
                        {
                            "data": date_str,
                            "giornata": g_int,
                            "tipo_variazione": CHANGE_PRICE_UP if dp > 0 else CHANGE_PRICE_DOWN,
                            "Giocatore": nm,
                            "Ruolo": role,
                            "Squadra": sq_new,
                            "dettaglio": f"PCA {p_old:.1f} → {p_new:.1f} cr",
                            "delta_num": round(dp, 2),
                        }
                    )

    if not rows:
        return pd.DataFrame(columns=list(CHANGELOG_COLS))

    out = pd.DataFrame(rows, columns=list(CHANGELOG_COLS))
    out["_abs_d"] = out["delta_num"].abs()
    out = out.sort_values(by=["tipo_variazione", "_abs_d", "Giocatore"], ascending=[True, False, True])
    return out.drop(columns=["_abs_d"]).reset_index(drop=True)


def load_listone_changelog(path: Path | str = DEFAULT_CHANGELOG_PATH) -> pd.DataFrame:
    """Carica il log variazioni listone CSV (restituisce DataFrame vuoto con schema se assente)."""
    file_path = Path(path)
    if not file_path.exists():
        return pd.DataFrame(columns=list(CHANGELOG_COLS))
    try:
        df = pd.read_csv(file_path)
    except Exception:
        return pd.DataFrame(columns=list(CHANGELOG_COLS))
    if df.empty:
        return pd.DataFrame(columns=list(CHANGELOG_COLS))
    for col in CHANGELOG_COLS:
        if col not in df.columns:
            df[col] = 0.0 if col in ("giornata", "delta_num") else ""
    df["giornata"] = pd.to_numeric(df["giornata"], errors="coerce").fillna(0).astype(int)
    df["delta_num"] = pd.to_numeric(df["delta_num"], errors="coerce").fillna(0.0).astype(float)
    return df[list(CHANGELOG_COLS)].reset_index(drop=True)


def append_listone_changelog(
    new_entries_df: pd.DataFrame,
    path: Path | str = DEFAULT_CHANGELOG_PATH,
) -> pd.DataFrame:
    """Appende le nuove variazioni al CSV deduplicando su `(data, giornata, tipo_variazione, Giocatore, dettaglio)`."""
    file_path = Path(path)
    existing = load_listone_changelog(file_path)
    if new_entries_df is None or new_entries_df.empty:
        return existing

    combined = pd.concat([existing, new_entries_df[list(CHANGELOG_COLS)]], ignore_index=True)
    combined = combined.drop_duplicates(
        subset=["data", "giornata", "tipo_variazione", "Giocatore", "dettaglio"],
        keep="last",
    )
    combined = combined.sort_values(
        by=["data", "giornata", "tipo_variazione", "Giocatore"],
        ascending=[False, False, True, True],
    ).reset_index(drop=True)

    file_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(file_path, index=False)
    return combined


def compute_player_role_rank(
    master_df: pd.DataFrame,
    player_name: str,
) -> tuple[int, int, str]:
    """Restituisce `(posizione_1based, totale_nel_ruolo, etichetta_ruolo_plurale)` per un giocatore."""
    if master_df.empty or "Nome" not in master_df.columns or "R" not in master_df.columns:
        return 0, 0, ""

    target_l = str(player_name).strip().lower()
    matches = master_df[master_df["Nome"].astype(str).str.strip().str.lower() == target_l]
    if matches.empty:
        return 0, 0, ""

    role = str(matches.iloc[0]["R"]).strip().upper()
    role_df = (
        master_df[master_df["R"].astype(str).str.strip().str.upper() == role]
        .sort_values(by=["Overall", "xFM"], ascending=[False, False])
        .reset_index(drop=True)
    )
    pos_idx = role_df.index[role_df["Nome"].astype(str).str.strip().str.lower() == target_l]
    rank = int(pos_idx[0]) + 1 if len(pos_idx) > 0 else 0
    return rank, int(len(role_df)), ROLE_PLURAL_LABELS.get(role, role)


def get_player_matchday_trend(
    player_row: Mapping[str, Any] | pd.Series,
    voti_giornate_df: pd.DataFrame | None = None,
    current_g: int = 13,
) -> tuple[pd.DataFrame, bool]:
    """Restituisce `(DataFrame[G, Voto, Fantavoto], is_real_data)` per il grafico trend stagionale.

    Usa i voti reali di `voti_giornate/` se disponibili per il giocatore; in caso contrario
    (es. Demo Mode) genera una curva sintetica deterministica coerente con `MV`, `FM`, `Trend` e `sigma`.
    """
    rec: Mapping[str, Any] = player_row.to_dict() if isinstance(player_row, pd.Series) else player_row
    nome = str(rec.get("Nome", "")).strip()
    role = str(rec.get("R", "C")).strip().upper()
    pid = _safe_float(rec.get("Id"), float("nan"))

    if voti_giornate_df is not None and not voti_giornate_df.empty:
        vdf = voti_giornate_df
        sub = pd.DataFrame()
        if np.isfinite(pid) and "Id" in vdf.columns:
            sub = vdf[pd.to_numeric(vdf["Id"], errors="coerce") == int(round(pid))]
        if sub.empty and "Nome" in vdf.columns and nome:
            sub = vdf[vdf["Nome"].astype(str).str.strip().str.lower() == nome.lower()]
        if not sub.empty:
            if "ha_voto" in sub.columns:
                sub = sub[sub["ha_voto"].astype(bool)]
            sub = sub.dropna(subset=["Voto", "Fantavoto"]).sort_values("G")
            if not sub.empty:
                out = pd.DataFrame(
                    {
                        "G": pd.to_numeric(sub["G"], errors="coerce").astype(int),
                        "Voto": pd.to_numeric(sub["Voto"], errors="coerce").round(2),
                        "Fantavoto": pd.to_numeric(sub["Fantavoto"], errors="coerce").round(2),
                    }
                ).reset_index(drop=True)
                return out, True

    # Fallback deterministico sintetico (Demo Mode o assenza voti_giornate locali)
    pv = int(round(_safe_float(rec.get("PV", rec.get("Pv", 0)), 0.0)))
    if pv <= 0:
        return pd.DataFrame(columns=["G", "Voto", "Fantavoto"]), False

    mv = _safe_float(rec.get("MV", rec.get("Mv", 6.0)), 6.0)
    fm = _safe_float(rec.get("FM", rec.get("Fm", mv)), mv)
    trend = _safe_float(rec.get("Trend", 0.0), 0.0)
    s_mv = _safe_float(rec.get("sigma_MV"), PRIOR_SIGMA_MV.get(role, 0.50))
    s_fm = _safe_float(rec.get("sigma_FM"), PRIOR_SIGMA_FM.get(role, 1.20))

    n_pts = min(max(pv, 1), min(int(max(current_g, 1)), 8))
    start_g = max(1, int(current_g) - n_pts + 1)
    gs = list(range(start_g, start_g + n_pts))

    seed_bytes = hashlib.sha256(f"{nome}|{role}|{int(round(pid)) if np.isfinite(pid) else 0}".encode("utf-8")).digest()
    seed_int = int.from_bytes(seed_bytes[:4], "big")
    rng = np.random.default_rng(seed_int)

    slopes = np.linspace(-0.5, 0.5, n_pts) if n_pts > 1 else np.array([0.0])
    v_noise = rng.normal(0.0, max(0.25, s_mv * 0.75), size=n_pts)
    f_noise = rng.normal(0.0, max(0.45, s_fm * 0.70), size=n_pts)

    voti = np.round(np.clip(mv + v_noise + 0.15 * trend * slopes, 4.5, 8.0) * 2.0) / 2.0
    fantavoti = np.round(np.clip(fm + f_noise + 0.50 * trend * slopes, 3.0, 14.5) * 2.0) / 2.0

    # Riallinea la media campionaria verso MV/FM reali per coerenza visiva
    if n_pts >= 2:
        voti = np.round(np.clip(voti + (mv - float(np.mean(voti))) * 0.65, 4.5, 8.0) * 2.0) / 2.0
        fantavoti = np.round(np.clip(fantavoti + (fm - float(np.mean(fantavoti))) * 0.65, 3.0, 14.5) * 2.0) / 2.0

    return pd.DataFrame({"G": gs, "Voto": voti, "Fantavoto": fantavoti}), False
