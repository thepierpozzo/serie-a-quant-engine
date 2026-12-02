# Specifica Matematica — Metriche Listone

## 1. Costanti Fantacalcio Classic
- Bonus/Malus standard: Gol (+3), Assist (+1), Rigore segnato (+3), Rigore parato (+3), Rigore sbagliato (-3), Gol subito portiere (-1), Ammonizione (-0.5), Espulsione (-1), Autogol (-2).
- Giornate totali campionato: `N_TOT = 38`. Sia `G` la giornata corrente giocata.

## 2. Metriche Base e Storiche
- `MV`, `FM`, `PV`: Media Voto, FantaMedia e Partite a Voto della stagione corrente (da `listone_corrente.xlsx`).
- `hMV`, `hFM`: media ponderata sui `PV` delle stagioni precedenti presenti in `data/raw/storico_serie_a/` con peso decrescente (anno -1: 0.50, anno -2: 0.30, anno -3: 0.20). Per esordienti senza storico: prior uguale alla media del ruolo nel listone.

## 3. Forma e Trend (da `data/raw/voti_giornate/`)
- `Forma`: media mobile esponenziale (EMA, alpha = 0.35) dei Fantavoti delle ultime 5 partite a voto del giocatore (normalizzata su scala 0–100 intra-ruolo, salvando anche `Forma_grezza`).
- `Trend`: `FM_ultime_5 - FM_stagionale`. Positivo = in crescita, negativo = in calo. Se `PV < 3`, `Trend = 0.0`.

## 4. FIA — Impatto Allenatore (da `coaches_map.csv` + storico)
- Per ogni coppia `(allenatore, ruolo)`: scarto medio tra la `FM` dei giocatori di quel ruolo allenati dal tecnico nelle ultime stagioni e la media di campionato di quel ruolo, con shrinkage `n / (n + 60)`.
- Se `coaches_map.csv` non è presente, impostare `FIA = 0.0` senza errori.

## 5. xMV, xFM, xPV e Under/Over (Shrinkage Bayesiano)
- Peso stagionale dinamico: `w_s = PV / (PV + 10)`.
- `xMV = w_s * MV + (1 - w_s) * hMV + 0.25 * FIA`.
- Bonus attesi per 90 minuti (da Understat `xG`, `xA`, `npxG`):
  - Giocatori di movimento (`D`, `C`, `A`): `xBonus90 = 3 * xG90 + 1 * xA90 - 0.5 * amm_90 - 1.0 * esp_90`
  - Portieri (`P`): `xBonus90 = -1 * xGA90 + bonus_rigori_storico`
  - `FM_expected_current = MV + xBonus90 * (minuti_medi / 90)`
- `xFM = w_s * FM_expected_current + (1 - w_s) * (hFM + 0.5 * FIA)`.
- `Under/Over = FM - xFM` (negativo = sfortunato / buy-low; positivo = overperforming / sell-high).
- `xPV = PV + (38 - G) * prob_presenza_attesa` (combinando `PV / max(G, 1)` e storico presenze).

## 6. Indice Algo Classico (Overall Dinamico 0–100)
- Calcolato separatamente per ruolo (`P`, `D`, `C`, `A`) tramite z-score intra-ruolo, mappato su scala `40–99`.
- Pesi dinamici con `t = G / 38`:
  - `w_xfm = 0.35 + 0.10 * t`
  - `w_fm  = 0.10 + 0.15 * t`
  - `w_hfm = 0.25 * (1 - t)`
  - `w_xpv = 0.15`
  - `w_forma = 0.05 + 0.10 * t`
  - `w_fia = 0.10 * (1 - t)`
- Ordinamento di default per `Overall` decrescente all'interno di ogni ruolo.

## 7. PCA Classic e PMA Classic
- `PMA Classic`: letto da `data/raw/aste_pma.csv` (`NaN` se assente).
- `PCA Classic`: distribuzione del budget configurabile (default 500 crediti) tramite VOR (Value Over Replacement) per ruolo con curva non lineare `VOR^1.35`.
