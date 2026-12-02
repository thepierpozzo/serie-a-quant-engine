# Schema Dati Reali — Serie A Quant Engine

Documentazione della struttura reale dei file presenti in `data/raw/`, verificata tramite ispezione diretta con `openpyxl` / `pandas`.

---

## 1. Listone Corrente (`data/raw/listone_corrente.xlsx`)

- **Origine**: Export statistiche Fantacalcio.it (Stagione 2026/27).
- **Fogli presenti**: `Tutti`, `Portieri`, `Difensori`, `Centrocampisti`, `Attaccanti`.
  - Il foglio `Tutti` contiene tutti i giocatori (somma esatta dei 4 fogli per ruolo: 77 P + 217 D + 206 C + 106 A = **606 giocatori**, 20 squadre di Serie A, 127 giocatori con `Pv == 0`).
- **Struttura righe (foglio `Tutti`)**:
  - **Riga 1** (indice 0): Titolo (`Statistiche Fantacalcio Stagione 2026 27`).
  - **Riga 2** (indice 1, `header=1`): Intestazioni reali delle colonne.
  - **Righe 3–608**: Dati dei calciatori (nessuna riga di totale in coda).
- **Colonne esatte (18 colonne)**:
  | Colonna | Tipo | Significato |
  |---|---|---|
  | `Id` | `int` | Codice univoco Fantacalcio.it (stabile tra stagioni) |
  | `R` | `str` | Ruolo Classic (`P`, `D`, `C`, `A`) |
  | `Rm` | `str` | Ruolo Mantra (es. `Por`, `Dc`, `E;W`, `T;A`) — non usato in modalità Classic |
  | `Nome` | `str` | Nome breve Fantacalcio.it (es. `Martinez L.`, `Paz N.`) |
  | `Squadra` | `str` | Squadra di Serie A corrente |
  | `Pv` | `int` | Partite a voto |
  | `Mv` | `float` | Media voto |
  | `Fm` | `float` | FantaMedia |
  | `Gf` | `int` | Gol fatti totali (include i rigori segnati `R+`) |
  | `Gs` | `int` | Gol subiti (portieri) |
  | `Rp` | `int` | Rigori parati |
  | `Rc` | `int` | Rigori calciati |
  | `R+` | `int` | Rigori segnati |
  | `R-` | `int` | Rigori sbagliati |
  | `Ass` | `int` | Assist |
  | `Amm` | `int` | Ammonizioni |
  | `Esp` | `int` | Espulsioni |
  | `Au` | `int` | Autogol |

---

## 2. Storico Serie A (`data/raw/storico_serie_a/*.xlsx`)

- **File presenti**:
  - `2023_24.xlsx` (664 giocatori: 72 P, 229 D, 223 C, 140 A; 120 con `Pv == 0`)
  - `2024_25.xlsx` (679 giocatori: 83 P, 239 D, 226 C, 131 A; 118 con `Pv == 0`)
  - `2025_26.xlsx` (663 giocatori: 75 P, 232 D, 217 C, 139 A; 116 con `Pv == 0`)
- **Struttura**: Identica a `listone_corrente.xlsx`.
  - Fogli: `Tutti`, `Portieri`, `Difensori`, `Centrocampisti`, `Attaccanti`.
  - Riga 1: Titolo stagione (`Statistiche Fantacalcio Stagione YYYY YY`).
  - Riga 2 (`header=1`): Stesse 18 colonne (`Id`, `R`, `Rm`, `Nome`, `Squadra`, `Pv`, `Mv`, `Fm`, `Gf`, `Gs`, `Rp`, `Rc`, `R+`, `R-`, `Ass`, `Amm`, `Esp`, `Au`).
- **Tagging stagione**: Estratto dallo stem del nome file (`2023_24`, `2024_25`, `2025_26`) e convertito in `Stagione` (str) e `Anno` (int, es. `2023`, `2024`, `2025`).

---

## 3. Voti Giornate (`data/raw/voti_giornate/gXX.xlsx`)

- **File presenti**: `g09.xlsx`, `g10.xlsx`, `g11.xlsx`, `g12.xlsx`, `g13.xlsx`.
  - Il numero giornata `G` viene estratto dal nome file tramite regex `g(\d+)\.xlsx` (es. `g09.xlsx` -> `9`).
- **Fogli presenti**: `Fantacalcio`, `Statistico`, `Italia`.
  - Il parser utilizza il foglio **`Fantacalcio`** (voti ufficiali redazione Fantacalcio.it).
- **Struttura a blocchi per squadra (foglio `Fantacalcio`)**:
  - **Righe 1–4**: Intestazione giornata e note legali/disclaimer.
  - **Blocchi ripetuti (20 squadre di Serie A)**:
    - Riga nome squadra: `[<Squadra>, None, ..., None]` (es. riga 5: `Atalanta`).
    - Riga header colonne: `['Cod.', 'Ruolo', 'Nome', 'Voto', 'Gf', 'Gs', 'Rp', 'Rs', 'Rf', 'Au', 'Amm', 'Esp', 'Ass']` (es. riga 6).
    - Righe giocatori + 1 riga allenatore (`Ruolo == 'ALL'`).
- **Colonne esatte (13 colonne)**:
  | Colonna | Tipo | Note |
  |---|---|---|
  | `Cod.` | `int` | Corrisponde a `Id` del listone |
  | `Ruolo` | `str` | `P`, `D`, `C`, `A` oppure `ALL` (allenatori: **esclusi** in modalità Classic) |
  | `Nome` | `str` | Nome giocatore Fantacalcio.it |
  | `Voto` | `float \| str` | Numerico (es. `6`, `6.5`) oppure `'6*'` (Senza Voto / voto d'ufficio) |
  | `Gf` | `int` | Gol fatti **su azione** (non include i rigori segnati `Rf`) |
  | `Gs` | `int` | Gol subiti |
  | `Rp` | `int` | Rigori parati |
  | `Rs` | `int` | Rigori sbagliati |
  | `Rf` | `int` | Rigori fatti (segnati) |
  | `Au` | `int` | Autogol |
  | `Amm` | `int` | Ammonizioni |
  | `Esp` | `int` | Espulsioni |
  | `Ass` | `int` | Assist |
- **Note critiche di parsing**:
  - I ruoli non Classic (`ALL`) vengono scartati.
  - Quando `Voto == '6*'` senza alcun bonus/malus, il giocatore è **Senza Voto** (`is_sv=True`, `ha_voto=False`, `Voto=NaN`, `Fantavoto=NaN`). Se ha almeno un evento bonus/malus (es. ammonizione con `6*`), riceve voto base `6.0` + bonus/malus (`ha_voto=True`).
  - Il `Fantavoto` Classic viene calcolato come:
    `Voto + 3*(Gf + Rf) + 1*Ass + 3*Rp - 3*Rs - 1*Gs - 0.5*Amm - 1*Esp - 2*Au`.

---

## 4. Rose Lega (`data/raw/rose_lega.xlsx`)

- **Foglio presente**: `ROSE` (27 righe × 32 colonne).
- **Struttura a blocchi affiancati**:
  - Le squadre sono disposte orizzontalmente sulla **Riga 1**, ciascuna su **2 colonne** (`<Nome Squadra>`, `costo`) separate da **1 colonna vuota** (`None`), quindi con passo di 3 colonne (colonne 1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31).
  - **Righe 2–26**: 25 giocatori per squadra attiva (3 P, 8 D, 8 C, 6 A) con il rispettivo costo d'asta in crediti.
  - **Riga finale di ogni blocco**: riga riepilogativa con stringa `'totale'` nella colonna nome e somma crediti nella colonna `costo` (da ignorare durante l'estrazione giocatori).
  - **Squadre presenti nel file**: 8 squadre attive da 25 giocatori ciascuna (3 P, 8 D, 8 C, 6 A = 200 giocatori totali) + eventuali colonne vuote (`totale = 0`) ignorate dal parser.
  - Tutti i 200 giocatori delle 8 squadre attive corrispondono esattamente (100%) ai nomi del foglio `Tutti` di `listone_corrente.xlsx`.

---

## 5. Statistiche Avanzate Understat (`data/raw/advanced_stats.csv`)

- **Origine**: `understatapi` (`league="Serie_A"`, `season="2026"`), salvato in cache locale in `data/raw/advanced_stats.csv`.
- **Colonne salvate**:
  - `understat_id` (da `id`), `player_name`, `team_title`, `games`, `time`, `goals`, `assists`, `xG`, `xA`, `npxG`, `shots`, `key_passes`, `yellow_cards`, `red_cards`, `position`, `xGChain`, `xGBuildup`.
- **Mapping nomi**: Salvato in `data/processed/name_mapping.json` (mappatura da `Nome` Fantacalcio.it + `Squadra` verso `player_name` / `understat_id` Understat tramite `rapidfuzz` con disambiguazione di squadra e gestione esplicita di omonimi e giocatori trasferiti).
