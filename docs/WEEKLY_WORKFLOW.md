# Guida Operativa Settimanale — Serie A Quant Engine (Classic)

Routine rapida in 3 momenti per mantenere sempre aggiornati listone, metriche attese (`xFM`, `Overall`, `Buy-Low`/`Sell-High`), formazione weekend e radar scambi.

---

## 1. Martedì — Post-Giornata (Aggiornamento Dati & Metriche)

1. **Scarica i file da Fantacalcio.it** e salvali in `data/raw/`:
   - **Listone / Statistiche aggiornate** → sovrascrivi `data/raw/listone_corrente.xlsx`.
   - **Voti dell'ultima giornata** → aggiungi `data/raw/voti_giornate/gXX.xlsx` (es. `g14.xlsx`; tieni almeno le ultime 5 giornate per il calcolo EMA di `Forma` e `Trend`).
2. *(Opzionale — Piano B xG/xA se Understat è offline)* **Esporta da FBref** (Serie A 2026/27, tabella *Standard Stats* + opzionale *Advanced Goalkeeping*):
   - Salva come `data/raw/fbref_stats.csv` (e opzionale `data/raw/fbref_gk.csv` per `PSxG` dei portieri).
   - Gerarchia automatica: **Understat Live → FBref CSV → Fallback conservativo**.
3. *(Una tantum / opzionale)* **Arricchimenti FIA e PMA**:
   - Compila gli allenatori delle stagioni storiche (`2023_24`, `2024_25`, `2025_26`) in `data/raw/coaches_map.csv` (template generato da `scripts/init_coaches_template.py`) per attivare il **FIA**.
   - Se hai i prezzi medi d'asta, salva `data/raw/aste_pma.csv` (colonne `Nome`, `PMA`, opzionale `Squadra` e `Budget`; separatore `,` o `;`) per popolare **PMA Classic**.
4. **Lancia l'aggiornamento settimanale**:
   ```bash
   .venv/bin/python scripts/weekly_update.py --refresh-understat
   ```
   - Rigenera `data/processed/master_listone.parquet` e stampa Top 5 per ruolo, Top 5 **Buy-Low** e Top 5 **Sell-High**, indicando chiaramente quale sorgente `xG`/`xA` è attiva.
5. **Controlla eventuali nuovi giocatori / omonimi**:
   - Se a schermo compaiono giocatori con `Pv > 0` sotto soglia match `85`, puoi aggiungere un override manuale in `data/processed/name_mapping.json` impostando `"manual": true`.

---

## 2. Venerdì — Pre-Giornata (Formazione Weekend & Radar Scambi)

1. **Avvia la dashboard Streamlit**:
   ```bash
   .venv/bin/streamlit run app/main.py
   ```
2. **Controlla la sidebar**:
   - Verifica giornata `G`, sorgente `xG`/`xA`, **Lega attiva**, **Squadra attiva** e toggle **Modificatore Difesa**.
   - Se hai appena aggiornato i file in `data/raw/`, puoi anche premere **"Ricarica Dati / Riesegui Aggiornamento"** direttamente dalla sidebar.
3. **Tab 3 — Formazione Weekend**:
   - Aggiorna nella tabella editabile le probabilità di voto (`p_voto`, es. `0.95` titolare certo, `0.55` ballottaggio, `0.00` indisponibile) e la **Difficoltà matchup** (`Facile 1.10` .. `Difficile 0.90`).
   - Clicca **"Salva impostazioni weekend"** per salvare `data/raw/probabili_weekend.json`.
   - Verifica modulo consigliato, 11 titolari, **alert titolari a rischio (`p_voto < 0.70`)**, ordine panchina e grafico di confronto tra i 7 moduli Classic.
4. **Tab 4 — Radar Scambi** *(e Tab 1 per svincolati)*:
   - Usa **"Analizza Scambi"** (`1x1`, `2x2` o `Entrambi`) per individuare scambi a impatto marginale alto (es. vendere un *Sell-High* di reparto forte per rinforzare un reparto debole).
   - Usa **"Simula Scambio Manuale"** in fondo alla Tab 4 per testare controproposte ricevute dagli avversari prima di rispondere.

---

## 3. Post-Scambi o Nuova Lega (Gestione Multi-Rosa)

- **Dopo uno scambio o mercato di riparazione**:
  - **Da Excel**: esporta le rose aggiornate da Leghe Fantacalcio e importale dalla **Tab 2 → "Aggiungi nuova lega da Excel"** (oppure sovrascrivi `data/raw/rose_lega.xlsx` e riesegui `scripts/weekly_update.py`).
  - **Da dashboard**: nella **Tab 2 → "Crea o modifica una rosa manuale"** aggiorna i giocatori della squadra o cambia `squadra_utente`, `budget_asta` e `modificatore_difesa` sul file JSON attivo in `data/rosters/`.
- **Nuova lega secondaria**:
  - Salva un nuovo `.json` in `data/rosters/` (tramite uploader Excel o editor manuale in Tab 2): apparirà automaticamente nel selettore **Lega attiva** nella sidebar.

---

## Comandi Rapidi di Riferimento

```bash
# Inizializza/verifica template allenatori 2026/27 (non sovrascrive se già esistente)
.venv/bin/python scripts/init_coaches_template.py

# Aggiornamento settimanale completo (ingestion + metriche + master_listone.parquet)
.venv/bin/python scripts/weekly_update.py --refresh-understat

# Avvio dashboard interattiva
.venv/bin/streamlit run app/main.py

# Verifica integrità test (suite completa)
.venv/bin/pytest -v
```
