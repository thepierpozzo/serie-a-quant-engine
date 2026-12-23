# Serie A Quant Engine v5.2 — Fantasy Football Analytics & Decision Optimizer
[![CI](https://github.com/thepierpozzo/serie-a-quant-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/thepierpozzo/serie-a-quant-engine/actions/workflows/ci.yml)

A quantitative analytics, Bayesian projection, and stochastic decision-optimization platform for **Italian Serie A Classic Fantasy Football** (`P / D / C / A`).

Built with a strict separation between a pure Python statistical/optimization core (`engine/`) and a full-screen **OLED Dark Scout** Streamlit app (`app/`), the system turns raw match logs, live expected-goals (`xG`/`xA`/`xGA`) feeds, disciplinary & injury reports, penalty-taker hierarchies, smart starting-XI probabilities, historical coach data, and upcoming fixtures into actionable lineup, trade, auction, and scouting decisions.

---

## Avvio Rapido (Zero Terminale)

Non serve usare il terminale né rinominare manualmente alcun file Excel:

1. **Avvia l'app con doppio clic** dalla cartella del progetto:
   - **Windows**: doppio clic su **`AVVIA_WINDOWS.bat`** (rileva Python 3.10+, crea `.venv` e installa le dipendenze automaticamente solo al primo avvio o quando cambia `requirements.txt`).
   - **macOS**: doppio clic su **`AVVIA_MAC.command`** (stessa procedura automatica e apertura nel browser).
   - *(Opzionale Windows)* **`AGGIORNA_WINDOWS.bat`** controlla e scarica gli aggiornamenti da Git se la cartella è clonata.
2. **Setup Guidato Drag & Drop (3 step)**: al primo avvio si apre automaticamente la schermata **Setup Guidato & Centro Dati**:
   - **Step 1 — Listone**: trascina il file Excel di Fantacalcio.it (`Statistiche` o `Quotazioni`) oppure `FantaMaster`.
   - **Step 2 — Voti Giornate**: trascina tutti i file voti giornata insieme (oppure solo l'ultima giornata ogni settimana). Il numero giornata viene riconosciuto in automatico. *Nota: per chi usa il Listone FantaMaster, i voti delle singole giornate si scaricano gratuitamente in Excel da Fantacalcio.it.*
   - **Step 3 — La tua Lega**: importa l'Excel delle rose di Leghe Fantacalcio oppure crea una lega manuale rapida (scegliendo poi tra inserimento manuale o **Asta da 0**).
   - Premi **`Elabora Dati e Avvia l'App`** (o **`Esplora prima con dati Demo`** se vuoi provare subito l'interfaccia senza file locali).
3. In qualsiasi momento puoi riaprire il pannello Drag & Drop da **`⚙️ Impostazioni` → `Configurazione & Carica File`**.

---

## What's New in v5.2 (Fasi 1–3)

- **🔍 Cercatore Automatico Scambi Win-Win (`engine/trade_finder.py`, `app/tab_trades.py`)**: Sotto-vista **`Scova Scambi (Auto)`** dentro `Scambia` con **Mappa Reparti Tua Rosa** (`SURPLUS` / `EQUILIBRATO` / `BISOGNO`), ricerca veloce `< 0.5s` di scambi `2 vs 2` incrociati e `1 vs 1` con invarianza rigorosa dei ruoli, filtro `PV == 0`/lungodegenti, pitch WhatsApp pronto da copiare (`wrap_lines=True`) e handoff 1-click **`Apri nel Simulatore`**.
- **🏟️ Tracker Avversari in `Asta da 0` (`engine/live_auction.py`, `app/tab_repair.py`)**: Tracciamento live dei crediti e degli slot residui degli avversari con retrocompatibilità totale sui vecchi `auction_state_*.json`, azione rapida **`Preso da Avversario`** + Undo esatto, **`Tabellone Avversari`** OLED, badge tattico **`CHIP LEADER` / `TESTA A TESTA` / `INSEGUITORE`** e cap tattico **`Knockout Bid`** anti-overpay dentro `compute_dynamic_max_bid`.
- **📐 Backtesting & Calibrazione Modello (`engine/model_backtest.py`, `app/settings_panel.py`)**: Sezione espandibile in `⚙️ Impostazioni` con `MAE`, `RMSE`, `Bias (FM - xFM)`, `Entro ±0.50`, `Correlazione r`, grafico scatter Plotly Dark OLED (`xFM` vs `FM` con bisettrice `y = x`), breakdown `Precisione per Ruolo` (`P/D/C/A`), segmentazione per fascia e Top 5 sovrastime/sottostime.
- **🚀 Controllo Aggiornamenti Release GitHub (`engine/release_checker.py`, `app/settings_panel.py`)**: Check semver offline-safe senza username hardcoded (rileva lo slug da `ALGO_GITHUB_REPO` o `.git/config`), disattivato in Demo Mode, con aggiornamento sicuro `git pull --ff-only` solo su repository Git pulito.

---

## What's New in v5.1 (Fasi 1–3)

- **🔥 Hub `Momentum & Occasioni` (`engine/momentum.py`, `app/tab_momentum.py`)**: Classifiche azionabili *In Fiamme*, *Buy-Low*, *Sell-High* e *In Calo* basate sugli indicatori di `engine/scout_metrics.py`, pillole possesso (`MIA ROSA` / `SVINCOLATO` / club avversario), filtri ruolo/ambito/`Min. PV`, accessibili in 1 click da **Home** (card anteprima live) e da **Scout**.
- **🗓️ Calendario FDR & 🧤 Griglia Portieri (`engine/fixtures_fdr.py`, `app/tab_calendar.py`)**: Matrice di difficoltà `1..5` su `5 / 8 / 10` giornate con Top 5 più facili/duri e filtro rosa, più **Griglia Portieri** (valutazione porta in rosa, *Trova Partner*, *Top 10 Coppie* con filtro *Low-Cost* e fallback deterministico offline-safe).
- **📤 Card PNG OLED per WhatsApp (`engine/share_cards.py`)**: Generazione pure-Python (`Pillow`, zero nuove dipendenze) di card `1080×1350` ad alto contrasto pronte da condividere per **`Formazione`** (campo, 11 titolari, panchina, `xFM atteso`) e **`Confronta 1 vs 1`**.
- **🔄 Sync 1-Click Probabili Formazioni & Indisponibili (`engine/probable_lineups.py`)**: Sincronizza `p_voto` nell'`Editor Weekend` da infermeria/squalificati locali + segnali online (offline-safe in Demo Mode), preservando gli override manuali dell'utente e mostrando alert compatti sopra il campo.

---

## What's New in v5.0 (Fasi 1–5)

- **Fase 1 — Home Hub, `⚙️ Impostazioni` & Bottom Bar fissa a 4 tab**: Sidebar hamburger rimossa in favore di un'app shell OLED a tutto schermo con navigazione inferiore fissa (**`Home`**, **`Scout`**, **`Rose`**, **`Cerca`**), profilo Fantallenatore locale (`engine/user_profile.py`), citazione calcistica del giorno (32 citazioni classiche), 4 **Strumenti** rapidi (**`Asta Live`**, **`Scambia`**, **`Osservati`**, **`Confronta`**), top 3 rose più usate e pannello **`⚙️ Impostazioni`** centralizzato.
- **Fase 2 — Tab `Rose` a 3 livelli**: Hub **`Le mie squadre`** (Hero Card centrata con stella dorata `★` + griglia equal-height 2 colonne + **`+ Aggiungi`**), Dettaglio Squadra (**`Formazione {G+1}ª`** con card selettore moduli `CONSIGLIA`, campo tattico OLED, griglia **`Panchina`** a 4 colonne e sotto-vista **`Elenco`** `FVA`/`XTIT`), **`Rosa`** (lista per reparto, export CSV/JSON e CTA blu **`Gestisci giocatori`**) e **`Analisi Lega`** (budget, radar reparti, confronti lega).
- **Fase 3 — Update Checker FotMob & Redesign `Asta` (Asta da 0 vs Riparazione)**: Nuovo `engine/update_checker.py` che confronta le giornate locali con FotMob (rilevazione giornate mancanti e buchi interni, cache condivisa tra `Home` e `Impostazioni`). Separazione netta tra **`Asta da 0`** (per leghe/squadre vuote, salvataggio atomico crash-proof + analizzatore **`Max Bid Dinamica`** con hard cap, carryover surplus/deficit e boost Top Player mancante) e **`Asta di Riparazione`** (crediti residui modificabili, rimborsi manuali per singolo taglio e override totale), con bivio guidato alla creazione di una nuova lega vuota.
- **Fase 4 — Tab `Scout` OLED (16 indicatori, `Filtra` e `Aggiungi indicatore`)**: Nuovo motore read-only `engine/scout_metrics.py` con 16 indicatori in 5 categorie (`Principali`, `Previsionali`, `Valori di acquisto`, `Stato attuale`, `Prestazioni All Time`), header con selettore **`Calciatori` / `Allenatori` / `Squadre`** e accesso rapido a **`Infermeria`** e **`Advisor`**, drawer **`Filtra`** a pillole (`Slot`, `Squadra`, `PV%`, `xPV%`, `FM`, `xFM`, `MVnoB`), drawer **`Aggiungi indicatore`** (2 slot extra configurabili sulle card giocatore) e fix di coerenza sulla giornata corrente globale e sul paint iniziale a freddo della Bottom Bar.
- **Fase 5 — Tab `Ricerca` OLED (`engine/global_search.py`)**: Motore di ricerca globale pure-Python (case- e accent-insensitive) con riconoscimento automatico del ruolo (`portieri`, `difensori`, `centrocampisti`, `attaccanti` o sigle `P/D/C/A`), header `Ricerca | Aggiornato ...`, hero card nello stato vuoto, cronologia ricerche recenti in sessione e azioni rapide per ogni giocatore (**`Profilo completo`** inline, **`Confronta 1 vs 1`**, **`+ Osservati`**) oltre a card rapide per **`Squadre`** e **`Allenatori`**.

---

## Previous Releases Summary (v4.0 – v4.2)

- **v4.2**: Zero-terminal launchers (`AVVIA_WINDOWS.bat`, `AVVIA_MAC.command`, `AGGIORNA_WINDOWS.bat`) and OLED 3-step Drag & Drop Setup Guidato (`engine/setup_wizard.py`, `app/setup_wizard_ui.py`).
- **v4.1**: Enhanced 1 vs 1 Comparison (**Prossima giornata** / **Stagione** + `MVnoB`), customizable **Osservati** watchlists (`engine/watchlists.py`), and HUD OLED foundation for live auctions.
- **v4.0**: OLED Dark Scout Design System (`app/ui_theme.py`), Scout Card View, 20-club Serie A Explorer, Managers & per-role `FIA` (`engine/coaches.py`), 2-click trade confirmation with persistent untouchables, and native FantaMaster listone support.

---

## Key Engineering Highlights

- **Strict Decoupled Architecture**: All statistical modeling, Bayesian inference, combinatorial lineup optimization, Monte Carlo simulation, global search, and VOR auction pricing live exclusively in `engine/`; the Streamlit UI in `app/` contains zero business formulas.
- **Multi-Source Live Ingestion & Entity Resolution**: Automated fallback pipeline (**Understat → FotMob Live/Cache → FBref CSV → Conservative Shrinkage**) with `rapidfuzz` fuzzy matching, extended diacritic transliteration, club-alias disambiguation, and persistent manual overrides (`name_mapping.json`).
- **Vectorized Monte Carlo Simulation (10,000 Scenarios)**: Fully vectorized NumPy engine (`< 0.5s` across all 7 Classic formations) simulating bivariate correlated `(MV, FM)` outcomes ($\rho = 0.65$), strict no-reuse bench substitutions, discrete Defense Modifier thresholds (`+1 / +3 / +6`), and optional **Captain/Vice-Captain** bonus rules + **pre-match Switch** optimization.
- **Strategic Risk Profiles**: Supports **Balanced** (expected points), **Safe** (uncovered-risk & variance minimization targeting `P(>= 66)` floor), and **Upside** (variance-seeking targeting `P(>= 72 / 78)` ceiling).
- **Marginal-Impact Trade Discovery**: Evaluates `1x1` and cross-role `2x2` trades across the full league using true starting-XI marginal gain ($\Delta V_{\text{real}}$), market-perceived value ($V_{\text{perceived}}$), long-term injury exclusion, and strict `3P / 8D / 8C / 6A` roster quota preservation.
- **Hybrid Injury, Suspension & Disciplinary Engine**: Combines deterministic local Excel red-card and yellow-accumulation (`5 / 10 / 15` yellows + `4 / 9 / 14` booked-risk diffidati) detection with FotMob unavailability scraping and absolute-priority manual overrides (`manual > auto_disciplinary > fotmob`).
- **Smart Starting-XI Availability & Penalty-Taker Valuation**: Blends exponentially decayed 5-matchday appearance logs (`[1.00, 0.80, 0.60, 0.45, 0.30]`) with FotMob predicted/latest XI signals (`p_voto_auto`), and calibrates residual expected penalty-kick value (`penalty_xfm_adj`) without double-counting players who have already taken penalties.
- **Crash-Proof Live Auction & Update Checker**: Atomic `fsync + os.replace` state persistence for live scratch auctions (`auction_state_<league_slug>.json`) and offline-safe FotMob matchday freshness checks.
- **Zero-Setup Demo Mode**: Automatically boots with a deterministic synthetic dataset (`data/demo/`, `< 110 KB`) when local private league files are absent, while seamlessly switching to private local data when present.

---

## Quantitative & Algorithmic Architecture

### 1. Bayesian Player Valuation (`engine/metrics.py`)
- **Expected Ratings (`xMV`, `xFM`)**: Dynamic Empirical Bayes shrinkage ($w_s = \text{PV} / (\text{PV} + 10)$) blending current expected production (`xG`, `xA`, goalkeeper `xGA = goals_conceded + goals_prevented`) with multi-season decay-weighted priors (`0.50 / 0.30 / 0.20`) and role priors for rookies.
- **Buy-Low / Sell-High Signal**: $\text{Under/Over} = \text{FM} - \text{xFM}$ isolates finishing variance and shot-stopping luck.
- **Coach Impact Factor (`FIA`)**: Historical per-role excess Fantasy Average by manager (scraped via Italian MediaWiki API and matched cross-club with accent/prefix/homonym normalization), shrunk with $n / (n + 60)$ and clipped to $[-0.35, +0.35]$.
- **Sample-Reliability Calibration**: Short-sample shrinkage on recent EMA form (`w = PV / (PV + 3)`) and continuous reliability scaling $\text{rel} = \min(1, \sqrt{\text{PV} / \max(0.65 G, 1)})$ on positive performance z-scores in the dynamic `Overall` (`40–99`) index.
- **Empirical Volatility (`sigma_FM`, `sigma_MV`)**: Empirical Bayes variance shrinkage ($k = 5$) from matchday-level logs toward role-specific volatility priors.

### 2. Role-Specific Matchup Engine (`engine/matchup.py`)
- **Automated Fixture & Strength Model**: Parses upcoming Serie A (`G + 1`) fixtures and team `GF/GA` + `xG/xGA` tables from FotMob to estimate multiplicative home/away expected goals ($\lambda_{\text{home}}, \lambda_{\text{away}}$).
- **Bookmaker Odds Integration**: Optional `1X2` + `Over 2.5` odds in `calendario_quote.csv` with overround removal and exact Poisson inversion of $P(\text{Goals} \ge 3)$.
- **Role-Differentiated Multipliers (`[0.85, 1.15]`)**: Goalkeepers scale with clean-sheet probability $e^{-\lambda_{\text{against}}}$, defenders blend defensive solidity (65%) and match dominance (35%), while midfielders (75/25) and forwards (90/10) weight offensive output.

### 3. Stochastic Lineup Optimizer (`engine/monte_carlo.py`, `engine/lineup_optimizer.py`)
- Evaluates all 7 Classic formations (`3-4-3`, `3-5-2`, `4-3-3`, `4-4-2`, `4-5-1`, `5-3-2`, `5-4-1`) with analytical Defense Modifier (`scipy.stats.norm`) and 10,000-scenario Monte Carlo goal-band probabilities (`>= 66 / 72 / 78 / 84`, `expected_goals`, `P10–P90`, and `prob_in_10`).
- **Optional League Rules (Opt-In, Disabled by Default)**:
  - **Captain & Vice-Captain**: Three bonus presets (`voto_scaglioni`, `voto_plus1_if_6`, `double_bonus`) with scenario-level fallback to Vice-Captain when the Captain is `s.v.` and vectorized optimal `(C, VC)` recommendation (`recommend_captain_and_vice`).
  - **Pre-Match Switch**: Couples starting-XI probability `p_start <= p_voto` with match-participation `p_voto` on the same uniform draw, evaluating same-role `(starter, bench)` pre-match swaps (`recommend_best_switch`).

### 4. Trade Optimizer & Auctions (`engine/trade_engine.py`, `engine/repair_auction.py`, `engine/live_auction.py`)
- **Trade Radar**: Filters for realistic win-win deals ($\Delta V_{\text{user}} \ge +0.40$, $\Delta V_{\text{opp}} \ge -0.35$, perceived equity $\ge -5\%$) ranked by an acceptability index (`0–100`), excluding long-term injured incoming targets (`giornate_stop >= 4`) by default.
- **Scratch Auction (`Asta da 0`)**: Dynamic `Max Bid` analyzer enforcing hard cap (`remaining_credits - (slots_left - 1)`), department surplus/deficit carryover, missing Top Player boost, and real-time semaphore (`AFFARE`, `IN TARGET`, `AL LIMITE`, `FUORI BUDGET`).
- **Repair Auction (`Asta di Riparazione`)**: Cut candidates scored `0–100`, manual per-player cut refunds, direct remaining-credit override, and $\text{VOR}^{1.35}$ recalibrated free-agent max bids.

### 5. Injury, Disciplinary & Smart Availability Engines (`engine/injuries.py`, `engine/probabili.py`, `engine/penalties.py`)
- **Deterministic Disciplinary Auto-Suspensions & Diffidati**: Red cards (`Esp >= 1`) and `5 / 10 / 15` yellow bans (`fonte = auto_disciplinary`), `diffidato` flags at `4 / 9 / 14` yellows, strict precedence (`manual > auto_disciplinary > fotmob`).
- **Residual-Season Valuation Discount**: Discounts future expected appearances only, cascading into `Overall` and `PCA Classic`.
- **Smart Availability Decay (`p_voto_auto`)**: Combines exponentially decayed 5-matchday participation with FotMob predicted/latest XI signals.
- **Anti-Double-Count Penalty Taker Valuation**: Infers 1st/2nd penalty takers across all 20 clubs (with manual overrides in `rigoristi.csv`) and adds only residual unobserved expectation to `xFM`.

---

## Project Structure

```text
├── app/
│   ├── main.py                # Streamlit entry point (v5.2), Setup Guidato & Demo fallback
│   ├── app_context.py         # Shared AppContext, cached FotMob & GitHub checkers, 4-tab Bottom Bar
│   ├── session_profile.py     # Demo/Live wrapper for user profile & league usage tracking
│   ├── settings_panel.py      # Full-screen ⚙️ Impostazioni (profile, status, FotMob, GitHub, backtest)
│   ├── setup_wizard_ui.py     # OLED 3-step Drag & Drop Setup Guidato & Centro Dati
│   ├── ui_theme.py            # OLED Dark Scout design system, KPI grids, Scout cards & dark pitch
│   ├── player_card.py         # Reusable OLED Player Card (2x3 KPIs & matchday availability grid)
│   ├── tab_home.py            # Home Hub (header, quote, FotMob banner, 4 Tools, Momentum card, rosters)
│   ├── tab_momentum.py        # 🔥 Momentum & Occasioni hub (In Fiamme / Buy-Low / Sell-High / In Calo)
│   ├── tab_calendar.py        # 🗓️ Matrice FDR & 🧤 Griglia Portieri (offline-safe)
│   ├── tab_scout.py           # Scout header (Calciatori/Allenatori/Squadre/Calendario + Momentum/Utility)
│   ├── tab_listone.py         # Scout 16-indicator explorer, Filtra drawer, Club/Coach/1v1 (+PNG)/Watchlists
│   ├── tab_rose.py            # Rose router (Le mie squadre Hub, 3-tab detail, empty-league bivio)
│   ├── tab_rosters.py         # Roster management, manual builder, export & league analytics
│   ├── tab_lineup.py          # Module cards, pitch, bench, Monte Carlo, Sync Probabili & Share PNG
│   ├── tab_search.py          # Global OLED Ricerca (players, roles, clubs, coaches & quick actions)
│   ├── tab_trades.py          # Marginal-impact 1x1/2x2 trade radar, untouchables & live apply
│   ├── tab_repair.py          # Split Asta da 0 (dynamic Max Bid) & Asta di Riparazione (manual credits)
│   ├── tab_injuries.py        # Injury/suspension monitor & persistent manual overrides
│   └── tab_advisor.py         # Pre-matchday alerts, Start/Sit G+1, Buy-Low/Sell-High & penalties
├── engine/
│   ├── ingestion.py           # Excel parsers (Fantacalcio/FantaMaster), FotMob/Understat/FBref loaders
│   ├── metrics.py             # Bayesian xMV/xFM, FIA, EMA Forma, Overall, PCA Classic, volatility
│   ├── scout_metrics.py       # Read-only 16-indicator catalog, Slot, MVnoB, Forma/Trend & filters
│   ├── global_search.py       # Pure-Python accent-insensitive search & Italian role parser
│   ├── momentum.py            # Read-only Momentum boards (In Fiamme / Buy-Low / Sell-High / In Calo)
│   ├── fixtures_fdr.py        # FDR difficulty matrix, fallback round-robin schedule & GK pairings
│   ├── share_cards.py         # Pure-Python Pillow OLED PNG share cards (Lineup & Compare 1v1)
│   ├── probable_lineups.py    # Offline-safe probable lineups & unavailable sync + manual merge
│   ├── coaches.py             # Coaches registry fallback & read-only per-role FIA calculation
│   ├── player_profile.py      # Classic stats enrichment, player card, MVnoB, 1v1 & team profiles
│   ├── roster_importer.py     # Manual league builder, Excel sync, untouchables & atomic trade apply
│   ├── user_profile.py        # Local manager name, top-used leagues & 32 classic football quotes
│   ├── watchlists.py          # Pure CRUD & JSON persistence for customizable Osservati lists
│   ├── setup_wizard.py        # Drag & Drop validation, setup status & in-app weekly pipeline
│   ├── update_checker.py      # Local vs FotMob matchday freshness checker & global current_g
│   ├── release_checker.py     # Offline-safe GitHub release checker & clean git pull --ff-only
│   ├── model_backtest.py      # Read-only xFM vs FM backtesting, calibration & outlier analysis
│   ├── live_auction.py        # Crash-proof atomic auction, dynamic Max Bid & opponents tracker
│   ├── injuries.py            # FotMob unavailability fetcher, disciplinary auto-bans & manual merge
│   ├── penalties.py           # Automatic 20-club penalty hierarchy, manual overrides & xFM adjustment
│   ├── probabili.py           # 5-matchday exponential decay availability & FotMob XI signal fetcher
│   ├── advisor.py             # Roster alerts, Start/Sit matchday signals & Buy-Low/Sell-High engine
│   ├── matchup.py             # Fixture lambdas, bookmaker Poisson inversion & role multipliers
│   ├── monte_carlo.py         # Vectorized 10k-scenario correlated simulator
│   ├── lineup_optimizer.py    # 7-formation optimizer (Balanced / Safe / Upside + Defense Modifier)
│   ├── trade_engine.py        # Marginal roster valuation & acceptable trade search
│   ├── trade_finder.py        # Fast Win-Win 2v2/1v1 trade scanner & WhatsApp pitch generator
│   └── repair_auction.py      # Free-agent extraction, cut-score engine & VOR repair pricing
├── scripts/
│   ├── weekly_update.py       # End-to-end weekly CLI pipeline
│   ├── init_coaches_template.py # Matchday coach extraction + historical manager scraper
│   └── generate_demo_data.py  # Deterministic anonymous synthetic dataset generator
├── data/
│   └── demo/                  # Tracked lightweight synthetic dataset (< 110 KB) for instant Demo Mode
├── docs/                      # Mathematical & architectural specifications
└── tests/                     # 260+ unit, integration, Monte Carlo & headless Streamlit AppTest tests
```

---

## Quick Start (CLI)

### 1. Install Dependencies

**macOS / Linux:**
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell):**
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Launch Dashboard (Instant Demo Mode)
No private files are required to explore the full v5.0 app:
```bash
streamlit run app/main.py
```
To regenerate the demo dataset at any time:
```bash
python scripts/generate_demo_data.py
```

### 3. Switching from Demo Mode to Private Local Data
All private league files under `data/raw/`, `data/processed/`, and `data/rosters/` are ignored by `.gitignore`:
1. Pull latest updates: `git pull origin main`
2. Add your exports via the in-app Drag & Drop **`Setup Guidato & Centro Dati`**, or directly under `data/raw/` (`listone_corrente.xlsx`, `voti_giornate/gXX.xlsx`, `storico_serie_a/*.xlsx`) and `data/rosters/`.
3. Optional historical coach data: `python scripts/init_coaches_template.py --fetch-wikipedia --force`
4. Run the weekly pipeline: `python scripts/weekly_update.py --refresh-fotmob --refresh-fixtures --refresh-injuries --refresh-lineups`

---

## Tech Stack & Testing

- **Core**: Python 3.11+, `pandas`, `numpy`, `scipy`, `pyarrow`, `openpyxl`, `rapidfuzz`, `requests`
- **Visualization & App**: `streamlit`, `plotly`
- **Verification**: `pytest` + Streamlit headless `AppTest`

Run the full test suite:
```bash
pytest -v
```

---

## License

Released under the [MIT License](LICENSE) — Copyright (c) 2026 Piergiorgio Pozzo.
