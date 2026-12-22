# Serie A Quant Engine v4.2 — Fantasy Football Analytics & Decision Optimizer
[![CI](https://github.com/thepierpozzo/serie-a-quant-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/thepierpozzo/serie-a-quant-engine/actions/workflows/ci.yml)
A quantitative analytics, Bayesian projection, and stochastic decision-optimization platform for **Italian Serie A Classic Fantasy Football** (`P / D / C / A`).

Built with a strict separation between a pure Python statistical/optimization core (`engine/`) and an interactive 7-tab Streamlit dashboard (`app/`), the system turns raw match logs, live expected-goals (`xG`/`xA`/`xGA`) feeds, disciplinary & injury reports, penalty-taker hierarchies, smart starting-XI probabilities, historical coach data, and upcoming fixtures into actionable lineup, trade, auction, and matchday decisions.

---

## Avvio Rapido (Zero Terminale)

Non serve usare il terminale né rinominare manualmente alcun file Excel:

1. **Avvia l'app con doppio clic** dalla cartella del progetto:
   - **Windows**: doppio clic su **`AVVIA_WINDOWS.bat`** (rileva Python 3.10+, crea `.venv` e installa le dipendenze automaticamente solo al primo avvio o quando cambia `requirements.txt`).
   - **macOS**: doppio clic su **`AVVIA_MAC.command`** (stessa procedura automatica e apertura nel browser).
   - *(Opzionale Windows)* **`AGGIORNA_WINDOWS.bat`** controlla e scarica gli aggiornamenti da Git se la cartella è clonata.
2. **Setup Guidato Drag & Drop (3 step)**: al primo avvio si apre automaticamente la schermata **Setup Guidato & Centro Dati**:
   - **Step 1 — Listone**: trascina il file Excel di Fantacalcio.it (`Statistiche` o `Quotazioni`) oppure `FantaMaster`.
   - **Step 2 — Voti Giornate**: trascina tutti i file voti giornata insieme (oppure solo l'ultima giornata ogni settimana). Il numero giornata viene riconosciuto in automatico.
   - **Step 3 — La tua Lega**: importa l'Excel delle rose di Leghe Fantacalcio oppure crea una lega manuale rapida.
   - Premi **`Elabora Dati e Avvia l'App`** (o **`Esplora prima con dati Demo`** se vuoi provare subito la dashboard senza file locali).
3. In qualsiasi momento puoi riaprire il pannello Drag & Drop dal pulsante **`Configurazione & Carica File`** nella sidebar.

---

## What's New in v4.2 (vs v4.0)

- **Zero-Terminal Launchers (`AVVIA_WINDOWS.bat`, `AVVIA_MAC.command`, `AGGIORNA_WINDOWS.bat`)**: One-click bootstrap with Python 3.10+ detection (avoiding the Windows Store stub), automatic `.venv` creation, and SHA-256 incremental dependency installation.
- **OLED Setup Guidato & Centro Dati (3-Step Drag & Drop)**: Full in-app validation and auto-renaming for Listone (`Fantacalcio.it` / `FantaMaster`), multi-file Voti Giornate (`gXX.xlsx`), Excel Rose import, quick manual league creation, and offline-safe in-app pipeline execution (`run_weekly_pipeline_in_app`) with live progress bar.
- **v4.1 UX Upgrades Included**: Enhanced 1 vs 1 Comparison (**Prossima giornata** / **Stagione** + `MVnoB`), customizable **Osservati** watchlists, compact OLED **Asta Live** HUD in Tab 5, and clickable **Le mie squadre** league strip in Tab 2.

---

## What's New in v4.0 (vs v3.1)

- **OLED Dark Scout Design System & Dark Tactical Pitch**: High-contrast `#000000` OLED aesthetic with centralized theme components (`app/ui_theme.py`), minimalist white-underline navigation, canonical role colors (`P / D / C / A`), and a charcoal vertical tactical pitch across Lineup Optimization, Club Explorer, and Manager Profiles.
- **Scout Card View, Serie A Club Explorer & Managers / `FIA`**: Upgraded Tab 1 with paginated Scout player cards (configurable stat slots + `FIA` sorting), a 20-club Serie A explorer (**Prossima / Rosa / Stagione**), and a dedicated **Allenatori** section with read-only per-role Coach Impact Factor (`FIA`) computed via Bayesian shrinkage (`k = 15`).
- **Head-to-Head 1 vs 1 Player Comparison**: Side-by-side OLED Player Cards, normalized radar chart, metric-by-metric delta table, and synthesized verdict across safety/regularity, bonus upside, and overall choice.
- **Interactive Manual League Builder & First-League Live Save**: Create or quickly edit leagues directly in Tab 2 with real-time validation and optional one-click persistence into `data/rosters/` when a processed dataset is already present.
- **2-Click Live Trade Confirmation & Persistent Untouchables**: Safe two-step confirmation flow to apply manual or recommended trades directly to league rosters (updating credits and timestamps safely) alongside persistent per-team untouchable lists.
- **Native FantaMaster Support & Availability Recalibration**: Auto-detects Fantacalcio.it and FantaMaster listone formats and exposes calibrated `PV/G`, `Tit%`, and matchday appearance grids across cards and tables.

---

## Key Engineering Highlights

- **Strict Decoupled Architecture**: All statistical modeling, Bayesian inference, combinatorial lineup optimization, Monte Carlo simulation, and VOR auction pricing live exclusively in `engine/`; the Streamlit UI in `app/` contains zero business formulas.
- **Multi-Source Live Ingestion & Entity Resolution**: Automated fallback pipeline (**Understat → FotMob Live/Cache → FBref CSV → Conservative Shrinkage**) with `rapidfuzz` fuzzy matching, extended diacritic transliteration, club-alias disambiguation, and persistent manual overrides (`name_mapping.json`).
- **Vectorized Monte Carlo Simulation (10,000 Scenarios)**: Fully vectorized NumPy engine (`< 0.5s` across all 7 Classic formations) simulating bivariate correlated `(MV, FM)` outcomes ($\rho = 0.65$), strict no-reuse bench substitutions, discrete Defense Modifier thresholds (`+1 / +3 / +6`), and optional **Captain/Vice-Captain** bonus rules + **pre-match Switch** optimization.
- **Strategic Risk Profiles**: Supports **Balanced** (expected points), **Safe** (uncovered-risk & variance minimization targeting `P(>= 66)` floor), and **Upside** (variance-seeking targeting `P(>= 72 / 78)` ceiling).
- **Marginal-Impact Trade Discovery**: Evaluates `1x1` and cross-role `2x2` trades across the full league using true starting-XI marginal gain ($\Delta V_{\text{real}}$), market-perceived value ($V_{\text{perceived}}$), long-term injury exclusion, and strict `3P / 8D / 8C / 6A` roster quota preservation.
- **Hybrid Injury, Suspension & Disciplinary Engine**: Combines deterministic local Excel red-card and yellow-accumulation (`5 / 10 / 15` yellows + `4 / 9 / 14` booked-risk diffidati) detection with FotMob unavailability scraping and absolute-priority manual overrides (`manual > auto_disciplinary > fotmob`).
- **Smart Starting-XI Availability & Penalty-Taker Valuation**: Blends exponentially decayed 5-matchday appearance logs (`[1.00, 0.80, 0.60, 0.45, 0.30]`) with FotMob predicted/latest XI signals (`p_voto_auto`), and calibrates residual expected penalty-kick value (`penalty_xfm_adj`) without double-counting players who have already taken penalties.
- **Quantitative Matchday Advisor**: Dedicated 7th tab surfacing pre-matchday roster alerts (suspensions, booked-risk starters, benched penalty takers, Defense Modifier risk), disjoint `G + 1` Start/Sit recommendations, and Buy-Low / Sell-High trade targets.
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
  - **Captain & Vice-Captain**: Supports three bonus presets (`voto_scaglioni`, `voto_plus1_if_6`, `double_bonus`) with scenario-level fallback to Vice-Captain when the Captain is `s.v.` and vectorized optimal `(C, VC)` recommendation (`recommend_captain_and_vice`).
  - **Pre-Match Switch**: Couples starting-XI probability `p_start <= p_voto` with match-participation `p_voto` on the same uniform draw (`starts = u < p_start`, `plays = u < p_voto`), evaluating same-role `(starter, bench)` pre-match swaps (`recommend_best_switch`) before regular `s.v.` substitutions.

### 4. Trade Optimizer & Repair Auction (`engine/trade_engine.py`, `engine/repair_auction.py`)
- **Trade Radar**: Filters for realistic win-win deals ($\Delta V_{\text{user}} \ge +0.40$, $\Delta V_{\text{opp}} \ge -0.35$, perceived equity $\ge -5\%$) ranked by an acceptability index (`0–100`), excluding long-term injured incoming targets (`giornate_stop >= 4`) by default.
- **Repair Auction**: Scores cut candidates (`0–100`) across roster depth, remaining availability (`xPV`), injury severity, free-agent upgrade delta, and refund efficiency (`Qt.A` / `Qt.I` / `50%` / `1 cr`), then recalibrates fair prices and max bids via $\text{VOR}^{1.35}$ over the league's remaining credit pool.

### 5. Injury, Disciplinary & Smart Availability Engines (`engine/injuries.py`, `engine/probabili.py`, `engine/penalties.py`)
- **Deterministic Disciplinary Auto-Suspensions & Diffidati**: Automatically detects red cards (`Esp >= 1`) and 5th/10th/15th yellow-card bans from the latest matchday log (`fonte = auto_disciplinary`), flags `diffidato` players at `4 / 9 / 14` yellows, and enforces strict precedence (`manual > auto_disciplinary > fotmob`).
- **Residual-Season Valuation Discount**: Discounts only the future portion of expected appearances ($\text{xPV} = \text{PV} + \max(0, \text{xPV}_{\text{base}} - \text{PV}) \cdot \frac{\text{playable}}{\text{remaining}}$), automatically cascading into `Overall` and `PCA Classic` without distorting short 1-match suspensions while sharply repricing long-term or season-ending injuries.
- **Smart Availability Decay (`p_voto_auto`)**: Combines exponentially decayed 5-matchday participation (`[1.00, 0.80, 0.60, 0.45, 0.30]`, 65% weight) with season rate (35%) and FotMob `G + 1` / latest starting-XI signals (`Titolare` / `Panchina`), enforcing `manual weekend override > injury/suspension > p_voto_auto`.
- **Anti-Double-Count Penalty Taker Valuation**: Infers 1st/2nd penalty takers across all 20 clubs (with persistent manual overrides in `rigoristi.csv`) and adds only the residual unobserved penalty expectation (`clip((0.14 - min(Rc/PV, 0.14)) * 2.0, 0, 0.28)` for 1st takers, max `+0.05` for 2nd takers) to `xFM`.

### 6. Quantitative Matchday Advisor (`engine/advisor.py`)
- Synthesizes roster-specific pre-matchday alerts (suspensions, doubtful players, `diffidato` starters, benched 1st penalty takers, `< 4` healthy Defense Modifier defenders, falling playing-time trends), strictly disjoint `G + 1` Start/Sit profiles, and Buy-Low / Sell-High trade tables.

---

## Project Structure

```text
├── app/
│   ├── main.py                # Streamlit entry point (v4.2), Setup Guidato & Demo fallback
│   ├── setup_wizard_ui.py     # OLED 3-step Drag & Drop Setup Guidato & Centro Dati
│   ├── ui_theme.py            # OLED Dark Scout design system, KPI grids, Scout cards & dark pitch
│   ├── player_card.py         # Reusable OLED Player Card (2x3 KPIs & matchday availability grid)
│   ├── tab_listone.py         # Tab 1: Calciatori (Scout/Table), Squadre, Allenatori & 1 vs 1 comparison
│   ├── tab_rosters.py         # Tab 2: Multi-league roster manager, radar & manual league builder
│   ├── tab_lineup.py          # Tab 3: Matchup calendar, dark tactical pitch & Monte Carlo simulator
│   ├── tab_trades.py          # Tab 4: Marginal-impact 1x1/2x2 trade radar, untouchables & live apply
│   ├── tab_repair.py          # Tab 5: Repair auction cut advisor, max-bid pricing & Live War Room
│   ├── tab_injuries.py        # Tab 6: Injury/suspension monitor & persistent manual overrides
│   └── tab_advisor.py         # Tab 7: Pre-matchday alerts, Start/Sit G+1, Buy-Low/Sell-High & penalties
├── engine/
│   ├── ingestion.py           # Excel parsers (Fantacalcio/FantaMaster), FotMob/Understat/FBref loaders
│   ├── coaches.py             # Coaches registry fallback & read-only per-role FIA calculation
│   ├── player_profile.py      # Classic stats enrichment, player card, 1v1 comparison & team profiles
│   ├── roster_importer.py     # Manual league builder, Excel sync, untouchables & atomic trade apply
│   ├── setup_wizard.py        # Drag & Drop validation, setup status & in-app weekly pipeline
│   ├── injuries.py            # FotMob unavailability fetcher, disciplinary auto-bans & manual merge
│   ├── penalties.py           # Automatic 20-club penalty hierarchy, manual overrides & xFM adjustment
│   ├── probabili.py           # 5-matchday exponential decay availability & FotMob XI signal fetcher
│   ├── advisor.py             # Roster alerts, Start/Sit matchday signals & Buy-Low/Sell-High engine
│   ├── metrics.py             # Bayesian xMV/xFM, FIA, EMA Forma, Overall, PCA Classic, volatility
│   ├── matchup.py             # Fixture lambdas, bookmaker Poisson inversion & role multipliers
│   ├── monte_carlo.py         # Vectorized 10k-scenario correlated simulator
│   ├── lineup_optimizer.py    # 7-formation optimizer (Balanced / Safe / Upside + Defense Modifier)
│   ├── trade_engine.py        # Marginal roster valuation & acceptable trade search
│   └── repair_auction.py      # Free-agent extraction, cut-score engine & VOR repair pricing
├── scripts/
│   ├── weekly_update.py       # End-to-end weekly CLI pipeline (FotMob stats, injuries, lineups & fixtures)
│   ├── init_coaches_template.py # Matchday coach extraction + Wikipedia historical manager scraper
│   └── generate_demo_data.py  # Deterministic anonymous synthetic dataset generator
├── data/
│   └── demo/                  # Tracked lightweight synthetic dataset (< 110 KB) for instant Demo Mode
├── docs/                      # Mathematical & architectural specifications
└── tests/                     # 145+ unit, integration, Monte Carlo & headless Streamlit AppTest tests
```

---

## Quick Start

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
No private files are required to explore the full 7-tab platform:
```bash
streamlit run app/main.py
```
When `data/processed/master_listone.parquet` or `data/rosters/*.json` are not present, the app automatically loads the deterministic synthetic dataset in `data/demo/` (**Demo Mode — Synthetic Dataset**, including synthetic fixtures and injury reports).

To regenerate the demo dataset at any time:
```bash
python scripts/generate_demo_data.py
```

### 3. Switching from Demo Mode to Private Local Data
All private league files under `data/raw/`, `data/processed/`, and `data/rosters/` are ignored by `.gitignore`, so you can safely keep your personal league data locally while pulling code updates with `git pull`:

1. **Pull latest engine updates** (your local private data stays untouched):
   ```bash
   git pull origin main
   ```
2. **Add your private exports** under `data/raw/`:
   - `data/raw/listone_corrente.xlsx` (season player list)
   - `data/raw/rose_lega.xlsx` (league rosters)
   - `data/raw/storico_serie_a/*.xlsx` (historical seasons)
   - `data/raw/voti_giornate/gXX.xlsx` (matchday grades) — or drag-and-drop weekly Excel updates directly from the Streamlit sidebar.
3. **Populate historical Serie A managers for `FIA`** (one-time per season or after coaching changes):
   ```bash
   python scripts/init_coaches_template.py --fetch-wikipedia --force
   ```
4. **Run the weekly pipeline** (ingestion, FotMob live `xG`/`xA`, disciplinary & FotMob injuries, starting-XI signals, `G + 1` fixtures, and Parquet build):
   ```bash
   python scripts/weekly_update.py --refresh-fotmob --refresh-fixtures --refresh-injuries --refresh-lineups
   ```
5. **Restart or refresh the dashboard** (`streamlit run app/main.py`): as soon as `data/processed/master_listone.parquet` and `data/rosters/*.json` exist, the app automatically switches from Demo Mode to your private local league.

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
