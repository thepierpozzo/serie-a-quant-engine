# Serie A Quant Engine — Fantasy Football Analytics & Decision Optimizer

A quantitative analytics, Bayesian projection, and stochastic decision-optimization platform for **Italian Serie A Classic Fantasy Football** (`P / D / C / A`).

Built with a strict separation between a pure Python statistical/optimization core (`engine/`) and an interactive 6-tab Streamlit dashboard (`app/`), the system turns raw match logs, live expected-goals (`xG`/`xA`/`xGA`) feeds, injury/suspension reports, historical coach data, and upcoming fixtures into actionable lineup, trade, and auction decisions.

---

## Key Engineering Highlights

- **Strict Decoupled Architecture**: All statistical modeling, Bayesian inference, combinatorial lineup optimization, Monte Carlo simulation, and VOR auction pricing live exclusively in `engine/`; the Streamlit UI in `app/` contains zero business formulas.
- **Multi-Source Live Ingestion & Entity Resolution**: Automated fallback pipeline (**Understat → FotMob Live/Cache → FBref CSV → Conservative Shrinkage**) with `rapidfuzz` fuzzy matching, extended diacritic transliteration, club-alias disambiguation, and persistent manual overrides (`name_mapping.json`).
- **Vectorized Monte Carlo Simulation (10,000 Scenarios)**: Fully vectorized NumPy engine (`< 0.5s` across all 7 Classic formations) simulating bivariate correlated `(MV, FM)` outcomes ($\rho = 0.65$), strict no-reuse bench substitutions, and discrete Defense Modifier thresholds (`+1 / +3 / +6`).
- **Strategic Risk Profiles**: Supports **Balanced** (expected points), **Safe** (uncovered-risk & variance minimization targeting `P(>= 66)` floor), and **Upside** (variance-seeking targeting `P(>= 72 / 78)` ceiling).
- **Marginal-Impact Trade Discovery**: Evaluates `1x1` and cross-role `2x2` trades across the full league using true starting-XI marginal gain ($\Delta V_{\text{real}}$), market-perceived value ($V_{\text{perceived}}$), long-term injury exclusion, and strict `3P / 8D / 8C / 6A` roster quota preservation.
- **Hybrid Injury & Suspension Propagation**: Combines automated best-effort FotMob unavailability scraping with persistent manual overrides (`fonte = manual` always wins), propagating residual-season `xPV` discounts, `p_voto` caps, trade exclusions, and repair-auction cut recommendations end-to-end.
- **Zero-Setup Demo Mode**: Automatically boots with a deterministic synthetic dataset (`data/demo/`, `< 100 KB`) when local private league files are absent, while seamlessly switching to private local data when present.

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

### 4. Trade Optimizer & Repair Auction (`engine/trade_engine.py`, `engine/repair_auction.py`)
- **Trade Radar**: Filters for realistic win-win deals ($\Delta V_{\text{user}} \ge +0.40$, $\Delta V_{\text{opp}} \ge -0.35$, perceived equity $\ge -5\%$) ranked by an acceptability index (`0–100`), excluding long-term injured incoming targets (`giornate_stop >= 4`) by default.
- **Repair Auction**: Scores cut candidates (`0–100`) across roster depth, remaining availability (`xPV`), injury severity, free-agent upgrade delta, and refund efficiency (`Qt.A` / `Qt.I` / `50%` / `1 cr`), then recalibrates fair prices and max bids via $\text{VOR}^{1.35}$ over the league's remaining credit pool.

### 5. Injury & Suspension Propagation Engine (`engine/injuries.py`)
- **Hybrid Ingestion & Priority Rules**: Fetches team unavailability across all 20 Serie A clubs from FotMob (`overview.lastLineupStats.unavailable`), maps player names to the canonical listone via `rapidfuzz`, and converts return dates to missed matchdays ($\lceil \Delta\text{days}/7 \rceil$). Persistent manual entries (`fonte = manual`) in `data/raw/infortuni.csv` always take precedence over automated refreshes — even when forcing a player back to `"Disponibile"`.
- **Residual-Season Valuation Discount**: Discounts only the future portion of expected appearances ($\text{xPV} = \text{PV} + \max(0, \text{xPV}_{\text{base}} - \text{PV}) \cdot \frac{\text{playable}}{\text{remaining}}$), automatically cascading into `Overall` and `PCA Classic` without distorting short 1-match suspensions while sharply repricing long-term or season-ending injuries.
- **Cross-Engine Propagation**: Automatically sets `p_voto = 0.0` (`giornate_stop >= 1`) or `p_voto <= 0.35` (`"In dubbio"`) in Tab 3 when no manual weekend override exists, excludes `>= 4`-match injuries from incoming trade proposals (Tab 4) and repair-auction targets (Tab 5), and boosts `cut_score` for long-term/season-ending players.

---

## Project Structure

```text
├── app/
│   ├── main.py                # Streamlit entry point, Demo Mode fallback & Excel uploader
│   ├── tab_listone.py         # Tab 1: Dynamic rankings, scalable auction prices & Buy-Low scatter
│   ├── tab_rosters.py         # Tab 2: Multi-league roster manager & department strength radar
│   ├── tab_lineup.py          # Tab 3: Matchup calendar, strategy selector & Monte Carlo simulator
│   ├── tab_trades.py          # Tab 4: Marginal-impact 1x1/2x2 trade radar & manual simulator
│   ├── tab_repair.py          # Tab 5: Repair auction cut advisor & free-agent max-bid pricing
│   └── tab_injuries.py        # Tab 6: Injury/suspension monitor & persistent manual overrides
├── engine/
│   ├── ingestion.py           # Excel parsers, FotMob/Understat/FBref loaders & fuzzy matching
│   ├── injuries.py            # FotMob unavailability fetcher, manual priority merge & badges
│   ├── metrics.py             # Bayesian xMV/xFM, FIA, EMA Forma, Overall, PCA Classic, volatility
│   ├── matchup.py             # Fixture lambdas, bookmaker Poisson inversion & role multipliers
│   ├── monte_carlo.py         # Vectorized 10k-scenario correlated simulator
│   ├── lineup_optimizer.py    # 7-formation optimizer (Balanced / Safe / Upside + Defense Modifier)
│   ├── trade_engine.py        # Marginal roster valuation & acceptable trade search
│   └── repair_auction.py      # Free-agent extraction, cut-score engine & VOR repair pricing
├── scripts/
│   ├── weekly_update.py       # End-to-end weekly CLI pipeline (FotMob stats, injuries & fixtures)
│   ├── init_coaches_template.py # Matchday coach extraction + Wikipedia historical manager scraper
│   └── generate_demo_data.py  # Deterministic anonymous synthetic dataset generator
├── data/
│   └── demo/                  # Tracked lightweight synthetic dataset (< 100 KB) for instant Demo Mode
├── docs/                      # Mathematical & architectural specifications
└── tests/                     # 75+ unit, integration, Monte Carlo & headless Streamlit AppTest tests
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
No private files are required to explore the full 6-tab platform:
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
4. **Run the weekly pipeline** (ingestion, FotMob live `xG`/`xA`, injuries/suspensions, `G + 1` fixtures, and Parquet build):
   ```bash
   python scripts/weekly_update.py --refresh-fotmob --refresh-fixtures --refresh-injuries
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
