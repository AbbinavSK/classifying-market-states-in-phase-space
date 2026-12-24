# Data dictionary

Every data and results file in the repository. Paths are relative to the repo root. Dates use `%Y-%m-%d` unless stated. Each stage's module docstring lists the files it writes; this page gives their columns.

## `data/raw/`: inputs (do not edit)

| File | Content | Period | Shape | Date format |
|---|---|---|---|---|
| `SP500_ClosingPrice_347.csv` | Daily closes of 347 S&P 500 constituents, adjusted for splits and dividends | 2001-01-02 to 2026-11-30 | 6516 × 348 | `%d-%m-%Y` |
| `SP500_universe.csv` | Every constituent of the Wikipedia list the panel was built from: Yahoo ticker, column name, included, reason when not | | 503 × 4 | |
| `Index_Close.csv` | Daily closes of `^GSPC` (`Date`, `Close`) on every NYSE session, for the conditions of every market | 1995-01-03 to 2026-11-30 | 8031 × 2 | `%d-%m-%Y` |
| `VIX.csv` | Daily closes of the CBOE VIX (`Date`, `Close`) | 2001-01-02 to 2026-11-30 | 6519 × 2 | `%d-%m-%Y` |
| `AI_ClosingPrice_100.csv` | Daily closes of the 100-stock AI basket, adjusted for splits and dividends (`Date`, then `<TIER>_<ticker>`) | 2021-01-04 to 2026-11-30 | 1484 × 101 | `%d-%m-%Y` |
| `AI_universe.csv` | Every candidate of the AI rule: ticker, name, country, Yahoo industry, tier, 2020 share count, close, market cap and December 2020 dollar volume, included, reason when not | | 2182 × 11 | |
| `TECH_DOTCOM_ClosingPrice_100.csv` | Daily closes of the 100-stock dot-com basket, adjusted for splits and dividends (`Date`, then `TECH_<ticker>`) | 1996-01-02 to 2002-12-31 | 1763 × 101 | `%d-%m-%Y` |
| `TECH_DOTCOM_universe.csv` | Every candidate of the tech rule for the dot-com era: ticker, name, country, Yahoo industry, December 1995 dollar volume, column, included, reason when not | | 1357 × 8 | |

- Source: Yahoo Finance via `yfinance`. Yahoo's terms restrict redistribution, so the repository does not ship the prices: the price and index files and `VIX.csv` are git-ignored and only the universe records are tracked. The caches of `data/processed/` and the results, which are derived from the prices, are committed.
- The data is fixed. `python -u run.py --download` (`src/download.py`) keeps every file that exists. A missing price panel is rebuilt from the tickers its universe record includes, with the same screen (a fresh clone takes this path); without a universe record the S&P 500 panel comes from today's Wikipedia list and the AI basket from its rule. `Index_Close.csv` is downloaded on every NYSE session from 3 January 1995 and `VIX.csv` on its own trading days. The S&P 500 files were downloaded on 13 December 2026, the AI files on 16 December 2026 (the basket rebuilt on 23 December 2026, below), the tech files on 20 December 2026, `Index_Close.csv` on 23 December 2026. The Wikipedia revision the list was taken from is not recorded.
- A new download is not byte-identical: Yahoo revises adjusted closes as later dividends and splits are added, and a ticker can lose its history. The files of the results have these SHA-256 values (line endings normalised to LF, as `params.json` records them, `file_sha256` in `src/data.py`). Every stage stops when a price file, the market's index file or `VIX.csv` differs from the one its caches were written with; `results/run_manifest.json` records the SHA-256 of every input file of each run:

| File | SHA-256 (LF) |
|---|---|
| `SP500_ClosingPrice_347.csv` | `28d1b7b0bfe099fce9793edfd1d748c2e0944ddf2f39a2e0635dbd70e8738421` |
| `AI_ClosingPrice_100.csv` | `d3f9e24347d3346889f16dd7b1e371f8a66bf9984afc4bb1fa1ea17d3b05d88a` |
| `Index_Close.csv` | `686780303e7ec8d2d0af07116cd6fa943acc14528c4be1bd0cc9783df1b9671f` |
| `VIX.csv` | `2eef5f1cc90732857ed6c7cc5d314203937efb69a914603c0679169fe64b2ccc` |
| `TECH_DOTCOM_ClosingPrice_100.csv` | `8efb88be4528957dcf1d967cd607040d2dc0b828c2b660d285a425bca9a4f394` |

The tracked universe records (git keeps their history; the same normalisation):

| File | SHA-256 (LF) |
|---|---|
| `SP500_universe.csv` | `2410bae8e6e961685627d6a8489b54f2480030472c08825a8ff2f69f8a096bde` |
| `AI_universe.csv` | `dd10b98ee941e1c30724a828eabe8edab60b47ac3be93d0ba235da31cc451a93` |
| `TECH_DOTCOM_universe.csv` | `6e2d41b1a3bf6b15f611ac5900ca546c7c7ebf0833682cc45404764537fc3f42` |

- A panel rebuilt from its universe record must hold every ticker the record includes: when one does not come back from Yahoo or no longer passes the screen, or when the response lacks a whole NYSE session, `run.py --download` stops and writes nothing (a smaller panel would not be the published sample). The stale-date rule of the screen (a date on which 95% of the stocks have a zero return) is applied after that check; it dropped no date in any panel of the results.
- `checks/preflight.py` checks every input before a run: unique dates in time order, finite positive prices (read in chunks of 500 rows), each panel's columns against its universe record, a finite index close on every price date, and a finite VIX close on the last day of every epoch of the validated market at both scales. It fills nothing.

- `SP500_ClosingPrice_347.csv`: the download is ported from the UCL project (Regime Detection using Dynamic Financial Networks). It takes the current S&P 500 list on Wikipedia (503 tickers on 13 December 2026), downloads each stock's close adjusted for splits and dividends (`auto_adjust=True`) and screens the panel: NYSE sessions only (`exchange_calendars`, XNYS); a stock is dropped when a price is missing or not positive (151, mostly later listings), when one daily |log return| exceeds 0.8 (5), or when it has a run of zero returns as long as the shortest window (22 days; none); a date on which at least 95% of the stocks have a zero return is dropped (none). `SP500_universe.csv` lists every ticker with its reason. Present-day constituents over the whole period favour the firms that survived (survivorship).
- Columns of the S&P 500 panel: `Date`, then one price column per stock named `<SECTOR>_<ticker>` with the GICS sector codes `IT HC FIN CD CS IND CST ENE UTL RE MAT`.
- `Index_Close.csv`: `^GSPC` on every NYSE session (`exchange_calendars`, XNYS) from `INDEX_START` = 3 January 1995, a year before the dot-com era, so the running peak has history. It dates the market conditions of Part 5 for every market. Rebuilt on 23 December 2026 from the two files of the 22 December run (`Index_Close.csv` on the S&P 500 dates from 2001 and `Index_Close_1995.csv`, 1995 to 2002), which it matches on every date they hold. `checks/preflight.py` stops when it lacks one of a market's price dates.
- `VIX.csv`: ticker `^VIX`. Used for validation only, for the markets in `VALIDATION_MARKETS` (the S&P 500).
- `AI_ClosingPrice_100.csv` and `AI_universe.csv`: the AI basket, chosen by a rule fixed at the end of 2020 (values in `config.py`, code `ai()` in `src/download.py`):
  - Frame: every US-listed stock and ADR of Nasdaq's stock screener (`api.nasdaq.com`, NYSE, NASDAQ, AMEX) on the download day. Preferreds (`^`) are dropped and share classes written the Yahoo way (`BRK/B` as `BRK-B`). Only candidates with today's market cap of at least $1 bn and an IPO year blank or 2020 or earlier are looked up (2182 of 7322); this saves Yahoo calls.
  - Tiers by Yahoo industry (Morningstar-based, today's label): CORE = `Semiconductors`, `Semiconductor Equipment & Materials`, plus MSFT, GOOGL, AMZN, META, ORCL and IBM whatever their industry; GROWTH = `Communication Equipment`, `Computer Hardware`, `Electronic Components`, `Electrical Equipment & Parts`, `Utilities - Independent Power Producers`; SOFTWARE = `Software - Infrastructure`. Other industries are out (`industry_not_in_rule`), among them application software, consumer electronics (Apple), cars (Tesla) and data-centre REITs.
  - Ranking: the mean daily dollar volume in December 2020 (close not adjusted for dividends × volume, so splits cancel), as the dot-com basket in December 1995; a candidate with none is out (`no_dollar_volume_2020`). The share count, close and market cap on 31 December 2020 are recorded but select nothing (the share count on or before that day, else the first after it, times the close with later splits undone).
  - Then the S&P 500 screen from 4 January 2021 to 30 November 2026 (all 181 chosen stocks passed), one share class per company among them (the named platform, else the larger dollar volume; BELFA, Bel Fuse's class A, is out as `duplicate_share_class`), then the `AI_N` = 100 of the 180 left with the largest dollar volume (`below_top_n` for the other 80; the least traded kept has $35 m a day, the smallest a 2020 cap of $2.7 bn). 32 CORE (the 6 platforms among them), 29 GROWTH, 39 SOFTWARE; 16 are foreign issuers (ADRs or foreign-domiciled); 36 are also in the S&P 500 panel (Supplementary Table S10). `AI_universe.csv` records every candidate's reason.
  - Rebuilt on 23 December 2026 (the SOFTWARE tier, the dollar-volume ranking and `AI_N` added, the $2 bn cap floor dropped): the frame and industry labels are those of the 16 December record, so only the rule changed. The 16 December basket had 91 stocks (CORE and GROWTH only, a $2 bn cap floor, no ranking). `python -u run.py --reapply-ai` (`ai_reapply` in `src/download.py`) applies the rule again to the frame and labels of `AI_universe.csv` and rewrites the basket; Yahoo's sizes and prices are looked up again.
  - Reproducible as a list, and as a rule on the recorded frame (`--reapply-ai`, up to Yahoo's revisions); not as a rule from scratch: `run.py --download` without a record reads the screener and Yahoo's labels on its own day, and so finds a different basket.
  - Limits: today's listings and industry labels (survivorship: firms acquired or delisted since 2020, such as Xilinx, are missing; a firm that fell below $1 bn today is never looked up); Yahoo share counts of ADRs may count ordinary shares (TSM comes out at $484 bn; the cap is recorded only); the power, hardware and software tiers hold names with no AI link, kept because the rule picks industries, not names: `Software - Infrastructure` brings in payments firms (CPAY, EEFT, FOUR, PAGS, STNE, WEX, XYZ, ACIW). OUST, sized on its predecessor SPAC's price in the 16 December basket, falls outside the top 100.
  - The basket replaces an earlier 130-stock file from a collaborator (2021-01-04 to 2026-11-24, selection rule undocumented), which is neither used nor distributed.
  - The pipeline starts it on 14 January 2021 (`"first date"` in `MARKETS`), so its epochs are epochs of the S&P 500.
- `TECH_DOTCOM_*`: the dot-com basket, used to analyse the dot-com bubble period (values in `config.py`, code `tech()` in `src/download.py`):
  - Frame: Nasdaq's screener on the download day, as for the AI basket, with an IPO year blank or at most 1995 and today's cap of at least $1 bn (1357 candidates looked up).
  - Industries (`TECH_INDUSTRIES`, today's Yahoo labels): `Software - Application`, `Software - Infrastructure`, `Information Technology Services`, `Semiconductors`, `Semiconductor Equipment & Materials`, `Communication Equipment`, `Computer Hardware`, `Consumer Electronics`, `Electronic Components`, `Electronics & Computer Distribution`, `Scientific & Technical Instruments`, `Solar`, `Internet Content & Information`, `Internet Retail`, `Telecom Services`, `Electronic Gaming & Multimedia` (200 candidates).
  - The S&P 500 screen over the era (1996-01-02 to 2002-12-31), one share class per company, then the `TECH_N` = 100 with the largest mean daily dollar volume (close not adjusted for dividends × volume, so splits cancel) in the calendar month before the era. 101 dot-com companies pass the screen (73 tickers have no Yahoo prices then, 25 incomplete histories, 1 a daily jump above the screen's limit).
  - Limits: survivors only and today's labels (see `docs/methodology.md`); firms listed after 1995, such as Amazon (1997), cannot be in a complete 1996 to 2002 panel.
- A stock with a constant price within an epoch gets NaN correlations. No NaN handling exists. The screen drops stocks with a flat run of 22 days, so the S&P 500 panel has none at any scale.
- The panels must be complete: `log_returns` stops when any price is missing, because the index return in `metrics.csv` locates prices by row position.

## `data/processed/{MARKET}/{SCALE}/`: caches, written only by `stages/compute.py`

`MARKET` is `SP500`, `AI` or `TECH_DOTCOM`; `SCALE` is `1M` or `1Q` (`SCALES` in `config.py`). Each file is loaded when it exists; delete it to recompute.

### `params.json`

The settings the cell's caches were written with (`cache_params` in `src/data.py`): the price file and its SHA-256 (line endings normalised), the first date when set, the index file and its SHA-256, the number of stocks, `M`, `shift`, the number of epochs, `CORR_THRESHOLD`; for the markets in `VALIDATION_MARKETS` only, the VIX file and its SHA-256 and `VIX_CRISIS`; and `source sha256`, the SHA-256 of each file in `CACHE_SOURCES` (`src/data.py`, `src/eigen.py`, `src/features.py`; line endings normalised). `compute` checks it before loading any cache and writes it at the end; every other stage stops when it is missing or no longer matches `config.py`, the input files or the code, and names what changed. On a mismatch, delete the caches that depend on the changed settings, and `params.json`, then run `compute`:

| Cache | Depends on |
|---|---|
| `eigen.csv` | price file, first date, `M`, `shift` |
| `validation.csv` | price file, first date, VIX file, `M`, `shift`, `VIX_CRISIS` |
| `metrics.csv` | price file, first date, `M`, `shift`, `CORR_THRESHOLD` |

A changed file in `CACHE_SOURCES` stops every stage; delete the caches that file writes, and `params.json`, then run `compute`.

### `eigen.csv`

One row per epoch (`eigen_entropy_epochs` in `src/eigen.py`).

| Column | Meaning |
|---|---|
| `Date` | First trading day of the epoch |
| `End_Date` | Last trading day of the epoch (the epoch's date) |
| `mu` | Mean of the off-diagonal entries of the correlation matrix `C` |
| `lambda_1` | Largest eigenvalue of `C` |
| `H`, `Hm`, `Hgr` | Eigen-entropy of `C`, of the market mode `Cm` and of the group + random part `Cgr` |
| `H_minus_Hm`, `H_minus_Hgr` | Signed differences `H − Hm` and `H − Hgr` |
| `x`, `y` | Absolute differences `\|H − Hm\|` and `\|H − Hgr\|`; `u = log10 x`, `v = log10 y` (clipped at `CLIP`) are the phase space |

### `validation.csv`

The markets in `VALIDATION_MARKETS` (the S&P 500) only. One row per epoch, the same epochs as `eigen.csv` (`validation_table` in `src/data.py`).

| Column | Meaning |
|---|---|
| `Date` | First trading day of the epoch |
| `End_Date` | Last trading day of the epoch |
| `VIX_close` | VIX close on `End_Date`; `compute` stops if the VIX file has no close on an epoch's `End_Date` |
| `VIX_crisis` | `VIX_close > VIX_CRISIS` (30) |

### `metrics.csv`: the features

One row per epoch, the same epochs as `eigen.csv` (`feature_table` in `src/features.py`). The slowest cache to rebuild. The correlation feature, `mu`, is read from `eigen.csv`.

| Column | Meaning |
|---|---|
| `Date` | First trading day of the epoch |
| `Index_Returns` | Log return of the price-weighted index (mean price across stocks) over the epoch's last Δ days (5 at 1M, 15 at 1Q) |
| `GARCH_Volatility` | Conditional volatility of a GARCH(1,1) fitted to `Index_Returns` |
| `Markowitz_Risk` | Standard deviation of the long-only minimum-variance portfolio on the epoch |
| `Network_Entropy` | Shannon entropy of the remaining-degree distribution of the MST + threshold graph |
| `Communication_Efficiency` | Mean of 1 / shortest-path length over node pairs (weights = distance) |
| `Forman_Ricci_Edge` | Mean Forman-Ricci curvature over the graph's edges |
| `L1-norm`, `L2-norm` | L1 / L2 norms of the first persistence landscape (H0 diagram) |
| `Persistent_Entropy` | Entropy of the H0 bar lengths |

## `results/{MARKET}/{SCALE}/`: per market and scale

File names start with the stage that writes them. Every figure is written twice, as a vector PDF and as a 300 dpi PNG of the same name (`src/style.py`); the tables below name the PNG. A cell is an algorithm (`kmeans`, `gmm`, `hmm`) at a k (2, 3, 4); a skipped cell (a state with no epochs) has empty values.

### Part 4, `stages/states.py`

| File | Columns or content |
|---|---|
| `states_features.png` | the 12 features of `MAIN_FEATURES` (z-scored) against the epoch start date, with the `EVENTS` dates within the market's epochs |
| `states_fits.csv` | `k`, `algorithm`, `empty state`, `epochs S1` … `epochs S4` (empty above k), `mu-only agreement` (the share of epochs in the same state as in the `mu`-only fit of the same algorithm and k), `log-likelihood` and `converged` (gmm, hmm), `iterations`, `inertia` (kmeans), `hmm seed kept`, `hmm seed warned` (hmm) |
| `states_validation.csv` | `VALIDATION_MARKETS` only: `feature set` (main, mu), `k`, `algorithm`, `empty state`, `VIX_crisis epochs`, `crisis state epochs` (Sk), `precision`, `recall`, `F1` of Sk against `VIX_crisis` |
| `states_f1_differences.csv` | `VALIDATION_MARKETS` only: `k`, `algorithm`, `difference` (`main - mu`), `F1 difference`, `2.5%`, `97.5%` (paired circular block bootstrap, `B_F1`) |
| `states_seed_sensitivity.csv` | `VALIDATION_MARKETS` only: `k`, `algorithm`, `F1 default`, `repeats`, `repeats with an empty state`, `F1 min`, `F1 median`, `F1 max` over `SEED_REPEATS` refits of `"main"` |
| `states_seed_repeats.csv` | `VALIDATION_MARKETS` only: `k`, `algorithm`, `repeat`, `empty state`, `F1`, `F1 default`; unrounded |
| `states_labels.csv` | `Date`, `End_Date`, `mu`, `u`, `v`, then the state (`S1` … `Sk`) of every cell, `<algorithm> k<k>` (e.g. `gmm k3`); read by Parts 5, 6 and section 7 |
| `states_mu_only.csv` | `Date`, `End_Date`, `mu`, the main cell's state (`gmm k3`) and the state of the `mu`-only fit of the same algorithm and k (`mu-only gmm k3`); read by Part 5 |
| `states_pca.csv` | per principal component of `"main"`: `component`, `variance share`, `r with mu` (Pearson), the loading on each of the 12 features (the sign is arbitrary) |
| `states_profile.csv` | `k`, `algorithm`, `state`, `epochs`, `mean mu`, `mean Hm`, `mean Hgr`, `mean GARCH_Volatility`, `mean Markowitz_Risk`, `mean Index_Returns`, `mean VIX_close` (validated markets) |
| `states_transitions.csv` | `k`, `algorithm`, `step` (1, 5), `from`, `to`, `count`, `share` (row share) |
| `states_residence.csv` | `k`, `algorithm`, `state`, `days`: every run of consecutive epochs in one state at step 1, in trading days |
| `states_drift.csv` | `kind` (`feature` or `state`), `feature`, `k`, `algorithm`, `state`, `epochs`, `Spearman with epoch index` (for a state, of its 0/1 membership), `half shift (sd)` (features: second-half minus first-half mean over the standard deviation), `median date` (states) |
| `states_summary.csv` | `quantity`, `value`: epochs, transition steps, features, principal components, skipped cells |
| `states_grid_k{k}.png` | the three algorithms in `(u, v)`, coloured by state, centroids marked, F1 in each title (validated markets) |
| `states_timeline_k{k}.png` | one strip per algorithm against the epoch end date (each state drawn from its epoch's last day); validated markets above the VIX close, with the `VIX_crisis` epochs shaded |
| `states_transitions_k{k}.png` | the transition matrices at step 1 and step 5 |
| `states_residence_k{k}.png` | the survival curve of the residence times per state, one panel per algorithm |

### Part 5, `stages/trajectories.py`

| File | Columns or content |
|---|---|
| `trajectories_epochs.csv` | `Date`, `End_Date`, `condition` (normal, bubble, crisis, recovery, unclassified), `episode`, `mu`, `u`, `v`, the state of every algorithm at `TRAJECTORY_K` |
| `trajectories_periods.csv` | `k`, `algorithm`, `condition`, `epochs`, `share S1` … `share Sk`, `S<i> -> S<j>` (transitions at `PATH_STEP` within an episode, row shares), and for the crisis state Sk `share Sk 2.5%`, `share Sk 97.5%`, `Sk -> Sk 2.5%`, `Sk -> Sk 97.5%` (`B_PERIODS` circular block resamples) |
| `trajectories_episodes.csv` | per episode of the main cell: `condition`, `episode`, `first End_Date`, `last End_Date`, `epochs`, `share S1` … `share S3`, `start state`, `end state`, `ends where it started`, `state changes` |
| `trajectories_paths.png` | the main cell's path through `(u, v)` in every crisis, bubble and recovery episode |
| `trajectories_shares_k{k}.png` | the state shares of normal, bubble, crisis and recovery per algorithm, with the 95% interval of the Sk share |
| `benchmark_summary.csv` | the main cell (`gmm k3`) against its `mu`-only fit (`mu-only gmm k3`), unrounded: per `measure` (`agreement`; `epochs` per `state`; at each `step` `persistence`, `stay` per `state`, `S1 -> S3`, `S3 -> S1`, `extreme moves`; per `state` `runs`, `mean residence (days)`, `median residence (days)`; `P(S3 \| crisis)`, `P(crisis \| S3)`, `P(S3 \| normal)`, the crisis − normal contrast; `named crises reaching S3`, `named recoveries reaching S1`, `named recoveries ending in S1`), `numerator <method>`, `denominator <method>`, `value <method>` (empty numerator and denominator for a value alone), `difference` (main − `mu`-only), `2.5%`, `97.5%` and `valid resamples` (paired bootstrap, persistence, S3 stay and `P(S3 \| crisis)` only), `note` (`uninformative: …`) |
| `benchmark_transitions.csv` | `method`, `step`, `from`, `to`, `count`, `share` (row share; empty for a state with no origin), every pair `(t, t + step)` |
| `benchmark_runs.csv` | `method`, `state`, `days` (run length × Δ), `boundary` (`first`, `last`: may be cut by the sample) |
| `benchmark_conditions.csv` | `method`, `condition`, `epochs`, `epochs S1` … `epochs S3`, `share S1` … `share S3` |
| `benchmark_episodes.csv` | per named crisis and recovery: `episode`, `condition`, `segments`, `epochs`, `first End_Date`, `last End_Date`, `censored` (starts or ends with the sample), and per method `reaches S3`, `reaches S1`, `end state` (the last epoch of the last segment) |
| `benchmark_sensitivity.csv` | per named crisis: `crisis left out`, `crisis epochs` (the rest), `P(S3 \| crisis) <method>`, `difference` |

### Part 6, `stages/risk_score.py`

| File | Columns or content |
|---|---|
| `risk_score_epochs_k{k}.csv` | `Date`, `End_Date`, `condition`, `u`, `v`, `P S1` … `P Sk`, `risk score`, `mu`, `Markowitz_Risk`, `GARCH_Volatility`, `VIX_close` (validated markets) |
| `risk_score_tests.csv` | `k`, `measure`, `epochs`, `rho risk score` (Spearman) |
| `risk_score_granger.csv` (S&P 500) | `k`, `cause`, `effect` (`risk score` or `VIX_close`), `lag` (in steps of `PATH_STEP` epochs), `observations`, `F`, `p` (Granger F-test on every `PATH_STEP`-th epoch, in levels) |
| `risk_score_map_k{k}.png` | the score over the `(u, v)` plane, the epochs coloured by state, the state centres |
| `risk_score_scatter_k{k}.png` | the score against each measure |

### Section 7, `stages/subsystem.py` (`results/AI/{SCALE}/` only)

| File | Columns or content |
|---|---|
| `subsystem_epochs.csv` | per shared epoch `Date`, `End_Date`, `condition`, `episode`, `AI mu`, `AI u`, `AI v`, `AI state`, `SP500 mu`, `SP500 u`, `SP500 v`, `SP500 state` |
| `subsystem_shares.csv` | `condition` (all, then each condition), `market`, `epochs`, `mean mu`, `share S1` … `share S3`, `S<i> -> S<j>` (at `PATH_STEP`, within each episode) |
| `subsystem_crosstab.csv` | `condition` (all, then each condition), `SP500 state`, `AI state`, `epochs` |
| `subsystem_timeline.png` | `μ` of both markets against time over their states, the crisis peaks of `^GSPC` marked |

### Out of sample, `stages/out_of_sample.py` (`results/SP500/{SCALE}/` only)

| File | Columns or content |
|---|---|
| `oos_labels.csv` | per epoch `Date`, `End_Date`, `VIX_crisis`, `in sample` (the main cell), then per scheme (`walk-forward`, `split`) the out-of-sample state of the main features (blank when not tested or skipped), `<scheme> block` (the test year, or `2018-01-01 on`), `<scheme> training epochs`, `<scheme> mu` (the state from `μ` alone), `<scheme> status main` and `<scheme> status mu` (`fitted`, `skipped`: the training epochs filled fewer than k states, blank: not tested), `<scheme> GARCH converged` (`yes`, `no`, blank: not tested) and `<scheme> scored` (a test epoch both feature sets labelled: the rows `oos_validation.csv` scores) |
| `oos_validation.csv` | `scheme`, `feature set` (`main`, `mu`), `test epochs`, `VIX_crisis epochs`, `crisis state epochs`, `precision`, `recall`, `F1`, `F1 in sample` (the fit on every epoch, on the same test epochs), `refits`, `refits skipped`, `GARCH refits not converged`, `note` (when a ratio has nothing to divide by and is reported as 0: no scored test epochs, no VIX crisis epochs, or no crisis-state epochs); on the main rows `F1 main - mu`, `2.5%`, `97.5%` |
| `oos_timeline.png` | the in-sample and out-of-sample states against the epoch end date, the VIX beneath |

### Dot-com against the AI basket, `stages/bubbles.py` (`results/AI/{SCALE}/` only)

| File | Columns or content |
|---|---|
| `bubbles_shares.csv` | `basket`, `condition` (all, then each condition of the era's index), `epochs`, `mean mu`, `share S1` … `share S3`, `S<i> -> S<j>` (at `PATH_STEP`, within each episode) |
| `bubbles_residence.csv` | `basket`, `state`, `runs`, `mean days`, `median days`, `longest days` (runs at step 1 of the main cell) |
| `bubbles_summary.csv` | `basket`, `epochs`, `first epoch end`, `last epoch end` |
| `bubbles_timeline.png` | `μ` of each basket against time over its states, the crisis peaks of its index marked |

## `results/compare/`: across markets and scales

Every table of `results/{MARKET}/{SCALE}/` except `states_labels.csv`, `trajectories_epochs.csv`, `risk_score_epochs_k{k}.csv` and the section 7 epoch and crosstab tables, concatenated with `Scale` and `Market` columns (`states_summary.csv`: the cells side by side; the `bubbles_*` tables, but residence, with `Scale` only). Also `trajectories_crises.csv`: every crisis of `^GSPC` (`crisis`, `inside` (the crisis whose recovery holds a nested one), `peak`, `trough`, `regained`, `drawdown`, `bubble start` (empty without a bubble), `rise into the peak`).

## Run records

- `results/run_times.csv`: seconds per stage, market and scale, from the last run of each (`report`, `figures` and `regression` from `run.py --full`, with market and scale `all`); `run start` names the run that wrote each row, so rows of different runs can be told apart.
- `results/run_manifest.json`, written by every `run.py` run: `status` (`complete` only after a `run.py --full` in which every step passed; `running` from the start of a `--full` run until it ends, so an interrupted run leaves it; `failed at step …`; `partial: …` for stages run on their own), `last complete run` (the `git commit`, `start` and `end` of the last complete run, when this one is not), `git commit`, `working tree clean at start`, `start`, `end`, `python`, `packages` (the installed version of every package in `requirements.txt`), `inputs sha256` (every CSV file of `data/raw/`, line endings normalised), `arguments` and `steps` (each step's seconds and status).

## `results/paper/`, written by `figures.py`

`fig1_pipeline` … `fig13_bubbles` (PDF and PNG, numbered in the order of the paper), `tab1_profile.tex`, `tab2_f1.tex`, `tab3_risk_score.tex`, `tabS1_f1_1M.tex`, `tabS2_f1_1Q.tex`, `tabS3_granger.tex`, `tabS4_oos.tex`, `tabS5_bubbles.tex`, `tabS6_benchmark_dynamics.tex`, `tabS7_benchmark_conditions.tex`, `tabS8_pca_1M.tex`, `tabS9_pca_1Q.tex` (the PCA loadings), `tabS10_ai_basket.tex` (the AI basket by tier and industry), `supp/` (the Supplementary figures: the BIC of Gaussian mixtures on the phase space against k, the main cell against its `μ`-only fit (`benchmark`), and those of `SUPPLEMENTARY` in `figures.py`), `supplementary_figures.tex` (their figure environments and captions) and `supplementary_benchmark.tex` (that of `benchmark`). All main-text figures but Fig. 13 show the S&P 500 (`MARKET`); the Supplementary figures of every stage show `PAPER_MARKETS`. Each figure is written as PDF and 300 dpi PNG. The phase space axes are labelled log10|H - Hm| and log10|H - Hgr|. What each shows:

- `fig1_pipeline`: the analysis as a flowchart.
- `fig2_phase_space`: the phase space coloured by mu (a, b) and the scaling H - Hm = alpha exp(-beta mu) (c, d).
- `fig3_density`: the density of the phase space, 1M and 1Q.
- `fig4_states`: the states of the main cell in the phase space, 1M and 1Q.
- `fig5_timeline`: mu over the main cell's states (a) and the VIX close (b), 1M.
- `fig6_risk_score`: the risk score over the phase space, 1M and 1Q.
- `fig7_transitions`: the main cell's transition matrices at steps 1 and 5, 1M and 1Q.
- `fig8_residence`: the main cell's residence times per state, 1M and 1Q on one axis of trading days.
- `fig9_state_shares`: the main cell's state shares per condition, with 95% intervals of the crisis state's share and the episodes and epochs of each condition.
- `fig10_paths`: the paths of four episodes through the phase space, 1M.
- `fig11_subsystem_timeline`: mu of the AI basket and the S&P 500 over their own states, the crisis peaks marked, 1M.
- `fig12_subsystem_shares`: the state shares of the AI basket and the S&P 500 per condition on their shared epochs.
- `fig13_bubbles`: mu of the dot-com basket and the AI basket over their own states, their index's crisis peaks marked, 1M.
- `tab1_profile.tex`: the main cell's states, their epochs and mean mu, Hm, Hgr, risk measures and VIX, 1M and 1Q.
- `tab2_f1.tex`: precision, recall and F1 of the crisis state, with the 12 features and with mu alone, and the F1 out of sample (walk-forward).
- `tab3_risk_score.tex`: Spearman's rho of the risk score with mu, Markowitz risk, GARCH volatility and the VIX, both markets.
- `tabS1_f1_1M.tex`, `tabS2_f1_1Q.tex`: the same for every algorithm and k.
- `tabS3_granger.tex`: the Granger F-tests between the risk score and the VIX close, both directions, 1M and 1Q.
- `tabS4_oos.tex`: the out-of-sample scores of both schemes and feature sets, with main - mu and the in-sample F1.
- `tabS5_bubbles.tex`: the state shares of the dot-com and AI baskets per condition.
- `tabS6_benchmark_dynamics.tex`, `tabS7_benchmark_conditions.tex`: the main cell against its mu-only fit (benchmark_*.csv of Part 5), the dynamics and the market conditions, PAPER_MARKETS.
- `tabS8_pca_1M.tex`, `tabS9_pca_1Q.tex`: the loadings of the principal components on the features, their variance shares and correlations with mu, PAPER_MARKETS.
- `tabS10_ai_basket.tex`: the AI basket's stocks per tier and Yahoo industry, and how many are in the S&P 500 panel.
- `supp/benchmark`, `supplementary_benchmark.tex`: the transitions and residence times of the main cell against its mu-only fit, S&P 500, with its figure environment.
- `supp/bic`: the BIC of Gaussian mixtures on the phase space against k, PAPER_MARKETS at every scale.
- `supp/{MARKET}_{SCALE}_{name}`, `supp/{MARKET}_risk_score_map`: the Supplementary figures of SUPPLEMENTARY.
- `supplementary_figures.tex`: their figure environments and captions.

`figures.py` reads the results, the caches of `data/processed/` (it stops when their `params.json` no longer matches) and the index file of `data/raw/` (the crises marked in Figs. 11 and 13), so it needs the inputs as well as the committed results. Timelines are drawn by epoch end date. When `paper/` exists, the PDFs are copied to `paper/figures/`, the tables to `paper/tables/`, `supplementary_figures.tex` and `supplementary_benchmark.tex` to `paper/` and the Supplementary PDFs to `paper/figures/supp/`.

## `reports/`

`story.md`, written by `report.py` from `results/`: the commit it was written at (and whether anything outside `data/processed/`, `results/` and `reports/`, what a run writes, was uncommitted) and the date, the settings, then Parts 4 to 7, the out-of-sample test and the dot-com against AI comparison with the compare tables, figure grids and key numbers, and the run times: the measured seconds of the ten steps of the complete `run.py --full` run in `results/run_manifest.json`, or a line saying that the manifest records no complete run. `results/run_times.csv` is not read, because it merges rows of different runs. Within `--full`, `report.py` runs before `figures.py` and the regression check, so `run.py` rewrites this last section from the final manifest when the run ends; the rest of the report is not rewritten.

## `outputs/` (git-ignored)

`full_run_{YYYYMMDD_HHMM}.log`: the console output of each `run.py --full`; the author's private working notes.

## `docs/references.md`

The papers the method follows, with DOIs. Their PDFs are not shipped (`docs/references/` is git-ignored).
