# Project mind map

A one-page guide to the whole project: the question, the data, the method, the code, the outputs, the checks and the open work. It is written for the author, the supervisors and AI agents. Details live in the files it links to.

Last updated 24 December 2026, at the final audit before the paper's release.

## The map

```mermaid
mindmap
  root((Eigen-entropy phase space of the S&P 500))
    Question
      4 research questions
      Complex-systems framing
    Data
      S&P 500, 347 stocks, 2001 to Nov 2026
      AI basket, 100 stocks by rule, 2021 to Nov 2026
      Dot-com basket, 100 stocks by rule, 1996-2002
      ^GSPC index from 1995, VIX
      Prices not shipped, rebuilt from universe records
    Representation
      Epochs 1M 22/5 and 1Q 66/15
      Correlation matrix C, mean mu
      H, Hm, Hgr
      Phase space u, v
    Part 4 States
      12 features, PCA 95%
      K-means, Gaussian mixture, HMM at k = 2, 3, 4
      States S1 to Sk ordered by mu
      Main cell Gaussian mixture k = 3
      VIX F1 against mu-only
      Transitions, residence, drift
    Part 5 Conditions
      Drawdowns of ^GSPC, nested crises
      Normal, bubble, crisis, recovery
      State shares and paths per condition
      The mu-only mixture as a comparator
    Part 6 Risk score
      Expected state given u, v
      Spearman rho with mu, risk, VIX
      Granger tests with the VIX
    Section 7 AI subsystem
      Own states on shared epochs
      Compared within each condition
    Out of sample
      Walk-forward refits from 2018
      Crisis state F1 against the VIX
    Dot-com against the AI basket
      Own states per basket
      Compared per condition
    Code
      config.py
      src
      stages
      checks, tests
      report.py, figures.py
    Checks
      unit tests
      preflight
      regression
      params.json hashes
      run manifest input hashes
    Caveats
      States are mostly mu
      Overlapping windows
      v folds the sign of H - Hgr
      Survivorship
      Hindsight dating
      In-sample fits, out-of-sample check
      Dot-com basket holds survivors only, two rules
```

## 1. The question

- **Frame:** markets as complex adaptive systems. Machine learning, clustering and the risk score are tools, not the result.
- **Four research questions:**
  1. Do market configurations occupy distinct regions of the phase space?
  2. How does the market move between them?
  3. How do normal, bubble, crisis and recovery periods differ?
  4. What persists across timescales and in a subsystem (AI stocks)?
- **Basis:** Chakraborti et al. (2021), the eigen-entropy phase space. Features from Samal et al. (2021) and Kulkarni et al. (2024). References in `docs/references.md` (the PDFs are not shipped).
- **Out of scope** (`docs/scope.md`): a study of the information beyond `mu`, forecasting (the tech comparison is a description), a null model for persistence, more markets, tech-control and random portfolios for section 7.

## 2. Data (`data/raw/`, never edited; only the universe records are tracked)

| File | What | Period |
|---|---|---|
| `SP500_ClosingPrice_347.csv` | 347 current S&P 500 stocks with complete adjusted prices | 2001-01-02 to 2026-11-30 |
| `SP500_universe.csv` | every constituent, kept or why dropped | |
| `AI_ClosingPrice_100.csv` | the AI basket, by a rule fixed at the end of 2020 (rebuilt 23 December 2026: a software tier, the 100 most traded in December 2020) | 2021-01-04 to 2026-11-30 |
| `AI_universe.csv` | every AI candidate, kept or why not | |
| `TECH_DOTCOM_ClosingPrice_100.csv` | the dot-com basket, by rule | 1996-01-02 to 2002-12-31 |
| `TECH_DOTCOM_universe.csv` | every dot-com candidate, kept or why not | |
| `Index_Close.csv` | `^GSPC` daily close on every NYSE session | 1995-01-03 to 2026-11-30 |
| `VIX.csv` | VIX daily close (validation only) | 2001 to 2026-11-30 |

- Downloaded once by `python -u run.py --download` (`src/download.py`): Wikipedia constituents, Yahoo Finance prices, the UCL screen (NYSE days; drop incomplete, jumps above 0.8 in log return, flat runs).
- Yahoo's terms restrict redistribution: the price, index and VIX files are git-ignored. A fresh clone rebuilds the panels from the tickers of the universe records (`from_universe`); their SHA-256 values are in `docs/data.md`.
- AI rule (`config.py`): Nasdaq-screener stocks and ADRs, Yahoo industry tiers CORE (semiconductors, equipment, six named platforms), GROWTH (networking, hardware, electrical parts, independent power) and SOFTWARE (Software - Infrastructure); the 100 with the largest mean daily dollar volume in December 2020 that pass the screen.
- Dot-com rule (`config.py`): Nasdaq-screener stocks and ADRs listed by 1995, 16 Yahoo industries (the Technology sector, internet and telecoms), complete over 1996-2002, one class per company, the 100 with the largest dollar volume in December 1995. The pool has 101 survivors.
- The AI basket starts on 2021-01-14 in the pipeline, so its epochs match S&P 500 epochs.
- Limits: survivorship (today's constituents and listings); the AI tiers use today's Yahoo industry labels and admit names with no AI link.

## 3. Representation (`src/eigen.py`, `stages/compute.py`)

- **Log returns** per stock. The panel must be complete.
- **Epochs:** windows of M trading days moved by Δ days. 1M = 22/5, 1Q = 66/15. Neighbouring windows share about 77% of their days.
- **Per epoch:** the correlation matrix `C` and its mean off-diagonal value `mu`.
- **Eigen-entropy:** `H` of a matrix = entropy of the top eigenvector of its element-wise square, normalised to sum to 1. `0 log 0 = 0`; the run stops on non-finite values, a top eigenvalue that is not unique, or a top eigenvector with both signs beyond rounding.
  - `H` of `C`; `Hm` of the market mode `Cm = λ1 v1 v1ᵀ`; `Hgr` of the rest `Cgr = C − Cm`.
- **Phase space:** `u = log10 |H − Hm|`, `v = log10 |H − Hgr|` (clipped at 1e-8).
- **Known link:** `H − Hm ≈ α exp(−β mu)`, so `u` largely re-expresses `mu` (Fig. 2).
- **Signs:** `H − Hm > 0` at every S&P 500 epoch (not at 25 of the 94 AI epochs at 1Q and 1 dot-com epoch at 1Q); `H − Hgr ≤ 0` at 30% of the S&P 500 epochs at 1M (8% at 1Q), mostly low-`mu` ones, which `v` folds onto the same axis (the bottom of the plane).

## 4. Features (`src/features.py`, `metrics.csv`, `eigen.csv`)

The 10 features of the reference papers, plus `Hm` and `Hgr` = 12.

| Group | Features |
|---|---|
| risk | `Index_Returns` (price-weighted index, last Δ days), `GARCH_Volatility` (GARCH(1,1) on those returns), `Markowitz_Risk` (long-only minimum-variance portfolio, SCS) |
| correlation | `mu`, the mean off-diagonal correlation (`eigen.csv`) |
| network | `Network_Entropy`, `Communication_Efficiency`, `Forman_Ricci_Edge` on the MST plus every pair with `C ≥ 0.65` |
| topology | `Persistent_Entropy`, `L1-norm`, `L2-norm` of the H0 persistence diagram (both norms are functions of the longest bar alone; kept as in the reference papers) |
| eigen | `Hm`, `Hgr` |

## 5. Part 4: states (`stages/states.py`)

1. z-score the 12 features; keep the principal components with 95% of the variance (5 to 7).
2. Fit K-means, a Gaussian mixture and a Gaussian HMM at k = 2, 3, 4 (9 cells).
3. Number the states by mean `mu`: S1 lowest ... Sk highest. Sk is the "crisis state".
4. **Main cell:** the Gaussian mixture at k = 3, chosen after the first results, for its stability. Every other cell is a check.
5. **Validation** (S&P 500 only): precision, recall, F1 of Sk against VIX close > 30 on the epoch's last day. Compared with `mu` alone (paired block-bootstrap intervals); 10 seed repeats. A check that the clustering is sensible.
6. **Read against `mu`:** `states_pca.csv` (PC1's correlation with `mu`), `mu-only agreement` in `states_fits.csv` (agreement with the fit to `mu` alone).
7. **Dynamics:** transitions at step 1 (overlapping windows) and step 5 (no shared days), residence times in trading days, time drift.

## 6. Part 5: market conditions (`stages/trajectories.py`, `market_conditions` in `src/stats.py`)

Dated on the daily `^GSPC` close of `Index_Close.csv` for every market, the running peak from 3 January 1995.

| Condition | Rule (`config.py`) |
|---|---|
| Crisis | drawdown ≥ 15% below the running peak, from the peak to the trough |
| Recovery | from the trough until the peak is regained, no cap |
| Nested crisis | inside a recovery, ≥ 15% below the high since its trough; its own recovery, no bubble |
| Bubble | the 12 months before a crisis peak, if the index rose ≥ 15% over them (hindsight) |
| Normal | the rest |

- Overlaps: crisis, then recovery, then bubble.
- **Epoch dating:** crisis if any day of the window is; else the condition of more than half of its days; else unclassified.
- **Crises found** (from 1995): 1998; the dot-com crash, 9/11 and the 2002 bear low (one crisis, from the peak of 24 March 2000 to October 2002); Lehman (with the 2010 flash crash and the 2011 downgrade nested in its recovery); 2018; COVID; 2022; the tariff shock of 2025. A bubble before each crisis that is not nested.
- **Outputs:** state shares and transitions per condition (with bootstrap intervals for Sk), episode paths in `(u, v)`, the rise and fall of `mu` over 60 trading days around each crisis maximum.
- **The `mu`-only mixture** (`benchmark_*.csv`, exploratory): the mixture of `mu` alone of the VIX check, compared with the main cell on persistence, moves between the extremes, residence times, condition shares and named episodes, with paired block-bootstrap intervals for a few differences; state sizes its own. A descriptive comparator, not a null model. It replaced size-matched `mu` bins on 23 December 2026 (the two labelled 92% to 94% of epochs alike).

## 7. Part 6: risk score (`stages/risk_score.py`)

- One Gaussian per state of the main cell over `(u, v)`, weighted by state share, gives `P(S_i | u, v)`.
- Score = expected state, 0 (surely S1) to 1 (surely Sk).
- Compared with `mu`, Markowitz risk, GARCH volatility and the VIX by Spearman rho. Same-epoch and in-sample; no forecasting claim.
- Granger F-tests between the score and the VIX (S&P 500), both directions, on every 5th epoch (no shared days), lags 1 to 4, in levels (`risk_score_granger.csv`, Supplementary Table S3). Score against `mu` is not tested: circular.
- In the paper: a short section 3.5 (Fig. 6, Table 3).

## 8. Section 7: AI subsystem (`stages/subsystem.py`)

- The AI basket gets its own Part 4 states (no VIX validation).
- Compared with the S&P 500 on the same epochs: positions, `mu`, state shares, transitions, the state each is in on the same dates.
- Groups: all shared epochs, then each condition of `^GSPC`. Tests whether the market's results hold in a subsystem: state profile, persistence, transitions, condition ordering.
- Written as a descriptive case study. Positions depend on the number of stocks (100 against 347).

## 8a. Out of sample (`stages/out_of_sample.py`)

- S&P 500, main cell and `mu` alone, 1M and 1Q. For each test year from 2018, everything is refitted on the epochs that end before the year's first epoch starts (no shared day): GARCH, z-score, PCA, mixture, state order by `mu`. A single split at 1 January 2018 is the check (same test epochs).
- Scores: F1 of S3 against the VIX on the pooled test epochs, main against `mu` with a paired bootstrap interval, and the in-sample F1 on the same epochs (`oos_validation.csv`, Table 2 column, Supplementary Table S4).

## 8b. Dot-com against the AI basket (`stages/bubbles.py`)

- The dot-com basket (1996 to 2002) against the AI basket (2021 to 2026), each a market of its own (Parts 4 to 6 run unchanged); compared per condition of the index: state shares, `mu`, transitions, residence.
- Each basket is chosen by the rule of its own boom (100 stocks each), so a difference may come from the rule as well as the era.
- A description, not a forecast. Survivors only; the AI boom since 2023 has no bubble label (no later 15% drawdown).

## 9. The code

```
run.py              entry point: preflight, then stages; --full, --fresh, --download
config.py           every parameter and path
src/
  data.py           prices, returns, epochs, index, VIX table, EVENTS, params.json   [hashed]
  eigen.py          eigen-entropy, market/group split, epoch table, (u, v)           [hashed]
  features.py       9 of the 10 features                                             [hashed]
  stats.py          bootstrap, scaling fit, density, PCA, clusterings, out-of-sample refits, conditions,
                    shares by condition, risk score
  plots.py          stage figures
  style.py          Scientific Reports figure and table format
  download.py       one-off download of data/raw/
stages/
  compute.py        writes data/processed/ (the only stage that does)
  states.py         Part 4
  trajectories.py   Part 5 (fits nothing)
  risk_score.py     Part 6 (refits the main cell, checks it matches)
  out_of_sample.py  the walk-forward test of the crisis state (S&P 500)
  bubbles.py        dot-com against the AI basket (fits nothing)
  subsystem.py      section 7 (fits nothing)
checks/
  preflight.py      inputs, index and VIX dates, package pins, writable folders
  regression.py     caches, Part 4 F1 and the later results against the code
tests/
  test_core.py      the maths and the guards against known answers (seconds, no data)
report.py           reports/story.md: every number, no interpretation
figures.py          results/paper/: Figs. 1-13, Tables 1-3, the Supplementary; copies to paper/
```

- **Flow:** stages talk only through files. `compute` writes caches; `states` writes `states_labels.csv`; the later stages read it.
- **Style:** plain functions, no classes, explicit loops, DataFrames built column by column, why-only comments, one-line module docstrings, `ruff format` at 120 characters, British English (`docs/contributing.md`).

## 10. Caches and their guard

- `data/processed/{MARKET}/{SCALE}/`: `eigen.csv`, `validation.csv` (S&P 500), `metrics.csv` (slow), `params.json`.
- `params.json` stores the settings, the input-file hashes (the index file included) and the hashes of the `[hashed]` files above. Every stage stops when any of them changes.
- To rebuild: delete the affected caches and `params.json`, then run `compute`; or `python -u run.py --full --fresh`.

## 11. Outputs

| Where | What |
|---|---|
| `results/{MARKET}/{SCALE}/` | the tables and figures of each stage (`docs/data.md` lists every column) |
| `results/compare/` | the same tables across markets and scales |
| `results/paper/` | the paper's figures and tables |
| `reports/story.md` | every number in story order |
| `results/run_manifest.json`, `run_times.csv` | the record of the last run, input hashes included |
| `outputs/` (not in git) | the log of each `--full` run |

Main-text figures, in the order of the paper: 1 pipeline, 2 phase space and scaling, 3 density, 4 states, 5 states over time with the VIX, 6 risk score map, 7 transitions, 8 residence times, 9 state shares by condition, 10 episode paths, 11 AI basket and S&P 500 over time, 12 AI basket and S&P 500 state shares by condition, 13 dot-com and AI baskets over time. Tables: 1 state profile, 2 F1 (with the out-of-sample F1), 3 risk score rho; Supplementary Tables S1, S2 F1 of every cell, S3 Granger, S4 out of sample, S5 dot-com and AI baskets, S6 and S7 the main cell against the `mu`-only mixture (dynamics, conditions), S8 and S9 the PCA loadings; the features over time are a Supplementary figure; Supplementary figures with their captions in `supplementary_figures.tex` and `supplementary_benchmark.tex`. Timelines are drawn by epoch end date.

## 12. Checks

- `tests/test_core.py`: 59 unit tests with known answers: eigen-entropy, mode split, `mu`, the index return's window, network and topology features (the H0 bars as the spanning tree's edges), Markowitz risk, conditions (nested crises, a drawdown open at the end, the epoch rule), bootstrap and the intervals of Part 5, transitions (section 7 within runs), the k rule, risk score, the Granger test, seed repeats, the cache settings and code hashes, unstamped caches, the git guard, the panel rebuild, the out-of-sample blocks, GARCH refit and state order, the tech basket rule, the index file per market, Cramér's V, the Supplementary captions, the benchmark against the `mu`-only fit and its paired comparison, the stale-sidecar guard of the `mu`-only states, empty and undefined benchmark rows, eigen-entropy edge cases, epoch alignment by `Date` and `End_Date`, the out-of-sample scheme columns, Markdown pipes in `story.md`, the preflight input checks, the run manifest status, and a download that loses a ticker or a session.
- `checks/preflight.py`: runs first; inputs exist with unique ordered dates and finite positive prices, each panel matches its universe record, the index is finite on every price date, the VIX is finite on every validated epoch end, package versions match `requirements.txt`, folders writable.
- `checks/regression.py`: must pass before a commit that touches `src/` or `stages/`. 1 recomputes `eigen.csv` and `validation.csv`; 2 the first 5 epochs of `metrics.csv`; 3 the Part 4 F1 of S&P 500 1M; 4 recomputes from the files the `mu`-only states and the benchmark, the risk score tests, section 7, the tech comparison and the out-of-sample scores (`--quick`: 1 only; `--results`: 4 only). Check 4 needs the outputs of a fresh run.
- `results/run_manifest.json`: status (`complete` only after a whole `--full` run), the commit, package versions, the SHA-256 of every input file, step times, and the last complete run.
- `compute` stops on caches without `params.json`; `trajectories` and `subsystem` check `params.json` too.

## 13. Key results (S&P 500, main cell)

Description, from the fresh full run of 23 December 2026 (commit b694e3a), reproduced by the final run of 24 December 2026. Labels: finding, observation, interpretation.

- **States are mostly `mu`:** PC1 correlates with `mu` at |r| 0.93 to 0.95; the states equal those of the `mu`-only mixture on 71% (1M) and 86% (1Q) of epochs.
- **VIX F1:** 1M 0.645 (features) against 0.453 (`mu` alone); 1Q 0.533 against 0.517.
- **Conditions (1M):** share of S3: crisis 0.36, bubble 0.06, recovery 0.05, normal 0.04 (1Q: 0.37, 0, 0.02, 0.04). Eight crises, two nested in the Lehman recovery (flash crash 2010, US downgrade 2011); unclassified 4 epochs at 1M, 1 at 1Q.
- **Risk score:** Spearman rho with `mu` 0.90 (1M), 0.96 (1Q); with the VIX 0.45, 0.44. Granger (k = 3): at 1M the VIX leads the score (p < 0.001 at lags 1 to 4) and the score does not lead the VIX (p > 0.66); at 1Q neither direction is significant at 5% (about 85 observations).
- **AI basket (100 stocks):** its `mu` is above the S&P 500's on the same epochs, by 0.09 at 1M (0.36 against 0.27) and 0.08 at 1Q, and in every condition (by 0.07 to 0.15 at 1M, 0.07 to 0.11 at 1Q, widest in crisis); its S3 share is highest in crisis at both scales (1M 0.76, 1Q 0.83; the S&P 500 on the same epochs 0.43, 0.50), and its S3 is more persistent than the S&P 500's (stay at step 5 0.66 against 0.36 at 1M); its risk score follows `mu` less closely (rho 0.75 at 1M, 0.54 at 1Q; Markowitz risk 0.70, 0.68); PC1 correlates with its `mu` at |r| 0.94 at both scales, and its states equal those of its `mu`-only mixture on 54% (1M) and 73% (1Q) of epochs. At 1Q, `H − Hm` is negative at 25 of its 94 epochs, so `u` folds a sign there.
- **Out of sample (walk-forward from 2018):** F1 of S3 against the VIX, main against `mu` alone: 1M 0.511 against 0.485 (difference 0.03, 95% interval −0.05 to 0.19); 1Q 0.455 against 0.519 (−0.06, −0.24 to 0.09). Out of sample the features are not distinguishable from `mu` alone.
- **The `mu`-only mixture (1M):** persistence at step 1 0.829 against 0.831 (difference −0.002, −0.04 to 0.03); named crises reaching S3: 8 of 8 against 7 of 8; state sizes 613/533/153 against 710/425/164.
- **Dot-com against the AI basket (own states):** share of S3 in crisis: dot-com 0.72 (1M), 0.74 (1Q); AI 0.76, 0.83. S3 overall: dot-com 0.34, AI 0.23 (1M); median S3 run 25 against 20 trading days at 1M. S3 in normal periods: none in the dot-com basket, 0.04 in the AI basket; in bubbles 0.05 against 0.15 (1M). Mean `mu` levels are not compared (different eras and rules; the dot-com basket's thinly traded stocks lower its `mu`).

## 14. Main caveats (`docs/methodology.md`)

- The states and `u` largely re-express `mu`.
- Overlapping windows: transitions at step 1 are mostly overlap; intervals use a circular block bootstrap.
- The VIX check is partly built in through the risk features; read as a sanity check.
- Some cells outside the main one track time (universe drift).
- Survivorship; the price-weighted index; Markowitz risk is ill-conditioned at 1M (an exactly zero-variance long-only
  portfolio exists at 20% of the S&P 500 and 13% of the dot-com epochs, where the value is solver residual).
- GARCH: the S&P 500 1M fit and the 1M out-of-sample refits stop at arch's starting values; the dot-com 1Q fit is
  on the boundary α = 0, β = 1 (a time trend). Replacing either feature by an accurate value keeps at least 97% of
  the main cell's states.
- Conditions are dated with hindsight; a crisis epoch is any window that touches a crisis, so crises are widened by up to one window.
- Few epochs at 1Q and in the AI basket; thin conditions give collapsed intervals.
- Parts 4 to 6 are fitted in sample (the out-of-sample stage checks the crisis state); the risk score is in-sample.
- The dot-com basket holds survivors only, with today's industry labels; the two baskets follow different rules; the dot-com window ends in an open recovery.

## 15. Status and next steps

- 23 December 2026: cleanup, the 100-stock AI basket, one index from 1995, every full window an epoch, a format pass; two fresh full runs in clean clones (the second byte-identical to the first in every cache and result).
- 24 December 2026: final audit (docs brought to the results, the Table S10 caption, the report's provenance line) and a final fresh full run in a clean clone.
- Next: the paper's text checked against the results (the AI numbers of section 6 predate the 100-stock basket).
- Before the paper's release: the arXiv identifier in `CITATION.cff`, once one exists.
